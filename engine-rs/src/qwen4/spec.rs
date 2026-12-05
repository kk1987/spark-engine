//! Exact sampling (greedy + temperature / top_k / top_p) and exact speculative verification for Qwen4.
use tch::{Device, Tensor};

#[derive(Clone, Copy, Debug)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i64,
    pub seed: u64,
}

impl Default for SampleParams {
    fn default() -> Self {
        SampleParams { temperature: 0.0, top_p: 0.95, top_k: 20, seed: 1 }
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn uniform_f64(seed: u64, pos: u64, salt: u64) -> f64 {
    let h = splitmix64(seed ^ pos.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ salt.wrapping_mul(0xd6e8_feb8_6659_fd93));
    ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Convert sorted descending top-k `(vals, ids)` into filtered probabilities `(probs, ids)` with temperature + top_p.
fn filter_probs(vals: &[f32], ids: &[i64], temp: f32, top_p: f32) -> (Vec<f32>, Vec<i64>) {
    let n = vals.len();
    let inv_t = 1.0f32 / temp.max(1e-6);
    let max_v = vals[0];
    let mut probs = Vec::with_capacity(n);
    let mut sum = 0.0f64;
    for &v in vals {
        let e = (((v - max_v) * inv_t) as f64).exp();
        probs.push(e as f32);
        sum += e;
    }
    let inv_s = (1.0 / sum) as f32;
    for p in &mut probs { *p *= inv_s; }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &p in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p { break; }
        }
        probs.truncate(keep);
        let s: f32 = probs.iter().sum();
        if s > 0.0 {
            for p in &mut probs { *p /= s; }
        }
        return (probs, ids[..keep].to_vec());
    }
    (probs, ids.to_vec())
}

fn draw_cat(probs: &[f32], ids: &[i64], u: f64) -> i64 {
    let mut cum = 0.0f64;
    for (&p, &id) in probs.iter().zip(ids) {
        cum += p as f64;
        if u < cum { return id; }
    }
    *ids.last().unwrap()
}

/// Sample one token from a `[1, VOCAB]` logits tensor.
pub fn sample_one(logits: &Tensor, params: SampleParams, pos: u64) -> i64 {
    if params.temperature <= 0.0 {
        return i64::try_from(logits.argmax(-1, false).to_device(Device::Cpu).get(0)).unwrap();
    }
    let k = if params.top_k > 0 { params.top_k } else { 256 }.min(logits.size()[1]);
    let (tv, ti) = logits.topk(k, -1, true, true);
    let vals: Vec<f32> = Vec::try_from(tv.to_device(Device::Cpu).view([-1])).unwrap();
    let ids: Vec<i64> = Vec::try_from(ti.to_device(Device::Cpu).view([-1])).unwrap();
    let (probs, fids) = filter_probs(&vals, &ids, params.temperature, params.top_p);
    draw_cat(&probs, &fids, uniform_f64(params.seed, pos, 1))
}

/// Exact speculative verification of `drafts` (length `k`) against target `logits [k+1, VOCAB]`.
/// Returns `(accepted_drafts: usize, emitted_tokens: Vec<i64>)` where `emitted_tokens` has length `accepted_drafts + 1`
/// (the accepted draft tokens followed by the bonus/corrected token).
pub fn verify_drafts(logits: &Tensor, drafts: &[i64], params: SampleParams, pos0: u64) -> (usize, Vec<i64>) {
    let k = drafts.len();
    assert_eq!(logits.size()[0], (k + 1) as i64);

    if params.temperature <= 0.0 {
        let picks: Vec<i64> = Vec::try_from(logits.argmax(-1, false).to_device(Device::Cpu)).unwrap();
        let mut out = Vec::with_capacity(k + 1);
        for i in 0..k {
            if picks[i] == drafts[i] {
                out.push(drafts[i]);
            } else {
                out.push(picks[i]);
                return (i, out);
            }
        }
        out.push(picks[k]);
        return (k, out);
    }

    // Exact rejection sampling for deterministic drafter q = 1_{d_i}:
    // Accept d_i with prob p(d_i); on reject sample from residual p(v)/(1 - p(d_i)) for v != d_i.
    // Marginal output distribution is 100% EXACT target distribution p(v)!
    let tk = if params.top_k > 0 { params.top_k } else { 256 }.min(logits.size()[1]);
    let (tv, ti) = logits.topk(tk, -1, true, true);
    let vals_all: Vec<f32> = Vec::try_from(tv.to_device(Device::Cpu).contiguous().view([-1])).unwrap();
    let ids_all: Vec<i64> = Vec::try_from(ti.to_device(Device::Cpu).contiguous().view([-1])).unwrap();
    let stride = tk as usize;

    let mut out = Vec::with_capacity(k + 1);
    for i in 0..k {
        let vs = &vals_all[i * stride..(i + 1) * stride];
        let is = &ids_all[i * stride..(i + 1) * stride];
        let (mut probs, fids) = filter_probs(vs, is, params.temperature, params.top_p);
        let d = drafts[i];
        let hit = fids.iter().position(|&id| id == d);
        let p_d = hit.map_or(0.0f64, |j| probs[j] as f64);
        let u = uniform_f64(params.seed, pos0 + i as u64, 1);
        if u < p_d {
            out.push(d);
        } else {
            // Sample from residual (target with d zeroed out)
            if let Some(j) = hit {
                probs[j] = 0.0;
                let rem: f32 = probs.iter().sum();
                if rem > 0.0 {
                    for p in &mut probs { *p /= rem; }
                } else {
                    probs[j] = 1.0; // degenerate p_d == 1.0 edge case
                }
            }
            let u2 = uniform_f64(params.seed, pos0 + i as u64, 2);
            out.push(draw_cat(&probs, &fids, u2));
            return (i, out);
        }
    }
    // All k drafts accepted -> sample bonus token from row k
    let vs = &vals_all[k * stride..(k + 1) * stride];
    let is = &ids_all[k * stride..(k + 1) * stride];
    let (probs, fids) = filter_probs(vs, is, params.temperature, params.top_p);
    let bonus = draw_cat(&probs, &fids, uniform_f64(params.seed, pos0 + k as u64, 1));
    out.push(bonus);
    (k, out)
}

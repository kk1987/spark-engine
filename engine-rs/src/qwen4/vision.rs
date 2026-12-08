//! Qwen4-35B-A3B vision tower (`qwen4_moe_vision`: 27 ViT blocks of 1152, 16 heads, 2D axial RoPE, learned 48x48 position
//! grid resampled per image, 2x2 patch merger to the 2048-wide text embedding), run with libtorch ops from the checkpoint's
//! own BF16 weights (`model.visual.*`, the same in the BF16, FP8 and RadixArk NVFP4 repositories).
//!
//! The architecture is Qwen3.8-Flash-Next's (crate::qwen::vision, whose prompt plumbing this module reuses: salted
//! placeholders, the request's "mm" items, mRoPE positions, canvas reads). Differences: the linears are the official BF16
//! weights instead of EXL3 6-bit, widened to FP32 per call (exact; FP32 matmuls without TF32), attention is fp16 flash
//! (QWEN4_VIS_ATT=f32: FP32), the merger ends at 2048, and the pixels are normalized as the official processor does
//! ((x - 127.5) / 127.5 in float32).
//! QWEN4_VISION=1 loads it (0.83 GiB of BF16 weights).
use crate::qwen::vision::{read_frames, MmItem};
use super::load::Checkpoint;
use std::collections::HashMap;
use tch::{Device, Kind, Tensor};

pub use crate::qwen::vision::{parse_items, rope_positions, validate, vocab_id};

pub fn enabled() -> bool { std::env::var("QWEN4_VISION").as_deref() == Ok("1") }

/// QWEN4_VIS_ATT (read per call): "f16" (default: flash attention on fp16 q / k / v) or "f32" (exact). 2026-12-08,
/// a 2048x1536 image (3072 tokens, `qwen4-vision-probe`): 3.7 s -> 1.8 s, merged rows against FP32 relL2 0.0017, worst
/// row cos 0.9993. Rounding the linears' activations to bf16 as well (1.1 s) gave a worst row cos of 0.78, so the
/// linears stay FP32.
fn att_half() -> bool { std::env::var("QWEN4_VIS_ATT").as_deref() != Ok("f32") }

/// A linear with bias: BF16 weight [N, K] as stored, FP32 bias.
struct Lin { w: Tensor, b: Tensor }

impl Lin {
    fn load(ck: &Checkpoint, key: &str) -> Self {
        Lin { w: ck.get(&format!("{key}.weight")).to_kind(Kind::BFloat16).contiguous(),
              b: ck.get(&format!("{key}.bias")).to_kind(Kind::Float).contiguous() }
    }
    /// x [M, K] fp32 -> [M, N] fp32 (the BF16 weight widened, exact).
    fn fwd(&self, x: &Tensor) -> Tensor {
        x.matmul(&self.w.to_kind(Kind::Float).tr()) + &self.b
    }
}

struct VBlock { n1w: Tensor, n1b: Tensor, qkv: Lin, proj: Lin, n2w: Tensor, n2b: Tensor, fc1: Lin, fc2: Lin }

pub struct Vision {
    hidden: i64, heads: i64, patch: i64, merge: i64, tps: i64, side: i64, pub out: i64,
    pe_w: Tensor, pe_b: Tensor, pos: Tensor, blocks: Vec<VBlock>,
    mn_w: Tensor, mn_b: Tensor, m_fc1: Lin, m_fc2: Lin,
    inv_freq: Tensor, pub dev: Device,
}

fn f32t(t: Tensor) -> Tensor { t.to_kind(Kind::Float).contiguous() }

impl Vision {
    pub fn load(ck: &Checkpoint) -> Self {
        let t0 = std::time::Instant::now();
        let vc = &ck.cfg["vision_config"];
        let num = |k: &str, d: f64| vc.get(k).and_then(|x| x.as_f64()).unwrap_or(d);
        let (hidden, heads, depth) = (num("hidden_size", 1152.) as i64, num("num_heads", 16.) as i64, num("depth", 27.) as usize);
        let (patch, merge, tps) = (num("patch_size", 16.) as i64, num("spatial_merge_size", 2.) as i64, num("temporal_patch_size", 2.) as i64);
        let out = num("out_hidden_size", 2048.) as i64;
        let side = (num("num_position_embeddings", 2304.)).sqrt() as i64;
        assert!(vc.get("deepstack_visual_indexes").and_then(|v| v.as_array()).map_or(true, |a| a.is_empty()),
                "qwen4 vision: deepstack layers are not supported");
        let theta = vc.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(|x| x.as_f64()).unwrap_or(10000.);
        let g = |n: &str| ck.get(&format!("model.visual.{n}"));
        let l = |n: &str| Lin::load(ck, &format!("model.visual.{n}"));
        let pe = g("patch_embed.proj.weight");
        assert_eq!(pe.size(), [hidden, 3, tps, patch, patch], "patch_embed shape");
        let pe_w = f32t(pe.reshape([hidden, 3 * tps * patch * patch]));
        let blocks = (0..depth).map(|i| {
            let b = |n: &str| f32t(g(&format!("blocks.{i}.{n}")));
            VBlock { n1w: b("norm1.weight"), n1b: b("norm1.bias"), qkv: l(&format!("blocks.{i}.attn.qkv")), proj: l(&format!("blocks.{i}.attn.proj")),
                     n2w: b("norm2.weight"), n2b: b("norm2.bias"), fc1: l(&format!("blocks.{i}.mlp.linear_fc1")), fc2: l(&format!("blocks.{i}.mlp.linear_fc2")) }
        }).collect();
        let dev = Device::Cuda(0);
        // axial rope (as qwen::vision): inv_freq = 1 / theta^(arange(0, spatial, 2) / spatial), spatial = head_dim / 2
        let spatial = hidden / heads / 2;
        let ex = Tensor::arange_start_step(0, spatial, 2, (Kind::Float, dev)) / (spatial as f64);
        let inv_freq = Tensor::from(theta).to_kind(Kind::Float).to_device(dev).pow(&ex).reciprocal();
        let v = Vision { hidden, heads, patch, merge, tps, side, out, pe_w, pe_b: f32t(g("patch_embed.proj.bias")), pos: f32t(g("pos_embed.weight")), blocks,
                         mn_w: f32t(g("merger.norm.weight")), mn_b: f32t(g("merger.norm.bias")), m_fc1: l("merger.linear_fc1"), m_fc2: l("merger.linear_fc2"),
                         inv_freq, dev };
        tch::Cuda::synchronize(0);
        eprintln!("[qwen4-vision] tower loaded in {:.1}s: depth {depth}, hidden {hidden}, heads {heads}, out {out}, rope theta {theta}",
                  t0.elapsed().as_secs_f64());
        v
    }

    /// Canvas (uint8 [F, H, W, 3] on the device; F = 1 for an image, 2 G for G video groups) -> patch rows [G*gh*gw,
    /// 3*2*16*16] fp32 in the processor's merge-major order, (x - 127.5) / 127.5, an image duplicated in time.
    pub fn pixels(&self, canvas: &Tensor) -> (Tensor, i64, i64, i64) {
        let s = canvas.size();
        let (f, h, w) = (s[0], s[1], s[2]);
        let (p, m, t) = (self.patch, self.merge, self.tps);
        assert!(h % (p * m) == 0 && w % (p * m) == 0, "canvas {h}x{w} not aligned to {}", p * m);
        let x = (canvas.to_kind(Kind::Float) - 127.5) / 127.5;
        let x = x.permute([0, 3, 1, 2]);
        let (g, x) = if f == 1 { (1, x.unsqueeze(0).expand([1, t, 3, h, w], false)) } else {
            assert_eq!(f % t, 0, "video frames must be a multiple of the temporal patch");
            (f / t, x.reshape([f / t, t, 3, h, w]))
        };
        let (gh, gw) = (h / p, w / p);
        let x = x.reshape([g, t, 3, gh / m, m, p, gw / m, m, p]).permute([0, 3, 6, 4, 7, 2, 1, 5, 8]).reshape([g * gh * gw, 3 * t * p * p]);
        (x.contiguous(), g, gh, gw)
    }

    fn coords(&self, gh: i64, gw: i64) -> Vec<(i64, i64)> {
        let m = self.merge;
        let mut v = Vec::with_capacity((gh * gw) as usize);
        for br in 0..gh / m { for bc in 0..gw / m { for ir in 0..m { for ic in 0..m { v.push((br * m + ir, bc * m + ic)); } } } }
        v
    }

    /// The learned position grid resampled to gh x gw (bilinear, align_corners), merge-major rows [gh*gw, hidden].
    fn pos_embed(&self, gh: i64, gw: i64) -> Tensor {
        let side = self.side;
        let taps = |i: i64, size: i64| -> [(i64, f32); 2] {
            let src = i as f32 * (side - 1) as f32 / ((size - 1).max(1)) as f32;
            let fl = src.floor();
            let t = |o: i64| (((fl as i64) + o).clamp(0, side - 1), (1.0 - (src - fl - o as f32).abs()).max(0.0));
            [t(0), t(1)]
        };
        let (mut idx, mut wt) = (Vec::new(), Vec::new());
        for (r, c) in self.coords(gh, gw) {
            let (hr, hc) = (taps(r, gh), taps(c, gw));
            for &(ti, wi) in &hr { for &(tj, wj) in &hc { idx.push(ti * side + tj); wt.push(wi * wj); } }
        }
        let n = gh * gw;
        let idx = Tensor::from_slice(&idx).to_device(self.dev);
        let wt = Tensor::from_slice(&wt).to_device(self.dev).view([n, 4, 1]);
        (self.pos.index_select(0, &idx).view([n, 4, self.hidden]) * wt).sum_dim_intlist(&[1i64][..], false, Kind::Float)
    }

    fn rope(&self, gh: i64, gw: i64) -> (Tensor, Tensor) {
        let (hs, ws): (Vec<f32>, Vec<f32>) = self.coords(gh, gw).into_iter().map(|(r, c)| (r as f32, c as f32)).unzip();
        let hp = Tensor::from_slice(&hs).to_device(self.dev).unsqueeze(1) * self.inv_freq.unsqueeze(0);
        let wp = Tensor::from_slice(&ws).to_device(self.dev).unsqueeze(1) * self.inv_freq.unsqueeze(0);
        let hw = Tensor::cat(&[hp, wp], 1);
        let full = Tensor::cat(&[&hw, &hw], 1);
        (full.cos(), full.sin())
    }

    fn rotate(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Tensor {
        let d = x.size()[2];
        let (x1, x2) = (x.narrow(2, 0, d / 2), x.narrow(2, d / 2, d / 2));
        let rot = Tensor::cat(&[x2.neg(), x1], 2);
        x * cos.unsqueeze(1) + rot * sin.unsqueeze(1)
    }

    /// `g` segments of grid gh x gw: patch rows -> merged tokens [g*gh*gw/4, out] fp32.
    pub fn forward(&self, px: &Tensor, g: i64, gh: i64, gw: i64) -> Tensor {
        let _ng = tch::no_grad_guard();
        let n = gh * gw;
        let rows = g * n;
        let (heads, hd) = (self.heads, self.hidden / self.heads);
        let mut x = px.matmul(&self.pe_w.tr()) + &self.pe_b;
        let pe = self.pos_embed(gh, gw);
        x += if g > 1 { pe.repeat([g, 1]) } else { pe };
        let (cos, sin) = self.rope(gh, gw);
        let (cos, sin) = if g > 1 { (cos.repeat([g, 1]), sin.repeat([g, 1])) } else { (cos, sin) };
        let scale = (hd as f64).powf(-0.5);
        // row blocks bound the FP32 intermediates of large images (qkv / MLP of 65536 patch rows are ~1 GiB each)
        const BLK: i64 = 8192;
        let blocks = |f: &mut dyn FnMut(i64, i64)| { let mut r0 = 0; while r0 < rows { let nr = (rows - r0).min(BLK); f(r0, nr); r0 += nr; } };
        for b in &self.blocks {
            let ak = if att_half() { Kind::Half } else { Kind::Float };
            let q = Tensor::empty([rows, heads, hd], (ak, self.dev));
            let k = Tensor::empty([rows, heads, hd], (ak, self.dev));
            let v = Tensor::empty([rows, heads, hd], (ak, self.dev));
            blocks(&mut |r0, nr| {
                let h = x.narrow(0, r0, nr).layer_norm([self.hidden], Some(&b.n1w), Some(&b.n1b), 1e-6, false);
                let qkv = b.qkv.fwd(&h).view([nr, 3, heads, hd]);
                let (c, sn) = (cos.narrow(0, r0, nr), sin.narrow(0, r0, nr));
                q.narrow(0, r0, nr).copy_(&Self::rotate(&qkv.select(1, 0), &c, &sn));
                k.narrow(0, r0, nr).copy_(&Self::rotate(&qkv.select(1, 1), &c, &sn));
                v.narrow(0, r0, nr).copy_(&qkv.select(1, 2));
            });
            // non-causal attention inside each segment, FP32 (memory-efficient kernel)
            let seg = |t: &Tensor| t.view([g, n, heads, hd]).transpose(1, 2).contiguous();
            let o = Tensor::scaled_dot_product_attention(&seg(&q), &seg(&k), &seg(&v), None::<Tensor>, 0.0, false, scale, false);
            drop((q, k, v));
            let o = o.transpose(1, 2).reshape([rows, self.hidden]).to_kind(Kind::Float);
            blocks(&mut |r0, nr| {
                let mut xb = x.narrow(0, r0, nr);
                xb += b.proj.fwd(&o.narrow(0, r0, nr));
                let h = xb.layer_norm([self.hidden], Some(&b.n2w), Some(&b.n2b), 1e-6, false);
                let a = b.fc1.fwd(&h).gelu("tanh");
                xb += b.fc2.fwd(&a);
            });
        }
        let x = x.layer_norm([self.hidden], Some(&self.mn_w), Some(&self.mn_b), 1e-6, false).reshape([rows / 4, 4 * self.hidden]);
        let x = self.m_fc1.fwd(&x).gelu("none");
        self.m_fc2.fwd(&x)
    }
}

/// Per-request encoder state: segments encoded ahead of the prefill chunks that consume them.
pub struct MmState { pub items: Vec<MmItem>, done: HashMap<(usize, usize), Tensor>, pub encode_ms: f64, pub encoded_tokens: usize }

impl MmState {
    pub fn new(items: Vec<MmItem>) -> Self { MmState { items, done: HashMap::new(), encode_ms: 0.0, encoded_tokens: 0 } }

    /// Encode every segment that intersects the prompt range [begin, end) and is not cached yet; return (rows of the range
    /// that are placeholders, relative to begin; their embeddings [k, out] fp32) in position order. Consumed segments
    /// are released.
    pub fn chunk_rows(&mut self, vision: &Vision, begin: usize, end: usize) -> Option<(Vec<i64>, Tensor)> {
        let t0 = std::time::Instant::now();
        let enc0 = self.encoded_tokens;
        let mut pieces: Vec<(usize, Tensor)> = Vec::new();
        for (ii, it) in self.items.iter().enumerate() {
            let need: Vec<usize> = (0..it.segments.len())
                .filter(|&si| { let (p, l, _) = it.segments[si]; p < end && p + l > begin && !self.done.contains_key(&(ii, si)) }).collect();
            if !need.is_empty() {
                let per = (it.height / 16) * (it.width / 16);
                let batch = if it.video { ((16384 / per).max(1)) as usize } else { 1 };
                for group in need.chunks(batch) {
                    let canvas = read_frames(it, &group.iter().map(|&si| it.segments[si].2).collect::<Vec<_>>(), vision.dev);
                    let (px, g, gh, gw) = vision.pixels(&canvas);
                    let y = vision.forward(&px, g, gh, gw);
                    tch::Cuda::synchronize(0);      // encode_ms is GPU time, not launch time
                    let tok = gh * gw / 4;
                    for (k, &si) in group.iter().enumerate() { self.done.insert((ii, si), y.narrow(0, k as i64 * tok, tok)); }
                    self.encoded_tokens += group.len() * tok as usize;
                }
            }
            for (si, &(p, l, _)) in it.segments.iter().enumerate() {
                if p < end && p + l > begin {
                    let (lo, hi) = (p.max(begin), (p + l).min(end));
                    pieces.push((lo, self.done[&(ii, si)].narrow(0, (lo - p) as i64, (hi - lo) as i64)));
                }
            }
        }
        // unified memory: hand large encodes' cached blocks back to the driver, or they stay out of MemAvailable
        if self.encoded_tokens > enc0 + 4096 {
            extern "C" { fn rs_empty_cache(); }
            tch::Cuda::synchronize(0);
            unsafe { rs_empty_cache(); }
        }
        let items = &self.items;
        self.done.retain(|&(ii, si), _| { let (p, l, _) = items[ii].segments[si]; p + l > end });
        if pieces.is_empty() { return None; }
        pieces.sort_by_key(|p| p.0);
        let rows: Vec<i64> = pieces.iter().flat_map(|(lo, t)| (0..t.size()[0]).map(move |k| (*lo - begin) as i64 + k)).collect();
        let emb = Tensor::cat(&pieces.into_iter().map(|p| p.1).collect::<Vec<_>>(), 0);
        self.encode_ms += t0.elapsed().as_secs_f64() * 1e3;
        Some((rows, emb))
    }
}

/// `qwen4-vision-probe <model_dir> <canvas.u8> <height> <width>`: encode one uint8 RGB canvas with FP32 attention and with
/// QWEN4_VIS_ATT=f16, print the forward times and how far the f16 embeddings are from the FP32 ones.
pub fn probe(dir: &std::path::Path, canvas: &str, h: i64, w: i64) {
    let _g = tch::no_grad_guard();
    let ck = Checkpoint::open(dir, Device::Cuda(0));
    let v = Vision::load(&ck);
    let it = MmItem { path: canvas.into(), frames: 1, height: h, width: w, video: false, segments: vec![] };
    let (px, g, gh, gw) = v.pixels(&read_frames(&it, &[0], v.dev));
    let mut run = |mode: &str| {
        std::env::set_var("QWEN4_VIS_ATT", mode);
        let _ = v.forward(&px, g, gh, gw);
        tch::Cuda::synchronize(0);
        let t0 = std::time::Instant::now();
        let y = v.forward(&px, g, gh, gw);
        tch::Cuda::synchronize(0);
        eprintln!("[qwen4-vision-probe] {h}x{w} ({} tokens) att {mode}: {:.1} ms", y.size()[0], t0.elapsed().as_secs_f64() * 1e3);
        y
    };
    let a = run("f32");
    let b = run("f16");
    let rel = (&b - &a).norm().double_value(&[]) / a.norm().double_value(&[]);
    let cos = (&a * &b).sum_dim_intlist(&[1i64][..], false, Kind::Float) / (a.norm_scalaropt_dim(2, &[1i64][..], false) * b.norm_scalaropt_dim(2, &[1i64][..], false));
    eprintln!("[qwen4-vision-probe] f16 vs f32: relL2 {rel:.5}, worst row cos {:.5}, mean row cos {:.6}",
              cos.min().double_value(&[]), cos.mean(Kind::Float).double_value(&[]));
}

//! `qwen4-serve <model_dir> <socket>`: single-GPU serving loop for Qwen4-35B-A3B
//! with CUDA-graph DFlash2 speculative decoding, exact temperature/top_k/top_p sampling,
//! and fast in-GPU prompt checkpoints for multi-turn agent prefix reuse.
use super::dflash::{DFlash, DfState};
use super::graph::Q4Decoder;
use super::model::{LayerState, Model, Seq, EOS, IM_END};
use super::spec::{self, SampleParams};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::mpsc;
use std::time::Instant;
use tch::{Device, Tensor};

const IM_START: i64 = 248045;

fn env_i64(k: &str, d: i64) -> i64 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// Snapshot of recurrent / non-KV states at a prompt boundary (`<|im_start|>`) for O(1) prefix reuse.
struct Ckpt {
    ids: Vec<i64>,
    gdn_s: Vec<Tensor>,
    gdn_conv: Vec<Tensor>,
    qsa_ring: Vec<Tensor>,
    ple_win: Tensor,
    df_st: Option<DfState>,
}

impl Ckpt {
    fn capture(seq: &Seq, df_st: Option<&DfState>) -> Self {
        let mut gdn_s = Vec::new();
        let mut gdn_conv = Vec::new();
        let mut qsa_ring = Vec::new();
        for st in &seq.states {
            match st {
                LayerState::Gdn { s, conv } => { gdn_s.push(s.copy()); gdn_conv.push(conv.copy()); }
                LayerState::Qsa { ring, .. } => { qsa_ring.push(ring.copy()); }
            }
        }
        let df_copy = df_st.map(|d| { let c = DfState::new(); c.copy_from(d); c });
        Ckpt { ids: seq.tokens.clone(), gdn_s, gdn_conv, qsa_ring, ple_win: seq.ple_win.copy(), df_st: df_copy }
    }

    fn restore(&self, seq: &mut Seq, df_st: Option<&DfState>) {
        let (mut gi, mut qi) = (0usize, 0usize);
        for st in &mut seq.states {
            match st {
                LayerState::Gdn { s, conv } => {
                    s.copy_(&self.gdn_s[gi]);
                    conv.copy_(&self.gdn_conv[gi]);
                    gi += 1;
                }
                LayerState::Qsa { ring, .. } => {
                    ring.copy_(&self.qsa_ring[qi]);
                    qi += 1;
                }
            }
        }
        seq.ple_win.copy_(&self.ple_win);
        seq.pos = self.ids.len() as i64;
        seq.tokens = self.ids.clone();
        if let (Some(dst), Some(src)) = (df_st, &self.df_st) {
            dst.copy_from(src);
        }
    }
}

struct Store {
    seq: Seq,
    df_st: Option<DfState>,
    dec: Q4Decoder,
    ckpt: Option<Ckpt>,
    used: u64,
}

struct Req {
    id: Value,
    prompt: Vec<i64>,
    max_new: usize,
    stop_ids: Vec<i64>,
    params: SampleParams,
    t_queue: Instant,
}

struct Conn(std::sync::Arc<std::sync::Mutex<Option<UnixStream>>>);
fn write_line(conn: &mut Conn, v: &Value) {
    if let Some(s) = conn.0.lock().unwrap().as_mut() {
        let _ = s.write_all(format!("{v}\n").as_bytes());
    }
}

fn find_ckpt_boundary(prompt: &[i64], min_len: usize) -> Option<usize> {
    if prompt.len() < min_len + 8 { return None; }
    // Last <|im_start|> before the final assistant generation prompt (e.g. ...<|im_end|>\n<|im_start|>assistant\n<think>)
    let mut pos = prompt.len().saturating_sub(1);
    while pos > min_len {
        if prompt[pos] == IM_START {
            return Some(pos);
        }
        pos -= 1;
    }
    None
}

pub fn serve(dir: &Path, socket: &Path) {
    let _guard = tch::no_grad_guard();
    let k = env_i64("QWEN4_DFLASH_K", 3).clamp(0, 7) as usize;
    let dflash_dir = std::env::var("QWEN4_DFLASH_MODEL").ok().filter(|s| !s.is_empty() && s != "none");
    let n_stores = env_i64("QWEN4_SERVE_STORES", 1).clamp(1, 4) as usize;
    let total_kv = (env_i64("QWEN4_KV_TOKENS", 262144) / 4).max(1024) * 4;
    let store_cap = (total_kv / n_stores as i64 / 4) * 4;
    let ckpt_min = env_i64("QWEN4_CKPT_MIN", 256) as usize;

    let t0 = Instant::now();
    let m = Model::load(dir);
    let df = if k > 0 {
        dflash_dir.as_deref().map(|p| DFlash::load(Path::new(p), dir))
    } else {
        None
    };
    let eff_k = if df.is_some() { k } else { 0 };
    let pool = m.new_kv_pool(total_kv);

    // Build stores and capture CUDA graphs
    let mut stores: Vec<Store> = Vec::with_capacity(n_stores);
    for i in 0..n_stores {
        let mut seq = m.new_seq_in(&pool, i as i64 * store_cap, store_cap);
        let df_st = df.as_ref().map(|_| DfState::new());
        if i == 0 {
            // Warm up both decode (<=16) and BF16+TC prefill (>32) paths before graph capture
            // so cold cuBLAS/allocator init never penalizes the first user request!
            let warm_pf: Vec<i64> = (0..40).map(|j| [248045, 846, 198, 9419][j & 3]).collect();
            let _ = m.prefill(&mut seq, &warm_pf, 0);
            m.reset(&mut seq);
            let (_, taps) = m.prefill(&mut seq, &[248045, 846, 198, 9419], if df.is_some() { 4 } else { 0 });
            if let (Some(d), Some(st), Some(tp)) = (&df, &df_st, taps) {
                let p0 = Tensor::from_slice(&[0i32]).to_device(Device::Cuda(0));
                d.absorb_dev(st, &tp, &p0, tp.size()[1]);
                let mut b = vec![d.mask_id; eff_k + 1];
                b[0] = 9419;
                let blk = Tensor::from_slice(&b).to_device(Device::Cuda(0));
                let anc = Tensor::from_slice(&[9419i64]).to_device(Device::Cuda(0));
                let p1 = Tensor::from_slice(&[4i32]).to_device(Device::Cuda(0));
                let _ = d.propose_dev(&m, st, &blk, &anc, &p1, eff_k);
                st.reset();
            }
            m.reset(&mut seq);
        }
        let dec = Q4Decoder::capture(&m, &mut seq, df.as_ref().zip(df_st.as_ref()), eff_k);
        stores.push(Store { seq, df_st, dec, ckpt: None, used: 0 });
    }
    tch::Cuda::synchronize(0);
    eprintln!("[qwen4-serve] ready in {:.1}s (KV={} tokens, {} store(s) x {}, DFlash2 k={eff_k}) on {}",
              t0.elapsed().as_secs_f64(), total_kv, n_stores, store_cap, socket.display());

    let _ = std::fs::remove_file(socket);
    let listener = UnixListener::bind(socket).expect("bind socket");
    let (tx, rx) = mpsc::channel::<String>();
    let shared = std::sync::Arc::new(std::sync::Mutex::new(None::<UnixStream>));
    let mut conn = Conn(shared.clone());
    let conn_gen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    {
        let gen = conn_gen.clone();
        std::thread::spawn(move || {
            for s in listener.incoming() {
                let Ok(s) = s else { continue };
                let Ok(rd) = s.try_clone() else { continue };
                let g = gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                *shared.lock().unwrap() = Some(s);
                if g > 1 { let _ = tx.send(format!("{{\"connected\":{g}}}")); }
                let tx = tx.clone();
                std::thread::spawn(move || {
                    for line in BufReader::new(rd).lines() {
                        match line { Ok(l) => { if tx.send(l).is_err() { return; } } Err(_) => break }
                    }
                    let _ = tx.send(format!("{{\"disconnected\":{g}}}"));
                });
            }
        });
    }

    let mut queue: VecDeque<Req> = VecDeque::new();
    let mut tick: u64 = 0;

    loop {
        // Drain incoming messages (blocking when queue is empty)
        loop {
            let line = if queue.is_empty() {
                match rx.recv() { Ok(l) => l, Err(_) => return }
            } else {
                match rx.try_recv() { Ok(l) => l, Err(mpsc::TryRecvError::Empty) => break, Err(_) => return }
            };
            let v: Value = match serde_json::from_str(line.trim()) {
                Ok(v) => v,
                Err(e) => { write_line(&mut conn, &json!({"done": true, "error": format!("bad json: {e}")})); continue; }
            };
            if v.get("shutdown").is_some() { return; }
            if v.get("connected").is_some() || v.get("disconnected").is_some() {
                queue.clear();
                continue;
            }
            if let Some(c) = v.get("cancel") {
                queue.retain(|q| {
                    if &q.id == c {
                        write_line(&mut conn, &json!({"id": c, "done": true, "cancelled": true, "token_ids": []}));
                        false
                    } else { true }
                });
                continue;
            }
            if v.get("stats").and_then(|x| x.as_bool()) == Some(true) {
                let used = stores.iter().map(|s| s.seq.pos).sum::<i64>();
                write_line(&mut conn, &json!({
                    "id": v["id"], "done": true,
                    "stats": {
                        "kv_budget_tokens": total_kv,
                        "kv_used_tokens": used,
                        "kv_active_tokens": 0,
                        "dflash_k": eff_k,
                    },
                    "kv_budget_tokens": total_kv,
                    "kv_used_tokens": used,
                    "kv_active_tokens": 0, "dflash_k": eff_k,
                }));
                continue;
            }
            let id = v["id"].clone();
            let prompt: Vec<i64> = v["prompt_ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_i64()).collect()).unwrap_or_default();
            let max_new = v["max_new"].as_u64().unwrap_or(1024) as usize;
            let mut stop_ids: Vec<i64> = v["stop_token_ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_i64()).collect()).unwrap_or_default();
            if !stop_ids.contains(&EOS) { stop_ids.push(EOS); }
            if !stop_ids.contains(&IM_END) { stop_ids.push(IM_END); }
            let temp = v["temperature"].as_f64().unwrap_or(1.0) as f32;
            let top_p = v["top_p"].as_f64().unwrap_or(0.95) as f32;
            let top_k = v["top_k"].as_i64().unwrap_or(20);
            let seed = v["seed"].as_u64().unwrap_or(1);
            if prompt.is_empty() || (prompt.len() + max_new) as i64 >= store_cap - 16 {
                write_line(&mut conn, &json!({
                    "id": id, "done": true,
                    "error": format!("prompt({}) + max_new({}) exceeds store capacity {}", prompt.len(), max_new, store_cap - 16),
                }));
                continue;
            }
            write_line(&mut conn, &json!({"id": id, "queued": true}));
            queue.push_back(Req { id, prompt, max_new, stop_ids, params: SampleParams { temperature: temp, top_p, top_k, seed }, t_queue: Instant::now() });
        }

        let Some(req) = queue.pop_front() else { continue };
        tick += 1;
        let t_start = Instant::now();
        let queue_ms = (t_start - req.t_queue).as_secs_f64() * 1000.0;

        // Pick best store by longest reusable prefix (exact full history OR saved prompt checkpoint), else LRU
        let mut best_si = 0usize;
        let mut best_hit = 0usize;
        let mut use_ckpt = false;
        let mut best_lru = u64::MAX;
        for (si, st) in stores.iter().enumerate() {
            // Exact extension of live history (must leave >= 1 token to prefill so we get logits)
            if !st.seq.tokens.is_empty() && st.seq.tokens.len() < req.prompt.len() && req.prompt.starts_with(&st.seq.tokens) {
                if st.seq.tokens.len() > best_hit {
                    best_hit = st.seq.tokens.len();
                    best_si = si;
                    use_ckpt = false;
                }
            }
            if let Some(ck) = &st.ckpt {
                if !ck.ids.is_empty() && ck.ids.len() < req.prompt.len() && req.prompt.starts_with(&ck.ids) {
                    if ck.ids.len() > best_hit {
                        best_hit = ck.ids.len();
                        best_si = si;
                        use_ckpt = true;
                    }
                }
            }
            if best_hit == 0 && st.used < best_lru {
                best_lru = st.used;
                best_si = si;
            }
        }

        let st = &mut stores[best_si];
        st.used = tick;
        if best_hit == 0 {
            if st.seq.pos > 0 || !st.seq.tokens.is_empty() {
                m.reset(&mut st.seq);
            }
            if let Some(d) = &st.df_st { d.reset(); }
            st.ckpt = None;
        } else if use_ckpt {
            let ck = st.ckpt.as_ref().unwrap();
            m.gdn_discard(&st.seq);
            ck.restore(&mut st.seq, st.df_st.as_ref());
        } else {
            m.gdn_flush(&st.seq);
        }

        // Prefill the uncached suffix; if there is a <|im_start|> boundary ahead, pause there to save a Ckpt!
        let t_pf = Instant::now();
        let mut cur_off = best_hit;
        let ckpt_at = find_ckpt_boundary(&req.prompt, ckpt_min).filter(|&b| b > cur_off && b < req.prompt.len());
        if let Some(b) = ckpt_at {
            let (_, taps1) = m.prefill(&mut st.seq, &req.prompt[cur_off..b], if df.is_some() { 2048 } else { 0 });
            if let (Some(d), Some(dfs), Some(tp)) = (&df, &st.df_st, taps1) {
                let n = tp.size()[1];
                let p0 = Tensor::from_slice(&[(b as i64 - n) as i32]).to_device(Device::Cuda(0));
                d.absorb_dev(dfs, &tp, &p0, n);
            }
            st.ckpt = Some(Ckpt::capture(&st.seq, st.df_st.as_ref()));
            cur_off = b;
        }
        let suffix = &req.prompt[cur_off..];
        let (logits, taps2) = m.prefill(&mut st.seq, suffix, if df.is_some() { 2048 } else { 0 });
        let first = spec::sample_one(&logits, req.params, st.seq.pos as u64);
        tch::Cuda::synchronize(0);
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        let mut out = Vec::with_capacity(req.max_new.min(4096));
        let mut finish_reason = "length";
        let mut cancelled = false;
        let mut rounds = 0usize;
        let mut drafted = 0usize;
        let mut accepted = 0usize;

        let t_dec = Instant::now();
        let mut anchor = first;
        out.push(first);
        write_line(&mut conn, &json!({"id": req.id, "delta": [first]}));

        // Absorb DFlash2 prompt taps AFTER streaming the first token (cuts TTFT on every request!)
        if let (Some(d), Some(dfs), Some(tp)) = (&df, &st.df_st, taps2) {
            let n = tp.size()[1];
            let p0 = Tensor::from_slice(&[(req.prompt.len() as i64 - n) as i32]).to_device(Device::Cuda(0));
            d.absorb_dev(dfs, &tp, &p0, n);
        }

        if req.stop_ids.contains(&first) {
            finish_reason = "stop";
        } else {
            if out.len() < req.max_new {
                let mut drafts = if eff_k > 0 { st.dec.propose(anchor, st.seq.pos) } else { vec![] };
                while out.len() < req.max_new {
                    // Check for cancel / new queued requests without blocking
                    while let Ok(line) = rx.try_recv() {
                        if let Ok(v) = serde_json::from_str::<Value>(line.trim()) {
                            if v.get("shutdown").is_some() { return; }
                            if v.get("connected").is_some() || v.get("disconnected").is_some() {
                                cancelled = true;
                                queue.clear();
                            } else if v.get("cancel").map_or(false, |c| c == &req.id) {
                                cancelled = true;
                            } else if let Some(c) = v.get("cancel") {
                                queue.retain(|q| {
                                    if &q.id == c {
                                        write_line(&mut conn, &json!({"id": c, "done": true, "cancelled": true, "token_ids": []}));
                                        false
                                    } else { true }
                                });
                            } else if v.get("prompt_ids").is_some() {
                                let id2 = v["id"].clone();
                                let pr2: Vec<i64> = v["prompt_ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_i64()).collect()).unwrap_or_default();
                                let mn2 = v["max_new"].as_u64().unwrap_or(1024) as usize;
                                let mut si2: Vec<i64> = v["stop_token_ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_i64()).collect()).unwrap_or_default();
                                if !si2.contains(&EOS) { si2.push(EOS); }
                                if !si2.contains(&IM_END) { si2.push(IM_END); }
                                let p2 = SampleParams {
                                    temperature: v["temperature"].as_f64().unwrap_or(1.0) as f32,
                                    top_p: v["top_p"].as_f64().unwrap_or(0.95) as f32,
                                    top_k: v["top_k"].as_i64().unwrap_or(20),
                                    seed: v["seed"].as_u64().unwrap_or(1),
                                };
                                write_line(&mut conn, &json!({"id": id2, "queued": true}));
                                queue.push_back(Req { id: id2, prompt: pr2, max_new: mn2, stop_ids: si2, params: p2, t_queue: Instant::now() });
                            }
                        }
                    }
                    if cancelled { break; }
                    if st.seq.pos + eff_k as i64 + 2 >= store_cap { finish_reason = "length"; break; }

                    let emitted = if eff_k == 0 {
                        let nxt = st.dec.step_nospec(&m, &mut st.seq, anchor, req.params);
                        rounds += 1;
                        vec![nxt]
                    } else {
                        let (acc, em, next_d) = st.dec.spec_round(&m, &mut st.seq, anchor, &drafts, req.params);
                        rounds += 1;
                        drafted += eff_k;
                        accepted += acc;
                        drafts = next_d;
                        em
                    };

                    let mut delta = Vec::with_capacity(emitted.len());
                    let mut stopped = false;
                    for &tok in &emitted {
                        if out.len() >= req.max_new { break; }
                        out.push(tok);
                        delta.push(tok);
                        anchor = tok;
                        if req.stop_ids.contains(&tok) {
                            finish_reason = "stop";
                            stopped = true;
                            break;
                        }
                    }
                    if !delta.is_empty() {
                        write_line(&mut conn, &json!({"id": req.id, "delta": delta}));
                    }
                    if stopped { break; }
                }
            }
        }
        m.gdn_flush(&st.seq);
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        write_line(&mut conn, &json!({
            "id": req.id,
            "done": true,
            "token_ids": out,
            "finish_reason": if cancelled { "abort" } else { finish_reason },
            "cancelled": cancelled,
            "queue_ms": queue_ms,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "total_ms": total_ms,
            "prefix_hit_tokens": best_hit,
            "rounds": rounds,
            "drafted_tokens": drafted,
            "accepted_drafts": accepted,
            "kv_used_tokens": st.seq.pos,
            "kv_active_tokens": st.seq.pos,
            "kv_budget_tokens": total_kv,
        }));
    }
}

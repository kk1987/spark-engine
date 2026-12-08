//! `qwen4-serve <model_dir> <socket>`: single-GPU serving loop for Qwen4-35B-A3B (the newline-JSON protocol of the GLM
//! serve loop, so serve/qwen4_server.py reuses the OpenAI front end).
//!   request  {"id","prompt_ids","max_new","stop_token_ids","temperature","top_p","top_k","seed","mm"?} | {"cancel":id} | {"id","stats":true}
//!            "mm": the front end's media items (qwen::vision::parse_items); prompt_ids then hold salted placeholders
//!            (QWEN4_VISION=1 loads the vision tower; without it such requests are refused)
//!   replies  {"id","queued":true} | {"id","delta":[ids]} (each round) | {"id","done":true,"token_ids",...timings} | {"id","done":true,"error"}
//! Up to QWEN4_SERVE_STORES requests run at once, one per store; more queue and start in arrival order as stores free
//! up. Each loop turn prefills one piece (PIECE_TOKENS) of the oldest prompt still prefilling, then runs one decode round
//! over every request past its prefill: the CUDA-graph DFlash2 speculative round (QWEN4_DFLASH_K drafts) with exact
//! temperature / top_k / top_p sampling (spec.rs), batched when several decode (one target pass over all their rows,
//! graph.rs BatchDecoder; each request samples as it would alone, so greedy output does not depend on the batch). The
//! request lines are drained every turn, so cancel / stats / shutdown are answered within about two seconds of a long
//! prefill. A piece holds the decoding requests for as long, so while any decode the pieces shrink to
//! PIECE_TOKENS_BUSY.
//! Stores (QWEN4_SERVE_STORES, 1..4, QWEN4_KV_TOKENS / stores positions each) keep their committed history and a prompt
//! checkpoint at the prompt's last <|im_start|> (QWEN4_SERVE_CKPT=0: off; prompts with at least QWEN4_SERVE_CKPT_MIN,
//! default 256, tokens before it), so the next turn of a multi-turn agent only prefills what is new (the recurrent GDN
//! state cannot rewind, so only exact prefixes reuse). A prompt no store holds a prefix of takes the least recently used.
use super::dflash::{DFlash, DfState, DF_WIN};
use super::graph::{BatchDecoder, Q4Decoder};
use super::model::{prefill_macro, LayerState, Model, Seq, EOS, IM_END, IM_START, WARM_PROMPT};
use super::spec::{self, SampleParams};
use super::vision::{self, MmState, Vision};
use crate::qwen::vision::MmItem;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;
use tch::{Device, Tensor};

/// Prompt tokens prefilled between two drains of the request lines (rounded to whole QWEN4_PREFILL_MACRO chunks, so a
/// pieced prefill runs the same chunks as one call): ~2 s at ~4500 tok/s.
const PIECE_TOKENS: i64 = 8192;
/// The piece while other requests decode: they wait for it, ~0.5 s instead of ~2 s, for ~7% slower prefill.
const PIECE_TOKENS_BUSY: usize = 2048;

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
    mm: Vec<MmItem>,
    t_queue: Instant,
}

/// The front end's connection. A new connection replaces it (a front-end restart keeps the engine and its stores); the
/// requests of a replaced or closed connection are dropped.
struct Conn(Arc<Mutex<Option<UnixStream>>>);
impl Conn {
    fn send(&self, v: &Value) {
        if let Some(s) = self.0.lock().unwrap().as_mut() {
            let _ = s.write_all(format!("{v}\n").as_bytes());
        }
    }
}

/// A request line, checked before it is queued: integer prompt ids inside the vocabulary (an id outside it would trip a
/// device assert in the embedding gather and take the engine down), max_new >= 1, and prompt + max_new inside a store
/// (`limit` = store capacity - 16: the draft block and the verify rows past the last token).
fn parse_req(v: &Value, limit: i64, vocab: i64, vision_on: bool) -> Result<Req, String> {
    let ints = |k: &str| -> Result<Vec<i64>, String> {
        match &v[k] {
            Value::Null => Ok(Vec::new()),
            Value::Array(a) => a.iter().map(|x| x.as_i64().ok_or_else(|| format!("{k}: {x} is not an integer"))).collect(),
            x => Err(format!("{k} must be a list of integers, got {x}")),
        }
    };
    let prompt = ints("prompt_ids")?;
    let max_new = match &v["max_new"] { Value::Null => 1024, x => x.as_u64().ok_or_else(|| format!("max_new must be a positive integer, got {x}"))? as usize };
    let mm = vision::parse_items(&v["mm"])?;
    if !mm.is_empty() && !vision_on {
        return Err("image / video input needs the vision tower (QWEN4_VISION=1)".into());
    }
    if mm.is_empty() {
        if let Some(t) = prompt.iter().find(|&&t| t < 0 || t >= vocab) {
            return Err(format!("prompt token id {t} is outside the vocabulary [0, {vocab})"));
        }
    } else {
        vision::validate(&prompt, vocab, &mm)?;
    }
    if prompt.is_empty() || max_new == 0 || (prompt.len() + max_new) as i64 >= limit {
        return Err(format!("invalid request: {} prompt tokens + {max_new} new must be >= 1 each and fit {limit} tokens", prompt.len()));
    }
    let mut stop_ids = ints("stop_token_ids")?;
    for t in [EOS, IM_END] { if !stop_ids.contains(&t) { stop_ids.push(t); } }
    let params = SampleParams {
        temperature: v["temperature"].as_f64().unwrap_or(1.0) as f32,
        top_p: v["top_p"].as_f64().unwrap_or(0.95) as f32,
        top_k: v["top_k"].as_i64().unwrap_or(20),
        seed: v["seed"].as_u64().unwrap_or(0),
    };
    Ok(Req { id: v["id"].clone(), prompt, max_new, stop_ids, params, mm, t_queue: Instant::now() })
}

/// What a request line means for the running requests.
enum Ctl { Go, Cancel(Value), Gone, Shutdown }

/// A running request as the intake sees it: its id, the positions its store holds, and whether it is past its prefill.
struct ActiveView { id: Value, pos: i64, decoding: bool }

/// The request side of the loop: the connection, the queue, and what the stats reply reports.
struct Intake { conn: Conn, conn_gen: Arc<AtomicUsize>, queue: VecDeque<Req>, limit: i64, vocab: i64, total_kv: i64, n_stores: usize, eff_k: usize,
                vision: bool }

impl Intake {
    /// Handle one line from the front end (`active`: the running requests; `held`: the positions all stores hold).
    fn handle(&mut self, line: &str, active: &[ActiveView], held: i64) -> Ctl {
        // An unparsable line has no id to answer to (the reply has none, as in the other serve loops). The front end writes
        // every line with json.dumps, so no request of it waits on such a line; its reader drops replies without a known
        // id, so the error is logged here too.
        let v: Value = match serde_json::from_str(line.trim()) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[qwen4-serve] bad request line ({e}): {:.200}", line.trim());
                self.conn.send(&json!({"done": true, "error": format!("bad json: {e}")}));
                return Ctl::Go;
            }
        };
        if v.get("shutdown").is_some() { return Ctl::Shutdown; }
        // a new front end (or the current one gone): the queued and running requests have no client any more. A stale
        // `disconnected` (the reader thread of a replaced connection) must not touch the new connection's requests.
        let gone = v.get("connected").is_some()
            || v.get("disconnected").and_then(|g| g.as_u64()) == Some(self.conn_gen.load(Ordering::SeqCst) as u64);
        if gone {
            if !self.queue.is_empty() || !active.is_empty() {
                eprintln!("[qwen4-serve] front end reconnected/closed: dropped {} active, {} queued", active.len(), self.queue.len());
            }
            self.queue.clear();
            return if active.is_empty() { Ctl::Go } else { Ctl::Gone };
        }
        if v.get("disconnected").is_some() { return Ctl::Go; }
        if let Some(c) = v.get("cancel") {
            if active.iter().any(|a| &a.id == c) { return Ctl::Cancel(c.clone()); }
            let conn = &self.conn;
            self.queue.retain(|q| {
                if &q.id != c { return true; }
                conn.send(&json!({"id": c, "done": true, "cancelled": true, "token_ids": []}));
                false
            });
            return Ctl::Go;
        }
        if v.get("stats").is_some() {
            // the fields of the front end's /metrics (as GLM's engine reports them); KV in positions held
            let decoding = active.iter().filter(|a| a.decoding).count();
            self.conn.send(&json!({"id": v["id"], "stats": {"running": active.len(), "waiting": self.queue.len(), "decoding": decoding,
                "max_seqs": self.n_stores, "stores": self.n_stores, "max_stores": self.n_stores, "capacity": self.limit, "kv_pool_tokens": self.total_kv,
                "kv_budget_tokens": self.total_kv, "kv_allocated_tokens": held, "kv_used_tokens": held,
                "kv_active_tokens": active.iter().map(|a| a.pos).sum::<i64>(), "batch": self.n_stores > 1 && self.eff_k > 0,
                "dflash_k": self.eff_k, "vision": self.vision}}));
            return Ctl::Go;
        }
        match parse_req(&v, self.limit, self.vocab, self.vision) {
            Ok(r) => { self.conn.send(&json!({"id": r.id, "queued": true})); self.queue.push_back(r); }
            Err(e) => self.conn.send(&json!({"id": v["id"], "done": true, "error": e})),
        }
        Ctl::Go
    }
}

/// Where to checkpoint a prompt: the position of its last `<|im_start|>` when more than `min_len` tokens precede it. With
/// a generation prompt that is the token opening the assistant turn (`...<|im_end|>\n<|im_start|>assistant\n<think>`),
/// so the checkpoint holds everything before the turn being generated: the next request of a multi-turn chat repeats
/// exactly that, while its re-rendered copy of this assistant turn need not match the generated tokens (and so the live
/// history after them).
fn find_ckpt_boundary(prompt: &[i64], min_len: usize) -> Option<usize> {
    if prompt.len() < min_len + 8 { return None; }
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
    let ckpt_min = (std::env::var("QWEN4_SERVE_CKPT").as_deref() != Ok("0")).then(|| env_i64("QWEN4_SERVE_CKPT_MIN", 256).max(0) as usize);

    let t0 = Instant::now();
    let m = Model::load(dir);
    let df = if k > 0 {
        dflash_dir.as_deref().map(|p| DFlash::load(Path::new(p), dir))
    } else {
        None
    };
    let eff_k = df.as_ref().map_or(0, |d| k.min(d.block_size - 1));
    let vis = vision::enabled().then(|| {
        let ck = super::load::Checkpoint::open(dir, Device::Cuda(0));
        let v = Vision::load(&ck);
        // warm the tower's kernels (FP32 GEMM, memory-efficient attention) off the first request
        let (px, g, gh, gw) = v.pixels(&Tensor::zeros([1, 64, 64, 3], (tch::Kind::Uint8, Device::Cuda(0))));
        let _ = v.forward(&px, g, gh, gw);
        v
    });
    let pool = m.new_kv_pool(total_kv);

    // Build stores and capture CUDA graphs
    let mut stores: Vec<Store> = Vec::with_capacity(n_stores);
    for i in 0..n_stores {
        let mut seq = m.new_seq_in(&pool, i as i64 * store_cap, store_cap);
        let df_st = df.as_ref().map(|_| DfState::new());
        if i == 0 {
            // Warm up both decode (<=16) and BF16+TC prefill (>32) paths before graph capture
            // so cuBLAS / allocator initialization does not land on the first request
            let wl = WARM_PROMPT.len();
            let warm_pf: Vec<i64> = (0..40).map(|j| WARM_PROMPT[j % wl]).collect();
            let _ = m.prefill(&mut seq, &warm_pf, 0);
            m.reset(&mut seq);
            let (_, taps) = m.prefill(&mut seq, &WARM_PROMPT, if df.is_some() { wl } else { 0 });
            if let (Some(d), Some(st), Some(tp)) = (&df, &df_st, taps) {
                let p0 = Tensor::from_slice(&[0i32]).to_device(Device::Cuda(0));
                d.absorb_dev(st, &tp, &p0, tp.size()[1]);
                let mut b = vec![d.mask_id; eff_k + 1];
                b[0] = WARM_PROMPT[wl - 1];
                let blk = Tensor::from_slice(&b).to_device(Device::Cuda(0));
                let anc = Tensor::from_slice(&[WARM_PROMPT[wl - 1]]).to_device(Device::Cuda(0));
                let p1 = Tensor::from_slice(&[wl as i32]).to_device(Device::Cuda(0));
                let _ = d.propose_dev(&m, st, &blk, &anc, &p1, eff_k);
                st.reset();
            }
            m.reset(&mut seq);
        }
        let dec = Q4Decoder::capture(&m, &mut seq, df.as_ref().zip(df_st.as_ref()), eff_k);
        stores.push(Store { seq, df_st, dec, ckpt: None, used: 0 });
    }
    // batched verify / commit graphs, one per set of two or more stores (indexed by the set's bit mask)
    let tb = Instant::now();
    let mut batch: Vec<Option<BatchDecoder>> = (0..1usize << n_stores).map(|_| None).collect();
    if eff_k > 0 && n_stores >= 2 {
        for mask in 1..1usize << n_stores {
            if mask.count_ones() < 2 { continue; }
            let members: Vec<usize> = (0..n_stores).filter(|i| mask >> i & 1 == 1).collect();
            let mut seqs: Vec<&mut Seq> = Vec::with_capacity(members.len());
            let mut decs: Vec<&Q4Decoder> = Vec::with_capacity(members.len());
            let mut sts: Vec<&DfState> = Vec::with_capacity(members.len());
            for st in stores.iter_mut().enumerate().filter(|(si, _)| mask >> si & 1 == 1).map(|(_, st)| st) {
                seqs.push(&mut st.seq);
                decs.push(&st.dec);
                sts.push(st.df_st.as_ref().expect("DFlash2 state"));
            }
            let d = df.as_ref().expect("eff_k > 0 requires DFlash2");
            batch[mask] = Some(BatchDecoder::capture(&m, d, &mut seqs, &decs, &sts, members, eff_k));
        }
        eprintln!("[qwen4-serve] batched decode: {} store sets captured in {:.1}s", (1usize << n_stores) - n_stores - 1,
                  tb.elapsed().as_secs_f64());
    }
    tch::Cuda::synchronize(0);

    let _ = std::fs::remove_file(socket);
    let listener = UnixListener::bind(socket).expect("bind socket");
    // start-qwen4.sh waits for this line and passes max_len (prompt + output of one request) to the front end
    eprintln!("[qwen4-serve] ready on {} in {:.1}s (KV={total_kv} tokens, {n_stores} store(s) x {store_cap}, DFlash2 k={eff_k}, max_len {})",
              socket.display(), t0.elapsed().as_secs_f64(), store_cap - 17);
    let (tx, rx) = mpsc::channel::<String>();
    let shared = Arc::new(Mutex::new(None::<UnixStream>));
    let conn_gen = Arc::new(AtomicUsize::new(0));
    {
        let (shared, gen) = (shared.clone(), conn_gen.clone());
        std::thread::spawn(move || {
            for s in listener.incoming() {
                let Ok(s) = s else { continue };
                let Ok(rd) = s.try_clone() else { continue };
                let g = gen.fetch_add(1, Ordering::SeqCst) + 1;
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

    let vocab = m.embed.size()[0];
    let mut intake = Intake { conn: Conn(shared), conn_gen, queue: VecDeque::new(), limit: store_cap - 16, vocab, total_kv, n_stores, eff_k,
                              vision: vis.is_some() };
    let mut tick: u64 = 0;
    let mut active: Vec<Active> = Vec::new();
    let mac = prefill_macro().max(1);
    let piece = (mac * (PIECE_TOKENS / mac).max(1)) as usize;
    let tap_win = if df.is_some() { DF_WIN as usize } else { 0 };

    loop {
        // 1. the request lines: block when there is nothing to run, else take what has arrived
        loop {
            let line = if intake.queue.is_empty() && active.is_empty() {
                match rx.recv() { Ok(l) => l, Err(_) => return }
            } else {
                match rx.try_recv() { Ok(l) => l, Err(mpsc::TryRecvError::Empty) => break, Err(_) => return }
            };
            let held = stores.iter().map(|s| s.seq.pos).sum::<i64>();
            let views: Vec<ActiveView> = active.iter()
                .map(|a| ActiveView { id: a.req.id.clone(), pos: stores[a.store].seq.pos, decoding: a.dec.is_some() }).collect();
            match intake.handle(&line, &views, held) {
                Ctl::Go => {}
                Ctl::Cancel(id) => { for a in active.iter_mut().filter(|a| a.req.id == id) { a.cancelled = true; } }
                Ctl::Gone => { for a in active.iter_mut() { a.cancelled = true; } }
                Ctl::Shutdown => return,
            }
        }

        // 2. admit queued requests into free stores: the free store holding the longest prefix of the prompt (its live
        // history or its checkpoint), else the least recently used free one
        while !intake.queue.is_empty() {
            let busy: Vec<usize> = active.iter().map(|a| a.store).collect();
            if busy.len() >= n_stores { break; }
            let req = intake.queue.pop_front().unwrap();
            tick += 1;
            let mut best_si = usize::MAX;
            let mut best_hit = 0usize;
            let mut use_ckpt = false;
            let mut best_lru = u64::MAX;
            for (si, st) in stores.iter().enumerate() {
                if busy.contains(&si) { continue; }
                // exact extension of the live history (must leave >= 1 token to prefill so we get logits)
                if !st.seq.tokens.is_empty() && st.seq.tokens.len() < req.prompt.len() && req.prompt.starts_with(&st.seq.tokens)
                    && st.seq.tokens.len() > best_hit {
                    best_hit = st.seq.tokens.len();
                    best_si = si;
                    use_ckpt = false;
                }
                if let Some(ck) = &st.ckpt {
                    if !ck.ids.is_empty() && ck.ids.len() < req.prompt.len() && req.prompt.starts_with(&ck.ids) && ck.ids.len() > best_hit {
                        best_hit = ck.ids.len();
                        best_si = si;
                        use_ckpt = true;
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
            }   // else: an exact extension of the live history (Model::prefill flushes its pending GDN rows first)
            // positions: the mRoPE table of a multimodal prompt (the whole prompt, prefix included: its rows are the same
            // as when the prefix was prefilled), else the token index
            let mm_st = (!req.mm.is_empty()).then(|| {
                let (pos, delta) = vision::rope_positions(req.prompt.len(), &req.mm);
                m.set_mrope(&st.seq, &pos, delta);
                MmState::new(req.mm.clone())
            });
            if mm_st.is_none() { m.clear_mrope(&st.seq); }
            let ckpt_at = ckpt_min.and_then(|mn| find_ckpt_boundary(&req.prompt, mn)).filter(|&b| b > best_hit && b < req.prompt.len());
            let now = Instant::now();
            active.push(Active {
                queue_ms: (now - req.t_queue).as_secs_f64() * 1000.0, t_start: now, store: best_si, best_hit, mm_st,
                pf: Some(Prefill { a: best_hit, end: ckpt_at.unwrap_or(req.prompt.len()), ckpt_at, parts: Vec::new(), t0: now }),
                prefill_ms: 0.0, dec: None, out: Vec::new(), finish: None, cancelled: false,
                rounds: 0, drafted: 0, accepted: 0, t_dec: now, req,
            });
        }

        // 3. one prefill piece (the oldest request still prefilling); the decoding requests wait for it
        if let Some(ai) = active.iter().position(|a| a.pf.is_some() && !a.cancelled) {
            let busy = active.iter().any(|o| o.dec.is_some() && !o.cancelled);
            let a = &mut active[ai];
            let st = &mut stores[a.store];
            let pf = a.pf.as_mut().unwrap();
            let e = (pf.a + if busy { piece.min(PIECE_TOKENS_BUSY) } else { piece }).min(pf.end);
            let tap0 = pf.end - tap_win.min(pf.end);
            let mmr = vis.as_ref().zip(a.mm_st.as_mut());
            let (logits, t) = m.prefill_mm(&mut st.seq, &a.req.prompt[pf.a..e], e.saturating_sub(tap0.max(pf.a)), mmr);
            pf.parts.extend(t);
            pf.a = e;
            if e == pf.end {
                let taps = if pf.parts.len() > 1 { Some(Tensor::cat(&pf.parts, 1)) } else { pf.parts.pop() };
                pf.parts.clear();
                if pf.ckpt_at == Some(e) {
                    // the checkpoint boundary: absorb this part's taps, snapshot the store, go on with the rest
                    if let (Some(d), Some(dfs), Some(tp)) = (&df, &st.df_st, taps) {
                        let n = tp.size()[1];
                        let p0 = Tensor::from_slice(&[(e as i64 - n) as i32]).to_device(Device::Cuda(0));
                        d.absorb_dev(dfs, &tp, &p0, n);
                    }
                    st.ckpt = Some(Ckpt::capture(&st.seq, st.df_st.as_ref()));
                    pf.ckpt_at = None;
                    pf.end = a.req.prompt.len();
                } else {
                    let first = spec::sample_one(&logits, a.req.params, st.seq.pos as u64);
                    tch::Cuda::synchronize(0);
                    a.prefill_ms = pf.t0.elapsed().as_secs_f64() * 1000.0;
                    a.pf = None;
                    a.t_dec = Instant::now();
                    a.out.push(first);
                    intake.conn.send(&json!({"id": a.req.id, "delta": [first]}));
                    // absorb the DFlash2 prompt taps after the first token is streamed (off the TTFT path)
                    if let (Some(d), Some(dfs), Some(tp)) = (&df, &st.df_st, taps) {
                        let n = tp.size()[1];
                        let p0 = Tensor::from_slice(&[(a.req.prompt.len() as i64 - n) as i32]).to_device(Device::Cuda(0));
                        d.absorb_dev(dfs, &tp, &p0, n);
                    }
                    if a.req.stop_ids.contains(&first) {
                        a.finish = Some("stop");
                    } else if a.out.len() >= a.req.max_new {
                        a.finish = Some("length");
                    } else {
                        let drafts = if eff_k > 0 { st.dec.propose(first, st.seq.pos) } else { vec![] };
                        a.dec = Some(Decoding { anchor: first, drafts });
                    }
                }
            }
        }

        // 4. one decode round over every decoding request: batched when several decode (and DFlash2 is on)
        for a in active.iter_mut() {
            if a.dec.is_some() && !a.cancelled && a.finish.is_none() && stores[a.store].seq.pos + eff_k as i64 + 2 >= store_cap {
                a.finish = Some("length");
            }
        }
        let mut dec_idx: Vec<usize> = (0..active.len())
            .filter(|&i| active[i].dec.is_some() && !active[i].cancelled && active[i].finish.is_none()).collect();
        dec_idx.sort_by_key(|&i| active[i].store);
        let results: Vec<(usize, usize, Vec<i64>)> = if dec_idx.len() >= 2 && eff_k > 0 {
            let mask = dec_idx.iter().fold(0usize, |mk, &i| mk | 1 << active[i].store);
            let bd = batch[mask].as_ref().expect("batch decoder for this set of stores");
            let anchors: Vec<i64> = dec_idx.iter().map(|&i| active[i].dec.as_ref().unwrap().anchor).collect();
            let drafts: Vec<Vec<i64>> = dec_idx.iter().map(|&i| active[i].dec.as_ref().unwrap().drafts.clone()).collect();
            let params: Vec<SampleParams> = dec_idx.iter().map(|&i| active[i].req.params).collect();
            let (mut seqs, decs): (Vec<&mut Seq>, Vec<&Q4Decoder>) = stores.iter_mut().enumerate()
                .filter(|(si, _)| mask >> si & 1 == 1).map(|(_, st)| (&mut st.seq, &st.dec)).unzip();
            let outs = bd.round(&m, &mut seqs, &decs, &anchors, &drafts, &params);
            dec_idx.iter().zip(outs).map(|(&i, o)| {
                active[i].dec.as_mut().unwrap().drafts = o.drafts;
                (i, o.accepted, o.emitted)
            }).collect()
        } else {
            dec_idx.iter().map(|&i| {
                let a = &mut active[i];
                let st = &mut stores[a.store];
                let d = a.dec.as_mut().unwrap();
                if eff_k == 0 {
                    (i, 0, vec![st.dec.step_nospec(&m, &mut st.seq, d.anchor, a.req.params)])
                } else {
                    let (acc, em, next_d) = st.dec.spec_round(&m, &mut st.seq, d.anchor, &d.drafts, a.req.params);
                    d.drafts = next_d;
                    (i, acc, em)
                }
            }).collect()
        };
        for (i, acc, emitted) in results {
            let a = &mut active[i];
            a.rounds += 1;
            a.drafted += eff_k;
            a.accepted += acc;
            let mut delta = Vec::with_capacity(emitted.len());
            for &tok in &emitted {
                if a.out.len() >= a.req.max_new { break; }
                a.out.push(tok);
                delta.push(tok);
                a.dec.as_mut().unwrap().anchor = tok;
                if a.req.stop_ids.contains(&tok) { a.finish = Some("stop"); break; }
            }
            if a.finish.is_none() && a.out.len() >= a.req.max_new { a.finish = Some("length"); }
            if !delta.is_empty() { intake.conn.send(&json!({"id": a.req.id, "delta": delta})); }
        }

        // 5. retire finished and cancelled requests, freeing their stores
        let mut i = 0;
        while i < active.len() {
            let a = &active[i];
            if !a.cancelled && a.finish.is_none() { i += 1; continue; }
            let a = active.swap_remove(i);
            let st = &mut stores[a.store];
            if a.cancelled && a.pf.is_some() {
                // cancelled mid-prompt: the live history is a partial prompt without its DFlash2 context; drop it (the
                // store's checkpoint stays valid)
                m.reset(&mut st.seq);
                if let Some(d) = &st.df_st { d.reset(); }
                intake.conn.send(&json!({"id": a.req.id, "done": true, "cancelled": true, "finish_reason": "abort", "token_ids": [],
                                         "queue_ms": a.queue_ms, "prefill_ms": a.pf.as_ref().unwrap().t0.elapsed().as_secs_f64() * 1000.0,
                                         "prefix_hit_tokens": a.best_hit}));
                continue;
            }
            m.gdn_flush(&st.seq);
            let decode_ms = a.t_dec.elapsed().as_secs_f64() * 1000.0;
            let total_ms = a.t_start.elapsed().as_secs_f64() * 1000.0;
            intake.conn.send(&json!({
                "id": a.req.id,
                "done": true,
                "token_ids": a.out,
                "finish_reason": if a.cancelled { "abort" } else { a.finish.unwrap_or("length") },
                "cancelled": a.cancelled,
                "queue_ms": a.queue_ms,
                "prefill_ms": a.prefill_ms,
                "decode_ms": decode_ms,
                "total_ms": total_ms,
                "prefix_hit_tokens": a.best_hit,
                "rounds": a.rounds,
                "drafted_tokens": a.drafted,
                "accepted_drafts": a.accepted,
                "kv_used_tokens": st.seq.pos,
                "kv_active_tokens": st.seq.pos,
                "kv_budget_tokens": total_kv,
                "mm_encode_ms": a.mm_st.as_ref().map(|s| s.encode_ms),
                "mm_encoded_tokens": a.mm_st.as_ref().map(|s| s.encoded_tokens),
            }));
        }
    }
}

/// A prompt being prefilled: done up to `a`, this part ends at `end` (the checkpoint boundary `ckpt_at` first, then the
/// prompt's end); `parts` collects the DFlash2 taps of the part's last DF_WIN tokens.
struct Prefill { a: usize, end: usize, ckpt_at: Option<usize>, parts: Vec<Tensor>, t0: Instant }

/// A request past its prefill: the last emitted token and the drafts proposed after it.
struct Decoding { anchor: i64, drafts: Vec<i64> }

/// A request in a store, from admission to its done reply.
struct Active {
    req: Req,
    store: usize,
    best_hit: usize,
    mm_st: Option<MmState>,
    pf: Option<Prefill>,
    dec: Option<Decoding>,
    out: Vec<i64>,
    finish: Option<&'static str>,
    cancelled: bool,
    queue_ms: f64,
    prefill_ms: f64,
    t_start: Instant,
    t_dec: Instant,
    rounds: usize,
    drafted: usize,
    accepted: usize,
}

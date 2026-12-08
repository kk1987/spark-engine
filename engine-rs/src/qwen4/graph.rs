//! CUDA-graph decoder for Qwen4-35B-A3B (no-spec single-token graph and DFlash2 speculative graphs).
use super::dflash::{DFlash, DfState};
use super::model::{Model, Seq, D, DEC_ROWS, PLE_HEADS, PLE_W, TAP_LAYERS, WARM_PROMPT};
use super::spec::{self, SampleParams};
use crate::tp::graph;
use std::path::Path;
use tch::{Device, Kind, Tensor};

fn dev() -> Device { Device::Cuda(0) }
fn put(dst: &Tensor, src: &Tensor) { dst.shallow_clone().copy_(src); }

/// Capture into qwen4's shared graph pool (key 2): a store's graphs replay one after another, and every tensor one graph
/// leaves for another (logits, taps, pending verify rows) is owned by `Q4Decoder` or the store.
fn capture_shared<T>(f: impl FnOnce() -> T) -> (graph::Owned, T) { crate::qwen::graph::capture_in_pool(2, f) }

/// CUDA-graph decoder for one sequence store (`seq` + optional `df_st`).
pub struct Q4Decoder {
    pub k: usize, // 0 = no-spec single-token graph; >= 1 = DFlash2 speculative width k
    // Target verify/step graph
    verify_g: graph::Owned,
    ids_buf: Tensor,   // [k + 1] I64
    pos_buf: Tensor,   // [1] I32
    ple_buf: Tensor,   // [(k + 1) * 16, 128] U8
    pub logits: Tensor,// [k + 1, VOCAB] F32
    _taps_buf: Option<Tensor>, // [5, k + 1, 2048] F32 (owned for captured graphs)
    // Commit graph (for k >= 1): commits 1..=k+1 rows based on nd_buf
    commit_g: Option<graph::Owned>,
    nd_buf: Option<Tensor>, // [1] I32
    // DFlash2 graphs (for k >= 1): absorb[0..=k] for n=1..=k+1 rows, plus propose
    absorb_gs: Vec<graph::Owned>,
    propose_g: Option<graph::Owned>,
    _df_blk_ids: Option<Tensor>,  // [k + 1] I64 (owned for captured graphs)
    df_anchor: Option<Tensor>,   // [1] I64
    df_pos: Option<Tensor>,      // [1] I32
    df_out: Option<Tensor>,      // [k] I64
    _pend_keep: Vec<Tensor>,     // verify -> commit pending rows (qkv, y, ab per GDN layer, PLE norm), allocated in the pool
}

impl Q4Decoder {
    /// Capture CUDA graphs bound to `seq` (and `df`/`df_st` when `k >= 1`).
    /// Caller must run a warm-up eager step before first capture so one-time kernel / RoPE initialization has run.
    pub fn capture(m: &Model, seq: &mut Seq, df: Option<(&DFlash, &DfState)>, k: usize) -> Self {
        let r = (k + 1) as i64;
        let ids_buf = Tensor::zeros([r], (Kind::Int64, dev()));
        let pos_buf = Tensor::zeros([1], (Kind::Int, dev()));
        let ple_buf = Tensor::zeros([r * PLE_HEADS, PLE_W], (Kind::Uint8, dev()));

        if k == 0 {
            let (verify_g, logits) = capture_shared(|| {
                m.step_dev(seq, &ids_buf, &ple_buf, &pos_buf, true, None, false)
            });
            return Q4Decoder {
                k: 0, verify_g, ids_buf, pos_buf, ple_buf, logits, _taps_buf: None,
                commit_g: None, nd_buf: None, absorb_gs: vec![], propose_g: None,
                _df_blk_ids: None, df_anchor: None, df_pos: None, df_out: None, _pend_keep: vec![],
            };
        }

        let (df, df_st) = df.expect("k >= 1 requires DFlash2");
        let taps_buf = Tensor::zeros([TAP_LAYERS.len() as i64, r, D], (Kind::Float, dev()));
        let (verify_g, logits) = capture_shared(|| {
            m.step_dev(seq, &ids_buf, &ple_buf, &pos_buf, false, Some(&taps_buf), false)
        });

        let nd_buf = Tensor::from_slice(&[1i32]).to_device(dev());
        let (commit_g, ()) = capture_shared(|| {
            m.commit_dev(seq, r, Some(&nd_buf));
        });

        let mut absorb_gs = Vec::with_capacity(k + 1);
        for n in 1..=r {
            let (ag, ()) = capture_shared(|| {
                df.absorb_dev(df_st, &taps_buf.narrow(1, 0, n), &pos_buf, n);
            });
            absorb_gs.push(ag);
        }

        let mut init_blk = vec![df.mask_id; k + 1];
        init_blk[0] = 0;
        let df_blk_ids = Tensor::from_slice(&init_blk).to_device(dev());
        let df_anchor = Tensor::zeros([1], (Kind::Int64, dev()));
        let df_pos = Tensor::zeros([1], (Kind::Int, dev()));
        let (propose_g, df_out) = capture_shared(|| {
            df.propose_dev(m, df_st, &df_blk_ids, &df_anchor, &df_pos, k)
        });

        // The commit graph reads the verify graph's pending rows: own them here, or reset() would free them back into the
        // pool for later captures (another store's graphs) while both graphs still address them.
        let _pend_keep = m.take_pending(seq);
        // Reset seq & df_st mutated by capture dry-run
        m.reset(seq);
        df_st.reset();

        Q4Decoder {
            k, verify_g, ids_buf, pos_buf, ple_buf, logits, _taps_buf: Some(taps_buf),
            commit_g: Some(commit_g), nd_buf: Some(nd_buf), absorb_gs,
            propose_g: Some(propose_g), _df_blk_ids: Some(df_blk_ids),
            df_anchor: Some(df_anchor), df_pos: Some(df_pos), df_out: Some(df_out), _pend_keep,
        }
    }

    /// Run one no-spec decode step (`k == 0`) for token `tok`.
    pub fn step_nospec(&self, m: &Model, seq: &mut Seq, tok: i64, params: SampleParams) -> i64 {
        assert_eq!(self.k, 0);
        assert!(seq.pos < seq.cap, "qwen4: KV overflow: decode at {} in a store of {}", seq.pos, seq.cap);
        let ple_host = m.ple.pack_for_seq(seq, &[tok]);
        put(&self.ids_buf, &Tensor::from_slice(&[tok]).to_device(dev()));
        put(&self.pos_buf, &Tensor::from_slice(&[seq.pos as i32]).to_device(dev()));
        put(&self.ple_buf, &Tensor::from_slice(&ple_host).view([PLE_HEADS, PLE_W]).to_device(dev()));
        self.verify_g.replay();
        seq.pos += 1;
        seq.tokens.push(tok);
        spec::sample_one(&self.logits, params, seq.pos as u64)
    }

    /// Run initial DFlash2 proposal after prefill (given anchor `a0` at position `seq.pos`).
    pub fn propose(&self, anchor: i64, pos: i64) -> Vec<i64> {
        put(self.df_anchor.as_ref().unwrap(), &Tensor::from_slice(&[anchor]).to_device(dev()));
        put(self.df_pos.as_ref().unwrap(), &Tensor::from_slice(&[pos as i32]).to_device(dev()));
        self.propose_g.as_ref().unwrap().replay();
        Vec::<i64>::try_from(self.df_out.as_ref().unwrap().to_device(Device::Cpu)).unwrap()
    }

    /// The verify graph's tap rows `[5, k + 1, 2048]` (what this store's absorb graphs read; a batched verify without a
    /// batched drafter graph copies its rows of the batch's taps here).
    pub fn taps(&self) -> &Tensor { self._taps_buf.as_ref().expect("taps: k >= 1") }

    /// The DFlash2 half of a round after a batched verify and commit (`BatchDecoder`): absorb the first `n_commit` tap
    /// rows (already in `taps()`, verified at `verify_pos`), then propose the next `k` drafts from `anchor` at `pos`.
    pub fn absorb_propose(&self, n_commit: usize, verify_pos: i64, anchor: i64, pos: i64) -> Vec<i64> {
        put(&self.pos_buf, &Tensor::from_slice(&[verify_pos as i32]).to_device(dev()));   // the absorb graphs' RoPE start
        put(self.df_anchor.as_ref().unwrap(), &Tensor::from_slice(&[anchor]).to_device(dev()));
        put(self.df_pos.as_ref().unwrap(), &Tensor::from_slice(&[pos as i32]).to_device(dev()));
        self.absorb_gs[n_commit - 1].replay();
        self.propose_g.as_ref().unwrap().replay();
        Vec::<i64>::try_from(self.df_out.as_ref().unwrap().to_device(Device::Cpu)).unwrap()
    }

    /// Run one full DFlash2 speculative round:
    /// verify `[anchor, drafts[0..k]]` -> exact sample/verify -> commit `acc+1` rows -> absorb `acc+1` taps -> propose next `k` drafts.
    /// Returns `(accepted_drafts, emitted_tokens, next_drafts)`.
    pub fn spec_round(
        &self,
        m: &Model,
        seq: &mut Seq,
        anchor: i64,
        drafts: &[i64],
        params: SampleParams,
    ) -> (usize, Vec<i64>, Vec<i64>) {
        let k = self.k;
        assert_eq!(drafts.len(), k);
        let mut inp = Vec::with_capacity(k + 1);
        inp.push(anchor);
        inp.extend_from_slice(drafts);

        // the verify graph writes the KV rows of all k + 1 inputs
        assert!(seq.pos + (k as i64) < seq.cap, "qwen4: KV overflow: verify {} rows at {} in a store of {}", k + 1, seq.pos, seq.cap);
        static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROF.get_or_init(|| std::env::var("QWEN4_PROFILE").as_deref() == Ok("1"));
        let t0 = std::time::Instant::now();
        let ple_host = m.ple.pack_for_seq(seq, &inp);
        let t1 = if prof { tch::Cuda::synchronize(0); std::time::Instant::now() } else { t0 };
        let cur_pos = seq.pos;
        put(&self.ids_buf, &Tensor::from_slice(&inp).to_device(dev()));
        put(&self.pos_buf, &Tensor::from_slice(&[cur_pos as i32]).to_device(dev()));
        put(&self.ple_buf, &Tensor::from_slice(&ple_host).view([(k as i64 + 1) * PLE_HEADS, PLE_W]).to_device(dev()));
        self.verify_g.replay();
        let t2 = if prof { tch::Cuda::synchronize(0); std::time::Instant::now() } else { t0 };

        let (acc, emitted) = spec::verify_drafts(&self.logits, drafts, params, (cur_pos + 1) as u64);
        let t3 = if prof { tch::Cuda::synchronize(0); std::time::Instant::now() } else { t0 };
        let n_commit = acc + 1; // rows [0..n_commit) = [anchor, d_0..d_{acc-1}]
        let next_anchor = *emitted.last().unwrap();
        let next_pos = cur_pos + n_commit as i64;

        put(self.nd_buf.as_ref().unwrap(), &Tensor::from_slice(&[n_commit as i32]).to_device(dev()));
        put(self.df_anchor.as_ref().unwrap(), &Tensor::from_slice(&[next_anchor]).to_device(dev()));
        put(self.df_pos.as_ref().unwrap(), &Tensor::from_slice(&[next_pos as i32]).to_device(dev()));

        self.commit_g.as_ref().unwrap().replay();
        let t4 = if prof { tch::Cuda::synchronize(0); std::time::Instant::now() } else { t0 };
        self.absorb_gs[n_commit - 1].replay();
        let t5 = if prof { tch::Cuda::synchronize(0); std::time::Instant::now() } else { t0 };
        self.propose_g.as_ref().unwrap().replay();
        let t6 = if prof { tch::Cuda::synchronize(0); std::time::Instant::now() } else { t0 };

        seq.pos = next_pos;
        seq.tokens.extend_from_slice(&inp[..n_commit]);

        let next_drafts: Vec<i64> = Vec::try_from(self.df_out.as_ref().unwrap().to_device(Device::Cpu)).unwrap();
        if prof {
            eprintln!("[prof] ple={:.2}ms verify={:.2}ms sample={:.2}ms commit={:.2}ms absorb={:.2}ms propose={:.2}ms total={:.2}ms acc={acc}",
                      (t1 - t0).as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3, (t3 - t2).as_secs_f64() * 1e3,
                      (t4 - t3).as_secs_f64() * 1e3, (t5 - t4).as_secs_f64() * 1e3, (t6 - t5).as_secs_f64() * 1e3,
                      (t6 - t0).as_secs_f64() * 1e3);
        }
        (acc, emitted, next_drafts)
    }
}

/// Batched verify + commit + DFlash2 graphs for one set of stores (2..=8 sequences, each `k + 1` rows): one target pass
/// over all their rows, the commit, then one drafter pass that absorbs every store's committed tap rows and proposes
/// every store's next drafts (`DFlash::absorb_propose_batch_dev`, while its `b * (k + 1)` rows fit the decode kernels;
/// else each store's own absorb / propose graphs, `Q4Decoder::absorb_propose`). Bound to the stores' states, so one is
/// captured per set of stores that decode together.
pub struct BatchDecoder {
    pub k: usize,
    pub members: Vec<usize>, // store indices, in row order
    verify_g: graph::Owned,
    commit_g: graph::Owned,
    ids_buf: Tensor,   // [b * (k + 1)] I64
    pos_buf: Tensor,   // [b] I32: verify positions (also the absorb RoPE starts)
    ple_buf: Tensor,   // [b * (k + 1) * 16, 128] U8
    ctl_buf: Tensor,   // [2 * b] I64: committed rows, then next anchors (one H2D per round; the commit graph unpacks it)
    _nd_buf: Tensor,   // [b] I32: committed rows (from ctl_buf)
    logits: Tensor,    // [b * (k + 1), VOCAB] F32
    _taps: Tensor,     // [5, b * (k + 1), 2048] F32
    // batched DFlash2 graph (None: per-store absorb / propose)
    draft_g: Option<graph::Owned>,
    df_out: Option<Tensor>, // [b * k] I64
    _df_keep: Vec<Tensor>,  // anchors [b] I64, propose positions [b] I32, block ids [b * (k + 1)] I64
    _pend_keep: Vec<Tensor>,
}

/// One member's part of a batched round: what `Q4Decoder::spec_round` returns for a single store.
pub struct RoundOut { pub accepted: usize, pub emitted: Vec<i64>, pub drafts: Vec<i64> }

impl BatchDecoder {
    /// Capture for `members` (store indices into `seqs` / `decs` / `sts`, in row order). The stores' own `Q4Decoder`s
    /// must be captured already (without the batched drafter graph their tap buffers are the copy targets) and the
    /// warm-up has run. Resets the members' states.
    #[allow(clippy::too_many_arguments)]
    pub fn capture(m: &Model, df: &DFlash, seqs: &mut [&mut Seq], decs: &[&Q4Decoder], sts: &[&DfState], members: Vec<usize>,
                   k: usize) -> Self {
        assert!(k >= 1 && members.len() >= 2 && members.len() == seqs.len() && seqs.len() == decs.len() && decs.len() == sts.len());
        let b = members.len() as i64;
        let r = (k + 1) as i64;
        // the drafter's batched rows must stay on the decode GEMVs (more would switch to the BF16 prefill matmuls, and
        // the per-store graphs are the tested path there)
        let batched_draft = b * r <= DEC_ROWS;
        let ids_buf = Tensor::zeros([b * r], (Kind::Int64, dev()));
        let pos_buf = Tensor::zeros([b], (Kind::Int, dev()));
        let ple_buf = Tensor::zeros([b * r * PLE_HEADS, PLE_W], (Kind::Uint8, dev()));
        let ctl_buf = Tensor::ones([2 * b], (Kind::Int64, dev()));
        let nd_buf = Tensor::ones([b], (Kind::Int, dev()));
        let taps = Tensor::zeros([TAP_LAYERS.len() as i64, b * r, D], (Kind::Float, dev()));
        let lens = vec![r; b as usize];
        let (verify_g, logits) = capture_shared(|| {
            let lg = m.step_multi_dev(seqs, &lens, &ids_buf, &ple_buf, &pos_buf, false, Some(&taps), false);
            if !batched_draft {
                for (i, d) in decs.iter().enumerate() {
                    d.taps().shallow_clone().copy_(&taps.narrow(1, i as i64 * r, r));
                }
            }
            lg
        });
        let (commit_g, ()) = capture_shared(|| {
            nd_buf.shallow_clone().copy_(&ctl_buf.narrow(0, 0, b));
            for (i, s) in seqs.iter_mut().enumerate() {
                m.commit_dev(s, r, Some(&nd_buf.narrow(0, i as i64, 1)));
            }
        });
        let (draft_g, df_out, _df_keep) = if batched_draft {
            let anchors = Tensor::zeros([b], (Kind::Int64, dev()));
            let ppos = Tensor::zeros([b], (Kind::Int, dev()));
            let blk_ids = Tensor::full([b * r], df.mask_id, (Kind::Int64, dev()));
            let (g, out) = capture_shared(|| {
                // pos_buf still holds the verify positions: the absorb RoPE starts, and + committed rows the propose ones
                anchors.shallow_clone().copy_(&ctl_buf.narrow(0, b, b));
                ppos.shallow_clone().copy_(&(&pos_buf + &nd_buf));
                df.absorb_propose_batch_dev(m, sts, &taps, &pos_buf, &nd_buf, &blk_ids, &anchors, &ppos, k)
            });
            (Some(g), Some(out), vec![anchors, ppos, blk_ids])
        } else {
            (None, None, vec![])
        };
        let mut _pend_keep = Vec::new();
        for s in seqs.iter_mut() {
            _pend_keep.extend(m.take_pending(s));
            m.reset(s);
        }
        for st in sts {
            st.reset();
        }
        BatchDecoder { k, members, verify_g, commit_g, ids_buf, pos_buf, ple_buf, ctl_buf, _nd_buf: nd_buf, logits, _taps: taps,
                       draft_g, df_out, _df_keep, _pend_keep }
    }

    /// One speculative round for every member: `anchors[i]` + `drafts[i]` verified in one pass, each sampled with its own
    /// parameters, the accepted rows committed, then every store's DFlash2 absorb / propose.
    pub fn round(&self, m: &Model, seqs: &mut [&mut Seq], decs: &[&Q4Decoder], anchors: &[i64], drafts: &[Vec<i64>],
                 params: &[SampleParams]) -> Vec<RoundOut> {
        let k = self.k;
        let b = self.members.len();
        let r = k + 1;
        static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROF.get_or_init(|| std::env::var("QWEN4_PROFILE").as_deref() == Ok("1"));
        let sync = |t: &mut Vec<std::time::Instant>| if prof { tch::Cuda::synchronize(0); t.push(std::time::Instant::now()); };
        let mut ts = vec![std::time::Instant::now()];
        let mut ids = Vec::with_capacity(b * r);
        let mut ple = Vec::with_capacity(b * r * (PLE_HEADS * PLE_W) as usize);
        let mut pos = Vec::with_capacity(b);
        for i in 0..b {
            assert_eq!(drafts[i].len(), k);
            let s = &seqs[i];
            assert!(s.pos + (k as i64) < s.cap, "qwen4: KV overflow: verify {r} rows at {} in a store of {}", s.pos, s.cap);
            let start = ids.len();
            ids.push(anchors[i]);
            ids.extend_from_slice(&drafts[i]);
            ple.extend(m.ple.pack_for_seq(s, &ids[start..]));
            pos.push(s.pos as i32);
        }
        put(&self.ids_buf, &Tensor::from_slice(&ids).to_device(dev()));
        put(&self.pos_buf, &Tensor::from_slice(&pos).to_device(dev()));
        put(&self.ple_buf, &Tensor::from_slice(&ple).view([(b * r) as i64 * PLE_HEADS, PLE_W]).to_device(dev()));
        sync(&mut ts);
        self.verify_g.replay();
        sync(&mut ts);

        let mut res = Vec::with_capacity(b);
        let mut ctl = vec![0i64; 2 * b];   // committed rows, then next anchors
        for i in 0..b {
            let lg = self.logits.narrow(0, (i * r) as i64, r as i64);
            let (acc, emitted) = spec::verify_drafts(&lg, &drafts[i], params[i], (seqs[i].pos + 1) as u64);
            ctl[i] = (acc + 1) as i64;
            ctl[b + i] = *emitted.last().unwrap();
            res.push((acc, emitted));
        }
        sync(&mut ts);
        put(&self.ctl_buf, &Tensor::from_slice(&ctl).to_device(dev()));
        self.commit_g.replay();
        sync(&mut ts);

        // the batched drafter graph reads pos_buf (verify positions) and ctl_buf; one D2H for every store's drafts
        let all_drafts: Option<Vec<i64>> = self.draft_g.as_ref().map(|g| {
            g.replay();
            Vec::try_from(self.df_out.as_ref().unwrap().to_device(Device::Cpu)).unwrap()
        });
        let mut out = Vec::with_capacity(b);
        for (i, (acc, emitted)) in res.into_iter().enumerate() {
            let n_commit = acc + 1;
            let s = &mut seqs[i];
            let verify_pos = s.pos;
            let next_pos = s.pos + n_commit as i64;
            let start = i * r;
            s.tokens.extend_from_slice(&ids[start..start + n_commit]);
            s.pos = next_pos;
            let next = match &all_drafts {
                Some(d) => d[i * k..(i + 1) * k].to_vec(),
                None => decs[i].absorb_propose(n_commit, verify_pos, ctl[b + i], next_pos),
            };
            out.push(RoundOut { accepted: acc, emitted, drafts: next });
        }
        sync(&mut ts);
        if prof {
            let d: Vec<f64> = ts.windows(2).map(|w| (w[1] - w[0]).as_secs_f64() * 1e3).collect();
            eprintln!("[bprof b={b}] ple={:.2}ms verify={:.2}ms sample={:.2}ms commit={:.2}ms absorb+propose={:.2}ms total={:.2}ms",
                      d[0], d[1], d[2], d[3], d[4], d.iter().sum::<f64>());
        }
        out
    }
}

/// CLI benchmark & parity check: `spark-engine qwen4-spec <model_dir> <dflash_dir|none> <ids_csv> <max_new> <k> [temp]`
pub fn cli_spec(model_dir: &Path, dflash_arg: &str, ids_csv: &str, max_new: usize, k: usize, temp: f32) {
    let _guard = tch::no_grad_guard();
    let prompt: Vec<i64> = if let Some(n_str) = ids_csv.strip_prefix("len:") {
        let n: usize = n_str.parse().unwrap();
        // `len:<n>`: a synthetic n-token prompt cycling `<|im_start|>user\nHello` and 12 arbitrary text tokens
        // (应在 报警 防范 " avant" 理由 _DR 打赢 search " " 用户 输入 的内容)
        let seed_toks = [WARM_PROMPT[0], WARM_PROMPT[1], WARM_PROMPT[2], WARM_PROMPT[3],
                         104811, 104136, 100158, 31495, 99222, 19863, 115203, 1773, 220, 97237, 99486, 103765];
        (0..n).map(|i| seed_toks[i % seed_toks.len()]).collect()
    } else {
        ids_csv.split(',').filter(|s| !s.is_empty()).map(|s| s.trim().parse().unwrap()).collect()
    };
    let m = Model::load(model_dir);
    let df = (k > 0 && dflash_arg != "none").then(|| DFlash::load(Path::new(dflash_arg), model_dir));
    // like qwen4-serve: no drafter means plain decode, and a round drafts at most block_size - 1 tokens
    let k = df.as_ref().map_or(0, |d| k.min(d.block_size - 1));
    let kv_cap = (prompt.len() + max_new + 1024).max(16384).next_multiple_of(4) as i64;
    let pool = m.new_kv_pool(kv_cap);
    let mut seq = m.new_seq_in(&pool, 0, kv_cap);
    let df_st = df.as_ref().map(|_| DfState::new());

    // If layer profiling is enabled, skip graph capture and run eager R=k+1 verify steps right after prefill.
    if std::env::var("QWEN4_LAYER_PROFILE").as_deref() == Ok("1") {
        let tp = std::time::Instant::now();
        let (logits, _) = m.prefill(&mut seq, &prompt, 0);
        tch::Cuda::synchronize(0);
        let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[qwen4-spec] eager prefill prompt={} ({:.1} ms, {:.1} tok/s)",
                  prompt.len(), prefill_ms, prompt.len() as f64 * 1000.0 / prefill_ms);
        let _ = logits;
        let rows = std::env::var("QWEN4_LPROF_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(k + 1);
        let step_ids: Vec<i64> = (0..rows).map(|i| WARM_PROMPT[3] + i as i64).collect();   // any ids (k + 1 by default)
        // QWEN4_LPROF_SEGS=n (> 1): n stores with the same prompt, stepped together through step_multi_dev (the batched
        // decode's per-sequence segments: GDN / QSA / PLE), `rows` rows each
        let nseg: usize = std::env::var("QWEN4_LPROF_SEGS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        if nseg > 1 {
            assert!(nseg <= 8 && nseg * rows <= DEC_ROWS as usize, "qwen4: QWEN4_LPROF_SEGS={nseg} x {rows} rows");
            let mpool = m.new_kv_pool(kv_cap * nseg as i64);
            let mut ss: Vec<Seq> = (0..nseg).map(|i| m.new_seq_in(&mpool, i as i64 * kv_cap, kv_cap)).collect();
            for s in ss.iter_mut() { let _ = m.prefill(s, &prompt, 0); }
            let lens = vec![rows as i64; nseg];
            for _ in 0..max_new.min(4) {
                let ids: Vec<i64> = (0..nseg).flat_map(|_| step_ids.iter().copied()).collect();
                let packed: Vec<u8> = ss.iter().flat_map(|s| m.ple.pack_for_seq(s, &step_ids)).collect();
                let pos: Vec<i32> = ss.iter().map(|s| s.pos as i32).collect();
                let (ids_dev, ple_dev) = (Tensor::from_slice(&ids).to_device(dev()), Tensor::from_slice(&packed).to_device(dev()));
                let pos_dev = Tensor::from_slice(&pos).to_device(dev());
                let mut refs: Vec<&mut Seq> = ss.iter_mut().collect();
                let _ = m.step_multi_dev(&mut refs, &lens, &ids_dev, &ple_dev, &pos_dev, true, None, true);
                for s in ss.iter_mut() { s.pos += rows as i64; s.tokens.extend_from_slice(&step_ids); }
            }
            return;
        }
        for _ in 0..max_new.min(4) {
            let _ = m.step(&mut seq, &step_ids, true, None);
        }
        return;
    }

    // Warm-up eager pass (initializes RoPE tables + dynamic smem attributes before graph capture)
    {
        let wl = WARM_PROMPT.len();
        let (lg, taps) = m.prefill(&mut seq, &WARM_PROMPT, if df.is_some() { wl } else { 0 });
        let _ = lg;
        if let (Some(d), Some(st), Some(tp)) = (&df, &df_st, taps) {
            let p0 = Tensor::from_slice(&[0i32]).to_device(dev());
            d.absorb_dev(st, &tp, &p0, tp.size()[1]);
            let mut b = vec![d.mask_id; k + 1];
            b[0] = WARM_PROMPT[wl - 1];
            let blk = Tensor::from_slice(&b).to_device(dev());
            let anc = Tensor::from_slice(&[WARM_PROMPT[wl - 1]]).to_device(dev());
            let p1 = Tensor::from_slice(&[wl as i32]).to_device(dev());
            let _ = d.propose_dev(&m, st, &blk, &anc, &p1, k);
            st.reset();
        }
        m.reset(&mut seq);
    }

    let tg = std::time::Instant::now();
    let dec = Q4Decoder::capture(&m, &mut seq, df.as_ref().zip(df_st.as_ref()), k);
    tch::Cuda::synchronize(0);
    eprintln!("[qwen4-spec] captured k={k} graphs in {:.2}s", tg.elapsed().as_secs_f64());

    let params = SampleParams { temperature: temp, ..SampleParams::default() };
    let tp = std::time::Instant::now();
    let (logits, taps) = m.prefill(&mut seq, &prompt, if df.is_some() { 2048 } else { 0 });
    if let (Some(d), Some(st), Some(tp)) = (&df, &df_st, taps) {
        let tap_n = tp.size()[1];
        let tap_pos0 = (prompt.len() as i64 - tap_n) as i32;
        let p0 = Tensor::from_slice(&[tap_pos0]).to_device(dev());
        d.absorb_dev(st, &tp, &p0, tap_n);
    }
    let first = spec::sample_one(&logits, params, seq.pos as u64);
    tch::Cuda::synchronize(0);
    let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;

    let mut out = vec![first];
    let mut anchor = first;
    let mut rounds = 0usize;
    let mut drafted = 0usize;
    let mut accepted = 0usize;

    let td = std::time::Instant::now();
    if k == 0 {
        while out.len() < max_new && anchor != super::model::EOS && anchor != super::model::IM_END {
            anchor = dec.step_nospec(&m, &mut seq, anchor, params);
            out.push(anchor);
            rounds += 1;
        }
    } else {
        let mut drafts = dec.propose(anchor, seq.pos);
        while out.len() < max_new && anchor != super::model::EOS && anchor != super::model::IM_END {
            let (acc, emitted, next_drafts) = dec.spec_round(&m, &mut seq, anchor, &drafts, params);
            rounds += 1;
            drafted += k;
            accepted += acc;
            for &t in &emitted {
                if out.len() < max_new { out.push(t); }
                if t == super::model::EOS || t == super::model::IM_END { anchor = t; break; }
                anchor = t;
            }
            drafts = next_drafts;
        }
    }
    tch::Cuda::synchronize(0);
    let dec_s = td.elapsed().as_secs_f64();
    let dec_tps = if out.len() > 1 { (out.len() - 1) as f64 / dec_s } else { 0.0 };
    let mean_acc = if rounds > 0 { (out.len() - 1) as f64 / rounds as f64 } else { 0.0 };
    eprintln!("[qwen4-spec] k={k} T={temp} prompt={} ({:.1} ms, {:.1} tok/s), gen={} ({:.2} s, {:.1} tok/s), rounds={rounds}, drafted={drafted}, accepted={accepted}, tok/round={mean_acc:.2}",
              prompt.len(), prefill_ms, prompt.len() as f64 * 1000.0 / prefill_ms, out.len(), dec_s, dec_tps);
    println!("TOKENS:{}", out.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(","));
}

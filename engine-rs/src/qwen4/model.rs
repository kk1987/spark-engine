//! Qwen4-35B-A3B (`qwen4_moe`) model, forward pass (decode, verify, layer-major prefill), KV pool, and CLI test.
use super::ffi;
use super::load::Checkpoint;
use std::collections::HashSet;
use std::path::Path;
use tch::{Device, Kind, Tensor};

pub const H: i64 = 4;
pub const D: i64 = 2048;
pub const F: i64 = H * D; // 8192
pub const RK: i64 = 256;
pub const GDN_C: i64 = 8192;
pub const GDN_NV: i64 = 32;
pub const GDN_D: i64 = 128;
pub const QSA_HQ: i64 = 16;
pub const QSA_HK: i64 = 2;
pub const QSA_D: i64 = 256;
pub const SEL_LD: i64 = 2052;
pub const MOE_E: i64 = 256;
pub const MOE_TOPK: i64 = 8;
pub const MOE_I: i64 = 512;
pub const EOS: i64 = 248044;
pub const IM_END: i64 = 248046;
pub const DEC_ROWS: i64 = 16;

/// Target layers whose mixed attention input (`attn_mix`) is tapped for DFlash2 (config target_layer_ids + 1).
pub const TAP_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];

const P: &str = "model.language_model.";

fn emp(shape: &[i64], kind: Kind) -> Tensor { Tensor::empty(shape, (kind, Device::Cuda(0))) }
fn f32(t: &Tensor) -> Tensor { t.to_kind(Kind::Float) }

pub fn prefill_chunk() -> i64 {
    std::env::var("QWEN4_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(2048)
}
pub fn prefill_macro() -> i64 {
    std::env::var("QWEN4_PREFILL_MACRO").ok().and_then(|v| v.parse().ok()).unwrap_or(2048)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DenseMode { Mixed, Fp8, Bf16 }

pub fn dense_mode() -> DenseMode {
    match std::env::var("QWEN4_DENSE_MODE").as_deref() {
        Ok("bf16") => DenseMode::Bf16,
        Ok("fp8") => DenseMode::Fp8,
        _ => DenseMode::Mixed,
    }
}

pub enum DecWeight {
    Bf16,
    Fp8 { q: Tensor, row_scale: Tensor },
    Nvfp4 { codes: Tensor, scales: Tensor, scale2: f32 },
}

pub struct DenseLin {
    bf16: Option<Tensor>,
    dec: DecWeight,
    pub n: i64,
    pub k: i64,
}

impl DenseLin {
    /// Load a BF16 linear `[N, K]` and optionally quantize its decode copy (`want_fp4`, `keep_bf16`).
    pub fn from_bf16(w: Tensor, want_fp4: bool, keep_bf16: bool) -> Self {
        let w = w.to_kind(Kind::BFloat16).contiguous();
        let (n, k) = (w.size()[0], w.size()[1]);
        let mode = dense_mode();
        let dec = match mode {
            DenseMode::Bf16 => DecWeight::Bf16,
            DenseMode::Fp8 => Self::make_fp8(&w, n, k),
            DenseMode::Mixed => {
                if want_fp4 && k % 16 == 0 {
                    Self::make_nvfp4(&w, n, k)
                } else {
                    Self::make_fp8(&w, n, k)
                }
            }
        };
        let keep = keep_bf16 || matches!(dec, DecWeight::Bf16);
        DenseLin { bf16: keep.then_some(w), dec, n, k }
    }

    pub fn make_fp8(w: &Tensor, n: i64, k: i64) -> DecWeight {
        let q = emp(&[n, k], Kind::Uint8);
        let rs = emp(&[n], Kind::Float);
        ffi::quant_fp8_bf16(w, n, k, &q, &rs);
        DecWeight::Fp8 { q, row_scale: rs }
    }

    pub fn make_nvfp4(w: &Tensor, n: i64, k: i64) -> DecWeight {
        let amax: f32 = f64::try_from(w.abs().max()).unwrap() as f32;
        let scale2 = if amax > 0.0 { amax / (6.0 * 448.0) } else { 1.0 };
        let codes = emp(&[n, k / 2], Kind::Uint8);
        let scales = emp(&[n, k / 16], Kind::Uint8);
        ffi::quant_nvfp4_bf16(w, n, k, scale2, &codes, &scales);
        DecWeight::Nvfp4 { codes, scales, scale2 }
    }

    /// `x`: `[M, K]` FP32 (row-contiguous) -> `[M, N]` FP32.
    pub fn fwd(&self, x: &Tensor) -> Tensor {
        let m = x.size()[0];
        if m > DEC_ROWS {
            if let Some(w) = &self.bf16 {
                return x.to_kind(Kind::BFloat16).matmul(&w.tr()).to_kind(Kind::Float);
            }
        }
        let y = emp(&[m, self.n], Kind::Float);
        match &self.dec {
            DecWeight::Bf16 => {
                let w = self.bf16.as_ref().unwrap();
                if self.k % 256 == 0 {
                    ffi::bf16_gemv(x, m, w, self.k, self.n, &y);
                } else {
                    return x.to_kind(Kind::BFloat16).matmul(&w.tr()).to_kind(Kind::Float);
                }
            }
            DecWeight::Fp8 { q, row_scale } => {
                let ws_b = ffi::gemv_ws_bytes(m.min(8), self.n, self.k);
                let ws = (ws_b > 256).then(|| emp(&[ws_b], Kind::Uint8));
                ffi::fp8_gemv(x, m, q, row_scale, self.k, self.n, &y, ws.as_ref());
            }
            DecWeight::Nvfp4 { codes, scales, scale2 } => {
                let ws_b = ffi::gemv_ws_bytes(m.min(8), self.n, self.k);
                let ws = (ws_b > 256).then(|| emp(&[ws_b], Kind::Uint8));
                ffi::nvfp4_gemv(x, m, codes, scales, *scale2, self.k, self.n, &y, ws.as_ref());
            }
        }
        y
    }

    pub fn fwd_bf16(&self, x_bf16: &Tensor) -> Tensor {
        if let Some(w) = &self.bf16 {
            return x_bf16.matmul(&w.tr()).to_kind(Kind::Float);
        }
        self.fwd(&x_bf16.to_kind(Kind::Float))
    }

    /// BF16-native prefill matmul (returns BF16 with zero F32 cast!).
    pub fn fwd_bf16_raw(&self, x_bf16: &Tensor) -> Tensor {
        let w = self.bf16.as_ref().expect("bf16 weight kept for prefill");
        x_bf16.matmul(&w.tr())
    }
}

pub struct Hc {
    w1: Tensor,
    w_bf16: Tensor,
    up_bf16: Tensor,
    down_l: DenseLin,
    up_l: DenseLin,
    inject: bool,
}

impl Hc {
    fn load(ck: &Checkpoint, key: &str, inject: bool) -> Self {
        let w1 = (f32(&ck.get(&format!("{key}.hc_norm.weight"))) + 1.0).contiguous();
        let mut w = ck.get(&format!("{key}.input_mix_weight_down.weight")).to_kind(Kind::BFloat16);
        if inject {
            w = Tensor::cat(&[w, ck.get(&format!("{key}.block_inject_weight.weight")).to_kind(Kind::BFloat16)], 0);
        }
        let w = w.contiguous();
        let up = ck.get(&format!("{key}.input_mix_weight_up.weight")).to_kind(Kind::BFloat16).contiguous();
        // HC down/up: NVFP4 in mixed mode (tiny rank 256, huge 8192 width -> cuts 342M params in half)
        let down_l = DenseLin::from_bf16(w.shallow_clone(), true, true);
        let up_l = DenseLin::from_bf16(up.shallow_clone(), true, true);
        Hc { w1, w_bf16: w, up_bf16: up, down_l, up_l, inject }
    }

    /// BF16-native prefill HC: `x_bf16` [R, 4, 2048] BF16, optional `apply` `(post F32, y F32|BF16)`.
    /// Writes `post` directly into `post_dst` (if provided) and `mixed` directly into `mixed_dst` [R, 2048] BF16.
    fn mix_after_xbf16_into(
        &self,
        x_bf16: &Tensor,
        apply: Option<(&Tensor, &Tensor)>,
        post_dst: Option<&Tensor>,
        mixed_dst: &Tensor,
    ) -> Option<Tensor> {
        let r = x_bf16.size()[0];
        let nh = emp(&[r, F], Kind::BFloat16);
        match apply {
            Some((po, y)) if y.kind() == Kind::BFloat16 => ffi::hc_apply_norm_bf16_xbf16_ybf16(x_bf16, po, y, &self.w1, &nh, r),
            Some((po, y)) => ffi::hc_apply_norm_bf16_xbf16_yf32(x_bf16, po, y, &self.w1, &nh, r),
            None => ffi::hc_norm_bf16_xbf16(x_bf16, r, &self.w1, &nh),
        }
        let d = nh.matmul(&self.w_bf16.tr());
        let t = emp(&[r, RK], Kind::BFloat16);
        let post_owned = if post_dst.is_none() && self.inject {
            Some(emp(&[r, H], Kind::Float))
        } else {
            None
        };
        let post_ref = post_dst.or(post_owned.as_ref());
        ffi::hc_mid2_bf16(&d, &t, post_ref, r, self.inject);
        ffi::hc_upmix_bf16_outbf16(&t, &self.up_bf16, &nh, mixed_dst, r);
        post_owned
    }

    fn mix_after(&self, x: &Tensor, apply: Option<(&Tensor, &Tensor)>) -> (Option<Tensor>, Tensor) {
        let r = x.size()[0];
        let post = self.inject.then(|| emp(&[r, H], Kind::Float));
        let mixed = emp(&[r, D], Kind::Float);
        if r > DEC_ROWS {
            let nh = emp(&[r, F], Kind::BFloat16);
            let sc = emp(&[r * H], Kind::Float);
            match apply {
                Some((po, y)) => ffi::hc_apply_norm_bf16(x, po, y, &self.w1, &nh, &sc, r),
                None => ffi::hc_norm_bf16(x, r, &self.w1, &nh, &sc),
            }
            let d = nh.matmul(&self.w_bf16.tr());
            let t = emp(&[r, RK], Kind::BFloat16);
            ffi::hc_mid2_bf16(&d, &t, post.as_ref(), r, self.inject);
            // Pass already-normalized BF16 nh (half the DRAM reads of FP32 X + scale + w1!)
            ffi::hc_upmix_bf16(&t, &self.up_bf16, &nh, &sc, &self.w1, &mixed, r);
            return (post, mixed);
        }
        let n = emp(&[r, F], Kind::Float);
        match apply {
            Some((po, y)) => ffi::hc_apply_norm(x, po, y, &self.w1, &n, r),
            None => ffi::hc_norm(x, r, &self.w1, &n),
        }
        let t = emp(&[r, RK], Kind::Float);
        if let DecWeight::Nvfp4 { codes, scales, scale2 } = &self.down_l.dec {
            let ws_b = ffi::gemv_ws_bytes(r.min(8), self.down_l.n, self.down_l.k);
            let ws = emp(&[ws_b], Kind::Uint8);
            ffi::hc_down_nvfp4_mid2(&n, r, codes, scales, *scale2, self.down_l.k, self.down_l.n, &t, post.as_ref(), self.inject, &ws);
        } else {
            let d = self.down_l.fwd(&n);
            ffi::hc_mid2(&d, &t, post.as_ref(), r, self.inject);
        }
        if let DecWeight::Nvfp4 { codes, scales, scale2 } = &self.up_l.dec {
            ffi::hc_upmix_nvfp4(&t, r, codes, scales, *scale2, &n, &mixed);
        } else {
            let g = self.up_l.fwd(&t);
            ffi::hc_mix2(&g, &n, &mixed, r);
        }
        (post, mixed)
    }
}

pub struct Gdn {
    qkvz: DenseLin, // fused [qkv(8192) | z(4096)] = [12288, 2048] NVFP4
    o: DenseLin,
    ab: DenseLin,
    conv: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    norm: Tensor,
}

impl Gdn {
    fn load(ck: &Checkpoint, key: &str) -> Self {
        let qkvz = Tensor::cat(&[
            ck.get(&format!("{key}.in_proj_qkv.weight")),
            ck.get(&format!("{key}.in_proj_z.weight")),
        ], 0);
        let ab = Tensor::cat(&[
            ck.get(&format!("{key}.in_proj_a.weight")),
            ck.get(&format!("{key}.in_proj_b.weight")),
        ], 0);
        // GDN qkvz/out: NVFP4 in mixed mode (matches vLLM recipe: 1.01B params -> 0.56 GB)
        Gdn {
            qkvz: DenseLin::from_bf16(qkvz, true, true),
            o: DenseLin::from_bf16(ck.get(&format!("{key}.out_proj.weight")), true, true),
            ab: DenseLin::from_bf16(ab, false, true),
            conv: ck.get(&format!("{key}.conv1d.weight")).to_kind(Kind::BFloat16).contiguous(),
            a_log: f32(&ck.get(&format!("{key}.A_log"))).contiguous(),
            dt_bias: f32(&ck.get(&format!("{key}.dt_bias"))).contiguous(),
            norm: f32(&ck.get(&format!("{key}.norm.weight"))).contiguous(),
        }
    }
}

pub struct Qsa {
    qkv_idx: DenseLin, // fused [q(8192) | k(512) | v(512) | idx(640)] = [9856, 2048] FP8
    o: DenseLin,
    qn: Tensor,
    kn: Tensor,
    iqn: Tensor,
    ikn: Tensor,
}

impl Qsa {
    fn load(ck: &Checkpoint, key: &str) -> Self {
        // QSA q/k/v/o/idx: FP8 in mixed mode (matches vLLM recipe: attention kept high-precision FP8!)
        let qkv_idx = Tensor::cat(&[
            ck.get(&format!("{key}.q_proj.weight")),
            ck.get(&format!("{key}.k_proj.weight")),
            ck.get(&format!("{key}.v_proj.weight")),
            ck.get(&format!("{key}.indexer.index_qk_proj.weight")),
        ], 0);
        let g = |n: &str| ck.get(&format!("{key}.{n}.weight")).to_kind(Kind::BFloat16).contiguous();
        Qsa {
            qkv_idx: DenseLin::from_bf16(qkv_idx, false, true),
            o: DenseLin::from_bf16(ck.get(&format!("{key}.o_proj.weight")), false, true),
            qn: g("q_norm"),
            kn: g("k_norm"),
            iqn: g("indexer.q_layernorm"),
            ikn: g("indexer.k_layernorm"),
        }
    }
}

pub struct Moe {
    gate: DenseLin,  // [257, 2048]: 256 router rows + 1 shared_expert_gate row
    sh_gu: DenseLin, // fused [sh_g(512) | sh_u(512)] = [1024, 2048] NVFP4
    sh_d: DenseLin,
    w1: Tensor, s1: Tensor, g1: Tensor, // [256, 512, 1024] U8, [256, 512, 128] U8, [256] F32
    w3: Tensor, s3: Tensor, g3: Tensor, // [256, 512, 1024] U8, [256, 512, 128] U8, [256] F32
    w2: Tensor, s2: Tensor, g2: Tensor, // [256, 2048, 256] U8, [256, 2048, 32] U8, [256] F32
}

impl Moe {
    fn load_experts_nvfp4(ck: &Checkpoint, key: &str, proj: &str, rows: i64, cols: i64) -> (Tensor, Tensor, Tensor) {
        use rayon::prelude::*;
        let e_n = MOE_E as usize;
        let w_bytes = (rows * cols / 2) as usize;
        let s_bytes = (rows * cols / 16) as usize;
        let is_compressed = ck.has(&format!("{key}.experts.0.{proj}.weight_packed"));
        let w_suffix = if is_compressed { "weight_packed" } else { "weight" };
        let g_suffix = if is_compressed { "weight_global_scale" } else { "weight_scale_2" };

        let w_host = Tensor::empty([MOE_E, rows, cols / 2], (Kind::Uint8, Device::Cpu));
        let s_host = Tensor::empty([MOE_E, rows, cols / 16], (Kind::Uint8, Device::Cpu));
        let wp = w_host.data_ptr() as usize;
        let sp = s_host.data_ptr() as usize;

        let srcs: Vec<(usize, usize, f32)> = (0..e_n).map(|e| {
            let ek = format!("{key}.experts.{e}.{proj}");
            let wb = ck.bytes(&format!("{ek}.{w_suffix}"));
            let sb = ck.bytes(&format!("{ek}.weight_scale"));
            debug_assert_eq!(wb.len(), w_bytes);
            debug_assert_eq!(sb.len(), s_bytes);
            let gv = ck.get_f32_scalar(&format!("{ek}.{g_suffix}"));
            let sc = if is_compressed { if gv != 0.0 { 1.0 / gv } else { 0.0 } } else { gv };
            (wb.as_ptr() as usize, sb.as_ptr() as usize, sc)
        }).collect();

        srcs.par_iter().enumerate().for_each(|(e, &(ws_ptr, ss_ptr, _))| unsafe {
            std::ptr::copy_nonoverlapping(ws_ptr as *const u8, (wp + e * w_bytes) as *mut u8, w_bytes);
            std::ptr::copy_nonoverlapping(ss_ptr as *const u8, (sp + e * s_bytes) as *mut u8, s_bytes);
        });
        let g_vals: Vec<f32> = srcs.iter().map(|&(_, _, sc)| sc).collect();

        let w_dev = w_host.to_device(ck.dev);
        let s_dev = s_host.to_device(ck.dev);
        let g_dev = Tensor::from_slice(&g_vals).to_device(ck.dev);
        (w_dev, s_dev, g_dev)
    }

    fn load(ck: &Checkpoint, key: &str) -> Self {
        let (w1, s1, g1) = Self::load_experts_nvfp4(ck, key, "gate_proj", MOE_I, D);
        let (w3, s3, g3) = Self::load_experts_nvfp4(ck, key, "up_proj", MOE_I, D);
        let (w2, s2, g2) = Self::load_experts_nvfp4(ck, key, "down_proj", D, MOE_I);
        let gate_w = Tensor::cat(&[
            ck.get(&format!("{key}.gate.weight")),
            ck.get(&format!("{key}.shared_expert_gate.weight")),
        ], 0);
        let sh_gu_w = Tensor::cat(&[
            ck.get(&format!("{key}.shared_expert.gate_proj.weight")),
            ck.get(&format!("{key}.shared_expert.up_proj.weight")),
        ], 0);
        // Shared expert: NVFP4 in mixed mode; router: FP8
        Moe {
            gate: DenseLin::from_bf16(gate_w, false, true),
            sh_gu: DenseLin::from_bf16(sh_gu_w, true, true),
            sh_d: DenseLin::from_bf16(ck.get(&format!("{key}.shared_expert.down_proj.weight")), true, true),
            w1, s1, g1, w3, s3, g3, w2, s2, g2,
        }
    }

    fn fwd(&self, x: &Tensor) -> Tensor {
        let r = x.size()[0];
        let (gl, gu) = if r > DEC_ROWS {
            let x_bf = x.to_kind(Kind::BFloat16);
            (self.gate.fwd_bf16(&x_bf), self.sh_gu.fwd_bf16(&x_bf))
        } else {
            (self.gate.fwd(x), self.sh_gu.fwd(x))
        };
        let idx = emp(&[r, MOE_TOPK], Kind::Int64);
        let w = emp(&[r, MOE_TOPK], Kind::Float);
        ffi::moe_route(&gl, r, &idx, &w);
        let h = emp(&[r, MOE_I], Kind::Float);
        ffi::moe_silu_mul_packed(&gu, &h, r, MOE_I);
        let dd = self.sh_d.fwd(&h);
        let out = emp(&[r, D], Kind::Float);
        ffi::moe_gate_scale(&gl, MOE_E, &dd, &out);

        let ws = emp(&[ffi::moe_ws_bytes(r)], Kind::Uint8);
        ffi::moe_experts_nvfp4(
            x, r, &idx, &w,
            &self.w1, &self.s1, &self.g1,
            &self.w3, &self.s3, &self.g3,
            &self.w2, &self.s2, &self.g2,
            Some(&out), &out, &ws,
        );
        out
    }

    /// BF16-native prefill MoE: zero F32<->BF16 casts, writes shared directly into `out` FP32 and atomicAdds routed experts!
    fn fwd_bf16(&self, x_bf16: &Tensor) -> Tensor {
        let r = x_bf16.size()[0];
        let gl = self.gate.fwd_bf16_raw(x_bf16);
        let gu = self.sh_gu.fwd_bf16_raw(x_bf16);
        let idx = emp(&[r, MOE_TOPK], Kind::Int64);
        let w = emp(&[r, MOE_TOPK], Kind::Float);
        ffi::moe_route_bf16(&gl, r, &idx, &w);
        let h = emp(&[r, MOE_I], Kind::BFloat16);
        ffi::moe_silu_mul_packed_bf16(&gu, &h, r, MOE_I);
        let dd = self.sh_d.fwd_bf16_raw(&h);
        let out = emp(&[r, D], Kind::Float);
        ffi::moe_gate_scale_bf16(&gl, MOE_E, &dd, &out);

        let ws = emp(&[ffi::moe_ws_bytes(r)], Kind::Uint8);
        if ffi::moe_use_tc(r) {
            ffi::moe_experts_nvfp4_bf16(
                x_bf16, r, &idx, &w,
                &self.w1, &self.s1, &self.g1,
                &self.w3, &self.s3, &self.g3,
                &self.w2, &self.s2, &self.g2,
                Some(&out), &out, &ws,
            );
        } else {
            let x_f32 = x_bf16.to_kind(Kind::Float);
            ffi::moe_experts_nvfp4(
                &x_f32, r, &idx, &w,
                &self.w1, &self.s1, &self.g1,
                &self.w3, &self.s3, &self.g3,
                &self.w2, &self.s2, &self.g2,
                Some(&out), &out, &ws,
            );
        }
        out
    }
}

pub struct Ple {
    kp: DenseLin,
    vp: DenseLin,
    nk1: Tensor,
    nq1: Tensor,
    nc1: Tensor,
    conv: Tensor,
    mult: [i64; 3],
    off: [i64; 16],
    size: [i64; 16],
    weight_scale: f32,
    shards: Vec<(*const u8, i64, i64)>, // (ptr, rows, cols=128)
    shard_rows: i64,                   // uniform shard rows for O(1) lookup
}
unsafe impl Send for Ple {}
unsafe impl Sync for Ple {}

impl Ple {
    fn load(ck: &Checkpoint, key: &str) -> (Self, HashSet<usize>) {
        let pre = format!("{key}.ple_embedding.");
        let i64s = |n: &str| -> Vec<i64> { Vec::<i64>::try_from(ck.get_on(&format!("{pre}{n}"), Device::Cpu)).unwrap() };
        let m = i64s("layer_multipliers");
        let o = i64s("ngram_heads_offsets");
        let s = i64s("ngram_heads_vocab_sizes");
        let ws = ck.get_f32_scalar(&format!("{pre}ngram_embedding.weight_scale"));
        let (shards, keep_files) = ck.ple_shards(&format!("{pre}ngram_embedding."));
        let shard_rows = shards[0].1;
        let total_rows: i64 = shards.iter().map(|sh| sh.1).sum();
        assert_eq!(shards[0].2, 128, "expected PLE head dim 128, got {}", shards[0].2);
        assert!(o[15] + s[15] <= total_rows, "PLE heads address {} > {total_rows}", o[15] + s[15]);
        eprintln!("[qwen4] PLE FP8 table: {} shards, {} rows x 128 ({:.1} GB), scale={ws:.6}",
                  shards.len(), total_rows, (total_rows * 128) as f64 / 1e9);
        let g1 = |n: &str| (f32(&ck.get(&format!("{key}.{n}.weight"))) + 1.0).contiguous();
        let ple = Ple {
            kp: DenseLin::from_bf16(ck.get(&format!("{key}.key_proj.weight")), false, true),
            vp: DenseLin::from_bf16(ck.get(&format!("{key}.value_proj.weight")), false, true),
            nk1: g1("norm_key"),
            nq1: g1("norm_query"),
            nc1: g1("norm_conv"),
            conv: ck.get(&format!("{key}.conv1d.weight")).to_kind(Kind::BFloat16).contiguous(),
            mult: [m[0], m[1], m[2]],
            off: o.try_into().unwrap(),
            size: s.try_into().unwrap(),
            weight_scale: ws,
            shards,
            shard_rows,
        };
        (ple, keep_files)
    }

    pub fn rows_at(&self, id: impl Fn(usize) -> i64, p0: usize, n: usize) -> Vec<i64> {
        let mut out = Vec::with_capacity(n * 16);
        for t in p0..p0 + n {
            let sh = |s: usize| if t >= s && (t - s..t).all(|i| id(i) != EOS) { id(t - s) } else { EOS };
            let (t0, t1, t2) = (sh(0), sh(1), sh(2));
            let bi = t0.wrapping_mul(self.mult[0]) ^ t1.wrapping_mul(self.mult[1]);
            let tri = bi ^ t2.wrapping_mul(self.mult[2]);
            for h in 0..16 {
                let v = if h < 8 { bi } else { tri };
                out.push(v.rem_euclid(self.size[h]) + self.off[h]);
            }
        }
        out
    }

    #[inline]
    fn row_ptr(&self, row: i64) -> *const u8 {
        let si = (row / self.shard_rows) as usize;
        let lr = (row % self.shard_rows) as usize;
        debug_assert!(si < self.shards.len() && (lr as i64) < self.shards[si].1);
        unsafe { self.shards[si].0.add(lr * 128) }
    }

    /// Gather `rows.len()` rows of 128 FP8 bytes from mmap'd PLE shards in parallel (with MADV_WILLNEED batching).
    pub fn pack_rows(&self, rows: &[i64]) -> Vec<u8> {
        use rayon::prelude::*;
        extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
        let n = rows.len();
        let mut host = vec![0u8; n * 128];
        // Always issue MADV_WILLNEED + parallel gather so cold NVMe pages fault concurrently instead of serially!
        let mut pages: Vec<usize> = rows.iter().map(|&r| (self.row_ptr(r) as usize) & !4095).collect();
        pages.sort_unstable();
        pages.dedup();
        for &pg in &pages { unsafe { madvise(pg as *mut _, 4096, 3 /* MADV_WILLNEED */); } }
        let hp = host.as_mut_ptr() as usize;
        (0..n).into_par_iter().for_each(|i| {
            let src = self.row_ptr(rows[i]);
            unsafe { std::ptr::copy_nonoverlapping(src, (hp + i * 128) as *mut u8, 128); }
        });
        host
    }

    pub fn pack_for_seq(&self, seq: &Seq, next_ids: &[i64]) -> Vec<u8> {
        let base = seq.tokens.len();
        let rows = self.rows_at(|i| if i < base { seq.tokens[i] } else { next_ids[i - base] }, base, next_ids.len());
        self.pack_rows(&rows)
    }

    fn apply(&self, x: &Tensor, packed_dev: &Tensor, rows: &[(i64, i64)], wins: &[&Tensor]) -> Tensor {
        let r = x.size()[0];
        let emb = emp(&[r, D], Kind::Float);
        ffi::ple_decode_fp8(packed_dev, self.weight_scale, &emb, r);
        let key = self.kp.fwd(&emb);
        let value = self.vp.fwd(&emb);
        let gated = emp(&[r, F], Kind::Float);
        let nrm = emp(&[r, F], Kind::Float);
        for (&(r0, t), win) in rows.iter().zip(wins) {
            let n = |a: &Tensor| a.narrow(0, r0, t);
            ffi::ple_apply(&n(x), &n(&key), &n(&value), &self.nk1, &self.nq1, &self.nc1, &self.conv, win, &n(&gated), &n(&nrm), t);
        }
        nrm
    }
}

pub enum Attn { Gdn(Gdn), Qsa(Qsa) }

pub struct Layer {
    pub idx: usize,
    pub hca: Hc,
    pub attn: Attn,
    pub hcm: Hc,
    pub moe: Moe,
}

pub enum LayerState {
    Gdn { s: Tensor, conv: Tensor },
    Qsa { kc: Tensor, ks: Tensor, vc: Tensor, vs: Tensor, pooled: Tensor, ring: Tensor },
}

pub struct KvPool {
    pub total: i64,
    kc: Vec<Tensor>,
    ks: Vec<Tensor>,
    vc: Vec<Tensor>,
    vs: Vec<Tensor>,
    pooled: Vec<Tensor>,
}

pub struct GdnPend {
    y: Tensor,  // [n_layers, 8, GDN_C] F32
    ab: Tensor, // [n_layers, 8, 2 * GDN_NV] F32
    pn: Tensor, // [n_layers] I32
}

impl GdnPend {
    fn new(n_layers: usize) -> Self {
        let dev = Device::Cuda(0);
        GdnPend {
            y: Tensor::zeros([n_layers as i64, 8, GDN_C], (Kind::Float, dev)),
            ab: Tensor::zeros([n_layers as i64, 8, 2 * GDN_NV], (Kind::Float, dev)),
            pn: Tensor::zeros([n_layers as i64], (Kind::Int, dev)),
        }
    }
    fn ptr(&self, li: usize) -> [usize; 3] {
        [
            self.y.get(li as i64).data_ptr() as usize,
            self.ab.get(li as i64).data_ptr() as usize,
            (self.pn.data_ptr() as usize) + li * 4,
        ]
    }
}

pub struct Seq {
    pub states: Vec<LayerState>,
    pub ple_win: Tensor, // [9, 8192] F32
    pub pos: i64,
    pub cap: i64,
    pub tokens: Vec<i64>,
    pend_gdn: Vec<Option<(Tensor, Tensor, Tensor)>>, // (qkv, y, ab) per layer
    pend_ple: Option<Tensor>,
    gdn_gp: GdnPend, // fused pending-commit buffer for speculative verify/commit
}

pub struct Model {
    pub n_layers: usize,
    pub ple_layer: usize,
    pub embed: Tensor, // [248320, 2048] BF16
    pub layers: Vec<Layer>,
    pub ple: Ple,
    pub mixer: Hc,
    pub lm_head: DenseLin,
    pub qsa_indices: Vec<usize>,
    _ck: Checkpoint, // keeps PLE mmap alive!
}

type PendApply = Option<(Tensor, Tensor)>;
fn flush_apply(x: &Tensor, pend: PendApply) {
    if let Some((post, m)) = pend { ffi::hc_apply(x, &post, &m, x.size()[0]); }
}

impl Model {
    pub fn load(dir: &Path) -> Self {
        let t0 = std::time::Instant::now();
        let dev = Device::Cuda(0);
        let ck = Checkpoint::open(dir, dev);
        let tc = ck.text_cfg();
        let n_layers = tc["num_hidden_layers"].as_u64().unwrap() as usize;
        assert_eq!(n_layers, 40, "expected 40 layers for Qwen4-35B-A3B");
        assert_eq!(tc["hidden_size"].as_i64().unwrap(), D);
        let ple_ids: Vec<usize> = tc["ple_layer_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize - 1).collect();
        assert_eq!(ple_ids, vec![1], "expected ple_layer_ids=[2] (0-based layer 1)");
        let ple_layer = ple_ids[0];
        let layer_types: Vec<String> = tc["layer_types"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();

        eprintln!("[qwen4] loading {} (dense mode: {:?})...", dir.display(),
                  match dense_mode() { DenseMode::Mixed => "mixed(nvfp4+fp8)", DenseMode::Fp8 => "fp8", DenseMode::Bf16 => "bf16" });

        let embed = ck.get(&format!("{P}embed_tokens.weight")).to_kind(Kind::BFloat16).contiguous();
        let mixer = Hc::load(&ck, &format!("{P}hyper_connection_mixer"), false);
        // lm_head is only ever run on <= 64 rows; drop its BF16 copy if quantized to save 1.02 GB!
        let lm_head = DenseLin::from_bf16(ck.get("lm_head.weight"), false, false);

        let (ple, keep_files) = Ple::load(&ck, &format!("{P}layers.{ple_layer}.ple"));

        let mut layers = Vec::with_capacity(n_layers);
        let mut qsa_indices = Vec::new();
        for l in 0..n_layers {
            let lp = format!("{P}layers.{l}");
            let hca = Hc::load(&ck, &format!("{lp}.attn_hyper_connection"), true);
            let attn = if layer_types[l] == "full_attention" {
                qsa_indices.push(l);
                Attn::Qsa(Qsa::load(&ck, &format!("{lp}.self_attn")))
            } else {
                Attn::Gdn(Gdn::load(&ck, &format!("{lp}.linear_attn")))
            };
            let hcm = Hc::load(&ck, &format!("{lp}.mlp_hyper_connection"), true);
            let moe = Moe::load(&ck, &format!("{lp}.mlp"));
            layers.push(Layer { idx: l, hca, attn, hcm, moe });
            if (l + 1) % 10 == 0 {
                eprintln!("[qwen4] loaded layers 0..{l} ({:.1}s)", t0.elapsed().as_secs_f64());
            }
        }
        ck.clear_cache();
        ck.release_shards(&keep_files);
        tch::Cuda::synchronize(0);
        eprintln!("[qwen4] model ready in {:.1}s ({} layers, {} QSA, {} GDN)",
                  t0.elapsed().as_secs_f64(), n_layers, qsa_indices.len(), n_layers - qsa_indices.len());
        Model { n_layers, ple_layer, embed, layers, ple, mixer, lm_head, qsa_indices, _ck: ck }
    }

    pub fn new_kv_pool(&self, total: i64) -> KvPool {
        assert_eq!(total % 4, 0);
        let n = self.qsa_indices.len();
        let mut kc = Vec::with_capacity(n);
        let mut ks = Vec::with_capacity(n);
        let mut vc = Vec::with_capacity(n);
        let mut vs = Vec::with_capacity(n);
        let mut pooled = Vec::with_capacity(n);
        for _ in 0..n {
            kc.push(emp(&[total, QSA_HK, QSA_D], Kind::Uint8));
            ks.push(emp(&[total, QSA_HK], Kind::Float));
            vc.push(emp(&[total, QSA_HK, QSA_D], Kind::Uint8));
            vs.push(emp(&[total, QSA_HK], Kind::Float));
            pooled.push(emp(&[total / 4, 128], Kind::BFloat16));
        }
        let gib = (total as f64 * (QSA_HK * QSA_D * 2 + QSA_HK * 8 + 64) as f64 * n as f64) / (1u64 << 30) as f64;
        eprintln!("[qwen4] KV pool: {total} tokens ({n} QSA layers, {:.2} GiB)", gib);
        KvPool { total, kc, ks, vc, vs, pooled }
    }

    pub fn new_seq_in(&self, pool: &KvPool, base: i64, cap: i64) -> Seq {
        assert!(base % 4 == 0 && cap % 4 == 0 && base + cap <= pool.total);
        let dev = Device::Cuda(0);
        let mut states = Vec::with_capacity(self.n_layers);
        let mut qi = 0usize;
        for l in &self.layers {
            match l.attn {
                Attn::Gdn(_) => states.push(LayerState::Gdn {
                    s: Tensor::zeros([GDN_NV, GDN_D, GDN_D], (Kind::Float, dev)),
                    conv: Tensor::zeros([GDN_C, 3], (Kind::Float, dev)),
                }),
                Attn::Qsa(_) => {
                    states.push(LayerState::Qsa {
                        kc: pool.kc[qi].narrow(0, base, cap),
                        ks: pool.ks[qi].narrow(0, base, cap),
                        vc: pool.vc[qi].narrow(0, base, cap),
                        vs: pool.vs[qi].narrow(0, base, cap),
                        pooled: pool.pooled[qi].narrow(0, base / 4, cap / 4),
                        ring: Tensor::zeros([32, 128], (Kind::Float, dev)),
                    });
                    qi += 1;
                }
            }
        }
        Seq {
            states,
            ple_win: Tensor::zeros([9, F], (Kind::Float, dev)),
            pos: 0,
            cap,
            tokens: Vec::new(),
            pend_gdn: (0..self.n_layers).map(|_| None).collect(),
            pend_ple: None,
            gdn_gp: GdnPend::new(self.n_layers),
        }
    }

    /// Flush any fused pending GDN rows into `seq.states` and clear `pn` (call before prefill/checkpoint/reuse).
    pub fn gdn_flush(&self, seq: &Seq) {
        let dummy = Tensor::empty([0], (Kind::Float, Device::Cuda(0)));
        for l in &self.layers {
            if let (Attn::Gdn(g), LayerState::Gdn { s, .. }) = (&l.attn, &seq.states[l.idx]) {
                let y = seq.gdn_gp.y.get(l.idx as i64);
                let ab = seq.gdn_gp.ab.get(l.idx as i64);
                ffi::gdn_recur_segs_p(&y, &ab, &dummy, &g.a_log, &g.dt_bias, &g.norm,
                                      &ffi::Segs::new(&[(0, 0)], &[s]), None, None, false, &[seq.gdn_gp.ptr(l.idx)]);
            }
        }
        let _ = seq.gdn_gp.pn.shallow_clone().zero_();
    }

    /// Discard pending GDN rows (when states are being zeroed or overwritten by a checkpoint restore).
    pub fn gdn_discard(&self, seq: &Seq) {
        let _ = seq.gdn_gp.pn.shallow_clone().zero_();
    }

    pub fn reset(&self, seq: &mut Seq) {
        self.gdn_discard(seq);
        for st in &mut seq.states {
            match st {
                LayerState::Gdn { s, conv } => { let _ = s.zero_(); let _ = conv.zero_(); }
                LayerState::Qsa { ring, .. } => { let _ = ring.zero_(); }
            }
        }
        let _ = seq.ple_win.zero_();
        seq.pos = 0;
        seq.tokens.clear();
        for p in &mut seq.pend_gdn { *p = None; }
        seq.pend_ple = None;
    }

    /// Copy sequence state (KV range moved/resized in pool).
    #[allow(dead_code)]
    pub fn reseat(&self, seq: &mut Seq, pool: &KvPool, base: i64, cap: i64, copy_rows: bool) {
        let used = seq.pos;
        let mut qi = 0usize;
        for st in &mut seq.states {
            if let LayerState::Qsa { kc, ks, vc, vs, pooled, .. } = st {
                let (nkc, nks) = (pool.kc[qi].narrow(0, base, cap), pool.ks[qi].narrow(0, base, cap));
                let (nvc, nvs) = (pool.vc[qi].narrow(0, base, cap), pool.vs[qi].narrow(0, base, cap));
                let npl = pool.pooled[qi].narrow(0, base / 4, cap / 4);
                if copy_rows && used > 0 {
                    nkc.narrow(0, 0, used).copy_(&kc.narrow(0, 0, used));
                    nks.narrow(0, 0, used).copy_(&ks.narrow(0, 0, used));
                    nvc.narrow(0, 0, used).copy_(&vc.narrow(0, 0, used));
                    nvs.narrow(0, 0, used).copy_(&vs.narrow(0, 0, used));
                    let g = used / 4;
                    if g > 0 { npl.narrow(0, 0, g).copy_(&pooled.narrow(0, 0, g)); }
                }
                *kc = nkc; *ks = nks; *vc = nvc; *vs = nvs; *pooled = npl;
                qi += 1;
            }
        }
        seq.cap = cap;
    }

    pub fn embed_stack(&self, ids: &Tensor) -> Tensor {
        let e = self.embed.index_select(0, ids).to_kind(Kind::Float);
        e.unsqueeze(1).expand([ids.size()[0], H, D], false).contiguous()
    }

    pub fn embed_stack_bf16(&self, ids: &Tensor) -> Tensor {
        let e = self.embed.index_select(0, ids);
        e.unsqueeze(1).expand([ids.size()[0], H, D], false).contiguous()
    }

    /// Single-layer attention + MLP HC mix (for decode/verify chains of <= 64 rows).
    fn block_pend(
        l: &Layer,
        sts: &[&LayerState],
        x: &Tensor,
        rows: &[(i64, i64)],
        pos: &Tensor,
        commit: bool,
        gdn_pp: Option<&[[usize; 3]]>,
        apply: Option<(&Tensor, &Tensor)>,
        tap_out: Option<&Tensor>,
        prof: Option<&mut [f64; 10]>,
    ) -> (Option<(Tensor, Tensor, Tensor)>, PendApply) {
        let mut t = if prof.is_some() { tch::Cuda::synchronize(0); std::time::Instant::now() } else { std::time::Instant::now() };
        let mark = |idx: usize, p: &mut Option<&mut [f64; 10]>, t: &mut std::time::Instant| {
            if let Some(arr) = p.as_deref_mut() {
                tch::Cuda::synchronize(0);
                let now = std::time::Instant::now();
                arr[idx] += (now - *t).as_secs_f64() * 1e3;
                *t = now;
            }
        };
        let mut prof = prof;
        let r = x.size()[0];
        let (post, a_in) = l.hca.mix_after(x, apply);
        if let Some(tbuf) = tap_out {
            tbuf.shallow_clone().copy_(&a_in);
        }
        mark(0, &mut prof, &mut t);
        let mut pending = None;
        let a = match &l.attn {
            Attn::Gdn(g) => {
                let (ss, cs): (Vec<&Tensor>, Vec<&Tensor>) = sts.iter()
                    .map(|st| match st { LayerState::Gdn { s, conv } => (s, conv), _ => unreachable!() }).unzip();
                let (ss, cs) = (ffi::Segs::new(rows, &ss), ffi::Segs::new(rows, &cs));
                let qkvz = g.qkvz.fwd(&a_in);
                let qkv = qkvz.narrow(1, 0, GDN_C);
                let z = qkvz.narrow(1, GDN_C, GDN_NV * GDN_D);
                let ab = g.ab.fwd(&a_in);
                mark(1, &mut prof, &mut t);
                let y = emp(&[r, GDN_C], Kind::Float);
                let out = emp(&[r, GDN_NV * GDN_D], Kind::Float);
                ffi::gdn_conv_segs(&qkv, &cs, &g.conv, &y);
                match gdn_pp {
                    Some(pp) => ffi::gdn_recur_segs_p(&y, &ab, &z, &g.a_log, &g.dt_bias, &g.norm, &ss, None, Some(&out), commit, pp),
                    None => ffi::gdn_recur_segs(&y, &ab, &z, &g.a_log, &g.dt_bias, &g.norm, &ss, None, Some(&out), commit),
                }
                if commit {
                    ffi::gdn_conv_commit_segs(&qkv, &cs, None);
                } else {
                    pending = Some((qkv, y, ab));
                }
                mark(2, &mut prof, &mut t);
                let o = g.o.fwd(&out);
                mark(1, &mut prof, &mut t);
                o
            }
            Attn::Qsa(q) => {
                let all = q.qkv_idx.fwd(&a_in);
                let qp = all.narrow(1, 0, QSA_HQ * 512);
                let kp = all.narrow(1, QSA_HQ * 512, QSA_HK * QSA_D);
                let vp = all.narrow(1, QSA_HQ * 512 + QSA_HK * QSA_D, QSA_HK * QSA_D);
                let ip = all.narrow(1, QSA_HQ * 512 + 2 * QSA_HK * QSA_D, 640);
                mark(3, &mut prof, &mut t);
                let out = emp(&[r, QSA_HQ * QSA_D], Kind::Float);
                for (g_idx, (&(r0, t_len), st)) in rows.iter().zip(sts).enumerate() {
                    let LayerState::Qsa { kc, ks, vc, vs, pooled, ring } = st else { unreachable!() };
                    let n = |a: &Tensor| a.narrow(0, r0, t_len);
                    let p0 = pos.narrow(0, g_idx as i64, 1);
                    let qq = emp(&[t_len, QSA_HQ, QSA_D], Kind::Float);
                    let gate = emp(&[t_len, QSA_HQ, QSA_D], Kind::Float);
                    let qi = emp(&[t_len, 4, 128], Kind::Float);
                    ffi::qsa_pool(ring, &n(&ip), t_len, &p0, &q.ikn, pooled, None, None);
                    ffi::qsa_prep(&n(&qp), &n(&kp), &n(&vp), &n(&ip), t_len, &p0, &q.qn, &q.kn, &q.iqn,
                                  &qq, &gate, kc, ks, vc, vs, &qi, ring, None, None);
                    let ld = pooled.size()[0];
                    let sel = emp(&[t_len, SEL_LD], Kind::Int);
                    let cnt = emp(&[t_len], Kind::Int);
                    let rb = ((32i64 << 20) / ld.max(1)).clamp(1, t_len);
                    let scores = emp(&[rb, ld], Kind::Float);
                    mark(4, &mut prof, &mut t);
                    let mut a0 = 0;
                    while a0 < t_len {
                        let m = rb.min(t_len - a0);
                        let pa = if a0 == 0 { p0.shallow_clone() } else { &p0 + a0 };
                        ffi::qsa_select(&qi.narrow(0, a0, m), pooled, m, &pa, &scores, ld,
                                        &sel.narrow(0, a0, m), &cnt.narrow(0, a0, m), SEL_LD);
                        a0 += m;
                    }
                    mark(8, &mut prof, &mut t);
                    let splits = (2051 + 127) / 128;
                    let ml = emp(&[t_len * QSA_HQ * splits * 2], Kind::Float);
                    let acc = emp(&[t_len * QSA_HQ * splits * QSA_D], Kind::Float);
                    ffi::qsa_attn(&qq, t_len, &p0, Some((&sel, &cnt, SEL_LD)), kc, ks, vc, vs, &gate, &ml, &acc, splits, &n(&out));
                    mark(9, &mut prof, &mut t);
                }
                let o = q.o.fwd(&out);
                mark(3, &mut prof, &mut t);
                o
            }
        };
        let (post2, m_in) = l.hcm.mix_after(x, Some((post.as_ref().unwrap(), &a)));
        mark(0, &mut prof, &mut t);
        let m = l.moe.fwd(&m_in);
        mark(5, &mut prof, &mut t);
        (pending, Some((post2.unwrap(), m)))
    }

    /// Forward one sequence on `ids_dev [R]` (R <= 64), with pre-packed FP8 PLE `ple_dev [R * 16, 128] U8`
    /// and device position `pos_dev [1] I32`.
    /// If `taps_dev` is `Some([5, R, 2048] F32)`, writes the 5 DFlash2 target taps (entering layers 20,24,28,32,36).
    /// Returns `logits [R, VOCAB] F32`.
    pub fn step_dev(
        &self,
        seq: &mut Seq,
        ids_dev: &Tensor,
        ple_dev: &Tensor,
        pos_dev: &Tensor,
        commit: bool,
        taps_dev: Option<&Tensor>,
    ) -> Tensor {
        static LPROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let do_prof = *LPROF.get_or_init(|| std::env::var("QWEN4_LAYER_PROFILE").as_deref() == Ok("1"));
        let mut p_arr = [0.0f64; 10];
        let r = ids_dev.size()[0];
        let x = self.embed_stack(ids_dev);
        let rows = [(0i64, r)];
        let mut pend: PendApply = None;
        for l in &self.layers {
            if l.idx == self.ple_layer {
                let tp = if do_prof { tch::Cuda::synchronize(0); Some(std::time::Instant::now()) } else { None };
                flush_apply(&x, pend.take());
                let nrm = self.ple.apply(&x, ple_dev, &rows, &[&seq.ple_win]);
                if commit {
                    ffi::ple_commit(&seq.ple_win, &nrm, r, None);
                } else {
                    seq.pend_ple = Some(nrm);
                }
                if let Some(t0) = tp { tch::Cuda::synchronize(0); p_arr[6] += t0.elapsed().as_secs_f64() * 1e3; }
            }
            let tap_slot = TAP_LAYERS.iter().position(|&tl| tl == l.idx);
            let tap_slice = tap_slot.and_then(|si| taps_dev.map(|tb| tb.select(0, si as i64)));
            let gpp = (!commit && r <= 8).then(|| [seq.gdn_gp.ptr(l.idx)]);
            let (gp, p2) = Self::block_pend(l, &[&seq.states[l.idx]], &x, &rows, pos_dev, commit,
                                            gpp.as_ref().map(|a| a.as_slice()),
                                            pend.as_ref().map(|(a, b)| (a, b)), tap_slice.as_ref(),
                                            if do_prof { Some(&mut p_arr) } else { None });
            if !commit {
                seq.pend_gdn[l.idx] = gp;
            }
            pend = p2;
        }
        let tl = if do_prof { tch::Cuda::synchronize(0); Some(std::time::Instant::now()) } else { None };
        let (_, h) = self.mixer.mix_after(&x, pend.as_ref().map(|(a, b)| (a, b)));
        let lg = self.lm_head.fwd(&h);
        if let Some(t0) = tl {
            tch::Cuda::synchronize(0);
            p_arr[7] = t0.elapsed().as_secs_f64() * 1e3;
            let tot: f64 = p_arr.iter().sum();
            eprintln!("[lprof R={r} pos={}] hc={:.2} gdn_proj={:.2} gdn_k={:.2} qsa_proj={:.2} qsa_prep={:.2} qsa_sel={:.2} qsa_attn={:.2} moe={:.2} ple={:.2} lm_head={:.2} sum={:.2}ms",
                      seq.pos, p_arr[0], p_arr[1], p_arr[2], p_arr[3], p_arr[4], p_arr[8], p_arr[9], p_arr[5], p_arr[6], p_arr[7], tot);
        }
        lg
    }

    /// Commit the first `n` accepted rows of the last uncommitted `step_dev` into `seq`'s GDN/PLE states.
    /// Uses fused `gdn_pend_copy` for `n <= 8` so GDN state `S` is committed inside the next verify step!
    /// `nd_dev`: optional device int32 `[1]` (for CUDA graphs); if None, commits `n` rows.
    pub fn commit_dev(&self, seq: &mut Seq, n: i64, nd_dev: Option<&Tensor>) {
        if let Some(nrm) = &seq.pend_ple {
            ffi::ple_commit(&seq.ple_win, nrm, n, nd_dev);
        }
        let rows = [(0i64, n)];
        for l in &self.layers {
            if let Attn::Gdn(g) = &l.attn {
                if let Some((qkv, y, ab)) = &seq.pend_gdn[l.idx] {
                    let LayerState::Gdn { s, conv } = &seq.states[l.idx] else { unreachable!() };
                    let ss = ffi::Segs::new(&rows, &[s]);
                    let cs = ffi::Segs::new(&rows, &[conv]);
                    if n <= 8 {
                        ffi::gdn_pend_copy(y, ab, &ss, nd_dev, &[seq.gdn_gp.ptr(l.idx)], n);
                    } else {
                        ffi::gdn_recur_segs(y, ab, &Tensor::empty([0], (Kind::Float, Device::Cuda(0))),
                                            &g.a_log, &g.dt_bias, &g.norm, &ss, nd_dev, None, true);
                    }
                    ffi::gdn_conv_commit_segs(qkv, &cs, nd_dev);
                }
            }
        }
    }

    /// Simple eager single-sequence step (updates `seq.pos` and `seq.tokens` when `commit = true`).
    pub fn step(&self, seq: &mut Seq, ids: &[i64], commit: bool, taps_dev: Option<&Tensor>) -> Tensor {
        let dev = Device::Cuda(0);
        let packed = self.ple.pack_for_seq(seq, ids);
        let ple_dev = Tensor::from_slice(&packed).to_device(dev);
        let ids_dev = Tensor::from_slice(ids).to_device(dev);
        let pos_dev = Tensor::from_slice(&[seq.pos as i32]).to_device(dev);
        let logits = self.step_dev(seq, &ids_dev, &ple_dev, &pos_dev, commit, taps_dev);
        if commit {
            seq.pos += ids.len() as i64;
            seq.tokens.extend_from_slice(ids);
        }
        logits
    }

    /// Layer-major prefill of `ids` on `seq`. Commits all states and advances `seq.pos` / `seq.tokens`.
    /// If `tap_window > 0`, also returns the last `min(ids.len(), tap_window)` rows of the 5 DFlash2 taps
    /// as `[5, N_tap, 2048] F32` (for seeding DFlash2 context KV).
    /// Returns `(last_logits [1, VOCAB] F32, Option<taps [5, N_tap, 2048] F32>)`.
    pub fn prefill(&self, seq: &mut Seq, ids: &[i64], tap_window: usize) -> (Tensor, Option<Tensor>) {
        self.gdn_flush(seq);
        static PPROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let do_pprof = *PPROF.get_or_init(|| std::env::var("QWEN4_PREFILL_PROFILE").as_deref() == Ok("1"));
        let mut pf = [0.0f64; 10]; // 0:ple_host 1:ple_gpu 2:hc 3:gdn_proj 4:gdn_k 5:qsa_proj 6:qsa_sel 7:qsa_attn 8:moe 9:other
        let pm = |idx: usize, pf: &mut [f64; 10], t: &mut std::time::Instant| {
            if do_pprof {
                tch::Cuda::synchronize(0);
                let now = std::time::Instant::now();
                pf[idx] += (now - *t).as_secs_f64() * 1e3;
                *t = now;
            }
        };
        let total = ids.len();
        assert!(total > 0);
        // the KV rows of this store end at seq.cap: past it, writes land in the next store's rows (serve.rs admits within it)
        assert!(seq.pos + total as i64 <= seq.cap, "prefill past the store capacity: {} + {total} > {}", seq.pos, seq.cap);
        let dev = Device::Cuda(0);
        let macro_sz = prefill_macro() as usize;
        let sub_sz = prefill_chunk();
        let tap_keep = tap_window.min(total);
        let tap_start_global = total - tap_keep;
        let taps_out = (tap_keep > 0).then(|| emp(&[5, tap_keep as i64, D], Kind::Float));

        let mut last_logits: Option<Tensor> = None;
        let mut off = 0usize;
        while off < total {
            let mut t = std::time::Instant::now();
            let chunk_n = (total - off).min(macro_sz);
            let chunk_ids = &ids[off..off + chunk_n];
            let p0 = seq.pos;

            // Gather PLE rows for this macro chunk
            let base = seq.tokens.len();
            let ple_rows = self.ple.rows_at(
                |i| if i < base { seq.tokens[i] } else { chunk_ids[i - base] },
                base, chunk_n,
            );
            let ple_host = self.ple.pack_rows(&ple_rows);
            let ple_dev = Tensor::from_slice(&ple_host).view([chunk_n as i64 * 16, 128]).to_device(dev);
            pm(0, &mut pf, &mut t);

            let ids_dev = Tensor::from_slice(chunk_ids).to_device(dev);
            let use_bf16_pf = chunk_n as i64 > DEC_ROWS;
            let x = if use_bf16_pf { self.embed_stack_bf16(&ids_dev) } else { self.embed_stack(&ids_dev) };
            let n_subs = ((chunk_n as i64) + sub_sz - 1) / sub_sz;
            let pos_subs: Vec<Tensor> = (0..n_subs)
                .map(|si| Tensor::from_slice(&[(p0 + si * sub_sz) as i32]).to_device(dev))
                .collect();
            let mut pend: PendApply = None;
            pm(9, &mut pf, &mut t);

            for l in &self.layers {
                if l.idx == self.ple_layer {
                    if use_bf16_pf {
                        if let Some((po, yy)) = pend.take() {
                            ffi::hc_apply_xbf16_yf32(&x, &po, &yy, chunk_n as i64);
                        }
                        let mut a = 0i64;
                        while a < chunk_n as i64 {
                            let m = sub_sz.min(chunk_n as i64 - a);
                            let xs_f32 = x.narrow(0, a, m).to_kind(Kind::Float);
                            let nrm = self.ple.apply(&xs_f32, &ple_dev.narrow(0, a * 16, m * 16), &[(0, m)], &[&seq.ple_win]);
                            ffi::ple_commit(&seq.ple_win, &nrm, m, None);
                            x.narrow(0, a, m).copy_(&xs_f32);
                            a += m;
                        }
                    } else {
                        flush_apply(&x, pend.take());
                        let mut a = 0i64;
                        while a < chunk_n as i64 {
                            let m = sub_sz.min(chunk_n as i64 - a);
                            let nrm = self.ple.apply(&x.narrow(0, a, m), &ple_dev.narrow(0, a * 16, m * 16), &[(0, m)], &[&seq.ple_win]);
                            ffi::ple_commit(&seq.ple_win, &nrm, m, None);
                            a += m;
                        }
                    }
                    pm(1, &mut pf, &mut t);
                }
                let tap_slot = TAP_LAYERS.iter().position(|&tl| tl == l.idx);
                if use_bf16_pf {
                    // Layer-major BF16-native prefill: zero F32<->BF16 casts, zero min_all/post_all copies, zero-pout MoE!
                    let post_all = emp(&[chunk_n as i64, H], Kind::Float);
                    let min_all = emp(&[chunk_n as i64, D], Kind::BFloat16);
                    let mut a = 0i64;
                    let mut si = 0usize;
                    while a < chunk_n as i64 {
                        let m = sub_sz.min(chunk_n as i64 - a);
                        let xs = x.narrow(0, a, m);
                        let ap_sub = pend.as_ref().map(|(po, yy)| (po.narrow(0, a, m), yy.narrow(0, a, m)));
                        let a_in = emp(&[m, D], Kind::BFloat16);
                        let post_a = l.hca.mix_after_xbf16_into(&xs, ap_sub.as_ref().map(|(p, y)| (p, y)), None, &a_in);
                        pm(2, &mut pf, &mut t);

                        if let (Some(ts), Some(tb)) = (tap_slot, &taps_out) {
                            let g0 = off + a as usize;
                            let g1 = g0 + m as usize;
                            if g1 > tap_start_global {
                                let s0 = tap_start_global.saturating_sub(g0);
                                let cnt = g1 - g0.max(tap_start_global);
                                let d0 = g0.max(tap_start_global) - tap_start_global;
                                tb.select(0, ts as i64).narrow(0, d0 as i64, cnt as i64)
                                    .copy_(&a_in.narrow(0, s0 as i64, cnt as i64));
                            }
                        }

                        let pos_sub = &pos_subs[si];
                        let attn_out = match &l.attn {
                            Attn::Gdn(g) => {
                                let LayerState::Gdn { s, conv } = &seq.states[l.idx] else { unreachable!() };
                                let (ss, cs) = (ffi::Segs::new(&[(0, m)], &[s]), ffi::Segs::new(&[(0, m)], &[conv]));
                                let qkvz = g.qkvz.fwd_bf16_raw(&a_in);
                                let ab = g.ab.fwd_bf16_raw(&a_in);
                                let qkv = qkvz.narrow(1, 0, GDN_C);
                                let z = qkvz.narrow(1, GDN_C, GDN_NV * GDN_D);
                                pm(3, &mut pf, &mut t);
                                let y = emp(&[m, GDN_C], Kind::Float);
                                let out = emp(&[m, GDN_NV * GDN_D], Kind::BFloat16);
                                ffi::gdn_conv_segs_bf16(&qkv, &cs, &g.conv, &y);
                                ffi::gdn_recur_segs_bf16(&y, &ab, &z, &g.a_log, &g.dt_bias, &g.norm, &ss, None, Some(&out), true);
                                ffi::gdn_conv_commit_segs_bf16(&qkv, &cs, None);
                                pm(4, &mut pf, &mut t);
                                let o = g.o.fwd_bf16_raw(&out);
                                pm(3, &mut pf, &mut t);
                                o
                            }
                            Attn::Qsa(q) => {
                                let LayerState::Qsa { kc, ks, vc, vs, pooled, ring } = &seq.states[l.idx] else { unreachable!() };
                                let all = q.qkv_idx.fwd_bf16_raw(&a_in);
                                let qp = all.narrow(1, 0, QSA_HQ * 512);
                                let kp = all.narrow(1, QSA_HQ * 512, QSA_HK * QSA_D);
                                let vp = all.narrow(1, QSA_HQ * 512 + QSA_HK * QSA_D, QSA_HK * QSA_D);
                                let ip = all.narrow(1, QSA_HQ * 512 + 2 * QSA_HK * QSA_D, 640);
                                pm(5, &mut pf, &mut t);
                                let qq = emp(&[m, QSA_HQ, QSA_D], Kind::Float);
                                let gate = emp(&[m, QSA_HQ, QSA_D], Kind::Float);
                                let qi = emp(&[m, 4, 128], Kind::Float);
                                ffi::qsa_pool_bf16(ring, &ip, m, pos_sub, &q.ikn, pooled, None, None);
                                ffi::qsa_prep_bf16(&qp, &kp, &vp, &ip, m, pos_sub, &q.qn, &q.kn, &q.iqn,
                                                   &qq, &gate, kc, ks, vc, vs, &qi, ring, None, None);
                                let ld = pooled.size()[0];
                                let sel = emp(&[m, SEL_LD], Kind::Int);
                                let cnt = emp(&[m], Kind::Int);
                                let rb = ((32i64 << 20) / ld.max(1)).clamp(1, m);
                                let scores = emp(&[rb, ld], Kind::Float);
                                let mut s0 = 0;
                                while s0 < m {
                                    let sm = rb.min(m - s0);
                                    let pa = if s0 == 0 { pos_sub.shallow_clone() } else { pos_sub + s0 };
                                    ffi::qsa_select(&qi.narrow(0, s0, sm), pooled, sm, &pa, &scores, ld,
                                                    &sel.narrow(0, s0, sm), &cnt.narrow(0, s0, sm), SEL_LD);
                                    s0 += sm;
                                }
                                pm(6, &mut pf, &mut t);
                                let out = emp(&[m, QSA_HQ * QSA_D], Kind::BFloat16);
                                ffi::qsa_attn_bf16(&qq, m, pos_sub, Some((&sel, &cnt, SEL_LD)), kc, ks, vc, vs, &gate, &out);
                                pm(7, &mut pf, &mut t);
                                let o = q.o.fwd_bf16_raw(&out);
                                pm(5, &mut pf, &mut t);
                                o
                            }
                        };
                        let post_dst = post_all.narrow(0, a, m);
                        let min_dst = min_all.narrow(0, a, m);
                        l.hcm.mix_after_xbf16_into(&xs, Some((post_a.as_ref().unwrap(), &attn_out)), Some(&post_dst), &min_dst);
                        pm(2, &mut pf, &mut t);
                        a += m;
                        si += 1;
                    }
                    let moe_out = l.moe.fwd_bf16(&min_all);
                    pm(8, &mut pf, &mut t);
                    pend = Some((post_all, moe_out));
                } else {
                    // Small prompt (chunk_n <= 16): exact FP32 decode path (single sub-chunk, zero copies)
                    let m = chunk_n as i64;
                    let (post_a, a_in) = l.hca.mix_after(&x, pend.as_ref().map(|(p, y)| (p, y)));
                    pm(2, &mut pf, &mut t);
                    if let (Some(ts), Some(tb)) = (tap_slot, &taps_out) {
                        let g0 = off;
                        let g1 = g0 + chunk_n;
                        if g1 > tap_start_global {
                            let s0 = tap_start_global.saturating_sub(g0);
                            let cnt = g1 - g0.max(tap_start_global);
                            let d0 = g0.max(tap_start_global) - tap_start_global;
                            tb.select(0, ts as i64).narrow(0, d0 as i64, cnt as i64)
                                .copy_(&a_in.narrow(0, s0 as i64, cnt as i64));
                        }
                    }
                    let pos_sub = &pos_subs[0];
                    let attn_out = match &l.attn {
                        Attn::Gdn(g) => {
                            let LayerState::Gdn { s, conv } = &seq.states[l.idx] else { unreachable!() };
                            let (ss, cs) = (ffi::Segs::new(&[(0, m)], &[s]), ffi::Segs::new(&[(0, m)], &[conv]));
                            let qkvz = g.qkvz.fwd(&a_in);
                            let ab = g.ab.fwd(&a_in);
                            let qkv = qkvz.narrow(1, 0, GDN_C);
                            let z = qkvz.narrow(1, GDN_C, GDN_NV * GDN_D);
                            pm(3, &mut pf, &mut t);
                            let y = emp(&[m, GDN_C], Kind::Float);
                            let out = emp(&[m, GDN_NV * GDN_D], Kind::Float);
                            ffi::gdn_conv_segs(&qkv, &cs, &g.conv, &y);
                            ffi::gdn_recur_segs(&y, &ab, &z, &g.a_log, &g.dt_bias, &g.norm, &ss, None, Some(&out), true);
                            ffi::gdn_conv_commit_segs(&qkv, &cs, None);
                            pm(4, &mut pf, &mut t);
                            let o = g.o.fwd(&out);
                            pm(3, &mut pf, &mut t);
                            o
                        }
                        Attn::Qsa(q) => {
                            let LayerState::Qsa { kc, ks, vc, vs, pooled, ring } = &seq.states[l.idx] else { unreachable!() };
                            let all = q.qkv_idx.fwd(&a_in);
                            let qp = all.narrow(1, 0, QSA_HQ * 512);
                            let kp = all.narrow(1, QSA_HQ * 512, QSA_HK * QSA_D);
                            let vp = all.narrow(1, QSA_HQ * 512 + QSA_HK * QSA_D, QSA_HK * QSA_D);
                            let ip = all.narrow(1, QSA_HQ * 512 + 2 * QSA_HK * QSA_D, 640);
                            pm(5, &mut pf, &mut t);
                            let qq = emp(&[m, QSA_HQ, QSA_D], Kind::Float);
                            let gate = emp(&[m, QSA_HQ, QSA_D], Kind::Float);
                            let qi = emp(&[m, 4, 128], Kind::Float);
                            ffi::qsa_pool(ring, &ip, m, pos_sub, &q.ikn, pooled, None, None);
                            ffi::qsa_prep(&qp, &kp, &vp, &ip, m, pos_sub, &q.qn, &q.kn, &q.iqn,
                                          &qq, &gate, kc, ks, vc, vs, &qi, ring, None, None);
                            let ld = pooled.size()[0];
                            let sel = emp(&[m, SEL_LD], Kind::Int);
                            let cnt = emp(&[m], Kind::Int);
                            let scores = emp(&[m, ld], Kind::Float);
                            ffi::qsa_select(&qi, pooled, m, pos_sub, &scores, ld, &sel, &cnt, SEL_LD);
                            pm(6, &mut pf, &mut t);
                            let out = emp(&[m, QSA_HQ * QSA_D], Kind::Float);
                            let splits = (2051 + 127) / 128;
                            let ml = emp(&[m * QSA_HQ * splits * 2], Kind::Float);
                            let acc = emp(&[m * QSA_HQ * splits * QSA_D], Kind::Float);
                            ffi::qsa_attn(&qq, m, pos_sub, Some((&sel, &cnt, SEL_LD)), kc, ks, vc, vs, &gate, &ml, &acc, splits, &out);
                            pm(7, &mut pf, &mut t);
                            let o = q.o.fwd(&out);
                            pm(5, &mut pf, &mut t);
                            o
                        }
                    };
                    let (post_m, m_in) = l.hcm.mix_after(&x, Some((post_a.as_ref().unwrap(), &attn_out)));
                    pm(2, &mut pf, &mut t);
                    let moe_out = l.moe.fwd(&m_in);
                    pm(8, &mut pf, &mut t);
                    pend = Some((post_m.unwrap(), moe_out));
                }
            }
            // Only compute final mixer + lm_head on the very last token of the prompt!
            if off + chunk_n == total {
                let last_idx = chunk_n as i64 - 1;
                let xl = if use_bf16_pf { x.narrow(0, last_idx, 1).to_kind(Kind::Float) } else { x.narrow(0, last_idx, 1) };
                let ap = pend.as_ref().map(|(po, yy)| (po.narrow(0, last_idx, 1), yy.narrow(0, last_idx, 1)));
                let (_, h) = self.mixer.mix_after(&xl, ap.as_ref().map(|(p, y)| (p, y)));
                last_logits = Some(self.lm_head.fwd(&h));
            }
            seq.pos += chunk_n as i64;
            seq.tokens.extend_from_slice(chunk_ids);
            off += chunk_n;
        }
        if do_pprof {
            let sum: f64 = pf.iter().sum();
            eprintln!("[pprof total={total}] ple_h={:.1} ple_g={:.1} hc={:.1} gdn_p={:.1} gdn_k={:.1} qsa_p={:.1} qsa_sel={:.1} qsa_a={:.1} moe={:.1} oth={:.1} sum={:.1}ms ({:.0} tok/s)",
                      pf[0], pf[1], pf[2], pf[3], pf[4], pf[5], pf[6], pf[7], pf[8], pf[9], sum, total as f64 * 1000.0 / sum);
        }
        (last_logits.unwrap(), taps_out)
    }
}

/// Quick CLI smoke test: `spark-engine qwen4-gen <model_dir> <comma_prompt_ids> <max_new>`
pub fn cli_gen(dir: &Path, ids_csv: &str, max_new: usize) {
    let _guard = tch::no_grad_guard();
    let prompt: Vec<i64> = ids_csv.split(',').filter(|s| !s.is_empty()).map(|s| s.trim().parse().unwrap()).collect();
    let m = Model::load(dir);
    let pool = m.new_kv_pool(16384);
    let mut seq = m.new_seq_in(&pool, 0, 16384);

    let tp = std::time::Instant::now();
    let (logits, _) = m.prefill(&mut seq, &prompt, 0);
    tch::Cuda::synchronize(0);
    let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;
    let mut next: i64 = i64::try_from(logits.argmax(-1, false).to_device(Device::Cpu).get(0)).unwrap();
    let mut out = vec![next];

    let td = std::time::Instant::now();
    for _ in 1..max_new {
        if next == EOS || next == IM_END { break; }
        let lg = m.step(&mut seq, &[next], true, None);
        next = i64::try_from(lg.argmax(-1, false).to_device(Device::Cpu).get(0)).unwrap();
        out.push(next);
    }
    tch::Cuda::synchronize(0);
    let dec_s = td.elapsed().as_secs_f64();
    let dec_tps = if out.len() > 1 { (out.len() - 1) as f64 / dec_s } else { 0.0 };
    eprintln!("[qwen4-gen] prompt={} ({:.1} ms, {:.1} tok/s), gen={} ({:.2} s, {:.1} tok/s)",
              prompt.len(), prefill_ms, prompt.len() as f64 * 1000.0 / prefill_ms, out.len(), dec_s, dec_tps);
    println!("TOKENS:{}", out.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(","));
}

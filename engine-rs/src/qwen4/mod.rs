//! Qwen4-35B-A3B (`qwen4_moe`, NVFP4 routed experts, FP8 PLE) on one GB10 (sm_121a), DFlash2 drafts; images and videos
//! through the checkpoint's BF16 vision tower with QWEN4_VISION=1 (vision.rs; the MTP head is not loaded).
pub mod ffi;
pub mod load;
pub mod model;
pub mod dflash;
pub mod spec;
pub mod graph;
pub mod serve;
pub mod vision;

//! Packed, independently typed K/V rows and per-slot caches for Inkling-2-Mini.
//!
//! The SIMD paths use the workspace's Zen 4 target. Integer cache stores use
//! ggml's reference quantization, while integer query operands use ggml's x86
//! Q8 rounding. FP8 is signed and unit-scale on both sides.

mod asm;
mod cache;
mod codec;
mod kernels;
mod quest;
mod simd;

pub use asm::Update;
pub use cache::{
    GLOBAL_SLOTS, PAGE_ROWS, SWA_SLOTS, SlotCache, WINDOW, max_context, page_bytes, payload_bytes,
};
pub use codec::{CacheType, ParseCacheTypeError};
pub use kernels::{KeyQuery, ValueHead};
pub use quest::{Bounds, BoundsBuilder};

pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const ROW_DIM: usize = KV_HEADS * HEAD_DIM;
pub const QUERIES_PER_HEAD: usize = 3;

pub type Row = [f32; ROW_DIM];
pub type Head = [f32; HEAD_DIM];
pub type QueryGroup = [Head; QUERIES_PER_HEAD];

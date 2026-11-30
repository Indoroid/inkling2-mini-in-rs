//! Disk-backed KV prefix cache.
mod prefix;
pub use prefix::{BLOCK_ROWS, CHECKPOINT_ROWS, PrefixHit, PrefixPart, PrefixStore};

/// FNV-1a 64: dependency-free corruption check (not a security hash).
pub fn fnv1a(bytes: &[u8]) -> u64 {
    hash_bytes(0xcbf2_9ce4_8422_2325, bytes)
}

pub fn hash_bytes(state: u64, bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(state, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

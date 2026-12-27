//! Synchronous logical block binding shared by the law-specific reducers.
use sha2::{Digest, Sha256};

// Consecutive logical blocks. Assignment to workers never changes these boundaries.
pub(super) fn block_range(rows: usize, blocks: usize, block: usize) -> std::ops::Range<usize> {
    let n = rows / blocks;
    let extra = rows % blocks;
    let start = block * n + block.min(extra);
    start..start + n + usize::from(block < extra)
}

// Carry the digest as exact integers in the existing f64 buffer. These
// checks detect stale, misplaced and damaged results from trusted workers.
pub(super) const TAG: usize = 8;

fn digest(binding: &[u8; 32], input: &[f64], payload: &[f64]) -> [f64; TAG] {
    let mut hash = Sha256::new()
        .chain_update(binding)
        .chain_update((input.len() as u64).to_le_bytes());
    for x in input.iter().chain(payload) {
        hash.update(x.to_le_bytes());
    }
    let bytes: [u8; 32] = hash.finalize().into();
    std::array::from_fn(|i| f64::from(u32::from_le_bytes(bytes.as_chunks::<4>().0[i])))
}

pub(super) fn seal(binding: &[u8; 32], input: &[f64], reply: &mut [f64]) {
    let (payload, tag) = reply.split_at_mut(reply.len() - TAG);
    tag.copy_from_slice(&digest(binding, input, payload));
}

pub(super) fn verify<'a>(binding: &[u8; 32], input: &[f64], reply: &'a [f64]) -> Option<&'a [f64]> {
    let (payload, tag) = reply.split_at(reply.len() - TAG);
    (digest(binding, input, payload) == tag).then_some(payload)
}

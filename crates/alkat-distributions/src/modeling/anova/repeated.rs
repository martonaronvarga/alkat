//! Merge group heads with identical transformed design columns. Responses
//! stay separate statistically, including their within-pattern scatter.
use super::{Blocks, Error, finite, insert};
use std::collections::BTreeMap;

pub(super) struct Pattern {
    pub(super) count: usize,
    // Lower square root of the scatter of the q transformed responses.
    pub(super) scatter: Vec<f64>,
}

// Apply orthogonal rotations across groups sharing the same design. This
// commutes with the common q x q whitening within each group. One head
// contains the scaled mean, the other rows contain only responses.
pub(super) fn pool(blocks: &mut Blocks) -> Result<Vec<Pattern>, Error> {
    let (q, k) = (blocks.q, blocks.k);
    let mut patterns = Vec::new();
    if q == 0 {
        return Ok(patterns);
    }
    let w = q + k;
    let size = q * w;
    let mut index = BTreeMap::new();
    let mut delta = vec![0.; q];
    for start in (0..blocks.heads.len()).step_by(size) {
        let (prefix, rest) = blocks.heads.split_at_mut(start);
        let head = &rest[..size];
        let key: Vec<_> = head
            .chunks_exact(w)
            .flat_map(|row| row[..w - 1].iter().map(|x| x.to_bits()))
            .collect();
        let i = *index.entry(key).or_insert(patterns.len());
        if i == patterns.len() {
            if i * size != start {
                prefix[i * size..][..size].copy_from_slice(head);
            }
            patterns.push(Pattern {
                count: 1,
                scatter: vec![],
            });
            continue;
        }
        let pattern = &mut patterns[i];
        let scaled = &mut prefix[i * size..][..size];
        let s = ((pattern.count + 1) as f64).sqrt().recip();
        let c = (pattern.count as f64).sqrt() * s;
        for (j, v) in delta.iter_mut().enumerate() {
            let at = (j + 1) * w - 1;
            *v = c.mul_add(head[at], -s * scaled[at]);
            scaled[at] = c.mul_add(scaled[at], s * head[at]);
        }
        if pattern.count == 1 {
            pattern.scatter.resize(q * q, 0.);
        }
        insert(&mut pattern.scatter, &mut delta);
        pattern.count += 1;
    }
    blocks.heads.truncate(patterns.len() * size);
    for (pattern, head) in patterns.iter_mut().zip(blocks.heads.chunks_exact_mut(size)) {
        if pattern.count == 1 {
            continue;
        }
        let scale = (pattern.count as f64).sqrt();
        for row in head.chunks_exact_mut(w) {
            for x in &mut row[q..w - 1] {
                *x *= scale;
            }
        }
        for i in 0..q {
            for j in 0..i {
                pattern.scatter.swap(i * q + j, j * q + i);
            }
        }
        finite(&pattern.scatter)?;
    }
    finite(&blocks.heads)?;
    Ok(patterns)
}

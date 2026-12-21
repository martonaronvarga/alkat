//! Row-major, bias-last dense layers. No training runtime or model state in a workspace.
use super::{Stage, Target};
use sha2::{Digest, Sha256};

// Header dimensions are part of the schema even when the element count is unchanged.
const HEADER: &[u8] = b"AKBEAM03\x20\x08\x40\x18\x20\x1b";
const PARAMETERS: usize = 8 * 33 + 24 * 65 + 27 * 33;
pub const FILE_BYTES: usize = HEADER.len() + 32 + 8 * PARAMETERS + 32;

impl Target {
    /// Bind an export to the caller's exact build/CPU identity and supplied geometry.
    pub fn key(self) -> [u8; 32] {
        let mut h = Sha256::new_with_prefix(HEADER);
        h.update(b"real64-root-map-v1/compensated/value-vjp/all-active/one-thread/no-reports");
        h.update(self.build);
        h.update((self.page_bytes as u64).to_le_bytes());
        h.update((self.l2_bytes as u64).to_le_bytes());
        h.finalize().into()
    }
}

struct Layer<const N: usize, const M: usize> {
    rows: Box<[[f64; N]]>,
    biases: [f64; M],
}

impl<const N: usize, const M: usize> Layer<N, M> {
    fn load(data: &mut impl Iterator<Item = f64>) -> Option<Self> {
        let mut rows = vec![[0.; N]; M].into_boxed_slice();
        let mut biases = [0.; M];
        for value in rows.iter_mut().flatten().chain(&mut biases) {
            *value = data.next().filter(|x| x.is_finite())?;
        }
        Some(Self { rows, biases })
    }

    fn forward(&self, x: &[f64; N], relu: bool) -> Option<[f64; M]> {
        let mut y = self.biases;
        for (row, value) in self.rows.iter().zip(&mut y) {
            for (&w, &input) in row.iter().zip(x) {
                *value += w * input;
            }
            if !value.is_finite() {
                return None;
            }
            if relu {
                *value = value.max(0.);
            }
        }
        Some(y)
    }
}

pub(super) struct Network {
    algorithm: Layer<32, 8>,
    schedule: Layer<64, 24>,
    coefficients: Layer<32, 27>,
}

impl Network {
    pub(super) fn load(bytes: &[u8], target: Target) -> Option<Self> {
        if bytes.len() != FILE_BYTES
            || target.build == [0; 32]
            || target.page_bytes < 8
            || !target.page_bytes.is_power_of_two()
            || target.l2_bytes == 0
        {
            return None;
        }
        let (body, checksum) = bytes.split_at(FILE_BYTES - 32);
        if &Sha256::digest(body)[..] != checksum {
            return None;
        }
        let raw = body.strip_prefix(HEADER)?.strip_prefix(&target.key())?;
        let mut data = raw
            .chunks_exact(8)
            .map(|w| f64::from_le_bytes(w.try_into().expect("eight bytes")));
        let mut algorithm = Layer::<32, 8>::load(&mut data)?;
        for w in algorithm.rows.iter_mut().flatten() {
            let z = (-w.abs()).exp();
            *w = if *w < 0. { z } else { 1. } / (1. + z);
        }
        Some(Self {
            algorithm,
            schedule: Layer::load(&mut data)?,
            coefficients: Layer::load(&mut data)?,
        })
    }

    pub(super) fn embed(&self, a: &[usize; 32]) -> Option<[f64; 8]> {
        self.algorithm
            .forward(&a.map(|n| (n as f64).ln_1p()), false)
    }

    pub(super) fn score(&self, stage: &mut Stage, embedding: &[f64; 8]) -> Option<f64> {
        let e = self
            .schedule
            .forward(&stage.schedule.map(|n| (n as f64).ln_1p()), true)?;
        let mut x = [0.; 32];
        x[..8].copy_from_slice(embedding);
        x[8..].copy_from_slice(&e);
        let logits = self.coefficients.forward(&x, false)?;
        stage.coefficients = logits.map(|v| v.max(0.));
        // Calibrated log-price biases for clear and copy. A bounded contextual
        // correction prevents an unseen placement from erasing either cost.
        for i in [18, 19] {
            let b = self.coefficients.biases[i];
            stage.coefficients[i] =
                b.clamp(-20., 20.).exp() / 64. * (1. + 0.5 * ((logits[i] - b) * 0.1).tanh());
        }
        let cost: f64 = stage
            .coefficients
            .iter()
            .zip(stage.schedule)
            .map(|(c, n)| c * n as f64)
            .sum();
        cost.is_finite().then_some(cost)
    }
}

#[cfg(test)]
pub(super) fn artifact(target: Target, edit: impl FnOnce(&mut [f64])) -> Vec<u8> {
    let mut weights = vec![0.; PARAMETERS];
    edit(&mut weights);
    let mut bytes = HEADER.to_vec();
    bytes.extend(target.key());
    bytes.extend(weights.into_iter().flat_map(f64::to_le_bytes));
    bytes.extend(Sha256::digest(&bytes));
    bytes
}

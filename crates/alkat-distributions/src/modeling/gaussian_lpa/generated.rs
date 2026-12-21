//! Host boundary for the generated FP64 LPA solvers.

use super::{
    FittedGaussianLpa, GaussianLpaData, GaussianLpaSpec, INDICATORS as D, LpaStandardizedData,
};
use std::cell::OnceCell;
use std::io::{self, Write};
use std::path::Path;
use std::process::{Command, Stdio};

mod server;
pub use server::{LpaGeneratedServer, LpaServerWork};

const TYPE_F64: &[u8; 4] = b" f64";
const TYPE_I64: &[u8; 4] = b" i64";
const TYPE_U64: &[u8; 4] = b" u64";
const TYPE_U8: &[u8; 4] = b"  u8";
const TYPE_BOOL: &[u8; 4] = b"bool";

/// A checked binding for the generated four-indicator solver.
///
/// The executable implements the `fit` entry in `tools/lpa-gpu`. The same
/// interface accepts the generated CPU executable as a verification control.
/// Only supported scientific batches should be sent to a compute device.
pub struct LpaGeneratedSample<'a> {
    data: &'a GaussianLpaData,
    raw: &'a GaussianLpaData,
    standardization: Option<&'a LpaStandardizedData>,
    compact_input: OnceCell<Vec<u8>>,
}

/// Diagnostic status of one generated start. None of these statuses alone
/// establishes optimizer-chart score convergence or fit acceptance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LpaGeneratedStop {
    /// The observed likelihood stopped improving beyond roundoff.
    Roundoff,
    /// The declared EM iteration budget was exhausted.
    IterationLimit,
    /// The device rejected an update and retained its last accepted point.
    NumericalRejection,
    /// The device could not evaluate the initial point.
    InvalidStart,
    /// The returned point or density failed the independent CPU check.
    CpuRejected,
}

/// Result of one start in its original batch order.
#[derive(Debug)]
pub struct LpaGeneratedFit {
    /// Accepted constrained likelihood point, if it passed the CPU check.
    pub point: Option<Vec<f64>>,
    /// CPU-recomputed normalized weighted likelihood in bound outcome units.
    pub log_likelihood: Option<f64>,
    /// Number of accepted EM updates reported by the backend.
    pub iterations: usize,
    /// Device or CPU adjudication result, not a scientific classification.
    pub stop: LpaGeneratedStop,
}

/// An error affecting a generated solver batch rather than one numerical lane.
#[derive(Debug, thiserror::Error)]
pub enum LpaGeneratedError {
    /// The supplied request does not match the generated solver contract.
    #[error("invalid generated LPA batch")]
    InvalidBatch,
    /// Communication with the generated executable failed.
    #[error("generated LPA worker I/O: {0}")]
    Io(#[from] io::Error),
    /// The generated executable terminated unsuccessfully.
    #[error("generated LPA worker failed: {0}")]
    Backend(String),
    /// The executable did not return a valid response for the requested shape.
    #[error("invalid generated LPA response")]
    Response,
}

impl GaussianLpaData {
    /// Borrows the raw observations and exact frequency binding for generated execution.
    pub fn generated_sample(&self) -> LpaGeneratedSample<'_> {
        LpaGeneratedSample {
            data: self,
            raw: self,
            standardization: None,
            compact_input: OnceCell::new(),
        }
    }
}

impl LpaStandardizedData {
    /// Borrows the standardized binding and its original packed source.
    pub fn generated_sample(&self) -> LpaGeneratedSample<'_> {
        LpaGeneratedSample {
            data: &self.data,
            raw: &self.source,
            standardization: Some(self),
            compact_input: OnceCell::new(),
        }
    }
}

impl<'a> LpaGeneratedSample<'a> {
    fn pack_compact_input(&self) -> Vec<u8> {
        let rows = self
            .data
            .patterns()
            .map(|(pattern, active)| active.map_or(pattern.source_indices.len(), <[_]>::len))
            .sum();
        let mut input = Vec::new();
        let mut masks = Vec::with_capacity(rows);
        let mut frequencies = Vec::with_capacity(rows);
        header(&mut input, TYPE_F64, &[rows, D]);
        for (pattern, active) in self.data.patterns() {
            let mask = pattern.columns.iter().fold(0, |mask, &i| mask | (1 << i));
            for (row, frequency) in pattern.observations(active) {
                let mut packed = [0.; D];
                for (&column, &value) in pattern.columns.iter().zip(row) {
                    packed[column] = value;
                }
                for value in packed {
                    input.extend(value.to_le_bytes());
                }
                masks.push(mask);
                frequencies.push(frequency);
            }
        }
        header(&mut input, TYPE_U8, &[rows]);
        input.extend(masks);
        header(&mut input, TYPE_U64, &[rows]);
        for value in frequencies {
            input.extend(value.to_le_bytes());
        }
        input
    }

    /// Runs one complete start batch in an ahead-of-time generated executable.
    ///
    /// The executable receives the sample once per batch. Its fitting loop
    /// remains inside the generated program until all lanes finish or reach
    /// the cap. The final parameters are checked with the native CPU density.
    ///
    /// # Errors
    /// Rejects invalid batch shapes or starts, worker failures and malformed
    /// worker responses. The executable must match the candidate covariance
    /// type. Per-lane numerical failures retain their original batch positions.
    pub fn fit(
        &self,
        executable: &Path,
        spec: GaussianLpaSpec,
        starts: &[&[f64]],
        cap: usize,
    ) -> Result<Vec<LpaGeneratedFit>, LpaGeneratedError> {
        let arguments = self.arguments(spec, starts, cap)?;
        let input = self.compact_input.get_or_init(|| self.pack_compact_input());
        let mut child = Command::new(executable)
            .args(["-e", "fit", "-b"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut sink = child.stdin.take().ok_or(LpaGeneratedError::Response)?;
        let output = std::thread::scope(|scope| {
            let sender = scope.spawn(move || {
                sink.write_all(input)?;
                sink.write_all(&arguments)
            });
            let output = child.wait_with_output();
            let sent = sender.join().map_err(|_| LpaGeneratedError::Response)?;
            let output = output?;
            if !output.status.success() {
                return Err(LpaGeneratedError::Backend(
                    String::from_utf8_lossy(&output.stderr).trim().to_owned(),
                ));
            }
            sent?;
            Ok(output)
        })?;
        self.results(spec, starts.len(), cap, &output.stdout)
    }

    fn arguments(
        &self,
        spec: GaussianLpaSpec,
        starts: &[&[f64]],
        cap: usize,
    ) -> Result<Vec<u8>, LpaGeneratedError> {
        let k = spec.profiles;
        if starts.is_empty() || cap == 0 {
            return Err(LpaGeneratedError::InvalidBatch);
        }
        let cap = i64::try_from(cap).map_err(|_| LpaGeneratedError::InvalidBatch)?;
        let weights = if k == 1 { 0 } else { k };
        let covariance = weights + k * D;
        let covariance_width = covariance_width(spec);
        let width = covariance + spec.covariance_count() * covariance_width;
        for &start in starts {
            if start.len() != width || FittedGaussianLpa::new(spec, start).is_err() {
                return Err(LpaGeneratedError::InvalidBatch);
            }
        }
        let mut arguments = Vec::new();
        header(&mut arguments, TYPE_BOOL, &[]);
        arguments.push(u8::from(spec.covariance.shared()));
        header(&mut arguments, TYPE_I64, &[]);
        arguments.extend(cap.to_le_bytes());
        header(&mut arguments, TYPE_F64, &[starts.len(), k]);
        for &start in starts {
            let weights = if k == 1 { &[1.][..] } else { &start[..k] };
            push_floats(&mut arguments, weights);
        }
        header(&mut arguments, TYPE_F64, &[starts.len(), k, D]);
        for &start in starts {
            push_floats(&mut arguments, &start[weights..covariance]);
        }
        header(
            &mut arguments,
            TYPE_F64,
            &covariance_dims(spec, starts.len()),
        );
        for &start in starts {
            for profile in 0..k {
                let begin = covariance + spec.covariance_slot(profile) * covariance_width;
                push_floats(&mut arguments, &start[begin..begin + covariance_width]);
            }
        }
        Ok(arguments)
    }

    fn results(
        &self,
        spec: GaussianLpaSpec,
        b: usize,
        cap: usize,
        mut bytes: &[u8],
    ) -> Result<Vec<LpaGeneratedFit>, LpaGeneratedError> {
        let k = spec.profiles;
        let statuses = read_array(&mut bytes, TYPE_I64, &[b])?;
        let iterations = read_array(&mut bytes, TYPE_I64, &[b])?;
        let likelihoods = read_array(&mut bytes, TYPE_F64, &[b])?;
        let weights = read_array(&mut bytes, TYPE_F64, &[b, k])?;
        let means = read_array(&mut bytes, TYPE_F64, &[b, k, D])?;
        let covariances = read_array(&mut bytes, TYPE_F64, &covariance_dims(spec, b))?;
        if !bytes.iter().all(u8::is_ascii_whitespace) {
            return Err(LpaGeneratedError::Response);
        }
        let mut fits = Vec::with_capacity(b);
        for lane in 0..b {
            let iterations = usize::try_from(i64::from_le_bytes(iterations[lane]))
                .ok()
                .filter(|&count| count <= cap)
                .ok_or(LpaGeneratedError::Response)?;
            let stop = match i64::from_le_bytes(statuses[lane]) {
                0 if iterations < cap => LpaGeneratedStop::Roundoff,
                1 if iterations == cap => LpaGeneratedStop::IterationLimit,
                2 if iterations < cap => LpaGeneratedStop::NumericalRejection,
                3 if iterations == 0 => LpaGeneratedStop::InvalidStart,
                _ => return Err(LpaGeneratedError::Response),
            };
            let mut fit = LpaGeneratedFit {
                point: None,
                log_likelihood: None,
                iterations,
                stop,
            };
            if stop != LpaGeneratedStop::InvalidStart {
                let width = covariance_width(spec);
                let covariance = &covariances[lane * k * width..(lane + 1) * k * width];
                let lane_weights = &weights[lane * k..(lane + 1) * k];
                let valid = if spec.covariance.shared() {
                    covariance
                        .chunks_exact(width)
                        .all(|row| row == &covariance[..width])
                } else {
                    true
                } && (k != 1 || f64::from_le_bytes(lane_weights[0]) == 1.);
                if valid {
                    let mut point = Vec::new();
                    if k != 1 {
                        point.extend(lane_weights.iter().map(|&v| f64::from_le_bytes(v)));
                    }
                    point.extend(
                        means[lane * k * D..(lane + 1) * k * D]
                            .iter()
                            .map(|&v| f64::from_le_bytes(v)),
                    );
                    point.extend(
                        covariance[..spec.covariance_count() * width]
                            .iter()
                            .map(|&v| f64::from_le_bytes(v)),
                    );
                    let generated = f64::from_le_bytes(likelihoods[lane]);
                    let checked = FittedGaussianLpa::new(spec, &point)
                        .and_then(|fitted| fitted.log_likelihood(self.data));
                    if let Ok(value) = checked {
                        let tolerance = 1e-8 + 128. * f64::EPSILON * value.abs().max(1.);
                        if generated.is_finite() && (value - generated).abs() <= tolerance {
                            fit.point = Some(point);
                            fit.log_likelihood = Some(value);
                        }
                    }
                }
                if fit.point.is_none() {
                    fit.stop = LpaGeneratedStop::CpuRejected;
                }
            }
            fits.push(fit);
        }
        Ok(fits)
    }
}

fn covariance_width(spec: GaussianLpaSpec) -> usize {
    if spec.covariance.full() { D * D } else { D }
}

fn covariance_dims(spec: GaussianLpaSpec, batch: usize) -> Vec<usize> {
    let mut dims = vec![batch, spec.profiles, D];
    if spec.covariance.full() {
        dims.push(D);
    }
    dims
}

fn header(output: &mut Vec<u8>, tag: &[u8; 4], dims: &[usize]) {
    output.extend([b'b', 2, dims.len() as u8]);
    output.extend(tag);
    for &d in dims {
        output.extend((d as u64).to_le_bytes());
    }
}

fn push_floats(output: &mut Vec<u8>, values: &[f64]) {
    for value in values {
        output.extend(value.to_le_bytes());
    }
}

fn read_array<'a>(
    bytes: &mut &'a [u8],
    tag: &[u8; 4],
    dims: &[usize],
) -> Result<&'a [[u8; 8]], LpaGeneratedError> {
    *bytes = bytes.trim_ascii_start();
    let mut expected = Vec::new();
    header(&mut expected, tag, dims);
    let rest = bytes
        .strip_prefix(expected.as_slice())
        .ok_or(LpaGeneratedError::Response)?;
    let len = dims
        .iter()
        .try_fold(8_usize, |n, &d| n.checked_mul(d))
        .ok_or(LpaGeneratedError::Response)?;
    let (data, rest) = rest
        .split_at_checked(len)
        .ok_or(LpaGeneratedError::Response)?;
    *bytes = rest;
    Ok(data.as_chunks::<8>().0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modeling::gaussian_lpa::{LpaConstrainedPoint, LpaCovariance, LpaEmMap};

    #[test]
    fn binary_decoder_rejects_mismatched_truncated_and_trailing_values() {
        let mut bytes = vec![b'\n'];
        header(&mut bytes, TYPE_F64, &[1, 2]);
        push_floats(&mut bytes, &[7., -4.]);
        let mut input = bytes.as_slice();
        let values = read_array(&mut input, TYPE_F64, &[1, 2]).unwrap();
        assert_eq!(values, &[7_f64.to_le_bytes(), (-4_f64).to_le_bytes()]);
        assert!(input.is_empty());
        assert!(read_array(&mut bytes.as_slice(), TYPE_I64, &[1, 2]).is_err());
        assert!(read_array(&mut bytes.as_slice(), TYPE_F64, &[2, 1]).is_err());
        assert!(read_array(&mut &bytes[..bytes.len() - 1], TYPE_F64, &[1, 2]).is_err());

        let data = GaussianLpaData::new(&[[Some(0.); 4], [Some(1.); 4]]).unwrap();
        let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualDiagonal).unwrap();
        let sample = data.generated_sample();
        assert!(sample.results(spec, 1, 1, &bytes).is_err());
        assert!(sample.arguments(spec, &[&[0.; 8]], 2).is_err());
        let full = GaussianLpaSpec::new(1, LpaCovariance::EqualFull).unwrap();
        assert!(sample.arguments(full, &[&[0.; 20]], 2).is_err());
    }

    #[test]
    fn full_wire_order_uses_symmetric_dense_blocks_and_repeats_a_shared_covariance() {
        let data = GaussianLpaData::new(&[[Some(0.); 4], [Some(1.); 4]]).unwrap();
        let sample = data.generated_sample();
        let full = GaussianLpaSpec::new(2, LpaCovariance::EqualFull).unwrap();
        let covariance = [
            2., 1., 0., 0., 1., 3., 1., 0., 0., 1., 4., 1., 0., 0., 1., 5.,
        ];
        let point = [&[0.4, 0.6][..], &[0.; 8], &covariance].concat();
        let encoded = sample.arguments(full, &[&point], 1).unwrap();
        let covariance_bytes = [covariance, covariance]
            .concat()
            .into_iter()
            .map(f64::to_le_bytes)
            .collect::<Vec<_>>();
        let mut bytes = &encoded[encoded.len() - 7 - (4 * 8) - (32 * 8)..];
        assert_eq!(
            read_array(&mut bytes, TYPE_F64, &[1, 2, 4, 4]).unwrap(),
            covariance_bytes
        );
        assert!(bytes.is_empty());
    }

    #[test]
    #[ignore = "set ALKAT_TEST_LPA_SERVER to the compiled diagonal Futhark server"]
    fn generated_server_rebinds_weights_and_scaling_without_reuploading_the_source() {
        let path = std::env::var_os("ALKAT_TEST_LPA_SERVER").expect("diagonal server path");
        let spec = GaussianLpaSpec::new(1, LpaCovariance::EqualDiagonal).unwrap();
        let rows: Vec<_> = (0..160)
            .map(|i| {
                let mask = 1 + i % 15;
                std::array::from_fn(|j| {
                    (mask & (1 << j) != 0).then_some((i * (11 + j) % 29) as f64 / 10.)
                })
            })
            .collect();
        let source = GaussianLpaData::new(&rows).unwrap();
        let draws = [
            source
                .with_frequencies(&(0..160).map(|i| (i % 5) as u64).collect::<Vec<_>>())
                .unwrap(),
            source
                .with_frequencies(&(0..160).map(|i| ((i + 2) % 4) as u64).collect::<Vec<_>>())
                .unwrap(),
        ];
        let scaled = draws[1].standardized().unwrap();
        let path = Path::new(&path);
        let mut server = LpaGeneratedServer::start(path, LpaCovariance::EqualDiagonal).unwrap();
        assert!(LpaGeneratedServer::start(path, LpaCovariance::EqualFull).is_err());
        let start = [0., 0.1, 0.2, 0.3, 1., 1., 1., 1.];
        let bank = [LpaConstrainedPoint::new(spec, start.to_vec()).unwrap()];
        for sample in [
            draws[0].generated_sample(),
            draws[0].generated_sample(),
            scaled.generated_sample(),
            scaled.generated_sample(),
        ] {
            let fit = server.fit_points(&sample, &bank, 1).unwrap().pop().unwrap();
            assert_eq!(fit.stop, LpaGeneratedStop::IterationLimit);
            let mut reference = sample
                .data
                .em_with_map(spec, &start, LpaEmMap::ObservedDiagonal)
                .unwrap();
            assert!(reference.step().unwrap());
            assert!((fit.log_likelihood.unwrap() - reference.log_likelihood()).abs() < 1e-8);
            for (&actual, &expected) in fit.point.as_ref().unwrap().iter().zip(reference.point()) {
                assert!((actual - expected).abs() < 2e-10);
            }
        }
        assert_eq!(
            server.work().unwrap(),
            LpaServerWork {
                sources: 1,
                bindings: 2,
                standardizations: 1,
                batches: 4
            }
        );
        let raw = draws[1].generated_sample();
        let raw_fit = server.fit(&raw, spec, &[&start], 1).unwrap();
        assert_eq!(raw_fit[0].stop, LpaGeneratedStop::IterationLimit);
        let different_source =
            GaussianLpaData::new(&rows.iter().rev().copied().collect::<Vec<_>>()).unwrap();
        let fit = server
            .fit(&different_source.generated_sample(), spec, &[&start], 1)
            .unwrap();
        assert_eq!(fit[0].stop, LpaGeneratedStop::IterationLimit);
        assert_eq!(
            server.work().unwrap(),
            LpaServerWork {
                sources: 2,
                bindings: 3,
                standardizations: 1,
                batches: 6
            }
        );
    }

    #[test]
    #[ignore = "set ALKAT_TEST_LPA_FULL_SERVER to the compiled full Futhark server"]
    fn generated_full_server_rebinds_weights_and_scaling_without_reuploading_the_source() {
        let path = std::env::var_os("ALKAT_TEST_LPA_FULL_SERVER").expect("full server path");
        let rows: Vec<_> = (0..320)
            .map(|i| {
                let mask = 1 + i % 15;
                std::array::from_fn(|j| {
                    let centered = (i * (11 + j) % 29) as f64 / 10.;
                    (mask & (1 << j) != 0).then_some(centered + 10_000.)
                })
            })
            .collect();
        let source = GaussianLpaData::new(&rows).unwrap();
        let freq = |shift| {
            (0..320)
                .map(|i| ((i + shift) % 5) as u64)
                .collect::<Vec<_>>()
        };
        let first = source.with_frequencies(&freq(0)).unwrap();
        let second = source
            .with_frequencies(&freq(2))
            .unwrap()
            .standardized()
            .unwrap();
        let cases = [first.generated_sample(), second.generated_sample()];
        let mut server =
            LpaGeneratedServer::start(Path::new(&path), LpaCovariance::EqualFull).unwrap();
        for (binding, sample) in cases.into_iter().enumerate() {
            let mean = if binding == 0 { 10_000. } else { 0. };
            for covariance in [LpaCovariance::EqualFull, LpaCovariance::VaryingFull] {
                let spec = GaussianLpaSpec::new(2, covariance).unwrap();
                let mut start = vec![0.4, 0.6];
                start.extend([mean; D]);
                start.extend([mean + 0.3; D]);
                for _ in 0..spec.covariance_count() {
                    start.extend(
                        (0..D * D).map(|index| if index % (D + 1) == 0 { 1. } else { 0.15 }),
                    );
                }
                let fit = server
                    .fit(&sample, spec, &[&start], 1)
                    .unwrap()
                    .pop()
                    .unwrap();
                assert_eq!(fit.stop, LpaGeneratedStop::IterationLimit);
                let mut reference = sample
                    .data
                    .em_with_map(spec, &start, LpaEmMap::Conditional)
                    .unwrap();
                assert!(reference.step().unwrap());
                assert!((fit.log_likelihood.unwrap() - reference.log_likelihood()).abs() < 1e-8);
                for (&actual, &expected) in
                    fit.point.as_ref().unwrap().iter().zip(reference.point())
                {
                    assert!((actual - expected).abs() < 2e-10);
                }
            }
        }
        assert_eq!(
            server.work().unwrap(),
            LpaServerWork {
                sources: 1,
                bindings: 2,
                standardizations: 1,
                batches: 4
            }
        );
    }

    #[test]
    #[ignore = "set ALKAT_TEST_LPA_GENERATED to the compiled Futhark C or CUDA executable"]
    fn generated_step_matches_native_diagonal_em_on_weighted_missing_rows() {
        let executable = std::env::var_os("ALKAT_TEST_LPA_GENERATED").unwrap();
        assert!(
            LpaGeneratedServer::start(Path::new(&executable), LpaCovariance::EqualDiagonal)
                .is_err()
        );
        let rows: Vec<_> = (0..160)
            .map(|row| {
                let mask = 1 + row % 15;
                let cluster = if row < 80 { -2. } else { 2. };
                std::array::from_fn(|j| {
                    (mask & (1 << j) != 0).then(|| cluster + ((row * (j + 11)) % 19) as f64 / 10.)
                })
            })
            .collect();
        let weights: Vec<_> = (0..160).map(|i| (i % 5) as u64).collect();
        let data = GaussianLpaData::new(&rows)
            .unwrap()
            .with_frequencies(&weights)
            .unwrap();
        let sample = data.generated_sample();
        for covariance in [LpaCovariance::EqualDiagonal, LpaCovariance::VaryingDiagonal] {
            let spec = GaussianLpaSpec::new(2, covariance).unwrap();
            let mut first = vec![0.4, 0.6];
            first.extend([-2.; 4]);
            first.extend([1.; 4]);
            first.extend(std::iter::repeat_n(1., spec.covariance_count() * D));
            let mut second = first.clone();
            second[2] += 0.4;
            let starts =
                [first, second].map(|values| LpaConstrainedPoint::new(spec, values).unwrap());
            let batch = sample
                .fit_points(Path::new(&executable), &starts, 1)
                .unwrap();
            assert_eq!(batch.len(), 2);
            for (fit, start) in batch.iter().zip(starts) {
                let mut reference = start.em(&data, LpaEmMap::ObservedDiagonal).unwrap();
                assert!(reference.step().unwrap());
                assert_eq!(fit.iterations, 1);
                assert_eq!(fit.stop, LpaGeneratedStop::IterationLimit);
                assert!((fit.log_likelihood.unwrap() - reference.log_likelihood()).abs() < 1e-8);
                for (&actual, &expected) in
                    fit.point.as_ref().unwrap().iter().zip(reference.point())
                {
                    assert!((actual - expected).abs() < 2e-10);
                }
            }
        }
    }
}

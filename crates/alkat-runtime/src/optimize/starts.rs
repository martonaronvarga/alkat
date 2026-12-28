//! Independent complete fits in bounded groups. Only live trial requests
//! are packed. A packet lane is never an optimizer identity.
use super::{progress::FitProgress, *};
use alkat_core::{
    capability::{BatchLane, BatchLayout, BatchLogDensityGradient, BatchShape, evaluate_batch},
    model::{Execution, tensor::BoundProgram},
};
use rayon::prelude::*;
use std::num::NonZeroUsize;

/// Per-worker evaluation policy for independent starts of one scalar region.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PointSchedule {
    /// Complete one ordinary fit at a time with the same reusable target.
    Single,
    /// Map the ordered L7 operations over up to this many live points.
    Ordered(NonZeroUsize),
    /// Use the checked four-point matrix product when a full packet is available.
    Simd(NonZeroUsize),
}
type Outcome = Result<OptimizationResult, MaximizeError<AssemblyError>>;

/// Run bounded independent L-BFGS fits on a single scalar tensor binding.
///
/// Input index identifies a start. Supply points from logical streams before
/// scheduling. Results preserve that order. The completion hook receives the
/// original index once per outcome, possibly concurrently and out of order.
/// A worker owns one target and one search history per simultaneous point.
/// Registered calls require independent lane rules. The caller owns the pool.
///
/// # Errors
/// Returns construction and batch protocol errors for the whole request.
/// Invalid starts, model errors, rejected trials and stopping reasons belong
/// only to the affected start. Callback panics propagate.
pub fn maximize_tensor_starts<X: AsRef<[f64]> + Sync>(
    program: &BoundProgram,
    starts: &[X],
    objective: ObjectiveDescription,
    options: LbfgsOptions,
    schedule: PointSchedule,
    execution: Execution<'_>,
    completed: impl Fn(usize) + Sync,
) -> Result<Vec<Outcome>, AssemblyError> {
    let width = match schedule {
        PointSchedule::Single => 1,
        PointSchedule::Ordered(n) | PointSchedule::Simd(n) => n.get(),
    };
    let workers = match execution {
        Execution::Sequential => 1,
        Execution::Parallel(pool) => pool.current_num_threads(),
    };
    // Assign whole packets, including a possible final short packet. Never
    // allocate width frames for a worker with fewer real starts.
    let chunk = starts
        .len()
        .div_ceil(width)
        .div_ceil(workers)
        .saturating_mul(width)
        .max(1);
    let worker = |(group, initial): (usize, &[X])| -> Result<Vec<Outcome>, AssemblyError> {
        let capacity = if schedule == PointSchedule::Single {
            0
        } else {
            width.min(initial.len())
        };
        let batch = program.batch(capacity)?;
        let batch = match schedule {
            PointSchedule::Simd(_) => batch.with_point_simd()?,
            _ => batch,
        };
        let target = batch.into_point_target()?;
        let base = group * chunk;
        let mut outcomes = Vec::with_capacity(initial.len());
        if schedule == PointSchedule::Single {
            for (i, x) in initial.iter().enumerate() {
                outcomes.push(maximize(
                    &target,
                    x.as_ref(),
                    objective.clone(),
                    options.clone(),
                ));
                completed(base + i);
            }
        } else {
            for packet in initial.chunks(width) {
                let first = base + outcomes.len();
                outcomes.extend(solve(&target, packet, &objective, &options, |i| {
                    completed(first + i)
                })?);
            }
        }
        Ok(outcomes)
    };
    match execution {
        Execution::Sequential => worker((0, starts)),
        Execution::Parallel(pool) => pool.install(|| {
            if starts.len() <= chunk {
                return worker((0, starts));
            }
            let groups: Result<Vec<_>, _> =
                starts.par_chunks(chunk).enumerate().map(worker).collect();
            Ok(groups?.into_iter().flatten().collect())
        }),
    }
}

fn solve(
    target: &impl BatchLogDensityGradient<Error = AssemblyError>,
    packet: &[impl AsRef<[f64]>],
    objective: &ObjectiveDescription,
    options: &LbfgsOptions,
    completed: impl Fn(usize),
) -> Result<Vec<Outcome>, AssemblyError> {
    let n = target.dimension();
    let shape = |count| {
        BatchShape::new(n, count, BatchLayout::ChainMajor).map_err(|_| AssemblyError::Shape)
    };
    let size = shape(packet.len())?.storage_len();
    let mut points = vec![0.; size];
    let mut grads = vec![0.; size];
    let mut status: Vec<_> = (0..packet.len()).map(|_| BatchLane::Pending).collect();
    let mut outcomes: Vec<_> = (0..packet.len()).map(|_| None).collect();
    let mut live = Vec::with_capacity(packet.len());
    for (i, x) in packet.iter().enumerate() {
        let mut display = options.progress.then(FitProgress::stderr);
        match Search::new(n, x.as_ref(), objective.clone(), options.clone()) {
            Ok(search) => {
                if let Some(d) = &mut display {
                    d.update(&search.result);
                }
                live.push((i, search, display));
            }
            Err(error) => {
                outcomes[i] = Some(Err(error.into()));
                completed(i);
            }
        }
    }
    while !live.is_empty() {
        let request = shape(live.len())?;
        let len = request.storage_len();
        for (j, (_, search, _)) in live.iter().enumerate() {
            points[j * n..(j + 1) * n].copy_from_slice(&search.point);
        }
        evaluate_batch(
            target,
            request,
            &points[..len],
            &mut grads[..len],
            &mut status[..live.len()],
        )
        .map_err(|e| AssemblyError::Factor(Box::new(e)))?;
        // Remove in reverse, so each request still maps to its own answer.
        for j in (0..live.len()).rev() {
            let BatchLane::Complete(answer) = std::mem::replace(&mut status[j], BatchLane::Pending)
            else {
                unreachable!("checked batch protocol")
            };
            let (_, search, display) = &mut live[j];
            search.result.evaluations += 1;
            let next = answer.and_then(|value| {
                search.gradient.copy_from_slice(&grads[j * n..(j + 1) * n]);
                search.advance(Some(value), &mut || false, &mut |r| {
                    if let Some(d) = display {
                        d.update(r);
                    }
                })
            });
            if matches!(next, Ok(true)) {
                continue;
            }
            let (i, search, mut display) = live.swap_remove(j);
            let result = match next {
                Ok(_) => Ok(search.result),
                Err(error) => Err(failed(search.result, error)),
            };
            if let Some(d) = &mut display {
                d.finish(&result);
            }
            outcomes[i] = Some(result);
            completed(i);
        }
    }
    Ok(outcomes
        .into_iter()
        .map(|r| r.expect("all starts completed"))
        .collect())
}

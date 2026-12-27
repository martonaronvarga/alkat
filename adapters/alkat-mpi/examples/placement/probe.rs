//! Separate transport and arithmetic probes. Neither modifies timed workers.
use super::{AnovaPartition, Comparison, Integration, RANKS, TaskResult, Value, json};
use mpi::{Threading, collective::SystemOperation, topology::SimpleCommunicator, traits::*};
use std::time::Instant;

// The fixed five-model fixture has six scales plus five adjustments per draw.
pub(super) const WAVE: usize = 256;
const REPEATS: usize = 128;
pub(super) const MAX_BYTES: usize = 65536;

fn measure(world: &SimpleCommunicator, mut operation: impl FnMut()) -> f64 {
    for _ in 0..8 {
        operation();
    }
    world.barrier();
    let start = Instant::now();
    for _ in 0..REPEATS {
        operation();
    }
    let elapsed = start.elapsed().as_secs_f64() * 1e9 / REPEATS as f64;
    let mut slowest = 0.;
    world.all_reduce_into(&elapsed, &mut slowest, SystemOperation::max());
    slowest
}

pub(super) fn collectives(rank: usize, layout: (usize, usize, usize)) -> TaskResult<Value> {
    let (universe, provided) =
        mpi::initialize_with_threading(Threading::Funneled).ok_or("already initialized")?;
    let world = universe.world();
    if provided == Threading::Single || world.size() != RANKS as i32 || world.rank() != rank as i32
    {
        return Err("wrong probe world".into());
    }
    let root = world.process_at_rank(0);
    let mut buffer = vec![1u8; MAX_BYTES];
    let mut received = vec![0u8; MAX_BYTES];
    let mut header = [1u64; 4];
    let mut code = 0u64;
    let header_ns = measure(&world, || root.broadcast_into(&mut header));
    let vote = || world.all_reduce_into(&u64::MAX, &mut code, SystemOperation::min());
    let vote_ns = measure(&world, vote);
    let mut transfer = |request: usize, packet: usize| {
        let broadcast = measure(&world, || root.broadcast_into(&mut buffer[..request]));
        let gather = measure(&world, || {
            if rank == 0 {
                root.gather_into_root(&buffer[..packet], &mut received[..packet * RANKS]);
            } else {
                root.gather_into(&buffer[..packet]);
            }
        });
        json!({"request":request,"reply":packet*RANKS,"broadcast_ns":broadcast,"gather_ns":gather})
    };
    let (blocks, max, width) = layout;
    let small = transfer(1, 1);
    let large = transfer(MAX_BYTES, MAX_BYTES / RANKS);
    // Compare interpolation to real message widths. Exclude these from pricing.
    let actual = transfer(max * 8, blocks.div_ceil(RANKS) * width * 8);
    Ok(json!({"header_ns":header_ns,"vote_ns":vote_ns,"small":small,"large":large,"actual":actual}))
}

/// Use real requests and evaluators to isolate the driver and longest rank.
/// Serialize the blocks on one core. This predicts imbalance without timing
/// a barrier or counting rank wait time as numerical work.
pub(super) fn critical(
    partition: &AnovaPartition<'_>,
    settings: Integration,
) -> TaskResult<(Vec<Comparison>, Value)> {
    let mut eval = partition.evaluator();
    let width = partition.layout().2;
    let mut span = 0;
    let mut busy = 0;
    let mut exchange = 0;
    let mut waves = 0;
    let start = Instant::now();
    let result = partition.compare(settings, |request, replies| {
        let begin = Instant::now();
        let mut rank_ns = [0u128; RANKS];
        for (i, elapsed) in rank_ns.iter_mut().enumerate() {
            let time = Instant::now();
            for (id, slot) in replies
                .chunks_exact_mut(width)
                .enumerate()
                .skip(i)
                .step_by(RANKS)
            {
                eval(id, request, slot).map_err(std::io::Error::other)?;
            }
            *elapsed = time.elapsed().as_nanos();
        }
        busy += rank_ns.iter().sum::<u128>();
        span += rank_ns.into_iter().max().unwrap_or_default();
        waves += 1;
        exchange += begin.elapsed().as_nanos();
        Ok(())
    })?;
    let driver = start.elapsed().as_nanos() - exchange;
    Ok((
        result,
        json!({"waves":waves,"busy_ns":busy,"span_ns":span,"driver_ns":driver}),
    ))
}

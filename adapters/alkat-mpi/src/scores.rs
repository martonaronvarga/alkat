//! Synchronous whole-factor score requests on persistent workers.
pub(super) mod inference;

use super::{
    Command, Config, Exchange, Exit, Protocol, Rank, TaskResult, drive, placement::Buffers,
};
use alkat::{
    analysis::campaign::{LikelihoodPartition, ScoreWorker},
    optimize::ObjectiveKind,
};
use mpi::{topology::SimpleCommunicator, traits::*};
use std::{io, ops::ControlFlow};

/// Response to the previous request, borrowed until the driver returns.
#[derive(Debug)]
pub enum Score<'a> {
    /// Before the first proposal.
    Initial,
    /// Complete constrained result, without a parameter-chart Jacobian.
    Evaluated {
        /// Selected log density or objective.
        value: f64,
        /// Analytic gradient in constrained layout order.
        gradient: &'a [f64],
    },
    /// A nonfinite point, explicitly numerical model failure or sum overflow.
    /// No partial value or gradient is available.
    Rejected,
}

/// Rank-zero decision after inspecting the previous result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Proposal {
    /// Evaluate the supplied constrained point on all workers.
    Evaluate,
    /// End the stream after all previous responses.
    Stop,
    /// Cancel at the current request boundary.
    Cancel,
}

struct State {
    worker: ScoreWorker,
    point: Vec<f64>,
    packet: Vec<u8>,
    gathered: Vec<u8>,
    gradient: Vec<f64>,
    value: Option<f64>,
}

impl State {
    fn new(
        rank: Rank,
        config: Config,
        plan: LikelihoodPartition,
        objective: ObjectiveKind,
    ) -> TaskResult<Self> {
        let buffers = Buffers::scores(&plan, rank.size)?;
        if buffers.request > config.capacity {
            return Err("score request exceeds configured capacity".into());
        }
        let worker = plan.into_worker(rank.index, rank.size, objective, config.identity)?;
        let dimension = worker.dimension();
        let count = buffers.packet;
        debug_assert_eq!(count, worker.packet_bytes());
        let root = rank.index == 0;
        Ok(Self {
            worker,
            point: vec![f64::NAN; dimension],
            packet: vec![0; count],
            gathered: vec![0; if root { count * rank.size } else { 0 }],
            gradient: vec![0.; if root { dimension } else { 0 }],
            value: None,
        })
    }

    fn exchange(protocol: Protocol) -> Exchange<Self> {
        Exchange {
            protocol,
            identity: |s| s.worker.identity(),
            collect: Self::collect,
        }
    }

    fn request(point: &[f64], bytes: &mut [u8]) -> Command {
        for (word, value) in bytes.chunks_exact_mut(8).zip(point) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        Command::Run(size_of_val(point))
    }

    fn work(&mut self, epoch: u64, bytes: &[u8]) -> TaskResult<ControlFlow<()>> {
        if bytes.len() != size_of_val(&self.point[..]) {
            return Err("wrong constrained point width".into());
        }
        for (slot, &word) in self.point.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *slot = f64::from_le_bytes(word);
        }
        self.worker.evaluate(epoch, &self.point, &mut self.packet)?;
        Ok(ControlFlow::Continue(()))
    }

    fn collect(&mut self, epoch: u64, world: &SimpleCommunicator) -> TaskResult<()> {
        let root = world.process_at_rank(0);
        if world.rank() == 0 {
            root.gather_into_root(&self.packet[..], &mut self.gathered[..]);
            self.value =
                self.worker
                    .reduce(epoch, &self.point, &self.gathered, &mut self.gradient)?;
        } else {
            root.gather_into(&self.packet[..]);
        }
        Ok(())
    }
}

/// Evaluate successive constrained points on a fixed whole-factor partition.
///
/// `build` constructs the same partition once on every rank. Bind captured
/// data and build identity in [Config]. The driver runs only on rank zero.
/// It receives the next epoch, the previous [Score] and the point buffer
/// (initially NaNs, then the previous point). Write the next proposal in
/// place. The number in [Exit] counts completed requests including numerical
/// rejections. Structural errors stop the stream on every rank.
///
/// [ObjectiveKind::Likelihood] omits global terms, [ObjectiveKind::Posterior]
/// adds priors and forbids potentials, and [ObjectiveKind::Other] includes
/// every declared term. The caller owns the parameter chart. Configure at
/// least eight bytes per constrained coordinate. Both request and total
/// gathered score buffers are individually bounded by [crate::MAX_REQUEST_BYTES].
/// The ownership, callback and launcher requirements of [super::run] apply.
pub fn run_scores(
    config: Config,
    objective: ObjectiveKind,
    build: impl FnOnce(Rank) -> TaskResult<LikelihoodPartition>,
    mut driver: impl FnMut(u64, Score<'_>, &mut [f64]) -> TaskResult<Proposal>,
) -> io::Result<Exit> {
    drive(
        config,
        |rank| State::new(rank, config, build(rank)?, objective),
        |state, epoch, bytes| {
            let score = match (epoch, state.value) {
                (0, _) => Score::Initial,
                (_, Some(value)) => Score::Evaluated {
                    value,
                    gradient: &state.gradient,
                },
                (_, None) => Score::Rejected,
            };
            Ok(match driver(epoch, score, &mut state.point)? {
                Proposal::Stop => Command::Stop,
                Proposal::Cancel => Command::Cancel,
                Proposal::Evaluate => State::request(&state.point, bytes),
            })
        },
        State::work,
        Some(State::exchange(Protocol::Scores)),
    )
}

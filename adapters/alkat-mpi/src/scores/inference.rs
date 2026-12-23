//! A synchronous constrained model for the caller's existing inference loop.
use super::State;
use crate::{Command, Config, Exit, Rank, Stream, TaskResult, invoke, with_stream};
use alkat::{
    analysis::campaign::LikelihoodPartition,
    model::{ComposedObjective, ConstrainedModel, Execution, ModelError, TransformedTarget},
    optimize::ObjectiveKind,
    session::{ConfigurationError, RunOutcome, Session, SessionBuilder, storage::Sink},
    transform::ParameterLayout,
};
use mpi::{topology::SimpleCommunicator, traits::*};
use std::{
    fmt::Write,
    io,
    ops::ControlFlow,
    sync::Mutex,
    thread::{self, ThreadId},
};

/// A rejected proposal is recoverable. All other errors are structural.
#[derive(Debug, thiserror::Error)]
pub enum ScoreError {
    /// Nonrepresentable point, contribution or combined score.
    #[error("numerically rejected distributed score")]
    Rejected,
    /// Wrong buffer length, thread, reentrant call or closed stream.
    #[error("invalid distributed evaluation context")]
    Context,
    /// A collective request failed. The entire job must stop.
    #[error(transparent)]
    Collective(io::Error),
}

struct Requests {
    stream: Stream<State>,
    failed: Option<io::Error>,
}

/// Rank-zero access to a single resident score stream. The callback borrows
/// this value only while MPI is alive. Calls are confined to its owner thread.
pub struct Inference {
    owner: ThreadId,
    layout: ParameterLayout,
    target_id: String,
    kind: ObjectiveKind,
    // Session factories are Sync even in sequential execution. Never wait
    // for a competing evaluator, nor move an MPI handle across threads.
    requests: Mutex<Requests>,
}

impl ConstrainedModel for &Inference {
    type Error = ScoreError;

    fn dimension(&self) -> usize {
        self.layout.constrained_dimension()
    }

    fn is_numerical_error(&self, error: &ScoreError) -> bool {
        matches!(error, ScoreError::Rejected)
    }

    fn logp_grad(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, ScoreError> {
        if thread::current().id() != self.owner
            || point.len() != self.dimension()
            || gradient.len() != self.dimension()
        {
            return Err(ScoreError::Context);
        }
        let mut requests = self.requests.try_lock().map_err(|_| ScoreError::Context)?;
        if requests.failed.is_some() {
            return Err(ScoreError::Context);
        }
        let stream = &mut requests.stream;
        let command = State::request(point, &mut stream.bytes);
        let world = SimpleCommunicator::world();
        let error = match stream.step(&world, Ok(command), State::work) {
            Ok(ControlFlow::Continue(())) => {
                let value = stream.state.value.ok_or(ScoreError::Rejected)?;
                gradient.copy_from_slice(&stream.state.gradient);
                return Ok(value);
            }
            Ok(ControlFlow::Break(_)) => io::Error::other("unexpected end of score stream"),
            Err(error) => error,
        };
        // Peers already left the protocol. Remember this even if the
        // application consumes an error or the session retains it in a chain.
        requests.failed = Some(io::Error::other(error.to_string()));
        Err(ScoreError::Collective(error))
    }
}

impl Inference {
    /// The term selection used for all requests, including global factors.
    pub fn kind(&self) -> ObjectiveKind {
        self.kind
    }

    /// Stable across rank changes for the same workload and ordered partition.
    pub fn target_id(&self) -> &str {
        &self.target_id
    }

    /// Optimization in free coordinates, without a coordinate Jacobian.
    pub fn objective(&self) -> Result<ComposedObjective<&Self>, ModelError<ScoreError>> {
        ComposedObjective::new(self, self.layout.clone())
    }

    /// Sampling in free coordinates, including the chart Jacobian and its pullback.
    pub fn target(&self) -> Result<TransformedTarget<&Self>, ModelError<ScoreError>> {
        TransformedTarget::new(self, self.layout.clone())
    }

    /// Bind session provenance and free dimension to this score stream.
    /// Use the ordinary builder for the kernel, seed, warmup, diagnostics,
    /// cancellation and frozen restart. Initial positions are unconstrained.
    pub fn session_builder(&self, initial: Vec<Vec<f64>>) -> SessionBuilder {
        SessionBuilder::new(
            self.target_id(),
            self.layout.unconstrained_dimension(),
            initial,
        )
    }

    /// Run an ordinary HMC or NUTS session on the driver. Chains run in
    /// logical order and each constrained evaluation spans the full world.
    /// Inspect the returned status, including failures and cancellation.
    pub fn sample(
        &self,
        session: &Session,
        sink: &impl Sink,
    ) -> Result<RunOutcome<ModelError<ScoreError>>, ConfigurationError> {
        let provenance = session.provenance();
        if provenance.target_id != self.target_id
            || provenance.dimension != self.layout.unconstrained_dimension()
            || thread::current().id() != self.owner
        {
            return Err(ConfigurationError);
        }
        session.run(|_| self.target(), Execution::Sequential, sink)
    }
}

/// Run one synchronous inference driver on rank zero. All other ranks
/// participate in every requested score. Use [Inference::objective] with
/// Alkat's optimizer and [Inference::sample] with its session machinery.
///
/// The driver may capture local output by mutable reference. Return
/// `ControlFlow::Continue(())` to finish or `Break(())` after a cooperative
/// cancellation. Propagate application failures as errors. A failed
/// collective terminates the stream even if the caller ignores the error.
/// [Exit] counts constrained evaluations, including numerical rejections.
/// The setup, workload identity and launcher rules of [super::run_scores] apply.
pub fn run_inference(
    config: Config,
    objective: ObjectiveKind,
    build: impl FnOnce(Rank) -> TaskResult<LikelihoodPartition>,
    driver: impl FnOnce(&Inference) -> TaskResult<ControlFlow<()>>,
) -> io::Result<Exit> {
    with_stream(
        config,
        |rank| State::new(rank, config, build(rank)?, objective),
        Some(State::exchange(2)),
        |world, mut stream| {
            if world.rank() != 0 {
                loop {
                    if let ControlFlow::Break(exit) =
                        stream.step(world, Ok(Command::Stop), State::work)?
                    {
                        return Ok(exit);
                    }
                }
            }
            let worker = &stream.state.worker;
            let mut target_id = String::from("alkat-resident/1/");
            for byte in worker.target_identity() {
                write!(target_id, "{byte:02x}").expect("writing to a string");
            }
            let root = Inference {
                owner: thread::current().id(),
                layout: worker.layout().clone(),
                target_id,
                kind: objective,
                requests: Mutex::new(Requests {
                    stream,
                    failed: None,
                }),
            };
            let decision = invoke(|| driver(&root)).map(|flow| match flow {
                ControlFlow::Continue(()) => Command::Stop,
                ControlFlow::Break(()) => Command::Cancel,
            });
            let mut requests = root
                .requests
                .into_inner()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(error) = requests.failed {
                return Err(error);
            }
            match requests.stream.step(world, decision, State::work)? {
                ControlFlow::Break(exit) => Ok(exit),
                ControlFlow::Continue(()) => unreachable!("terminal control command"),
            }
        },
    )
}

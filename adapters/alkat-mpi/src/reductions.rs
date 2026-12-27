//! Synchronous reductions of law-owned, fixed-width logical blocks.
use crate::{
    Command, Config, Exchange, Exit, Protocol, Rank, TaskResult, agree, invoke, placement::Buffers,
    with_stream,
};
use alkat::{
    distributions::modeling::{
        anova::{Anova, AnovaError, AnovaPartition, Comparison, Integration},
        gaussian_lpa::{
            GaussianLpaData, GaussianLpaSpec, LpaConstrainedPoint, LpaEm, LpaEmPartition,
        },
    },
    model::assembly::AssemblyError,
};
use mpi::{topology::SimpleCommunicator, traits::*};
use std::{io, ops::ControlFlow, rc::Rc};

type Gather<'a> = dyn FnMut(&[f64], &mut [f64]) -> io::Result<()> + 'a;
type Evaluate<'a> = Box<dyn FnMut(usize, &[f64], &mut [f64]) -> TaskResult<()> + 'a>;

/// A rank-zero driver borrowing the collective stream for one LPA candidate.
pub struct LpaFits<'a, 'data> {
    plan: &'a LpaEmPartition<'data>,
    gather: &'a mut Gather<'a>,
}

impl<'data> LpaFits<'_, 'data> {
    /// Run one conditional EM start. Rank zero owns accepted state and
    /// continuation decisions. See [LpaEmPartition::fit] for the contract.
    /// # Errors
    /// Propagates initialization, EM and transport errors.
    pub fn fit(
        &mut self,
        start: &LpaConstrainedPoint,
        squarem: bool,
        keep_going: impl FnMut(&LpaEm<'_>) -> bool,
    ) -> Result<LpaEm<'data>, AssemblyError> {
        self.plan.fit(start, squarem, keep_going, &mut self.gather)
    }
}

/// Run a bank of conditional EM starts on one prepared sample. Each rank
/// provides the complete binding. Choose the logical block count independently
/// of placement. Only rank zero calls `driver`. [Exit] counts E-step requests,
/// including rejected extrapolations. The [crate::run] launcher rules apply.
/// # Errors
/// Invalid layouts, disagreement, application and collective failures stop the job.
pub fn run_lpa<'a>(
    config: Config,
    data: &'a GaussianLpaData,
    spec: GaussianLpaSpec,
    blocks: usize,
    driver: impl FnOnce(&mut LpaFits<'_, 'a>) -> TaskResult<ControlFlow<()>>,
) -> io::Result<Exit> {
    reduce(
        config,
        Protocol::Lpa,
        || {
            let plan = LpaEmPartition::new(data, spec, blocks)?;
            Ok((plan.identity(), plan.layout(), plan))
        },
        |plan| Box::new(|id, input, out| Ok(plan.evaluate(id, input, out)?)),
        |plan, gather| driver(&mut LpaFits { plan, gather }),
    )
}

/// Rank-zero access to independent replications of a paired ANOVA bank.
pub struct AnovaBanks<'a, 'data> {
    plan: &'a AnovaPartition<'data>,
    gather: &'a mut Gather<'a>,
}

impl AnovaBanks<'_, '_> {
    /// Run one complete shared-proposal integration, including tail screens,
    /// tuning and paired uncertainty. See [AnovaPartition::compare].
    /// # Errors
    /// Propagates integration and exchange failures.
    pub fn compare(&mut self, settings: Integration) -> Result<Vec<Comparison>, AnovaError> {
        self.plan.compare(settings, &mut self.gather)
    }
}

/// Integrate shared ANOVA banks with every model of a draw on one worker.
/// Supply the same complete design and subset budget on every rank. Rank
/// zero owns the proposals, RNG and ordered paired reduction. [Exit] counts
/// waves of draws. The [crate::run] launcher rules apply.
/// # Errors
/// Invalid layouts, disagreement, application and collective failures stop the job.
pub fn run_anova(
    config: Config,
    model: &Anova,
    max_models: usize,
    blocks: usize,
    driver: impl FnOnce(&mut AnovaBanks<'_, '_>) -> TaskResult<ControlFlow<()>>,
) -> io::Result<Exit> {
    reduce(
        config,
        Protocol::Anova,
        || {
            let plan = AnovaPartition::new(model, max_models, blocks)?;
            Ok((plan.identity(), plan.layout(), plan))
        },
        |plan| {
            let mut work = plan.evaluator();
            Box::new(move |id, input, out| Ok(work(id, input, out)?))
        },
        |plan, gather| driver(&mut AnovaBanks { plan, gather }),
    )
}

struct State<P> {
    plan: Rc<P>,
    identity: [u8; 32],
    rank: Rank,
    blocks: usize,
    width: usize,
    input: Vec<f64>,
    packet: Vec<f64>,
    collected: Vec<f64>,
}

type Layout = (usize, usize, usize);

impl<P> State<P> {
    fn new(
        rank: Rank,
        config: Config,
        (identity, (blocks, max, width), plan): ([u8; 32], Layout, P),
    ) -> TaskResult<Self> {
        let buffers = Buffers::blocks((blocks, max, width), rank.size)?;
        if buffers.request > config.capacity {
            return Err("block request exceeds configured capacity".into());
        }
        let count = buffers.packet / size_of::<f64>();
        Ok(Self {
            plan: Rc::new(plan),
            identity,
            rank,
            blocks,
            width,
            input: vec![0.; max],
            packet: vec![0.; count],
            collected: vec![
                0.;
                if rank.index == 0 {
                    count * rank.size
                } else {
                    0
                }
            ],
        })
    }

    fn work(&mut self, bytes: &[u8], evaluate: &mut Evaluate<'_>) -> TaskResult<ControlFlow<()>> {
        let (words, tail) = bytes.as_chunks::<8>();
        if words.is_empty() || !tail.is_empty() || words.len() > self.input.len() {
            return Err("invalid block request".into());
        }
        let input = &mut self.input[..words.len()];
        for (x, &word) in input.iter_mut().zip(words) {
            *x = f64::from_le_bytes(word);
        }
        let indices = (self.rank.index..self.blocks).step_by(self.rank.size);
        for (id, slot) in indices.zip(self.packet.chunks_exact_mut(self.width)) {
            evaluate(id, input, slot)?;
        }
        Ok(ControlFlow::Continue(()))
    }

    fn collect(&mut self, _: u64, world: &SimpleCommunicator) -> TaskResult<()> {
        let root = world.process_at_rank(0);
        if self.rank.index == 0 {
            root.gather_into_root(&self.packet[..], &mut self.collected[..]);
        } else {
            root.gather_into(&self.packet[..]);
        }
        Ok(())
    }

    fn unpack(&self, out: &mut [f64]) {
        for (id, slot) in out.chunks_exact_mut(self.width).enumerate() {
            let start =
                (id % self.rank.size) * self.packet.len() + (id / self.rank.size) * self.width;
            slot.copy_from_slice(&self.collected[start..start + self.width]);
        }
    }
}

// A fixed-size gather retains each complete logical block, with unused
// slots only at packet tails. Never perform a rank-ordered floating sum.
fn reduce<P>(
    config: Config,
    protocol: Protocol,
    build: impl FnOnce() -> TaskResult<([u8; 32], Layout, P)>,
    worker: impl FnOnce(&P) -> Evaluate<'_>,
    driver: impl for<'a> FnOnce(&'a P, &'a mut Gather<'a>) -> TaskResult<ControlFlow<()>>,
) -> io::Result<Exit> {
    with_stream(
        config,
        |rank| State::new(rank, config, build()?),
        Some(Exchange {
            protocol,
            identity: |s: &State<P>| s.identity,
            collect: State::collect,
        }),
        |world, mut stream| {
            let plan = Rc::clone(&stream.state.plan);
            let mut evaluate = agree(world, "block setup", 0, invoke(|| Ok(worker(&plan))))?;
            let mut work = |s: &mut State<P>, _: u64, bytes: &[u8]| s.work(bytes, &mut evaluate);
            if world.rank() != 0 {
                return stream.serve(world, work);
            }

            // Do not enter another collective after a peer has left, even if
            // the caller handled an error as a failed start or replication.
            let mut failed = None;
            let decision = invoke(|| {
                driver(&plan, &mut |request, replies| {
                    if failed.is_some() {
                        return Err(io::Error::other("closed reduction stream"));
                    }
                    if size_of_val(request) > stream.bytes.len()
                        || replies.len() != stream.state.blocks * stream.state.width
                    {
                        return Err(io::Error::other("invalid reduction buffers"));
                    }
                    for (word, x) in stream.bytes.chunks_exact_mut(8).zip(request) {
                        word.copy_from_slice(&x.to_le_bytes());
                    }
                    match stream.step(world, Ok(Command::Run(size_of_val(request))), &mut work) {
                        Ok(ControlFlow::Continue(())) => {
                            stream.state.unpack(replies);
                            Ok(())
                        }
                        Ok(ControlFlow::Break(_)) => {
                            unreachable!("a reduction cannot cancel inside a block")
                        }
                        Err(error) => {
                            failed = Some(io::Error::other(error.to_string()));
                            Err(error)
                        }
                    }
                })
            });
            stream.finish(world, decision, failed, work)
        },
    )
}

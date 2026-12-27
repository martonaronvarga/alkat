#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

use mpi::{Threading, collective::SystemOperation, topology::SimpleCommunicator, traits::*};
use std::{
    io::{self, Write},
    ops::ControlFlow,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::atomic::{AtomicBool, Ordering},
};

const VERSION: u64 = 1;
const RUN: u64 = 1;
const STOP: u64 = 2;
const CANCEL: u64 = 3;
const DIAGNOSTIC: usize = 512;
static STARTED: AtomicBool = AtomicBool::new(false);

mod placement;
pub use placement::{CollectiveCost, Reduction};
mod reductions;
pub use reductions::{AnovaBanks, LpaFits, run_anova, run_lpa};
mod scores;
pub use scores::inference::{Inference, ScoreError, run_inference};
pub use scores::{Proposal, Score, run_scores};

/// Hard limit on the reusable request buffer per process, below MPI's count limit.
pub const MAX_REQUEST_BYTES: usize = 16 * 1024 * 1024;

/// All ranks must supply identical settings before any application code runs.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Expected MPI world size. This also detects accidental singleton launches.
    pub ranks: usize,
    /// Fingerprint of the executable, request schema and agreed workload inputs.
    pub identity: [u8; 32],
    /// Capacity in bytes, inclusive, in `1..=MAX_REQUEST_BYTES`.
    pub capacity: usize,
}

/// Physical placement, used for work assignment only. Seeds belong to logical units.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Rank {
    /// Zero-based process index. Rank zero also drives the request stream.
    pub index: usize,
    /// Total number of participating processes, including the driver.
    pub size: usize,
}

/// Decision made by rank zero at a request boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Command {
    /// Distribute the first `n` bytes of the supplied buffer to every rank.
    Run(usize),
    /// Finish successfully without another worker call.
    Stop,
    /// Cancel without another worker call.
    Cancel,
}

/// All healthy ranks return the same terminal status.
#[must_use = "check for cancellation before consuming a campaign"]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Exit {
    /// Number of unanimously completed requests.
    Complete(u64),
    /// Number completed before cancellation. A partial request may have durable units.
    Cancelled(u64),
}

/// Application callbacks may propagate errors from the underlying experiment.
pub type TaskResult<T> = Result<T, Box<dyn std::error::Error>>;

// Format user errors inside the unwind guard. No callback error or unwind may
// strand other ranks waiting for the next collective.
fn invoke<T>(f: impl FnOnce() -> TaskResult<T>) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(|| {
        f().map_err(|error| {
            // Write directly to a bounded slice, even for an arbitrarily
            // verbose Display implementation supplied by the caller.
            let mut buffer = [0; DIAGNOSTIC];
            let mut remaining = &mut buffer[..];
            let _ = write!(remaining, "{error}");
            let len = DIAGNOSTIC - remaining.len();
            String::from_utf8_lossy(&buffer[..len]).into_owned()
        })
    }))
    .unwrap_or_else(|_| Err("callback panicked".into()))
}

// A failure outranks cancellation, with lowest rank breaking ties. Only the
// elected rank broadcasts a diagnostic. Success costs one small all-reduce.
fn vote(
    world: &SimpleCommunicator,
    phase: &str,
    epoch: u64,
    error: Option<&str>,
    cancelled: bool,
) -> io::Result<ControlFlow<()>> {
    const OK: u64 = u64::MAX;
    const BREAK: u64 = OK - 1;
    let code = if error.is_some() {
        world.rank() as u64
    } else if cancelled {
        BREAK
    } else {
        OK
    };
    let mut winner = OK;
    world.all_reduce_into(&code, &mut winner, SystemOperation::min());
    match winner {
        OK => return Ok(ControlFlow::Continue(())),
        BREAK => return Ok(ControlFlow::Break(())),
        _ => {}
    }
    let mut message = [0_u8; DIAGNOSTIC];
    if let Some(detail) = error {
        let n = detail.len().min(message.len());
        message[..n].copy_from_slice(&detail.as_bytes()[..n]);
    }
    world
        .process_at_rank(winner as i32)
        .broadcast_into(&mut message);
    let detail = String::from_utf8_lossy(&message);
    Err(io::Error::other(format!(
        "{phase} at epoch {epoch} failed on rank {winner}: {}",
        detail.trim_end_matches('\0')
    )))
}

fn agree<T>(
    world: &SimpleCommunicator,
    phase: &str,
    epoch: u64,
    local: Result<T, String>,
) -> io::Result<T> {
    let _ = vote(
        world,
        phase,
        epoch,
        local.as_ref().err().map(String::as_str),
        false,
    )?;
    local.map_err(io::Error::other)
}

impl Config {
    // The bootstrap collective has a fixed layout, even on version mismatch.
    fn hello(self) -> [u64; 7] {
        let mut words = [VERSION, self.ranks as u64, self.capacity as u64, 0, 0, 0, 0];
        for (word, bytes) in words[3..].iter_mut().zip(self.identity.chunks_exact(8)) {
            *word = u64::from_le_bytes(bytes.try_into().expect("eight-byte chunk"));
        }
        words
    }

    fn prepare(
        self,
        hello: [u64; 7],
        size: usize,
        threading: Threading,
    ) -> Result<Vec<u8>, String> {
        if hello != self.hello() || self.ranks != size {
            return Err("protocol, identity, capacity or world size mismatch".into());
        }
        if threading == Threading::Single {
            return Err("MPI_THREAD_FUNNELED unavailable".into());
        }
        if !(1..=MAX_REQUEST_BYTES).contains(&self.capacity) {
            return Err("invalid request capacity".into());
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(self.capacity)
            .map_err(|e| e.to_string())?;
        bytes.resize(self.capacity, 0);
        Ok(bytes)
    }
}

fn decode(header: [u64; 4], epoch: u64, capacity: usize) -> Result<Command, String> {
    let [version, sequence, op, len] = header;
    if version != VERSION || sequence != epoch {
        return Err("unexpected protocol version or epoch".into());
    }
    match (op, len) {
        (STOP, 0) => Ok(Command::Stop),
        (CANCEL, 0) => Ok(Command::Cancel),
        (RUN, n) if n <= capacity as u64 && epoch < u64::MAX => Ok(Command::Run(n as usize)),
        _ => Err("invalid command, request length or exhausted epoch".into()),
    }
}

/// Run the same collective loop on all ranks. Call from `main` before using MPI.
/// External initialization, concurrent calls and reinitialization are unsupported.
///
/// `init` runs once per rank and can return non-`Send` private state. Only rank
/// zero calls `next`, with the next zero-based epoch and a cleared buffer.
/// `work` receives the same epoch and bytes on every rank, including zero.
/// Return `ControlFlow::Break(())` to cancel at the next collective. Any error
/// or unwinding callback panic terminates the job coherently. Error text sent
/// over MPI is bounded to 512 bytes. State is never reused after a failure.
///
/// A dead process, aborting panic or stuck callback requires an external
/// launcher timeout and a fresh invocation against durable campaign records.
pub fn run<S>(
    config: Config,
    init: impl FnOnce(Rank) -> TaskResult<S>,
    next: impl FnMut(&mut S, u64, &mut [u8]) -> TaskResult<Command>,
    work: impl FnMut(&mut S, u64, &[u8]) -> TaskResult<ControlFlow<()>>,
) -> io::Result<Exit> {
    drive(config, init, next, work, None)
}

// Only the adapter may extend the protocol. Never pass an MPI handle to
// user code or start gathering before every rank has completed local work.
#[derive(Clone, Copy)]
#[repr(u64)]
enum Protocol {
    Scores = 1,
    Inference = 2,
    Lpa = 3,
    Anova = 4,
}

struct Exchange<S> {
    protocol: Protocol,
    identity: fn(&S) -> [u8; 32],
    collect: fn(&mut S, u64, &SimpleCommunicator) -> TaskResult<()>,
}

fn drive<S>(
    config: Config,
    init: impl FnOnce(Rank) -> TaskResult<S>,
    mut next: impl FnMut(&mut S, u64, &mut [u8]) -> TaskResult<Command>,
    mut work: impl FnMut(&mut S, u64, &[u8]) -> TaskResult<ControlFlow<()>>,
    exchange: Option<Exchange<S>>,
) -> io::Result<Exit> {
    with_stream(config, init, exchange, |world, mut stream| {
        loop {
            let command = if world.rank() == 0 {
                stream.bytes.fill(0);
                invoke(|| next(&mut stream.state, stream.epoch, &mut stream.bytes))
            } else {
                Ok(Command::Stop)
            };
            if let ControlFlow::Break(exit) = stream.step(world, command, &mut work)? {
                return Ok(exit);
            }
        }
    })
}

// A stream never owns an MPI communicator. All collectives, including
// the final stop or cancellation, run on the thread that initialized MPI.
struct Stream<S> {
    state: S,
    bytes: Vec<u8>,
    epoch: u64,
    exchange: Option<Exchange<S>>,
}

fn with_stream<S>(
    config: Config,
    init: impl FnOnce(Rank) -> TaskResult<S>,
    exchange: Option<Exchange<S>>,
    body: impl FnOnce(&SimpleCommunicator, Stream<S>) -> io::Result<Exit>,
) -> io::Result<Exit> {
    if STARTED.swap(true, Ordering::Relaxed) {
        return Err(io::Error::other("MPI worker already started"));
    }
    let (universe, provided) = mpi::initialize_with_threading(Threading::Funneled)
        .ok_or_else(|| io::Error::other("MPI initialized externally"))?;
    let world = universe.world();
    let rank = Rank {
        index: world.rank() as usize,
        size: world.size() as usize,
    };
    let root = world.process_at_rank(0);
    // Keep the original fixed-width handshake. The upper word identifies
    // the protocol before ranks enter different collective sequences.
    let mode = exchange.as_ref().map_or(0, |e| e.protocol as u64) << 32;
    let mut hello = config.hello();
    hello[0] |= mode;
    root.broadcast_into(&mut hello);
    hello[0] ^= mode;
    let prepared = config.prepare(hello, rank.size, provided);
    let bytes = agree(&world, "startup", 0, prepared)?;
    let local = invoke(|| init(rank));
    let state = agree(&world, "init", 0, local)?;
    if let Some(exchange) = &exchange {
        let local = (exchange.identity)(&state);
        let mut expected = local;
        root.broadcast_into(&mut expected);
        let matching = (local == expected)
            .then_some(())
            .ok_or_else(|| "different partitions or objectives".into());
        let phase = match exchange.protocol {
            Protocol::Scores | Protocol::Inference => "score setup",
            Protocol::Lpa | Protocol::Anova => "block setup",
        };
        agree(&world, phase, 0, matching)?;
    }

    body(
        &world,
        Stream {
            state,
            bytes,
            epoch: 0,
            exchange,
        },
    )
}

impl<S> Stream<S> {
    // Peers follow the driver's synchronous requests until a terminal
    // decision or a collective failure. Only rank zero issues commands.
    fn serve(
        mut self,
        world: &SimpleCommunicator,
        mut work: impl FnMut(&mut S, u64, &[u8]) -> TaskResult<ControlFlow<()>>,
    ) -> io::Result<Exit> {
        loop {
            if let ControlFlow::Break(exit) = self.step(world, Ok(Command::Stop), &mut work)? {
                return Ok(exit);
            }
        }
    }

    fn finish(
        mut self,
        world: &SimpleCommunicator,
        decision: Result<ControlFlow<()>, String>,
        failed: Option<io::Error>,
        work: impl FnOnce(&mut S, u64, &[u8]) -> TaskResult<ControlFlow<()>>,
    ) -> io::Result<Exit> {
        // A failed collective has already released the other ranks.
        if let Some(error) = failed {
            return Err(error);
        }
        let command = decision.map(|flow| match flow {
            ControlFlow::Continue(()) => Command::Stop,
            ControlFlow::Break(()) => Command::Cancel,
        });
        match self.step(world, command, work)? {
            ControlFlow::Break(exit) => Ok(exit),
            ControlFlow::Continue(()) => unreachable!("terminal control command"),
        }
    }

    fn step(
        &mut self,
        world: &SimpleCommunicator,
        command: Result<Command, String>,
        work: impl FnOnce(&mut S, u64, &[u8]) -> TaskResult<ControlFlow<()>>,
    ) -> io::Result<ControlFlow<Exit>> {
        let root = world.process_at_rank(0);
        let epoch = self.epoch;
        let mut header = [VERSION, epoch, STOP, 0];
        let driver = command.map(|command| match command {
            Command::Run(n) => {
                header[2] = RUN;
                header[3] = n as u64;
            }
            Command::Stop => {}
            Command::Cancel => header[2] = CANCEL,
        });
        root.broadcast_into(&mut header);
        let command = driver.and_then(|()| decode(header, epoch, self.bytes.len()));
        // Agree before any rank slices a buffer, enters the payload collective or exits.
        let len = match agree(world, "request", epoch, command)? {
            Command::Run(n) => n,
            Command::Stop => return Ok(ControlFlow::Break(Exit::Complete(epoch))),
            Command::Cancel => return Ok(ControlFlow::Break(Exit::Cancelled(epoch))),
        };
        root.broadcast_into(&mut self.bytes[..len]);
        let result = invoke(|| work(&mut self.state, epoch, &self.bytes[..len]));
        let cancelled = matches!(result, Ok(ControlFlow::Break(())));
        let error = result.as_ref().err().map(String::as_str);
        if vote(world, "work", epoch, error, cancelled)?.is_break() {
            return Ok(ControlFlow::Break(Exit::Cancelled(epoch)));
        }
        if let Some(exchange) = &self.exchange {
            let result = invoke(|| (exchange.collect)(&mut self.state, epoch, world));
            let phase = match exchange.protocol {
                Protocol::Scores | Protocol::Inference => "score reduction",
                Protocol::Lpa | Protocol::Anova => "block reduction",
            };
            agree(world, phase, epoch, result)?;
        }
        self.epoch += 1;
        Ok(ControlFlow::Continue(()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_incompatible_startup_before_allocating() {
        let c = Config {
            ranks: 2,
            identity: [19; 32],
            capacity: 8,
        };
        let hello = c.hello();
        for field in 0..hello.len() {
            let mut foreign = hello;
            foreign[field] ^= 1;
            assert!(c.prepare(foreign, 2, Threading::Funneled).is_err());
        }
        assert!(c.prepare(hello, 1, Threading::Multiple).is_err());
        assert!(c.prepare(hello, 2, Threading::Single).is_err());
        for capacity in [0, MAX_REQUEST_BYTES + 1, usize::MAX] {
            let bad = Config { capacity, ..c };
            assert!(bad.prepare(bad.hello(), 2, Threading::Multiple).is_err());
        }
        let max = Config {
            capacity: MAX_REQUEST_BYTES,
            ..c
        };
        assert_eq!(
            max.prepare(max.hello(), 2, Threading::Funneled)
                .unwrap()
                .len(),
            MAX_REQUEST_BYTES
        );
    }

    #[test]
    fn malformed_or_replayed_commands_never_enter_the_payload_collective() {
        for header in [
            [VERSION + 1, 3, RUN, 1],
            [VERSION, 2, RUN, 1],
            [VERSION, 4, RUN, 1],
            [VERSION, 3, RUN, 9],
            [VERSION, 3, RUN, u64::MAX],
            [VERSION, 3, STOP, 1],
            [VERSION, 3, CANCEL, 1],
            [VERSION, 3, 0, 0],
        ] {
            assert!(decode(header, 3, 8).is_err());
        }
        assert!(decode([VERSION, u64::MAX, RUN, 0], u64::MAX, 8).is_err());
        assert_eq!(
            decode([VERSION, u64::MAX, STOP, 0], u64::MAX, 8),
            Ok(Command::Stop)
        );
    }
}

//! Transport bounds for an explicitly placed group of synchronous workers.
use super::{Config, MAX_REQUEST_BYTES};
use alkat::{
    analysis::campaign::{
        LikelihoodPartition,
        placement::{Plan, Quote},
    },
    distributions::modeling::{anova::AnovaPartition, gaussian_lpa::LpaEmPartition},
};
use std::io;

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "invalid reduction placement or message size",
    )
}

// The same bounds apply before a launch and inside each collective initializer.
pub(super) struct Buffers {
    pub request: usize,
    pub packet: usize,
}

impl Buffers {
    fn payload(&self, ranks: usize, requests: u64) -> io::Result<u64> {
        let bytes = self.request + ranks * self.packet;
        requests.checked_mul(bytes as u64).ok_or_else(invalid)
    }

    fn new(request: usize, packet: usize, ranks: usize) -> io::Result<Self> {
        if ranks == 0 || request > MAX_REQUEST_BYTES || packet > MAX_REQUEST_BYTES / ranks {
            return Err(invalid());
        }
        Ok(Self { request, packet })
    }

    pub(super) fn scores(partition: &LikelihoodPartition, ranks: usize) -> io::Result<Self> {
        let (request, packet) = partition.score_layout(ranks)?;
        Self::new(request, packet, ranks)
    }

    pub(super) fn blocks(
        (blocks, max, width): (usize, usize, usize),
        ranks: usize,
    ) -> io::Result<Self> {
        if ranks == 0 {
            return Err(invalid());
        }
        let bytes = |n: usize| n.checked_mul(size_of::<f64>()).ok_or_else(invalid);
        let words = blocks
            .div_ceil(ranks)
            .checked_mul(width)
            .ok_or_else(invalid)?;
        Self::new(bytes(max)?, bytes(words)?, ranks)
    }
}

/// Critical-path estimates for one synchronous exchange on a measured
/// allocation. Match the MPI build, transport, host layout, binding and load.
/// Rates use application bytes per nanosecond, independent of wire traffic.
#[derive(Clone, Copy, Debug)]
pub struct CollectiveCost {
    /// Simultaneously resident groups during calibration.
    pub groups: usize,
    /// Ranks per group during calibration.
    pub ranks: usize,
    /// Header and fixed broadcast and gather overhead per exchange.
    pub latency_ns: f64,
    /// Combined time for the request, work and collection votes.
    pub synchronization_ns: f64,
    /// Effective broadcast throughput, counting the request once.
    pub broadcast_bytes_per_ns: f64,
    /// Effective gather throughput, counting every rank's padded reply.
    pub gather_bytes_per_ns: f64,
    /// Largest calibrated broadcast in bytes.
    pub max_broadcast_bytes: usize,
    /// Largest calibrated aggregate gather in bytes.
    pub max_gather_bytes: usize,
}

impl CollectiveCost {
    /// Add transport to a compute-only quote for one complete unit. Include
    /// driver work and worker imbalance in the compute estimate, and charge
    /// startup and teardown separately. Count retries in `requests`.
    ///
    /// # Errors
    /// Rejects unmatched concurrency, unmeasured sizes, invalid estimates,
    /// overflow and already priced transport. Omit such alternatives from
    /// [Plan::choose]. Never interpret missing prices as free communication.
    pub fn price(
        self,
        reduction: Reduction<'_>,
        mut quote: Quote,
        requests: u64,
    ) -> io::Result<Quote> {
        let buffers = reduction.buffers(self.ranks)?;
        let gather = buffers.packet * self.ranks;
        if self.groups == 0
            || self.groups != quote.groups
            || self.ranks != quote.ranks
            || requests == 0
            || quote.communication_ns != 0.
            || quote.payload_bytes != 0
            || buffers.request > self.max_broadcast_bytes
            || gather > self.max_gather_bytes
            || [
                self.latency_ns,
                self.synchronization_ns,
                self.broadcast_bytes_per_ns,
                self.gather_bytes_per_ns,
            ]
            .iter()
            .any(|&v| !v.is_finite() || v <= 0.)
        {
            return Err(invalid());
        }
        quote.payload_bytes = buffers.payload(self.ranks, requests)?;
        quote.communication_ns = requests as f64
            * (self.latency_ns
                + self.synchronization_ns
                + buffers.request as f64 / self.broadcast_bytes_per_ns
                + gather as f64 / self.gather_bytes_per_ns);
        if !quote.communication_ns.is_finite() {
            return Err(invalid());
        }
        Ok(quote)
    }
}

/// A checked numerical decomposition borrowed for pre-launch sizing. Physical
/// placement cannot change the logical partition or split an opaque function.
#[derive(Clone, Copy)]
pub enum Reduction<'a> {
    /// Whole-factor constrained evaluations, including rank-zero inference.
    Scores(&'a LikelihoodPartition),
    /// Conditional LPA E-steps with driver-owned accepted state.
    Lpa(&'a LpaEmPartition<'a>),
    /// Shared ANOVA waves with paired comparisons.
    Anova(&'a AnovaPartition<'a>),
}

impl Reduction<'_> {
    /// Logical width for [Plan::choose]. This is independent of rank count.
    pub fn blocks(self) -> usize {
        match self {
            Self::Scores(plan) => plan.units(),
            Self::Lpa(plan) => plan.layout().0,
            Self::Anova(plan) => plan.layout().0,
        }
    }

    fn buffers(self, ranks: usize) -> io::Result<Buffers> {
        if ranks < 2 || ranks > self.blocks() || i32::try_from(ranks).is_err() {
            return Err(invalid());
        }
        match self {
            Self::Scores(plan) => Buffers::scores(plan, ranks),
            Self::Lpa(plan) => Buffers::blocks(plan.layout(), ranks),
            Self::Anova(plan) => Buffers::blocks(plan.layout(), ranks),
        }
    }

    /// Bound the application payload of one independent unit for a placement
    /// quote. Count one broadcast and all padded replies per request. A partial
    /// ANOVA wave counts at full width. This excludes collective control traffic
    /// and is independent of the network algorithm.
    /// # Errors
    /// Rejects invalid split widths, oversized messages and byte-count overflow.
    pub fn payload_bytes(self, ranks: usize, requests: u64) -> io::Result<u64> {
        self.buffers(ranks)?.payload(ranks, requests)
    }

    /// Configure one separately launched world for the selected group. Supply
    /// the original workload identity. Keep physical placement out of RNG and
    /// checkpoint identities. Use the same partition to execute the request.
    /// # Errors
    /// Rejects direct execution, missing groups, a changed logical width and
    /// messages that exceed the transport limits.
    pub fn config(self, plan: &Plan<'_>, group: usize, identity: [u8; 32]) -> io::Result<Config> {
        let choice = plan.choice().ok_or_else(invalid)?;
        if plan.blocks() != self.blocks() || group >= choice.quote.groups {
            return Err(invalid());
        }
        let ranks = choice.quote.ranks;
        let capacity = self.buffers(ranks)?.request.max(1);
        Ok(Config {
            ranks,
            identity,
            capacity,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alkat::{
        distributions::modeling::gaussian_lpa::{GaussianLpaData, GaussianLpaSpec, LpaCovariance},
        model::ExecutionCost,
    };

    #[test]
    fn price_only_matched_collectives_and_count_padded_replies() -> crate::TaskResult<()> {
        let data = GaussianLpaData::new(&[[Some(1.); 4]; 10])?;
        let spec = GaussianLpaSpec::new(2, LpaCovariance::VaryingFull)?;
        let plan = LpaEmPartition::new(&data, spec, 5)?;
        let reduction = Reduction::Lpa(&plan);
        let cost = CollectiveCost {
            groups: 2,
            ranks: 4,
            latency_ns: 7.,
            synchronization_ns: 11.,
            broadcast_bytes_per_ns: 2.,
            gather_bytes_per_ns: 4.,
            max_broadcast_bytes: 42 * 8,
            max_gather_bytes: 8 * 48 * 8,
        };
        let base = Quote {
            groups: 2,
            ranks: 4,
            ..Quote::direct(ExecutionCost::default())
        };
        let priced = cost.price(reduction, base, 3)?;
        assert_eq!(
            priced.communication_ns,
            3. * (7. + 11. + 336. / 2. + 3072. / 4.)
        );
        assert_eq!(priced.payload_bytes, reduction.payload_bytes(4, 3)?);
        assert!(cost.price(reduction, priced, 3).is_err());
        assert!(cost.price(reduction, base, 0).is_err());
        assert!(cost.price(reduction, base, u64::MAX).is_err());
        for bad in [
            CollectiveCost { ranks: 3, ..cost },
            CollectiveCost { groups: 1, ..cost },
            CollectiveCost {
                max_broadcast_bytes: 335,
                ..cost
            },
            CollectiveCost {
                max_gather_bytes: 3071,
                ..cost
            },
            CollectiveCost {
                broadcast_bytes_per_ns: 0.,
                ..cost
            },
            CollectiveCost {
                gather_bytes_per_ns: f64::INFINITY,
                ..cost
            },
            CollectiveCost {
                latency_ns: f64::NAN,
                ..cost
            },
            CollectiveCost {
                synchronization_ns: -1.,
                ..cost
            },
            CollectiveCost {
                latency_ns: f64::MAX,
                ..cost
            },
        ] {
            assert!(bad.price(reduction, base, 3).is_err());
        }
        Ok(())
    }

    #[test]
    fn padded_packets_share_the_transport_limit_with_live_workers() {
        let words = MAX_REQUEST_BYTES / size_of::<f64>();
        let layout = (3, words, words / 4);
        let exact = Buffers::blocks(layout, 2).unwrap();
        assert_eq!(exact.request, MAX_REQUEST_BYTES);
        assert_eq!(exact.packet, MAX_REQUEST_BYTES / 2);
        assert!(Buffers::blocks((3, 1, words / 4 + 1), 2).is_err());
        assert!(Buffers::blocks((3, words + 1, 1), 2).is_err());
        assert!(Buffers::blocks((usize::MAX, 1, usize::MAX), 2).is_err());
        assert!(Buffers::blocks(layout, 0).is_err());
    }
}

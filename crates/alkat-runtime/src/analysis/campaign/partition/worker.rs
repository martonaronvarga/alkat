//! Resident whole-factor selections and ordered in-memory transport.
//! A packet holds complete logical scores, never a rank-local partial sum.
use super::{
    ChainId, ConstrainedModel, Digest, LikelihoodPartition, NativeModel, OrderedScores, Sha256,
    invalid, io,
};
use crate::optimize::ObjectiveKind;
use alkat_core::model::assembly::FactorRole;
use alkat_core::transform::ParameterLayout;

const TAG: usize = 32;
const HEADER: usize = TAG + 1;

/// Rank-local prepared selections for a trusted, synchronous transport.
/// Every rank builds the same immutable model and keeps private workspaces
/// only for the assigned factors. Packets contain constrained values and
/// analytic gradients. The parameter chart belongs outside this sum.
#[must_use]
pub struct ScoreWorker {
    plan: LikelihoodPartition,
    rank: usize,
    workers: usize,
    local: Vec<NativeModel>,
    global: Option<NativeModel>,
    target: [u8; TAG],
    identity: [u8; TAG],
    packet: usize,
    scratch: Vec<f64>,
    reduction: OrderedScores,
}

impl LikelihoodPartition {
    /// Constrained request bytes and fixed reply bytes per worker, including
    /// the identity, status and padding. No score workspaces are allocated.
    /// # Errors
    /// Rejects zero workers or a buffer too large for this address space.
    pub fn score_layout(&self, workers: usize) -> io::Result<(usize, usize)> {
        if workers == 0 {
            return Err(invalid("invalid worker count"));
        }
        let request = self
            .model
            .layout()
            .constrained_dimension()
            .checked_mul(size_of::<f64>())
            .ok_or_else(|| invalid("score request size overflow"))?;
        let packet = request
            .checked_add(size_of::<f64>())
            .and_then(|n| n.checked_mul(self.units().div_ceil(workers)))
            .and_then(|n| n.checked_add(HEADER))
            .filter(|&n| {
                n.checked_mul(workers)
                    .is_some_and(|total| total <= isize::MAX as usize)
            })
            .ok_or_else(|| invalid("score buffer size overflow"))?;
        Ok((request, packet))
    }

    /// Prepare a strided worker once. Supply the same workload digest on all
    /// ranks, including the build, inputs and any opaque callback captures.
    /// Rank zero participates and owns the global terms.
    ///
    /// [ObjectiveKind::Likelihood] selects only the partition. [ObjectiveKind::Posterior]
    /// adds priors and rejects potentials. [ObjectiveKind::Other] explicitly
    /// requests the full declared sum, including priors and arbitrary potentials.
    /// No choice adds a Jacobian.
    ///
    /// # Errors
    /// Rejects invalid placement, incompatible roles and size overflow.
    pub fn into_worker(
        self,
        rank: usize,
        workers: usize,
        objective: ObjectiveKind,
        workload: [u8; 32],
    ) -> io::Result<ScoreWorker> {
        let units = self.units();
        let assigned = super::super::assignment(units, rank, workers)?;
        let dimension = self.model.layout().constrained_dimension();
        let (_, packet) = self.score_layout(workers)?;
        let kind = match objective {
            ObjectiveKind::Likelihood => 0,
            ObjectiveKind::Posterior => {
                self.model
                    .clone()
                    .select_posterior()
                    .map_err(io::Error::other)?;
                1
            }
            ObjectiveKind::Other => 2,
        };
        let global = if rank == 0
            && objective != ObjectiveKind::Likelihood
            && self
                .model
                .factors()
                .iter()
                .any(|f| f.role() != FactorRole::Likelihood)
        {
            Some(
                self.model
                    .clone()
                    .select_global_factors()
                    .map_err(io::Error::other)?
                    .into_native_model(),
            )
        } else {
            None
        };
        let target = Sha256::new()
            .chain_update(b"alkat-resident-scores/1")
            .chain_update(workload)
            .chain_update(self.signature)
            .chain_update([kind]);
        let identity = target
            .clone()
            .chain_update((workers as u64).to_le_bytes())
            .chain_update((packet as u64).to_le_bytes())
            .finalize()
            .into();
        let local = assigned
            .map(|i| self.select(i))
            .collect::<io::Result<_>>()?;
        Ok(ScoreWorker {
            plan: self,
            rank,
            workers,
            local,
            reduction: OrderedScores::new(units + usize::from(global.is_some()), dimension),
            global,
            target: target.finalize().into(),
            identity,
            packet,
            scratch: vec![0.; dimension + 1],
        })
    }
}

fn evaluate(model: &NativeModel, point: &[f64], score: &mut [f64]) -> io::Result<bool> {
    match model.logp_grad(point, &mut score[1..]) {
        Ok(value) => {
            score[0] = value;
            Ok(score.iter().all(|v| v.is_finite()))
        }
        Err(e) if model.is_numerical_error(&e) => Ok(false),
        Err(e) => Err(io::Error::other(e)),
    }
}

impl ScoreWorker {
    /// Chart of the partition's original model, including inactive coordinates.
    pub fn layout(&self) -> &ParameterLayout {
        self.plan.model.layout()
    }

    /// Bind durable session records to the workload, partition and objective.
    /// A different rank count changes packet placement but preserves this ID.
    pub fn target_identity(&self) -> [u8; 32] {
        self.target
    }

    /// Constrained dimension, including coordinates unused by this rank.
    pub fn dimension(&self) -> usize {
        self.scratch.len() - 1
    }

    /// Check agreement across ranks before transmitting variable-size data.
    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    /// Fixed byte count per rank, including idle ranks and padding.
    pub fn packet_bytes(&self) -> usize {
        self.packet
    }

    fn tag(&self, key: &[u8; TAG], rank: usize, payload: &[u8]) -> [u8; TAG] {
        Sha256::new()
            .chain_update(self.identity)
            .chain_update(key)
            .chain_update((rank as u64).to_le_bytes())
            .chain_update(payload)
            .finalize()
            .into()
    }

    /// Evaluate this rank's whole factors. A numerical rejection is encoded in
    /// the packet so the next proposal can proceed. Discard all packets if any
    /// worker returns an error. Reuse the same epoch only for an exact retry.
    /// # Errors
    /// Rejects wrong dimensions, invalid buffers and structural model failures.
    pub fn evaluate(&mut self, epoch: u64, point: &[f64], packet: &mut [u8]) -> io::Result<()> {
        packet.fill(0);
        if point.len() != self.dimension() || packet.len() != self.packet {
            return Err(invalid("wrong point or score packet width"));
        }
        let mut valid = point.iter().all(|x| x.is_finite());
        if valid {
            let slots = packet[HEADER..].chunks_exact_mut(size_of_val(&self.scratch[..]));
            for (model, slot) in self.local.iter().zip(slots) {
                // A numerical rejection must not hide a later fatal failure.
                if evaluate(model, point, &mut self.scratch)? {
                    for (word, value) in slot.chunks_exact_mut(8).zip(&self.scratch) {
                        word.copy_from_slice(&value.to_le_bytes());
                    }
                } else {
                    valid = false;
                }
            }
        }
        if !valid {
            packet[HEADER..].fill(0);
        }
        packet[TAG] = u8::from(valid);
        let tag = self.tag(
            &self.plan.point_key(epoch, point),
            self.rank,
            &packet[TAG..],
        );
        packet[..TAG].copy_from_slice(&tag);
        Ok(())
    }

    /// On rank zero, combine one packet per rank in ascending rank order.
    /// Restore logical unit order before addition, then add global terms once.
    /// Returns `None` on a numerical proposal failure. Only a complete finite
    /// result modifies `gradient`. The inputs must come from trusted workers.
    /// # Errors
    /// Rejects a wrong rank, point, packet, epoch, assignment, workload or
    /// partition, and propagates structural failures of the global factors.
    pub fn reduce(
        &mut self,
        epoch: u64,
        point: &[f64],
        packets: &[u8],
        gradient: &mut [f64],
    ) -> io::Result<Option<f64>> {
        if self.rank != 0
            || point.len() != self.dimension()
            || gradient.len() != point.len()
            || packets.len() != self.packet * self.workers
        {
            return Err(invalid("invalid score reduction rank or dimensions"));
        }
        let key = self.plan.point_key(epoch, point);
        let mut valid = point.iter().all(|x| x.is_finite());
        for (rank, packet) in packets.chunks_exact(self.packet).enumerate() {
            if packet[TAG] > 1 || packet[..TAG] != self.tag(&key, rank, &packet[TAG..]) {
                return Err(invalid("foreign or corrupt rank score"));
            }
            valid &= packet[TAG] == 1;
        }
        if let Some(global) = &self.global
            && point.iter().all(|x| x.is_finite())
        {
            valid &= evaluate(global, point, &mut self.scratch)?;
        }
        if !valid {
            return Ok(None);
        }

        self.reduction.reset();
        let width = size_of_val(&self.scratch[..]);
        for id in 0..self.plan.units() {
            let offset = (id % self.workers) * self.packet + HEADER + (id / self.workers) * width;
            let (words, _) = packets[offset..offset + width].as_chunks::<8>();
            if !self.reduction.push_finite(
                ChainId(id as u64),
                words.iter().copied().map(f64::from_le_bytes),
            )? {
                return Ok(None);
            }
        }
        if self.global.is_some()
            && !self.reduction.push_finite(
                ChainId(self.plan.units() as u64),
                self.scratch.iter().copied(),
            )?
        {
            return Ok(None);
        }
        let sums = self.reduction.result()?;
        gradient.copy_from_slice(&sums[1..]);
        Ok(Some(sums[0]))
    }
}

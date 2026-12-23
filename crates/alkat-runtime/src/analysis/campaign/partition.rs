//! Whole likelihood factors are the smallest available score rules.
//! Predictive units may require several of those factors to stay together.
use super::{Campaign, ChainId, Claim, establish, invalid, read, reduction::OrderedScores};
use alkat_core::model::{
    AnalyticModel, ConstrainedModel, Execution,
    assembly::{Executable, NativeModel, PointwiseLikelihood},
};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, io};

const REQUEST: &str = "conditional-point";
mod worker;
pub use worker::ScoreWorker;

/// An exact partition of a model's declared observations into logical shards.
///
/// The immutable executable owns the model and binding. A worker cannot
/// substitute a separately assembled subset. Priors, potentials and chart
/// Jacobians stay outside the conditional likelihood.
#[must_use]
pub struct LikelihoodPartition {
    model: Executable,
    factors: Vec<Vec<String>>,
    signature: [u8; 32],
}

/// One finite constrained point and evaluation epoch of a checked partition.
/// The same request can be evaluated locally or by file-backed campaign units.
#[must_use]
pub struct ConditionalPoint<'a> {
    partition: &'a LikelihoodPartition,
    point: &'a [f64],
    key: [u8; 32],
}

impl LikelihoodPartition {
    /// Assign every observation ID in a whole-factor [PointwiseLikelihood]
    /// exactly once. Shard position is the global campaign ID. Within each
    /// shard the original factor declaration order is retained.
    ///
    /// Declare jointly normalized terms together in one predictive unit.
    /// Use globally scoped latent IDs in `integrated_out` and `conditioned_on`.
    /// Several units may condition on the same variable. All units integrating
    /// out a shared variable must stay together. The model author remains
    /// responsible for the truth of these declarations and data provenance.
    ///
    /// # Errors
    /// Rejects empty shards, duplicate, foreign or missing observations, split
    /// predictive units, inconsistent latent-variable roles and batch reports.
    /// Batch row values do not supply independent score rules.
    pub fn new(report: &PointwiseLikelihood, shards: &[&[&str]]) -> io::Result<Self> {
        if shards.is_empty() || shards.len() > report.units().len() {
            return Err(invalid("invalid number of likelihood shards"));
        }
        if report.batch_rows().is_some() {
            return Err(invalid("expected a whole-factor likelihood partition"));
        }
        let mut owners = HashMap::new();
        for (id, observations) in shards.iter().enumerate() {
            if observations.is_empty() {
                return Err(invalid("empty likelihood shard"));
            }
            for &name in *observations {
                if owners.insert(name, id).is_some() {
                    return Err(invalid("observation assigned more than once"));
                }
            }
        }

        let model = report.model().executable();
        let mut signature = Sha256::new();
        signature.update(b"alkat-likelihood-partition/1");
        // Debug spelling is deliberately scoped to the same build. Callback
        // captures and data contents must be identified in campaign provenance.
        serde_json::to_writer(
            &mut signature,
            &(
                format!("{:?}", model.layout()),
                format!("{:?}", model.coordinates()),
                format!("{:?}", model.factors()),
                shards.len(),
            ),
        )?;
        let mut factors = vec![Vec::new(); shards.len()];
        let mut dependencies = HashMap::new();
        for unit in report.units() {
            // PointwiseLikelihood guarantees nonempty, disjoint units and
            // exhaustive ownership of the named likelihood factors.
            let mut take = |name: &String| {
                owners
                    .remove(name.as_str())
                    .ok_or_else(|| invalid("missing observation"))
            };
            let (first, rest) = unit
                .observations
                .split_first()
                .ok_or_else(|| invalid("empty predictive unit"))?;
            let id = take(first)?;
            for name in rest {
                if take(name)? != id {
                    return Err(invalid("split joint predictive unit"));
                }
            }
            // None denotes a shared conditional input. Some(id) requires
            // exclusive ownership of the marginalization by that shard.
            for (name, owner) in unit
                .conditioned_on
                .iter()
                .map(|n| (n, None))
                .chain(unit.integrated_out.iter().map(|n| (n, Some(id))))
            {
                if dependencies
                    .insert(name, owner)
                    .is_some_and(|old| old != owner)
                {
                    return Err(invalid("inconsistent or split marginalization"));
                }
            }
            factors[id].extend(unit.factors.iter().cloned());
            serde_json::to_writer(
                &mut signature,
                &(
                    id,
                    &unit.name,
                    &unit.factors,
                    &unit.observations,
                    &unit.conditioned_on,
                    &unit.integrated_out,
                ),
            )?;
        }
        if !owners.is_empty() {
            return Err(invalid("unknown observation in likelihood partition"));
        }
        Ok(Self {
            model: model.clone(),
            factors,
            signature: signature.finalize().into(),
        })
    }

    /// The number of logical units required when opening a [Campaign].
    pub fn units(&self) -> usize {
        self.factors.len()
    }

    fn select(&self, id: usize) -> io::Result<NativeModel> {
        self.model
            .clone()
            .select_likelihood_factors(
                &self.factors[id]
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
            )
            .map(Executable::into_native_model)
            .map_err(io::Error::other)
    }

    /// Bind an evaluation epoch and a constrained parameter vector. Use a
    /// fresh epoch for each new request, retaining it for retries only.
    /// # Errors
    /// Rejects inconsistent dimensions and nonfinite coordinates.
    pub fn at<'a>(&'a self, epoch: u64, point: &'a [f64]) -> io::Result<ConditionalPoint<'a>> {
        if point.len() != self.model.layout().constrained_dimension()
            || !point.iter().all(|v| v.is_finite())
        {
            return Err(invalid("invalid constrained point"));
        }
        Ok(ConditionalPoint {
            partition: self,
            point,
            key: self.point_key(epoch, point),
        })
    }

    fn point_key(&self, epoch: u64, point: &[f64]) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"alkat-conditional-score/3");
        hash.update(self.signature);
        hash.update(epoch.to_le_bytes());
        for v in point {
            hash.update(v.to_le_bytes());
        }
        hash.finalize().into()
    }
}

impl ConditionalPoint<'_> {
    fn record_size(&self, campaign: &Campaign) -> io::Result<usize> {
        if campaign.units != self.partition.units() {
            return Err(invalid("campaign size differs from likelihood partition"));
        }
        let bytes = self.key.len() + size_of::<f64>() + size_of_val(self.point);
        if bytes > campaign.limit {
            return Err(invalid("campaign limit cannot hold the likelihood score"));
        }
        Ok(bytes)
    }

    fn contribution(&self, id: usize) -> io::Result<Vec<f64>> {
        let selection = self.partition.select(id)?;
        let mut score = vec![f64::NAN; self.point.len() + 1];
        score[0] = selection
            .logp_grad(self.point, &mut score[1..])
            .map_err(io::Error::other)?;
        if !score.iter().all(|v| v.is_finite()) {
            return Err(invalid("nonfinite likelihood contribution"));
        }
        Ok(score)
    }

    /// Evaluate the same logical shards in process. Worker count and
    /// completion order do not affect the order of addition. Regrouping
    /// terms can change floating-point results versus the unsplit model.
    /// # Errors
    /// Fails without returning a partial model on a bad evaluation or sum.
    pub fn evaluate(
        &self,
        execution: Execution<'_>,
    ) -> io::Result<impl ConstrainedModel<Error = io::Error> + use<>> {
        let units = self.partition.units();
        let mut reduction = OrderedScores::new(units, self.point.len());
        match execution {
            Execution::Sequential => {
                for id in 0..units {
                    reduction.push(ChainId(id as u64), self.contribution(id)?.into_iter())?;
                }
            }
            Execution::Parallel(pool) => {
                // Keep at most one batch of scores in memory. Indexed Rayon
                // collection preserves logical ID order within each batch.
                let width = pool.current_num_threads();
                let mut batch = Vec::new();
                for start in (0..units).step_by(width) {
                    let end = start.saturating_add(width).min(units);
                    pool.install(|| {
                        (start..end)
                            .into_par_iter()
                            .map(|id| self.contribution(id))
                            .collect_into_vec(&mut batch)
                    });
                    for (id, score) in (start..end).zip(batch.drain(..)) {
                        reduction.push(ChainId(id as u64), score?.into_iter())?;
                    }
                }
            }
        }
        self.finish(reduction)
    }

    fn finish(
        &self,
        reduction: OrderedScores,
    ) -> io::Result<impl ConstrainedModel<Error = io::Error> + use<>> {
        let sums = reduction.finish()?;
        let point = self.point.to_vec();
        Ok(AnalyticModel::new(
            point.len(),
            move |x: &[f64], g: &mut [f64]| {
                if x.len() != point.len()
                    || g.len() != point.len()
                    || x.iter()
                        .zip(&point)
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    return Err(invalid("point does not match the reduced likelihood"));
                }
                g.copy_from_slice(&sums[1..]);
                Ok(sums[0])
            },
        ))
    }
}

impl Claim<'_> {
    /// Evaluate and publish exactly the assigned whole-factor shard.
    /// The first successful evaluation binds the directory to this request.
    /// Use a fresh directory for a new epoch, partition or parameter point.
    /// # Errors
    /// A size mismatch, failed evaluation or nonfinite score leaves the unit
    /// uncommitted. Storage failures are reported as for [Self::complete].
    pub fn complete_likelihood(self, evaluation: &ConditionalPoint<'_>) -> io::Result<()> {
        let size = evaluation.record_size(self.campaign)?;
        let score = evaluation.contribution(self.id.0 as usize)?;
        // Bind the numerical contribution before generic publication, which
        // generates a separate storage checksum for any supplied bytes.
        let mut bytes = Vec::with_capacity(size);
        bytes.extend_from_slice(&evaluation.key);
        for v in score {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let tag = self.campaign.tag(self.id, &[&bytes]);
        bytes[..tag.len()].copy_from_slice(&tag);
        establish(&self.campaign.root, REQUEST, &evaluation.key)?;
        self.complete(&bytes)
    }
}

impl Campaign {
    /// Verify and add a complete conditional likelihood and constrained score
    /// in global ID order. Add the prior with [alkat_core::model::SumModel]
    /// and apply the chart once. The result accepts only the requested point.
    /// # Errors
    /// Rejects missing or malformed work, stale epochs, foreign manifests,
    /// partitions, layouts, IDs or parameter points, and nonfinite sums.
    pub fn conditional_likelihood(
        &self,
        evaluation: &ConditionalPoint<'_>,
    ) -> io::Result<impl ConstrainedModel<Error = io::Error> + use<>> {
        let size = evaluation.record_size(self)?;
        if read(&self.root.join(REQUEST), evaluation.key.len())? != evaluation.key {
            return Err(invalid("foreign conditional likelihood request"));
        }
        let mut reduction = OrderedScores::new(self.units, evaluation.point.len());
        self.visit(|id, bytes| {
            if bytes.len() != size {
                return Err(invalid("incomplete likelihood value or score"));
            }
            let (tag, values) = bytes.split_at(evaluation.key.len());
            if tag != self.tag(id, &[&evaluation.key, values]) {
                return Err(invalid("foreign conditional likelihood contribution"));
            }
            let (words, _) = values.as_chunks::<8>();
            reduction.push(id, words.iter().copied().map(f64::from_le_bytes))
        })?;
        evaluation.finish(reduction)
    }
}

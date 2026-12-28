//! Qualification-only, retained CPU value and VJP search.
//! No scoring, timing, or model state survives in the returned workspace.
use super::*;
use fusion::structural::RowStorage;
pub use fusion::structural::RowWork;
pub use indexed::IndexOrder;

/// Counters for a completed structural call. Only inspect after success.
pub fn row_work(work: &TensorWorkspace) -> Option<RowWork> {
    work.reduction().map(|r| r.work)
}
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

mod features;
mod network;
mod physical;
mod planner;
mod portfolio;
pub use physical::*;
use planner::timed;
pub use planner::*;
pub use portfolio::*;
mod sampling;
pub use sampling::Proposals;
#[cfg(test)]
mod tests;

pub use network::FILE_BYTES;
use network::Network;

/// Raw event channels, also the prefix of S64. Channels for absent
/// kernels stay zero. Decline an unsupported kernel before scoring it.
pub const TERMS: [&str; 27] = [
    "scalar_basic",
    "simd_basic_packets",
    "scalar_elementary",
    "simd_elementary_packets",
    "compensated_sum",
    "compensated_dot",
    "ordered_transpose",
    "law_value_rows",
    "law_score_rows",
    "provider_overwrite_macs",
    "provider_add_macs",
    "provider_calls",
    "contiguous_bytes",
    "contiguous_spans",
    "indexed_bytes",
    "indexed_spans",
    "primal_store_bytes",
    "adjoint_store_bytes",
    "zero_bytes",
    "copy_bytes",
    "replay_advances",
    "dispatches",
    "allocations",
    "pages",
    "l2_excess_bytes",
    "parallel_launches",
    "extra_tasks",
];

const WIDTHS: [usize; 4] = [128, 256, 512, 1024];
const BEAM: usize = 8;
pub const MAX_CHECKS: usize = 4096;

#[derive(Clone, Copy)]
pub struct Target {
    /// Digest of the executable, compiler, target ISA and CPU identity.
    pub build: [u8; 32],
    pub page_bytes: usize,
    pub l2_bytes: usize,
}

/// Full logical choices within one immutable request. Singleton spans finish
/// the map before the next span. A multi-map span fuses its tile traversal.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Recipe {
    Materialized,
    Ordered,
    ForwardTiles,
    Joint(usize),
    Folded,
    Structural,
    Rows(StructuralStorage, RowKernel),
    /// Change one checked native producer without moving its graph edges.
    Indexed {
        node: usize,
        order: IndexOrder,
    },
    Shared(Sharing),
    SharedLoop(Sharing, RowKernel),
    Traversal {
        first: usize,
        last: usize,
        width: usize,
        distributed: bool,
        interchange: bool,
    },
    Maps(Vec<(usize, usize, usize)>),
}

pub struct Stage {
    pub anchor: usize,
    pub phase: &'static str,
    pub algorithm: [usize; 32],
    pub schedule: [usize; 64],
    pub coefficients: [f64; 27],
}

pub struct Decision {
    pub bound: BoundProgram,
    pub workspace: TensorWorkspace,
    pub selected: Recipe,
    pub stages: Vec<Stage>,
    pub costs: BTreeMap<Recipe, f64>,
    pub rejected: BTreeMap<Recipe, &'static str>,
    pub truncated: bool,
    pub deadline: bool,
    pub fallback: Option<&'static str>,
}

impl Recipe {
    fn place(
        &self,
        original: &BoundProgram,
        limit: usize,
    ) -> Result<(BoundProgram, WorkspaceMode), &'static str> {
        match self {
            Self::Traversal {
                first,
                last,
                width,
                distributed,
                interchange,
            } => {
                let mut policy = if *distributed {
                    MapSchedule::distributed(*width)
                } else {
                    MapSchedule::fused(*width)
                };
                if *interchange {
                    policy = policy.interchange(0, 1);
                }
                let bound = original
                    .place_bound_maps(&[(*first, *last, policy)], limit)
                    .map_err(|_| "illegal loop traversal")?;
                Ok((bound, WorkspaceMode::Materialized))
            }
            Self::Maps(spans) if !spans.is_empty() => {
                let choices: Vec<_> = spans
                    .iter()
                    .map(|&(a, b, w)| (a, b, MapSchedule::fused(w)))
                    .collect();
                let bound = original
                    .place_bound_maps(&choices, limit)
                    .map_err(|e| match e {
                        E::MapSchedule { reason, .. } => reason,
                        _ => "invalid map placement",
                    })?;
                Ok((bound, WorkspaceMode::Materialized))
            }
            _ => Ok((original.clone(), self.terminal_mode(original)?)),
        }
    }
    fn terminal_mode(&self, original: &BoundProgram) -> Result<WorkspaceMode, &'static str> {
        let schedule = original.plan.execution.as_deref();
        let mode = match self {
            Self::Ordered => WorkspaceMode::Ordered,
            Self::Materialized => WorkspaceMode::Materialized,
            Self::ForwardTiles if schedule.is_some() => WorkspaceMode::ForwardTiles,
            Self::Folded
                if schedule
                    .and_then(|s| s.joint(fusion::JointTile::Folded))
                    .is_some() =>
            {
                WorkspaceMode::Joint(fusion::JointTile::Folded)
            }
            Self::Shared(policy) => {
                let r = fusion::structural::Reduction::check_shared(&original.plan)
                    .ok_or("unsupported shared reduction")?;
                WorkspaceMode::Structural(r.sharing(*policy).ok_or("shared storage overflow")?)
            }
            Self::Structural => {
                let r = fusion::structural::Reduction::check(&original.plan)
                    .ok_or("unsupported reduction")?;
                WorkspaceMode::Structural(RowStorage::Tile(r.scratch()))
            }
            Self::Joint(width) => {
                let tile = fusion::JointTile::ALL
                    .into_iter()
                    .find(|&tile| {
                        schedule
                            .and_then(|s| s.joint(tile))
                            .is_some_and(|j| j.domain.tile_width() == *width)
                    })
                    .ok_or("unavailable joint placement")?;
                WorkspaceMode::Joint(tile)
            }
            _ => return Err("unavailable placement"),
        };
        Ok(mode)
    }
}

pub fn reference(_bound: &BoundProgram) -> Recipe {
    #[cfg(alkat_l42_joint)]
    if let WorkspaceMode::Joint(tile) = _bound.qualification_mode()
        && let Some(j) = _bound.plan.execution.as_ref().and_then(|s| s.joint(tile))
    {
        return Recipe::Joint(j.domain.tile_width());
    }
    Recipe::Materialized
}

/// Whole-program candidates ordered with the incumbent first.
pub fn terminals(bound: &BoundProgram) -> Vec<Recipe> {
    let mut recipes = vec![reference(bound)];
    if fusion::structural::Reduction::check(&bound.plan).is_some() {
        recipes.push(Recipe::Structural);
    }
    if let Some(schedule) = &bound.plan.execution {
        for r in [Recipe::Materialized, Recipe::Ordered, Recipe::ForwardTiles]
            .into_iter()
            .chain(fusion::JointTile::ALL.into_iter().filter_map(|t| {
                schedule
                    .joint(t)
                    .map(|j| Recipe::Joint(j.domain.tile_width()))
            }))
        {
            if r != recipes[0] {
                recipes.push(r);
            }
        }
        if schedule.joint(fusion::JointTile::Folded).is_some() {
            recipes.push(Recipe::Folded);
        }
    }
    recipes
}

pub fn terminal_workspace(
    bound: &BoundProgram,
    recipe: &Recipe,
    limit: usize,
) -> Result<TensorWorkspace, &'static str> {
    bound
        .check_workspace_limit(limit)
        .map_err(|_| "reference over budget")?;
    if !terminals(bound).contains(recipe) {
        return Err("unavailable terminal recipe");
    }
    if recipe == &reference(bound) {
        return bound
            .workspace_with_limit(limit)
            .map_err(|_| "reference over budget");
    }
    let mode = recipe.terminal_mode(bound)?;
    checked_workspace(bound, mode, limit)
}

/// Construct the direct structural control without loading or scoring weights.
pub fn structural_workspace(
    bound: &BoundProgram,
    limit: usize,
) -> Result<(&'static str, TensorWorkspace), &'static str> {
    bound
        .check_workspace_limit(limit)
        .map_err(|_| "reference over budget")?;
    let reduction =
        fusion::structural::Reduction::check(&bound.plan).ok_or("unsupported reduction")?;
    let mode = WorkspaceMode::Structural(RowStorage::Tile(reduction.scratch()));
    Ok((reduction.label(), checked_workspace(bound, mode, limit)?))
}

/// Save delayed affine or gather residuals through the scalar reduction.
/// This is an explicit comparison with row regeneration. Direct inputs
/// already have a dedicated gradient slot and cannot use this placement.
pub fn retained_structural_workspace(
    bound: &BoundProgram,
    limit: usize,
) -> Result<(&'static str, TensorWorkspace), &'static str> {
    bound
        .check_workspace_limit(limit)
        .map_err(|_| "reference over budget")?;
    let reduction = fusion::structural::Reduction::check(&bound.plan)
        .filter(|r| r.replays_rows())
        .ok_or("no row replay")?;
    let mode = WorkspaceMode::Structural(RowStorage::Retained);
    Ok((reduction.label(), checked_workspace(bound, mode, limit)?))
}

/// Storage used by one checked scalar loss. Direct inputs already have
/// gradient slots available when the scalar seed is delayed.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum StructuralStorage {
    Direct,
    SeedOnly,
    Regenerate,
    Prefix(usize),
    Retain,
}

/// All byte counts include execution metadata. The baseline uses the
/// original tile, if any. Retention replaces that tile with the saved rows.
pub struct StructuralAllocation {
    pub kind: &'static str,
    pub storage: StructuralStorage,
    pub baseline_bytes: usize,
    pub retention_bytes: Option<usize>,
    pub workspace_bytes: usize,
    pub workspace: TensorWorkspace,
}

/// Prefer saving delayed shared rows within both limits. The ordinary
/// workspace must still fit `limit`. The additional allowance applies only
/// to the increase over the original structural placement. No model or
/// dry execution is needed, and only the selected workspace is allocated.
pub fn budgeted_structural_workspace(
    bound: &BoundProgram,
    limit: usize,
    extra_limit: usize,
) -> Result<StructuralAllocation, &'static str> {
    allocate_rows(bound, limit, extra_limit, false)
}

/// Retain as many delayed rows as possible. The suffix tile must remain
/// live until the forward sum is complete. Full retention reuses its space.
pub fn partial_structural_workspace(
    bound: &BoundProgram,
    limit: usize,
    extra_limit: usize,
) -> Result<StructuralAllocation, &'static str> {
    allocate_rows(bound, limit, extra_limit, true)
}

fn allocate_rows(
    bound: &BoundProgram,
    limit: usize,
    extra_limit: usize,
    partial: bool,
) -> Result<StructuralAllocation, &'static str> {
    bound
        .check_workspace_limit(limit)
        .map_err(|_| "reference over budget")?;
    let reduction =
        fusion::structural::Reduction::check(&bound.plan).ok_or("unsupported reduction")?;
    let inputs = vec![true; bound.plan.inputs.len()];
    let active = bound.plan.facts.activity(&inputs);
    let tile = WorkspaceMode::Structural(RowStorage::Tile(reduction.scratch()));
    let saved = WorkspaceMode::Structural(RowStorage::Retained);
    let baseline_bytes = placement_bytes(bound, tile, &active).ok_or("workspace overflow")?;
    if baseline_bytes > limit {
        return Err("workspace over budget");
    }
    let delayed = reduction.replays_rows();
    let retention_bytes = if delayed {
        placement_bytes(bound, saved, &active)
    } else {
        None
    };
    let prefix = extra_limit.min(limit - baseline_bytes) / size_of::<f64>();
    let (storage, mode, workspace_bytes) = match retention_bytes {
        Some(bytes) if bytes <= limit && bytes.saturating_sub(baseline_bytes) <= extra_limit => {
            (StructuralStorage::Retain, saved, bytes)
        }
        _ if delayed && partial && prefix > 0 && prefix < reduction.rows => {
            let mode = WorkspaceMode::Structural(RowStorage::Prefix {
                saved: prefix,
                scratch: reduction.scratch(),
            });
            let bytes = placement_bytes(bound, mode, &active).ok_or("workspace overflow")?;
            (StructuralStorage::Prefix(prefix), mode, bytes)
        }
        _ if delayed => (StructuralStorage::Regenerate, tile, baseline_bytes),
        _ if reduction.seed_only() => (StructuralStorage::SeedOnly, tile, baseline_bytes),
        _ => (StructuralStorage::Direct, tile, baseline_bytes),
    };
    Ok(StructuralAllocation {
        kind: reduction.label(),
        storage,
        baseline_bytes,
        retention_bytes,
        workspace_bytes,
        workspace: bound.workspace_for(&inputs, mode),
    })
}

fn placement_bytes(bound: &BoundProgram, mode: WorkspaceMode, active: &[bool]) -> Option<usize> {
    let (primals, layout) = BoundProgram::placement(&bound.plan, active, mode);
    bound
        .retained_bytes(mode, active, primals, &layout)
        .map(|(_, bytes)| bytes)
}

fn checked_workspace(
    bound: &BoundProgram,
    mode: WorkspaceMode,
    limit: usize,
) -> Result<TensorWorkspace, &'static str> {
    let inputs = vec![true; bound.plan.inputs.len()];
    let active = bound.plan.facts.activity(&inputs);
    if placement_bytes(bound, mode, &active).ok_or("workspace overflow")? > limit {
        return Err("workspace over budget");
    }
    Ok(bound.workspace_for(&inputs, mode))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    /// Compare only the incumbent and a legal ordered structural reduction.
    Pair,
    Beam,
    Greedy,
    Diverse,
    Random,
}
impl Strategy {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "pair" => Some(Self::Pair),
            "beam" => Some(Self::Beam),
            "greedy" => Some(Self::Greedy),
            "diverse" => Some(Self::Diverse),
            "random" => Some(Self::Random),
            _ => None,
        }
    }
}

fn supported(bound: &BoundProgram, demand: QualificationDemand) -> bool {
    demand.contexts == 1 && supported_query(bound, demand)
}

fn supported_query(bound: &BoundProgram, demand: QualificationDemand) -> bool {
    bound.output_shape() == &Shape::scalar() && supported_vjp(bound, demand)
}

fn supported_vjp(bound: &BoundProgram, demand: QualificationDemand) -> bool {
    !(demand.query != QualificationQuery::ValueAndVjp
        || demand.contexts == 0
        || demand.reports != 0
        || demand.evaluations == 0
        || demand.candidate_limit == 0
        || !(0.0..1.0).contains(&demand.minimum_gain)
        || bound
            .plan
            .execution
            .as_ref()
            .is_some_and(|s| !s.requests.is_empty()))
}

fn reference_decision(bound: &BoundProgram, reason: &'static str) -> Decision {
    Decision {
        bound: bound.clone(),
        workspace: bound.workspace(),
        selected: reference(bound),
        stages: vec![],
        costs: BTreeMap::new(),
        rejected: BTreeMap::new(),
        truncated: false,
        deadline: false,
        fallback: Some(reason),
    }
}

/// Matched offline estimates for this exact query, binding and target.
/// Both totals include workspace setup. Search additionally pays planning
/// once, before the first requested evaluation.
#[derive(Clone, Copy)]
pub struct SearchEstimate {
    pub direct: crate::model::ExecutionCost,
    pub searched: crate::model::ExecutionCost,
    pub planning_ns: f64,
}

fn search_admission(
    bound: &BoundProgram,
    d: QualificationDemand,
    evidence: Option<SearchEstimate>,
) -> Result<(), &'static str> {
    if !supported(bound, d) {
        return Err("unsupported request");
    }
    if d.candidate_limit < 2 {
        return Err("reference only");
    }
    let estimate = evidence.ok_or("missing search estimate")?;
    let total = |cost: crate::model::ExecutionCost| {
        cost.total(d.evaluations, d.contexts, d.reports)
            .ok_or("invalid search estimate")
    };
    let direct = total(estimate.direct)?;
    let searched = total(estimate.searched)? + estimate.planning_ns;
    if !searched.is_finite() || estimate.planning_ns <= 0. {
        return Err("invalid search estimate");
    }
    if !crate::model::cost::improves(searched, direct, d.minimum_gain) {
        return Err("planning cost not recovered");
    }
    Ok(())
}

/// Screen an opt-in beam search before reading weights or constructing
/// candidate features. A skip retains the caller's ordinary workspace.
pub fn plan_guarded(
    bound: &BoundProgram,
    demand: QualificationDemand,
    target: Target,
    artifact: &[u8],
    estimate: Option<SearchEstimate>,
) -> Result<Decision, WorkspaceBudgetError> {
    if let Err(reason) = search_admission(bound, demand, estimate) {
        bound.check_workspace_limit(demand.workspace_limit.unwrap_or(usize::MAX))?;
        return Ok(reference_decision(bound, reason));
    }
    plan(bound, demand, target, artifact)
}

struct Search<'a> {
    profile: Option<&'a Profile>,
    base: &'a BoundProgram,
    id: ScheduleIdentity,
    target: Target,
    limit: usize,
    checks: usize,
    until: Option<Instant>,
    deadline: bool,
    strategy: Strategy,
    network: Network,
    anchors: features::Anchors,
    costs: BTreeMap<Recipe, f64>,
    rejected: BTreeMap<Recipe, &'static str>,
    truncated: bool,
}

impl<'a> Search<'a> {
    fn new(
        bound: &'a BoundProgram,
        demand: QualificationDemand,
        target: Target,
        artifact: &[u8],
    ) -> Result<Self, &'static str> {
        Self::profiled(bound, demand, target, artifact, None)
    }
    fn profiled(
        bound: &'a BoundProgram,
        demand: QualificationDemand,
        target: Target,
        artifact: &[u8],
        profile: Option<&'a Profile>,
    ) -> Result<Self, &'static str> {
        let limit = demand.workspace_limit.unwrap_or(usize::MAX);
        if !supported(bound, demand) {
            return Err("unsupported request");
        }
        let Some(network) = timed(profile.map(|p| &p.load), || Network::load(artifact, target))
        else {
            return Err("missing, stale or invalid weights");
        };
        let Ok(id) = timed(profile.map(|p| &p.hash), || bound.schedule_identity()) else {
            return Err("unsupported graph or provider");
        };
        let Some(anchors) = timed(profile.map(|p| &p.features), || {
            features::anchors(bound, &network)
        }) else {
            return Err("unavailable static features");
        };
        Ok(Self {
            base: bound,
            profile,
            id,
            target,
            limit,
            network,
            anchors,
            checks: demand.candidate_limit.min(MAX_CHECKS),
            until: None,
            deadline: false,
            strategy: Strategy::Beam,
            costs: BTreeMap::new(),
            rejected: BTreeMap::new(),
            truncated: false,
        })
    }

    fn place(&self, recipe: &Recipe) -> Result<(BoundProgram, WorkspaceMode), &'static str> {
        let timer = self.profile.map(|p| {
            if matches!(recipe, Recipe::Maps(_)) {
                &p.rebuild
            } else {
                &p.placement
            }
        });
        timed(timer, || recipe.place(self.base, self.limit))
    }
    fn price(&self, recipe: &Recipe) -> Result<(f64, Vec<Stage>), &'static str> {
        let (bound, mode) = self.place(recipe)?;
        self.score(&bound, mode, recipe)
    }

    fn score(
        &self,
        bound: &BoundProgram,
        mode: WorkspaceMode,
        recipe: &Recipe,
    ) -> Result<(f64, Vec<Stage>), &'static str> {
        let mut stages = features::extract(
            bound,
            mode,
            &self.anchors,
            self.target,
            self.limit,
            recipe,
            self.profile,
        )?;
        timed(self.profile.map(|p| &p.ranking), || {
            let mut total = 0.;
            for stage in &mut stages {
                let embedding = &self.anchors[stage.anchor].embedding;
                total += self
                    .network
                    .score(stage, embedding)
                    .ok_or("nonfinite prediction")?;
            }
            total
                .is_finite()
                .then_some((total, stages))
                .ok_or("nonfinite prediction")
        })
    }

    fn check(&mut self, recipe: &Recipe) -> Option<f64> {
        if let Some(&ns) = self.costs.get(recipe) {
            return Some(ns);
        }
        if self.rejected.contains_key(recipe) {
            return None;
        }
        if self.until.is_some_and(|t| Instant::now() >= t) {
            self.deadline = true;
            self.truncated = true;
            return None;
        }
        if self.costs.len() + self.rejected.len() >= self.checks {
            self.truncated = true;
            return None;
        }
        match self.price(recipe) {
            Ok((ns, _)) => {
                self.costs.insert(recipe.clone(), ns);
                Some(ns)
            }
            Err(reason) => {
                self.rejected.insert(recipe.clone(), reason);
                None
            }
        }
    }

    fn expand(&mut self, sample: Option<sampling::Traversal<'_>>) -> Option<Recipe> {
        if self.strategy != Strategy::Diverse {
            return self.pass(sample, Pass::Normal);
        }
        let mut prefixes = Vec::new();
        let limit = self.checks;
        self.checks = limit.min(1024);
        self.pass(None, Pass::Coarse(&mut prefixes));
        if self.deadline || self.truncated && self.checks == limit {
            return None;
        }
        self.checks = limit;
        self.truncated = false;
        self.pass(None, Pass::Refine(&prefixes))
    }

    fn pass(
        &mut self,
        mut sample: Option<sampling::Traversal<'_>>,
        mut pass: Pass<'_>,
    ) -> Option<Recipe> {
        use Recipe::*;
        let mut random = (self.strategy == Strategy::Random).then(|| self.rng());
        // Whole terminal placements are complete alternatives. The remaining
        // frontier is a sequence of materialized map decisions. Its empty
        // prefix means leave every operation in construction order.
        // Preserve the reference first. A two-check budget can then compare
        // the complete structural plan even when no generic tiles exist.
        if fusion::structural::Reduction::check(&self.base.plan).is_some() {
            self.check(&Structural);
        }
        if self.strategy == Strategy::Pair {
            return None;
        }
        let empty = if let Some(s) = &self.base.plan.execution {
            for recipe in [Materialized, ForwardTiles] {
                self.check(&recipe);
            }
            for w in WIDTHS {
                if fusion::JointTile::ALL
                    .iter()
                    .any(|&t| s.joint(t).is_some_and(|j| j.domain.tile_width() == w))
                {
                    self.check(&Joint(w));
                }
            }
            if s.joint(fusion::JointTile::Folded).is_some() {
                self.check(&Folded);
            }
            Ordered
        } else {
            Materialized
        };
        self.check(&empty)?;
        let mut beam = vec![empty];
        let p = &self.base.plan;
        // A span may grow through immutable leaves and aliases. The compiler
        // checks internal reads, storage, admission cuts and reverse placement.
        let mut consumer = None;
        let mut depth = 0;
        for call in p.facts.lowered.calls().rev() {
            let i = call.origin().node;
            if call.elements() == 0
                || p.facts.binding_fixed(i)
                || !matches!(p.nodes[i].op, Op::Binary(_) | Op::Unary(..))
            {
                continue;
            }
            let mut next = Vec::new();
            for parent in &beam {
                next.push((self.costs[parent], parent.clone()));
                let suffix = match parent {
                    Maps(spans) => spans.as_slice(),
                    _ => &[],
                };
                let mut offer = |spans| {
                    let child = Maps(spans);
                    if let Some(cost) = self.check(&child) {
                        next.push((cost, child));
                    }
                };
                if suffix.first().is_some_and(|s| Some(s.0) == consumer) {
                    let mut joined = suffix.to_vec();
                    joined[0].0 = i;
                    offer(joined);
                }
                for w in WIDTHS {
                    let mut separate = vec![(i, i, w)];
                    separate.extend_from_slice(suffix);
                    offer(separate);
                }
                if self.truncated {
                    return None;
                }
            }
            consumer = Some(i);
            next.sort_by(|(x, a), (y, b)| x.total_cmp(y).then_with(|| a.cmp(b)));
            next.dedup_by(|a, b| a.1 == b.1);
            let width = match &mut pass {
                Pass::Coarse(layers) => {
                    let mut keys = BTreeSet::new();
                    next.retain(|(_, r)| keys.len() < BEAM && keys.insert(r.coarse()));
                    layers.push(keys);
                    BEAM
                }
                Pass::Refine(layers) => {
                    if let Some(keys) = layers.get(depth) {
                        next.retain(|(_, r)| keys.contains(&r.coarse()));
                    }
                    32
                }
                Pass::Normal => {
                    if let Some(policy) = &mut sample {
                        policy.order(&mut next);
                    }
                    if let Some(rng) = &mut random {
                        next.shuffle(rng);
                    }
                    if sample.is_some() || self.strategy == Strategy::Greedy {
                        1
                    } else {
                        BEAM
                    }
                }
            };
            depth += 1;
            beam = next.into_iter().take(width).map(|(_, r)| r).collect();
        }
        beam.into_iter().next()
    }

    fn rng(&self) -> StdRng {
        let mut seed = self.id.graph;
        seed[0] ^= 0x5d;
        StdRng::from_seed(seed)
    }
}

// One coarse key represents both widths within a tile class. Include every
// span boundary, so singleton maps cannot evict fused spans by hash collision.
enum Pass<'a> {
    Normal,
    Coarse(&'a mut Vec<BTreeSet<Recipe>>),
    Refine(&'a [BTreeSet<Recipe>]),
}

impl Recipe {
    fn coarse(&self) -> Self {
        match self {
            Self::Maps(spans) => Self::Maps(
                spans
                    .iter()
                    .map(|&(i, j, w)| (i, j, if w <= 256 { 256 } else { 1024 }))
                    .collect(),
            ),
            _ => self.clone(),
        }
    }
}

/// Rank full checked completions. Invalid artifacts and unsupported queries
/// keep the original binding and deterministic workspace. An inadmissible
/// reference workspace fails before allocation.
pub fn plan(
    bound: &BoundProgram,
    demand: QualificationDemand,
    target: Target,
    artifact: &[u8],
) -> Result<Decision, WorkspaceBudgetError> {
    plan_with(bound, demand, target, artifact, Strategy::Beam, None)
}

/// Explicit structural policy. Direct rows and early seeds need no
/// prediction. For a delayed gather or design, retain the incumbent or
/// price the pair if a target and model were supplied. Fixed decisions
/// have no predicted costs and never read weights.
pub fn plan_structural(
    bound: &BoundProgram,
    demand: QualificationDemand,
    on_replay: Option<(Target, &[u8])>,
    until: Option<Instant>,
) -> Result<Decision, WorkspaceBudgetError> {
    let limit = demand.workspace_limit.unwrap_or(usize::MAX);
    bound.check_workspace_limit(limit)?;
    let fallback = |reason| Ok(reference_decision(bound, reason));
    if !supported(bound, demand) || demand.minimum_gain != 0. {
        return fallback("unsupported request");
    }
    if demand.candidate_limit < 2 {
        return fallback("reference only");
    }
    let Some(r) = fusion::structural::Reduction::check(&bound.plan) else {
        return fallback("unsupported reduction");
    };
    let (selected, workspace) = if r.replays_rows() {
        if let Some((target, weights)) = on_replay {
            return plan_with(bound, demand, target, weights, Strategy::Pair, until);
        }
        (reference(bound), bound.workspace())
    } else {
        let mode = WorkspaceMode::Structural(RowStorage::Tile(r.scratch()));
        match checked_workspace(bound, mode, limit) {
            Ok(work) => (Recipe::Structural, work),
            Err(reason) => return fallback(reason),
        }
    };
    if until.is_some_and(|t| Instant::now() >= t) {
        let mut d = reference_decision(bound, "planning deadline");
        d.deadline = true;
        d.truncated = true;
        return Ok(d);
    }
    Ok(Decision {
        bound: bound.clone(),
        workspace,
        selected,
        stages: vec![],
        costs: BTreeMap::new(),
        rejected: BTreeMap::new(),
        truncated: false,
        deadline: false,
        fallback: None,
    })
}

/// Optional wall budget is supplied by the measurement harness only.
pub fn plan_with(
    bound: &BoundProgram,
    demand: QualificationDemand,
    target: Target,
    artifact: &[u8],
    strategy: Strategy,
    until: Option<Instant>,
) -> Result<Decision, WorkspaceBudgetError> {
    plan_profiled(bound, demand, target, artifact, strategy, until, None)
}

pub fn plan_profiled(
    bound: &BoundProgram,
    demand: QualificationDemand,
    target: Target,
    artifact: &[u8],
    strategy: Strategy,
    until: Option<Instant>,
    profile: Option<&Profile>,
) -> Result<Decision, WorkspaceBudgetError> {
    let limit = demand.workspace_limit.unwrap_or(usize::MAX);
    bound.check_workspace_limit(limit)?;
    let baseline = reference(bound);
    let fallback = |reason| reference_decision(bound, reason);
    let mut search = match Search::profiled(bound, demand, target, artifact, profile) {
        Ok(search) => search,
        Err(reason) => return Ok(fallback(reason)),
    };
    search.strategy = strategy;
    search.until = until;
    let abort = |search: Search<'_>, reason| {
        let mut decision = fallback(reason);
        decision.deadline = search.deadline || until.is_some_and(|t| Instant::now() >= t);
        if decision.deadline {
            decision.fallback = Some("planning deadline");
        }
        decision.truncated = search.truncated || decision.deadline;
        decision.costs = search.costs;
        decision.rejected = search.rejected;
        decision
    };
    let Some(reference_ns) = search.check(&baseline) else {
        return Ok(abort(search, "unscorable reference"));
    };
    search.expand(None);
    if search.deadline || until.is_some_and(|t| Instant::now() >= t) {
        return Ok(abort(search, "planning deadline"));
    }
    if search
        .rejected
        .values()
        .any(|&r| r == "nonfinite prediction")
    {
        return Ok(abort(search, "nonfinite prediction"));
    }
    // BTreeMap order is the canonical tie break. Never switch on a tie
    // with the reference, even if an equal alternative is lexically first.
    let selected = if strategy == Strategy::Random && demand.minimum_gain == 0. {
        // Qualification control only. Uniform selection among legal completions
        // reached by the seeded random beam, including the reference.
        let j = search.rng().random_range(0..search.costs.len());
        search
            .costs
            .keys()
            .nth(j)
            .expect("reference candidate")
            .clone()
    } else {
        search
            .costs
            .iter()
            .min_by(|(_, x), (_, y)| x.total_cmp(y))
            .filter(|&(_, &cost)| {
                crate::model::cost::improves(cost, reference_ns, demand.minimum_gain)
            })
            .map_or(baseline.clone(), |(recipe, _)| recipe.clone())
    };
    let Ok((chosen, mode)) = search.place(&selected) else {
        return Ok(abort(search, "placement changed"));
    };
    let Ok((ns, stages)) = search.score(&chosen, mode, &selected) else {
        return Ok(abort(search, "feature check failed"));
    };
    if ns != search.costs[&selected] {
        return Ok(abort(search, "prediction changed"));
    }
    let workspace = timed(profile.map(|p| &p.install), || {
        chosen.workspace_for(&vec![true; chosen.plan.inputs.len()], mode)
    });
    if until.is_some_and(|t| Instant::now() >= t) {
        return Ok(abort(search, "planning deadline"));
    }
    Ok(Decision {
        bound: chosen,
        workspace,
        selected,
        stages,
        costs: search.costs,
        rejected: search.rejected,
        truncated: search.truncated,
        deadline: search.deadline,
        fallback: None,
    })
}

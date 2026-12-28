//! Offline choices for one immutable, ordered, all-active CPU binding.
//! No executor state, borrowed inputs or model prices in a portable record.
use super::*;
use crate::model::{ExecutionCost, cost::improves};
use fusion::structural::Reduction;
use sha2::{Digest, Sha256};

pub use fusion::{row_kernel::RowKernel, structural::Sharing};
use fusion::{
    row_kernel::{Layout, Packed},
    structural::Source,
};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Scope {
    WithIncumbent,
    CompactOnly,
}

#[derive(Clone, Copy)]
pub struct Request {
    pub demand: QualificationDemand,
    pub target: Target,
    /// Additional bytes across the binding, including one immutable pack
    /// and the excess over the fixed tile in each private context.
    pub extra_limit: usize,
    pub scope: Scope,
}

impl Request {
    fn private_limit(self) -> usize {
        self.demand
            .workspace_limit
            .unwrap_or(usize::MAX)
            .min(usize::MAX / self.demand.contexts)
    }

    fn structural_limit(self, baseline: usize, pack: usize) -> Option<usize> {
        let extra = self.extra_limit.checked_sub(pack)? / self.demand.contexts;
        Some(
            self.private_limit()
                .min((usize::MAX - pack) / self.demand.contexts)
                .min(baseline.saturating_add(extra)),
        )
    }

    /// Target includes versions, arithmetic, active set, provider and thread policy.
    /// Contexts are private, single-threaded executions on the same binding.
    pub fn context(self) -> [u8; 32] {
        let d = self.demand;
        let mut h = Sha256::new_with_prefix(b"alkat/portfolio/2/ordered/all-active");
        h.update(self.target.key());
        h.update([
            self.scope as u8,
            d.query as u8,
            u8::from(d.workspace_limit.is_some()),
        ]);
        h.update(d.minimum_gain.to_bits().to_le_bytes());
        for v in [
            self.extra_limit,
            d.workspace_limit.unwrap_or(usize::MAX),
            d.candidate_limit,
            d.evaluations,
            d.contexts,
            d.reports,
        ] {
            h.update((v as u64).to_le_bytes());
        }
        h.finalize().into()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Alternative {
    pub recipe: Recipe,
    pub workspace_bytes: usize,
    /// Shared immutable bytes, charged once in addition to private scratch.
    pub packing_bytes: usize,
}

impl Alternative {
    /// Resident bytes for this choice on one binding across private contexts.
    pub fn total_bytes(&self, contexts: usize) -> Option<usize> {
        if contexts == 0 {
            return None;
        }
        self.workspace_bytes
            .checked_mul(contexts)?
            .checked_add(self.packing_bytes)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ticket {
    pub context: [u8; 32],
    pub identity: ScheduleIdentity,
    pub choice: Alternative,
}

pub struct Installation {
    pub bound: BoundProgram,
    pub workspace: TensorWorkspace,
    pub choice: Alternative,
    pub reason: &'static str,
}

enum Cached {
    Design(Layout, Arc<Packed>),
    Indexed(Arc<indexed::Traversal>),
}

pub struct Portfolio<'a> {
    pub(super) bound: &'a BoundProgram,
    pub(super) request: Request,
    choices: Vec<Alternative>,
    direct: usize,
    baseline: usize,
    // Keep only the selected layout warm. Switching layouts releases the
    // old cache entry. Already installed workspaces own their own Arc.
    packed: Mutex<Option<Cached>>,
}

// Count the actual buffer capacities independently of placement_bytes.
// Only the built-in CSR block has independently countable private scratch.
pub fn installed_bytes(w: &TensorWorkspace) -> Option<usize> {
    if w.regions.iter().any(Option::is_some) {
        return None;
    }
    fn capacity<T>(v: &Vec<T>) -> usize {
        v.capacity() * size_of::<T>()
    }
    let mut bytes = size_of_val(w)
        + capacity(&w.values)
        + capacity(&w.adjoints)
        + capacity(&w.gradient)
        + capacity(&w.differential)
        + capacity(&w.adjoint_ranges)
        + capacity(&w.data)
        + capacity(&w.regions)
        + capacity(&w.blocks);
    for block in w.blocks.iter().flatten() {
        bytes = bytes.checked_add(block.csr_bytes()?)?;
    }
    if let Some(plan) = w.adjoint_plan.as_deref() {
        bytes += size_of_val(plan)
            + size_of_val(&*plan.starts)
            + size_of_val(&*plan.groups)
            + plan.seed.as_deref().map_or(0, size_of_val);
    }
    if let Some(s) = w.specialized.as_deref() {
        bytes += size_of_val(s) + w.reduction().map_or(0, Reduction::sharing_bytes);
    }
    Some(bytes)
}

fn row_mode(r: &Reduction, storage: StructuralStorage) -> Result<WorkspaceMode, &'static str> {
    use StructuralStorage::*;
    let scratch = r.scratch();
    let mode = match storage {
        Direct if !r.replays_rows() && !r.seed_only() => RowStorage::Tile(scratch),
        SeedOnly if r.seed_only() => RowStorage::Tile(scratch),
        Regenerate if r.replays_rows() => RowStorage::Tile(scratch),
        Retain if r.replays_rows() => RowStorage::Retained,
        Prefix(saved) if r.replays_rows() && saved > 0 && saved < r.rows - usize::from(scratch) => {
            RowStorage::Prefix { saved, scratch }
        }
        _ => return Err("invalid structural storage"),
    };
    if r.readers() > 1 {
        let (saved, scratch) = match mode {
            RowStorage::Tile(width) => (0, width),
            RowStorage::Prefix { saved, scratch } => (saved, scratch),
            RowStorage::Retained => (r.rows, 0),
            _ => return Err("invalid delayed storage"),
        };
        return Ok(WorkspaceMode::Structural(RowStorage::Delayed {
            saved,
            scratch,
        }));
    }
    Ok(WorkspaceMode::Structural(mode))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LoopSpace {
    Expanded,
    Grid,
    Cache,
}

// Leave half the target L2 for other live data and cache conflicts.
// The remaining half holds beta, its gradient, one design tile, the
// scores and one offset per reader. Round down to a complete panel.
fn cache_rows(target: Target, columns: usize, readers: usize) -> Option<u8> {
    let words = target.l2_bytes / (2 * size_of::<f64>());
    let per_row = columns.checked_add(readers)?.checked_add(1)?;
    let available = words.checked_sub(columns.checked_mul(2)?)? / per_row;
    let rows = available.min(usize::from(fusion::structural::ROWS)) / 8 * 8;
    (rows > 0).then_some(rows as u8)
}

impl<'a> Portfolio<'a> {
    /// Discover once. The additional allowance constrains structural
    /// storage relative to the original tile, never the ordinary guard.
    pub fn discover(bound: &'a BoundProgram, request: Request) -> Result<Self, &'static str> {
        if request.demand.contexts != 1 {
            return Err("unsupported request");
        }
        Self::base(bound, request)
    }

    fn validate(bound: &BoundProgram, request: Request) -> Result<usize, &'static str> {
        if !supported_vjp(bound, request.demand)
            || request.target.build == [0; 32]
            || request.target.page_bytes < 8
            || !request.target.page_bytes.is_power_of_two()
            || request.target.l2_bytes == 0
        {
            return Err("unsupported request");
        }
        let limit = request.private_limit();
        bound
            .check_workspace_limit(limit)
            .map_err(|_| "reference over budget")?;
        Ok(limit)
    }

    fn base(bound: &'a BoundProgram, request: Request) -> Result<Self, &'static str> {
        use StructuralStorage::*;
        let d = request.demand;
        if bound.output_shape() != &Shape::scalar() {
            return Err("unsupported request");
        }
        let limit = Self::validate(bound, request)?;
        let Some(mut r) = Reduction::check_rows(&bound.plan) else {
            return Self::other(bound, request);
        };
        let active = bound
            .plan
            .facts
            .activity(&vec![true; bound.plan.inputs.len()]);
        let bytes = |mode| placement_bytes(bound, mode, &active).ok_or("workspace overflow");
        let tile = if r.seed_only() {
            SeedOnly
        } else if r.replays_rows() {
            Regenerate
        } else {
            Direct
        };
        let baseline = bytes(row_mode(&r, tile)?)?;
        let slots = (request.extra_limit / d.contexts).min(limit.saturating_sub(baseline))
            / size_of::<f64>();
        let mut choices = Vec::new();
        if request.scope == Scope::WithIncumbent {
            let recipe = reference(bound);
            let workspace_bytes = bytes(recipe.terminal_mode(bound)?)?;
            if workspace_bytes <= limit {
                choices.push(Alternative {
                    recipe,
                    workspace_bytes,
                    packing_bytes: 0,
                });
            }
        }
        let mut direct = 0;
        if baseline <= limit && choices.len() < d.candidate_limit {
            direct = choices.len();
            choices.push(Alternative {
                packing_bytes: 0,
                recipe: Recipe::Rows(tile, RowKernel::Fixed),
                workspace_bytes: baseline,
            });
            if r.replays_rows() && choices.len() < d.candidate_limit {
                let storage = if slots >= r.rows - usize::from(r.scratch()) {
                    Some(Retain)
                } else if slots > 0 {
                    Some(Prefix(slots))
                } else {
                    None
                };
                if let Some(storage) = storage {
                    direct = choices.len();
                    choices.push(Alternative {
                        packing_bytes: 0,
                        recipe: Recipe::Rows(storage, RowKernel::Fixed),
                        workspace_bytes: bytes(row_mode(&r, storage)?)?,
                    });
                }
            }
        }
        // A single saved tile is also useful to compare with the largest
        // permitted prefix. Keep the existing direct selection and tie order.
        if r.readers() > 1 && choices.len() < d.candidate_limit {
            let count = usize::from(r.kernel.tile_rows());
            if count < r.rows - usize::from(r.scratch()) && count < slots {
                let storage = Prefix(count);
                choices.push(Alternative {
                    packing_bytes: 0,
                    recipe: Recipe::Rows(storage, RowKernel::Fixed),
                    workspace_bytes: bytes(row_mode(&r, storage)?)?,
                });
            }
        }
        if let Source::Design { columns: k, .. } = r.source
            && baseline <= limit
        {
            use RowKernel::*;
            for kernel in [Tile64, Dots1, Dots8, Panel4, Narrow, Packed] {
                if choices.len() >= d.candidate_limit {
                    break;
                }
                if !kernel.admits(k)
                    || (kernel == Tile64 && r.rows <= 64)
                    || (kernel == Packed && r.rows < 4)
                {
                    continue;
                }
                let packing_bytes = kernel
                    .packing_bytes(r.rows, k)
                    .ok_or("packed design overflow")?;
                r.kernel = kernel;
                let workspace_bytes = bytes(row_mode(&r, tile)?)?;
                if request
                    .structural_limit(baseline, packing_bytes)
                    .is_none_or(|cap| workspace_bytes > cap)
                {
                    continue;
                }
                choices.push(Alternative {
                    recipe: Recipe::Rows(tile, kernel),
                    workspace_bytes,
                    packing_bytes,
                });
            }
        }
        if choices.is_empty() {
            return Err("workspace over budget");
        }
        Ok(Self {
            bound,
            request,
            choices,
            direct,
            baseline,
            packed: Mutex::new(None),
        })
    }
    pub fn alternatives(&self) -> &[Alternative] {
        &self.choices
    }

    /// Opt-in development space. Preserve the ordinary candidates, order and
    /// direct choice. Explore joint loop, placement and retention decisions.
    pub fn expanded(bound: &'a BoundProgram, request: Request) -> Result<Self, &'static str> {
        Self::with_loops(bound, request, LoopSpace::Expanded)
    }

    /// Frozen single-context grid for the version 2 development corpus.
    pub fn grid(bound: &'a BoundProgram, request: Request) -> Result<Self, &'static str> {
        Self::with_loops(bound, request, LoopSpace::Grid)
    }

    /// Append cache-sized physical alternatives to the grid. A single
    /// installation creates one private context. Install the same choice
    /// again on this portfolio to reuse the immutable packed design.
    /// With the ordinary incumbent, one active gather or fixed-pattern
    /// CSR site can also be scheduled in a native scalar or vector VJP.
    pub fn lattice(bound: &'a BoundProgram, request: Request) -> Result<Self, &'static str> {
        if request.scope == Scope::WithIncumbent
            && let Some((node, pattern)) = indexed::Pattern::site(bound)
        {
            return Self::indexed(bound, request, node, pattern);
        }
        Self::with_loops(bound, request, LoopSpace::Cache)
    }

    fn indexed(
        bound: &'a BoundProgram,
        request: Request,
        node: usize,
        pattern: indexed::Pattern<'_>,
    ) -> Result<Self, &'static str> {
        let limit = Self::validate(bound, request)?;
        let p = &bound.plan;
        let active = p.facts.activity(&vec![true; p.inputs.len()]);
        let private = placement_bytes(bound, WorkspaceMode::Materialized, &active)
            .ok_or("workspace overflow")?;
        if private > limit {
            return Err("reference over budget");
        }
        // Keep any already legal compact and general map choices. The
        // materialized control above stands alone for graphs outside
        // the scalar portfolio, including vector outputs and native CSR.
        let mut plan = if matches!(pattern, indexed::Pattern::Gather(..))
            && let Ok(existing) = Self::base(bound, request)
        {
            existing
        } else {
            Self {
                bound,
                request,
                baseline: private,
                direct: 0,
                packed: Mutex::new(None),
                choices: vec![Alternative {
                    recipe: Recipe::Materialized,
                    workspace_bytes: private,
                    packing_bytes: 0,
                }],
            }
        };
        let workspace_bytes = private
            .checked_add(size_of::<Specialized>())
            .ok_or("workspace overflow")?;
        if pattern.rows() == 0 {
            return Ok(plan);
        }
        for order in [IndexOrder::Grouped, IndexOrder::Segmented, IndexOrder::Both] {
            if plan.choices.len() >= request.demand.candidate_limit {
                break;
            }
            let Some(packing_bytes) = pattern.bytes(order) else {
                continue;
            };
            if request
                .structural_limit(plan.baseline, packing_bytes)
                .is_some_and(|cap| workspace_bytes <= cap)
            {
                plan.choices.push(Alternative {
                    recipe: Recipe::Indexed { node, order },
                    workspace_bytes,
                    packing_bytes,
                });
            }
        }
        Ok(plan)
    }

    fn with_loops(
        bound: &'a BoundProgram,
        request: Request,
        space: LoopSpace,
    ) -> Result<Self, &'static str> {
        use RowKernel::*;
        use StructuralStorage::*;
        let mut plan = if space == LoopSpace::Cache {
            Self::base(bound, request)?
        } else {
            Self::discover(bound, request)?
        };
        let Some(mut r) =
            Reduction::check_rows(&bound.plan).or_else(|| Reduction::check_shared(&bound.plan))
        else {
            return Ok(plan);
        };
        let Source::Design { columns: k, .. } = r.source else {
            return Ok(plan);
        };
        let active = bound
            .plan
            .facts
            .activity(&vec![true; bound.plan.inputs.len()]);
        let shared = r.sharing(Sharing::Common).is_some();
        let baseline = plan.baseline;
        let mut add = |recipe: Recipe, mode, packing_bytes: usize| -> Result<(), &'static str> {
            if plan.choices.len() >= request.demand.candidate_limit
                || plan.choices.iter().any(|c| c.recipe == recipe)
            {
                return Ok(());
            }
            let workspace_bytes =
                placement_bytes(bound, mode, &active).ok_or("workspace overflow")?;
            if request
                .structural_limit(baseline, packing_bytes)
                .is_some_and(|cap| workspace_bytes <= cap)
            {
                plan.choices.push(Alternative {
                    recipe,
                    workspace_bytes,
                    packing_bytes,
                });
            }
            Ok(())
        };
        let ordinary = [Blocked, Dots1, Dots8, Narrow, Tile64, Panel4, Packed];
        // A shorter domain cannot distinguish two tiles above its extent.
        // Reserve the panel grid for matrices wide enough to exercise it.
        let wide = k >= 7 && r.rows > usize::from(fusion::structural::ROWS);
        let grid = (0..if space != LoopSpace::Expanded && wide {
            60
        } else {
            0
        })
            .map(Grid)
            .filter(|kernel| {
                ![Fixed, Blocked, Dots1, Dots8, Tile64, Panel4]
                    .iter()
                    .any(|old| old.shape() == kernel.shape())
            });
        let cache = cache_rows(request.target, k, r.readers())
            .filter(|_| space == LoopSpace::Cache && wide)
            .into_iter()
            .flat_map(|tile| {
                [
                    CacheRows(tile),
                    CachePredict(tile),
                    CacheTranspose(tile),
                    CacheBoth(tile),
                ]
            })
            .filter(|k| !matches!(k, CacheRows(tile) if RowKernel::GRID_TILES.contains(tile)));
        for kernel in ordinary.into_iter().chain(grid).chain(cache) {
            if !kernel.admits(k)
                || (kernel == Tile64 && r.rows <= 64)
                || (kernel == Panel4 && k < 4)
                || (kernel == Packed && r.rows < 4)
                || (kernel == Blocked && r.rows <= 32 && k < 4)
            {
                continue;
            }
            r.kernel = kernel;
            let pack = kernel.packing_bytes(r.rows, k).ok_or("packing overflow")?;
            let Some(cap) = request.structural_limit(baseline, pack) else {
                continue;
            };
            if shared {
                for policy in [
                    Sharing::Common,
                    Sharing::Tile,
                    Sharing::Region,
                    Sharing::Separate,
                ] {
                    if policy == Sharing::Region
                        && (kernel == Tile64
                            || matches!(
                                kernel,
                                CacheRows(_) | CachePredict(_) | CacheTranspose(_) | CacheBoth(_)
                            )
                            || r.rows <= usize::from(kernel.tile_rows())
                            || matches!(kernel, Grid(_))
                                && (kernel.tile_rows() != 128 || kernel.shape() == (128, 8, 4)))
                    {
                        continue;
                    }
                    let storage = r.sharing(policy).ok_or("shared storage overflow")?;
                    add(
                        Recipe::SharedLoop(policy, kernel),
                        WorkspaceMode::Structural(storage),
                        pack,
                    )?;
                }
                continue;
            }
            let tile = if r.seed_only() {
                SeedOnly
            } else if r.replays_rows() {
                Regenerate
            } else {
                Direct
            };
            add(Recipe::Rows(tile, kernel), row_mode(&r, tile)?, pack)?;
            if !r.replays_rows() {
                continue;
            }
            // The live suffix tile coexists with the saved prefix. Start
            // suffix replay on a panel boundary in both directions.
            let private =
                placement_bytes(bound, row_mode(&r, tile)?, &active).ok_or("workspace overflow")?;
            let slots = cap.saturating_sub(private) / size_of::<f64>();
            let needed = r.rows - usize::from(r.scratch());
            if slots >= needed {
                add(Recipe::Rows(Retain, kernel), row_mode(&r, Retain)?, pack)?;
            } else {
                let width = kernel.layout().map_or(1, Layout::rows);
                let saved = slots / width * width;
                if saved > 0 {
                    add(
                        Recipe::Rows(Prefix(saved), kernel),
                        row_mode(&r, Prefix(saved))?,
                        pack,
                    )?;
                }
            }
        }
        Ok(plan)
    }
    pub fn direct(&self) -> &Alternative {
        &self.choices[self.direct]
    }
    pub fn baseline_bytes(&self) -> usize {
        self.baseline
    }
    pub fn ticket(&self, choice: &Alternative) -> Result<Ticket, &'static str> {
        if !self.choices.contains(choice) {
            return Err("unknown placement");
        }
        Ok(Ticket {
            context: self.request.context(),
            identity: self
                .bound
                .portfolio_identity()
                .map_err(|_| "unsupported identity")?,
            choice: choice.clone(),
        })
    }
    pub fn replay(&self, ticket: &Ticket) -> Result<Installation, &'static str> {
        if ticket.context != self.request.context() {
            return Err("stale policy context");
        }
        if self.bound.portfolio_identity().as_ref().ok() != Some(&ticket.identity) {
            return Err("stale binding");
        }
        self.install(&ticket.choice, "checked replay")
    }
    /// Compare complete matched totals. Unknown direct cost or a tie keeps
    /// the fixed rule. No extrapolation from a differently shaped schedule.
    pub fn select(
        &self,
        mut cost: impl FnMut(&Alternative) -> Option<ExecutionCost>,
    ) -> Result<Installation, &'static str> {
        let d = self.request.demand;
        let mut total =
            |choice: &Alternative| cost(choice)?.total(d.evaluations, d.contexts, d.reports);
        let direct = self.direct();
        let Some(reference) = total(direct) else {
            return self.install(direct, "missing direct estimate");
        };
        let best = self
            .choices
            .iter()
            .filter(|c| *c != direct)
            .filter_map(|c| Some((c, total(c)?)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((c, t)) = best
            && improves(t, reference, d.minimum_gain)
        {
            self.install(c, "lower estimated total")
        } else {
            self.install(direct, "fixed storage rule")
        }
    }
    pub fn install(
        &self,
        choice: &Alternative,
        reason: &'static str,
    ) -> Result<Installation, &'static str> {
        if !self.choices.contains(choice) {
            return Err("unavailable placement");
        }
        let limit = self.request.private_limit();
        if matches!(
            choice.recipe,
            Recipe::Rows(..) | Recipe::SharedLoop(..) | Recipe::Shared(..) | Recipe::Indexed { .. }
        ) && self
            .request
            .structural_limit(self.baseline, choice.packing_bytes)
            .is_none_or(|cap| choice.workspace_bytes > cap)
        {
            return Err("extra storage over budget");
        }
        let mut rebound = None;
        let bound = self.bound;
        let mode = match choice.recipe {
            Recipe::Indexed { .. } => WorkspaceMode::Materialized,
            Recipe::Traversal { .. } => {
                let (p, mode) = choice.recipe.place(bound, limit)?;
                rebound = Some(p);
                mode
            }
            Recipe::SharedLoop(policy, kernel) => {
                let mut r = Reduction::check_shared(&bound.plan).ok_or("changed sharing")?;
                r.kernel = kernel;
                WorkspaceMode::Structural(r.sharing(policy).ok_or("shared storage overflow")?)
            }
            Recipe::Rows(storage, kernel) => {
                let mut r = Reduction::check_rows(&bound.plan).ok_or("changed reduction")?;
                r.kernel = kernel;
                row_mode(&r, storage)?
            }
            _ => choice.recipe.terminal_mode(bound)?,
        };
        let bound = rebound.as_ref().unwrap_or(bound);
        let mut workspace = checked_workspace(bound, mode, limit)?;
        if let Recipe::Indexed { node, order } = choice.recipe {
            let mut cache = self.packed.lock().map_err(|_| "packing failed")?;
            let traversal = if let Some(Cached::Indexed(plan)) = cache.as_ref()
                && plan.node == node
                && plan.order == order
            {
                plan.clone()
            } else {
                let (_, pattern) = indexed::Pattern::site(bound)
                    .filter(|(i, _)| *i == node)
                    .ok_or("changed index pattern")?;
                *cache = None;
                let plan = pattern.prepare(node, order)?;
                *cache = Some(Cached::Indexed(plan.clone()));
                plan
            };
            workspace.specialized = Some(Box::new(Specialized::Indexed(traversal)));
        }
        if let Recipe::Rows(_, kernel) | Recipe::SharedLoop(_, kernel) = choice.recipe {
            let r = workspace.reduction_mut().ok_or("missing reduction")?;
            r.kernel = kernel;
            if let Some(layout) = kernel.layout() {
                let Source::Design { matrix, columns } = r.source else {
                    return Err("missing design");
                };
                let mut cache = self.packed.lock().map_err(|_| "packing failed")?;
                let pack = if let Some(Cached::Design(key, pack)) = cache.as_ref()
                    && *key == layout
                {
                    pack.clone()
                } else {
                    *cache = None;
                    let data = Packed::new(bound, matrix, columns, layout)
                        .ok_or("cannot allocate aligned design")?;
                    let pack = Arc::new(data);
                    *cache = Some(Cached::Design(layout, pack.clone()));
                    pack
                };
                r.packed = Some(pack);
            }
        }
        if installed_bytes(&workspace) != Some(choice.workspace_bytes) {
            return Err("installed workspace mismatch");
        }
        Ok(Installation {
            bound: bound.clone(),
            workspace,
            choice: choice.clone(),
            reason,
        })
    }
}

impl<'a> Portfolio<'a> {
    fn other(bound: &'a BoundProgram, request: Request) -> Result<Self, &'static str> {
        let p = &bound.plan;
        if p.facts.plan_views || p.facts.lowered.calls().any(|op| !op.linear_builtin()) {
            return Err("unsupported operation");
        }
        let limit = request.private_limit();
        let active = p.facts.activity(&vec![true; p.inputs.len()]);
        let mut choices = Vec::new();
        let incumbent = reference(bound);
        let mut baseline = placement_bytes(bound, incumbent.terminal_mode(bound)?, &active)
            .ok_or("workspace overflow")?;
        if request.scope == Scope::WithIncumbent && baseline <= limit {
            choices.push(Alternative {
                recipe: incumbent,
                workspace_bytes: baseline,
                packing_bytes: 0,
            });
        }
        let mut direct = 0;
        if let Some(r) = Reduction::check_shared(p) {
            for policy in [
                Sharing::Common,
                Sharing::Separate,
                Sharing::Tile,
                Sharing::Region,
            ] {
                if choices.len() >= request.demand.candidate_limit {
                    break;
                }
                let mode =
                    WorkspaceMode::Structural(r.sharing(policy).ok_or("shared storage overflow")?);
                let workspace_bytes =
                    placement_bytes(bound, mode, &active).ok_or("workspace overflow")?;
                if policy == Sharing::Common {
                    if workspace_bytes > limit {
                        break;
                    }
                    baseline = workspace_bytes;
                    direct = choices.len();
                }
                if request
                    .structural_limit(baseline, 0)
                    .is_some_and(|cap| workspace_bytes <= cap)
                {
                    choices.push(Alternative {
                        recipe: Recipe::Shared(policy),
                        workspace_bytes,
                        packing_bytes: 0,
                    });
                }
            }
        } else if request.scope == Scope::WithIncumbent {
            // A single complete pointwise span. The existing loop checker
            // proves domain, versions, admission cuts and reverse legality.
            let Op::Sum(v) = p.nodes[p.output.node].op else {
                return Err("unsupported reduction");
            };
            let first = p
                .facts
                .lowered
                .calls()
                .map(|c| c.origin().node)
                .find(|&i| matches!(p.nodes[i].op, Op::Unary(..) | Op::Binary(_)))
                .ok_or("no map span")?;
            for (distributed, interchange) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                if choices.len() >= request.demand.candidate_limit {
                    break;
                }
                let recipe = Recipe::Traversal {
                    first,
                    last: v.node,
                    width: 128,
                    distributed,
                    interchange,
                };
                let Ok((placed, mode)) = recipe.place(bound, limit) else {
                    continue;
                };
                let workspace_bytes =
                    placement_bytes(&placed, mode, &active).ok_or("workspace overflow")?;
                if workspace_bytes <= limit {
                    choices.push(Alternative {
                        recipe,
                        workspace_bytes,
                        packing_bytes: 0,
                    });
                }
            }
        }
        if choices.is_empty() {
            return Err("no legal placement");
        }
        Ok(Self {
            bound,
            request,
            choices,
            direct,
            baseline,
            packed: Mutex::new(None),
        })
    }
}

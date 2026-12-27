//! Offline choices for one immutable, ordered, all-active CPU binding.
//! No executor state, borrowed inputs or model prices in a portable record.
use super::*;
use crate::model::{ExecutionCost, cost::improves};
use fusion::structural::Reduction;
use sha2::{Digest, Sha256};

use fusion::{row_kernel::Packed, structural::Source};
pub use fusion::{row_kernel::RowKernel, structural::Sharing};
use std::cell::OnceCell;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Scope {
    WithIncumbent,
    CompactOnly,
}

#[derive(Clone, Copy)]
pub struct Request {
    pub demand: QualificationDemand,
    pub target: Target,
    pub extra_limit: usize,
    pub scope: Scope,
}

impl Request {
    /// Target includes versions, arithmetic, active set, provider and thread policy.
    /// Only a single context without reports passes discovery.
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

pub struct Portfolio<'a> {
    pub(super) bound: &'a BoundProgram,
    pub(super) request: Request,
    choices: Vec<Alternative>,
    direct: usize,
    baseline: usize,
    packed: OnceCell<Arc<Packed>>,
}

// Count the actual buffer capacities independently of placement_bytes.
// Nested regions, opaque blocks and registration state have no portable recipe.
pub fn installed_bytes(w: &TensorWorkspace) -> Option<usize> {
    if !w.blocks.is_empty() || w.regions.iter().any(Option::is_some) {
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
        + capacity(&w.regions);
    if let Some(plan) = w.adjoint_plan.as_deref() {
        bytes += size_of_val(plan)
            + size_of_val(&*plan.starts)
            + size_of_val(&*plan.groups)
            + plan.seed.as_deref().map_or(0, size_of_val);
    }
    if let Some(r) = w.structural.as_deref() {
        bytes += size_of_val(r) + r.sharing_bytes();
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

impl<'a> Portfolio<'a> {
    /// Discover once. The additional allowance constrains structural
    /// storage relative to the original tile, never the ordinary guard.
    pub fn discover(bound: &'a BoundProgram, request: Request) -> Result<Self, &'static str> {
        use StructuralStorage::*;
        let d = request.demand;
        if !supported(bound, d)
            || request.target.build == [0; 32]
            || request.target.page_bytes < 8
            || !request.target.page_bytes.is_power_of_two()
            || request.target.l2_bytes == 0
        {
            return Err("unsupported request");
        }
        let limit = d.workspace_limit.unwrap_or(usize::MAX);
        bound
            .check_workspace_limit(limit)
            .map_err(|_| "reference over budget")?;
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
                let slots = request.extra_limit.min(limit - baseline) / size_of::<f64>();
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
            if count < r.rows - usize::from(r.scratch())
                && count
                    < request.extra_limit.min(limit.saturating_sub(baseline)) / size_of::<f64>()
            {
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
                let packing_bytes = if kernel == Packed {
                    fusion::row_kernel::Packed::bytes(r.rows, k).ok_or("packed design overflow")?
                } else {
                    0
                };
                if packing_bytes > request.extra_limit {
                    continue;
                }
                r.kernel = kernel;
                let workspace_bytes = bytes(row_mode(&r, tile)?)?;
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
            packed: OnceCell::new(),
        })
    }
    pub fn alternatives(&self) -> &[Alternative] {
        &self.choices
    }

    /// Opt-in development space. Preserve the ordinary candidates, order and
    /// direct choice. Explore joint loop, placement and retention decisions.
    pub fn expanded(bound: &'a BoundProgram, request: Request) -> Result<Self, &'static str> {
        Self::with_loops(bound, request, false)
    }

    /// Joint loop exploration for measured training. The original options
    /// retain their order and the direct policy remains the fallback.
    pub fn lattice(bound: &'a BoundProgram, request: Request) -> Result<Self, &'static str> {
        Self::with_loops(bound, request, true)
    }

    fn with_loops(
        bound: &'a BoundProgram,
        request: Request,
        lattice: bool,
    ) -> Result<Self, &'static str> {
        use RowKernel::*;
        use StructuralStorage::*;
        let mut plan = Self::discover(bound, request)?;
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
        let limit = request.demand.workspace_limit.unwrap_or(usize::MAX);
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
            if workspace_bytes <= limit
                && workspace_bytes
                    .saturating_sub(plan.baseline)
                    .checked_add(packing_bytes)
                    .is_some_and(|b| b <= request.extra_limit)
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
        let grid = (0..if lattice && k >= 7 && r.rows > 128 {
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
        for kernel in ordinary.into_iter().chain(grid) {
            if !kernel.admits(k)
                || (kernel == Tile64 && r.rows <= 64)
                || (kernel == Panel4 && k < 4)
                || (kernel == Packed && r.rows < 4)
                || (kernel == Blocked && r.rows <= 32 && k < 4)
            {
                continue;
            }
            r.kernel = kernel;
            let pack = if kernel == Packed {
                fusion::row_kernel::Packed::bytes(r.rows, k).ok_or("packing overflow")?
            } else {
                0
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
            // Tile and live prefix coexist. Packed predictions must start
            // at a complete four-row block even on the replayed suffix.
            let private =
                placement_bytes(bound, row_mode(&r, tile)?, &active).ok_or("workspace overflow")?;
            let slots = baseline
                .saturating_add(request.extra_limit.saturating_sub(pack))
                .min(limit)
                .saturating_sub(private)
                / size_of::<f64>();
            let needed = r.rows - usize::from(r.scratch());
            if slots >= needed {
                add(Recipe::Rows(Retain, kernel), row_mode(&r, Retain)?, pack)?;
            } else {
                let saved = if kernel == Packed {
                    slots / 4 * 4
                } else {
                    slots
                };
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
                .schedule_identity()
                .map_err(|_| "unsupported identity")?,
            choice: choice.clone(),
        })
    }
    pub fn replay(&self, ticket: &Ticket) -> Result<Installation, &'static str> {
        if ticket.context != self.request.context() {
            return Err("stale policy context");
        }
        self.bound
            .check_recipe_identity(&ticket.identity)
            .map_err(|_| "stale binding")?;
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
        let limit = self.request.demand.workspace_limit.unwrap_or(usize::MAX);
        let mut rebound = None;
        let bound = self.bound;
        let mode = match choice.recipe {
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
                if choice
                    .workspace_bytes
                    .saturating_sub(self.baseline)
                    .saturating_add(choice.packing_bytes)
                    > self.request.extra_limit
                {
                    return Err("extra storage over budget");
                }
                let mut r = Reduction::check_rows(&bound.plan).ok_or("changed reduction")?;
                r.kernel = kernel;
                row_mode(&r, storage)?
            }
            _ => choice.recipe.terminal_mode(bound)?,
        };
        let bound = rebound.as_ref().unwrap_or(bound);
        let mut workspace = checked_workspace(bound, mode, limit)?;
        if let Recipe::Rows(_, kernel) | Recipe::SharedLoop(_, kernel) = choice.recipe {
            let r = workspace
                .structural
                .as_deref_mut()
                .ok_or("missing reduction")?;
            r.kernel = kernel;
            if kernel == RowKernel::Packed {
                let Source::Design { matrix, columns } = r.source else {
                    return Err("missing design");
                };
                r.packed = Some(
                    self.packed
                        .get_or_init(|| Arc::new(Packed::new(bound, matrix, columns)))
                        .clone(),
                );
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
        let limit = request.demand.workspace_limit.unwrap_or(usize::MAX);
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
                if workspace_bytes <= limit
                    && workspace_bytes.saturating_sub(baseline) <= request.extra_limit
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
            packed: OnceCell::new(),
        })
    }
}

//! Optional diagnostics on the offline planner. No clocks in a VJP.
use super::*;
use std::cell::Cell;
use std::time::Duration;

#[derive(Clone, Copy, Default, Debug)]
pub struct Timing {
    pub count: usize,
    pub elapsed: Duration,
}

#[derive(Default)]
pub struct Profile {
    pub load: Cell<Timing>,
    pub hash: Cell<Timing>,
    pub rebuild: Cell<Timing>,
    pub placement: Cell<Timing>,
    pub features: Cell<Timing>,
    pub ranking: Cell<Timing>,
    pub install: Cell<Timing>,
}

pub(super) fn timed<T>(timer: Option<&Cell<Timing>>, call: impl FnOnce() -> T) -> T {
    let Some(timer) = timer else { return call() };
    let start = Instant::now();
    let result = call();
    let mut t = timer.get();
    t.elapsed += start.elapsed();
    t.count += 1;
    timer.set(t);
    result
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Path {
    Direct,
    Search,
    Hit,
}

pub struct Planned {
    pub bound: BoundProgram,
    pub workspace: TensorWorkspace,
    pub selected: Recipe,
    pub price: Option<f64>,
    pub path: Path,
    pub fallback: Option<&'static str>,
}

struct Entry<'a> {
    bound: &'a BoundProgram,
    weights: &'a [u8],
    context: [u8; 32],
    recipe: Recipe,
    price: f64,
}

/// Caller-owned single-entry cache. Both immutable inputs must outlive
/// the entry. No execution context, feature vector or matrix is cached.
#[derive(Default)]
pub struct Planner<'a> {
    last: Option<Entry<'a>>,
}

impl<'a> Planner<'a> {
    /// Screen the marginal search against the matched fixed rule before
    /// touching an artifact or traversing spans. The forecast is a gate,
    /// never a replacement for checking the chosen placement.
    pub fn plan_guarded(
        &mut self,
        plan: &Portfolio<'a>,
        weights: &'a [u8],
        estimate: Option<SearchEstimate>,
        until: Option<Instant>,
        profile: &Profile,
    ) -> Result<Planned, &'static str> {
        let request = plan.request;
        let bound = plan.bound;
        let d = request.demand;
        let expired = || until.is_some_and(|t| Instant::now() >= t);
        let direct = |reason| {
            let p = timed(Some(&profile.install), || {
                plan.install(plan.direct(), reason)
            })?;
            Ok(Planned {
                bound: p.bound,
                workspace: p.workspace,
                selected: p.choice.recipe,
                price: None,
                path: Path::Direct,
                fallback: Some(reason),
            })
        };
        if expired() {
            return direct("planning deadline");
        }
        if request.scope == Scope::CompactOnly {
            return direct("compact only");
        }
        if let Err(reason) = search_admission(bound, d, estimate) {
            return direct(reason);
        }
        let context = request.context();
        let limit = d.workspace_limit.unwrap_or(usize::MAX);
        if let Some(e) = &self.last
            && e.context == context
            && std::ptr::eq(e.bound, bound)
            && std::ptr::eq(e.weights, weights)
        {
            let (placed, mode) = timed(
                Some(if matches!(e.recipe, Recipe::Maps(_)) {
                    &profile.rebuild
                } else {
                    &profile.placement
                }),
                || e.recipe.place(bound, limit),
            )?;
            let workspace = timed(Some(&profile.install), || {
                checked_workspace(&placed, mode, limit)
            })?;
            if expired() {
                return direct("planning deadline");
            }
            return Ok(Planned {
                bound: placed,
                workspace,
                selected: e.recipe.clone(),
                price: Some(e.price),
                path: Path::Hit,
                fallback: None,
            });
        }
        let result = plan_profiled(
            bound,
            d,
            request.target,
            weights,
            Strategy::Beam,
            until,
            Some(profile),
        )
        .map_err(|_| "reference over budget")?;
        if let Some(reason) = result.fallback {
            return direct(reason);
        }
        let price = result.costs[&result.selected];
        // At most 64 small logical spans. Never keep a partial trace.
        self.last = if matches!(&result.selected,Recipe::Maps(m) if m.len()>64) {
            None
        } else {
            Some(Entry {
                bound,
                weights,
                context,
                recipe: result.selected.clone(),
                price,
            })
        };
        Ok(Planned {
            bound: result.bound,
            workspace: result.workspace,
            selected: result.selected,
            price: Some(price),
            path: Path::Search,
            fallback: None,
        })
    }
}

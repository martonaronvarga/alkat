//! Offline sampling only. Every proposal stays bound to the exact checked search.
use super::*;
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};

pub(super) enum Traversal<'a> {
    Explore(&'a mut StdRng),
    Dropout(&'a mut StdRng),
}

impl Traversal<'_> {
    pub(super) fn order(&mut self, successors: &mut [(f64, Recipe)]) {
        match self {
            Self::Explore(rng) => successors.shuffle(rng),
            Self::Dropout(rng) => {
                let j = geometric(rng, successors.len());
                successors.swap(0, j);
            }
        }
    }
}

fn geometric(rng: &mut StdRng, n: usize) -> usize {
    let mut j = 0;
    while j + 1 < n && rng.random_bool(0.5) {
        j += 1;
    }
    j
}

/// An offline group for a single immutable scalar value and VJP request.
pub struct Proposals<'a> {
    search: Search<'a>,
    chosen: Vec<(Recipe, &'static str)>,
}

impl<'a> Proposals<'a> {
    pub fn new(
        bound: &'a BoundProgram,
        demand: QualificationDemand,
        target: Target,
        artifact: &[u8],
        seed: u64,
        learned: bool,
    ) -> Result<Self, &'static str> {
        bound
            .check_workspace_limit(demand.workspace_limit.unwrap_or(usize::MAX))
            .map_err(|_| "reference over budget")?;
        let mut search = Search::new(bound, demand, target, artifact)?;
        let base = reference(bound);
        let price = search.check(&base).ok_or("unscorable reference")?;
        search.expand(None);
        let mut chosen = vec![(base.clone(), "reference")];
        if learned
            && let Some((best, _)) = search
                .costs
                .iter()
                .min_by(|(_, x), (_, y)| x.total_cmp(y))
                .filter(|&(_, &cost)| {
                    crate::model::cost::improves(cost, price, demand.minimum_gain)
                })
        {
            chosen.push((best.clone(), "deterministic"));
        }
        let mut rng = StdRng::seed_from_u64(seed);
        // A joint terminal should not be crowded out by hundreds of map spans.
        for r in search.costs.keys() {
            if !matches!(r, Recipe::Maps(_)) && !chosen.iter().any(|(c, _)| c == r) {
                chosen.push((r.clone(), "terminal"));
            }
        }
        let mut guided = vec![];
        // Random paths share only the checked-completion cache and the hard budget.
        // Interleave exploration and guidance so neither can monopolize the cap.
        for i in 0..32 {
            if search.truncated {
                break;
            }
            let mut probe = StdRng::seed_from_u64(rng.random());
            if i % 4 == 0 {
                search.expand(Some(Traversal::Explore(&mut probe)));
            } else if let Some(r) = search.expand(Some(Traversal::Dropout(&mut probe))) {
                guided.push(r);
            }
        }
        if search
            .rejected
            .values()
            .any(|&r| r == "nonfinite prediction")
        {
            return Err("nonfinite prediction");
        }
        // Sample without replacement in balanced strata. Distinguish singleton
        // traversal from fusion, and cover each first-span tile width.
        let mut buckets = BTreeMap::<_, Vec<Recipe>>::new();
        for r in search.costs.keys() {
            if let Recipe::Maps(spans) = r
                && !chosen.iter().any(|(c, _)| c == r)
            {
                let key = (spans[0].2, spans.iter().any(|&(a, b, _)| a != b));
                buckets.entry(key).or_default().push(r.clone());
            }
        }
        for bucket in buckets.values_mut() {
            bucket.shuffle(&mut rng);
        }
        let goal = chosen.len() + 8;
        while chosen.len() < goal && !buckets.is_empty() {
            let mut strata: Vec<_> = buckets.keys().copied().collect();
            strata.shuffle(&mut rng);
            for k in strata.into_iter().take(goal - chosen.len()) {
                let bucket = buckets.get_mut(&k).unwrap();
                chosen.push((bucket.pop().unwrap(), "stratified"));
                if bucket.is_empty() {
                    buckets.remove(&k);
                }
            }
        }
        for r in guided {
            if chosen.len() == 32 {
                break;
            }
            if !chosen.iter().any(|(c, _)| *c == r) {
                chosen.push((r, "guided"));
            }
        }
        // Refill when many complete paths converge on the same recipe.
        let mut pool: Vec<_> = search
            .costs
            .iter()
            .filter(|(r, _)| !chosen.iter().any(|(c, _)| c == *r))
            .map(|(r, &score)| (score, r.clone()))
            .collect();
        pool.sort_by(|(x, a), (y, b)| x.total_cmp(y).then_with(|| a.cmp(b)));
        while !pool.is_empty() && chosen.len() < 32 {
            let j = geometric(&mut rng, pool.len());
            chosen.push((pool.remove(j).1, "refill"));
        }
        Ok(Self { search, chosen })
    }

    pub fn recipes(&self) -> &[(Recipe, &'static str)] {
        &self.chosen
    }
    pub fn checked(&self) -> usize {
        self.search.costs.len() + self.search.rejected.len()
    }
    pub fn truncated(&self) -> bool {
        self.search.truncated
    }
    pub fn rejected(&self) -> &BTreeMap<Recipe, &'static str> {
        &self.search.rejected
    }

    /// Rebuild the validated recipe and recompute its placed features.
    pub fn prepare(
        &self,
        index: usize,
    ) -> Result<(BoundProgram, TensorWorkspace, Vec<Stage>), &'static str> {
        let (recipe, _) = self.chosen.get(index).ok_or("unknown proposal")?;
        let s = &self.search;
        let (bound, mode) = recipe.place(s.base, s.limit)?;
        let (cost, stages) = s.score(&bound, mode, recipe)?;
        if cost != s.costs[recipe] {
            return Err("proposal changed");
        }
        let workspace = bound.workspace_for(&vec![true; bound.plan.inputs.len()], mode);
        Ok((bound, workspace, stages))
    }
}

//! Cost the legal choices on a cold binding in each memory scope. The
//! benchmark table can only request a rule, never construct a recipe.
use super::*;
use neural::{PhysicalGraph, Portfolio, Recipe, Request, Scope};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Cell {
    cap: usize,
    compact: bool,
    source: String,
    tanh: bool,
    square: bool,
    delayed: bool,
    choices: [String; 3],
}

const RULES: [&str; 10] = [
    "direct",
    "incumbent",
    "tanh",
    "tile64",
    "narrow",
    "panel4",
    "packed4",
    "dots1",
    "dots8",
    "minimum",
];

fn select(plan: &Portfolio<'_>, rule: &str, switch: bool) -> Result<usize> {
    let choices = plan.alternatives();
    let direct = || choices.iter().position(|c| c == plan.direct()).unwrap();
    Ok(match rule {
        "direct" => direct(),
        "incumbent" | "tanh" if rule == "incumbent" || switch => choices
            .iter()
            .position(|c| c.recipe == Recipe::Materialized)
            .unwrap_or_else(direct),
        "tanh" => direct(),
        "minimum" => choices
            .iter()
            .position(|c| matches!(c.recipe, Recipe::Rows(_, neural::RowKernel::Fixed)))
            .ok_or("missing original tile")?,
        kernel if RULES.contains(&kernel) => choices
            .iter()
            .position(|c| matches!(c.recipe, Recipe::Rows(_, k) if k.name() == kernel))
            .unwrap_or_else(direct),
        _ => return Err("unknown headroom rule".into()),
    })
}

fn lookup<'a>(table: &'a [Cell], request: Request, g: &PhysicalGraph) -> Result<&'a [String; 3]> {
    let mut matched = table.iter().filter(|c| {
        c.cap == request.extra_limit
            && c.compact == (request.scope == Scope::CompactOnly)
            && c.source == g.source
            && c.tanh == g.tanh
            && c.square == g.square
            && c.delayed == g.square_sum
    });
    let cell = matched.next().ok_or("missing fitted cell")?;
    if matched.next().is_some() {
        return Err("ambiguous fitted cell".into());
    }
    Ok(&cell.choices)
}

pub(super) fn measure(
    bound: &BoundProgram,
    request: Request,
    full: &Portfolio<'_>,
    table: &[Cell],
    timed: bool,
    reverse: bool,
) -> Result<Value> {
    let mut report = json!({});
    for compact in [reverse, !reverse] {
        let scope = if compact {
            Scope::CompactOnly
        } else {
            Scope::WithIncumbent
        };
        let request = Request { scope, ..request };
        let start = timed.then(Instant::now);
        let plan = Portfolio::discover(bound, request)?;
        let discovery = start.map(|t| t.elapsed().as_nanos());
        let choices = plan.alternatives();
        if full.alternatives()[0].recipe != Recipe::Materialized
            || choices != &full.alternatives()[usize::from(compact)..]
            || plan.direct() != full.direct()
            || plan.baseline_bytes() != full.baseline_bytes()
        {
            return Err("mismatched compact portfolio".into());
        }
        let start = timed.then(Instant::now);
        let features = plan.physical_features()?;
        let i = select(&plan, "direct", false)?;
        let work = features.placements[i]
            .work
            .as_ref()
            .ok_or("expected single row reduction")?;
        let switch = features.graph.tanh && work.replayed > features.graph.shape[0] / 2;
        let feature_ns = start.map(|t| t.elapsed().as_nanos());
        let mut rules = json!({});
        for rule in RULES {
            if compact && rule == "incumbent" {
                continue;
            }
            let start = timed.then(Instant::now);
            let position = black_box(select(&plan, black_box(rule), switch)?);
            let ns = start.map(|t| t.elapsed().as_nanos());
            rules[rule] = json!({"position":position, "ns":ns});
        }
        let mut fitted = Vec::new();
        if !table.is_empty() {
            for horizon in 0..3 {
                let start = timed.then(Instant::now);
                let rule = &lookup(black_box(table), request, &features.graph)?[horizon];
                if compact && rule == "incumbent" {
                    return Err("compact table requested incumbent".into());
                }
                let position = black_box(select(&plan, rule, switch)?);
                let ns = start.map(|t| t.elapsed().as_nanos());
                fitted.push(json!({"rule":rule, "position":position, "ns":ns}));
            }
        }
        // Exactly one packed recipe may use this plan. No other request,
        // cap or scope has populated its packing cache.
        let mut installs = vec![None; choices.len()];
        if choices.iter().filter(|c| c.packing_bytes != 0).count() > 1 {
            return Err("ambiguous cold packing cost".into());
        }
        for j in 0..choices.len() {
            let i = if reverse { choices.len() - 1 - j } else { j };
            let start = timed.then(Instant::now);
            let p = plan.install(&choices[i], "cold control")?;
            installs[i] = start.map(|t| t.elapsed().as_nanos());
            if p.choice != choices[i]
                || neural::installed_bytes(&p.workspace) != Some(p.choice.workspace_bytes)
            {
                return Err("bad cold install".into());
            }
        }
        let label = if compact { "compact" } else { "full" };
        report[label] = json!({"discovery_ns":discovery,"feature_ns":feature_ns,
            "rules":rules,"fitted":fitted,"install_ns":installs,"first":compact==reverse});
    }
    Ok(report)
}

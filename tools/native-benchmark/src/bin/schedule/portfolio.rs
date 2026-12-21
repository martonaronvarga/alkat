//! Paired study of concrete installs. Independently build each timed control.
use super::*;
use neural::{Portfolio, Request as PolicyRequest, Scope};

pub(in super::super) fn graph_features(g: &neural::PhysicalGraph, target: neural::Target) -> Value {
    json!({"version":neural::PHYSICAL_VERSION,"page_bytes":target.page_bytes,
        "l2_bytes":target.l2_bytes,"source":g.source,"shape":g.shape,
        "parameters":g.parameters,"columns":g.columns,"readers":g.readers,
        "maps":g.maps,"elementary_maps":g.elementary_maps,"offset":g.offset,
        "tanh":g.tanh,"square":g.square,"scale":g.scale,"negative":g.negative,
        "square_sum":g.square_sum,"prior":g.prior,"weight":g.weight,
        "gather_runs":g.gather_runs,"adjacent_repeats":g.adjacent_repeats})
}

pub(in super::super) fn placement_features(f: &neural::PhysicalPlacement) -> Value {
    json!({"work":f.work.map(row_counts),"tile_rows":f.tile_rows,
        "prefix_tail":f.prefix_tail,"tail_rows":f.tail_rows,"dots":f.dots,
        "panel":f.panel,"panel_tail":f.panel_tail,
        "design_reads":f.design_reads,"pack_elements":f.pack_elements})
}

fn replay(path: &Path, group: &Value, plan: &Portfolio<'_>) -> Result<neural::Installation> {
    let rows: Vec<Value> = serde_json::from_slice(&read_limited(path, 1 << 20)?)?;
    cache::portfolio_lookup(group, plan, &rows)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compare(
    suite: &Suite,
    group: &mut Value,
    bound: &BoundProgram,
    demand: QualificationDemand,
    target: neural::Target,
    banks: (&[Vec<f64>], &[u64]),
    timed: bool,
    pool: &mut Vec<Prepared>,
) -> Result<()> {
    let scope = if suite.compact_only {
        Scope::CompactOnly
    } else {
        Scope::WithIncumbent
    };
    if group["request"]["rows"] == 8195 && group["request"]["parameters"] == 2 {
        group["planner"] = planner_probe(group, bound, demand, target, banks.0, timed)?;
    }
    let mut records = Vec::new();
    let mut budgets = suite.row_budgets.clone();
    let fixed_first =
        (group["request"]["seed"].as_u64().unwrap_or_default() % 2 == 1) ^ suite.reverse_setup;
    let single = matches!(
        group["request"]["family"].as_str(),
        Some("design" | "gather" | "square" | "objective")
    );
    if fixed_first {
        budgets.reverse();
    }
    for extra_limit in budgets {
        let control = || -> Result<_> {
            let start = Instant::now();
            let legacy = neural::budgeted_structural_workspace(
                bound,
                demand.workspace_limit.ok_or("missing limit")?,
                extra_limit,
            )?;
            Ok((legacy, start.elapsed()))
        };
        let mut legacy = (single && fixed_first).then(control).transpose()?;
        let request = PolicyRequest {
            demand,
            target,
            extra_limit,
            scope,
        };
        let start = Instant::now();
        let plan = Portfolio::discover(bound, request)?;
        let installed = if let Some(file) = &suite.cache {
            replay(file, group, &plan).or_else(|_| plan.install(plan.direct(), "cache miss"))?
        } else {
            plan.install(plan.direct(), "fixed storage rule")?
        };
        let cold = start.elapsed();
        if single && !fixed_first {
            legacy = Some(control()?);
        }
        let start = Instant::now();
        let warm = plan.install(&installed.choice, "same binding")?;
        let warm_time = start.elapsed();
        let mut actual = Run {
            bound: installed.bound,
            work: installed.workspace,
        };
        if actual.outputs(banks.0)? != banks.1
            || (Run {
                bound: warm.bound,
                work: warm.workspace,
            })
            .outputs(banks.0)?
                != banks.1
        {
            return Err("installed policy disagrees with reference".into());
        }
        let mut feature_ns = None;
        let features = if suite.physical_features {
            let start = timed.then(Instant::now);
            let f = plan.physical_features()?;
            feature_ns = start.map(|t| t.elapsed().as_nanos());
            let graph = graph_features(&f.graph, target);
            if group.get("physical").is_some_and(|g| *g != graph) {
                return Err("physical graph changed across storage limits".into());
            }
            group["physical"] = graph;
            Some(f)
        } else {
            None
        };
        let mut allowed = Vec::new();
        for (position, choice) in plan.alternatives().iter().enumerate() {
            let recipe = beam::recipe(&choice.recipe);
            let index = if let Some(pos) = pool.iter().position(|t| t.recipe == recipe) {
                pos
            } else {
                let start = Instant::now();
                let control = plan.install(choice, "control")?;
                let elapsed = start.elapsed();
                pool.push(Prepared {
                    run: Run {
                        bound: control.bound,
                        work: control.workspace,
                    },
                    recipe,
                    source: "terminal",
                    stages: Value::Null,
                    elapsed,
                });
                pool.len() - 1
            };
            let measured =
                neural::installed_bytes(&pool[index].run.work).ok_or("unknown workspace")?;
            if measured != choice.workspace_bytes {
                return Err("allocation disagrees with placement".into());
            }
            #[cfg(feature = "allocation-preflight")]
            let allocation = Some(preflight(
                &Portfolio::discover(bound, request)?,
                choice,
                banks.0,
            )?);
            #[cfg(not(feature = "allocation-preflight"))]
            let allocation: Option<Value> = None;
            let mut item = json!({"index":index,"allocation":allocation,"workspace_bytes":choice.workspace_bytes,
                "allocated_bytes":measured,"packing_bytes":choice.packing_bytes});
            if let Some(f) = &features {
                item["physical"] = placement_features(&f.placements[position]);
            }
            allowed.push(item);
        }
        let mut fixed = Value::Null;
        if let Some((legacy, elapsed)) = legacy {
            let recipe = beam::recipe(&neural::Recipe::Rows(
                legacy.storage,
                neural::RowKernel::Fixed,
            ));
            let pos = pool
                .iter()
                .position(|p| p.recipe == recipe)
                .ok_or("missing all-or-none control")?;
            if (Run {
                bound: bound.clone(),
                work: legacy.workspace,
            })
            .outputs(banks.0)?
                != banks.1
            {
                return Err("fixed storage control disagrees".into());
            }
            fixed = json!({"index":pos,"first":fixed_first,"setup_ns":timed.then_some(elapsed.as_nanos())});
        }
        let ticket = cache::portfolio_ticket(group, &plan, &installed.choice)?;
        let index = pool
            .iter()
            .position(|p| p.recipe == ticket["recipe"])
            .ok_or("missing selected control")?;
        let measured = neural::installed_bytes(&actual.work).ok_or("unknown allocation")?;
        if measured != installed.choice.workspace_bytes
            || actual.work.qualification_arena_bytes()
                != pool[index].run.work.qualification_arena_bytes()
        {
            return Err("installed control disagrees with selected allocation".into());
        }
        let mut record = json!({"index":index,"extra_limit":extra_limit,"ticket":ticket,
            "fixed":fixed,"compact_only":suite.compact_only,"reason":installed.reason,"legal":allowed,
            "baseline_bytes":plan.baseline_bytes(),"allocated_bytes":measured,
            "work":neural::row_work(&actual.work).map(row_counts),
            "setup_ns":timed.then_some(cold.as_nanos()),"warm_ns":timed.then_some(warm_time.as_nanos())});
        if suite.physical_features {
            record["feature_ns"] = json!(feature_ns);
        }
        if let Some(table) = &suite.headroom {
            record["scopes"] = headroom::measure(bound, request, &plan, table, timed, fixed_first)?;
        }
        records.push(record);
    }
    group["portfolio"] = Value::Array(records);
    Ok(())
}

// Synthetic zero-logit control for timing planner mechanics only. No
// predictions from this diagnostic choose the benchmarked row recipe.
fn planner_probe(
    group: &Value,
    bound: &BoundProgram,
    mut demand: QualificationDemand,
    target: neural::Target,
    states: &[Vec<f64>],
    timed: bool,
) -> Result<Value> {
    use neural::{Path as Route, Planner, Profile, SearchEstimate};
    let mut bytes = b"AKBEAM03\x20\x08\x40\x18\x20\x1b".to_vec();
    bytes.extend(target.key());
    bytes.resize(neural::FILE_BYTES - 32, 0);
    bytes.extend(Sha256::digest(&bytes));
    demand.candidate_limit = 64;
    let request = PolicyRequest {
        target,
        demand,
        extra_limit: 4096,
        scope: Scope::WithIncumbent,
    };
    let mut req: Request = serde_json::from_value(group["request"].clone())?;
    req.seed ^= 1;
    let start = Instant::now();
    let rebound = bound.rebind("offset", &vec![0.125; req.rows])?;
    let rebind = start.elapsed();
    let start = Instant::now();
    let changed = req.build()?;
    let rebuild = start.elapsed();
    let mut cache = Planner::default();
    let cost = |accepted| ExecutionCost {
        accepted,
        ..Default::default()
    };
    let gate = Some(SearchEstimate {
        direct: cost(200.),
        searched: cost(100.),
        planning_ns: 100.,
    });
    let mut runs = Vec::new();
    let mut first = None;
    for (name, p, estimate, deadline, route) in [
        ("missing", bound, None, None, Route::Direct),
        ("deadline", bound, gate, Some(Instant::now()), Route::Direct),
        ("cold", bound, gate, None, Route::Search),
        ("warm", bound, gate, None, Route::Hit),
        ("rebind", &rebound, gate, None, Route::Search),
        ("changed", &changed, gate, None, Route::Search),
        ("evicted", bound, gate, None, Route::Search),
    ] {
        let profile = Profile::default();
        let start = Instant::now();
        let plan = Portfolio::discover(p, request)?;
        let result = cache.plan_guarded(&plan, &bytes, estimate, deadline, &profile)?;
        let elapsed = start.elapsed();
        if result.path != route {
            return Err("wrong planner path".into());
        }
        let fingerprint = (result.selected.clone(), result.price.map(f64::to_bits));
        match name {
            "cold" => first = Some(fingerprint),
            "warm" | "evicted" if first.as_ref() != Some(&fingerprint) => {
                return Err("price changed on replay".into());
            }
            _ => (),
        }
        let mut actual = Run {
            bound: result.bound,
            work: result.workspace,
        };
        let mut expected = Run {
            bound: p.clone(),
            work: p.workspace(),
        };
        if actual.outputs(states)? != expected.outputs(states)? {
            return Err("planner output mismatch".into());
        }
        let stage =
            |t: neural::Timing| json!({"count":t.count,"ns":timed.then_some(t.elapsed.as_nanos())});
        runs.push(json!({"case":name,"elapsed_ns":timed.then_some(elapsed.as_nanos()),
            "recipe":beam::recipe(&result.selected),"fallback":result.fallback,"price_bits":result.price.map(f64::to_bits),
            "stages":{"load":stage(profile.load.get()),"hash":stage(profile.hash.get()),
            "rebuild":stage(profile.rebuild.get()),"placement":stage(profile.placement.get()),
            "features":stage(profile.features.get()),"rank":stage(profile.ranking.get()),
            "install":stage(profile.install.get())}}));
    }
    Ok(
        json!({"synthetic":true,"runs":runs,"rebind_ns":timed.then_some(rebind.as_nanos()),
        "rebuild_ns":timed.then_some(rebuild.as_nanos())}),
    )
}

#[cfg(feature = "allocation-preflight")]
pub(in super::super) fn preflight(
    plan: &Portfolio<'_>,
    choice: &neural::Alternative,
    states: &[Vec<f64>],
) -> Result<Value> {
    // A previous allowance may share a timed control, but it never shares
    // this plan's packing. Begin each audit with a fresh immutable binding.
    let mut first = None;
    let cold = allocation_counter::measure(|| {
        first = Some(
            plan.install(choice, "cold allocation control")
                .map(|p| p.workspace),
        );
    });
    let first = first.ok_or("missing cold allocation control")??;
    let mut workspace = None;
    let m = allocation_counter::measure(|| {
        workspace = Some(
            plan.install(choice, "allocation control")
                .map(|p| p.workspace),
        );
    });
    let bytes = usize::try_from(m.bytes_current)? + size_of::<TensorWorkspace>();
    let work = workspace.ok_or("missing allocation control")??;
    if bytes != choice.workspace_bytes || neural::installed_bytes(&work) != Some(bytes) {
        return Err("measured private allocation mismatch".into());
    }
    let shared = usize::try_from(cold.bytes_current - m.bytes_current)?;
    if shared != choice.packing_bytes {
        return Err("measured packing mismatch".into());
    }
    drop(first);
    drop(work);
    let p = plan.install(choice, "hot allocation control")?;
    let mut run = Run {
        bound: p.bound,
        work: p.workspace,
    };
    let mut grad = vec![0.; run.bound.dimension()];
    let mut good = true;
    let hot = allocation_counter::measure(|| {
        for state in states {
            good &= run.eval(state, &mut grad).is_ok();
        }
    });
    if !good || hot.count_total != 0 {
        return Err("hot allocation or failure".into());
    }
    Ok(
        json!({"private":bytes,"shared":shared,"cold_heap":cold.bytes_current,"live_heap":m.bytes_current,"header":size_of::<TensorWorkspace>(),"hot":hot.count_total}),
    )
}

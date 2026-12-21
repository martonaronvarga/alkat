//! Timed qualification of the actual planner, independent of the sampled training pool.
use super::*;
use alkat::model::tensor::{QualificationDemand, neural};
use serde::Deserialize;
use std::io::Read;
#[path = "headroom.rs"]
mod headroom;
#[path = "portfolio.rs"]
pub(super) mod portfolio;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    name: String,
    strategy: String,
    file: String,
    sha256: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: u32,
    checks: usize,
    milliseconds: u64,
    models: Vec<Spec>,
    #[serde(default)]
    fold_only: bool,
    #[serde(default)]
    structural_only: bool,
    #[serde(default)]
    retain_rows: bool,
    #[serde(default)]
    row_budgets: Vec<usize>,
    #[serde(default)]
    portfolio: bool,
    #[serde(default)]
    physical_features: u32,
    headroom: Option<Vec<headroom::Cell>>,
    #[serde(default)]
    compact_only: bool,
    #[serde(default)]
    reverse_setup: bool,
    cache: Option<String>,
}
pub(super) struct Suite {
    models: Vec<(Spec, Vec<u8>)>,
    fold_only: bool,
    structural_only: bool,
    retain_rows: bool,
    row_budgets: Vec<usize>,
    portfolio: bool,
    physical_features: bool,
    headroom: Option<Vec<headroom::Cell>>,
    compact_only: bool,
    reverse_setup: bool,
    checks: usize,
    milliseconds: u64,
    cache: Option<std::path::PathBuf>,
}

fn read_limited(file: &Path, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(file)?.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err("oversized policy file".into());
    }
    Ok(bytes)
}

impl Suite {
    pub(super) fn load(path: &Path) -> Result<Self> {
        let config: Manifest = serde_json::from_slice(&read_limited(path, 65536)?)?;
        if config.schema != 1
            || !(1..=neural::MAX_CHECKS).contains(&config.checks)
            || !(1..=60_000).contains(&config.milliseconds)
            || (config.fold_only && config.structural_only)
            || (config.retain_rows && !config.structural_only)
            || (!config.retain_rows && !config.row_budgets.is_empty())
            || config.row_budgets.len() > 16
            || config.row_budgets.windows(2).any(|p| p[0] >= p[1])
            || config.models.is_empty() != (config.fold_only || config.structural_only)
            || (config.models.is_empty() && config.cache.is_some() && !config.portfolio)
            || (config.portfolio
                && (!config.retain_rows || config.row_budgets.is_empty() || config.checks < 2))
            || !matches!(config.physical_features, 0 | neural::PHYSICAL_VERSION)
            || (config.headroom.is_some()
                && (config.physical_features == 0 || config.compact_only || config.cache.is_some()))
            || ((config.compact_only || config.reverse_setup || config.physical_features != 0)
                && !config.portfolio)
            || config.models.len() > 16
        {
            return Err("invalid policy experiment".into());
        }
        let root = path.parent().ok_or("missing suite directory")?;
        let mut names = std::collections::BTreeSet::new();
        let mut models = Vec::new();
        for m in config.models {
            if m.name.is_empty() || !names.insert(m.name.clone()) {
                return Err("invalid policy name".into());
            }
            let weights = if m.strategy == "no_replay" {
                if !m.file.is_empty() {
                    return Err("fixed policy cannot use a model".into());
                }
                Vec::new()
            } else {
                read_limited(&root.join(&m.file), neural::FILE_BYTES as u64)?
            };
            if format!("{:x}", Sha256::digest(&weights)) != m.sha256 {
                return Err("policy weights changed".into());
            }
            models.push((m, weights));
        }
        Ok(Self {
            models,
            fold_only: config.fold_only,
            structural_only: config.structural_only,
            retain_rows: config.retain_rows,
            row_budgets: config.row_budgets,
            portfolio: config.portfolio,
            physical_features: config.physical_features != 0,
            headroom: config.headroom,
            compact_only: config.compact_only,
            reverse_setup: config.reverse_setup,
            checks: config.checks,
            milliseconds: config.milliseconds,
            cache: config.cache.map(|f| root.join(f)),
        })
    }

    pub(super) fn run(
        &self,
        group: &mut Value,
        bound: &BoundProgram,
        mut demand: QualificationDemand,
        target: neural::Target,
        banks: (&[Vec<f64>], &[u64]),
        timed: bool,
    ) -> Result<()> {
        demand.candidate_limit = self.checks;
        let limit = demand.workspace_limit.ok_or("missing workspace limit")?;
        let mut pool = Vec::new();
        let mut reports = Vec::new();
        group["schema"] = json!(3);
        group["checks"] = json!(self.checks);
        group["milliseconds"] = json!(self.milliseconds);
        group["evaluations"] = json!(demand.evaluations);
        group.as_object_mut().unwrap().remove("weights");
        // Construct the reference first. Keep construction and planning outside
        // repeated timing and charge the policy's own elapsed time exactly once.
        let mut rejected = Vec::new();
        let terminals = neural::terminals(bound);
        for (i, candidate) in terminals.iter().enumerate() {
            if i != 0
                && (self.structural_only
                    || (self.fold_only && *candidate != neural::Recipe::Folded))
            {
                continue;
            }
            let start = Instant::now();
            let work = match neural::terminal_workspace(bound, candidate, limit) {
                Ok(w) => w,
                Err(reason) if i == 0 => return Err(reason.into()),
                Err(reason) => {
                    rejected.push(json!([beam::recipe(candidate), reason]));
                    continue;
                }
            };
            let elapsed = start.elapsed();
            pool.push(Prepared {
                run: Run {
                    bound: bound.clone(),
                    work,
                },
                recipe: beam::recipe(candidate),
                source: if i == 0 { "reference" } else { "terminal" },
                stages: Value::Null,
                elapsed,
            });
        }
        if self.portfolio {
            portfolio::compare(self, group, bound, demand, target, banks, timed, &mut pool)?;
        } else if self.structural_only {
            for retain in [false, true] {
                if retain && !self.retain_rows {
                    break;
                }
                let start = Instant::now();
                let placement = if retain {
                    neural::retained_structural_workspace(bound, limit)
                } else {
                    neural::structural_workspace(bound, limit)
                };
                match placement {
                    Ok((kind, work)) => {
                        let elapsed = start.elapsed();
                        pool.push(Prepared {
                            run: Run {
                                bound: bound.clone(),
                                work,
                            },
                            recipe: json!({
                                "placement": if retain { "retained" } else { "structural" },
                                "kind": kind
                            }),
                            source: "terminal",
                            stages: Value::Null,
                            elapsed,
                        });
                    }
                    Err("unsupported reduction" | "no row replay") => (),
                    Err(reason) => return Err(reason.into()),
                }
            }
        }
        if !self.portfolio && !self.row_budgets.is_empty() {
            let mut reports = Vec::with_capacity(self.row_budgets.len());
            for &extra_limit in &self.row_budgets {
                let start = Instant::now();
                let allocation = neural::budgeted_structural_workspace(bound, limit, extra_limit)?;
                let elapsed = start.elapsed();
                let (choice, placement) = match allocation.storage {
                    neural::StructuralStorage::Direct => ("direct", "structural"),
                    neural::StructuralStorage::SeedOnly => ("seed_only", "structural"),
                    neural::StructuralStorage::Regenerate => ("regenerate", "structural"),
                    neural::StructuralStorage::Retain => ("retain", "retained"),
                    neural::StructuralStorage::Prefix(_) => {
                        return Err("unexpected partial storage in fixed control".into());
                    }
                };
                let recipe = json!({"placement": placement, "kind": allocation.kind});
                let index = pool
                    .iter()
                    .position(|t| t.recipe == recipe)
                    .ok_or("missing storage control")?;
                let mut run = Run {
                    bound: bound.clone(),
                    work: allocation.workspace,
                };
                let arena = run.work.qualification_arena_bytes();
                // Exercise each installed workspace. Repeated timing is shared
                // only with the matching independently constructed terminal.
                if arena != pool[index].run.work.qualification_arena_bytes()
                    || run.outputs(banks.0)? != banks.1
                {
                    return Err("structural budget decision mismatch".into());
                }
                reports.push(json!({
                    "extra_limit": extra_limit, "choice": choice, "index": index,
                    "arena_bytes": arena, "workspace_bytes": allocation.workspace_bytes,
                    "baseline_bytes": allocation.baseline_bytes, "retention_bytes": allocation.retention_bytes,
                    "setup_ns": timed.then_some(elapsed.as_nanos())
                }));
            }
            group["storage"] = Value::Array(reports);
        }
        group["terminal_count"] = json!(pool.len());
        group["terminal_rejections"] = json!(rejected);
        if !self.models.is_empty() && group["request"]["family"] == "small" {
            let all = neural::Proposals::new(
                bound,
                QualificationDemand {
                    candidate_limit: neural::MAX_CHECKS,
                    ..demand
                },
                target,
                &self.models[0].1,
                2019,
                false,
            )?;
            if pool.len() != 1 || all.recipes().len() != 5 || all.truncated() || all.checked() != 5
            {
                return Err("incomplete exhaustive control".into());
            }
            for i in 1..5 {
                pool.push(prepared(&all, i)?);
            }
        }
        if let Some(path) = &self.cache
            && !self.portfolio
        {
            let start = Instant::now();
            let replay = cache_lookup(path, group, bound, &terminals, limit);
            let elapsed = start.elapsed();
            let (recipe, miss) = match replay {
                Ok(recipe) => (recipe, None),
                Err(_) => (
                    pool[0].recipe.clone(),
                    Some("missing, stale or invalid selection"),
                ),
            };
            let index = pool
                .iter()
                .position(|p| p.recipe == recipe)
                .ok_or("unavailable cached placement")?;
            group["cache"] = json!({"index":index,"fallback":miss,"lookup_ns":timed.then_some(elapsed.as_nanos())});
        }
        for (spec, data) in &self.models {
            let start = Instant::now();
            let until = timed.then(|| start + Duration::from_millis(self.milliseconds));
            let result = match spec.strategy.as_str() {
                "no_replay" => neural::plan_structural(bound, demand, None, until),
                "replay_pair" => {
                    neural::plan_structural(bound, demand, Some((target, data)), until)
                }
                name => neural::plan_with(
                    bound,
                    demand,
                    target,
                    data,
                    neural::Strategy::parse(name).ok_or("unknown search strategy")?,
                    until,
                ),
            }?;
            let elapsed = start.elapsed();
            let recipe = beam::recipe(&result.selected);
            let index = pool
                .iter()
                .position(|p| p.recipe == recipe)
                .unwrap_or_else(|| {
                    pool.push(Prepared {
                        recipe: recipe.clone(),
                        run: Run {
                            bound: result.bound,
                            work: result.workspace,
                        },
                        elapsed,
                        source: "planner",
                        stages: Value::Null,
                    });
                    pool.len() - 1
                });
            let failures: Vec<_> = result
                .rejected
                .iter()
                .map(|(r, e)| json!([beam::recipe(r), e]))
                .collect();
            reports.push(
                json!({"name":spec.name,"strategy":spec.strategy,"weights":spec.sha256,
                "planner_ns":timed.then_some(elapsed.as_nanos()),"index":index,"selected":recipe,
                "checked":result.costs.len()+result.rejected.len(),"rejected":failures,
                "truncated":result.truncated,"deadline":result.deadline,"fallback":result.fallback,
                "predicted_ns":result.costs.get(&result.selected),
                "reference_ns":result.costs.get(&neural::reference(bound))}),
            );
        }
        group["policies"] = Value::Array(reports);
        group["arena_bytes"] = json!(
            pool.iter()
                .map(|p| p.run.work.qualification_arena_bytes())
                .collect::<Vec<_>>()
        );
        let mut prepared = pool.into_iter();
        sample_group(group, banks.0, banks.1, prepared.len(), timed, |_| {
            prepared.next().ok_or_else(|| "missing policy".into())
        });
        Ok(())
    }
}

fn cache_lookup(
    path: &Path,
    group: &Value,
    bound: &BoundProgram,
    terminals: &[neural::Recipe],
    limit: usize,
) -> Result<Value> {
    let id = bound.schedule_identity()?;
    if json!([id.graph, id.structure, id.values]) != group["identity"] {
        return Err("stale program binding".into());
    }
    let rows: Vec<Value> = serde_json::from_slice(&read_limited(path, 1 << 20)?)?;
    let mut matches = rows.iter().filter(|row| {
        row["schema"] == 1
            && [
                "identity",
                "bank",
                "binary",
                "target",
                "workspace_limit",
                "evaluations",
            ]
            .iter()
            .all(|&key| row[key] == group[key])
    });
    let entry = matches.next().ok_or("cache miss")?;
    if matches.next().is_some() {
        return Err("ambiguous cached decision".into());
    }
    let selected = terminals
        .iter()
        .find(|r| beam::recipe(r) == entry["recipe"])
        .ok_or("unknown placement")?;
    neural::terminal_workspace(bound, selected, limit)?;
    Ok(beam::recipe(selected))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_rejects_stale_ambiguous_and_unavailable_choices() -> Result<()> {
        let f = Fixture::new("grouped")?;
        let id = &f.identity;
        let recipes = neural::terminals(&f.bound);
        let path =
            std::env::temp_dir().join(format!("alkat-schedules-{}.json", std::process::id()));
        let mut file = File::create_new(&path)?;
        let row = json!({"schema":1,"identity":[id.graph,id.structure,id.values],"binary":"build",
             "target":"host","bank":"states","workspace_limit":67108864,"evaluations":1024,
             "recipe":beam::recipe(&recipes[0])});
        let read = |key: &Value, limit| cache_lookup(&path, key, &f.bound, &recipes, limit);
        assert!(read(&row, 67108864).is_err());
        serde_json::to_writer(&mut file, &[&row])?;
        drop(file);
        assert_eq!(read(&row, 67108864)?, row["recipe"]);
        assert!(read(&row, 0).is_err());
        for key in [
            "identity",
            "binary",
            "target",
            "workspace_limit",
            "evaluations",
            "bank",
        ] {
            let mut changed = row.clone();
            changed[key] = Value::Null;
            assert!(read(&changed, 67108864).is_err());
        }
        fs::write(&path, serde_json::to_vec(&[&row, &row])?)?;
        assert!(read(&row, 67108864).is_err());
        let mut edited = row.clone();
        edited["recipe"] = json!({"placement":"foreign"});
        fs::write(&path, serde_json::to_vec(&[edited])?)?;
        assert!(read(&row, 67108864).is_err());
        fs::remove_file(path)?;
        Ok(())
    }
}

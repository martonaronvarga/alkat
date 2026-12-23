//! Versioned, data-only recipes. Recompute the allowable choices on every load.
use super::*;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Key {
    graph: String,
    structure: String,
    values: String,
    rules: String,
    query: String,
    provider: String,
    threads: usize,
    compiler: String,
    target: String,
    cpu: String,
    pub binary: String,
    pub workspace_limit: usize,
    pub evaluations: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Choice {
    scope: usize,
    first: usize,
    last: usize,
    kind: String,
    width: usize,
    axes: Option<[usize; 2]>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub schema: u32,
    pub key: Key,
    pub name: String,
    choices: Vec<Choice>,
}

pub struct Machine {
    pub binary: String,
    pub(super) cpu: String,
    pub limit: usize,
    pub evaluations: usize,
}

impl Machine {
    pub fn current() -> Result<Self> {
        let read = |key, default| -> Result<usize> {
            match std::env::var(key) {
                Ok(s) => Ok(s.parse()?),
                Err(std::env::VarError::NotPresent) => Ok(default),
                Err(e) => Err(e.into()),
            }
        };
        let evaluations = read("ALKAT_SCHEDULE_CALLS", 1024)?;
        if evaluations == 0 {
            return Err("positive call forecast required".into());
        }
        let mut digest = Sha256::new();
        std::io::copy(&mut File::open(std::env::current_exe()?)?, &mut digest)?;
        let cpu = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let features = cpu
            .split("\n\n")
            .next()
            .unwrap_or_default()
            .lines()
            .filter(|line| {
                let field = line.split(':').next().unwrap_or_default().trim();
                matches!(
                    field,
                    "vendor_id"
                        | "model name"
                        | "microcode"
                        | "flags"
                        | "Features"
                        | "CPU part"
                        | "CPU implementer"
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        Ok(Self {
            binary: format!("{:x}", digest.finalize()),
            cpu: format!("{:x}", Sha256::digest(features)),
            limit: read("ALKAT_SCHEDULE_WORKSPACE", 64 * 1024 * 1024)?,
            evaluations,
        })
    }
}

impl Fixture {
    pub fn key(&self, machine: &Machine) -> Key {
        let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        Key {
            graph: hex(&self.identity.graph),
            structure: hex(&self.identity.structure),
            values: hex(&self.identity.values),
            rules: "root-map-v1/row-major-real64/ordered-vjp/v1".into(),
            query: "scalar-value+vjp/unit-seed/all-inputs-active/no-reports/one-context".into(),
            provider: "alkat-native-compensated-v1".into(),
            threads: 1,
            compiler: env!("ALKAT_COMPILER").into(),
            target: format!("{}/{}", env!("ALKAT_TARGET"), env!("ALKAT_TARGET_FEATURES")),
            cpu: machine.cpu.clone(),
            binary: machine.binary.clone(),
            workspace_limit: machine.limit,
            evaluations: machine.evaluations,
        }
    }

    pub fn candidates(&self, machine: &Machine) -> Vec<Recipe> {
        let key = self.key(machine);
        let make = |name: &str, kind: &str, width, axes| Recipe {
            schema: 1,
            key: key.clone(),
            name: name.into(),
            choices: vec![Choice {
                scope: 0,
                first: self.first,
                last: self.last,
                kind: kind.into(),
                width,
                axes,
            }],
        };
        #[allow(unused_mut)]
        let mut recipes = vec![
            make("automatic", "automatic", 0, None),
            make("fused64", "fused", 64, None),
            make("fused256", "fused", 256, None),
            make("fused1024", "fused", 1024, None),
            make("distributed", "distributed", 256, None),
            make("interchanged", "fused", 256, Some([0, 1])),
        ];
        #[cfg(alkat_l42_joint)]
        for (name, _) in self.bound.qualification_placements() {
            let width = match name {
                "joint" | "forward_tiles" | "materialized" => 256,
                "joint_128" => 128,
                "joint_512" => 512,
                "joint_1024" => 1024,
                "ordered" => 0,
                _ => continue,
            };
            recipes.push(make(name, name, width, None));
        }
        recipes
    }

    pub fn named(&self, machine: &Machine, name: &str) -> Result<Recipe> {
        self.candidates(machine)
            .into_iter()
            .find(|r| r.name == name)
            .ok_or_else(|| format!("unavailable schedule {name}").into())
    }

    pub fn install(&self, machine: &Machine, recipe: &Recipe) -> Result<Run> {
        if recipe.schema != 1 {
            return Err("unsupported recipe schema".into());
        }
        let expected = self.named(machine, &recipe.name)?;
        let (a, b) = (&recipe.key, &expected.key);
        if a.graph != b.graph {
            return Err("graph or shape changed".into());
        }
        if a.structure != b.structure {
            return Err("index structure changed".into());
        }
        if a.values != b.values {
            return Err("prepared values changed".into());
        }
        if a.provider != b.provider {
            return Err("unavailable provider".into());
        }
        if a != b {
            return Err("build, target, request or resource policy changed".into());
        }
        if recipe.choices != expected.choices {
            return Err("invalid scope, operation anchors or parameters".into());
        }
        let c = &recipe.choices[0];
        let bound = match c.kind.as_str() {
            "automatic" => self.bound.clone(),
            "fused" | "distributed" => {
                let mut policy = if c.kind == "fused" {
                    MapSchedule::fused(c.width)
                } else {
                    MapSchedule::distributed(c.width)
                };
                if let Some([a, b]) = c.axes {
                    policy = policy.interchange(a, b);
                }
                self.bound.compile_map_recipe(
                    &self.identity,
                    &[(c.first, c.last, policy)],
                    machine.limit,
                )?
            }
            #[cfg(alkat_l42_joint)]
            name => {
                // Resolve on this exact binding. No cached workspace offsets
                // or unchecked provider allocation can cross the file boundary.
                self.bound.check_workspace_limit(machine.limit)?;
                let (_, create) = self
                    .bound
                    .qualification_placements()
                    .find(|(n, _)| *n == name)
                    .ok_or("placement no longer admitted")?;
                return Ok(Run {
                    bound: self.bound.clone(),
                    work: create(),
                });
            }
            #[cfg(not(alkat_l42_joint))]
            _ => return Err("unavailable placement".into()),
        };
        let work = bound.workspace_with_limit(machine.limit)?;
        Ok(Run { bound, work })
    }

    pub fn load(&self, machine: &Machine, path: &Path) -> Result<(Recipe, Run)> {
        let mut bytes = Vec::new();
        File::open(path)?.take(65537).read_to_end(&mut bytes)?;
        if bytes.len() > 65536 {
            return Err("oversized recipe".into());
        }
        let recipe: Recipe = serde_json::from_slice(&bytes)?;
        let run = self.install(machine, &recipe)?;
        Ok((recipe, run))
    }

    pub fn publish(&self, machine: &Machine, recipe: &Recipe, path: &Path) -> Result<()> {
        self.install(machine, recipe)?;
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let bytes = serde_json::to_vec_pretty(recipe)?;
        for attempt in 0..64 {
            let tmp = dir.join(format!(
                ".alkat-schedule-{}-{attempt}.part",
                std::process::id()
            ));
            let mut f = match File::create_new(&tmp) {
                Ok(f) => f,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            };
            let result = (|| -> Result<()> {
                f.write_all(&bytes)?;
                f.sync_all()?;
                drop(f);
                fs::rename(&tmp, path)?;
                #[cfg(unix)]
                File::open(dir)?.sync_all()?;
                Ok(())
            })();
            if result.is_err() {
                let _ = fs::remove_file(tmp);
            }
            return result;
        }
        Err("cannot reserve temporary recipe".into())
    }
}

#[cfg(alkat_l42_joint)]
impl Machine {
    pub(super) fn build_key(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        for field in [
            self.binary.as_str(),
            self.cpu.as_str(),
            env!("ALKAT_COMPILER"),
            env!("ALKAT_TARGET"),
            env!("ALKAT_TARGET_FEATURES"),
        ] {
            h.update((field.len() as u64).to_le_bytes());
            h.update(field);
        }
        h.finalize().into()
    }
}

/// Match portable logical choices only. Never deserialize offsets or dimensions
/// into a workspace. The current binding reconstructs every candidate.
#[cfg(alkat_l42_joint)]
pub(super) fn portfolio_ticket(
    group: &serde_json::Value,
    plan: &alkat::model::tensor::neural::Portfolio<'_>,
    choice: &alkat::model::tensor::neural::Alternative,
) -> Result<serde_json::Value> {
    let t = plan.ticket(choice)?;
    let id = t.identity;
    Ok(
        json!({"schema":2,"identity":[id.graph,id.structure,id.values],"bank":group["bank"],
        "binary":group["binary"],"target":group["target"],"context":t.context,
        "recipe":beam::recipe(&choice.recipe),"workspace_bytes":choice.workspace_bytes,"packing_bytes":choice.packing_bytes}),
    )
}

#[cfg(alkat_l42_joint)]
pub(super) fn portfolio_lookup(
    group: &serde_json::Value,
    plan: &alkat::model::tensor::neural::Portfolio<'_>,
    rows: &[serde_json::Value],
) -> Result<alkat::model::tensor::neural::Installation> {
    let mut ticket = plan.ticket(plan.direct())?;
    let mut entries = rows.iter().filter(|r| {
        r["context"] == json!(ticket.context)
            && r["identity"] == group["identity"]
            && r["bank"] == group["bank"]
    });
    let entry = entries.next().ok_or("missing portfolio ticket")?;
    if entries.next().is_some() {
        return Err("ambiguous portfolio ticket".into());
    }
    let choice = plan
        .alternatives()
        .iter()
        .find(|c| beam::recipe(&c.recipe) == entry["recipe"])
        .ok_or("unavailable portfolio recipe")?;
    if *entry != portfolio_ticket(group, plan, choice)? {
        return Err("stale portfolio ticket".into());
    }
    ticket.choice = choice.clone();
    Ok(plan.replay(&ticket)?)
}

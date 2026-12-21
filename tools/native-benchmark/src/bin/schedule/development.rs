//! Dedicated CPU training receipts. The historical pilots and the Slurm
//! qualification protocol have separate commands and are never inputs.
use super::*;

#[cfg(alkat_l42_joint)]
#[path = "development_joint.rs"]
mod joint;

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Case {
    request: Request,
    extra: usize,
    take: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    anchor: Option<usize>,
}

fn development_cpu() -> Result<usize> {
    let host = fs::read_to_string("/proc/sys/kernel/hostname")?;
    let status = fs::read_to_string("/proc/self/status")?;
    let cpu: usize = status
        .lines()
        .find_map(|s| s.strip_prefix("Cpus_allowed_list:"))
        .ok_or("missing affinity")?
        .trim()
        .parse()?;
    if host.trim() != "cn-h200"
        || std::env::var_os("SLURM_JOB_ID").is_some()
        || !fs::read_to_string("/proc/cpuinfo")?.contains("AuthenticAMD")
        || !cfg!(alkat_l42_joint)
        || cfg!(feature = "allocation-preflight")
    {
        return Err("development timing requires one pinned AMD CPU on standalone cn-h200".into());
    }
    Ok(cpu)
}

pub(super) fn run(action: &str, args: &[String], machine: &Machine) -> Result<()> {
    let scale = action == "corpus-scale";
    let cmd = args.first().ok_or("missing development command")?.as_str();
    let cpu = (action == "corpus-development"
        || scale && matches!(cmd, "scan" | "measure" | "rank"))
    .then(development_cpu)
    .transpose()?;
    if !matches!(args,[cmd] if cmd=="plans" && (scale || action=="corpus-audit") || cmd=="measure" && cpu.is_some()
            || scale && cfg!(alkat_l42_joint) && matches!(cmd.as_str(),"choices"|"scan"))
        && !matches!(args,[cmd,_,_] if cmd=="rank" && action!="corpus-audit" && cfg!(alkat_l42_joint))
        && !matches!(args,[cmd,_,_] if scale && cmd=="predict" && cfg!(alkat_l42_joint))
    {
        return Err("expected plans, measure or rank ARTIFACT DIGEST".into());
    }
    if machine.evaluations != 1024 || machine.limit != 67108864 {
        return Err("unknown development request".into());
    }
    #[cfg(alkat_l42_joint)]
    let student = joint::student(args, machine, scale);
    for line in std::io::stdin().lock().lines() {
        let case: Case = serde_json::from_str(&line?)?;
        if !matches!(case.extra, 0 | 4096 | 65536 | 16777216)
            || (!case.take.is_empty()
                && cmd != "measure"
                && !(scale && matches!(cmd, "plans" | "scan")))
            || case.anchor.is_some() && !(scale && matches!(cmd, "rank" | "predict"))
            || scale
                && (!matches!(
                    case.request.family.as_str(),
                    "chain" | "design_observed2" | "design_panel2"
                ) || case.request.parameters < 7
                    || case.request.rows <= 128)
            || !scale && case.request.family == "chain"
        {
            return Err("invalid measurement subset".into());
        }
        let mut deps = Value::Null;
        let bound = case.request.inspect(Some(&mut deps))?;
        let states = [
            bank(bound.dimension(), false),
            bank(bound.dimension(), true),
        ]
        .concat();
        let mut reference = Run {
            bound: bound.clone(),
            work: bound.workspace_with_limit(machine.limit)?,
        };
        let expected = reference.outputs(&states)?;
        let id = bound.schedule_identity()?;
        let mut record = json!({"schema":if scale {2} else {1},"case":case,"binary":machine.binary,"cpu":cpu,
            "joint":cfg!(alkat_l42_joint),"audit":cfg!(feature="allocation-preflight"),
            "action":action,"dependencies":deps,"identity":[id.graph,id.structure,id.values],
            "bank":digest(states.iter().flatten().map(|v|v.to_bits())),"output":digest(expected.iter().copied())});
        if scale {
            record["mode"] = json!(cmd);
        }
        #[cfg(alkat_l42_joint)]
        joint::execute(
            &mut record,
            &case,
            &bound,
            machine,
            (&states, &expected),
            student.as_ref(),
        )?;
        #[cfg(not(alkat_l42_joint))]
        let _ = &mut record;
        println!("{record}");
    }
    Ok(())
}

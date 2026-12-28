//! Untimed search and trainer parity receipts in the joint qualification build.
use super::*;
use alkat::model::tensor::{QualificationDemand, QualificationQuery, neural};
use std::io::Read;

pub(super) fn recipe(r: &neural::Recipe) -> serde_json::Value {
    use neural::Recipe::*;
    let name = |kernel: &neural::RowKernel| {
        if matches!(kernel, neural::RowKernel::Grid(_)) {
            let (tile, dots, panel) = kernel.shape();
            json!(format!("grid-{tile}-{dots}-{panel}"))
        } else {
            json!(kernel.name())
        }
    };
    match r {
        Materialized => json!({"placement":"materialized"}),
        Ordered => json!({"placement":"ordered"}),
        ForwardTiles => json!({"placement":"forward_tiles"}),
        Joint(width) => json!({"placement":"joint","width":width}),
        Folded => json!({"placement":"folded"}),
        Structural => json!({"placement":"structural"}),
        Indexed { node, order } => {
            json!({"placement":"indexed","node":node,"order":order.name()})
        }
        Shared(policy) => json!({"placement":"shared","policy":policy.name()}),
        SharedLoop(policy, kernel) => {
            json!({"placement":"shared","policy":policy.name(),"kernel":name(kernel)})
        }
        Traversal {
            first,
            last,
            width,
            distributed,
            interchange,
        } => {
            json!({"placement":"traversal","first":first,"last":last,"width":width,"distributed":distributed,"interchange":interchange})
        }
        Rows(storage, kernel) => {
            use neural::StructuralStorage::*;
            let (mode, saved) = match storage {
                Direct => ("direct", None),
                SeedOnly => ("seed_only", None),
                Regenerate => ("regenerate", None),
                Prefix(n) => ("prefix", Some(*n)),
                Retain => ("retain", None),
            };
            json!({"placement":"rows","storage":mode,"prefix":saved,"kernel":name(kernel)})
        }
        Maps(spans) => json!({"placement":"maps","spans":spans}),
    }
}

pub(super) fn run(
    action: &str,
    name: &str,
    args: &[String],
    fixture: &Fixture,
    machine: &Machine,
) -> Result<()> {
    let [page, l2, rest @ ..] = args else {
        return Err("expected PAGE_BYTES L2_BYTES".into());
    };
    let target = neural::Target {
        build: machine.build_key(),
        page_bytes: page.parse()?,
        l2_bytes: l2.parse()?,
    };
    let key = target
        .key()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    if action == "beam-key" && rest.is_empty() {
        println!("{key}");
        return Ok(());
    }
    if action != "beam" || !(1..=2).contains(&rest.len()) {
        return Err("expected beam FIXTURE PAGE_BYTES L2_BYTES WEIGHTS [CHECKS]".into());
    }
    let limit = rest
        .get(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(neural::MAX_CHECKS)
        .min(neural::MAX_CHECKS);
    let demand = QualificationDemand {
        query: QualificationQuery::ValueAndVjp,
        evaluations: machine.evaluations,
        contexts: 1,
        reports: 0,
        minimum_gain: 0.,
        workspace_limit: Some(machine.limit),
        candidate_limit: limit,
    };
    let mut bytes = vec![];
    if let Ok(file) = File::open(&rest[0])
        && file
            .take(neural::FILE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .is_err()
    {
        bytes.clear();
    }
    let result = neural::plan(&fixture.bound, demand, target, &bytes)?;
    let mut selected = Run {
        bound: result.bound,
        work: result.workspace,
    };
    let mut reference = Run::reference(name, machine.limit)?;
    let mut digests = vec![];
    for held_out in [false, true] {
        let states = bank(selected.bound.dimension(), held_out);
        let actual = selected.outputs(&states)?;
        if actual != reference.outputs(&states)? {
            return Err("beam changed value or VJP".into());
        }
        digests.push(digest(actual));
    }
    let stages: Vec<_> = result
        .stages
        .iter()
        .map(|s| {
            json!({
                "anchor":s.anchor, "phase":s.phase, "A32":s.algorithm, "S64":s.schedule.as_slice(),
                "coefficients":s.coefficients
            })
        })
        .collect();
    let trials: Vec<_> = result
        .costs
        .iter()
        .map(|(r, t)| json!({"recipe":recipe(r),"ns":t}))
        .collect();
    let skipped: Vec<_> = result
        .rejected
        .iter()
        .map(|(r, reason)| json!({"recipe":recipe(r),"reason":reason}))
        .collect();
    println!(
        "{}",
        json!({
            "schema":1,"terms":neural::TERMS,"fixture":name,"binding":fixture.key(machine),"target":key,
            "page_bytes":target.page_bytes,"l2_bytes":target.l2_bytes,
            "check_limit":limit,"checked":trials.len() + skipped.len(),
            "weights_sha256":format!("{:x}",Sha256::digest(&bytes)),
            "selected":recipe(&result.selected),"predicted_ns":result.costs.get(&result.selected),
            "trials":trials,"skipped":skipped,"truncated":result.truncated,"fallback":result.fallback,
            "stages":stages,"output_sha256":digests
        })
    );
    Ok(())
}

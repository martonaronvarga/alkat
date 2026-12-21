//! Expanded candidate measurement and cold-path replay of a compact student.
use super::*;
use alkat::model::tensor::{QualificationDemand, QualificationQuery, neural};
use neural::{Portfolio, Recipe as Schedule, RowKernel, Sharing};
use policy::portfolio::{graph_features, placement_features};

const WIDTH: usize = 40;
const HIDDEN: usize = 16;
const ROUNDS: usize = 7;
const MIN_NS: u128 = 1_000_000;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Student {
    schema: usize,
    target: String,
    calls: usize,
    center: Vec<f64>,
    scale: Vec<f64>,
    hidden: Vec<Vec<f64>>,
    bias: Vec<f64>,
    out: Vec<f64>,
    intercept: f64,
    margin: f64,
    domain: [usize; 4],
    training: String,
}

fn key(m: &Machine) -> String {
    format!("{:x}", Sha256::digest(m.build_key()))
}

impl Student {
    fn load(path: &Path, digest: &str, m: &Machine, schema: usize) -> Option<Self> {
        use std::io::Read;
        let mut bytes = Vec::new();
        File::open(path)
            .ok()?
            .take(65537)
            .read_to_end(&mut bytes)
            .ok()?;
        if bytes.len() > 65536 || format!("{:x}", Sha256::digest(&bytes)) != digest {
            return None;
        }
        let s: Self = serde_json::from_slice(&bytes).ok()?;
        let valid =
            |v: &[f64], n| v.len() == n && v.iter().all(|x| x.is_finite() && x.abs() <= 1e4);
        (s.schema == schema
            && s.target == key(m)
            && s.calls == m.evaluations
            && s.training.len() == 64
            && s.training.bytes().all(|c| c.is_ascii_hexdigit())
            && (0.0..=10.).contains(&s.margin)
            && valid(&s.center, WIDTH)
            && valid(&s.scale, WIDTH)
            && s.scale.iter().all(|&x| x >= 1e-6)
            && valid(&s.bias, HIDDEN)
            && valid(&s.out, HIDDEN)
            && valid(&[s.intercept], 1)
            && s.hidden.len() == HIDDEN
            && s.hidden.iter().all(|v| valid(v, WIDTH)))
        .then_some(s)
    }
    fn score(&self, x: &[usize; WIDTH]) -> Option<f64> {
        let [lo, hi, min, max] = self.domain;
        if !(lo..=hi).contains(&x[0]) || !(min..=max).contains(&x[1]) {
            return None;
        }
        let mut y = self.intercept;
        let row: [f64; WIDTH] =
            std::array::from_fn(|i| ((x[i] as f64).ln_1p() - self.center[i]) / self.scale[i]);
        for ((w, b), o) in self.hidden.iter().zip(&self.bias).zip(&self.out) {
            let v = w.iter().zip(&row).fold(*b, |a, (w, x)| a + w * x);
            y += o * v.max(0.);
        }
        (y.is_finite() && y.abs() <= 32.).then_some(y)
    }
}

pub(super) fn student(args: &[String], m: &Machine, scale: bool) -> Option<Option<Student>> {
    matches!(args[0].as_str(), "rank" | "predict")
        .then(|| Student::load(Path::new(&args[1]), &args[2], m, if scale { 2 } else { 1 }))
}

fn vector(
    g: &neural::PhysicalGraph,
    p: &neural::PhysicalPlacement,
    c: &neural::Alternative,
    extra: usize,
) -> [usize; WIDTH] {
    let (sharing, kernel) = match c.recipe {
        Schedule::Shared(s) => (Some(s), RowKernel::Fixed),
        Schedule::SharedLoop(s, k) => (Some(s), k),
        Schedule::Rows(_, k) => (None, k),
        _ => (None, RowKernel::Fixed),
    };
    let w = p.work.unwrap_or_default();
    [
        g.shape[0],
        g.parameters,
        g.columns,
        g.readers,
        g.maps,
        g.elementary_maps,
        g.offset as usize,
        g.tanh as usize,
        g.square as usize,
        g.scale as usize,
        g.negative as usize,
        g.square_sum as usize,
        g.prior as usize,
        g.weight as usize,
        g.gather_runs,
        g.adjacent_repeats,
        c.workspace_bytes,
        c.packing_bytes,
        p.tile_rows,
        p.prefix_tail,
        p.tail_rows,
        p.dots,
        p.panel,
        p.panel_tail,
        p.design_reads,
        p.pack_elements,
        w.predictions,
        w.saved,
        w.read,
        w.replayed,
        w.seed_only as usize,
        (sharing == Some(Sharing::Common)) as usize,
        (sharing == Some(Sharing::Tile)) as usize,
        (sharing == Some(Sharing::Region)) as usize,
        (sharing == Some(Sharing::Separate)) as usize,
        (kernel == RowKernel::Narrow) as usize,
        (kernel == RowKernel::Blocked) as usize,
        (kernel == RowKernel::Packed) as usize,
        p.work.is_none() as usize,
        extra,
    ]
}

fn select(
    model: Option<&Student>,
    rows: &[[usize; WIDTH]],
    direct: usize,
) -> (usize, Option<Vec<f64>>, &'static str) {
    let Some(s) = model else {
        return (direct, None, "invalid artifact");
    };
    let Some(ys) = rows.iter().map(|x| s.score(x)).collect::<Option<Vec<_>>>() else {
        return (direct, None, "unsupported input");
    };
    let mut best = direct;
    for (i, &y) in ys.iter().enumerate() {
        if y < ys[best] {
            best = i
        }
    }
    if ys[direct] - ys[best] <= s.margin {
        (direct, Some(ys), "abstain")
    } else {
        (best, Some(ys), "student")
    }
}

fn sample(trials: &mut [Trial], states: &[Vec<f64>], scan: bool) -> Result<()> {
    let min_ns = if scan { 200_000 } else { MIN_NS };
    for round in 0..if scan { 5 } else { ROUNDS } {
        for j in 0..trials.len() {
            let i = if round % 2 == 0 {
                j
            } else {
                trials.len() - 1 - j
            };
            let t = &mut trials[i];
            loop {
                let reps = t.timer.repeats;
                let start = Instant::now();
                Trial::batch(&mut t.run, &mut t.grad, states, reps)?;
                let ns = start.elapsed().as_nanos();
                let entry = json!({"ns":ns,"calls":states.len()*reps,"round":round,"order":j});
                let done = ns >= min_ns;
                let field = if done { "blocks" } else { "warmup" };
                t.row[field]
                    .as_array_mut()
                    .ok_or("missing blocks")?
                    .push(entry);
                if done {
                    break;
                }
                if reps >= 1 << 20 || ns == 0 {
                    return Err("invalid calibration".into());
                }
                let next = (reps as u128 * (min_ns * 5 / 4)).div_ceil(ns);
                t.timer.repeats = usize::try_from(next)?.clamp(reps + 1, reps * 64);
            }
        }
    }
    Ok(())
}

pub(super) fn execute(
    record: &mut Value,
    case: &Case,
    bound: &BoundProgram,
    m: &Machine,
    bank: (&[Vec<f64>], &[u64]),
    student: Option<&Option<Student>>,
) -> Result<()> {
    let timed = !record["cpu"].is_null();
    let scale = record["schema"] == 2;
    let target = neural::Target {
        build: m.build_key(),
        page_bytes: 4096,
        l2_bytes: 1048576,
    };
    let request = neural::Request {
        scope: neural::Scope::WithIncumbent,
        extra_limit: case.extra,
        target,
        demand: QualificationDemand {
            query: QualificationQuery::ValueAndVjp,
            evaluations: m.evaluations,
            contexts: 1,
            reports: 0,
            minimum_gain: 0.,
            workspace_limit: Some(m.limit),
            candidate_limit: if scale { 256 } else { 64 },
        },
    };
    let start = timed.then(Instant::now);
    let discover_plan = || {
        if scale {
            Portfolio::lattice(bound, request)
        } else {
            Portfolio::expanded(bound, request)
        }
    };
    let plan = discover_plan()?;
    let choices = plan.alternatives();
    let direct = choices
        .iter()
        .position(|c| c == plan.direct())
        .ok_or("missing direct")?;
    let discover = start.map(|s| s.elapsed().as_nanos());
    let start = timed.then(Instant::now);
    let features = plan.physical_features()?;
    let rows: Vec<_> = choices
        .iter()
        .zip(&features.placements)
        .map(|(c, p)| vector(&features.graph, p, c, case.extra))
        .collect();
    let extraction = start.map(|s| s.elapsed().as_nanos());
    record["target"] = json!(key(m));
    record["direct"] = json!(direct);
    let anchor = case.anchor.unwrap_or(direct);
    if anchor >= choices.len() {
        return Err("unavailable fallback".into());
    }
    if scale {
        record["count"] = json!(choices.len());
    }
    record["baseline"] = json!(plan.baseline_bytes());
    record["graph"] = graph_features(&features.graph, target);
    record["discovery_ns"] = json!(discover);
    record["extraction_ns"] = json!(extraction);
    let take = if let Some(model) = student {
        let mut samples = Vec::new();
        let mut result = None;
        for _ in 0..if timed { ROUNDS } else { 1 } {
            let start = timed.then(Instant::now);
            let decision = select(model.as_ref(), &rows, anchor);
            if let Some(t) = start {
                samples.push(t.elapsed().as_nanos())
            }
            if result.as_ref().is_some_and(|prev| prev != &decision) {
                return Err("unstable student".into());
            }
            result = Some(decision);
        }
        let (index, scores, reason) = result.ok_or("missing ranking")?;
        record["rank"] =
            json!({"selected":index,"scores":scores,"reason":reason,"samples":samples});
        vec![index]
    } else if case.take.is_empty() {
        (0..choices.len()).collect()
    } else {
        if !case.take.contains(&0)
            || !case.take.contains(&direct)
            || case.take.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("invalid shortlist".into());
        }
        case.take.clone()
    };
    let mut trials = Vec::new();
    if record["mode"] == "choices" {
        record["trials"] = json!([]);
    }
    for index in take {
        let choice = choices.get(index).ok_or("illegal schedule")?;
        let physical = &features.placements[index];
        // Never subsidize another recipe's cold packing cost.
        let mut row = json!({"index":index,"recipe":beam::recipe(&choice.recipe),
                "workspace_bytes":choice.workspace_bytes,"packing_bytes":choice.packing_bytes,
                "physical":placement_features(physical),"features":rows[index].as_slice()});
        if record["mode"] == "choices" {
            record["trials"]
                .as_array_mut()
                .ok_or("missing choices")?
                .push(row);
            continue;
        }
        let fresh = (choice.packing_bytes > 0).then(discover_plan).transpose()?;
        let start = timed.then(Instant::now);
        let installed = fresh
            .as_ref()
            .unwrap_or(&plan)
            .install(choice, "checked development choice")?;
        let setup = start.map(|s| s.elapsed().as_nanos());
        row["setup_ns"] = json!(setup);
        row["blocks"] = json!([]);
        row["warmup"] = json!([]);
        let mut trial = Trial {
            row,
            run: Run {
                bound: installed.bound,
                work: installed.workspace,
            },
            grad: vec![0.; bound.dimension()],
            timer: BlockTimer {
                elapsed: Duration::ZERO,
                repeats: 1,
            },
        };
        trial.validate(bank.0, bank.1, timed, true)?;
        if trial.row["observed_work"] != trial.row["physical"]["work"] {
            return Err("unmatched physical work".into());
        }
        #[cfg(feature = "allocation-preflight")]
        {
            let cold = (choice.packing_bytes > 0).then(discover_plan).transpose()?;
            trial.row["allocation"] =
                policy::portfolio::preflight(cold.as_ref().unwrap_or(&plan), choice, bank.0)?;
        }
        trials.push(trial);
    }
    if record["mode"] == "choices" {
        return Ok(());
    }
    if timed && student.is_none() {
        sample(&mut trials, bank.0, record["mode"] == "scan")?
    }
    record["trials"] = Value::Array(trials.into_iter().map(|t| t.row).collect());
    Ok(())
}

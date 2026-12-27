//! Compare shape and its interaction in a 2 x 2 design under two random structures.
//! The companion R check passes RT, participant, shape and color on stdin.
use alkat::distributions::modeling::anova::{Anova, Factor, Integration, Term};
use alkat::{
    model::assembly::{LikelihoodRoute, SamplingRequest},
    target::LogDensityGradient,
};
use std::io::{self, BufRead};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let seed = args
        .next()
        .map(|s| s.parse::<u64>())
        .transpose()?
        .unwrap_or(20261221);
    let bank = args.next();
    if args.next().is_some() {
        return Err("expected seed and optional independent, shared or balanced bank".into());
    }
    let start = std::time::Instant::now();
    let (mut y, mut id, mut shape, mut color) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<_> = line.split_whitespace().collect();
        let [rt, person, a, b] = fields[..] else {
            return Err("expected RT, ID, shape and color".into());
        };
        y.push(rt.parse()?);
        id.push(person.parse()?);
        shape.push(a.parse()?);
        color.push(b.parse()?);
    }
    let factors = [
        Factor::Fixed(&shape),
        Factor::Fixed(&color),
        Factor::Random(&id),
    ];
    let terms = [
        Term::new(&[0]),
        Term::new(&[1]),
        Term::new(&[2]),
        Term::new(&[0, 1]),
        Term::new(&[0, 2]),
        Term::new(&[1, 2]),
    ];
    let settings = Integration {
        draws: 100_000,
        seed,
    };
    if let Some(bank) = bank {
        let mut results = Vec::new();
        for end in [4, 6] {
            let design = Anova::new(&y, &factors, &terms[..end])?;
            if bank == "balanced" {
                for model in design.balanced_log_bfs(5)? {
                    results.push(serde_json::json!({
                        "terms": model.terms, "log_bf": model.log_bf,
                        "order_difference": model.order_difference,
                    }));
                }
                continue;
            }
            let settings = Integration {
                seed: seed.wrapping_add(u64::from(end == 6)),
                ..settings
            };
            let fits = match bank.as_str() {
                "independent" => design.compare_all(5, settings)?,
                "shared" => design.compare_all_shared(5, settings)?,
                _ => return Err("expected independent, shared or balanced".into()),
            };
            // Return each marginal once. Shared ratios have paired uncertainty.
            for model in
                std::iter::once(&fits[0].denominator).chain(fits.iter().map(|fit| &fit.numerator))
            {
                results.push(serde_json::json!({
                    "terms": model.terms, "log_bf": model.log_bf, "mcse": model.mcse,
                    "ess": model.effective_draws, "max_weight": model.max_weight,
                }));
            }
        }
        println!(
            "{}",
            serde_json::json!({
                "bank": bank, "draws": if bank == "balanced" {0} else {settings.draws},
                "seed": (bank != "balanced").then_some(seed),
                "seconds": start.elapsed().as_secs_f64(), "models": results,
            })
        );
        return Ok(());
    }
    let design = Anova::new(&y, &factors, &terms)?;
    for (name, main, full) in [
        ("intercept", &[0, 1, 2][..], &[0, 1, 2, 3][..]),
        ("slopes", &[0, 1, 2, 4, 5][..], &[0, 1, 2, 3, 4, 5][..]),
    ] {
        let fit = design.compare(full, main, settings)?;
        // Keep the random structure identical when removing fixed shape.
        let reduced = design.compare(
            &main[1..],
            &[],
            Integration {
                seed: seed.wrapping_add(1),
                ..settings
            },
        )?;
        for model in [&reduced.numerator, &fit.denominator, &fit.numerator] {
            let g: Vec<_> = model
                .terms
                .iter()
                .map(|&j| [0.4, 0.2, 1.3, 0.8, 1.7, 0.15][j])
                .collect();
            // Exercise the scheduled public objective at the same physical
            // variances as the package reference, excluding the mixing priors.
            let ex = design.executable(&model.terms)?.select_likelihood()?;
            let budget = vec![[0.; 2]; g.len() + 1];
            let (f, plan) = ex.into_objective_with_plan(SamplingRequest::new(1024, &budget))?;
            let at = f.logp_grad(
                &g.iter().map(|x: &f64| x.ln()).collect::<Vec<_>>(),
                &mut vec![0.; g.len()],
            )?;
            if plan.route != LikelihoodRoute::Native
                || plan.accepted() != 1
                || (at - design.log_bf_at(&model.terms, &g)?).abs() > 1e-10
            {
                return Err("conditional evidence failed scheduled objective replay".into());
            }
            println!(
                "{name} {at} {} {} {} {}",
                model.log_bf, model.mcse, model.effective_draws, model.max_weight
            );
        }
    }
    Ok(())
}

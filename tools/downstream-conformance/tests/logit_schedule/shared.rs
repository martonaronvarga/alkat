//! Three likelihoods share a fixed design and parameter pack. Compare both
//! one product with three users and three independently authored products.
use super::*;
use alkat::{
    distributions::modeling::{
        bernoulli_logit_region_observations, normal, poisson_log_region_observations,
    },
    model::{assembly::Executable, assembly::ModelBuilder, tensor::BinaryOp, tensor::Shape},
};
use std::time::Instant;

const N: usize = 259;
const K: usize = 8;
const BUDGET: [[f64; 2]; K + 1] = [[0.; 2]; K + 1];
const ARMS: [SamplingStrategy; 4] = [
    SamplingStrategy::Authored,
    SamplingStrategy::SeparateRowsV1,
    SamplingStrategy::SharedTilesV1,
    SamplingStrategy::RetainedRowsV1,
];

fn model(repeated: bool) -> Result<Executable> {
    let mut b = ModelBuilder::new();
    let beta = b.real_vector("beta", &["a", "b", "c", "d", "e", "f", "g", "h"])?;
    for (i, &v) in beta.expressions().iter().enumerate() {
        let prior = normal(&mut b, v, 0., 1.)?;
        b.prior(&format!("prior{i}"), prior)?;
    }
    let pack = b.vector_value(&beta, Shape::new([K, 1])?)?;
    let design = (0..N * K)
        .map(|p| {
            if p % K == 0 {
                1.
            } else {
                (((p / K + 3) * (p % K + 7) * 31) % 257) as f64 / 128. - 1.
            }
        })
        .collect();
    let x = b.constant_block(Shape::new([N, K])?, design)?;
    let mut product = b.matmul(x, pack)?;
    for (i, name) in ["binary", "counts", "responses"].into_iter().enumerate() {
        if repeated && i != 0 {
            product = b.matmul(x, pack)?;
        }
        let eta = b.reshape(product, Shape::new([N])?)?;
        let mut r = b.region();
        let p = r.input("eta", Shape::new([N])?)?;
        let shift = r.constant(Shape::scalar(), vec![[-0.4, 0.1, 0.3][i]])?;
        let p = r.binary(BinaryOp::Add, p, shift)?;
        let rows = if i == 1 {
            poisson_log_region_observations(&mut r, (0..N).map(|j| (j % 4) as u64).collect(), p)?
        } else {
            bernoulli_logit_region_observations(
                &mut r,
                (0..N).map(|j| (j + i) % 3 == 0).collect(),
                p,
            )?
        };
        let sum = r.sum(rows)?;
        let factor = b.call_region(&[eta], r.compile(sum)?.bind(&[])?)?;
        b.likelihood(name, factor)?;
    }
    Ok(b.finish()?.bind().compile()?.select_posterior()?)
}

// Warm all routes and compare every position, tree depth and reported row
// before timing. A round starts at target preparation from the same compiled
// selection, and includes adaptation, sampling and the named report.
fn compare(rounds: usize) -> Result<()> {
    for repeated in [false, true] {
        let model = model(repeated)?;
        let mut reference = None;
        for round in 0..=rounds {
            for j in 0..ARMS.len() {
                let arm = ARMS[(j + round) % ARMS.len()];
                let request = SamplingRequest::new(1024, &BUDGET).with_strategy(arm);
                let start = Instant::now();
                let (target, plan) = model.clone().into_target_with_plan(request)?;
                let evidence = trajectory_and_report(target, K, N)?;
                let ns = start.elapsed().as_nanos();
                if let Some(expected) = &reference {
                    assert_eq!(expected, &evidence);
                } else {
                    reference = Some(evidence);
                }
                let mut workspace = None;
                if arm == SamplingStrategy::Authored {
                    assert_eq!(plan.route, LikelihoodRoute::Authored);
                } else {
                    assert_eq!(plan.route, LikelihoodRoute::Ordered, "{:?}", plan.decisions);
                    assert!(plan.accepted() > 0);
                    assert_eq!(plan.fallbacks(), 0);
                    let d = plan
                        .decisions
                        .iter()
                        .find(|d| d.rejection.is_none())
                        .unwrap();
                    assert_eq!(
                        d.predictor_rows,
                        Some(if arm == SamplingStrategy::SeparateRowsV1 {
                            3 * N
                        } else {
                            N
                        })
                    );
                    workspace = Some(d.workspace_bytes);
                }
                if round > 0 {
                    println!(
                        "{}",
                        serde_json::json!({
                            "products": if repeated { 3 } else { 1 }, "round": round,
                            "strategy": format!("{arm:?}"), "elapsed_ns": ns, "accepted": plan.accepted(),
                            "fallbacks": plan.fallbacks(), "workspace_bytes": workspace,
                        })
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn shared_predictors_preserve_the_authored_fit_and_named_report() -> Result<()> {
    compare(0)
}

#[test]
#[ignore = "explicit local timing study, use release mode with --nocapture"]
fn time_shared_predictors() -> Result<()> {
    compare(8)
}

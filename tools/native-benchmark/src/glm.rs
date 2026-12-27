//! Alternate public constructions of the same benchmark posterior.
use super::{AssemblyError, Input, ModelBuilder, NativeModel, normal};
use alkat::{
    distributions::modeling::{
        bernoulli_logit_region_observations, poisson_log_region_observations,
    },
    model::{
        ModelError, TransformedTarget,
        assembly::{LikelihoodPlan, LikelihoodRoute, SamplingRequest, SamplingStrategy},
        tensor::Shape,
    },
    target::EvaluationError,
};

pub(super) fn requested() -> Option<std::ffi::OsString> {
    std::env::var_os("ALKAT_BENCH_GLM_ROUTE")
        .or_else(|| std::env::var_os("ALKAT_BENCH_LOGIT_ROUTE"))
}

// Both constructors consume the same validated responses.
impl Input {
    pub(super) fn counts(&self) -> Vec<u64> {
        self.y.iter().map(|&y| y as u64).collect()
    }
    pub(super) fn binary(&self) -> Vec<bool> {
        self.y.iter().map(|&y| y == 1.).collect()
    }
}

pub(super) fn strategy(route: &str) -> Result<SamplingStrategy, AssemblyError> {
    match route {
        "region" => Ok(SamplingStrategy::Authored),
        "rows" => Ok(SamplingStrategy::Rows),
        #[cfg(alkat_l42_joint)]
        "affine" => Ok(SamplingStrategy::AffineTilesV1),
        #[cfg(alkat_l42_joint)]
        "narrow" => Ok(SamplingStrategy::NarrowTilesV1),
        _ => Err(AssemblyError::Shape),
    }
}

pub(super) fn region(name: &str, input: &Input) -> Result<NativeModel, AssemblyError> {
    let mut b = ModelBuilder::new();
    let labels: Vec<_> = (1..=input.k).map(|j| format!("beta_{j}")).collect();
    let names: Vec<_> = labels.iter().map(String::as_str).collect();
    let beta = b.real_vector("beta", &names)?;
    for (name, &p) in labels.iter().zip(beta.expressions()) {
        let term = normal(&mut b, p, 0., 2.)?;
        b.prior(&format!("{name} prior"), term)?;
    }
    let shape = Shape::new([input.k, 1])?;
    let pack = b.vector_value(&beta, shape.clone())?;
    let mut r = b.region();
    let x = r.data("X", Shape::new([input.n, input.k])?)?;
    let p = r.input("beta", shape)?;
    let eta = r.matmul(x, p)?;
    let eta = r.reshape(eta, Shape::new([input.n])?)?;
    let (label, rows) = match name {
        "logistic" => (
            "bernoulli observations",
            bernoulli_logit_region_observations(&mut r, input.binary(), eta)?,
        ),
        "poisson" => (
            "poisson observations",
            poisson_log_region_observations(&mut r, input.counts(), eta)?,
        ),
        _ => return Err(AssemblyError::Shape),
    };
    let sum = r.sum(rows)?;
    let factor = b.call_region(&[pack], r.compile(sum)?.bind(&[("X", &input.x)])?)?;
    b.likelihood(label, factor)?;
    b.compile()
}

pub(super) fn target(
    model: NativeModel,
    strategy: SamplingStrategy,
) -> Result<(TransformedTarget<NativeModel>, LikelihoodPlan), ModelError<AssemblyError>> {
    let e = model.into_executable();
    let budget = vec![[0.; 2]; e.layout().unconstrained_dimension() + 1];
    let request = SamplingRequest::new(1024, &budget).with_strategy(strategy);
    let (target, plan) = e.into_target_with_plan(request)?;
    let expected = if strategy == SamplingStrategy::Authored {
        LikelihoodRoute::Authored
    } else {
        LikelihoodRoute::Ordered
    };
    if plan.route != expected || plan.affine.len() != 1 {
        eprintln!("requested {strategy:?} but got {:?}", plan.decisions);
        return Err(ModelError::Evaluation(EvaluationError::Model(
            AssemblyError::Shape,
        )));
    }
    Ok((target, plan))
}

pub(super) fn receipt(plan: &LikelihoodPlan) -> serde_json::Value {
    serde_json::json!({
        "strategy": format!("{:?}", plan.strategy),
        "route": format!("{:?}", plan.route),
        "kernel": plan.decisions.iter().find(|d| d.rejection.is_none()).map(|d| d.kernel),
        "accepted": plan.accepted(),
        "fallbacks": plan.fallbacks()
    })
}

//! Retain both marginal and paired uncertainty for the same numerical gate.
use alkat::distributions::modeling::anova::Comparison;
use serde_json::{Value, json};

pub fn evidence(bank: &[Comparison]) -> Value {
    Value::Array(
        bank.iter()
            .map(|x| {
                let a = &x.numerator;
                let b = &x.denominator;
                json!({"terms":a.terms,"reference":b.terms,"ratio":[x.log_bf,x.mcse],
            "numerator":[a.log_bf,a.mcse,a.effective_draws,a.max_weight],
            "denominator":[b.log_bf,b.mcse,b.effective_draws,b.max_weight]})
            })
            .collect(),
    )
}

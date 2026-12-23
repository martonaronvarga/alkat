//! First derivatives on the same square roots as the value calculation.
use super::{Anova, Error, Work, finite, whiten};
use crate::modeling::{E, error};
use alkat_core::model::{
    assembly::{
        ArgumentShape, Executable, ModelBuilder, NativeReuse, NativeRules, OperationDescriptor,
        PrimitiveArgument, PrimitiveSignature, Value,
    },
    tensor::Shape,
};
use alkat_math::numeric::CompensatedSum;

struct Conditional {
    design: Anova,
    terms: Vec<usize>,
}

impl Anova {
    /// Add the conditional log Bayes factor at positive mixing variances.
    /// The inputs may be expressions, including shared parameters. Register
    /// the result once as a joint likelihood. No mixing prior is added here.
    ///
    /// # Errors
    /// Rejects invalid terms, mismatched lengths and foreign or nonscalar inputs.
    pub fn factor(&self, b: &mut ModelBuilder, terms: &[usize], g: &[Value]) -> Result<Value, E> {
        self.validate(terms).map_err(error)?;
        if g.len() != terms.len() {
            return Err(E::Shape);
        }
        for &v in g {
            if b.value_shape(v)? != Shape::scalar() {
                return Err(E::Shape);
            }
        }
        b.primitive(
            g,
            Conditional {
                design: self.clone(),
                terms: terms.to_vec(),
            },
        )
    }

    /// Assemble the conditional likelihood and independent g = r² / χ²(1)
    /// priors in variance coordinates. Positive parameters follow the given
    /// term order. Select the likelihood alone to exclude the mixing priors.
    /// Optimizing this surface does not integrate over g.
    ///
    /// # Errors
    /// Rejects an empty or malformed model or unrepresentable scale constants.
    pub fn executable(&self, terms: &[usize]) -> Result<Executable, E> {
        self.validate(terms).map_err(error)?;
        if terms.is_empty() {
            return Err(E::Shape);
        }
        let mut b = ModelBuilder::new();
        let mut g = Vec::with_capacity(terms.len());
        for &id in terms {
            let v = b.positive(&format!("g_{id}"))?.expr();
            g.push(v);
            let scale = b.constant(self.effects[id].scale)?;
            let df = b.constant(1.)?;
            let prior = crate::modeling::continuous(&mut b, v, &[df, scale], |p| {
                crate::scalar::ScaledInverseChiSquared::new(p[0], p[1])
            })?;
            b.prior(&format!("mixing_{id}"), prior)?;
        }
        let likelihood = self.factor(&mut b, terms, &g)?;
        b.likelihood("conditional_evidence", likelihood)?;
        b.finish()?.bind().compile()
    }
}

impl OperationDescriptor for Conditional {
    type Workspace = Scores;

    fn rules(&self) -> NativeRules<Self> {
        let mut rules = NativeRules::<Self>::new(
            PrimitiveSignature {
                name: "anova_conditional_log_bf",
                arguments: vec![PrimitiveArgument {
                    name: "variances",
                    shape: ArgumentShape::Vector(self.terms.len()),
                }],
                // The common improper-prior constant cancels against the reference.
                // A ratio is not a normalized observation density.
                probability: None,
            },
            |m| Scores::new(&m.design, Work::new(&m.design)),
            |m, x, g, w| {
                if x.len() != m.terms.len() || g.len() != x.len() {
                    return Err(E::Shape);
                }
                w.work.set_variances(&m.terms, x).map_err(error)?;
                let (value, residual) = m.design.conditional(&mut w.work).map_err(error)?;
                w.evaluate(&m.design, residual).map_err(error)?;
                for (&id, dst) in m.terms.iter().zip(g.iter_mut()) {
                    *dst = 0.5 * w.sums[id].total();
                }
                finite(g).map_err(error)?;
                Ok(value)
            },
        );
        let blocks = &self.design.blocks;
        rules.reuse = (blocks.q != 0 && self.terms.iter().any(|id| self.design.local.contains(id)))
            .then_some(NativeReuse {
                kernel: "anova_reuse_whitened_blocks",
                rows: blocks.n,
                extra_bytes: blocks.heads.len() * size_of::<f64>(),
                workspace: |m| Scores::new(&m.design, Work::cached(&m.design)),
            });
        rules
    }
}

struct Scores {
    work: Work,
    sums: Vec<CompensatedSum>,
    global: Vec<f64>,
    scatter: Vec<f64>,
}

impl Scores {
    fn new(model: &Anova, work: Work) -> Self {
        let (q, k) = (model.blocks.q, model.blocks.k);
        Self {
            work,
            sums: vec![CompensatedSum::default(); model.effects.len()],
            global: vec![0.; model.global.len() * (k + 1)],
            scatter: vec![0.; q * q],
        }
    }

    fn evaluate(&mut self, model: &Anova, residual: f64) -> Result<(), Error> {
        let (q, k) = (model.blocks.q, model.blocks.k);
        let df = (model.blocks.n - 1) as f64;
        let w = &mut self.work;
        self.sums.fill(CompensatedSum::default());
        self.global.fill(0.);
        // The global root includes the ridge rows, flat mean and response.
        // Include all response-only rows in the last diagonal as well.
        w.root[k * k - 1] = residual;
        let mut collect = |a: &[f64]| {
            for row in a.chunks_exact(k) {
                for (j, out) in self.global.chunks_exact_mut(k + 1).enumerate() {
                    let x = row[j + 1];
                    out[k] = x.mul_add(x, out[k]);
                    for (dst, &v) in out[..k].iter_mut().zip(row) {
                        *dst = x.mul_add(v, *dst);
                    }
                }
            }
        };
        collect(&model.blocks.tail);
        let local = model.local.iter().any(|&id| w.sd[id] != 0.);
        let width = q * (q + k);
        for (i, pattern) in model.patterns.iter().enumerate() {
            let block = &model.blocks.heads[i * width..][..width];
            if w.cache.is_empty() {
                w.prepare_block(model, i)?;
            } else {
                let saved = &w.cache[i * width..][..width];
                w.l.copy_from_slice(&saved[..q * q]);
                w.a.copy_from_slice(&saved[q * q..]);
            }
            collect(&w.a);
            if !local {
                continue;
            }
            for (row, b) in block.chunks_exact(q + k).zip(w.b.chunks_exact_mut(q)) {
                b.copy_from_slice(&row[..q]);
            }
            whiten(&w.l, &mut w.b, q);
            if pattern.count > 1 {
                self.scatter.copy_from_slice(&pattern.scatter);
                whiten(&w.l, &mut self.scatter, q);
            }
            for (j, &id) in model.local.iter().enumerate() {
                if w.sd[id] == 0. {
                    continue;
                }
                let mut norm = 0.;
                w.row.fill(0.);
                w.tmp.fill(0.);
                for r in 0..q {
                    let v = w.b[r * q + j];
                    norm = v.mul_add(v, norm);
                    for (dst, &x) in w.row.iter_mut().zip(&w.a[r * k..]) {
                        *dst = v.mul_add(x, *dst);
                    }
                    if pattern.count > 1 {
                        for (dst, &s) in w.tmp.iter_mut().zip(&self.scatter[r * q..]) {
                            *dst = v.mul_add(s, *dst);
                        }
                    }
                }
                let mut score = project(
                    model,
                    &w.root,
                    &w.sd,
                    &mut w.row,
                    norm * pattern.count as f64,
                    df,
                    None,
                );
                for &v in &w.tmp {
                    score += df * (v / residual).powi(2);
                }
                self.sums[id].add(score);
            }
        }
        for (j, (&id, cross)) in model
            .global
            .iter()
            .zip(self.global.chunks_exact_mut(k + 1))
            .enumerate()
        {
            if w.sd[id] != 0. {
                let norm = cross[k];
                self.sums[id].add(project(
                    model,
                    &w.root,
                    &w.sd,
                    &mut cross[..k],
                    norm,
                    df,
                    Some(j),
                ));
            }
        }
        Ok(())
    }
}

// For an unscaled, whitened design column v, solve R' z = [H y]' v.
// The first coordinates give ||projection_H(v)||², the last is the
// projection on the normalized penalized residual. This evaluates twice
// d log BF / dg. For a global coefficient, H_j = sqrt(g) v + e_j,
// where e_j is its unit ridge row. The components orthogonal to H of
// v and -e_j / sqrt(g) are identical, including the response projection.
// Use the smaller of the two vectors to limit subtractive cancellation.
fn project(
    model: &Anova,
    root: &[f64],
    sd: &[f64],
    cross: &mut [f64],
    norm: f64,
    df: f64,
    global: Option<usize>,
) -> f64 {
    let k = cross.len();
    let (norm, divisor) = if let Some(j) = global
        && sd[model.global[j]] * norm.sqrt() > 1.
    {
        cross.fill(0.);
        cross[j + 1] = 1.;
        (1., sd[model.global[j]])
    } else {
        for (x, &id) in cross[1..].iter_mut().zip(model.global.iter()) {
            *x *= sd[id];
        }
        (norm, 1.)
    };
    crate::multivariate::forward_solve::<true>(cross, 1, |i, j| root[j * k + i]);
    let score = cross[..k - 1].iter().fold(-norm, |s, &v| v.mul_add(v, s));
    df.mul_add(cross[k - 1].powi(2), score) / divisor / divisor
}

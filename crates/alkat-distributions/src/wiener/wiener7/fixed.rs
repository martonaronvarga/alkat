use super::*;

impl Wiener7 {
    #[cfg(test)]
    const FIXED_QUADRATURE_ORDER: usize = 25;

    pub(in crate::wiener) fn fixed_rule(order: usize) -> (&'static [f64], &'static [f64]) {
        match order {
            1 => (&GL_1_NODES, &GL_1_WTS),
            5 => (&GL_5_NODES, &GL_5_WTS),
            7 => (&GL_7_NODES, &GL_7_WTS),
            15 => (&GL_15_NODES, &GL_15_WTS),
            25 => (&GL_25_NODES, &GL_25_WTS),
            _ => (&GL_25_NODES, &GL_25_WTS),
        }
    }

    #[inline]
    pub(in crate::wiener) fn fixed_interval(
        node: f64,
        weight: f64,
        lo: f64,
        hi: f64,
    ) -> (f64, f64) {
        let width = hi - lo;
        (lo + width * node, width * weight)
    }

    fn fixed_components<const SCORES: bool>(
        &self,
        core: &Wiener7Core,
        obs: &WienerObservation,
        order: usize,
    ) -> [f64; 8] {
        let mut val = [0.0; 8];
        let mut x = [0.0; 2];

        if core.dim == 1 {
            let (nodes, weights) = Self::fixed_rule(order);
            for (&node, &weight) in nodes.iter().zip(weights.iter()) {
                let (x0, scaled_weight) =
                    Self::fixed_interval(node, weight, core.xmin[0], core.xmax[0]);
                x[0] = x0;
                let mut local = [0.0; 8];
                if SCORES {
                    Self::wiener7_integrand(core, obs, &x[..1], &mut local);
                } else {
                    local[0] =
                        Self::point_log_density(core, obs, &x[..1]).map_or(f64::NAN, f64::exp);
                }
                for (dst, v) in val[..if SCORES { 8 } else { 1 }].iter_mut().zip(local) {
                    *dst += scaled_weight * v;
                }
            }
        } else {
            let (nodes, weights) = Self::fixed_rule(order);
            for (&node0, &weight0) in nodes.iter().zip(weights.iter()) {
                let (x0, scaled_weight0) =
                    Self::fixed_interval(node0, weight0, core.xmin[0], core.xmax[0]);
                x[0] = x0;
                for (&node1, &weight1) in nodes.iter().zip(weights.iter()) {
                    let (x1, scaled_weight1) =
                        Self::fixed_interval(node1, weight1, core.xmin[1], core.xmax[1]);
                    x[1] = x1;
                    let mut local = [0.0; 8];
                    if SCORES {
                        Self::wiener7_integrand(core, obs, &x, &mut local);
                    } else {
                        local[0] =
                            Self::point_log_density(core, obs, &x).map_or(f64::NAN, f64::exp);
                    }
                    let scaled_weight = scaled_weight0 * scaled_weight1;
                    for i in 0..if SCORES { 8 } else { 1 } {
                        val[i] += scaled_weight * local[i];
                    }
                }
            }
        }

        val
    }

    pub(in crate::wiener) fn fixed_integral(
        &self,
        core: &Wiener7Core,
        obs: &WienerObservation,
        order: usize,
    ) -> [f64; 8] {
        self.fixed_components::<true>(core, obs, order)
    }

    /// Integrate only the density over the hypercube using fixed Gauss-Legendre nodes.
    #[cfg(test)]
    pub(in crate::wiener) fn eval_density_fixed(
        &self,
        core: &Wiener7Core,
        obs: &WienerObservation,
    ) -> f64 {
        self.fixed_components::<false>(core, obs, Self::FIXED_QUADRATURE_ORDER)[0]
    }

    pub(in crate::wiener) fn eval_density_fixed_order(
        &self,
        core: &Wiener7Core,
        obs: &WienerObservation,
        order: usize,
    ) -> f64 {
        self.fixed_components::<false>(core, obs, order)[0]
    }

    /// Integrate density + 5 inner-parameter gradient components with fixed Gauss-Legendre nodes.
    /// Then compute s_beta and s_tau derivatives separately.
    pub(in crate::wiener) fn eval_fused_fixed_order(
        &self,
        core: &Wiener7Core,
        obs: &WienerObservation,
        order: usize,
    ) -> Wiener7Eval {
        let val = self.fixed_integral(core, obs, order);
        let e = Self::from_integrals(val);
        if e.log_prob.is_finite()
            && e.log_prob >= f64::MIN_POSITIVE.ln()
            && e.grad_array().iter().all(|g| g.is_finite())
        {
            e
        } else {
            self.scaled_fixed(core, obs, order)
        }
    }

    /// Integrate density + 5 inner-parameter gradient components with fixed Gauss-Legendre nodes.
    /// Then compute s_beta and s_tau derivatives separately.
    #[cfg(test)]
    pub(in crate::wiener) fn eval_fused_fixed(
        &self,
        core: &Wiener7Core,
        obs: &WienerObservation,
    ) -> Wiener7Eval {
        self.eval_fused_fixed_order(core, obs, Self::FIXED_QUADRATURE_ORDER)
    }

    /// Gauss‑Legendre nodes and weights on `[0,1]` (scaled from `[-1,1]`).
    /// n: number of points.
    pub fn gauss_legendre_01(n: usize) -> (Vec<f64>, Vec<f64>) {
        crate::quadrature::gauss_legendre_01(n)
    }
}

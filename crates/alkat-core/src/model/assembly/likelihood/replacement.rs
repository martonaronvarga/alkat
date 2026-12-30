//! Opt-in substitution of checked likelihood roots with ordered replay.
use super::*;

/// A binding-specific kernel. Returns the joint value, its absolute error
/// against the exact sum of the two rounded authored roots, and an upper
/// bound on the sum of their magnitudes and the joint value's magnitude.
/// Writes scores, errors against the exact sum of the rounded cut writes,
/// and per-coordinate upper bounds on the sum of authored write magnitudes
/// plus the new score's magnitude. The law certifies admission within the cut.
#[doc(hidden)]
pub type BoundedPatternEvaluation =
    dyn Fn(&[f64], f64, &mut [f64], &mut [f64], &mut [f64]) -> Option<(f64, f64, f64)> + Send;

impl Executable {
    // Only a single, unit-seeded factor can write the replacement locals.
    // No retained expression may read that factor, even indirectly. Replaying
    // an opaque primitive on a failed attempt would be observable.
    #[cfg(alkat_l42_joint)]
    pub(super) fn primitive_cut(
        &self,
        factor: usize,
        replay_safe: fn(&PrimitiveMetadata) -> bool,
    ) -> bool {
        self.likelihood_sampling_charts()
            && self
                .retained_factors()
                .iter()
                .filter(|&&n| n == factor)
                .count()
                == 1
            && self.nodes.iter().enumerate().all(|(node, op)| {
                if self.active_nodes.as_ref().is_some_and(|mask| !mask[node]) {
                    return true;
                }
                match op {
                    Op::Parameter(_) | Op::Constant(_) => true,
                    Op::Factor { inputs, .. } => {
                        inputs
                            .iter()
                            .all(|&i| matches!(self.nodes[i], Op::Parameter(_) | Op::Constant(_)))
                            && (node == factor
                                || self
                                    .primitives
                                    .binary_search_by_key(&node, |&(n, _)| n)
                                    .is_ok_and(|i| replay_safe(&self.primitives[i].1)))
                    }
                    _ => false,
                }
            })
    }

    #[cfg(alkat_l42_joint)]
    pub(super) fn attach_primitive(
        target: &mut SamplingTarget,
        budget: &[[f64; 2]],
        factor: usize,
        kernel: Box<BoundedLikelihoodEvaluation>,
    ) {
        let model = target.model().executable();
        let Op::Factor { inputs, .. } = &model.nodes[factor] else {
            unreachable!("checked primitive")
        };
        let mut skip = vec![false; model.nodes.len()];
        skip[factor] = true;
        let mut args = vec![0.; inputs.len()];
        let mut scores = vec![0.; inputs.len()];
        let mut bounds = vec![0.; inputs.len()];
        Self::attach_cut(
            target,
            budget,
            move |model, work, point, gradient, errors| {
                let Op::Factor { inputs, start, .. } = &model.nodes[factor] else {
                    return None;
                };
                model.forward_retained(point, work, &skip)?;
                for (arg, &node) in args.iter_mut().zip(inputs.iter()) {
                    *arg = work.values[node];
                }
                scores.fill(f64::NAN);
                bounds.fill(f64::NAN);
                let (value, error) = kernel(&args, &mut scores, &mut bounds)?;
                work.values[factor] = value;
                let total = bounded_replacement_sum(
                    model,
                    work,
                    factor,
                    Enclosure::from_error(value, error)?,
                )?;
                bounded_reverse_with_locals(
                    model,
                    work,
                    gradient,
                    errors,
                    |endpoint, locals| {
                        for ((dst, &x), &err) in
                            locals[*start..].iter_mut().zip(&scores).zip(&bounds)
                        {
                            *dst = Enclosure::from_error(x, err)?.endpoint(x, endpoint);
                        }
                        Some(())
                    },
                    |_, _, _| Err(AssemblyError::Shape),
                )?;
                Some(total)
            },
        );
    }

    pub(super) fn attach_cut(
        target: &mut crate::model::TransformedTarget<crate::model::assembly::NativeModel>,
        budget: &[[f64; 2]],
        evaluate: impl FnMut(
            &Executable,
            &mut PlanWorkspace,
            &[f64],
            &mut [f64],
            &mut [f64],
        ) -> Option<(f64, f64)>
        + Send
        + 'static,
    ) {
        let model = Arc::clone(&target.model().executable);
        let state = RefCell::new((model.context_for_execution(true, false).work, evaluate));
        target.attach_isolated_likelihood(
            Box::new(move |point, gradient, errors| {
                let mut state = state.try_borrow_mut().ok()?;
                let (work, evaluate) = &mut *state;
                evaluate(&model, work, point, gradient, errors)
            }),
            budget,
        );
    }

    /// Installs a bounded pair replacement on an explicitly selected sampling target.
    /// A declined evaluation retries the original target with the original reports.
    #[doc(hidden)]
    pub fn target_with_likelihood_pair<T: 'static>(
        &self,
        root: Value,
        budget: &[[f64; 2]],
        prepare: impl FnOnce(&T) -> Option<Box<BoundedPatternEvaluation>>,
        replay_safe: impl Fn(&PrimitiveMetadata) -> bool,
    ) -> Option<crate::model::TransformedTarget<crate::model::assembly::NativeModel>> {
        if budget.len() != self.layout.unconstrained_dimension() + 1
            || budget.iter().flatten().any(|x| !x.is_finite() || *x < 0.)
            || !self.likelihood_sampling_charts()
        {
            return None;
        }
        let (cut, law) = self.likelihood_pattern::<T>(root)?;
        let [first, second] = cut.roots.as_ref() else {
            return None;
        };
        let roots = [first.node, second.node];
        let factors = self.retained_factors();
        if factors.len() > 1024
            || !factors.windows(2).any(|pair| pair == roots)
            || factors.iter().any(|&node| {
                !roots.contains(&node) && !matches!(self.nodes[node], Op::Factor { .. })
            })
            || cut.reverse_destinations.len() > 32
            || cut
                .reverse_destinations
                .iter()
                .any(|(_, out)| !matches!(self.nodes[out.node], Op::Parameter(_)))
        {
            return None;
        }

        let probe = cut.probe?;
        let mut reverse = vec![true; self.nodes.len()];
        if let Some(active) = &self.active_nodes {
            reverse.copy_from_slice(active);
        }
        for node in &cut.absorbed {
            reverse[node.node] = false;
        }
        let mut forward = reverse.clone();
        let mut retained = Vec::new();
        for (node, op) in self
            .nodes
            .iter()
            .enumerate()
            .filter(|(node, _)| reverse[*node])
        {
            match op {
                Op::Parameter(_) | Op::Constant(_) => {}
                Op::Region(call) if call.inputs.is_empty() => {
                    let Some(L::Fixed(data)) = self.regions[call.slot].likelihood_operation()
                    else {
                        return None;
                    };
                    if data.iter().any(|value| !value.is_finite()) {
                        return None;
                    }
                    // Retained scalar factors only read scalar leaves. Admit
                    // these immutable data-only regions once at construction.
                    forward[node] = false;
                }
                Op::Factor { inputs, start, .. }
                    if factors.iter().filter(|&&root| root == node).count() == 1
                        && self
                            .primitives
                            .iter()
                            .any(|(i, rule)| *i == node && replay_safe(rule)) =>
                {
                    for (index, &input) in inputs.iter().enumerate() {
                        match self.nodes[input] {
                            Op::Parameter(slot) => retained.push((slot, start + index)),
                            Op::Constant(_) => {}
                            _ => return None,
                        }
                    }
                }
                _ => return None,
            }
        }
        if retained.len() > 4096 {
            return None;
        }
        // Keep the authored probe arithmetic in forward order. Its reverse
        // contributions are part of the law's certificate for the whole cut.
        let mut pending = vec![probe];
        while let Some(node) = pending.pop() {
            if forward[node] {
                continue;
            }
            match self.nodes[node] {
                Op::Exp(a) | Op::Log(a) => pending.push(a),
                Op::Add(a, b) | Op::Multiply(a, b) => pending.extend([a, b]),
                _ => return None,
            }
            forward[node] = true;
        }
        let skip = forward.into_iter().map(|run| !run).collect::<Vec<_>>();
        let kernel = prepare(law)?;
        let mut target = self.clone().into_target().ok()?;
        let dimension = self.layout.constrained_dimension();
        let mut scores = vec![0.; dimension];
        let mut masses = vec![0.; dimension];
        let error_terms = retained.len() + cut.reverse_destinations.len() + 2;
        let factor_count = factors.len();
        Self::attach_cut(
            &mut target,
            budget,
            move |model, work, point, gradient, errors| {
                model
                    .forward_with_cut::<false, true>(point, work, &skip)
                    .ok()?;
                scores.fill(0.);
                errors.fill(0.);
                masses.fill(0.);
                let (value, error, mut mass) =
                    kernel(point, work.values[probe], &mut scores, errors, &mut masses)?;
                work.adjoints.fill(0.);
                work.gradient.fill(0.);
                let mut total = CompensatedSum::default();
                for &factor in model.retained_factors() {
                    if factor == roots[0] {
                        total.add(value);
                    } else if factor != roots[1] {
                        let term = work.values[factor];
                        mass = (mass + 2. * term.abs()).next_up();
                        total.add(term);
                        work.adjoints[factor] = 1.;
                    }
                }
                for &(slot, local) in &retained {
                    masses[slot] = (masses[slot] + 2. * work.locals[local].abs()).next_up();
                }
                model
                    .reverse
                    .apply::<true>(
                        &work.values,
                        &mut work.adjoints,
                        &work.locals,
                        &mut work.gradient,
                        Some(&reverse),
                        |_, _| Ok(()),
                    )
                    .ok()?;
                for slot in 0..dimension {
                    gradient[slot] = work.gradient[slot] + scores[slot];
                    errors[slot] = regrouping_error(errors[slot], masses[slot], error_terms)?;
                }
                Some((total.total(), regrouping_error(error, mass, factor_count)?))
            },
        );
        Some(target)
    }
}

// Bound both ordered accumulations, including compensation at the factor
// roots. The magnitude cap leaves room for all intermediate prefixes and
// corrections. The factor of 16 covers both paths and their final additions.
fn regrouping_error(error: f64, mass: f64, terms: usize) -> Option<f64> {
    if !error.is_finite() || error < 0. || !(0.0..=f64::MAX / 32.).contains(&mass) {
        return None;
    }
    let steps = 16. * (terms + 1) as f64;
    let rounding = (steps * f64::EPSILON * mass).next_up();
    Some(((error + rounding).next_up() + steps * f64::from_bits(1)).next_up())
}

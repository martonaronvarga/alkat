//! Checked cut and root remapping for eliminating one grouped effect block.
use super::{AffineOffset, LikelihoodScalar, use_counts};
use crate::model::assembly::{
    AssemblyError as E, Executable, FactorMetadata, FactorRole, ModelBuilder, NativeModel, Op,
    Value, factors::Selection,
};

/// Cold reduced builder and authored-to-reduced constrained parameter mapping.
#[doc(hidden)]
pub struct GroupedElimination {
    pub builder: ModelBuilder,
    pub parameters: Vec<Option<Value>>,
    roots: Vec<(Option<Value>, FactorMetadata)>,
}

impl GroupedElimination {
    /// Installs the law's marginal term at the original likelihood position.
    pub fn finish(mut self, marginal: Value) -> Result<NativeModel, E> {
        self.builder.index(marginal)?;
        for (root, metadata) in self.roots {
            self.builder.factors.push(root.unwrap_or(marginal).node);
            self.builder.factor_metadata.push(metadata);
        }
        self.builder.compile()
    }
}

impl Executable {
    #[doc(hidden)]
    pub fn grouped_elimination_roots(
        &self,
    ) -> Result<impl Iterator<Item = (Value, &FactorMetadata)>, E> {
        if !matches!(self.selection, Selection::All | Selection::Posterior) {
            return Err(E::Shape);
        }
        for (index, metadata) in self.factor_metadata.iter().enumerate() {
            match metadata.role() {
                FactorRole::Likelihood | FactorRole::Prior => {}
                FactorRole::Potential => return Err(E::PosteriorPotential { index }),
                FactorRole::Unclassified => return Err(E::UnclassifiedFactor { index }),
            }
        }
        Ok(self.selected_factor_entries().map(|(node, metadata)| {
            (
                Value {
                    node,
                    owner: self.owner,
                },
                metadata,
            )
        }))
    }

    /// The first operand is the event for a candidate scalar prior. Its law
    /// still has to verify that this is a normalized conditional of the event.
    #[doc(hidden)]
    pub fn direct_prior_event(&self, prior: Value) -> Option<usize> {
        if prior.owner == self.owner
            && let Some(Op::Factor { inputs, .. }) = self.nodes.get(prior.node)
            && let Some(&event) = inputs.first()
            && let Op::Parameter(slot) = self.nodes[event]
        {
            Some(slot)
        } else {
            None
        }
    }

    /// Looks up the immutable descriptor and direct scalar arguments needed by
    /// the law to qualify a location-scale prior.
    #[doc(hidden)]
    pub fn scalar_elimination_prior<T: 'static>(
        &self,
        prior: Value,
    ) -> Option<(f64, LikelihoodScalar)> {
        self.direct_prior_event(prior)?;
        let Op::Factor { inputs, .. } = &self.nodes[prior.node] else {
            return None;
        };
        let [_, center, scale] = **inputs else {
            return None;
        };
        let index = self
            .primitives
            .binary_search_by_key(&prior.node, |(node, _)| *node)
            .ok()?;
        self.primitives[index].1.descriptor::<T>()?;
        let Op::Constant(center) = self.nodes[center] else {
            return None;
        };
        let scale = match self.nodes[scale] {
            Op::Constant(scale) => LikelihoodScalar::Fixed(scale),
            Op::Parameter(slot) => {
                let block = self
                    .layout
                    .blocks()
                    .iter()
                    .find(|block| block.constrained_range() == (slot..slot + 1))?;
                LikelihoodScalar::Parameter {
                    slot,
                    chart: *block.transform(),
                }
            }
            _ => return None,
        };
        Some((center, scale))
    }

    /// Derives a reduced builder. The law must qualify the identified priors.
    #[doc(hidden)]
    pub fn grouped_elimination_builder(
        &self,
        factor: Value,
        effect_priors: &[Value],
        protected_outputs: &[Value],
    ) -> Result<GroupedElimination, E> {
        let roots = self.grouped_elimination_roots()?;
        let candidate = self.likelihood(factor).ok_or(E::Shape)?;
        let (AffineOffset::Grouped { effects, .. } | AffineOffset::GroupedSlopes { effects, .. }) =
            &candidate.predictor.offset
        else {
            return Err(E::Shape);
        };
        if effect_priors.len() != effects.len() {
            return Err(E::Shape);
        }
        for output in protected_outputs {
            if output.owner != self.owner {
                return Err(E::ForeignHandle);
            }
            if !matches!(self.nodes.get(output.node), Some(Op::Parameter(slot)) if !effects.contains(slot))
            {
                return Err(E::Shape);
            }
        }

        let mut removed = self
            .visit_grouped_score_writes(candidate, |_, _, _| {})
            .ok_or(E::Shape)?;
        let uses = use_counts(self, &self.factors, None);
        let mut retained_roots = vec![false; self.nodes.len()];
        let mut prior_roots = vec![false; self.nodes.len()];
        for (root, metadata) in roots {
            retained_roots[root.node] = root != factor;
            prior_roots[root.node] = metadata.role() == FactorRole::Prior;
        }
        let mut seen = vec![false; effects.len()];
        for &prior in effect_priors {
            if prior.owner != self.owner {
                return Err(E::ForeignHandle);
            }
            let slot = self.direct_prior_event(prior).ok_or(E::Shape)?;
            let Op::Factor { inputs, .. } = &self.nodes[prior.node] else {
                return Err(E::Shape);
            };
            // Besides the typed prior, the only effect consumer must be the
            // checked pack in the observation cut, including in the all-node view.
            if !prior_roots[prior.node]
                || uses[prior.node] != 1
                || !effects.contains(&slot)
                || uses[inputs[0]] != 2
                || std::mem::replace(&mut seen[slot - effects.start], true)
            {
                return Err(E::Shape);
            }
            retained_roots[prior.node] = false;
            removed[prior.node] = true;
        }
        let needed = self.dependencies((0..self.nodes.len()).filter(|&node| retained_roots[node]));
        let mut builder = ModelBuilder::new();
        let mut parameters = vec![None; self.layout.constrained_dimension()];
        for block in self.layout.blocks() {
            let range = block.constrained_range();
            if range == *effects {
                continue;
            }
            builder.transforms.push(*block.transform());
            for slot in range {
                let new_slot = builder.coordinates.len();
                builder.coordinates.push(self.coordinates[slot].clone());
                parameters[slot] = Some(builder.push(Op::Parameter(new_slot)));
            }
        }
        let mut remapped = vec![None; self.nodes.len()];
        for (node, op) in self.nodes.iter().enumerate() {
            remapped[node] = match op {
                Op::Parameter(slot) => parameters[*slot],
                Op::Constant(value) if needed[node] => Some(builder.constant(*value)?),
                Op::Constant(_) => None,
                _ if needed[node] && !removed[node] => {
                    Some(self.retain_elimination_node(&mut builder, node, &remapped)?)
                }
                _ if removed[node] => None,
                // The authored all-node evaluator observes unattached operations.
                _ => return Err(E::Shape),
            };
            if needed[node] && remapped[node].is_none() {
                return Err(E::Shape);
            }
        }
        let mut roots = Vec::new();
        for (&node, metadata) in self.factors.iter().zip(&self.factor_metadata) {
            if node == factor.node || retained_roots[node] {
                roots.push((remapped[node], metadata.clone()));
            }
        }
        Ok(GroupedElimination {
            builder,
            parameters,
            roots,
        })
    }

    fn retain_elimination_node(
        &self,
        builder: &mut ModelBuilder,
        node: usize,
        remapped: &[Option<Value>],
    ) -> Result<Value, E> {
        let value = |node: usize| remapped[node].ok_or(E::Shape);
        let args = |inputs: &[usize]| {
            inputs
                .iter()
                .map(|&i| value(i))
                .collect::<Result<Vec<_>, _>>()
        };
        match &self.nodes[node] {
            Op::Add(a, b) => builder.add(value(*a)?, value(*b)?),
            Op::Multiply(a, b) => builder.multiply(value(*a)?, value(*b)?),
            Op::Exp(input) => builder.exp(value(*input)?),
            Op::Log(input) => builder.log(value(*input)?),
            Op::Region(call) if call.preparation.is_none() => {
                let result =
                    builder.call_region(&args(&call.inputs)?, self.regions[call.slot].clone())?;
                if let Op::Region(remapped) = &mut builder.nodes[result.node] {
                    remapped.parameter_pack = call.parameter_pack;
                }
                Ok(result)
            }
            Op::Factor {
                inputs, callback, ..
            } => {
                let primitive = self
                    .primitives
                    .binary_search_by_key(&node, |&(i, _)| i)
                    .ok()
                    .map(|i| &self.primitives[i].1);
                let primal = self
                    .primals
                    .binary_search_by_key(&node, |&(i, _)| i)
                    .ok()
                    .map(|i| self.primals[i].1);
                let result = builder.custom_erased_node(
                    &args(inputs)?,
                    self.callbacks[*callback].clone(),
                    primal,
                )?;
                if let Some(primitive) = primitive {
                    builder.primitives.push((result.node, primitive.clone()));
                }
                if let Ok(i) = self
                    .generated_primals
                    .binary_search_by_key(&node, |&(i, _)| i)
                {
                    builder
                        .generated_primals
                        .push((result.node, self.generated_primals[i].1.clone()));
                }
                if let Ok(i) = self.batch_rules.binary_search_by_key(&node, |&(i, _, _)| i) {
                    let (_, count, factory) = &self.batch_rules[i];
                    builder
                        .batch_rules
                        .push((result.node, *count, factory.clone()));
                }
                Ok(result)
            }
            _ => Err(E::Shape),
        }
    }
}

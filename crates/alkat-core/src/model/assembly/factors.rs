//! Statistical factor declarations and explicit, consuming graph selections.
use super::{AssemblyError, Executable, ModelBuilder, Op, Value};
use std::collections::HashSet;

/// Declared statistical meaning. This is a caller contract, not a proof that a
/// custom callback is normalized or that a posterior is proper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactorRole {
    /// Generic `factor` calls have no inferred statistical interpretation.
    Unclassified,
    /// Observational likelihood term, including its stated normalizing terms.
    Likelihood,
    /// Prior density relative to the model's declared parameter measure.
    Prior,
    /// Arbitrary penalty/log potential, without an automatic prior interpretation.
    Potential,
}
/// Cold, immutable factor metadata in declaration order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactorMetadata {
    name: Option<String>,
    role: FactorRole,
}
impl FactorMetadata {
    pub(super) fn unclassified() -> Self {
        Self {
            name: None,
            role: FactorRole::Unclassified,
        }
    }
    /// Declared label; generic factors have no label.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
    /// Declared statistical interpretation.
    pub fn role(&self) -> FactorRole {
        self.role
    }
}
impl ModelBuilder {
    /// Adds a named likelihood term. A term can represent an observation or a
    /// joint data block; the name alone does not declare a leave-out unit.
    /// # Errors
    /// Rejects foreign handles and empty or duplicate factor names before mutation.
    pub fn likelihood(&mut self, name: &str, factor: Value) -> Result<(), AssemblyError> {
        self.named_factor(name, factor, FactorRole::Likelihood)
    }
    /// Adds a named prior density in the physical parameter measure.
    /// # Errors
    /// Rejects foreign handles and empty or duplicate names before mutation.
    pub fn prior(&mut self, name: &str, factor: Value) -> Result<(), AssemblyError> {
        self.named_factor(name, factor, FactorRole::Prior)
    }
    /// Adds a named arbitrary penalty/potential, without claiming it is a prior.
    /// # Errors
    /// Rejects foreign handles and empty or duplicate names before mutation.
    pub fn potential(&mut self, name: &str, factor: Value) -> Result<(), AssemblyError> {
        self.named_factor(name, factor, FactorRole::Potential)
    }
    fn named_factor(
        &mut self,
        name: &str,
        factor: Value,
        role: FactorRole,
    ) -> Result<(), AssemblyError> {
        let node = self.index(factor)?;
        if name.is_empty() {
            return Err(AssemblyError::Name);
        }
        let name = self.qualified_name(name);
        if self.factor_metadata.iter().any(|f| f.name() == Some(&name)) {
            return Err(AssemblyError::Name);
        }
        self.factors.push(node);
        self.factor_metadata.push(FactorMetadata {
            name: Some(name),
            role,
        });
        Ok(())
    }
}
#[derive(Debug, Clone)]
pub(super) enum Selection {
    All,
    Likelihood,
    LikelihoodFactors(Vec<bool>),
    Prior,
    Global,
    Posterior,
}
impl Selection {
    fn includes(&self, index: usize, role: FactorRole) -> bool {
        match self {
            Self::All | Self::Posterior => true,
            Self::Likelihood => role == FactorRole::Likelihood,
            Self::LikelihoodFactors(selected) => selected[index] && role == FactorRole::Likelihood,
            Self::Prior => role == FactorRole::Prior,
            Self::Global => matches!(role, FactorRole::Prior | FactorRole::Potential),
        }
    }
}
impl Executable {
    /// Metadata for all declared factors, including terms excluded by a selection.
    /// Names do not become generated Rust identifiers.
    pub fn factors(&self) -> &[FactorMetadata] {
        &self.factor_metadata
    }

    /// Metadata for the active sum, preserving declared term order.
    pub fn selected_factors(&self) -> impl Iterator<Item = &FactorMetadata> {
        self.selected_factor_entries().map(|(_, factor)| factor)
    }

    pub(super) fn selected_factor_entries(&self) -> impl Iterator<Item = (usize, &FactorMetadata)> {
        self.factors
            .iter()
            .copied()
            .zip(&self.factor_metadata)
            .enumerate()
            .filter_map(|(index, (node, factor))| {
                self.selection
                    .includes(index, factor.role)
                    .then_some((node, factor))
            })
    }
    pub(super) fn retained_factors(&self) -> &[usize] {
        self.active_factors.as_deref().unwrap_or(&self.factors)
    }
    /// Restores the complete generic sum, including unclassified factors and
    /// potentials. This declares no likelihood or posterior interpretation.
    pub fn select_all(mut self) -> Self {
        self.active_nodes = None;
        self.active_factors = None;
        self.identity = super::next_value_owner();
        self.selection = Selection::All;
        self
    }

    /// Keeps only explicitly declared likelihood factors, consuming the model
    /// without copying its data or callbacks. Prior and potential factors are
    /// excluded deliberately. Unclassified factors are errors, never guessed.
    /// Declarations and graph storage are retained, so selecting another view
    /// later does not rebuild the graph or lose the excluded terms.
    /// Parameter coordinates/layout are retained, including any parameter that
    /// becomes unidentified after selection. Use `into_objective` to compose it.
    /// # Errors
    /// Rejects unclassified terms or a selection with no likelihood factors.
    pub fn select_likelihood(self) -> Result<Self, AssemblyError> {
        self.select(Selection::Likelihood)
    }

    /// Selects complete named likelihood terms in declaration order. Shared
    /// graph inputs are retained and each selected registration counts once,
    /// even when multiple names refer to the same expression.
    /// # Errors
    /// Rejects empty selections, repeated, unknown or non-likelihood names,
    /// and graphs with unclassified terms.
    pub fn select_likelihood_factors(self, names: &[&str]) -> Result<Self, AssemblyError> {
        let mut pending: HashSet<_> = names.iter().copied().collect();
        if pending.len() != names.len() {
            return Err(AssemblyError::Name);
        }
        let selected = self
            .factor_metadata
            .iter()
            .map(|factor| {
                factor.role == FactorRole::Likelihood
                    && factor.name().is_some_and(|name| pending.remove(name))
            })
            .collect();
        if !pending.is_empty() {
            return Err(AssemblyError::Name);
        }
        self.select(Selection::LikelihoodFactors(selected))
    }

    /// Keeps only explicitly declared prior factors, without guessing the meaning
    /// of unclassified terms or potentials. Preserves all declarations and
    /// coordinates, including coordinates not constrained by the selected prior.
    ///
    /// Use `into_objective` for the prior function composed with the charts, or
    /// explicitly `into_target` for its density in sampler coordinates. Only the
    /// latter adds the chart Jacobian. This does not prove normalization or
    /// propriety, and does not marginalize likelihood-only parameters.
    /// # Errors
    /// Rejects unclassified terms or a selection with no prior factors.
    pub fn select_prior(self) -> Result<Self, AssemblyError> {
        self.select(Selection::Prior)
    }

    /// Selects the complement of the declared likelihood for an additive
    /// objective. Includes priors and arbitrary potentials in declaration
    /// order, without assigning a posterior interpretation to the latter.
    /// # Errors
    /// Rejects unclassified terms and an empty complement.
    pub fn select_global_factors(self) -> Result<Self, AssemblyError> {
        self.select(Selection::Global)
    }

    /// Keeps the declared likelihood and prior factors. Arbitrary potentials and
    /// unclassified factors are errors rather than implied prior densities.
    /// Use `into_target` for sampling, or `into_objective` for a declared-measure
    /// MAP objective. Neither selection proves posterior propriety.
    /// # Errors
    /// Rejects unclassified factors, arbitrary potentials or an empty sum.
    pub fn select_posterior(self) -> Result<Self, AssemblyError> {
        self.select(Selection::Posterior)
    }

    fn select(mut self, selection: Selection) -> Result<Self, AssemblyError> {
        for (index, factor) in self.factor_metadata.iter().enumerate() {
            if factor.role == FactorRole::Unclassified {
                return Err(AssemblyError::UnclassifiedFactor { index });
            }
            if matches!(selection, Selection::Posterior) && factor.role == FactorRole::Potential {
                return Err(AssemblyError::PosteriorPotential { index });
            }
        }
        let factors: Vec<_> = self
            .factors
            .iter()
            .zip(&self.factor_metadata)
            .enumerate()
            .filter_map(|(index, (node, factor))| {
                selection.includes(index, factor.role).then_some(*node)
            })
            .collect();
        if factors.is_empty() {
            return Err(AssemblyError::Empty);
        }
        let active = self.dependencies(factors.iter().copied());
        self.active_factors = Some(factors);
        self.identity = super::next_value_owner();
        self.selection = selection;
        self.active_nodes = Some(active);
        Ok(self)
    }

    pub(super) fn dependencies(&self, roots: impl IntoIterator<Item = usize>) -> Vec<bool> {
        let mut active = vec![false; self.nodes.len()];
        for root in roots {
            active[root] = true;
        }
        for (i, op) in self.nodes.iter().enumerate().rev() {
            if !active[i] {
                continue;
            }
            match op {
                Op::Add(a, b) | Op::Multiply(a, b) => {
                    active[*a] = true;
                    active[*b] = true;
                }
                Op::Exp(a) | Op::Log(a) => active[*a] = true,
                Op::Region(call) => {
                    for input in &call.inputs {
                        active[*input] = true;
                    }
                }
                Op::Factor { inputs, .. } => {
                    for input in inputs {
                        active[*input] = true;
                    }
                }
                Op::Parameter(_) | Op::Constant(_) => {}
            }
        }
        active
    }
}

impl super::NativeModel {
    pub fn select_all(self) -> Self {
        self.into_executable().select_all().into_native_model()
    }
    pub fn select_likelihood(self) -> Result<Self, AssemblyError> {
        Ok(self
            .into_executable()
            .select_likelihood()?
            .into_native_model())
    }
    pub fn select_prior(self) -> Result<Self, AssemblyError> {
        Ok(self.into_executable().select_prior()?.into_native_model())
    }
    pub fn select_posterior(self) -> Result<Self, AssemblyError> {
        Ok(self
            .into_executable()
            .select_posterior()?
            .into_native_model())
    }
}

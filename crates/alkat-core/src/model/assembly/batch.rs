//! Explicit primitive rules and checked affine row maps supply batch reports.
use super::{AssemblyError, NativeModel, Op};
use std::cell::RefCell;

/// Local batch coordinate, not a globally unique observation ID or a marginal
/// leave-out specification. Callers must align study IDs across fitted models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchUnit {
    /// Named likelihood factor in original declaration order.
    pub factor: String,
    /// Zero-based entry within the factor's batch rule.
    pub row: usize,
}
struct Workspace {
    parameters: Vec<f64>,
    chart: Vec<f64>,
    values: Vec<f64>,
}
enum Rows {
    Primitive {
        root: usize,
        rule: usize,
    },
    Region {
        slot: usize,
        node: usize,
        count: usize,
    },
}
/// Native batch likelihood reporting, separate from the hot gradient loop.
/// A declared rule or checked affine row map defines each entry, such as a
/// conditional row or an entire marginalized group.
pub struct BatchLikelihood {
    model: NativeModel,
    units: Vec<BatchUnit>,
    roots: Vec<(Rows, usize)>,
    workspace: RefCell<Workspace>,
}
impl NativeModel {
    /// Selects the likelihood and reports declared batch rules or checked
    /// affine rows in factor and row order. Excludes priors, arbitrary
    /// potentials and chart Jacobians.
    /// # Errors
    /// Rejects unclassified/empty selections, missing rules and size overflow.
    pub fn batch_likelihood(self) -> Result<BatchLikelihood, AssemblyError> {
        Self::batch_report(self.select_likelihood()?)
    }

    /// Reports only the named likelihood's batch rows.
    #[doc(hidden)]
    pub fn batch_likelihood_for_factor(self, name: &str) -> Result<BatchLikelihood, AssemblyError> {
        Self::batch_report(
            self.into_executable()
                .select_likelihood_factors(&[name])?
                .into_native_model(),
        )
    }

    fn batch_report(model: Self) -> Result<BatchLikelihood, AssemblyError> {
        let mut roots = Vec::new();
        let mut units = Vec::new();
        {
            let context = model.workspace.borrow();
            let tape = &context.work;
            for (root, metadata) in model.selected_factor_entries() {
                let (rows, count) = if let Ok(index) = tape
                    .batch_rules
                    .binary_search_by_key(&root, |(node, _, _)| *node)
                {
                    (
                        Rows::Primitive { root, rule: index },
                        tape.batch_rules[index].1,
                    )
                } else {
                    let (slot, node, count) = model
                        .affine_report_rows(root)
                        .ok_or(AssemblyError::MissingPointwise { node: root })?;
                    (Rows::Region { slot, node, count }, count)
                };
                let start = units.len();
                start
                    .checked_add(count)
                    .filter(|&n| n <= isize::MAX as usize / size_of::<BatchUnit>())
                    .ok_or(AssemblyError::Shape)?;
                for row in 0..count {
                    units.push(BatchUnit {
                        factor: metadata.name().expect("named likelihood").into(),
                        row,
                    });
                }
                roots.push((rows, start));
            }
        }
        let workspace = RefCell::new(Workspace {
            parameters: vec![0.; model.layout.constrained_dimension()],
            chart: vec![0.; model.layout.scratch_dimension()],
            values: vec![0.; units.len()],
        });
        Ok(BatchLikelihood {
            model,
            units,
            roots,
            workspace,
        })
    }
}
impl BatchLikelihood {
    /// Ordered local reporting coordinates. The rule defines their likelihood semantics.
    pub fn units(&self) -> &[BatchUnit] {
        &self.units
    }
    /// Original graph and retained semantic descriptors.
    pub fn model(&self) -> &NativeModel {
        &self.model
    }
    /// Recovers the model for another selection or consuming data rebinding.
    pub fn into_model(self) -> NativeModel {
        self.model
    }
    /// Evaluates in free coordinates without density Jacobians. Rows are staged
    /// and finite-checked; errors or panics publish nothing. A forward graph pass
    /// admits required native values and scores before collecting rows.
    /// # Errors
    /// Preserves chart/primitive failures, shape and reentrant-workspace errors.
    pub fn evaluate(&self, q: &[f64], output: &mut [f64]) -> Result<f64, AssemblyError> {
        if q.len() != self.model.layout.unconstrained_dimension()
            || output.len() != self.units.len()
        {
            return Err(AssemblyError::Shape);
        }
        if q.iter().any(|x| !x.is_finite()) {
            return Err(AssemblyError::Numerical);
        }
        let mut work = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| AssemblyError::WorkspaceBusy)?;
        let Workspace {
            parameters,
            chart,
            values,
        } = &mut *work;
        self.model.layout.constrain_values(q, parameters, chart)?;
        let mut tape = self
            .model
            .workspace
            .try_borrow_mut()
            .map_err(|_| AssemblyError::WorkspaceBusy)?;
        tape.ready = None;
        self.model.forward::<true>(parameters, &mut tape.work)?;
        for (rows, start) in &self.roots {
            let start = *start;
            let (root, rule) = match *rows {
                Rows::Primitive { root, rule } => (root, rule),
                Rows::Region { slot, node, count } => {
                    let block = tape.work.blocks[slot]
                        .as_ref()
                        .ok_or(AssemblyError::Shape)?;
                    let frame = block.tensor.as_ref().ok_or(AssemblyError::Shape)?;
                    let rows = block
                        .binding
                        .likelihood_rows(node, frame)
                        .filter(|rows| rows.len() == count)
                        .ok_or(AssemblyError::Shape)?;
                    values[start..start + count].copy_from_slice(rows);
                    continue;
                }
            };
            let Op::Factor {
                inputs: indices, ..
            } = &self.model.nodes[root]
            else {
                unreachable!("batch rule root")
            };
            let super::PlanWorkspace {
                inputs,
                values: tape_values,
                batch_rules,
                ..
            } = &mut tape.work;
            for (out, &index) in inputs.iter_mut().zip(indices.iter()) {
                *out = tape_values[index];
            }
            let (_, count, callback) = &mut batch_rules[rule];
            let out = &mut values[start..start + *count];
            out.fill(f64::NAN);
            callback(&inputs[..indices.len()], out)?;
        }
        let mut sum = alkat_math::numeric::CompensatedSum::default();
        for &value in values.iter() {
            sum.add(value);
        }
        let total = sum.total();
        if !total.is_finite() || values.iter().any(|x| !x.is_finite()) {
            return Err(AssemblyError::Numerical);
        }
        output.copy_from_slice(values);
        Ok(total)
    }
}

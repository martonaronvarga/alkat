//! Map the independent lane axis over the checked forward and derivative steps.
use super::*;
use crate::capability::{
    BatchLane, BatchLayout, BatchLogDensityGradient, BatchShape, copy_batch_layout,
};
use crate::target::{EvaluationError, LogDensityGradient, TargetSpace};
use std::cell::RefCell;

struct Lane {
    work: TensorWorkspace,
    tangents: Vec<f64>,
    error: Option<E>,
}

// One shared design, four independent input vectors. Reuse the checked
// L7 frames, including admission, reverse and any subsequent JVP.
#[cfg(alkat_l42_joint)]
struct PointMatrix {
    node: usize,
    matrix: usize,
    coefficients: usize,
}

#[cfg(alkat_l42_joint)]
impl PointMatrix {
    // Limit stack packing to the measured narrow-design regime.
    const COLUMNS: usize = 16;

    fn find(p: &Plan) -> Option<Self> {
        if p.facts.plan_views || p.execution.as_ref().is_some_and(|s| !s.requests.is_empty()) {
            return None;
        }
        p.nodes.iter().enumerate().find_map(|(i, node)| {
            let Op::Matmul {
                a, b, m, k, n: 1, ..
            } = node.op
            else {
                return None;
            };
            (p.active[i]
                && m > 0
                && (1..=Self::COLUMNS).contains(&k)
                && p.facts.lowered.matrix(i).kernel == ResolvedMatrix::COMPENSATED
                && matches!(p.nodes[a.node].op, Op::Constant(_) | Op::Data(_))
                && matches!(p.nodes[b.node].op, Op::Input(_)))
            .then_some(Self {
                node: i,
                matrix: a.node,
                coefficients: b.node,
            })
        })
    }

    fn forward(&self, binding: &BoundProgram, lanes: &mut [Lane]) -> bool {
        let Ok(packet) = <&mut [Lane; 4]>::try_from(lanes) else {
            return false;
        };
        if packet.iter().any(|lane| lane.error.is_some()) {
            return false;
        }
        let nodes = &binding.plan.nodes;
        let matrix = match &nodes[self.matrix].op {
            Op::Constant(data) => data,
            Op::Data(slot) => &binding.data[*slot],
            _ => unreachable!("checked design"),
        };
        let mut beta = [[0.; 4]; Self::COLUMNS];
        let beta = &mut beta[..nodes[self.coefficients].shape.elements];
        for (j, lane) in packet.iter().enumerate() {
            for (column, &x) in beta
                .iter_mut()
                .zip(&lane.work.values[nodes[self.coefficients].primal_range()])
            {
                column[j] = x;
            }
        }
        let node = &nodes[self.node];
        let out = packet
            .each_mut()
            .map(|lane| &mut lane.work.values[node.primal_range()]);
        if !alkat_math::numeric::compensated_point_products(matrix, beta, out) {
            return false;
        }
        for lane in packet {
            if alkat_math::numeric::first_nonfinite(&lane.work.values[node.primal_range()])
                .is_some()
            {
                lane.error = Some(E::Numerical);
            }
        }
        true
    }
}

/// Fixed-lane native evaluator for a deterministic bound region.
/// Inputs, results, tangents and seeds use lane-major order, with each lane
/// flattened in the region's usual row-major order.
pub struct TensorBatch<'a> {
    binding: &'a BoundProgram,
    linear: linear::Program<'a>,
    lanes: Vec<Lane>,
    #[cfg(alkat_l42_joint)]
    matrix: Option<PointMatrix>,
}

#[derive(Debug, thiserror::Error)]
#[error("tensor node {node} has no independent lane rule")]
struct MissingBatchRule {
    node: usize,
}

impl BoundProgram {
    // Both branches can run in one batch. Admission is structural, while
    // forward_nodes selects and records just one branch per live lane.
    fn check_lane_rules(&self, bounded: bool) -> Result<(), E> {
        for index in 0..self.plan.nodes.len() {
            if !self.plan.facts.admission(index) {
                continue;
            }
            let supported = match linear::Rule::at(&self.plan, index) {
                linear::Rule::Cond(c) => {
                    c.yes.check_lane_rules(bounded)?;
                    c.no.check_lane_rules(bounded)?;
                    true
                }
                linear::Rule::Scan(s) => {
                    if s.steps != 0 {
                        s.body.check_lane_rules(bounded)?;
                    }
                    true
                }
                linear::Rule::Native(call) => call.supports_batching(),
                linear::Rule::Input(_)
                | linear::Rule::Fixed
                | linear::Rule::Alias(_)
                | linear::Rule::Unary(..)
                | linear::Rule::Binary(_)
                | linear::Rule::Gather(..)
                | linear::Rule::Sum(_) => true,
                linear::Rule::Matrix { calls, .. } => {
                    !bounded || calls.kernel.threads() == MatrixThreads::Sequential
                }
            };
            if !supported {
                return Err(E::Factor(Box::new(MissingBatchRule { node: index })));
            }
        }
        Ok(())
    }

    /// Prepares an independent lane axis with a reusable frame per lane.
    ///
    /// Each lane keeps its selected branches and scan frames through differentiation.
    /// Builtins reuse their existing arithmetic and matrix provider. Registered
    /// calls require explicit independent-lane admission, including inside either
    /// branch or a nonempty scan. Even zero lanes check operator support.
    ///
    /// # Errors
    /// Rejects unaddressable storage, scans without JVP support and registered
    /// calls without independent first-order rules.
    pub fn batch(&self, lanes: usize) -> Result<TensorBatch<'_>, E> {
        self.check_lane_rules(false)?;
        for width in [self.dimension(), self.output_shape().elements()] {
            BatchShape::new(width, lanes, BatchLayout::ChainMajor).map_err(|_| E::Shape)?;
        }
        let activity = vec![true; self.plan.inputs.len()];
        let linear = linear::Program::compile(&self.plan, &activity)?;
        linear
            .tangent_elements()
            .checked_mul(size_of::<f64>())
            .and_then(|bytes| bytes.checked_add(self.workspace_bytes()))
            .and_then(|bytes| bytes.checked_add(size_of::<Lane>()))
            .and_then(|bytes| bytes.checked_mul(lanes))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(E::Shape)?;
        Ok(TensorBatch {
            binding: self,
            #[cfg(alkat_l42_joint)]
            matrix: None,
            lanes: (0..lanes)
                .map(|_| Lane {
                    work: self.workspace_for(&activity, WorkspaceMode::Ordered),
                    tangents: vec![0.; linear.tangent_elements()],
                    error: None,
                })
                .collect(),
            linear,
        })
    }
}

fn lane_range(lane: usize, width: usize) -> Range<usize> {
    lane * width..(lane + 1) * width
}

impl<'a> TensorBatch<'a> {
    /// Opt in to SIMD across four independent inputs of the first eligible
    /// fixed-design product. Short packets, failed lanes and unsupported
    /// host widths retain the checked scalar operations.
    /// # Errors
    /// Rejects graphs without an eligible product.
    #[cfg(alkat_l42_joint)]
    #[doc(hidden)]
    pub fn with_point_simd(mut self) -> Result<Self, E> {
        self.matrix = Some(PointMatrix::find(&self.binding.plan).ok_or(E::Shape)?);
        Ok(self)
    }

    fn validate(&self, positions: &[f64], output: &[f64]) -> Result<(), E> {
        if positions.len() != self.lanes.len() * self.binding.dimension()
            || output.len() != self.lanes.len() * self.binding.output_shape().elements()
        {
            return Err(E::Shape);
        }
        Ok(())
    }

    /// Evaluates all lanes.
    /// # Errors
    /// Shape or numerical errors leave the entire output untouched.
    pub fn evaluate(&mut self, positions: &[f64], output: &mut [f64]) -> Result<(), E> {
        self.validate(positions, output)?;
        self.forward(positions, self.lanes.len(), |_| Ok(()));
        self.finish_forward(output)
    }

    /// Evaluates the primal and one full input direction per lane.
    /// # Errors
    /// Failed requests preserve both caller outputs.
    pub fn value_and_jvp(
        &mut self,
        positions: &[f64],
        directions: &[f64],
        output: &mut [f64],
        tangent: &mut [f64],
    ) -> Result<(), E> {
        self.validate(positions, output)?;
        if directions.len() != positions.len() || tangent.len() != output.len() {
            return Err(E::Shape);
        }
        let plan = &self.binding.plan;
        self.forward(positions, self.lanes.len(), |lane| {
            if directions[lane_range(lane, plan.dimension)]
                .iter()
                .any(|v| !v.is_finite())
            {
                return Err(E::Numerical);
            }
            Ok(())
        });
        for (index, lane) in self
            .lanes
            .iter_mut()
            .enumerate()
            .filter(|(_, lane)| lane.error.is_none())
        {
            lane.work.prepared = false;
            let x = &directions[lane_range(index, plan.dimension)];
            for (input, formal) in plan.inputs.iter().enumerate() {
                self.linear.load_direction(
                    input,
                    Some(&x[formal.start..formal.start + formal.shape.elements()]),
                    &mut lane.tangents,
                );
            }
        }
        for step in self.linear.steps() {
            for lane in self.lanes.iter_mut().filter(|lane| lane.error.is_none()) {
                lane.error = self
                    .linear
                    .apply_step(step, &mut lane.work, &mut lane.tangents)
                    .err();
            }
        }
        self.finish_forward(output)?;
        let width = self.binding.output_shape().elements();
        for (index, lane) in self.lanes.iter().enumerate() {
            self.linear
                .copy_result(&mut tangent[lane_range(index, width)], &lane.tangents);
        }
        Ok(())
    }

    /// Evaluates the primal and one output cotangent per lane.
    /// # Errors
    /// Failed requests preserve both caller outputs.
    pub fn value_and_vjp(
        &mut self,
        positions: &[f64],
        seeds: &[f64],
        output: &mut [f64],
        gradient: &mut [f64],
    ) -> Result<(), E> {
        self.validate(positions, output)?;
        if seeds.len() != output.len() || gradient.len() != positions.len() {
            return Err(E::Shape);
        }
        let width = self.binding.output_shape().elements();
        self.vjp(positions, self.lanes.len(), |lane| {
            &seeds[lane_range(lane, width)]
        });
        self.finish_forward(output)?;
        for (index, lane) in self.lanes.iter().enumerate() {
            gradient[lane_range(index, self.binding.dimension())]
                .copy_from_slice(&lane.work.gradient);
        }
        Ok(())
    }

    fn forward(&mut self, positions: &[f64], count: usize, admit: impl Fn(usize) -> Result<(), E>) {
        let binding = self.binding;
        let lanes = &mut self.lanes[..count];
        let dimension = binding.dimension();
        for (index, lane) in lanes.iter_mut().enumerate() {
            lane.work.prepared = false;
            lane.error = binding
                .validate(&positions[lane_range(index, dimension)], &lane.work)
                .and_then(|()| admit(index))
                .err();
            if lane.error.is_none() {
                binding.refresh_fixed(&mut lane.work);
            }
        }

        // A checked operation is mapped before moving on to its consumer.
        // Per-lane arithmetic, operand shapes and admission stay scalar-equivalent.
        for (i, &active) in binding.plan.active.iter().enumerate() {
            if !active {
                continue;
            }
            let scalar = |index, lane: &mut Lane| {
                if lane.error.is_none() {
                    let input = ForwardInputs::Flat(&positions[lane_range(index, dimension)]);
                    lane.error = binding
                        .forward_nodes::<false, true>(input, &mut lane.work, i..i + 1, None)
                        .err();
                }
            };
            #[cfg(alkat_l42_joint)]
            if let Some(matrix) = self.matrix.as_ref().filter(|m| m.node == i) {
                for (j, group) in lanes.chunks_mut(4).enumerate() {
                    if !matrix.forward(binding, group) {
                        for (k, lane) in group.iter_mut().enumerate() {
                            scalar(4 * j + k, lane);
                        }
                    }
                }
                continue;
            }
            for (index, lane) in lanes.iter_mut().enumerate() {
                scalar(index, lane);
            }
        }
        for lane in lanes {
            lane.work.prepared = lane.error.is_none();
        }
    }

    fn finish_forward(&mut self, output: &mut [f64]) -> Result<(), E> {
        if let Some(error) = self.lanes.iter_mut().find_map(|lane| lane.error.take()) {
            return Err(error);
        }
        let result = self.binding.result_range(WorkspaceMode::Ordered);
        for (index, lane) in self.lanes.iter().enumerate() {
            output[lane_range(index, result.len())]
                .copy_from_slice(&lane.work.values[result.clone()]);
        }
        Ok(())
    }

    fn vjp<'seed>(
        &mut self,
        positions: &[f64],
        count: usize,
        seed: impl Fn(usize) -> &'seed [f64],
    ) {
        self.forward(positions, count, |lane| {
            if seed(lane).iter().any(|v| !v.is_finite()) {
                return Err(E::Numerical);
            }
            Ok(())
        });
        let binding = self.binding;
        let lanes = &mut self.lanes[..count];
        for (index, lane) in lanes
            .iter_mut()
            .enumerate()
            .filter(|(_, lane)| lane.error.is_none())
        {
            lane.error = binding.seed_reverse(seed(index), &mut lane.work).err();
        }
        for i in (0..binding.plan.nodes.len()).rev() {
            for lane in lanes.iter_mut().filter(|lane| lane.error.is_none()) {
                lane.error = binding.reverse_ordered(&mut lane.work, i..i + 1).err();
            }
        }
        for lane in lanes.iter_mut().filter(|lane| lane.error.is_none()) {
            lane.error = binding.check_reverse(&lane.work).err();
        }
    }

    /// Uses a scalar region as a batched log-density/gradient target with unit seeds.
    /// Accepts both layouts in the existing checked batch protocol. A failed lane
    /// returns its own model error. The target owns scratch for single calls too.
    /// # Errors
    /// Rejects tensor outputs with any axes.
    pub fn into_target(self) -> Result<impl BatchLogDensityGradient<Error = E> + 'a, E> {
        self.target::<false>()
    }

    /// Prepare a scalar target for compacted batches of up to the reserved
    /// lane count. Unused frames execute no operations. Layouts and errors
    /// refer to the current request, including after a shorter request.
    /// # Errors
    /// Rejects nonscalar regions and matrices with host-controlled threads.
    #[cfg(alkat_l42_joint)]
    #[doc(hidden)]
    pub fn into_point_target(self) -> Result<impl BatchLogDensityGradient<Error = E> + 'a, E> {
        self.binding.check_lane_rules(true)?;
        self.target::<true>()
    }

    fn target<const PREFIX: bool>(self) -> Result<BatchTarget<'a, PREFIX>, E> {
        if !self.binding.output_shape().axes().is_empty() {
            return Err(E::Shape);
        }
        let binding = self.binding;
        let packed = BatchShape::new(
            binding.dimension(),
            self.lanes.len(),
            BatchLayout::ChainMajor,
        )
        .map_err(|_| E::Shape)?;
        let positions = vec![0.; packed.storage_len()];
        Ok(BatchTarget {
            binding,
            single: RefCell::new(binding.workspace()),
            batch: RefCell::new((self, positions)),
            packed,
        })
    }
}

struct BatchTarget<'a, const PREFIX: bool> {
    binding: &'a BoundProgram,
    single: RefCell<TensorWorkspace>,
    batch: RefCell<(TensorBatch<'a>, Vec<f64>)>,
    packed: BatchShape,
}

impl<const PREFIX: bool> TargetSpace for BatchTarget<'_, PREFIX> {
    type Error = E;

    fn dimension(&self) -> usize {
        self.binding.dimension()
    }
}

impl<const PREFIX: bool> LogDensityGradient for BatchTarget<'_, PREFIX> {
    fn is_numerical_error(&self, error: &E) -> bool {
        matches!(error, E::Numerical)
    }

    fn logp_grad(&self, position: &[f64], gradient: &mut [f64]) -> Result<f64, E> {
        let mut work = self.single.try_borrow_mut().map_err(|_| E::WorkspaceBusy)?;
        let mut value = [0.];
        self.binding
            .value_and_vjp(position, &[1.], &mut value, gradient, &mut work)?;
        Ok(value[0])
    }
}

impl<const PREFIX: bool> BatchLogDensityGradient for BatchTarget<'_, PREFIX> {
    fn batch_logp_grad(
        &self,
        shape: BatchShape,
        positions: &[f64],
        gradients: &mut [f64],
        results: &mut [BatchLane<E>],
    ) {
        let fail = |results: &mut [BatchLane<E>], make_error: fn() -> E| {
            for result in results {
                *result = BatchLane::Complete(Err(EvaluationError::Model(make_error())));
            }
        };
        let Ok(mut storage) = self.batch.try_borrow_mut() else {
            fail(results, || E::WorkspaceBusy);
            return;
        };
        let (batch, staging) = &mut *storage;
        if shape.chains() > self.packed.chains()
            || (!PREFIX && shape.chains() != self.packed.chains())
            || shape.dimension() != self.packed.dimension()
            || shape.storage_len() != positions.len()
            || positions.len() != gradients.len()
            || shape.chains() != results.len()
        {
            fail(results, || E::Shape);
            return;
        }
        let input = match shape.layout() {
            BatchLayout::ChainMajor => positions,
            BatchLayout::CoordinateMajor => {
                let Ok(packed) =
                    BatchShape::new(shape.dimension(), shape.chains(), BatchLayout::ChainMajor)
                else {
                    fail(results, || E::Shape);
                    return;
                };
                let staging = &mut staging[..packed.storage_len()];
                if copy_batch_layout(shape, positions, packed, staging).is_err() {
                    fail(results, || E::Shape);
                    return;
                }
                staging
            }
        };
        batch.vjp(input, shape.chains(), |_| &[1.]);
        let result_index = self.binding.result_range(WorkspaceMode::Ordered).start;
        for (i, (lane, result)) in batch.lanes.iter_mut().zip(results).enumerate() {
            *result = BatchLane::Complete(match lane.error.take() {
                Some(error) => Err(EvaluationError::Model(error)),
                None => {
                    for (j, &g) in lane.work.gradient.iter().enumerate() {
                        gradients[shape.index(i, j).expect("validated batch coordinate")] = g;
                    }
                    Ok(lane.work.values[result_index])
                }
            });
        }
    }
}

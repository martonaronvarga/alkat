//! Specialize the observation axis of a one-row program before placement.
use super::*;

fn with_rows(shape: &Shape, rows: usize) -> Result<Shape, E> {
    let mut axes = shape.axes().to_vec();
    if axes.first() != Some(&1) {
        return Err(E::Shape);
    }
    axes[0] = rows;
    Shape::new(axes)
}

impl TensorProgram {
    /// Specializes named one-row data slots to a shared leading extent.
    ///
    /// A slot declared as `[1, p]` and listed in `row_data` binds as
    /// `[rows, p]`. Other slots and differentiable inputs retain their shapes.
    /// The observation axis propagates through elementwise operations,
    /// left-hand matrix products, row-preserving reshapes and row-local gathers.
    /// Gather indices address **one row** and repeat for each observation.
    /// A sum reduces the whole specialized tensor. Each call compiles an
    /// independent concrete program with its original matrix policies and
    /// repeats immutable view search and map schedule checks at the concrete
    /// shape when requested.
    ///
    /// # Errors
    /// Rejects empty, unknown or duplicate row declarations, invalid bindings,
    /// shape overflow, a moved or ambiguous observation axis, registered calls
    /// and control flow, or a schedule invalidated by specialization.
    /// Earlier bindings and workspaces remain valid.
    pub fn bind_rows(
        &self,
        rows: usize,
        row_data: &[&str],
        bindings: &[(&str, &[f64])],
    ) -> Result<BoundProgram, E> {
        let plan = &self.plan;
        if row_data.is_empty() || bindings.len() != plan.data.len() {
            return Err(E::Shape);
        }
        let mut varies = vec![false; plan.data.len()];
        for &name in row_data {
            let slot = plan
                .data
                .iter()
                .position(|d| d.name == name)
                .ok_or(E::Name)?;
            if std::mem::replace(&mut varies[slot], true) {
                return Err(E::Name);
            }
        }
        // Check all extents before expanding even the first gather.
        for (i, data) in plan.data.iter().enumerate() {
            let (_, values) = bindings
                .iter()
                .find(|(n, _)| *n == data.name)
                .ok_or(E::Name)?;
            let size = if varies[i] {
                with_rows(&data.shape, rows)?.elements()
            } else {
                data.shape.elements()
            };
            if values.len() != size {
                return Err(E::Shape);
            }
        }

        let (mut region, values) = plan.rebuild(rows, &varies)?;
        // Reconstruction is one-to-one. Retain only the logical node indices
        // and request, never tile bounds or proofs from the one-row graph.
        if let Some(schedule) = &plan.execution {
            region.map_requests.extend_from_slice(&schedule.requests);
        }
        region
            .compile_region(values[plan.output.node].0, plan.facts.plan_views)?
            .bind(bindings)
    }
}

impl Plan {
    pub(super) fn rebuild(
        &self,
        rows: usize,
        varies: &[bool],
    ) -> Result<(RegionBuilder, Vec<(Value, bool)>), E> {
        let plan = self;
        // Use the ordinary constructor for every concrete operation. Never
        // copy a prototype's broadcast map, physical slot or adjoint layout.
        let mut region = RegionBuilder::new();
        let mut values: Vec<(Value, bool)> = Vec::with_capacity(plan.nodes.len());
        for node in &plan.nodes {
            let operand = |v: Value| values[v.node];
            let shape = |dynamic: bool| {
                if dynamic {
                    with_rows(&node.shape, rows)
                } else {
                    Ok(node.shape.clone())
                }
            };
            let (value, dynamic) = match &node.op {
                Op::Input(i) => (region.input(&plan.inputs[*i].name, shape(false)?)?, false),
                Op::Data(i) => (
                    region.data(&plan.data[*i].name, shape(varies[*i])?)?,
                    varies[*i],
                ),
                Op::Constant(c) => (
                    region.push(shape(false)?, Op::Constant(Arc::clone(c)))?,
                    false,
                ),
                Op::Unary(op, x) => {
                    let (x, dynamic) = operand(*x);
                    (region.unary(*op, x)?, dynamic)
                }
                Op::Binary(b) => {
                    let (a, left) = operand(b.a);
                    let (b2, right) = operand(b.b);
                    for (input, varying) in [(a, left), (b2, right)] {
                        if varying && region.value_shape(input)?.axes.len() != node.shape.axes.len()
                        {
                            return Err(E::Shape);
                        }
                    }
                    (region.binary(b.kind, a, b2)?, left || right)
                }
                Op::Matmul { a, b, kernel, .. } => {
                    let (x, dynamic) = operand(*a);
                    let (y, contracted) = operand(*b);
                    if contracted {
                        return Err(E::Shape);
                    }
                    (region.matmul_resolved(x, y, *kernel)?, dynamic)
                }
                Op::Alias(x) => {
                    let (x, dynamic) = operand(*x);
                    (region.reshape(x, shape(dynamic)?)?, dynamic)
                }
                Op::Gather(x, template) => {
                    let (input, dynamic) = operand(*x);
                    let output = shape(dynamic)?;
                    let mut indices = Vec::new();
                    indices
                        .try_reserve_exact(output.elements())
                        .map_err(|_| E::Shape)?;
                    if !template.is_empty() {
                        let width = plan.nodes[x.node].shape.elements();
                        // The specialized input and output sizes bound both
                        // the offset and its sum with each checked index.
                        for row in 0..if dynamic { rows } else { 1 } {
                            indices.extend(template.iter().map(|j| row * width + j));
                        }
                    }
                    (region.gather(input, output, indices)?, dynamic)
                }
                Op::Sum(x) => (region.sum(operand(*x).0)?, false),
                Op::Registered(_) | Op::Cond(_) | Op::Scan(_) => return Err(E::Shape),
            };
            if region.value_shape(value)? != &shape(dynamic)? {
                return Err(E::Shape);
            }
            values.push((value, dynamic));
        }
        Ok((region, values))
    }
}

//! Portable logical identities for replay of checked native map schedules.
use super::*;
use sha2::{Digest, Sha256};

/// Identities of a concrete dense real tensor region, independent of placement.
/// A file cache must also match its schema, compiler and executable, machine,
/// provider, thread policy, query, activity, report roots and resource limits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduleIdentity {
    /// Versioned operations, ordered edges, names, types, concrete shapes and output.
    pub graph: [u8; 32],
    /// Logical gather indices, including multiplicity and order.
    pub structure: [u8; 32],
    /// Bit patterns of immutable bindings and constants in declaration order.
    pub values: [u8; 32],
}

fn word(h: &mut Sha256, n: usize) {
    h.update((n as u64).to_le_bytes());
}

fn immutable(h: &mut Sha256, i: usize, data: &[f64]) {
    word(h, i);
    word(h, data.len());
    for x in data {
        h.update(x.to_bits().to_le_bytes());
    }
}

fn rejected(node: usize, reason: &'static str) -> E {
    E::MapSchedule { node, reason }
}

impl BoundProgram {
    /// Computes the three SHA-256 identities for an offline schedule cache.
    /// Node ordinals refer to the original root region, including dead nodes.
    /// Physical slots, owner handles and the existing schedule are excluded.
    ///
    /// # Errors
    /// The first schema admits dense real builtins and compensated reference
    /// matrices. It declines opaque blocks, nested scopes and external providers.
    pub fn schedule_identity(&self) -> Result<ScheduleIdentity, E> {
        self.identity(false)
    }

    #[cfg(any(test, alkat_l42_joint))]
    pub(super) fn portfolio_identity(&self) -> Result<ScheduleIdentity, E> {
        self.identity(true)
    }

    fn identity(&self, _indexed: bool) -> Result<ScheduleIdentity, E> {
        let p = &self.plan;
        // Bump this domain on changes to primitive rules, layout or lowering.
        let mut graph = Sha256::new_with_prefix(b"alkat/maps/1/real64/row-major/ordered");
        let mut structure = Sha256::new_with_prefix(b"alkat/maps/1/structure");
        let mut values = Sha256::new_with_prefix(b"alkat/maps/1/values");
        word(&mut graph, p.output.node);
        word(&mut graph, p.nodes.len());
        graph.update([u8::from(p.facts.plan_views)]);
        for (i, node) in p.nodes.iter().enumerate() {
            word(&mut graph, node.shape.axes.len());
            for &extent in node.shape.axes() {
                word(&mut graph, extent);
            }
            let edges = node.inputs();
            word(&mut graph, edges.len());
            for v in edges {
                word(&mut graph, v.node);
            }
            match &node.op {
                Op::Input(j) | Op::Data(j) => {
                    let slot = if matches!(node.op, Op::Input(_)) {
                        graph.update([0]);
                        &p.inputs[*j]
                    } else {
                        graph.update([1]);
                        immutable(&mut values, i, &self.data[*j]);
                        &p.data[*j]
                    };
                    word(&mut graph, *j);
                    word(&mut graph, slot.name.len());
                    graph.update(slot.name.as_bytes());
                }
                Op::Constant(data) => {
                    graph.update([2]);
                    immutable(&mut values, i, data);
                }
                Op::Unary(op, _) => graph.update([3, *op as u8]),
                Op::Binary(b) => graph.update([4, b.kind as u8]),
                Op::Sum(_) => graph.update([5]),
                Op::Alias(_) => graph.update([6]),
                Op::Gather(_, indices) => {
                    graph.update([7]);
                    word(&mut structure, i);
                    word(&mut structure, indices.len());
                    for &index in indices.iter() {
                        word(&mut structure, index);
                    }
                }
                Op::Matmul { kernel, .. } => {
                    let request = kernel.requested();
                    if request.resolve()? != *kernel
                        || kernel.is_accelerated()
                        || request.arithmetic != MatrixArithmetic::Compensated
                    {
                        return Err(rejected(i, "unsupported replay provider or arithmetic"));
                    }
                    graph.update([
                        8,
                        request.arithmetic as u8,
                        request.provider as u8,
                        request.cpu as u8,
                        request.threads as u8,
                        kernel.provider() as u8,
                    ]);
                }
                #[cfg(any(test, alkat_l42_joint))]
                Op::Registered(op) if _indexed => match op.as_ref() {
                    registration::Operation::Data(registration::Data::Index(ids)) => {
                        graph.update([9]);
                        word(&mut structure, i);
                        word(&mut structure, ids.len());
                        for &index in ids.iter() {
                            word(&mut structure, index);
                        }
                    }
                    registration::Operation::Native(_) if sparse::is_csr(self, i) => {
                        graph.update([10])
                    }
                    _ => return Err(rejected(i, "unsupported indexed operation")),
                },
                Op::Registered(_) | Op::Cond(_) | Op::Scan(_) => {
                    return Err(rejected(
                        i,
                        "no portable identity for callback or nested region",
                    ));
                }
            }
        }
        Ok(ScheduleIdentity {
            graph: graph.finalize().into(),
            structure: structure.finalize().into(),
            values: values.finalize().into(),
        })
    }

    /// Rebuild a concrete binding from root map spans in increasing node order.
    /// Each tuple holds inclusive first and last ordinals and a traversal.
    /// An empty list rebuilds automatic placement. The original binding remains
    /// usable on rejection. No measurements or file I/O occur here.
    ///
    /// Match the external cache context before calling this method. After
    /// rebinding, replay on the new binding to check its data identity.
    ///
    /// # Errors
    /// Rejects identity mismatches, invalid anchors, unsupported operations,
    /// illegal traversals or placement over the per-workspace byte limit.
    pub fn compile_map_recipe(
        &self,
        expected: &ScheduleIdentity,
        choices: &[(usize, usize, MapSchedule)],
        workspace_limit: usize,
    ) -> Result<Self, E> {
        self.check_recipe_identity(expected)?;
        self.place_bound_maps(choices, workspace_limit)
    }

    pub(super) fn check_recipe_identity(&self, expected: &ScheduleIdentity) -> Result<(), E> {
        let actual = self.schedule_identity()?;
        for (mismatch, reason) in [
            (
                actual.graph != expected.graph,
                "graph or rule version changed",
            ),
            (
                actual.structure != expected.structure,
                "index structure changed",
            ),
            (actual.values != expected.values, "binding values changed"),
        ] {
            if mismatch {
                return Err(rejected(self.plan.output.node, reason));
            }
        }
        Ok(())
    }

    // Only for choices constructed within one planner borrow of this exact
    // immutable binding. External replay must check the full identity above.
    pub(super) fn place_bound_maps(
        &self,
        choices: &[(usize, usize, MapSchedule)],
        workspace_limit: usize,
    ) -> Result<Self, E> {
        let p = &self.plan;
        if choices.len() > p.nodes.len() || choices.windows(2).any(|w| w[0].1 >= w[1].0) {
            return Err(rejected(p.output.node, "unordered or overlapping spans"));
        }
        let (mut region, values) = p.rebuild(1, &vec![false; p.data.len()])?;
        let anchor = |i: usize| {
            values
                .get(i)
                .map(|v| v.0)
                .ok_or_else(|| rejected(i, "unknown map anchor"))
        };
        for &(first, last, policy) in choices {
            region.schedule_maps(anchor(first)?, anchor(last)?, policy)?;
        }
        let rebuilt = region.compile_region(anchor(p.output.node)?, p.facts.plan_views)?;
        if rebuilt.workspace_bytes() > workspace_limit {
            return Err(rejected(p.output.node, "recipe exceeds workspace limit"));
        }
        registration::bind_snapshot(rebuilt.plan, self.data.clone())
    }
}

//! One fixed-pattern CSR matrix times a dense vector.
use super::{
    BlockInputs, BlockPreparation, BlockRules, BlockType, E, ElementType, RegionBuilder, Shape,
    Value,
};
use alkat_math::numeric::CompensatedSum;

struct Csr {
    columns: usize,
}

// A private zero-sized witness. Only this registration can return it on a
// successful binding. No user callback is identified by its shape or name.
pub(super) struct Validated;

#[cfg(any(test, alkat_l42_joint))]
pub(super) fn is_csr(bound: &super::BoundProgram, node: usize) -> bool {
    bound.preparation(node).is_some_and(|p| p.is::<Validated>())
}

impl RegionBuilder {
    /// Multiplies an immutable CSR design by a rank-one dense coefficient value.
    ///
    /// The output has one entry per row. Supply rank-one index leaves for row
    /// offsets and column indices, and a rank-one real data or constant leaf for
    /// stored weights. The row offsets include the terminal offset. Within each
    /// row column indices must strictly increase. Empty rows and explicit zero
    /// weights are allowed. Structural zeros have no arithmetic entries. The
    /// coefficient vector receives the native JVP and VJP. The pattern and
    /// weights are fixed with respect to differentiation in each binding.
    ///
    /// # Errors
    /// Rejects rank, type and ownership mismatches during registration.
    /// Binding rejects malformed offsets, duplicate or unsorted columns and
    /// columns outside the coefficient vector.
    pub fn csr_matvec(
        &mut self,
        row_offsets: Value,
        column_indices: Value,
        weights: Value,
        coefficients: Value,
    ) -> Result<Value, E> {
        let offsets = BlockType::of(self.node(row_offsets)?);
        let indices = BlockType::of(self.node(column_indices)?);
        let weights_type = BlockType::of(self.node(weights)?);
        let vector = BlockType::of(self.node(coefficients)?);
        let ([offset_count], [stored], [weight_count], [columns]) = (
            offsets.shape.axes(),
            indices.shape.axes(),
            weights_type.shape.axes(),
            vector.shape.axes(),
        ) else {
            return Err(E::Shape);
        };
        if offsets.dtype != ElementType::Index
            || indices.dtype != ElementType::Index
            || weights_type.dtype != ElementType::Real
            || vector.dtype != ElementType::Real
            || stored != weight_count
        {
            return Err(E::Shape);
        }
        let rows = offset_count.checked_sub(1).ok_or(E::Shape)?;
        let columns = *columns;
        self.register_block_with_jvp(
            &[row_offsets, column_indices, weights, coefficients],
            Csr { columns },
            BlockRules {
                inputs: vec![offsets, indices, weights_type, vector],
                output: Shape::new(vec![rows])?,
                workspace: |_| Validated,
                heap_bytes: 0,
                preparation: Some(BlockPreparation::new(vec![0, 1, 2], |csr: &Csr, args| {
                    let offsets = args.indices(0)?;
                    let indices = args.indices(1)?;
                    let weights = args.real(2)?;
                    if offsets.first() != Some(&0)
                        || offsets.last() != Some(&weights.len())
                        || indices.iter().any(|&index| index >= csr.columns)
                    {
                        return Err(E::Shape);
                    }
                    for row in offsets.windows(2) {
                        let entries = indices.get(row[0]..row[1]).ok_or(E::Shape)?;
                        if entries.windows(2).any(|pair| pair[0] >= pair[1]) {
                            return Err(E::Shape);
                        }
                    }
                    Ok(Validated)
                })),
                forward: |_, inputs, out, _| matvec(&inputs, inputs.real(3)?, out),
                vjp: Some(|_, inputs, _, seed, scores, _| transpose(&inputs, seed, scores)),
            },
            |_, inputs, tangents, _, out, _| {
                if let Some(direction) = tangents.real(3)? {
                    matvec(&inputs, direction, out)?;
                } else {
                    out.fill(0.);
                }
                Ok(())
            },
        )
    }
}

fn add_product(sum: &mut CompensatedSum, weight: f64, value: f64) {
    #[cfg(test)]
    PRODUCTS.set(PRODUCTS.get() + 1);
    sum.add_product(weight, value);
}

fn add_score(total: &mut f64, seed: f64, weight: f64) {
    #[cfg(test)]
    PRODUCTS.set(PRODUCTS.get() + 1);
    *total += seed * weight;
}

fn matvec(inputs: &BlockInputs<'_>, coefficients: &[f64], out: &mut [f64]) -> Result<(), E> {
    inputs.prepared::<Validated>()?;
    let offsets = inputs.indices(0)?;
    let indices = inputs.indices(1)?;
    let weights = inputs.real(2)?;
    #[cfg(any(test, alkat_l42_joint))]
    if let Some(plan) = inputs.traversal.filter(|plan| plan.order.grouped()) {
        // Equal patterns share coefficient reads only. A row retains its
        // own stored weights, compensated sum and original output position.
        const WIDTH: usize = 8;
        for group in plan.groups() {
            let first = group[0].0 as usize;
            let mask = &indices[offsets[first]..offsets[first + 1]];
            for panel in group.chunks(WIDTH) {
                let mut sums = [CompensatedSum::default(); WIDTH];
                for (j, &column) in mask.iter().enumerate() {
                    let beta = coefficients[column];
                    for (sum, &(_, row)) in sums.iter_mut().zip(panel) {
                        add_product(sum, weights[offsets[row as usize] + j], beta);
                    }
                }
                for (sum, &(_, row)) in sums.into_iter().zip(panel) {
                    out[row as usize] = sum.total();
                }
            }
        }
        return Ok(());
    }
    for (row, result) in offsets.windows(2).zip(out) {
        let entries = row[0]..row[1];
        let mut sum = CompensatedSum::default();
        for (&column, &weight) in indices[entries.clone()].iter().zip(&weights[entries]) {
            add_product(&mut sum, weight, coefficients[column]);
        }
        *result = sum.total();
    }
    Ok(())
}

fn transpose(inputs: &BlockInputs<'_>, seed: &[f64], scores: &mut [f64]) -> Result<(), E> {
    inputs.prepared::<Validated>()?;
    let offsets = inputs.indices(0)?;
    let indices = inputs.indices(1)?;
    let weights = inputs.real(2)?;
    scores.fill(0.);
    // The native block's flattened score ABI has a slot for each real input.
    // The weight leaf is immutable and its slots have no active destinations.
    let coefficients = &mut scores[weights.len()..];
    #[cfg(any(test, alkat_l42_joint))]
    if let Some(plan) = inputs.traversal.filter(|plan| plan.order.segmented()) {
        for (column, segment) in plan.segments() {
            let mut total = coefficients[column];
            for &(row, entry) in segment {
                let s = seed[row as usize];
                if s != 0. {
                    add_score(&mut total, s, weights[entry as usize]);
                }
            }
            coefficients[column] = total;
        }
        return Ok(());
    }
    for (row, &seed) in offsets.windows(2).zip(seed) {
        if seed == 0. {
            continue;
        }
        let entries = row[0]..row[1];
        for (&column, &weight) in indices[entries.clone()].iter().zip(&weights[entries]) {
            add_score(&mut coefficients[column], seed, weight);
        }
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    static PRODUCTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tensor::BoundProgram;

    #[test]
    fn csr_checks_complete_pattern_at_binding_and_accepts_empty_extents() {
        for (offsets, columns, width, valid) in [
            (vec![0, 1], vec![0], 1, true),
            (vec![0, 0, 0], vec![], 0, true),
            (vec![0], vec![], 3, true),
            (vec![0, 2], vec![1, 1], 3, false),
            (vec![0, 2], vec![2, 1], 3, false),
            (vec![0, 1], vec![1], 1, false),
            (vec![1, 1], vec![0], 1, false),
            (vec![0, 0], vec![0], 1, false),
            (vec![0, 2, 1], vec![0], 2, false),
            (vec![0, 1, 0, 1], vec![0], 2, false),
        ] {
            let mut builder = RegionBuilder::new();
            let empty = columns.is_empty();
            let rows = offsets.len() - 1;
            let offsets = builder
                .indices(Shape::new(vec![offsets.len()]).unwrap(), offsets, 8)
                .unwrap();
            let weights = builder
                .data("weights", Shape::new(vec![columns.len()]).unwrap())
                .unwrap();
            let nnz = columns.len();
            let columns = builder
                .indices(Shape::new(vec![nnz]).unwrap(), columns, 8)
                .unwrap();
            let beta = builder
                .input("beta", Shape::new(vec![width]).unwrap())
                .unwrap();
            assert!(matches!(
                builder.csr_matvec(offsets, columns, beta, beta),
                Err(E::Shape)
            ));
            let value = builder.csr_matvec(offsets, columns, weights, beta).unwrap();
            let program = builder.compile(value).unwrap();
            let binding = program.bind(&[("weights", &vec![2.; nnz])]);
            if valid {
                let binding = binding.unwrap();
                if empty {
                    let mut values = vec![17.; rows];
                    let mut scores = vec![17.; width];
                    binding
                        .value_and_vjp(
                            &vec![1.; width],
                            &vec![1.; rows],
                            &mut values,
                            &mut scores,
                            &mut binding.workspace(),
                        )
                        .unwrap();
                    assert_eq!(values, vec![0.; rows]);
                    assert_eq!(scores, vec![0.; width]);
                }
            } else {
                assert!(matches!(binding, Err(E::Shape)));
            }
        }
    }

    #[test]
    fn csr_owned_storage_and_executed_products_follow_stored_entries() {
        const ROWS: usize = 128;
        const COLS: usize = 512;
        const NNZ: usize = ROWS * 2;
        let build = |sparse: bool| -> BoundProgram {
            let mut builder = RegionBuilder::new();
            let beta = builder
                .input("beta", Shape::new(vec![COLS]).unwrap())
                .unwrap();
            let value = if sparse {
                let offsets = builder
                    .indices(
                        Shape::new(vec![ROWS + 1]).unwrap(),
                        (0..=ROWS).map(|row| row * 2).collect(),
                        NNZ + 1,
                    )
                    .unwrap();
                let columns = builder
                    .indices(
                        Shape::new(vec![NNZ]).unwrap(),
                        (0..ROWS).flat_map(|row| [row, row + ROWS]).collect(),
                        COLS,
                    )
                    .unwrap();
                let weights = builder
                    .constant(
                        Shape::new(vec![NNZ]).unwrap(),
                        (0..ROWS).flat_map(|_| [2., 0.]).collect(),
                    )
                    .unwrap();
                builder.csr_matvec(offsets, columns, weights, beta).unwrap()
            } else {
                let mut design = vec![0.; ROWS * COLS];
                for row in 0..ROWS {
                    design[row * COLS + row] = 2.;
                }
                let design = builder
                    .constant(Shape::new(vec![ROWS, COLS]).unwrap(), design)
                    .unwrap();
                let column = builder
                    .reshape(beta, Shape::new(vec![COLS, 1]).unwrap())
                    .unwrap();
                let value = builder.matmul(design, column).unwrap();
                builder
                    .reshape(value, Shape::new(vec![ROWS]).unwrap())
                    .unwrap()
            };
            builder.compile(value).unwrap().bind(&[]).unwrap()
        };
        let measure = |sparse| {
            let mut pair = None;
            let measured = allocation_counter::measure(|| {
                let binding = build(sparse);
                let work = binding.workspace();
                pair = Some((binding, work));
            });
            (pair.unwrap(), measured.bytes_current)
        };
        let ((binding, mut work), sparse) = measure(true);
        let ((dense, _), dense_bytes) = measure(false);
        assert!(8 * sparse < dense_bytes);
        assert!(8 * binding.workspace_bytes() < dense.workspace_bytes());
        assert!(sparse > (size_of::<f64>() * NNZ + size_of::<usize>() * (NNZ + ROWS + 1)) as i64);
        let mut values = [0.; ROWS];
        let mut scores = [0.; COLS];
        let mut tangent = [0.; ROWS];
        let mut directional = binding.jvp(&[true]).unwrap();
        PRODUCTS.set(0);
        let measured = allocation_counter::measure(|| {
            binding
                .value_and_vjp(
                    &[3.; COLS],
                    &[1.; ROWS],
                    &mut values,
                    &mut scores,
                    &mut work,
                )
                .unwrap();
            directional
                .value_and_jvp(
                    &[3.; COLS],
                    &[Some(&[0.25; COLS])],
                    &mut values,
                    &mut tangent,
                )
                .unwrap();
        });
        assert_eq!(measured.count_total, 0);
        assert_eq!(PRODUCTS.get(), 4 * NNZ);
        assert_eq!(values, [6.; ROWS]);
        assert_eq!(tangent, [0.5; ROWS]);
        assert!(scores[..ROWS].iter().all(|&score| score == 2.));
        assert!(scores[ROWS..].iter().all(|&score| score == 0.));
        PRODUCTS.set(0);
        binding
            .value_and_vjp(
                &[3.; COLS],
                &[0.; ROWS],
                &mut values,
                &mut scores,
                &mut work,
            )
            .unwrap();
        assert_eq!(PRODUCTS.get(), NNZ);
        assert_eq!(scores, [0.; COLS]);
        PRODUCTS.set(0);
        binding
            .value_and_vjp(
                &[0.; COLS],
                &[1.; ROWS],
                &mut values,
                &mut scores,
                &mut work,
            )
            .unwrap();
        assert_eq!(PRODUCTS.get(), 2 * NNZ);
        assert_eq!(values, [0.; ROWS]);
        assert!(scores[..ROWS].iter().all(|&score| score == 2.));
        scores.fill(17.);
        values.fill(19.);
        assert!(matches!(
            binding.value_and_vjp(
                &[3.; COLS],
                &[f64::MAX; ROWS],
                &mut values,
                &mut scores,
                &mut work
            ),
            Err(E::Numerical)
        ));
        assert_eq!((values, scores), ([19.; ROWS], [17.; COLS]));
        binding
            .value_and_vjp(
                &[3.; COLS],
                &[1.; ROWS],
                &mut values,
                &mut scores,
                &mut work,
            )
            .unwrap();
        assert_eq!(values, [6.; ROWS]);
        eprintln!("CSR owned bytes {sparse}, dense owned bytes {dense_bytes}");
    }
}

use alkat_math::matrix::{ColumnMajor, MatrixError, RowMajor, SquareMatrixRef, cholesky_in_place};
#[test]
fn layouts_recover_the_same_factor_without_transposition() {
    let mut row = [4., 2., -2., 2., 10., 2., -2., 2., 11.];
    let mut column = row;
    cholesky_in_place::<RowMajor>(3, &mut row).unwrap();
    cholesky_in_place::<ColumnMajor>(3, &mut column).unwrap();
    let r = SquareMatrixRef::<RowMajor>::new(3, &row).unwrap();
    let c = SquareMatrixRef::<ColumnMajor>::new(3, &column).unwrap();
    let expected = [[2., 0., 0.], [1., 3., 0.], [-1., 1., 3.]];
    for (i, entries) in expected.iter().enumerate() {
        for (j, expected) in entries.iter().enumerate() {
            assert_eq!(r.get(i, j), Some(*expected));
            assert_eq!(c.get(i, j), Some(*expected));
        }
    }
    assert_ne!(row, column);
    assert_eq!(r.get(3, 0), None);
}
#[test]
fn shape_failure_preserves_output_and_invalid_pivots_are_reported() {
    let mut values = [1., 2., 3.];
    assert_eq!(
        cholesky_in_place::<RowMajor>(2, &mut values),
        Err(MatrixError::Shape)
    );
    assert_eq!(values, [1., 2., 3.]);
    assert!(SquareMatrixRef::<ColumnMajor>::new(usize::MAX, &[]).is_err());
    assert_eq!(
        cholesky_in_place::<RowMajor>(2, &mut [1., 2., 2., 1.]),
        Err(MatrixError::NotPositiveDefinite { index: 1 })
    );
    assert!(cholesky_in_place::<ColumnMajor>(0, &mut []).is_ok());
}

#[test]
fn checked_views_preserve_layout_and_mathematical_implications() {
    use alkat_math::matrix::{DefinitenessError, PositiveDefinite, PositiveLower, Symmetric};
    fn symmetric<C: Symmetric>(m: &SquareMatrixRef<'_, RowMajor, C>) -> usize {
        m.order()
    }
    fn spd<C: PositiveDefinite>(m: &SquareMatrixRef<'_, RowMajor, C>) -> usize {
        symmetric(m)
    }
    fn lower<C: PositiveLower>(m: &SquareMatrixRef<'_, RowMajor, C>) -> usize {
        m.order()
    }
    let raw = [1., 0.6, 0.6, 1.];
    let mut l = [0.; 4];
    let s = SquareMatrixRef::<RowMajor>::new(2, &raw)
        .unwrap()
        .symmetric()
        .unwrap();
    let a = s.positive_definite(&mut l).unwrap();
    let c = a.correlation().unwrap();
    assert_eq!(spd(&c), 2);
    assert_eq!(raw.as_ptr(), c.as_slice().as_ptr());
    let f = SquareMatrixRef::<RowMajor>::new(2, &l)
        .unwrap()
        .positive_lower()
        .unwrap();
    assert_eq!(lower(&f.correlation_cholesky().unwrap()), 2);
    let mut col = [0.; 4];
    SquareMatrixRef::<ColumnMajor>::new(2, &raw)
        .unwrap()
        .symmetric()
        .unwrap()
        .positive_definite(&mut col)
        .unwrap();
    assert_eq!(col, [1., 0.6, 0., 0.8]);
    assert!(
        SquareMatrixRef::<ColumnMajor>::new(2, &l)
            .unwrap()
            .positive_lower()
            .is_err()
    );
    let mut work = [1.; 3];
    assert!(matches!(
        s.positive_definite(&mut work),
        Err(DefinitenessError::Shape)
    ));
    assert_eq!(work, [1.; 3]);
    let u = SquareMatrixRef::<RowMajor>::new(2, &[4., 1., 1., 1.])
        .unwrap()
        .symmetric()
        .unwrap()
        .positive_definite(&mut l)
        .unwrap();
    assert!(u.correlation().is_err());
    assert!(
        SquareMatrixRef::<RowMajor>::new(2, &[1., 0., 1., 1.])
            .unwrap()
            .symmetric()
            .is_err()
    );
}
#[test]
fn accepted_binary64_matrices_have_exactly_positive_minor() {
    use alkat_math::exact::dot_sign;
    use std::cmp::Ordering;
    for exponent in [-490, -157, 0, 157, 490] {
        let scale = 2_f64.powi(exponent);
        for b in [0., 0.1, 0.9, 1. - f64::EPSILON, 1., 1. + f64::EPSILON, 1.1] {
            let entries = [scale, b, b, scale.recip()];
            let s = SquareMatrixRef::<ColumnMajor>::new(2, &entries)
                .unwrap()
                .symmetric()
                .unwrap();
            let admitted = s.positive_definite(&mut [0.; 4]).is_ok();
            if b < 0.95 {
                assert!(admitted);
            }
            if admitted {
                assert_eq!(
                    dot_sign(&[scale, -b], &[scale.recip(), b]).unwrap(),
                    Ordering::Greater
                );
            }
        }
    }
}

#[test]
fn residual_certificate_preserves_both_factor_layouts_and_rejects_a_bad_tail() {
    // The Toeplitz symbol (cos θ + 11/16)^2 + 7/256 is strictly positive.
    let n = 48_usize;
    let mut x: Vec<_> = (0..n * n)
        .map(|p| match (p / n).abs_diff(p % n) {
            0 => 1.,
            1 => 11. / 16.,
            2 => 0.25,
            _ => 0.,
        })
        .collect();
    let mut expected = x.clone();
    cholesky_in_place::<RowMajor>(n, &mut expected).unwrap();
    let mut work = vec![f64::NAN; n * n];
    SquareMatrixRef::<RowMajor>::new(n, &x)
        .unwrap()
        .symmetric()
        .unwrap()
        .positive_definite(&mut work)
        .unwrap();
    assert_eq!(work, expected);
    SquareMatrixRef::<ColumnMajor>::new(n, &x)
        .unwrap()
        .symmetric()
        .unwrap()
        .positive_definite(&mut work)
        .unwrap();
    for i in 0..n {
        for j in 0..n {
            assert_eq!(work[j * n + i], expected[i * n + j]);
        }
    }
    // The first unresolved interval is before this principal minor.
    x[n * n - 1] = 0.25;
    assert!(
        SquareMatrixRef::<RowMajor>::new(n, &x)
            .unwrap()
            .symmetric()
            .unwrap()
            .positive_definite(&mut work)
            .is_err()
    );
}

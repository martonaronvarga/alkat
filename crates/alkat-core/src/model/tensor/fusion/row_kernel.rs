//! Physical loops for the checked, compensated matrix-vector reduction.
//! Schedule only independent rows or coefficients. Packing transposes each
//! four-row block, leaving the final one to three rows in ordinary layout.
use super::structural::PANEL;
use super::*;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum RowKernel {
    Fixed,
    Tile64,
    Dots1,
    Dots8,
    Panel4,
    Narrow,
    Packed,
    /// Thirty-two rows of private scratch, eight independent dot products
    /// and four coefficients per ordered reverse panel.
    Blocked,
    /// Jointly chosen row tile, independent dot products and reverse panel.
    /// Only the checked development portfolio constructs these combinations.
    Grid(u8),
}

impl RowKernel {
    pub(in crate::model::tensor) fn tile_rows(self) -> u8 {
        match self {
            Self::Tile64 => 64,
            Self::Blocked => 32,
            Self::Grid(i) => [16, 32, 64, 96, 128][usize::from(i / 12) % 5],
            _ => super::structural::ROWS,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Tile64 => "tile64",
            Self::Dots1 => "dots1",
            Self::Dots8 => "dots8",
            Self::Panel4 => "panel4",
            Self::Narrow => "narrow",
            Self::Packed => "packed4",
            Self::Blocked => "blocked32",
            Self::Grid(_) => "grid",
        }
    }

    pub fn shape(self) -> (u8, usize, usize) {
        let dots = match self {
            Self::Dots1 | Self::Narrow => 1,
            Self::Dots8 | Self::Blocked => 8,
            Self::Grid(i) => 1 << (i / 3 % 4),
            _ => 4,
        };
        let panel = match self {
            Self::Panel4 | Self::Blocked => 4,
            Self::Grid(i) => 2 << (i % 3),
            _ => PANEL,
        };
        (self.tile_rows(), dots, panel)
    }

    pub(in crate::model) fn admits(self, k: usize) -> bool {
        self != Self::Narrow || matches!(k, 1 | 2 | 4 | 7 | 8 | 9)
    }

    pub(super) fn transpose(self, rows: &[f64], seeds: &[f64], g: &mut [f64]) {
        match self.shape().2 {
            2 => transpose::<2>(rows, seeds, g),
            4 => transpose::<4>(rows, seeds, g),
            _ => transpose::<PANEL>(rows, seeds, g),
        }
    }
}

pub(in crate::model::tensor) struct Packed {
    source: Arc<[f64]>,
    data: Box<[f64]>,
}

impl Packed {
    pub(in crate::model::tensor) fn bytes(rows: usize, k: usize) -> Option<usize> {
        rows.checked_mul(k)?
            .checked_mul(size_of::<f64>())?
            .checked_add(size_of::<Self>() + 2 * size_of::<usize>())
    }
    pub(in crate::model::tensor) fn new(bound: &BoundProgram, matrix: usize, k: usize) -> Self {
        let source = match &bound.plan.nodes[matrix].op {
            Op::Constant(data) => data,
            Op::Data(j) => &bound.data[*j],
            _ => unreachable!("immutable design"),
        };
        let mut data = vec![0.; source.len()];
        for (src, dst) in source.chunks(4 * k).zip(data.chunks_mut(4 * k)) {
            if src.len() < 4 * k {
                dst.copy_from_slice(src);
                continue;
            }
            for (j, col) in dst.chunks_exact_mut(4).enumerate() {
                for (i, d) in col.iter_mut().enumerate() {
                    *d = src[i * k + j];
                }
            }
        }
        Self {
            source: source.clone(),
            data: data.into_boxed_slice(),
        }
    }
}

impl RowKernel {
    pub(super) fn predict(
        self,
        packed: Option<&Packed>,
        design: &[f64],
        start: usize,
        rows: &[f64],
        beta: &[f64],
        tile: &mut [f64],
    ) {
        match self {
            RowKernel::Grid(_) => match self.shape().1 {
                1 => predict::<1>(rows, beta, tile),
                2 => predict::<2>(rows, beta, tile),
                4 => predict::<4>(rows, beta, tile),
                _ => predict::<8>(rows, beta, tile),
            },
            RowKernel::Dots1 => predict::<1>(rows, beta, tile),
            RowKernel::Dots8 | RowKernel::Blocked => predict::<8>(rows, beta, tile),
            RowKernel::Narrow => narrow_predict(rows, beta, tile),
            RowKernel::Packed
                if let Some(pack) = packed
                    && std::ptr::eq(design, pack.source.as_ref())
                    && start.is_multiple_of(4) =>
            {
                let k = beta.len();
                let (blocks, tail) = tile.as_chunks_mut::<4>();
                let packed = &pack.data[start * k..start * k + rows.len()];
                for (dst, m) in blocks.iter_mut().zip(packed.chunks_exact(4 * k)) {
                    let mut dots = [CompensatedSum::default(); 4];
                    for (xs, &b) in m.chunks_exact(4).zip(beta) {
                        for (dot, &a) in dots.iter_mut().zip(xs) {
                            dot.add_product(a, b);
                        }
                    }
                    *dst = dots.map(|d| d.total());
                }
                predict::<1>(&rows[4 * blocks.len() * k..], beta, tail);
            }
            // Same-plan workspaces can be run with new immutable data.
            // Never use a previous matrix's packed values on such a call.
            _ => predict::<4>(rows, beta, tile),
        }
    }
}

pub(in crate::model) fn narrow_predict(rows: &[f64], beta: &[f64], tile: &mut [f64]) {
    match beta.len() {
        1 => narrow::<1>(rows, beta, tile),
        2 => narrow::<2>(rows, beta, tile),
        4 => narrow::<4>(rows, beta, tile),
        7 => narrow::<7>(rows, beta, tile),
        8 => narrow::<8>(rows, beta, tile),
        9 => narrow::<9>(rows, beta, tile),
        _ => unreachable!("checked narrow width"),
    }
}

fn narrow<const K: usize>(rows: &[f64], beta: &[f64], tile: &mut [f64]) {
    let beta: &[f64; K] = beta.try_into().expect("checked narrow width");
    for (row, dst) in rows.as_chunks::<K>().0.iter().zip(tile) {
        let mut dot = CompensatedSum::default();
        for j in 0..K {
            dot.add_product(row[j], beta[j]);
        }
        *dst = dot.total();
    }
}

fn predict<const P: usize>(rows: &[f64], beta: &[f64], tile: &mut [f64]) {
    let mut rows = rows.chunks_exact(beta.len());
    let (packs, tail) = tile.as_chunks_mut::<P>();
    for pack in packs {
        let matrix: [&[f64]; P] = std::array::from_fn(|_| rows.next().unwrap());
        let mut dots = [CompensatedSum::default(); P];
        for (j, &b) in beta.iter().enumerate() {
            for i in 0..P {
                dots[i].add_product(matrix[i][j], b);
            }
        }
        *pack = dots.map(|d| d.total());
    }
    for (out, row) in tail.iter_mut().zip(rows) {
        let mut dot = CompensatedSum::default();
        for (&a, &b) in row.iter().zip(beta) {
            dot.add_product(a, b);
        }
        *out = dot.total();
    }
}

pub(in crate::model) fn transpose<const WIDTH: usize>(
    rows: &[f64],
    seeds: &[f64],
    gradient: &mut [f64],
) {
    let k = gradient.len();
    let (panels, tail) = gradient.as_chunks_mut::<WIDTH>();
    // Keep a full coefficient panel in registers across the tile. The
    // accumulator starts with the previous tile's result, never a partial sum.
    for (j, panel) in panels.iter_mut().enumerate() {
        let mut sums = *panel;
        let first = j * WIDTH;
        for (row, &seed) in rows.chunks_exact(k).zip(seeds) {
            if seed != 0. {
                let xs = &row[first..first + WIDTH];
                for (sum, &v) in sums.iter_mut().zip(xs) {
                    *sum += seed * v;
                }
            }
        }
        *panel = sums;
    }
    if !tail.is_empty() {
        let first = panels.len() * WIDTH;
        for (row, &seed) in rows.chunks_exact(k).zip(seeds) {
            if seed != 0. {
                for (sum, &v) in tail.iter_mut().zip(&row[first..]) {
                    *sum += seed * v;
                }
            }
        }
    }
}

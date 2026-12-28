//! Physical loops for the checked, compensated matrix-vector reduction.
//! Only independent rows or coefficients may change order. Packed panels
//! interleave rows within a column. Short final panels use the source.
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
    /// L2-sized tile in row-major order, or aligned eight-row panels for
    /// either or both directions. The payload is the live row count.
    CacheRows(u8),
    CachePredict(u8),
    CacheTranspose(u8),
    CacheBoth(u8),
}

impl RowKernel {
    pub(in crate::model::tensor) const GRID_TILES: [u8; 5] = [16, 32, 64, 96, 128];

    pub(in crate::model::tensor) fn tile_rows(self) -> u8 {
        match self {
            Self::CacheRows(n)
            | Self::CachePredict(n)
            | Self::CacheTranspose(n)
            | Self::CacheBoth(n) => n,
            Self::Tile64 => 64,
            Self::Blocked => 32,
            Self::Grid(i) => Self::GRID_TILES[usize::from(i / 12) % Self::GRID_TILES.len()],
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
            Self::CacheRows(_) => "cache-rows",
            Self::CachePredict(_) => "cache-predict",
            Self::CacheTranspose(_) => "cache-transpose",
            Self::CacheBoth(_) => "cache-both",
        }
    }

    pub fn shape(self) -> (u8, usize, usize) {
        let dots = match self {
            Self::Dots1 | Self::Narrow => 1,
            Self::Dots8
            | Self::Blocked
            | Self::CacheRows(_)
            | Self::CachePredict(_)
            | Self::CacheTranspose(_)
            | Self::CacheBoth(_) => 8,
            Self::Grid(i) => 1 << (i / 3 % 4),
            _ => 4,
        };
        let panel = match self {
            Self::CacheTranspose(_) | Self::CacheBoth(_) => 1,
            Self::Panel4 | Self::Blocked => 4,
            Self::Grid(i) => 2 << (i % 3),
            _ => PANEL,
        };
        (self.tile_rows(), dots, panel)
    }

    pub(in crate::model) fn admits(self, k: usize) -> bool {
        self != Self::Narrow || matches!(k, 1 | 2 | 4 | 7 | 8 | 9)
    }

    pub(in crate::model::tensor) fn layout(self) -> Option<Layout> {
        match self {
            Self::Packed => Some(Layout::Four),
            Self::CachePredict(_) | Self::CacheTranspose(_) | Self::CacheBoth(_) => {
                Some(Layout::Eight)
            }
            _ => None,
        }
    }

    pub(in crate::model::tensor) fn packing_bytes(self, n: usize, k: usize) -> Option<usize> {
        let Some(layout) = self.layout() else {
            return Some(0);
        };
        let len = layout.elements(n, k)?.checked_add(layout.slack())?;
        len.checked_mul(size_of::<f64>())?
            .checked_add(size_of::<Packed>() + 2 * size_of::<usize>())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::model::tensor) enum Layout {
    Four,
    Eight,
}

impl Layout {
    pub(in crate::model::tensor) fn rows(self) -> usize {
        match self {
            Self::Four => 4,
            Self::Eight => 8,
        }
    }

    // Keep the original four-row allocation contract. Eight-row panels
    // need no storage for the scalar tail. Reserve up to seven extra words
    // so the first column and all subsequent columns start on a 64-byte line.
    pub(in crate::model::tensor) fn elements(self, n: usize, k: usize) -> Option<usize> {
        match self {
            Self::Four => n,
            Self::Eight => n / 8 * 8,
        }
        .checked_mul(k)
    }

    fn slack(self) -> usize {
        match self {
            Self::Four => 0,
            Self::Eight => 7,
        }
    }

    fn offset(self, data: &[f64]) -> Option<usize> {
        let offset = match self {
            Self::Four => 0,
            Self::Eight => data.as_ptr().align_offset(64),
        };
        // align_offset can report that no element has the requested alignment.
        (offset <= self.slack()).then_some(offset)
    }
}

pub(in crate::model::tensor) struct Packed {
    source: Arc<[f64]>,
    data: Box<[f64]>,
}

impl Packed {
    pub(in crate::model::tensor) fn new(
        bound: &BoundProgram,
        matrix: usize,
        k: usize,
        layout: Layout,
    ) -> Option<Self> {
        let source = match &bound.plan.nodes[matrix].op {
            Op::Constant(data) => data,
            Op::Data(j) => &bound.data[*j],
            _ => unreachable!("immutable design"),
        };
        Self::from_design(source, k, layout)
    }

    fn from_design(source: &Arc<[f64]>, k: usize, layout: Layout) -> Option<Self> {
        let width = layout.rows();
        let count = layout.elements(source.len() / k, k)?;
        let len = count.checked_add(layout.slack())?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).ok()?;
        data.resize(len, 0.);
        let mut data = data.into_boxed_slice();
        let offset = layout.offset(&data)?;
        for (src, dst) in source
            .chunks(width * k)
            .zip(data[offset..offset + count].chunks_mut(width * k))
        {
            if src.len() < width * k {
                dst.copy_from_slice(src);
                continue;
            }
            for (j, col) in dst.chunks_exact_mut(width).enumerate() {
                for (i, d) in col.iter_mut().enumerate() {
                    *d = src[i * k + j];
                }
            }
        }
        Some(Self {
            source: source.clone(),
            data,
        })
    }

    // A workspace can be used after rebinding. Both directions must
    // validate the original immutable matrix before using its panels.
    fn panels(&self, layout: Layout, design: &[f64], start: usize, k: usize) -> Option<&[f64]> {
        if !std::ptr::eq(design, self.source.as_ref()) || !start.is_multiple_of(layout.rows()) {
            return None;
        }
        self.data.get(layout.offset(&self.data)? + start * k..)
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
        if matches!(
            self,
            Self::Packed | Self::CachePredict(_) | Self::CacheBoth(_)
        ) && let Some(layout) = self.layout()
            && let Some(data) = packed.and_then(|p| p.panels(layout, design, start, beta.len()))
        {
            return match layout {
                Layout::Four => packed_predict::<4>(data, rows, beta, tile),
                Layout::Eight => packed_predict::<8>(data, rows, beta, tile),
            };
        }
        if self == Self::Narrow {
            return narrow_predict(rows, beta, tile);
        }
        match self.shape().1 {
            1 => predict::<1>(rows, beta, tile),
            2 => predict::<2>(rows, beta, tile),
            4 => predict::<4>(rows, beta, tile),
            _ => predict::<8>(rows, beta, tile),
        }
    }

    pub(super) fn transpose(
        self,
        packed: Option<&Packed>,
        design: &[f64],
        start: usize,
        rows: &[f64],
        seeds: &[f64],
        g: &mut [f64],
    ) {
        // Test the seeds once per tile. The ordinary transpose already
        // handles mixed zero lanes without touching their rows.
        if matches!(self, Self::CacheTranspose(_) | Self::CacheBoth(_))
            && !seeds.contains(&0.)
            && let Some(data) = packed.and_then(|p| p.panels(Layout::Eight, design, start, g.len()))
        {
            let k = g.len();
            let (blocks, tail) = seeds.as_chunks::<8>();
            for (s, block) in blocks.iter().zip(data.chunks_exact(8 * k)) {
                for (sum, col) in g.iter_mut().zip(block.as_chunks::<8>().0) {
                    // Carry the actual accumulator through every row. A
                    // partial dot here would change the reduction order.
                    for i in 0..8 {
                        *sum += s[i] * col[i];
                    }
                }
            }
            return transpose::<PANEL>(&rows[blocks.len() * 8 * k..], tail, g);
        }
        match self.shape().2 {
            2 => transpose::<2>(rows, seeds, g),
            4 => transpose::<4>(rows, seeds, g),
            _ => transpose::<PANEL>(rows, seeds, g),
        }
    }
}

fn packed_predict<const P: usize>(data: &[f64], rows: &[f64], beta: &[f64], tile: &mut [f64]) {
    let k = beta.len();
    let (blocks, tail) = tile.as_chunks_mut::<P>();
    for (dst, m) in blocks.iter_mut().zip(data.chunks_exact(P * k)) {
        let mut dots = [CompensatedSum::default(); P];
        for (xs, &b) in m.as_chunks::<P>().0.iter().zip(beta) {
            for (dot, &a) in dots.iter_mut().zip(xs) {
                dot.add_product(a, b);
            }
        }
        *dst = dots.map(|d| d.total());
    }
    predict::<1>(&rows[P * blocks.len() * k..], beta, tail);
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

#[test]
fn cache_panels_are_aligned_and_preserve_order_on_partial_tiles() {
    let source: Arc<[f64]> = (0..35 * 9).map(|i| (i % 31) as f64 / 27. - 0.5).collect();
    let pack = Packed::from_design(&source, 9, Layout::Eight).unwrap();
    let aligned = pack.panels(Layout::Eight, &source, 8, 9).unwrap();
    assert!(aligned.as_ptr().addr().is_multiple_of(64));
    assert!(pack.panels(Layout::Eight, &source, 7, 9).is_none());
    assert_eq!(RowKernel::CacheBoth(16).packing_bytes(usize::MAX, 9), None);
    let x = [0.125; 9];
    for start in [0, 7, 8, 16] {
        let rows = &source[start * 9..(start + 19) * 9];
        let mut expected = [0.; 19];
        predict::<1>(rows, &x, &mut expected);
        let kernel = RowKernel::CacheBoth(16);
        let mut actual = [f64::NAN; 19];
        kernel.predict(Some(&pack), &source, start, rows, &x, &mut actual);
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        for special in [1., -0., f64::from_bits(1)] {
            let mut seeds = [0.375; 19];
            seeds[6] = special;
            let mut g = [0.35; 9];
            let mut h = g;
            transpose::<PANEL>(rows, &seeds, &mut g);
            kernel.transpose(Some(&pack), &source, start, rows, &seeds, &mut h);
            assert_eq!(g.map(f64::to_bits), h.map(f64::to_bits));
        }
    }
}

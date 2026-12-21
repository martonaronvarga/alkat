//! Versioned, untimed features of admitted CPU placements. Each row describes
//! one complete value and VJP. These are logical counts, not hardware events.
use super::*;
use fusion::structural::{Reduction, Source};

pub const PHYSICAL_VERSION: u32 = 4;

/// Data shared across the legal candidates. No observations, identifiers,
/// calibration results or candidate outcomes are model inputs.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PhysicalGraph {
    pub source: &'static str,
    pub shape: Vec<usize>,
    pub parameters: usize,
    pub columns: usize,
    pub readers: usize,
    pub maps: usize,
    pub elementary_maps: usize,
    pub offset: bool,
    pub tanh: bool,
    pub square: bool,
    pub scale: bool,
    pub negative: bool,
    pub square_sum: bool,
    pub prior: bool,
    pub weight: bool,
    pub gather_runs: usize,
    pub adjacent_repeats: usize,
}

/// Combine with the exact recipe and the private and packing byte counts
/// on the corresponding alternative. No row counters for a generic control.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PhysicalPlacement {
    pub work: Option<RowWork>,
    pub tile_rows: usize,
    pub prefix_tail: usize,
    pub tail_rows: usize,
    pub dots: usize,
    pub panel: usize,
    pub panel_tail: usize,
    pub design_reads: usize,
    pub pack_elements: usize,
}

pub struct PhysicalFeatures {
    pub graph: PhysicalGraph,
    /// Same order as Portfolio::alternatives, including the reference if admitted.
    pub placements: Vec<PhysicalPlacement>,
}

impl Portfolio<'_> {
    /// Extract only the placements checked by discovery on this binding.
    /// No workspace, packed copy, learned price or timing is needed.
    pub fn physical_features(&self) -> Result<PhysicalFeatures, &'static str> {
        let p = &self.bound.plan;
        let mut graph = PhysicalGraph {
            parameters: p.dimension,
            ..Default::default()
        };
        for call in p.facts.lowered.calls() {
            match &p.nodes[call.origin().node].op {
                Op::Unary(op, _) => {
                    graph.maps += 1;
                    graph.elementary_maps += usize::from(*op != UnaryOp::Neg);
                }
                Op::Binary(_) => graph.maps += 1,
                _ => {}
            }
        }
        let (reduction, readers) = match Reduction::check(p) {
            Some(r) => (Some(r), 1),
            None => (Reduction::check_shared(p), 2),
        };
        let rows = if let Some(r) = &reduction {
            graph.source = r.label();
            graph.shape = vec![r.rows];
            graph.readers = readers;
            graph.offset = r.offset.is_some();
            graph.tanh = r.tanh;
            graph.square = r.square;
            graph.scale = r.scale.is_some();
            graph.negative = r.negative;
            graph.square_sum = r.square_sum;
            graph.prior = r.prior.is_some();
            graph.weight = r.weight.is_some();
            match r.source {
                Source::Direct => {}
                Source::Design { columns, .. } => graph.columns = columns,
                Source::Gather(node) => {
                    let Op::Gather(_, indices) = &p.nodes[node].op else {
                        return Err("unavailable gather");
                    };
                    graph.gather_runs = 1;
                    for pair in indices.windows(2) {
                        graph.gather_runs += usize::from(pair[0].checked_add(1) != Some(pair[1]));
                        graph.adjacent_repeats += usize::from(pair[0] == pair[1]);
                    }
                }
            }
            r.rows
        } else {
            let Op::Sum(v) = p.nodes[p.output.node].op else {
                return Err("missing traversal domain");
            };
            let shape = &p.nodes[v.node].shape;
            graph.source = "map";
            graph.shape = shape.axes().to_vec();
            shape.elements()
        };
        let placements = self
            .alternatives()
            .iter()
            .map(|c| describe(&c.recipe, reduction.as_ref(), rows, graph.columns))
            .collect::<Result<_, _>>()?;
        Ok(PhysicalFeatures { graph, placements })
    }
}

fn describe(
    recipe: &Recipe,
    reduction: Option<&Reduction>,
    n: usize,
    columns: usize,
) -> Result<PhysicalPlacement, &'static str> {
    let mut placement = PhysicalPlacement::default();
    let mut prefix = 0;
    let (work, kernel) = match *recipe {
        Recipe::Materialized => return Ok(placement),
        Recipe::Joint(width) | Recipe::Traversal { width, .. } => {
            placement.tile_rows = width;
            placement.tail_rows = n % width;
            return Ok(placement);
        }
        Recipe::Rows(storage, kernel) => {
            let r = reduction.ok_or("missing reduction")?;
            let direct = matches!(r.source, Source::Direct);
            // A direct delayed pullback keeps residuals in the future
            // gradient, with no prediction reads or separate allocation.
            let saved = match storage {
                StructuralStorage::Prefix(count) => {
                    prefix = count;
                    count
                }
                StructuralStorage::Retain => n,
                StructuralStorage::Direct if direct && r.square_sum => n,
                _ => 0,
            };
            let replayed = if r.replays_rows() { n - saved } else { 0 };
            if columns != 0 {
                placement.tile_rows = usize::from(kernel.tile_rows());
            }
            (
                RowWork {
                    predictions: if direct {
                        0
                    } else {
                        n.checked_add(replayed).ok_or("row overflow")?
                    },
                    saved,
                    read: saved,
                    replayed,
                    seed_only: r.seed_only(),
                },
                kernel,
            )
        }
        Recipe::Shared(policy) | Recipe::SharedLoop(policy, _) => {
            let kernel = match *recipe {
                Recipe::SharedLoop(_, k) => k,
                _ => RowKernel::Fixed,
            };
            let replayed = if policy == Sharing::Separate { n } else { 0 };
            let saved = if policy == Sharing::Common { 0 } else { n };
            placement.tile_rows = if policy == Sharing::Region {
                n
            } else {
                usize::from(kernel.tile_rows())
            };
            (
                RowWork {
                    predictions: n.checked_add(replayed).ok_or("row overflow")?,
                    saved,
                    read: saved,
                    replayed,
                    seed_only: false,
                },
                kernel,
            )
        }
        _ => return Err("unsupported physical placement"),
    };
    if placement.tile_rows != 0 {
        // A saved prefix and its live suffix are tiled independently.
        placement.prefix_tail = prefix % placement.tile_rows;
        placement.tail_rows = (n - prefix) % placement.tile_rows;
    }
    if columns != 0 {
        (_, placement.dots, placement.panel) = kernel.shape();
        placement.panel_tail = columns % placement.panel;
        // The transpose still reads every original row, even with packed dots.
        placement.design_reads = work
            .predictions
            .checked_add(n)
            .and_then(|v| v.checked_mul(columns))
            .ok_or("design work overflow")?;
        if kernel == RowKernel::Packed {
            placement.pack_elements = n.checked_mul(columns).ok_or("packing overflow")?;
        }
    }
    placement.work = Some(work);
    Ok(placement)
}

//! Checked native read permutations for one fixed index pattern.
//! Store original occurrences, never coefficients, weights or predictions.
use super::*;
use registration::{Data, Operation};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum IndexOrder {
    /// Share a source read across rows with the same index or CSR mask.
    Grouped,
    /// Traverse the transpose one destination at a time.
    Segmented,
    /// Use grouped prediction and a segmented transpose together.
    Both,
}

impl IndexOrder {
    pub fn name(self) -> &'static str {
        match self {
            Self::Grouped => "grouped",
            Self::Segmented => "segmented",
            Self::Both => "both",
        }
    }

    pub(in crate::model::tensor) fn grouped(self) -> bool {
        self != Self::Segmented
    }
    pub(in crate::model::tensor) fn segmented(self) -> bool {
        self != Self::Grouped
    }
}

#[derive(Clone, Copy)]
pub(super) enum Pattern<'a> {
    Gather(&'a [usize], usize),
    Csr {
        offsets: &'a [usize],
        indices: &'a [usize],
        columns: usize,
    },
}

fn indices(p: &Plan, arg: Value) -> Option<&[usize]> {
    let Op::Registered(op) = &p.nodes[arg.node].op else {
        return None;
    };
    let Operation::Data(Data::Index(ids)) = &**op else {
        return None;
    };
    Some(ids)
}

impl Pattern<'_> {
    // Restrict replay to one reachable producer, an active real operand and
    // a fully identified graph. Never infer sparse semantics from a signature.
    pub(super) fn site(bound: &BoundProgram) -> Option<(usize, Pattern<'_>)> {
        let p = &bound.plan;
        if p.facts.plan_views {
            return None;
        }
        let mut found = None;
        for (i, node) in p.nodes.iter().enumerate() {
            let (operand, pattern) = match &node.op {
                Op::Gather(v, ids) if p.active[i] => {
                    (*v, Pattern::Gather(ids, p.nodes[v.node].shape.elements))
                }
                Op::Registered(op) => match &**op {
                    Operation::Data(Data::Index(_)) => continue,
                    Operation::Native(_) if p.active[i] && sparse::is_csr(bound, i) => {
                        let [a, b, _, v] = op.inputs() else {
                            return None;
                        };
                        (
                            *v,
                            Pattern::Csr {
                                offsets: indices(p, *a)?,
                                indices: indices(p, *b)?,
                                columns: p.nodes[v.node].shape.elements,
                            },
                        )
                    }
                    _ => return None,
                },
                Op::Cond(_) | Op::Scan(_) | Op::Matmul { .. } => return None,
                _ => continue,
            };
            if found.is_some() || !matches!(p.nodes[operand.node].op, Op::Input(_)) {
                return None;
            }
            found = Some((i, pattern));
        }
        found
    }

    pub(super) fn rows(self) -> usize {
        match self {
            Self::Gather(ids, _) => ids.len(),
            Self::Csr { offsets, .. } => offsets.len() - 1,
        }
    }

    pub(super) fn bytes(self, order: IndexOrder) -> Option<usize> {
        // Only the permutation uses compact ordinals. If a length cannot
        // be represented, leave the original usize traversal available.
        let n = self.rows();
        u32::try_from(n).ok()?;
        let words = match self {
            Self::Gather(_, width) => n.checked_add(width)?,
            Self::Csr {
                indices, columns, ..
            } => {
                let rows = if order.grouped() {
                    n.checked_mul(2)?
                } else {
                    0
                };
                if order.segmented() {
                    u32::try_from(indices.len()).ok()?;
                    indices
                        .len()
                        .checked_mul(2)?
                        .checked_add(columns)?
                        .checked_add(rows)?
                } else {
                    rows
                }
            }
        };
        words
            .checked_mul(size_of::<u32>())?
            .checked_add(size_of::<Traversal>() + 2 * size_of::<usize>())
            .filter(|&n| n <= isize::MAX as usize)
    }

    pub(super) fn prepare(
        self,
        node: usize,
        order: IndexOrder,
    ) -> Result<Arc<Traversal>, &'static str> {
        self.bytes(order).ok_or("index order overflow")?;
        let map = match self {
            Self::Gather(ids, width) => Map::Gather(Segments::new(
                ids,
                width,
                ids.iter().enumerate().map(|(i, &j)| (j, i as u32)),
            )?),
            Self::Csr {
                offsets,
                indices,
                columns,
            } => {
                let mut rows = Box::default();
                if order.grouped() {
                    let mask = |i: u32| &indices[offsets[i as usize]..offsets[i as usize + 1]];
                    rows = buffer::<(u32, u32)>(self.rows())?;
                    for (i, pair) in rows.iter_mut().enumerate() {
                        pair.1 = i as u32;
                    }
                    rows.sort_unstable_by(|&(_, i), &(_, j)| mask(i).cmp(mask(j)).then(i.cmp(&j)));
                    for group in rows.chunk_by_mut(|&(_, i), &(_, j)| mask(i) == mask(j)) {
                        let first = group[0].1;
                        for row in group {
                            row.0 = first;
                        }
                    }
                }
                let reverse = if order.segmented() {
                    let entries = offsets.windows(2).enumerate().flat_map(|(i, span)| {
                        (span[0]..span[1]).map(move |e| (indices[e], (i as u32, e as u32)))
                    });
                    Some(Segments::new(indices, columns, entries)?)
                } else {
                    None
                };
                Map::Csr { rows, reverse }
            }
        };
        Ok(Arc::new(Traversal { node, order, map }))
    }
}

fn buffer<T: Default + Copy>(n: usize) -> Result<Box<[T]>, &'static str> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| "cannot allocate index order")?;
    v.resize(n, T::default());
    Ok(v.into_boxed_slice())
}

// Stable counting sort. Prefix ends are exclusive. Visiting the original
// entries backwards and decrementing their destination's end before writing
// places every earlier occurrence before every later one in that segment.
// The same array now holds starts, including empty destinations.
struct Segments<T> {
    starts: Box<[u32]>,
    items: Box<[T]>,
}

impl<T: Default + Copy> Segments<T> {
    fn new(
        ids: &[usize],
        columns: usize,
        items: impl DoubleEndedIterator<Item = (usize, T)>,
    ) -> Result<Self, &'static str> {
        let mut starts = buffer::<u32>(columns)?;
        let mut result = buffer(ids.len())?;
        for &d in ids {
            starts[d] += 1;
        }
        let mut end = 0;
        for v in &mut starts {
            end += *v;
            *v = end;
        }
        for (d, item) in items.rev() {
            starts[d] -= 1;
            result[starts[d] as usize] = item;
        }
        Ok(Self {
            starts,
            items: result,
        })
    }

    fn occupied(&self) -> impl Iterator<Item = (usize, &[T])> {
        self.starts.iter().enumerate().filter_map(|(j, &start)| {
            let end = self
                .starts
                .get(j + 1)
                .map_or(self.items.len(), |&e| e as usize);
            let group = &self.items[start as usize..end];
            (!group.is_empty()).then_some((j, group))
        })
    }
}

enum Map {
    Gather(Segments<u32>),
    Csr {
        // (representative mask row, original row)
        rows: Box<[(u32, u32)]>,
        // Original (row, stored entry) pairs per coefficient.
        reverse: Option<Segments<(u32, u32)>>,
    },
}

pub(in crate::model::tensor) struct Traversal {
    pub(super) node: usize,
    pub(in crate::model::tensor) order: IndexOrder,
    map: Map,
}

impl Traversal {
    pub(in crate::model::tensor) fn groups(&self) -> impl Iterator<Item = &[(u32, u32)]> {
        let Map::Csr { rows, .. } = &self.map else {
            unreachable!("checked CSR site")
        };
        rows.chunk_by(|a, b| a.0 == b.0)
    }

    pub(in crate::model::tensor) fn segments(
        &self,
    ) -> impl Iterator<Item = (usize, &[(u32, u32)])> {
        let Map::Csr {
            reverse: Some(order),
            ..
        } = &self.map
        else {
            unreachable!("checked CSR transpose")
        };
        order.occupied()
    }

    pub(super) fn gather(&self, input: &[f64], out: &mut [f64]) {
        let Map::Gather(segments) = &self.map else {
            unreachable!("checked gather site")
        };
        for (j, group) in segments.occupied() {
            let v = input[j];
            for &i in group {
                out[i as usize] = v;
            }
        }
    }

    pub(super) fn scatter(&self, adjoints: &mut [f64], dst: usize, src: usize) {
        let Map::Gather(segments) = &self.map else {
            unreachable!("checked gather site")
        };
        for (j, group) in segments.occupied() {
            let mut value = adjoints[dst + j];
            for &i in group {
                value += adjoints[src + i as usize];
            }
            adjoints[dst + j] = value;
        }
    }
}

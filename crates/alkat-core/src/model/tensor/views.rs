//! Bounded equality saturation for the immutable part of binding preparation.
//! Equivalence here is decidable: compare the leaf identity, output shape
//! and every row-major read address. Interning by this normal form performs
//! congruence closure without union-find or speculative floating-point rules.
use super::{Plan, Shape, binding::Fixed, kernels, lowering::Operation};
use std::sync::Arc;

// Bound the scan, retained alternatives, and search independently. Work
// includes index visits (including equality checks) and extraction states.
// Never use a wall clock or a hash table's iteration order as a cutoff.
const MAX_REGION: usize = 4096;
const MAX_CLASSES: usize = 64;
const MAX_NODES: usize = 256;
const MAX_WORK: usize = 1 << 20;
const MAX_STATES: usize = 4096;

struct Budget {
    nodes: usize,
    work: usize,
}

impl Budget {
    fn spend(&mut self, n: usize) -> Option<()> {
        self.work = self.work.checked_sub(n)?;
        Some(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Source {
    Leaf(usize),
    Class(usize),
}

#[derive(Clone)]
struct Read {
    composed: bool,
    source: Source,
    indices: Arc<[usize]>,
}

// All members of a class have the same proven immutable origin and
// admitted, finite, parameter-independent values at every binding.
struct Class {
    leaf: usize,
    shape: Shape,
    absolute: Arc<[usize]>,
    alternatives: Vec<Read>,
    required: bool,
}

impl Class {
    fn insert(&mut self, read: Read, budget: &mut Budget) -> Option<()> {
        for existing in &self.alternatives {
            if existing.source == read.source {
                budget.spend(read.indices.len())?;
                if existing.indices == read.indices {
                    return Some(());
                }
            }
        }
        budget.nodes = budget.nodes.checked_sub(1)?;
        self.alternatives.push(read);
        Some(())
    }
}

fn compose(outer: &[usize], inner: &[usize], budget: &mut Budget) -> Option<Arc<[usize]>> {
    budget.spend(outer.len())?;
    outer
        .iter()
        .map(|&i| inner.get(i).copied())
        .collect::<Option<_>>()
}

#[derive(Default)]
struct Graph {
    classes: Vec<Class>,
    // Each admitted gather denotes a class. Only values crossing out of
    // the view region must be published to the original native slots.
    gathers: Vec<(usize, usize, bool)>,
    original_elements: usize,
}

impl Graph {
    fn gather(
        &mut self,
        node: usize,
        shape: &Shape,
        read: Read,
        budget: &mut Budget,
    ) -> Option<usize> {
        let (leaf, absolute) = match read.source {
            Source::Leaf(i) => (i, Arc::clone(&read.indices)),
            Source::Class(i) => {
                let parent = &self.classes[i];
                (
                    parent.leaf,
                    compose(&read.indices, &parent.absolute, budget)?,
                )
            }
        };
        let mut id = self.classes.len();
        for (i, class) in self.classes.iter().enumerate() {
            if class.leaf != leaf || class.shape.elements != shape.elements {
                continue;
            }
            budget.spend(shape.axes.len() + absolute.len())?;
            if class.shape == *shape && class.absolute == absolute {
                id = i;
                break;
            }
        }
        if id == self.classes.len() {
            if id == MAX_CLASSES {
                return None;
            }
            self.classes.push(Class {
                leaf,
                shape: shape.clone(),
                absolute,
                alternatives: Vec::new(),
                required: false,
            });
        }
        // An identity or inverse permutation may close a cycle after
        // merging. Orient every retained edge towards an earlier class.
        if !matches!(read.source, Source::Class(parent) if parent >= id) {
            self.classes[id].insert(read, budget)?;
        }
        self.original_elements = self.original_elements.checked_add(shape.elements)?;
        self.gathers.push((node, id, false));
        Some(id)
    }

    fn collect(plan: &Plan, budget: &mut Budget) -> Option<Self> {
        if plan.nodes.len() > MAX_REGION {
            return None;
        }
        let mut graph = Self::default();
        let mut sources = vec![None; plan.nodes.len()];
        let mut owners: Vec<_> = (0..plan.nodes.len()).collect();
        let mut escapes = vec![false; plan.nodes.len()];
        for call in plan.facts.lowered.calls() {
            let i = call.origin().node;
            budget.spend(1)?;
            // A reshape only renames the flat storage. Its checked logical
            // shape stays on the original node, including at a region exit.
            if let Some(v) = call.alias() {
                owners[i] = owners[v.node];
                sources[i] = sources[v.node];
                continue;
            }
            if plan.facts.immutable_source(i) {
                match call.operation(&plan.nodes) {
                    Operation::Data(_) | Operation::Constant(_) => {
                        sources[i] = Some(Source::Leaf(i));
                        continue;
                    }
                    Operation::Gather(v, indices) if plan.facts.binding_fixed(i) => {
                        if let Some(source) = sources[v.node] {
                            // Borrow the already validated map by sharing its
                            // allocation. No dense map is built for a reshape.
                            let super::Op::Gather(_, map) = &plan.nodes[i].op else {
                                return None;
                            };
                            budget.spend(indices.len())?;
                            let read = Read {
                                composed: false,
                                source,
                                indices: Arc::clone(map),
                            };
                            let id = graph.gather(i, &plan.nodes[i].shape, read, budget)?;
                            sources[i] = Some(Source::Class(id));
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            // All other operations, even fixed arithmetic, are barriers.
            for input in call.operands() {
                budget.spend(1)?;
                escapes[owners[input]] = true;
            }
        }
        escapes[owners[plan.output.node]] = true;
        for &mut (node, id, ref mut publish) in &mut graph.gathers {
            *publish = escapes[node];
            graph.classes[id].required |= *publish;
        }
        Some(graph)
    }

    // Saturate gather(gather(x, a), b) = gather(x, a[b]). Since all
    // original alternatives are interned before this pass and parents
    // precede children, one topological sweep reaches the fixed point.
    fn saturate(&mut self, budget: &mut Budget) -> Option<()> {
        for i in 0..self.classes.len() {
            let (parents, rest) = self.classes.split_at_mut(i);
            let class = &mut rest[0];
            for index in 0..class.alternatives.len() {
                let read = class.alternatives[index].clone();
                if let Source::Class(parent) = read.source {
                    for inner in &parents[parent].alternatives {
                        budget.spend(1)?;
                        let indices = compose(&read.indices, &inner.indices, budget)?;
                        class.insert(
                            Read {
                                composed: true,
                                source: inner.source,
                                indices,
                            },
                            budget,
                        )?;
                    }
                }
            }
        }
        Some(())
    }
}

// A contiguous range borrows an existing allocation. Other layouts need
// a dense payload for the original consumers. Keep irregular maps explicit.
#[derive(Clone, Debug)]
enum Layout {
    Slice {
        start: usize,
        len: usize,
    },
    Strided {
        start: usize,
        stride: isize,
        len: usize,
    },
    Indexed {
        map: Arc<[usize]>,
        composed: bool,
    },
}

impl Layout {
    fn recognize(read: &Read, budget: &mut Budget) -> Option<Self> {
        let map = &read.indices;
        budget.spend(map.len())?;
        let len = map.len();
        let start = map.first().copied().unwrap_or(0);
        // All indices were checked against f64 extents bounded by isize::MAX / 8.
        let stride = map.get(1).map_or(1, |&i| i as isize - start as isize);
        if !map
            .windows(2)
            .all(|p| p[1] as isize - p[0] as isize == stride)
        {
            Some(Self::Indexed {
                map: Arc::clone(map),
                composed: read.composed,
            })
        } else if stride == 1 {
            Some(Self::Slice { start, len })
        } else {
            Some(Self::Strided { start, stride, len })
        }
    }

    fn cost(&self) -> Cost {
        let (elements, indices, extra) = match self {
            Self::Slice { .. } => (0, 0, 0),
            Self::Strided { len, .. } => (*len, 0, 0),
            Self::Indexed { map, composed } => (
                map.len(),
                map.len(),
                if *composed { size_of_val(&**map) } else { 0 },
            ),
        };
        Cost {
            bytes: elements * size_of::<f64>() + extra,
            elements,
            indices,
            steps: 1,
        }
    }
}

#[derive(Clone, Debug)]
struct Step {
    source: Source,
    layout: Layout,
}

// One plan plus one binding. Authored index arrays already exist and
// contiguous windows share storage. Break payload ties by derived f64
// count, indirect reads and step count. MAX_WORK bounds all these sums.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Cost {
    bytes: usize,
    elements: usize,
    indices: usize,
    steps: usize,
}

struct Search {
    options: Vec<Vec<Step>>,
    remaining: usize,
    best: Option<(Cost, Vec<Option<usize>>)>,
}

impl Search {
    // At most MAX_CLASSES frames. Descend from consumers to producers,
    // adding a demanded class exactly once even under overlapping views.
    fn extract(
        &mut self,
        end: usize,
        demand: u64,
        choices: &mut [Option<usize>],
        cost: Cost,
    ) -> Option<()> {
        self.remaining = self.remaining.checked_sub(1)?;
        if self.best.as_ref().is_some_and(|(best, _)| cost >= *best) {
            return Some(());
        }
        let Some(i) = (0..end).rev().find(|i| demand & (1 << i) != 0) else {
            self.best = Some((cost, choices.to_vec()));
            return Some(());
        };
        for j in 0..self.options[i].len() {
            let step = &self.options[i][j];
            let demand = match step.source {
                Source::Class(parent) => demand | (1 << parent),
                Source::Leaf(_) => demand,
            };
            let delta = step.layout.cost();
            choices[i] = Some(j);
            self.extract(
                i,
                demand,
                choices,
                Cost {
                    bytes: cost.bytes + delta.bytes,
                    elements: cost.elements + delta.elements,
                    indices: cost.indices + delta.indices,
                    steps: cost.steps + 1,
                },
            )?;
        }
        choices[i] = None;
        Some(())
    }
}

pub(super) struct Recipe {
    steps: Box<[Option<Step>]>,
    outputs: Box<[(usize, Option<usize>)]>,
    elements: usize,
}

fn plan_views(plan: &Plan, mut budget: Budget, states: usize) -> Option<Recipe> {
    let mut graph = Graph::collect(plan, &mut budget)?;
    if graph.gathers.is_empty() {
        return None;
    }
    graph.saturate(&mut budget)?;
    let mut options = Vec::new();
    let mut demand = 0;
    for (i, class) in graph.classes.into_iter().enumerate() {
        if class.required {
            demand |= 1_u64 << i;
        }
        let mut steps = Vec::new();
        for read in class.alternatives {
            let layout = Layout::recognize(&read, &mut budget)?;
            steps.push(Step {
                source: read.source,
                layout,
            });
        }
        options.push(steps);
    }
    let n = options.len();
    let mut search = Search {
        options,
        remaining: states,
        best: None,
    };
    search.extract(n, demand, &mut vec![None; n], Cost::default())?;
    let (cost, chosen) = search.best?;
    if cost.bytes >= graph.original_elements.checked_mul(size_of::<f64>())? {
        return None;
    }
    let steps = search
        .options
        .into_iter()
        .zip(chosen)
        .map(|(mut options, pick)| pick.map(|j| options.swap_remove(j)))
        .collect();
    let outputs = graph
        .gathers
        .into_iter()
        .map(|(node, class, publish)| (node, publish.then_some(class)))
        .collect();
    Some(Recipe {
        steps,
        outputs,
        elements: cost.elements,
    })
}

pub(super) fn compile(plan: &Plan) -> Option<Box<Recipe>> {
    plan_views(
        plan,
        Budget {
            nodes: MAX_NODES,
            work: MAX_WORK,
        },
        MAX_STATES,
    )
    .map(Box::new)
}

#[derive(Clone)]
pub(super) struct Window {
    storage: Arc<[f64]>,
    start: usize,
    len: usize,
}

impl Window {
    fn full(storage: &Arc<[f64]>) -> Self {
        Self {
            storage: Arc::clone(storage),
            start: 0,
            len: storage.len(),
        }
    }

    pub(super) fn values(&self) -> &[f64] {
        &self.storage[self.start..self.start + self.len]
    }

    fn read(&self, layout: &Layout) -> Self {
        let input = self.values();
        let storage: Arc<[f64]> = match layout {
            Layout::Slice { start, len } => {
                return Self {
                    storage: Arc::clone(&self.storage),
                    start: self.start + start,
                    len: *len,
                };
            }
            Layout::Strided { start, stride, len } => (0..*len)
                .map(|i| {
                    input[start
                        .checked_add_signed(*stride * i as isize)
                        .expect("checked read map")]
                })
                .collect(),
            Layout::Indexed { map, .. } => {
                let mut out = vec![0.; map.len()];
                kernels::gather_forward(input, map, &mut out);
                out.into()
            }
        };
        Self {
            start: 0,
            len: storage.len(),
            storage,
        }
    }
}

impl Recipe {
    // Reserve all selected materializations or decline as a unit. The
    // ordinary binding pass remains responsible for every other builtin.
    pub(super) fn prepare(
        &self,
        plan: &Plan,
        data: &[Arc<[f64]>],
        limit: usize,
    ) -> Option<(Vec<Option<Fixed>>, usize)> {
        let bytes = self.elements.checked_mul(size_of::<f64>())?;
        if bytes > limit {
            return None;
        }
        let mut ready: Vec<Option<Window>> = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            let result = if let Some(step) = step {
                let leaf;
                let source = match step.source {
                    Source::Leaf(i) => {
                        leaf = Window::full(match &plan.nodes[i].op {
                            super::Op::Data(j) => &data[*j],
                            super::Op::Constant(values) => values,
                            _ => return None,
                        });
                        &leaf
                    }
                    Source::Class(i) => ready.get(i)?.as_ref()?,
                };
                Some(source.read(&step.layout))
            } else {
                None
            };
            ready.push(result);
        }
        let mut fixed = Vec::new();
        for &(node, id) in &self.outputs {
            fixed.resize_with(node + 1, || None);
            fixed[node] = Some(match id {
                Some(i) => Fixed::View(Box::new(ready[i].as_ref()?.clone())),
                None => Fixed::Elided,
            });
        }
        Some((fixed, bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BinaryOp, RegionBuilder, TensorProgram, UnaryOp};
    use super::*;
    fn shape(n: usize) -> Shape {
        Shape::new(vec![n]).unwrap()
    }

    fn overlapping(mask: u32) -> TensorProgram {
        let mut b = RegionBuilder::new();
        let data = b.data("d", shape(7)).unwrap();
        let packed = b.gather(data, shape(6), vec![6, 5, 4, 3, 2, 1]).unwrap();
        let alias = b.reshape(packed, Shape::new(vec![2, 3]).unwrap()).unwrap();
        let mut result = None;
        for start in 0..3 {
            if mask & (1 << start) == 0 {
                continue;
            }
            let view = b
                .gather(alias, shape(4), (start..start + 4).collect())
                .unwrap();
            result = Some(match result {
                None => view,
                Some(previous) => b.binary(BinaryOp::Add, previous, view).unwrap(),
            });
        }
        b.compile_with_immutable_views(result.unwrap()).unwrap()
    }

    #[test]
    fn exhaustive_shared_windows_charge_the_permutation_once() {
        let data = [0., 1., 2., 3., 4., 5., 6.];
        for mask in 1_u32..8 {
            let program = overlapping(mask);
            let recipe = program.plan.facts.views.as_ref().unwrap();
            // Every output can copy four direct reads, or borrow a window
            // of the same six-element packed buffer. Exhaust all mixtures.
            let expected = (0_u32..8)
                .map(|picks| {
                    let windows = mask & picks;
                    6 * usize::from(windows != 0) + 4 * (mask & !picks).count_ones() as usize
                })
                .min()
                .unwrap();
            assert_eq!(recipe.elements, expected);
            let bound = program.bind(&[("d", &data)]).unwrap();
            assert!(matches!(bound.fixed(1), Some(Fixed::Elided)));
            let mut arrays = recipe
                .outputs
                .iter()
                .filter_map(|&(i, _)| match bound.fixed(i)? {
                    Fixed::View(v) => Some(&v.storage),
                    _ => None,
                });
            let first = arrays.next().unwrap();
            assert_eq!(first.len(), expected);
            assert!(arrays.all(|storage| Arc::ptr_eq(first, storage)));
            let mut actual = [0.; 4];
            bound
                .evaluate(&[], &mut actual, &mut bound.workspace())
                .unwrap();
            let wanted: [f64; 4] = std::array::from_fn(|i| {
                (0..3)
                    .filter(|start| mask & (1 << start) != 0)
                    .map(|start| [6., 5., 4., 3., 2., 1.][i + start])
                    .sum()
            });
            assert_eq!(actual, wanted);
        }
    }

    #[test]
    fn exhaustion_discards_even_a_partial_winner_and_keeps_canonical_execution() {
        let program = overlapping(7);
        let budget = || Budget {
            nodes: MAX_NODES,
            work: MAX_WORK,
        };
        for _ in 0..2 {
            assert!(
                plan_views(
                    &program.plan,
                    Budget {
                        nodes: 1,
                        ..budget()
                    },
                    MAX_STATES
                )
                .is_none()
            );
            assert!(
                plan_views(
                    &program.plan,
                    Budget {
                        work: 3,
                        ..budget()
                    },
                    MAX_STATES
                )
                .is_none()
            );
            // The first complete (shared) plan fits in five visits, but
            // the next comparison does not.
            assert!(plan_views(&program.plan, budget(), 5).is_none());
        }
        let mut b = RegionBuilder::new();
        let mut x = b.constant(shape(2), vec![4., 7.]).unwrap();
        for len in 1..=MAX_CLASSES + 1 {
            x = b.gather(x, shape(len), vec![0; len]).unwrap();
        }
        let plan = b.compile_with_immutable_views(x).unwrap();
        assert!(plan.plan.facts.views.is_none());
        let bound = plan.bind(&[]).unwrap();
        assert!(matches!(bound.fixed(1), Some(Fixed::Value(_))));
        let mut output = vec![0.; MAX_CLASSES + 1];
        bound
            .evaluate(&[], &mut output, &mut bound.workspace())
            .unwrap();
        assert_eq!(output, vec![4.; MAX_CLASSES + 1]);
    }

    #[test]
    fn an_expanded_index_table_cannot_pay_for_a_tiny_removed_buffer() {
        let mut b = RegionBuilder::new();
        let data = b.data("d", shape(3)).unwrap();
        let packed = b.gather(data, shape(2), vec![2, 0]).unwrap();
        let out = b
            .gather(packed, shape(8), vec![0, 1, 1, 0, 1, 0, 0, 1])
            .unwrap();
        let p = b.compile_with_immutable_views(out).unwrap();
        // Composing saves two f64s but adds eight usize indices.
        assert!(p.plan.facts.views.is_none());
    }

    #[test]
    fn merged_identities_are_acyclic_and_slices_retain_the_correct_leaf() {
        let mut b = RegionBuilder::new();
        let data = b.data("a", shape(4)).unwrap();
        let other = b.data("b", shape(4)).unwrap();
        let a = b.gather(data, shape(3), vec![1, 2, 3]).unwrap();
        let duplicate = b.gather(a, shape(3), vec![0, 1, 2]).unwrap();
        let reversed = b.gather(duplicate, shape(3), vec![2, 1, 0]).unwrap();
        let restored = b.gather(reversed, shape(3), vec![2, 1, 0]).unwrap();
        let rhs = b.gather(other, shape(3), vec![1, 2, 3]).unwrap();
        let total = b.binary(BinaryOp::Subtract, restored, rhs).unwrap();
        let p = b.compile_with_immutable_views(total).unwrap();
        let recipe = p.plan.facts.views.as_ref().unwrap();
        assert_eq!(recipe.elements, 0);
        assert_eq!(recipe.steps.len(), 3);
        assert!(recipe.steps[1].is_none());
        let bound = p
            .bind(&[("a", &[0., 1., 2., 3.]), ("b", &[4., 5., 6., 7.])])
            .unwrap();
        let mut out = [0.; 3];
        bound
            .evaluate(&[], &mut out, &mut bound.workspace())
            .unwrap();
        assert_eq!(out, [-4.; 3]);
        let next = bound.rebind("b", &[10., 2., 3., 4.]).unwrap();
        next.evaluate(&[], &mut out, &mut bound.workspace())
            .unwrap();
        assert_eq!(out, [-1.; 3]);
    }

    #[test]
    fn specialization_repeats_planning_and_arithmetic_remains_an_admission_barrier() {
        let mut b = RegionBuilder::new();
        let data = b.data("d", Shape::new(vec![1, 3]).unwrap()).unwrap();
        let permuted = b
            .gather(data, Shape::new(vec![1, 3]).unwrap(), vec![2, 0, 1])
            .unwrap();
        let out = b
            .gather(permuted, Shape::new(vec![1, 2]).unwrap(), vec![1, 2])
            .unwrap();
        let template = b.compile_with_immutable_views(out).unwrap();
        let p = template
            .bind_rows(2, &["d"], &[("d", &[0., 1., 2., 3., 4., 5.])])
            .unwrap();
        assert_eq!(p.plan.facts.views.as_ref().unwrap().elements, 4);
        let mut actual = [0.; 4];
        p.evaluate(&[], &mut actual, &mut p.workspace()).unwrap();
        assert_eq!(actual, [0., 1., 3., 4.]);

        let mut b = RegionBuilder::new();
        let x = b.constant(shape(2), vec![1., -1.]).unwrap();
        let log = b.unary(UnaryOp::Log, x).unwrap();
        let valid_element = b.gather(log, shape(1), vec![0]).unwrap();
        let p = b.compile_with_immutable_views(valid_element).unwrap();
        assert!(p.plan.facts.views.is_none());
        let bound = p.bind(&[]).unwrap();
        assert!(matches!(bound.fixed(log.node), Some(Fixed::Numerical)));
        let mut out = [19.];
        assert!(matches!(
            bound.evaluate(&[], &mut out, &mut bound.workspace()),
            Err(super::super::E::Numerical)
        ));
        assert_eq!(out, [19.]);
    }
}

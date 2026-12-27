//! Match the same checked affine grammar across lexical regions and local SSA.
use super::*;
use crate::model::tensor::LikelihoodNode as Node;
use std::collections::{BTreeMap, BTreeSet};

const MAX_MATCH_STEPS: usize = 128;

// Scoped to discovery on one immutable binding. Even a declined pack shared
// by several likelihoods needs only one scan of its authored input edges.
pub(super) type Packs = BTreeMap<usize, Option<Range<usize>>>;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Site {
    outer: usize,
    local: Option<usize>,
}
impl Site {
    fn assembly(outer: usize) -> Self {
        Self { outer, local: None }
    }

    fn tensor(self, local: usize) -> Self {
        Self {
            local: Some(local),
            ..self
        }
    }
}

// Scoped identities survive cold matching. Coordinates or equal floating
// point contents alone cannot prove a common producer on the next binding.
#[cfg(alkat_l42_joint)]
#[derive(Clone, Copy)]
pub(super) struct Projection {
    // Both products and designs must be actual tensor operations. Store
    // their local IDs without another optional tag. Cut owns design.outer.
    pub matrix: (usize, usize),
    pub design_local: usize,
    pub pack: usize,
}

pub(super) struct Cut {
    #[cfg(alkat_l42_joint)]
    pub projection: Projection,
    pub nodes: Box<[usize]>,
    pub complete: bool,
    pub report: (usize, usize, usize),
    pub design: usize,
}

struct Matcher<'a, 'p> {
    checked: &'a Recognition<'a>,
    packs: &'p mut Packs,
    seen: BTreeSet<Site>,
    formals: BTreeSet<(usize, usize)>,
    steps: usize,
    design: Option<usize>,
    #[cfg(alkat_l42_joint)]
    projection: Option<Projection>,
}

impl<'a> Matcher<'a, '_> {
    fn region(&self, site: Site) -> Option<(&'a Call, &'a BoundProgram)> {
        self.checked.region(site.outer)
    }

    // Follow only whole-operand lexical reads and checked flat aliases.
    // The consumer's authored shape is inspected before following this path.
    fn normalize(&mut self, mut site: Site) -> Option<Site> {
        loop {
            self.steps = self.steps.checked_sub(1)?;
            self.seen.insert(site);
            if let Some(local) = site.local {
                let (call, program) = self.region(site)?;
                site = match program.likelihood_node(local)? {
                    Node::View(input) => site.tensor(input),
                    Node::Input(slot) => {
                        self.formals.insert((site.outer, slot));
                        Site::assembly(*call.inputs.get(slot)?)
                    }
                    _ => return Some(site),
                };
            } else {
                match self.checked.binding.nodes[site.outer] {
                    Op::Parameter(_) | Op::Constant(_) => return Some(site),
                    Op::Region(_) => {
                        let (call, program) = self.region(site)?;
                        if call.parameter_pack {
                            return Some(site);
                        }
                        site = site.tensor(program.likelihood_output());
                    }
                    _ => return None,
                }
            }
        }
    }

    fn operation(&self, site: Site) -> Option<Node<'a>> {
        self.region(site)?.1.likelihood_node(site.local?)
    }

    fn shape(&self, site: Site) -> Option<&'a [usize]> {
        Some(self.region(site)?.1.likelihood_shape(site.local?)?.axes())
    }

    fn fixed(&self, site: Site) -> Option<Arc<[f64]>> {
        let Node::Fixed(values) = self.operation(site)? else {
            return None;
        };
        Some(Arc::clone(values))
    }

    fn scalar(&self, site: Site) -> Option<LikelihoodScalar> {
        if site.local.is_none() {
            return self.checked.scalar(site.outer);
        }
        let values = self.fixed(site)?;
        let [value] = *values else { return None };
        Some(LikelihoodScalar::Fixed(value))
    }

    fn matrix(&mut self, site: Site, rows: usize) -> Option<AffinePredictor> {
        let Node::Matrix([design, coefficients], matrix) = self.operation(site)? else {
            return None;
        };
        let design = site.tensor(design);
        let coefficients = site.tensor(coefficients);
        let [n, columns] = self.shape(design)? else {
            return None;
        };
        if *n != rows
            || *columns == 0
            || self.shape(coefficients)? != [*columns, 1]
            || self.shape(site)? != [rows, 1]
        {
            return None;
        }
        let design = self.normalize(design)?;
        self.design = Some(design.outer);
        let coefficients = self.normalize(coefficients)?;
        #[cfg(alkat_l42_joint)]
        {
            self.projection = Some(Projection {
                matrix: (site.outer, site.local?),
                design_local: design.local?,
                pack: coefficients.outer,
            });
        }
        let design = self.fixed(design)?;
        let coefficients = self.parameter_pack(coefficients)?;
        if coefficients.len() != *columns {
            return None;
        }
        Some(AffinePredictor {
            design,
            rows,
            coefficients,
            offset: AffineOffset::None,
            matrix,
        })
    }

    fn parameter_pack(&mut self, site: Site) -> Option<Range<usize>> {
        if site.local.is_some() {
            return None;
        }
        // normalize already visited the pack. Its scalar leaves are covered
        // by that node and have no expressions left to traverse.
        self.packs
            .entry(site.outer)
            .or_insert_with(|| self.checked.parameter_pack(site.outer))
            .clone()
    }

    fn offset(&mut self, site: Site, scalar_map: bool, rows: usize) -> Option<AffineOffset> {
        if scalar_map {
            return Some(AffineOffset::Scalar(self.scalar(site)?));
        }
        if let Some(values) = self.fixed(site) {
            return (values.len() == rows).then_some(AffineOffset::Rows(values));
        }
        let Node::Gather(input, indices) = self.operation(site)? else {
            return None;
        };
        if indices.len() != rows {
            return None;
        }
        let input = self.normalize(site.tensor(input))?;
        let effects = self.parameter_pack(input)?;
        Some(AffineOffset::Grouped {
            effects,
            indices: Arc::clone(indices),
        })
    }

    fn affine(&mut self, site: Site, rows: usize) -> Option<AffinePredictor> {
        let site = self.normalize(site)?;
        let Node::Add([(left, left_scalar), (right, right_scalar)]) = self.operation(site)? else {
            return self.matrix(site, rows);
        };
        let left_scalar = left_scalar || self.shape(site.tensor(left))?.is_empty();
        let right_scalar = right_scalar || self.shape(site.tensor(right))?.is_empty();
        let left = self.normalize(site.tensor(left))?;
        let right = self.normalize(site.tensor(right))?;
        let left_matrix = !left_scalar && matches!(self.operation(left), Some(Node::Matrix(..)));
        let right_matrix = !right_scalar && matches!(self.operation(right), Some(Node::Matrix(..)));
        if !left_scalar
            && !right_scalar
            && ((!left_matrix && !right_matrix)
                || matches!(self.operation(left), Some(Node::Add(_) | Node::Multiply(_)))
                || matches!(
                    self.operation(right),
                    Some(Node::Add(_) | Node::Multiply(_))
                ))
        {
            return self.slopes(left, right, rows);
        }
        let (matrix, offset, scalar_map) = match (left_matrix, right_matrix) {
            (true, false) => (left, right, right_scalar),
            (false, true) => (right, left, left_scalar),
            _ => return None,
        };
        let mut predictor = self.matrix(matrix, rows)?;
        predictor.offset = self.offset(offset, scalar_map, rows)?;
        match &predictor.offset {
            AffineOffset::Scalar(LikelihoodScalar::Parameter { slot, chart })
                if Transform::identity(1).ok()? != *chart
                    || predictor.coefficients.contains(slot) =>
            {
                return None;
            }
            AffineOffset::Grouped { effects, .. }
                if effects.start < predictor.coefficients.end
                    && predictor.coefficients.start < effects.end =>
            {
                return None;
            }
            _ => {}
        }
        Some(predictor)
    }

    // Match X beta plus a sum of gathers from a single group-major
    // identity pack, optionally scaled by fixed row data. Every expansion
    // of a shared expression still spends traversal steps. Keep the gather
    // arrays borrowed until their alignment has been checked.
    fn slopes(&mut self, left: Site, right: Site, rows: usize) -> Option<AffinePredictor> {
        let mut pending = vec![right, left];
        let mut predictor = None;
        let mut pack = None;
        let mut indices = Vec::new();
        let mut columns = Vec::new();
        while let Some(site) = pending.pop() {
            let (gather, multiplier) = match self.operation(site)? {
                Node::Add([(a, false), (b, false)]) => {
                    pending.push(self.normalize(site.tensor(b))?);
                    pending.push(self.normalize(site.tensor(a))?);
                    continue;
                }
                Node::Matrix(..) if predictor.is_none() => {
                    predictor = Some(self.matrix(site, rows)?);
                    continue;
                }
                Node::Multiply([a, b]) => {
                    if self.shape(site.tensor(a))? != [rows]
                        || self.shape(site.tensor(b))? != [rows]
                    {
                        return None;
                    }
                    let a = self.normalize(site.tensor(a))?;
                    let b = self.normalize(site.tensor(b))?;
                    match (self.fixed(a), self.fixed(b)) {
                        (Some(z), None) => (b, Some(z)),
                        (None, Some(z)) => (a, Some(z)),
                        _ => return None,
                    }
                }
                Node::Gather(..) => (site, None),
                _ => return None,
            };
            let Node::Gather(input, ids) = self.operation(gather)? else {
                return None;
            };
            let source = self.normalize(gather.tensor(input))?;
            if pack.replace(source).is_some_and(|p| p != source) || ids.len() != rows {
                return None;
            }
            indices.push(ids);
            columns.push(multiplier);
        }
        let mut predictor = predictor?;
        let effects = self.parameter_pack(pack?)?;
        let q = columns.len();
        if q == 0
            || !effects.len().is_multiple_of(q)
            || (effects.start < predictor.coefficients.end
                && predictor.coefficients.start < effects.end)
        {
            return None;
        }
        let first = indices[0];
        if first
            .iter()
            .any(|&i| i >= effects.len() || !i.is_multiple_of(q))
        {
            return None;
        }
        for (j, ids) in indices.iter().enumerate().skip(1) {
            if ids
                .iter()
                .zip(first.iter())
                .any(|(&i, &base)| i != base + j)
            {
                return None;
            }
        }
        predictor.offset = AffineOffset::GroupedSlopes {
            effects,
            first: Arc::clone(first),
            columns,
        };
        Some(predictor)
    }

    fn cut(&self, row: Site, count: usize) -> Option<Cut> {
        let mut complete = true;
        let mut nodes = Vec::new();
        for site in self
            .seen
            .iter()
            .copied()
            .filter(|site| site.local.is_none())
        {
            nodes.push(site.outer);
            if !matches!(self.checked.binding.nodes[site.outer], Op::Region(_)) {
                continue;
            }
            let (call, program) = self.region(site)?;
            if call.parameter_pack {
                continue;
            }
            if call.inputs.len() > MAX_MATCH_STEPS
                || program
                    .likelihood_coverage(MAX_MATCH_STEPS)?
                    .any(|(local, input)| !input && !self.seen.contains(&site.tensor(local)))
            {
                return None;
            }
            // Unused formals can still carry authored input admission. Keep
            // metadata inspectable, but leave such executions authored.
            complete &=
                (0..call.inputs.len()).all(|slot| self.formals.contains(&(site.outer, slot)));
        }
        Some(Cut {
            nodes: nodes.into_boxed_slice(),
            complete,
            report: (self.region(row)?.0.slot, row.local?, count),
            design: self.design?,
            #[cfg(alkat_l42_joint)]
            projection: self.projection?,
        })
    }
}

pub(super) fn discover(
    checked: &Recognition<'_>,
    factor: usize,
    metadata: &FactorMetadata,
    uses: &mut Option<Vec<usize>>,
    packs: &mut Packs,
) -> Option<AffineCandidate> {
    let mut matcher = Matcher {
        checked,
        packs,
        seen: BTreeSet::new(),
        formals: BTreeSet::new(),
        steps: MAX_MATCH_STEPS,
        design: None,
        #[cfg(alkat_l42_joint)]
        projection: None,
    };
    let root = matcher.normalize(Site::assembly(factor))?;
    let Node::Sum(input) = matcher.operation(root)? else {
        return None;
    };
    let row = matcher.normalize(root.tensor(input))?;
    let Node::Rows(recipe, operands) = matcher.operation(row)? else {
        return None;
    };
    let [rows] = matcher.shape(row)? else {
        return None;
    };
    if *rows == 0 {
        return None;
    }
    let counts =
        uses.get_or_insert_with(|| use_counts(checked.binding, &checked.binding.factors, None));
    if matcher
        .seen
        .iter()
        .any(|site| site.local.is_none() && counts[site.outer] != 1)
    {
        return None;
    }
    let mut predictor = None;
    let mut other = Vec::new();
    for (argument, operand) in operands.nodes().enumerate() {
        let operand = row.tensor(operand);
        if argument == recipe.predictor {
            if matcher.shape(operand)? != [*rows] {
                return None;
            }
            predictor = Some(matcher.affine(operand, *rows)?);
        } else {
            if !matcher.shape(operand)?.is_empty() {
                return None;
            }
            let operand = matcher.normalize(operand)?;
            other.push(matcher.scalar(operand)?);
        }
    }
    let predictor = predictor?;
    let cut = matcher.cut(row, *rows)?;
    let law = (recipe.lower)(LikelihoodInputs {
        predictor: &predictor,
        factor: metadata,
        other: &other,
    })?;
    let argument = match other.as_slice() {
        [argument] => Some(*argument),
        _ => None,
    };
    // A slope block has its own reduction contract. Never advertise
    // intercept-only or fixed-row sampling replacements for this graph.
    let sampling = if matches!(predictor.offset, AffineOffset::GroupedSlopes { .. }) {
        None
    } else {
        recipe.sampling.clone()
    };
    Some(AffineCandidate {
        factor,
        predictor,
        law,
        sampling,
        argument,
        cut,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{assembly::ModelBuilder, tensor::Shape};

    #[test]
    fn pack_width_does_not_grow_the_traversal_or_cut() {
        for width in [4, 4096, 4097] {
            let mut b = ModelBuilder::new();
            let first = b.real("first").unwrap().expr();
            b.prior("prior", first).unwrap();
            let labels: Vec<_> = (0..width).map(|i| i.to_string()).collect();
            let names: Vec<_> = labels.iter().map(String::as_str).collect();
            let u = b.real_vector("effect", &names).unwrap();
            let pack = b
                .vector_value(&u, Shape::new(vec![width]).unwrap())
                .unwrap();
            let binding = b.finish().unwrap().bind();
            let checked = Recognition {
                binding: &binding,
                dynamic: &[],
            };
            let mut packs = Packs::new();
            let mut matcher = Matcher {
                checked: &checked,
                packs: &mut packs,
                seen: BTreeSet::new(),
                formals: BTreeSet::new(),
                steps: MAX_MATCH_STEPS,
                design: None,
                #[cfg(alkat_l42_joint)]
                projection: None,
            };
            for visits in 1..=2 {
                let site = matcher.normalize(Site::assembly(pack.node)).unwrap();
                assert_eq!(matcher.parameter_pack(site), Some(1..1 + width));
                assert_eq!(matcher.steps, MAX_MATCH_STEPS - visits);
                assert_eq!(matcher.seen.len(), 1);
                assert_eq!(matcher.packs.len(), 1);
            }
        }
    }

    #[test]
    fn only_a_complete_ordered_identity_block_is_a_pack() {
        let mut b = ModelBuilder::new();
        let u = b.real_vector("u", &["a", "b", "c"]).unwrap();
        let v = b.positive_vector("v", &["a", "b", "c"]).unwrap();
        let shape = Shape::new(vec![3]).unwrap();
        let positive = b.vector_value(&v, shape.clone()).unwrap();
        let fixed = b.constant(1.).unwrap();
        b.prior("prior", fixed).unwrap();
        // The public builder cannot spell these corrupt input lists. Exercise
        // just the recognizer, without running a graph with invalid edges.
        let [a, b1, c] = std::array::from_fn(|i| u.expressions()[i].node);
        let malformed = [
            vec![a, c, b1],
            vec![a, b1, b1],
            vec![a, b1, fixed.node],
            vec![b1, c, v.expressions()[0].node],
            vec![a, b1, usize::MAX],
            vec![usize::MAX, b1, c],
            vec![a, b1],
            vec![],
        ]
        .map(|inputs| {
            let node = b.vector_value(&u, shape.clone()).unwrap().node;
            let Op::Region(call) = &mut b.nodes[node] else {
                unreachable!()
            };
            call.inputs = inputs.into_boxed_slice();
            node
        });
        let binding = b.finish().unwrap().bind();
        let checked = Recognition {
            binding: &binding,
            dynamic: &[],
        };
        assert!(checked.parameter_pack(positive.node).is_none());
        for node in malformed {
            assert!(checked.parameter_pack(node).is_none());
        }
    }
}

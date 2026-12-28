//! L2 tiles, immutable panels and the lifetime of a saved prefix.
use super::*;
use RowKernel::*;
use StructuralStorage::*;

fn find<'a>(plan: &'a Portfolio<'_>, recipe: Recipe) -> &'a Alternative {
    plan.alternatives()
        .iter()
        .find(|c| c.recipe == recipe)
        .unwrap()
}

#[test]
fn cache_tiling_respects_the_target_cap_and_frozen_grid() {
    let p = delayed_losses(263, 9, true, false);
    let mut req = row_request(1 << 20, Scope::CompactOnly);
    // Two live coefficient vectors, a design, three offsets and a score.
    req.target.l2_bytes = 16 * (2 * 9 + 24 * (9 + 3 + 1));
    let grid = Portfolio::grid(&p, req).unwrap();
    let plan = Portfolio::lattice(&p, req).unwrap();
    assert!(plan.alternatives().starts_with(grid.alternatives()));
    assert_eq!(plan.direct(), grid.direct());
    let choice = find(&plan, Recipe::Rows(Retain, CacheBoth(24)));
    let ticket = plan.ticket(choice).unwrap();
    assert!(grid.replay(&ticket).is_err());
    let features = plan.physical_features().unwrap();
    for (choice, f) in plan
        .alternatives()
        .iter()
        .zip(features.placements)
        .skip(grid.alternatives().len())
    {
        let Recipe::Rows(_, kernel) = choice.recipe else {
            unreachable!()
        };
        assert_eq!((f.tile_rows, f.tail_rows), (24, 23));
        assert_eq!(
            f.pack_elements,
            if kernel == CacheRows(24) { 0 } else { 256 * 9 }
        );
        assert_eq!(f.design_reads, (f.work.unwrap().predictions + 263) * 9);
        let mut w = plan.install(choice, "cache tile").unwrap().workspace;
        assert_eq!(Some(compare_rows(&p, &mut w, &[0.25; 9])), f.work);
    }
    req.target.l2_bytes -= 1;
    let smaller = Portfolio::lattice(&p, req).unwrap();
    find(&smaller, Recipe::Rows(Retain, CacheBoth(16)));
    assert!(smaller.replay(&ticket).is_err());
    req.target.l2_bytes = 8;
    assert_eq!(
        Portfolio::lattice(&p, req).unwrap().alternatives(),
        grid.alternatives()
    );
    req.target.l2_bytes = 256 << 10;
    req.demand.candidate_limit = grid.alternatives().len();
    assert_eq!(
        Portfolio::lattice(&p, req).unwrap().alternatives(),
        grid.alternatives()
    );
}

#[test]
fn cache_prefix_charges_one_pack_and_every_private_context() {
    let (n, k) = (263, 9);
    let p = delayed_losses(n, k, true, false);
    let mut req = row_request(1 << 20, Scope::CompactOnly);
    req.target.l2_bytes = 256 << 10;
    req.demand.contexts = 3;
    assert!(Portfolio::discover(&p, req).is_err());
    assert!(Portfolio::grid(&p, req).is_err());
    let pack_bytes = CacheBoth(128).packing_bytes(n, k).unwrap();
    req.extra_limit = pack_bytes + 3 * 24 * 8;
    let plan = Portfolio::lattice(&p, req).unwrap();
    let choice = find(&plan, Recipe::Rows(Prefix(24), CacheBoth(128)));
    let ticket = plan.ticket(choice).unwrap();
    assert_eq!(
        choice.total_bytes(3),
        Some(plan.baseline_bytes() * 3 + req.extra_limit)
    );
    assert_eq!(choice.total_bytes(0), None);
    assert_eq!(choice.total_bytes(usize::MAX), None);
    for c in plan.alternatives() {
        assert!(c.total_bytes(3) <= choice.total_bytes(3));
    }
    let mut workspaces = Vec::with_capacity(3);
    let measured = allocation_counter::measure(|| {
        for _ in 0..3 {
            workspaces.push(plan.replay(&ticket).unwrap().workspace);
        }
    });
    assert_eq!(
        3 * size_of::<TensorWorkspace>() + measured.bytes_current as usize,
        choice.total_bytes(3).unwrap()
    );
    let packed = |w: &TensorWorkspace| w.reduction().unwrap().packed.as_ref().unwrap().clone();
    let first = packed(&workspaces[0]);
    for (i, w) in workspaces.iter_mut().enumerate() {
        assert!(Arc::ptr_eq(&first, &packed(w)));
        let work = compare_rows(&p, w, &[(i as f64 - 1.) / 5.; 9]);
        assert_eq!(
            (work.saved, work.replayed, work.predictions),
            (24, n - 24, 2 * n - 24)
        );
    }
    // A cold layout switch cannot invalidate a live context.
    let old = find(&plan, Recipe::Rows(Regenerate, Packed));
    let separate = plan.install(old, "legacy layout").unwrap().workspace;
    assert!(!Arc::ptr_eq(&first, &packed(&separate)));
    compare_rows(&p, &mut workspaces[0], &[0.25; 9]);
    req.extra_limit -= 1;
    let less = Portfolio::lattice(&p, req).unwrap();
    assert!(less.replay(&ticket).is_err());
    find(&less, Recipe::Rows(Prefix(16), CacheBoth(128)));
    req.extra_limit = pack_bytes - 1;
    let less = Portfolio::lattice(&p, req).unwrap();
    assert!(
        !less
            .alternatives()
            .iter()
            .any(|c| matches!(c.recipe, Recipe::Rows(_, CacheBoth(_))))
    );
    for contexts in [0, usize::MAX] {
        req.demand.contexts = contexts;
        assert!(Portfolio::lattice(&p, req).is_err());
    }
}

#[test]
fn cache_layout_handles_rebinding_tails_and_seed_only_reverse() {
    let mut req = row_request(1 << 20, Scope::CompactOnly);
    req.target.l2_bytes = 256 << 10;
    for n in 256..264 {
        let p = row_graph(n, 7, true, false, true, false);
        let other = p.rebind("matrix", &vec![0.125; n * 7]).unwrap();
        let plan = Portfolio::lattice(&p, req).unwrap();
        let changed = Portfolio::lattice(&other, req).unwrap();
        for kernel in [CachePredict(128), CacheTranspose(128), CacheBoth(128)] {
            let c = find(&plan, Recipe::Rows(SeedOnly, kernel));
            let ticket = plan.ticket(c).unwrap();
            assert!(changed.replay(&ticket).is_err());
            let mut w = plan.replay(&ticket).unwrap().workspace;
            for bound in [&p, &other, &p] {
                assert!(compare_rows(bound, &mut w, &[0.125; 7]).seed_only);
            }
            let mut fresh = changed.install(c, "repack").unwrap().workspace;
            compare_rows(&other, &mut fresh, &[0.125; 7]);
        }
    }
}

#[test]
fn cache_selection_amortizes_only_shared_setup() {
    let p = delayed_losses(259, 7, true, false);
    let mut req = row_request(1 << 20, Scope::WithIncumbent);
    req.target.l2_bytes = 256 << 10;
    let recipe = Recipe::Rows(Retain, CacheBoth(128));
    // Saving 10 per evaluation pays 20 per context and 120 once.
    // Equal totals retain the fixed control.
    for (contexts, tie) in [(1, 14), (3, 6)] {
        req.demand.contexts = contexts;
        for calls in [tie - 1, tie, tie + 1] {
            req.demand.evaluations = calls;
            let plan = Portfolio::lattice(&p, req).unwrap();
            let best = plan
                .select(|choice| {
                    let mut cost = crate::model::ExecutionCost {
                        accepted: 100.,
                        ..Default::default()
                    };
                    if choice.recipe == recipe {
                        cost.shared_setup = 120.;
                        cost.context_setup = 20.;
                        cost.accepted = 90.;
                    } else if choice != plan.direct() {
                        return None;
                    }
                    Some(cost)
                })
                .unwrap();
            assert_eq!(
                best.choice.recipe,
                if calls > tie {
                    recipe.clone()
                } else {
                    plan.direct().recipe.clone()
                }
            );
        }
    }
}

use super::{Directory, Execution, campaign_fixture};
use alkat_core::model::{ExecutionCost, ExecutionPolicy, assembly::SamplingRejection};
use alkat_runtime::analysis::{
    Provenance,
    campaign::{
        Campaign,
        placement::{Node, Plan, Quote, Rejection},
    },
};
use std::collections::BTreeSet;

const FOUR: &[Node] = &[Node {
    cpus: 4,
    devices: 0,
}];

fn policy(units: usize) -> ExecutionPolicy {
    ExecutionPolicy {
        contexts: units,
        ..ExecutionPolicy::new(1)
    }
}

fn direct(accepted: f64) -> Quote {
    Quote::direct(ExecutionCost {
        accepted,
        ..ExecutionCost::default()
    })
}

fn campaign(dir: &Directory, units: usize) -> Campaign {
    let identity = Provenance {
        model: "normal".into(),
        data: "synthetic-v1".into(),
        source: "test binary".into(),
        method: "HMC".into(),
        settings: Default::default(),
    };
    Campaign::open(&dir.0, &identity, [151; 32], units, campaign_fixture::LIMIT).unwrap()
}

#[test]
fn chain_ids_and_draws_survive_changes_in_geometry_and_lifetime() {
    let root = Directory::new();
    let other = Directory::new();
    let chains = campaign(&root, 4);
    let mismatch = campaign(&other, 3);
    let choices = [
        direct(10.),
        Quote {
            groups: 2,
            units_per_launch: 1,
            ..direct(10.)
        },
    ];
    let plan = Plan::choose(FOUR, policy(4), 1, &choices);
    assert_eq!(plan.selected(), Some(1));
    assert!(plan.shard(&mismatch, 0, 0).is_err());
    assert!(plan.shard(&chains, 0, 2).is_err());
    assert!(plan.shard(&chains, 2, 0).is_err());
    for group in (0..2).rev() {
        for launch in 0..plan.launches(group).unwrap() {
            let ids = plan
                .shard(&chains, group, launch)
                .unwrap()
                .collect::<Vec<_>>();
            assert_eq!(ids, [super::ChainId((group + launch * 2) as u64)]);
            let claim = chains.try_claim(ids[0]).unwrap().unwrap();
            let bytes = campaign_fixture::draws(ids[0], &claim, "draws");
            claim.complete(&bytes).unwrap();
        }
    }
    campaign_fixture::verify(&chains);
    let serial = Plan::choose(FOUR, policy(4), 1, &choices[..1]);
    for id in serial.shard(&chains, 0, 0).unwrap() {
        assert!(chains.try_claim(id).unwrap().is_none());
    }
}

#[test]
fn price_the_longest_shard_and_reserve_slots_through_the_tail() {
    let mut request = policy(7);
    request.evaluations = 2;
    request.reports = 1;
    let local = Quote::direct(ExecutionCost {
        accepted: 500.,
        report: 1.,
        ..Default::default()
    });
    let split = Quote {
        groups: 2,
        ranks: 2,
        units_per_launch: 3,
        startup_ns: 5.,
        shutdown_ns: 7.,
        communication_ns: 11.,
        payload_bytes: 83,
        work: ExecutionCost {
            shared_setup: 13.,
            context_setup: 17.,
            accepted: 10.,
            retry: 30.,
            decline_probability: 0.25,
            report: 3.,
        },
        ..local
    };
    let plan = Plan::choose(FOUR, request, 8, &[local, split]);
    assert_eq!(plan.launches(0), Some(2));
    assert_eq!(plan.launches(1), Some(1));
    assert_eq!(plan.launches(2), None);
    let price = plan.choice().unwrap().estimate.unwrap();
    let wall = 2. * (5. + 13. + 7.) + 4. * (17. + 2. * 15. + 3. + 11.);
    assert_eq!(price.elapsed_ns, wall);
    assert_eq!(price.cpu_seconds, wall * 1e-9 * 4.);
    assert_eq!(price.payload_bytes, 7 * 83);
}

#[test]
fn lifetime_changes_the_choice_and_independent_units_can_win() {
    let reference = direct(100.);
    let split = Quote {
        ranks: 4,
        startup_ns: 110.,
        shutdown_ns: 10.,
        ..direct(60.)
    };
    let cold = Quote {
        units_per_launch: 1,
        ..split
    };
    let independent = Quote {
        groups: 4,
        ..reference
    };
    let choose = |units, quotes: &[Quote]| Plan::choose(FOUR, policy(units), 8, quotes).selected();
    assert_eq!(choose(1, &[reference, split]), Some(0));
    assert_eq!(choose(3, &[reference, split]), Some(0));
    assert_eq!(choose(4, &[reference, cold]), Some(0));
    assert_eq!(choose(4, &[reference, cold, split]), Some(2));
    assert_eq!(choose(4, &[reference, cold, split, independent]), Some(3));
    // A faster call with an additional communication cost loses at every size.
    let slow = Quote {
        communication_ns: 51.,
        ..split
    };
    assert_eq!(choose(40, &[reference, slow]), Some(0));
}

#[test]
fn slot_packing_requires_contiguous_local_capacity_and_bounds_the_pool() {
    let nodes = [
        Node {
            cpus: 1,
            devices: 8,
        },
        Node {
            cpus: 16,
            devices: 0,
        },
        Node {
            cpus: 6,
            devices: 4,
        },
        Node {
            cpus: 5,
            devices: 2,
        },
    ];
    let proposal = Quote {
        groups: 2,
        ranks: 2,
        threads: 2,
        devices: 1,
        ..direct(5.)
    };
    let plan = Plan::choose(&nodes, policy(4), 2, &[direct(10.), proposal]);
    assert_eq!(plan.selected(), Some(1));
    let mut cpus = BTreeSet::new();
    let mut devices = BTreeSet::new();
    for g in 0..2 {
        for rank in 0..2 {
            let slot = plan.slot(g, rank).unwrap();
            assert!(slot.node >= 2 && slot.node < nodes.len());
            assert!(slot.cpus.end <= nodes[slot.node].cpus);
            assert!(slot.devices.end <= nodes[slot.node].devices);
            for cpu in slot.cpus {
                assert!(cpus.insert((slot.node, cpu)));
            }
            for device in slot.devices {
                assert!(devices.insert((slot.node, device)));
            }
        }
    }
    assert_eq!((cpus.len(), devices.len()), (8, 4));
    assert!(plan.slot(2, 0).is_none());
    assert!(plan.slot(0, 2).is_none());
    let slot = plan.slot(0, 0).unwrap();
    slot.check_execution(Execution::Sequential, 2).unwrap();
    assert!(slot.check_execution(Execution::Sequential, 0).is_err());
    for n in [2, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        assert_eq!(
            slot.check_execution(Execution::Parallel(&pool), 1).is_ok(),
            n == 2
        );
        assert!(slot.check_execution(Execution::Parallel(&pool), 2).is_err());
        assert!(
            slot.check_execution(Execution::Parallel(&pool), usize::MAX)
                .is_err()
        );
    }
    // More than enough total slots, but only three whole ranks fit.
    let short = Plan::choose(&nodes[..3], policy(4), 2, &[direct(10.), proposal]);
    assert_eq!(short.selected(), Some(0));
    assert_eq!(short.decisions()[1].rejection, Some(Rejection::Capacity));
}

#[test]
fn unknown_cost_ties_and_hard_limits_keep_distinct_reasons() {
    use SamplingRejection::{Cost, PreparationLimit, UnknownCost, WorkspaceLimit};
    let mut request = policy(1);
    request.workspace_limit = Some(8);
    request.preparation_limit = Some(10);
    request.minimum_gain = 0.1;
    let known = direct(100.);
    let fast = Quote {
        ranks: 2,
        ..direct(10.)
    };
    let tied = Quote { ranks: 4, ..fast };
    let unknown = direct(f64::NAN);
    let select = |quotes: &[Quote]| Plan::choose(FOUR, request, 4, quotes);
    let plan = select(&[
        known,
        direct(90.),
        unknown,
        Quote {
            preparation_rows: 11,
            ..fast
        },
        Quote {
            workspace_bytes: 9,
            ..fast
        },
        Quote {
            startup_ns: f64::INFINITY,
            ..fast
        },
        Quote {
            shutdown_ns: -1.,
            ..fast
        },
        Quote {
            communication_ns: f64::NAN,
            ..fast
        },
    ]);
    assert_eq!(plan.selected(), Some(0));
    for (d, expected) in plan.decisions()[1..].iter().zip([
        Cost,
        UnknownCost,
        PreparationLimit,
        WorkspaceLimit,
        UnknownCost,
        UnknownCost,
        UnknownCost,
    ]) {
        assert_eq!(d.rejection, Some(Rejection::Policy(expected)));
    }
    let missing = select(&[unknown, fast]);
    assert_eq!(missing.selected(), Some(0));
    assert!(missing.choice().unwrap().estimate.is_none());
    assert_eq!(
        missing.decisions()[1].rejection,
        Some(Rejection::Policy(UnknownCost))
    );
    let unfit = Quote {
        workspace_bytes: 9,
        ..known
    };
    let expensive = direct(200.);
    assert_eq!(select(&[unfit, expensive]).selected(), Some(1));
    assert_eq!(select(&[unfit, unknown]).selected(), None);
    assert_eq!(select(&[known, tied, fast, fast]).selected(), Some(2));
    assert_eq!(select(&[tied, fast]).selected(), None);
    assert_eq!(select(&[]).selected(), None);
}

#[test]
fn invalid_or_oversubscribed_proposals_never_get_a_slot() {
    let base = direct(100.);
    let cases = [
        (Quote { groups: 0, ..base }, Rejection::Geometry),
        (Quote { groups: 6, ..base }, Rejection::Geometry),
        (Quote { ranks: 0, ..base }, Rejection::Geometry),
        (Quote { threads: 0, ..base }, Rejection::Geometry),
        (
            Quote {
                units_per_launch: 0,
                ..base
            },
            Rejection::Geometry,
        ),
        (Quote { ranks: 5, ..base }, Rejection::Partition),
        (
            Quote {
                groups: 3,
                ranks: 2,
                ..base
            },
            Rejection::Capacity,
        ),
        (
            Quote {
                groups: 3,
                threads: 2,
                ..base
            },
            Rejection::Capacity,
        ),
        (Quote { devices: 1, ..base }, Rejection::Capacity),
        (
            Quote {
                ranks: 2,
                devices: usize::MAX,
                ..base
            },
            Rejection::Overflow,
        ),
        (
            Quote {
                ranks: 2,
                threads: usize::MAX,
                ..base
            },
            Rejection::Overflow,
        ),
    ];
    for (bad, expected) in cases {
        let plan = Plan::choose(FOUR, policy(5), 4, &[base, bad]);
        assert_eq!(plan.selected(), Some(0));
        assert_eq!(plan.decisions()[1].rejection, Some(expected));
        assert!(plan.slot(0, 1).is_none());
    }
    let many = Quote {
        groups: usize::MAX,
        ranks: 2,
        ..base
    };
    let plan = Plan::choose(FOUR, policy(usize::MAX), 2, &[base, many]);
    assert_eq!(plan.decisions()[1].rejection, Some(Rejection::Overflow));
    let split = Quote {
        ranks: 2,
        ..direct(1.)
    };
    let whole = Plan::choose(FOUR, policy(1), 1, &[base, split]);
    assert_eq!(whole.decisions()[1].rejection, Some(Rejection::Partition));
    let empty = Plan::choose(&[], policy(1), 1, &[base]);
    assert!(empty.choice().is_none() && empty.slot(0, 0).is_none());
    for units in [0, 1] {
        assert!(
            Plan::choose(FOUR, policy(units), 0, &[base])
                .choice()
                .is_none()
        );
    }
    for gain in [f64::NAN, -1., 1.] {
        let invalid = ExecutionPolicy {
            minimum_gain: gain,
            ..policy(1)
        };
        assert!(Plan::choose(FOUR, invalid, 1, &[base]).choice().is_none());
    }
}

#[test]
fn strided_launches_cover_each_id_once_even_with_partial_last_groups() {
    for units in 1..=13 {
        let root = Directory::new();
        let jobs = campaign(&root, units);
        let nodes = [Node {
            cpus: units,
            devices: 0,
        }];
        for groups in 1..=units {
            for length in [1, 2, 3, 5, usize::MAX] {
                let parallel = Quote {
                    groups,
                    units_per_launch: length,
                    ..direct(1.)
                };
                let plan = Plan::choose(&nodes, policy(units), 1, &[direct(10.), parallel]);
                assert_eq!(plan.selected(), Some(1));
                let mut ids = Vec::new();
                for group in 0..groups {
                    let launches = plan.launches(group).unwrap();
                    for i in 0..launches {
                        let before = ids.len();
                        ids.extend(plan.shard(&jobs, group, i).unwrap().map(|id| id.0 as usize));
                        assert!((1..=length).contains(&(ids.len() - before)));
                    }
                    assert!(plan.shard(&jobs, group, launches).is_err());
                }
                ids.sort_unstable();
                assert!(ids.into_iter().eq(0..units));
            }
        }
    }
}

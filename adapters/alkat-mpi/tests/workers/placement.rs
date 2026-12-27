//! Two independent groups, each sharing one ANOVA bank across two ranks.
//! Run their separate worlds out of order without requiring concurrent slots in CI.
use alkat::{
    analysis::{
        Provenance,
        campaign::{
            Campaign, LikelihoodPartition,
            placement::{Node, Plan, Quote},
        },
    },
    distributions::modeling::{
        anova::{AnovaPartition, Integration},
        gaussian_lpa::{GaussianLpaData, GaussianLpaSpec, LpaCovariance, LpaEmPartition},
    },
    model::{ExecutionCost, ExecutionPolicy},
};
use alkat_mpi::{Exit, Reduction, TaskResult, run_anova};
use std::{ops::ControlFlow, path::Path};

const NODES: &[Node] = &[Node {
    cpus: 2,
    devices: 0,
}; 2];
const BANKS: usize = 5;

fn campaign(root: &Path) -> TaskResult<Campaign> {
    Ok(Campaign::open(
        root,
        &Provenance {
            model: "paired ANOVA".into(),
            data: "balanced".into(),
            source: "worker test".into(),
            method: "shared draws".into(),
            settings: [("draws".into(), "257".into())].into(),
        },
        [9; 32],
        BANKS,
        128,
    )?)
}

fn settings(id: u64) -> Integration {
    Integration {
        draws: 257,
        seed: 777 + id,
    }
}

fn placement(reduction: Reduction<'_>) -> TaskResult<Plan<'static>> {
    let direct = Quote::direct(ExecutionCost {
        accepted: 100.,
        ..Default::default()
    });
    let independent = Quote {
        groups: 4,
        ..direct
    };
    // Deliberately cheap collective to exercise the split route.
    let split = Quote {
        groups: 2,
        ranks: 2,
        units_per_launch: 2,
        work: ExecutionCost {
            accepted: 30.,
            ..Default::default()
        },
        payload_bytes: reduction.payload_bytes(2, 2)?,
        ..direct
    };
    let policy = ExecutionPolicy {
        contexts: BANKS,
        ..ExecutionPolicy::new(1)
    };
    let plan = Plan::choose(
        NODES,
        policy,
        reduction.blocks(),
        &[direct, independent, split],
    );
    assert_eq!(plan.selected(), Some(2));
    Ok(plan)
}

pub(super) fn worker(root: &Path, group: usize, launch: usize) -> TaskResult<()> {
    let model = super::reductions::anova(false)?;
    let partition = AnovaPartition::new(&model, 2, 3)?;
    let reduction = Reduction::Anova(&partition);
    let plan = placement(reduction)?;
    let config = reduction.config(&plan, group, [9; 32])?;
    assert_eq!(config.ranks, 2);
    assert_eq!(config.capacity, partition.layout().1 * 8);
    let result = run_anova(config, &model, 2, plan.blocks(), |driver| {
        let jobs = campaign(root)?;
        for id in plan.shard(&jobs, group, launch)? {
            let claim = jobs.try_claim(id)?.ok_or("duplicate bank")?;
            let result = driver.compare(settings(id.0))?;
            claim.complete(&result[0].log_bf.to_le_bytes())?;
        }
        Ok(ControlFlow::Continue(()))
    })?;
    assert!(matches!(result, Exit::Complete(n) if n > 0));
    Ok(())
}

pub(super) fn check(root: &Path) -> TaskResult<()> {
    let report = super::scores::model("score-normal", Default::default())?;
    let shards = LikelihoodPartition::new(
        &report,
        &[
            &["group0-a", "group0-b"],
            &["group1-a", "group1-b"],
            &["group2-a", "group2-b"],
        ],
    )?;
    let scores = Reduction::Scores(&shards);
    let score_plan = placement(scores)?;
    let config = scores.config(&score_plan, 1, [7; 32])?;
    assert_eq!(config.identity, [7; 32]);
    assert_eq!(config.capacity, 16);
    assert_eq!(scores.payload_bytes(2, 1)?, 16 + 2 * (33 + 2 * 24));

    let data = GaussianLpaData::new(&[[Some(1.); 4]; 8])?;
    let spec = GaussianLpaSpec::new(2, LpaCovariance::VaryingFull)?;
    let em = LpaEmPartition::new(&data, spec, 8)?;
    let lpa = Reduction::Lpa(&em);
    assert_eq!(lpa.payload_bytes(4, 66)?, 66 * (42 + 8 * 48) * 8);
    assert_eq!(lpa.config(&placement(lpa)?, 0, [8; 32])?.capacity, 42 * 8);

    let model = super::reductions::anova(false)?;
    let partition = AnovaPartition::new(&model, 2, 3)?;
    let reduction = Reduction::Anova(&partition);
    let plan = placement(reduction)?;
    let (_, request, reply) = partition.layout();
    // Two padded replies per rank, even with three logical blocks.
    assert_eq!(
        reduction.payload_bytes(2, 1)?,
        8 * (request + 4 * reply) as u64
    );
    assert!(reduction.payload_bytes(1, 1).is_err());
    assert!(reduction.payload_bytes(4, 1).is_err());
    assert!(reduction.payload_bytes(2, u64::MAX).is_err());
    assert!(reduction.config(&plan, 2, [9; 32]).is_err());
    let other = AnovaPartition::new(&model, 2, 4)?;
    assert!(Reduction::Anova(&other).config(&plan, 0, [9; 32]).is_err());
    let reference = plan.decisions()[0].quote;
    let direct = Plan::choose(NODES, ExecutionPolicy::new(1), 3, &[reference]);
    assert!(reduction.config(&direct, 0, [9; 32]).is_err());
    for group in (0..2).rev() {
        let config = reduction.config(&plan, group, [9; 32])?;
        for launch in 0..plan.launches(group).unwrap() {
            super::launch(&format!("placed-{group}-{launch}"), config.ranks, root)?;
        }
    }
    let expected = (0..BANKS)
        .map(|id| Ok(model.compare_all_shared(2, settings(id as u64))?[0].log_bf))
        .collect::<TaskResult<Vec<_>>>()?;
    campaign(root)?.visit(|id, payload| {
        let actual = f64::from_le_bytes(payload.try_into().unwrap());
        assert!((actual - expected[id.0 as usize]).abs() < 2e-13);
        Ok(())
    })?;
    Ok(())
}

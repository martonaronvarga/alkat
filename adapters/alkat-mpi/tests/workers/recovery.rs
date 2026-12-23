//! Relaunch the very same P1 request after a rank exits holding a claim.
use alkat::{
    analysis::{
        Provenance,
        campaign::{Campaign, LikelihoodPartition},
    },
    distributions::modeling::normal,
    model::{
        ConstrainedModel, Execution,
        assembly::{ModelBuilder, PointwiseLikelihood, PredictiveUnit},
    },
};
use alkat_mpi::{Command, Config, Exit, TaskResult, run};
use std::{fs, ops::ControlFlow, path::Path, process};

const POINT: f64 = 0.75;

fn fixture(root: &Path) -> TaskResult<(Campaign, LikelihoodPartition)> {
    let mut b = ModelBuilder::new();
    let mu = b.real("mu")?.expr();
    let mut units = Vec::new();
    for (name, y) in [("a", 1.), ("b", -0.5), ("c", 1.5), ("d", 3.), ("e", 4.)] {
        let term = normal(&mut b, y, mu, 1.)?;
        b.likelihood(name, term)?;
        units.push(PredictiveUnit {
            name: name.into(),
            factors: vec![name.into()],
            observations: vec![name.into()],
            conditioned_on: vec!["mu".into()],
            integrated_out: vec![],
        });
    }
    let report = PointwiseLikelihood::new(b.compile()?, units)?;
    let plan = LikelihoodPartition::new(&report, &[&["a"], &["c"], &["b"], &["e"], &["d"]])?;
    let provenance = Provenance {
        model: "normal location".into(),
        data: "fixture-v1".into(),
        method: "conditional likelihood".into(),
        source: "worker test".into(),
        settings: Default::default(),
    };
    Ok((
        Campaign::open(root, &provenance, [1; 32], plan.units(), 1024)?,
        plan,
    ))
}

pub(super) fn worker(config: Config, root: &Path, case: &str) -> TaskResult<()> {
    let lose = case != "resume";
    let exit = run(
        config,
        |rank| Ok((rank, fixture(root)?)),
        |_, epoch, bytes| {
            if epoch > 0 {
                verify(root)?;
                return Ok(Command::Stop);
            }
            bytes.copy_from_slice(&POINT.to_le_bytes());
            Ok(Command::Run(bytes.len()))
        },
        |(rank, (campaign, plan)), epoch, bytes| {
            let at = [f64::from_le_bytes(bytes.try_into()?)];
            let request = plan.at(epoch, &at)?;
            for id in campaign.shard(rank.index, rank.size)? {
                if let Some(claim) = campaign.try_claim(id)? {
                    if lose && id.0 == 3 {
                        fs::write(root.join("lost"), b"claimed 3 after publishing 1")?;
                        if case == "exit" {
                            process::exit(42);
                        }
                        process::Command::new("kill")
                            .args(["-KILL", &process::id().to_string()])
                            .status()?;
                        return Err("failed to kill rank".into());
                    }
                    assert!(lose || id.0 != 1, "committed unit recomputed");
                    claim.complete_likelihood(&request)?;
                }
            }
            Ok(ControlFlow::Continue(()))
        },
    )?;
    assert_eq!(exit, Exit::Complete(1));
    Ok(())
}

pub(super) fn verify(root: &Path) -> TaskResult<()> {
    let (campaign, plan) = fixture(root)?;
    let request = plan.at(0, &[POINT])?;
    let local = request.evaluate(Execution::Sequential)?;
    let recovered = campaign.conditional_likelihood(&request)?;
    let mut expected = [0.];
    let mut actual = [0.];
    assert_eq!(
        local.logp_grad(&[POINT], &mut expected)?.to_bits(),
        recovered.logp_grad(&[POINT], &mut actual)?.to_bits()
    );
    assert_eq!(expected.map(f64::to_bits), actual.map(f64::to_bits));
    Ok(())
}

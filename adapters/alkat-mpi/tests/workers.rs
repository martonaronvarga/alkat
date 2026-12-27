//! Run as a binary so MPI initializes on the main thread of each child.
#[path = "workers/inference.rs"]
mod inference;
#[path = "workers/placement.rs"]
mod placement;
#[path = "workers/recovery.rs"]
mod recovery;
#[path = "workers/reductions.rs"]
mod reductions;
#[path = "workers/scores.rs"]
mod scores;

use alkat_mpi::{Command, Config, Exit, Rank, TaskResult, run};
use std::{env, fs, ops::ControlFlow, path::Path, process, rc::Rc, thread};

fn worker(case: &str, ranks: usize, root: &Path) -> TaskResult<()> {
    let config = Config {
        ranks: if case == "wrong-size" {
            ranks + 1
        } else {
            ranks
        },
        identity: if case == "foreign" { [7; 32] } else { [1; 32] },
        capacity: if case == "ordinary" { 16 } else { 8 },
    };
    if matches!(case, "loss" | "exit" | "resume") {
        return recovery::worker(config, root, case);
    }
    if let Some(indices) = case.strip_prefix("placed-") {
        let (group, launch) = indices.split_once('-').unwrap();
        return placement::worker(root, group.parse()?, launch.parse()?);
    }
    if case.starts_with("block-") {
        return reductions::worker(config, case);
    }
    if case.starts_with("score-") {
        return scores::worker(config, case);
    }
    if case.starts_with("infer-") {
        return inference::worker(config, case, root);
    }
    let main_thread = thread::current().id();
    let mut initialized = false;
    let mut finished = 0;
    let result = run(
        config,
        |rank| {
            assert_eq!(thread::current().id(), main_thread);
            assert!(!initialized);
            initialized = true;
            if case == "init" && rank.index == 1 {
                return Err("setup error".into());
            }
            // Rank-local scratch need not cross a thread boundary.
            Ok((rank, Rc::new(main_thread), Vec::<u64>::new()))
        },
        |(rank, owner, history), epoch, bytes| {
            assert_eq!(rank.index, 0);
            assert_eq!(thread::current().id(), **owner);
            assert_eq!(epoch as usize, history.len());
            assert_eq!(bytes, [0; 8]);
            match (case, epoch) {
                ("stop", _) | (_, 3) => Ok(Command::Stop),
                ("cancel", 1) => Ok(Command::Cancel),
                ("driver", 1) => Err("driver error".into()),
                ("over", 1) => Ok(Command::Run(9)),
                _ => {
                    bytes.copy_from_slice(&epoch.to_le_bytes());
                    Ok(Command::Run(if epoch == 0 { 0 } else { 8 }))
                }
            }
        },
        |(Rank { index, size }, owner, history), epoch, bytes| {
            assert_eq!(thread::current().id(), **owner);
            assert_eq!(*size, ranks);
            assert_eq!(epoch as usize, history.len());
            assert_eq!(finished, epoch);
            if epoch == 0 {
                assert!(bytes.is_empty());
            } else {
                assert_eq!(bytes, epoch.to_le_bytes());
            }
            history.push(epoch);
            if epoch == 1 {
                match (case, *index) {
                    ("worker-cancel" | "conflict", 0) => return Ok(ControlFlow::Break(())),
                    ("conflict", 1 | 2) => return Err(format!("worker error {index}").into()),
                    ("long", 1) => return Err("x".repeat(4096).into()),
                    ("panic", 1) => panic!("worker panic"),
                    _ => {}
                }
            }
            finished += 1;
            Ok(ControlFlow::Continue(()))
        },
    );
    let error = match case {
        "mismatch" | "foreign" | "wrong-size" | "ordinary" => {
            assert!(!initialized);
            Some("startup at epoch 0 failed on rank")
        }
        "init" => Some("init at epoch 0 failed on rank 1: setup error"),
        "driver" => Some("request at epoch 1 failed on rank 0: driver error"),
        "over" => Some("request at epoch 1 failed on rank 0: invalid command"),
        "conflict" => Some("work at epoch 1 failed on rank 1: worker error 1"),
        "panic" => Some("work at epoch 1 failed on rank 1: callback panicked"),
        "long" => Some("work at epoch 1 failed on rank 1: xxx"),
        _ => None,
    };
    if let Some(expected) = error {
        let detail = result.unwrap_err().to_string();
        assert!(
            detail.starts_with(expected) && detail.len() < 600,
            "{detail}"
        );
    } else {
        match case {
            "cancel" | "worker-cancel" => assert_eq!(result?, Exit::Cancelled(1)),
            "stop" => assert_eq!(result?, Exit::Complete(0)),
            "ok" => {
                assert_eq!(result?, Exit::Complete(3));
                assert_eq!(finished, 3);
            }
            _ => panic!("unknown case"),
        }
    }
    assert!(
        run(
            config,
            |_| Ok(()),
            |_, _, _| unreachable!(),
            |_, _, _| unreachable!()
        )
        .is_err()
    );
    Ok(())
}

fn launch(case: &str, ranks: usize, root: &Path) -> TaskResult<()> {
    let exe = env::current_exe()?;
    let mut cmd = process::Command::new("timeout");
    cmd.args([
        "--kill-after=5",
        if case == "exit" { "10" } else { "30" },
        "mpiexec",
        "-n",
    ]);
    let count = ranks.to_string();
    if matches!(
        case,
        "mismatch"
            | "score-mixed"
            | "infer-mixed"
            | "block-mixed"
            | "block-anova-changed"
            | "block-lpa-changed"
    ) {
        let other = match case {
            "mismatch" => "foreign",
            "infer-mixed" => "score-mixed",
            "block-mixed" => "block-other",
            "block-anova-changed" => "block-anova-foreign",
            "block-lpa-changed" => "block-lpa-foreign",
            _ => "ordinary",
        };
        cmd.arg("1")
            .arg(&exe)
            .args(["--worker", other, &count])
            .arg(root)
            .args([":", "-n", "1"]);
    } else {
        cmd.arg(&count);
    }
    let output = cmd
        .arg(exe)
        .args(["--worker", case, &count])
        .arg(root)
        .output()?;
    let status = output.status;
    let passed = if matches!(case, "loss" | "exit") {
        // A plain _exit can leave the other rank waiting for the external
        // timeout (124). Require the fault marker and actual restart either way.
        // MPICH returns the signal, Open MPI returns 128 + signal.
        let failed = match case {
            "loss" => matches!(status.code(), Some(9 | 137)),
            _ => matches!(status.code(), Some(42 | 124)),
        };
        failed && root.join("lost").exists()
    } else {
        status.success()
    };
    assert!(
        passed,
        "{case} ({ranks} ranks): {status}\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    println!("passed {case} ({ranks} ranks, {status})");
    Ok(())
}

fn main() -> TaskResult<()> {
    let args: Vec<_> = env::args().collect();
    if let [_, flag, case, count, path] = args.as_slice()
        && flag == "--worker"
    {
        return worker(case, count.parse()?, Path::new(path));
    }
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    placement::check(&root.join("placed"))?;
    for ranks in [1, 2, 4] {
        launch("block-lpa", ranks, root)?;
        launch("block-anova", ranks, root)?;
    }
    for case in [
        "block-init",
        "block-capacity",
        "block-mixed",
        "block-cancel",
        "block-panic",
        "block-lpa-changed",
        "block-anova-changed",
    ] {
        launch(case, 2, root)?;
    }
    for case in [
        "infer-fit",
        "infer-map",
        "infer-reject",
        "infer-fatal",
        "infer-mixed",
        "infer-panic",
    ] {
        launch(case, 2, root)?;
    }
    for kernel in ["hmc", "nuts"] {
        for ranks in [1, 2, 4] {
            launch(&format!("infer-{kernel}"), ranks, root)?;
        }
        launch(&format!("infer-{kernel}-cancel"), 2, root)?;
        launch(&format!("infer-{kernel}-resume"), 4, root)?;
    }
    launch("infer-changed", 2, root)?;
    for ranks in [1, 2, 4] {
        launch("ok", ranks, root)?;
    }
    for case in [
        "stop",
        "mismatch",
        "wrong-size",
        "init",
        "over",
        "cancel",
        "worker-cancel",
        "driver",
        "long",
        "panic",
    ] {
        launch(case, 2, root)?;
    }
    launch("conflict", 3, root)?;
    for ranks in [1, 2, 4] {
        for case in ["score-normal", "score-logit"] {
            launch(case, ranks, root)?;
        }
    }
    for case in [
        "score-likelihood",
        "score-full",
        "score-potential",
        "score-split",
        "score-mismatch",
        "score-mixed",
        "score-capacity",
        "score-fatal",
        "score-global-fatal",
        "score-cancel",
    ] {
        launch(case, 2, root)?;
    }
    for fault in ["loss", "exit"] {
        let path = root.join(fault);
        launch(fault, 2, &path)?;
        restart(&path)?;
    }
    Ok(())
}

fn restart(root: &Path) -> TaskResult<()> {
    let first = root.join("results/1");
    let bytes = fs::read(&first)?;
    let stamp = first.metadata()?.modified()?;
    assert!(!root.join("results/3").exists());
    launch("resume", 4, root)?;
    assert_eq!(fs::read(&first)?, bytes);
    assert_eq!(first.metadata()?.modified()?, stamp);
    recovery::verify(root)
}

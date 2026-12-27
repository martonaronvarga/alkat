//! Exercise the real file boundary without invoking the timing loop.
use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Case(PathBuf);
impl Case {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("alkat-replay-{}-{name}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn command(&self, args: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_schedule"));
        c.args(args)
            .current_dir(&self.0)
            .env_remove("ALKAT_SCHEDULE_WORKSPACE")
            .env_remove("ALKAT_SCHEDULE_CALLS")
            .env_remove("SLURM_JOB_ID");
        c
    }
    fn run(&self, args: &[&str]) -> Value {
        ok(self.command(args).output().unwrap())
    }
    fn reject(&self, name: &str, reason: &str) {
        let output = self
            .command(&["frozen", name, "plan.json"])
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success() && err.contains(reason), "{err}");
        let miss = self.run(&["cached", name, "plan.json"]);
        assert_eq!(miss["recipe"]["name"], "automatic");
        assert!(miss["miss"].as_str().unwrap().contains(reason));
    }
}
impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn ok(out: Output) -> Value {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn export_replay_misses_and_frozen_failures_are_distinct() {
    let c = Case::new("replay");
    let miss = c.run(&["cached", "gaussian", "plan.json"]);
    assert!(miss["miss"].is_string());
    let saved = c.run(&["export", "gaussian", "interchanged", "plan.json"]);
    for mode in ["frozen", "cached"] {
        assert_eq!(saved, c.run(&[mode, "gaussian", "plan.json"]));
    }
    assert_eq!(miss["output_sha256"], saved["output_sha256"]);
    c.reject("shifted", "prepared values changed");
    c.reject("gaussian-wide", "graph or shape changed");
    let cap = ok(c
        .command(&["cached", "gaussian", "plan.json"])
        .env("ALKAT_SCHEDULE_CALLS", "10")
        .output()
        .unwrap());
    assert!(cap["miss"].is_string());
    assert!(
        !c.command(&["cached", "gaussian", "plan.json"])
            .env("ALKAT_SCHEDULE_WORKSPACE", "1")
            .output()
            .unwrap()
            .status
            .success()
    );
    c.run(&["export", "grouped", "distributed", "plan.json"]);
    c.reject("regrouped", "index structure changed");
    assert!(
        !c.command(&["tune", "gaussian", "results"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(!c.0.join("results").exists());
}

#[test]
fn malformed_or_unavailable_recipes_never_install() {
    let c = Case::new("invalid");
    let saved = c.run(&["export", "gaussian", "fused64", "plan.json"]);
    let path = c.0.join("plan.json");
    for (field, replacement, reason) in [
        ("/schema", Value::from(2), "unsupported recipe schema"),
        (
            "/key/provider",
            Value::from("unknown"),
            "unavailable provider",
        ),
        (
            "/key/binary",
            Value::from("another executable"),
            "build, target",
        ),
        ("/choices/0/first", Value::from(0), "invalid scope"),
        ("/choices/0/width", Value::from(0), "invalid scope"),
    ] {
        let mut recipe = saved["recipe"].clone();
        *recipe.pointer_mut(field).unwrap() = replacement;
        fs::write(&path, serde_json::to_vec(&recipe).unwrap()).unwrap();
        c.reject("gaussian", reason);
    }
    fs::write(&path, b"{").unwrap();
    c.reject("gaussian", "EOF");
}

#[test]
fn simultaneous_writers_publish_a_complete_valid_record() {
    let c = Case::new("concurrent");
    let listed = c.run(&["list", "nonlinear"]);
    let routes = ["fused256", "distributed", "interchanged"];
    let children = routes
        .into_iter()
        .map(|name| {
            assert!(listed.as_array().unwrap().iter().any(|r| r["name"] == name));
            c.command(&["export", "nonlinear", name, "plan.json"])
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect::<Vec<_>>();
    let accepted: Vec<_> = children
        .into_iter()
        .map(|p| ok(p.wait_with_output().unwrap()))
        .collect();
    let replay = c.run(&["frozen", "nonlinear", "plan.json"]);
    assert!(accepted.contains(&replay));
    assert_eq!(fs::read_dir(&c.0).unwrap().count(), 1);
    assert_eq!(
        replay["output_sha256"],
        c.run(&["evaluate", "nonlinear", "automatic"])["output_sha256"]
    );
}

#[cfg(alkat_l42_joint)]
#[test]
fn trainer_export_and_beam_reproduce_the_same_checked_prediction() {
    let c = Case::new("beam");
    let query = ["gaussian", "4096", "262144"];
    let key = c
        .command(&["beam-key", query[0], query[1], query[2]])
        .output()
        .unwrap();
    assert!(key.status.success());
    let key = String::from_utf8(key.stdout).unwrap();
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts/schedule_model.py");
    let python = |args: &[&str]| {
        let out = Command::new("python3")
            .arg(&script)
            .args(args)
            .current_dir(&c.0)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    python(&["fixture", key.trim(), "model.bin"]);
    let args = ["beam", query[0], query[1], query[2], "model.bin", "12"];
    let trace = c.run(&args);
    assert_eq!(trace, c.run(&args));
    assert_eq!(trace["truncated"], true);
    assert_eq!(trace["trials"].as_array().unwrap().len(), 12);
    assert_eq!(trace["terms"].as_array().unwrap().len(), 27);
    assert!(
        trace["trials"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["recipe"]["placement"] == "structural")
    );
    let pair = c.run(&["beam", query[0], query[1], query[2], "model.bin", "2"]);
    assert_eq!(pair["checked"], 2);
    assert_eq!(pair["output_sha256"], trace["output_sha256"]);
    assert!(
        pair["trials"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["recipe"]["placement"] == "structural")
    );
    fs::write(c.0.join("trace.json"), serde_json::to_vec(&trace).unwrap()).unwrap();
    python(&["check", "model.bin", "trace.json"]);
    let stale = c.run(&["beam", query[0], query[1], "524288", "model.bin"]);
    assert!(stale["fallback"].is_string());
    assert_eq!(stale["output_sha256"], trace["output_sha256"]);
    assert!(stale["predicted_ns"].is_null());
}

#[test]
fn corpus_measure_requires_allocation_before_consuming_any_input() {
    let case = Case::new("corpus");
    for source in ["stock", "statistical"] {
        let status = case.command(&["corpus-measure", source]).output().unwrap();
        assert!(!status.status.success());
        assert!(status.stdout.is_empty());
    }
}

#[test]
fn untimed_corpus_retains_unsupported_graphs_and_exhaustive_control() {
    use std::{io::Write, process::Stdio};
    let case = Case::new("check");
    #[cfg(alkat_l42_joint)]
    let args = {
        let output = case
            .command(&["beam-key", "gaussian", "4096", "262144"])
            .output()
            .unwrap();
        assert!(output.status.success());
        let key = String::from_utf8(output.stdout).unwrap();
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts/schedule_model.py");
        assert!(
            Command::new("python3")
                .arg(script)
                .args(["fixture", key.trim(), "model.bin"])
                .current_dir(&case.0)
                .status()
                .unwrap()
                .success()
        );
        ["corpus-check", "4096", "262144", "model.bin"]
    };
    #[cfg(not(alkat_l42_joint))]
    let args = ["corpus-check", "stock"];
    let mut child = case
        .command(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    for (family, rows, parameters) in [("normal", 17, 4), ("small", 129, 0), ("ordered", 0, 0)] {
        let request = serde_json::json!({"family":family,"rows":rows,"parameters":parameters,
            "variant":1,"seed":2019,"round":0});
        writeln!(input, "{request}").unwrap();
    }
    drop(input);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let groups = serde_json::Deserializer::from_slice(&output.stdout)
        .into_iter::<Value>()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(groups.len(), 3);
    assert!(
        groups[0]["error"]
            .as_str()
            .unwrap()
            .contains("no portable identity")
    );
    assert!(groups[0]["trials"].as_array().unwrap().is_empty());
    assert_eq!(
        groups[1]["trials"].as_array().unwrap().len(),
        if cfg!(alkat_l42_joint) { 5 } else { 1 }
    );
    assert_eq!(groups[2]["trials"].as_array().unwrap().len(), 1);
    for group in &groups[1..] {
        assert_eq!(group["mode"], "corpus-check");
        assert_eq!(group["timed"], false);
        assert!(group["error"].is_null());
        for trial in group["trials"].as_array().unwrap() {
            assert!(trial["error"].is_null());
            assert!(trial.get("spent_ns").is_none());
            assert!(trial.get("first_ns").is_none());
            assert!(trial["blocks"].as_array().unwrap().is_empty());
        }
    }
}

#[cfg(alkat_l42_joint)]
#[test]
fn structural_suite_checks_placement_scratch_and_rejections_without_weights() {
    use serde_json::json;
    use std::{io::Write, process::Stdio};
    let case = Case::new("structural");
    let file = case.0.join("suite.json");
    let args = ["corpus-check", "4096", "262144", "policy", "suite.json"];
    let mut suite = json!({"schema":1,"checks":1,"milliseconds":1,
                           "models":[],"structural_only":true});
    fs::write(&file, suite.to_string()).unwrap();
    let mut child = case
        .command(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let cases = [
        ("square", 0, "pointwise", 130),
        ("objective", 0, "objective", 131),
        ("design", 9, "affine", 138),
        ("gather", 9, "gather", 10),
        ("panel", 9, "", 0),
    ];
    let mut stdin = child.stdin.take().unwrap();
    for (family, p, _, _) in cases {
        let request =
            json!({"family":family,"variant":3,"parameters":p,"rows":129,"seed":2019,"round":0});
        writeln!(stdin, "{request}").unwrap();
    }
    drop(stdin);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let groups = serde_json::Deserializer::from_slice(&output.stdout)
        .into_iter::<Value>()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(groups.len(), cases.len());
    for (g, (_, _, kind, slots)) in groups.iter().zip(cases) {
        assert!(g["error"].is_null());
        assert_eq!(g["failures"], json!([]));
        assert_eq!(g["policies"], json!([]));
        assert_eq!(g["terminal_count"], 1 + usize::from(slots > 0));
        if slots > 0 {
            assert_eq!(g["arena_bytes"][1], slots * 8);
            let trial = &g["trials"][1];
            assert_eq!(
                trial["recipe"],
                json!({"placement":"structural","kind":kind})
            );
            assert_eq!(trial["blocks"], json!([]));
            assert!(trial["error"].is_null());
        }
    }
    suite["fold_only"] = json!(true);
    fs::write(&file, suite.to_string()).unwrap();
    let failed = case.command(&args).output().unwrap();
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("invalid policy experiment"));
}

#[cfg(alkat_l42_joint)]
#[test]
fn retained_suite_charges_one_buffer_only_for_delayed_shared_rows() {
    use serde_json::json;
    use std::{io::Write, process::Stdio};
    let case = Case::new("retention");
    let file = case.0.join("suite.json");
    let args = ["corpus-check", "4096", "262144", "policy", "suite.json"];
    let mut suite = json!({"schema":1,"checks":1,"milliseconds":1,
                           "models":[],"structural_only":true,"retain_rows":true,
                           "row_budgets":[0,151,152,4096]});
    fs::write(&file, suite.to_string()).unwrap();
    let mut child = case
        .command(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let cases = [
        ("design", 18, 19, 8, 3),
        ("design", 19, 259, 9, 3),
        ("gather", 18, 19, 6, 3),
        ("gather", 15, 259, 9, 3),
        ("objective", 19, 259, 0, 2),
        ("design", 17, 259, 9, 2),
        ("gather", 16, 259, 9, 2),
    ];
    let mut input = child.stdin.take().unwrap();
    for (family, variant, n, k, _) in cases {
        writeln!(
            input,
            "{}",
            json!({"family":family,"variant":variant,"parameters":k,
                "rows":n,"seed":2019,"round":0})
        )
        .unwrap();
    }
    drop(input);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let groups = serde_json::Deserializer::from_slice(&output.stdout)
        .into_iter::<Value>()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(groups.len(), cases.len());
    for (g, (family, _, n, k, count)) in groups.iter().zip(cases) {
        assert!(g["error"].is_null());
        assert_eq!(g["failures"], json!([]));
        assert_eq!(g["terminal_count"], count);
        assert_eq!(g["trials"][1]["recipe"]["placement"], "structural");
        let storage = g["storage"].as_array().unwrap();
        assert_eq!(storage.len(), 4);
        for (row, cap) in storage.iter().zip([0, 151, 152, 4096]) {
            assert_eq!(row["extra_limit"], cap);
            assert!(row["setup_ns"].is_null());
            let expected = if count == 2 {
                "direct"
            } else if (n == 19 && (family == "design" || cap >= 152)) || cap >= 4096 {
                "retain"
            } else {
                "regenerate"
            };
            assert_eq!(row["choice"], expected);
            let j = if expected == "retain" { 2 } else { 1 };
            assert_eq!(row["index"], j);
            assert_eq!(row["arena_bytes"], g["arena_bytes"][j]);
            assert_eq!(row["retention_bytes"].is_null(), count == 2);
            assert_eq!(
                row["workspace_bytes"],
                row[if j == 2 {
                    "retention_bytes"
                } else {
                    "baseline_bytes"
                }]
            );
        }
        if count == 3 {
            assert_eq!(g["trials"][2]["recipe"]["placement"], "retained");
            let tile = if family == "design" { n.min(128) } else { 0 };
            assert_eq!(g["arena_bytes"][1], 8 * (1 + k + tile));
            assert_eq!(g["arena_bytes"][2], 8 * (1 + k + n));
        }
    }
    suite["row_budgets"] = json!([128, 128]);
    fs::write(&file, suite.to_string()).unwrap();
    assert!(!case.command(&args).output().unwrap().status.success());
    suite["row_budgets"] = json!([]);
    suite["structural_only"] = json!(false);
    suite["fold_only"] = json!(true);
    fs::write(&file, suite.to_string()).unwrap();
    assert!(!case.command(&args).output().unwrap().status.success());
}

#[cfg(alkat_l42_joint)]
#[test]
fn portfolio_cache_recomputes_scope_storage_and_binding() {
    use serde_json::json;
    use std::{io::Write, process::Stdio};
    let case = Case::new("portfolio");
    let mut suite = json!({"schema":1,"checks":64,"milliseconds":1,"models":[],
        "structural_only":true,"retain_rows":true,"portfolio":true,"row_budgets":[65536]});
    let run = |config: &Value, seed: usize| {
        fs::write(case.0.join("suite.json"), config.to_string()).unwrap();
        let mut child = case
            .command(&["corpus-check", "4096", "1048576", "policy", "suite.json"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(
            child.stdin.take().unwrap(),
            "{}",
            json!({"family":"gather","rows":8195,
            "parameters":33,"variant":19,"round":0,"seed":seed})
        )
        .unwrap();
        let g = ok(child.wait_with_output().unwrap());
        assert_eq!(g["error"], Value::Null);
        assert_eq!(g["failures"], json!([]));
        assert!(
            g["trials"]
                .as_array()
                .unwrap()
                .iter()
                .all(|t| t["error"].is_null())
        );
        g["portfolio"][0].clone()
    };
    let r = run(&suite, 2019);
    assert_eq!(r["work"]["replayed"], 3);
    assert_eq!(r["work"]["saved"], 8192);
    assert_eq!(r["ticket"]["recipe"]["storage"], "prefix");
    let save = |v: Value| fs::write(case.0.join("cache.json"), v.to_string()).unwrap();
    suite["cache"] = json!("cache.json");
    save(json!([r["ticket"]]));
    assert_eq!(run(&suite, 2019)["reason"], "checked replay");
    assert_eq!(run(&suite, 2020)["reason"], "cache miss");
    let mut compact = suite.clone();
    compact["compact_only"] = json!(true);
    let fallback = run(&compact, 2019);
    assert_eq!(fallback["reason"], "cache miss");
    assert!(
        fallback["legal"]
            .as_array()
            .unwrap()
            .iter()
            .all(|c| c["index"] != 0)
    );
    save(json!([r["ticket"], r["ticket"]]));
    assert_eq!(run(&suite, 2019)["reason"], "cache miss");
    let mut changed = r["ticket"].clone();
    changed["workspace_bytes"] = json!(r["allocated_bytes"].as_u64().unwrap() + 1);
    save(json!([changed]));
    assert_eq!(run(&suite, 2019)["reason"], "cache miss");
    let mut changed = r["ticket"].clone();
    changed["recipe"]["prefix"] = json!(8193);
    save(json!([changed]));
    assert_eq!(run(&suite, 2019)["reason"], "cache miss");
}

#[cfg(alkat_l42_joint)]
#[test]
fn physical_receipts_link_pre_execution_features_to_real_work_only_when_requested() {
    use serde_json::json;
    use std::{io::Write, process::Stdio};
    let case = Case::new("physical");
    let file = case.0.join("suite.json");
    let args = ["corpus-check", "4096", "1048576", "policy", "suite.json"];
    let mut config = json!({"schema":1,"checks":64,"milliseconds":1,"models":[],
        "structural_only":true,"retain_rows":true,"portfolio":true,"row_budgets":[40,65536]});
    let run = |config: &Value| {
        fs::write(&file, config.to_string()).unwrap();
        let mut child = case
            .command(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(
            child.stdin.take().unwrap(),
            "{}",
            json!({"family":"design","rows":263,
            "parameters":9,"variant":19,"round":0,"seed":2019})
        )
        .unwrap();
        let g = ok(child.wait_with_output().unwrap());
        assert_eq!(g["error"], Value::Null);
        assert_eq!(g["failures"], json!([]));
        g
    };
    let old = run(&config);
    assert!(old.get("physical").is_none());
    config["physical_features"] = json!(4);
    let g = run(&config);
    assert_eq!(g["physical"]["version"], 4);
    assert_eq!(g["physical"]["columns"], 9);
    assert_eq!(g["physical"]["source"], "affine");
    assert_eq!(g["physical"]["page_bytes"], 4096);
    assert_eq!(old["output"], g["output"]);
    for (pos, d) in g["portfolio"].as_array().unwrap().iter().enumerate() {
        assert_eq!(old["portfolio"][pos]["ticket"], d["ticket"]);
        assert_eq!(d["feature_ns"], Value::Null);
        for item in d["legal"].as_array().unwrap() {
            let trial = &g["trials"][item["index"].as_u64().unwrap() as usize];
            assert_eq!(trial["error"], Value::Null);
            assert!(trial["stages"].is_null());
            let f = &item["physical"];
            assert_eq!(f["work"], trial["observed_work"]);
            if trial["recipe"]["storage"] == "prefix" {
                assert_eq!(f["prefix_tail"], 5);
                assert_eq!(f["tail_rows"], 2);
                assert_eq!(f["work"]["predictions"], 521);
            }
            if trial["recipe"]["kernel"] == "packed4" {
                assert_eq!(f["pack_elements"], 263 * 9);
                assert_eq!(f["design_reads"], 3 * 263 * 9);
            }
        }
    }
    config["physical_features"] = json!(3);
    fs::write(&file, config.to_string()).unwrap();
    assert!(!case.command(&args).output().unwrap().status.success());
    config["physical_features"] = json!(4);
    config["portfolio"] = json!(false);
    fs::write(&file, config.to_string()).unwrap();
    assert!(!case.command(&args).output().unwrap().status.success());
}

#[cfg(alkat_l42_joint)]
#[test]
fn headroom_table_is_scoped_and_can_only_select_admitted_recipes() {
    use serde_json::json;
    use std::{io::Write, process::Stdio};
    let case = Case::new("headroom");
    let file = case.0.join("suite.json");
    let args = ["corpus-check", "4096", "1048576", "policy", "suite.json"];
    let run = |config: &Value| {
        fs::write(&file, config.to_string()).unwrap();
        let mut child = case
            .command(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(
            child.stdin.take().unwrap(),
            "{}",
            json!({"family":"design","rows":263,
            "parameters":9,"variant":19,"round":0,"seed":2019})
        )
        .unwrap();
        ok(child.wait_with_output().unwrap())
    };
    let cell = json!({"cap":40,"compact":true,"source":"affine","square":true,"tanh":true,
        "delayed":true,"choices":["packed4","tanh","panel4"]});
    let mut full = cell.clone();
    full["compact"] = json!(false);
    let mut config = json!({"schema":1,"checks":64,"milliseconds":1,"models":[],
        "structural_only":true,"retain_rows":true,"portfolio":true,"row_budgets":[40],
        "physical_features":4,"headroom":[cell,full]});
    let group = run(&config);
    assert!(group["error"].is_null());
    let d = &group["portfolio"][0];
    for (name, offset) in [("compact", 1), ("full", 0)] {
        let scope = &d["scopes"][name];
        let installed = scope["install_ns"].as_array().unwrap();
        assert_eq!(
            installed.len() + offset,
            d["legal"].as_array().unwrap().len()
        );
        assert!(installed.iter().all(Value::is_null));
        assert!(scope["discovery_ns"].is_null());
        let fitted = &scope["fitted"];
        assert_eq!(fitted[0]["position"], scope["rules"]["direct"]["position"]);
        let panel = offset + fitted[2]["position"].as_u64().unwrap() as usize;
        let pos = d["legal"][panel]["index"].as_u64().unwrap() as usize;
        assert_eq!(group["trials"][pos]["recipe"]["kernel"], "panel4");
        assert!(fitted[1]["ns"].is_null());
        if name == "compact" {
            assert!(scope["rules"].get("incumbent").is_none());
            assert_eq!(fitted[1]["position"], scope["rules"]["direct"]["position"]);
        } else {
            assert_eq!(fitted[1]["position"], 0);
        }
    }
    for (table, reason) in [
        (json!([cell]), "missing fitted cell"),
        (json!([cell, full, cell]), "ambiguous fitted cell"),
    ] {
        config["headroom"] = table;
        assert_eq!(run(&config)["error"], reason);
    }
    config["headroom"] = json!([cell, full]);
    for (rule, reason) in [
        ("incumbent", "compact table requested incumbent"),
        ("external_kernel", "unknown headroom rule"),
    ] {
        config["headroom"][0]["choices"][1] = json!(rule);
        assert_eq!(run(&config)["error"], reason);
    }
    for (key, value) in [
        ("compact_only", json!(true)),
        ("physical_features", json!(0)),
        ("cache", json!("cached.json")),
    ] {
        let mut invalid = config.clone();
        invalid[key] = value;
        fs::write(&file, invalid.to_string()).unwrap();
        assert!(!case.command(&args).output().unwrap().status.success());
    }
}

#[test]
fn dependency_export_retains_both_response_ports_and_shared_predictor() {
    use serde_json::json;
    use std::{io::Write, process::Stdio};
    let case = Case::new("graph-dependencies");
    #[cfg(alkat_l42_joint)]
    let args = {
        fs::write(
            case.0.join("suite.json"),
            json!({"schema":1,"checks":64,
            "milliseconds":1,"models":[],"structural_only":true,"retain_rows":true,
            "portfolio":true,"row_budgets":[65536],"physical_features":4})
            .to_string(),
        )
        .unwrap();
        ["corpus-check", "4096", "1048576", "policy", "suite.json"]
    };
    #[cfg(not(alkat_l42_joint))]
    let args = ["corpus-check", "stock"];
    for (family, shape) in [
        ("design_observed2", json!([130])),
        ("gather_observed2", json!([130])),
        ("design_panel2", json!([130, 1])),
        ("gather_panel2", json!([65, 2])),
    ] {
        let mut child = case
            .command(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(
            child.stdin.take().unwrap(),
            "{}",
            json!({"family":family, "rows":130,
            "parameters":7, "variant":0, "round":0, "seed":2019})
        )
        .unwrap();
        let g = ok(child.wait_with_output().unwrap());
        assert!(g["error"].is_null(), "{g}");
        let nodes = g["dependencies"]["region"].as_array().unwrap();
        let readers: Vec<_> = nodes.iter().filter(|n| n["op"] == "subtract").collect();
        assert_eq!(readers.len(), 2);
        assert_eq!(readers[0]["args"][0], readers[1]["args"][0]);
        assert_ne!(readers[0]["args"][1], readers[1]["args"][1]);
        for r in readers {
            let obs = &nodes[r["args"][1].as_u64().unwrap() as usize];
            assert_eq!(obs["op"], "data");
            assert_eq!(obs["shape"], shape);
        }
        for sq in nodes.iter().filter(|n| n["op"] == "multiply") {
            assert_eq!(sq["args"][0], sq["args"][1]);
        }
    }
}

fn development_row(case: &Case, args: &[&str], req: &Value) -> Output {
    use std::{io::Write, process::Stdio};
    let mut child = case
        .command(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    writeln!(child.stdin.take().unwrap(), "{req}").unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn scale_requests_keep_timing_separate_and_require_the_full_control_set() {
    use serde_json::json;
    let case = Case::new("scale");
    let mut request = json!({"request":{"family":"chain","variant":4095,"parameters":9,
        "rows":259,"round":0,"seed":2019},"extra":65536,"take":[]});
    let plans = ["corpus-scale", "plans"];
    let choices = ["corpus-scale", "choices"];
    let row = ok(development_row(&case, &plans, &request));
    assert_eq!(row["schema"], 2);
    assert!(row["cpu"].is_null());
    assert!(
        !development_row(&case, &["corpus-audit", "plans"], &request)
            .status
            .success()
    );
    if cfg!(alkat_l42_joint) {
        let all = ok(development_row(&case, &choices, &request));
        assert_eq!(all["output"], row["output"]);
        let trials = all["trials"].as_array().unwrap();
        assert!(trials.len() >= 60);
        assert!(trials.iter().all(|t| t.get("observed_work").is_none()));
        let index = trials
            .iter()
            .position(|t| t["recipe"]["kernel"] == "grid-96-2-2")
            .unwrap();
        let t = &trials[index];
        assert_eq!(t["physical"]["dots"], 2);
        assert_eq!(t["physical"]["panel_tail"], 1);
        request["take"] = json!([0, all["direct"], index]);
        let subset = ok(development_row(&case, &plans, &request));
        assert_eq!(subset["trials"].as_array().unwrap().len(), 3);
        assert_eq!(subset["trials"][2]["features"], t["features"]);
        assert_eq!(subset["trials"][2]["observed_work"], t["physical"]["work"]);
        for take in [
            json!([0, index]),
            json!([0, all["direct"], index, index]),
            json!([0, all["direct"], 256]),
        ] {
            request["take"] = take;
            assert!(!development_row(&case, &plans, &request).status.success());
        }
    } else {
        assert!(!development_row(&case, &choices, &request).status.success());
    }
}

#[cfg(alkat_l42_joint)]
#[test]
fn scale_prediction_falls_back_to_the_requested_legal_anchor() {
    use serde_json::json;
    let case = Case::new("anchor");
    let mut request = json!({"request":{"family":"chain","variant":15,"parameters":7,
        "rows":259,"round":0,"seed":2019},"extra":4096,"take":[],"anchor":4});
    let hash = "0".repeat(64);
    let args = ["corpus-scale", "predict", "missing.json", &hash];
    let row = ok(development_row(&case, &args, &request));
    assert_eq!(row["rank"]["selected"], 4);
    assert_eq!(row["rank"]["reason"], "invalid artifact");
    assert_eq!(row["trials"][0]["index"], 4);
    assert_eq!(row["rank"]["samples"], json!([]));
    assert!(
        !development_row(&case, &["corpus-scale", "plans"], &request)
            .status
            .success()
    );
    request["anchor"] = row["count"].clone();
    assert!(!development_row(&case, &args, &request).status.success());
}

#[test]
fn expanded_choices_require_fresh_legal_bindings() {
    use serde_json::json;
    let case = Case::new("expanded");
    let plans = ["corpus-audit", "plans"];
    let mut request = json!({"request":{"family":"design_observed2","parameters":7,"variant":0,
        "rows":130,"round":0,"seed":2019},"extra":65536,"take":[]});
    let row = ok(development_row(&case, &plans, &request));
    assert_eq!(row["case"], request);
    assert_eq!(row["joint"], cfg!(alkat_l42_joint));
    assert!(row["cpu"].is_null());
    if cfg!(alkat_l42_joint) {
        let trials = row["trials"].as_array().unwrap();
        assert_eq!(
            trials
                .iter()
                .filter(|t| t["recipe"]["kernel"] == "blocked32")
                .count(),
            4
        );
        for t in trials {
            assert!(t["setup_ns"].is_null());
            assert_eq!(t["blocks"], json!([]));
            assert_eq!(t["features"].as_array().unwrap().len(), 40);
            assert_eq!(t["physical"]["work"], t["observed_work"]);
            if cfg!(feature = "allocation-preflight") {
                assert_eq!(t["allocation"]["hot"], 0);
            }
        }
    } else {
        assert!(row.get("trials").is_none());
    }
    for family in [
        "design_prior",
        "design_block",
        "design_prior_block",
        "gather_prior",
    ] {
        request["request"]["family"] = json!(family);
        request["request"]["variant"] = json!(7);
        let row = ok(development_row(&case, &plans, &request));
        assert!(row["dependencies"]["region"].is_array());
        assert!(row["output"].is_string());
    }
    request["take"] = json!([0, 2]);
    assert!(!development_row(&case, &plans, &request).status.success());
    request["take"] = json!([]);
    request["extra"] = json!(700);
    assert!(!development_row(&case, &plans, &request).status.success());
}

#[cfg(alkat_l42_joint)]
#[test]
fn student_checks_model_scope_budget_and_rank_before_installation() {
    use serde_json::json;
    use sha2::{Digest, Sha256};
    let case = Case::new("student");
    let request = json!({"request":{"family":"design_observed2","parameters":7,"variant":0,
        "rows":130,"round":0,"seed":2019},"extra":65536,"take":[]});
    let plans = ok(development_row(&case, &["corpus-audit", "plans"], &request));
    let mut weights = vec![vec![0.; 40]; 16];
    weights[0][36] = 1.;
    let mut out = vec![0.; 16];
    out[0] = -1.;
    let model = json!({"schema":1,"target":plans["target"],"training":"a".repeat(64),"calls":1024,
        "domain":[34,8192,2,31],"center":vec![0.;40],"scale":vec![1.;40],"margin":0.1,
        "hidden":weights,"bias":vec![0.;16],"out":out,"intercept":0.});
    let run = |m: &Value, bad_hash: bool| {
        let bytes = serde_json::to_vec(m).unwrap();
        fs::write(case.0.join("student.json"), &bytes).unwrap();
        let sha = if bad_hash {
            "0".repeat(64)
        } else {
            format!("{:x}", Sha256::digest(&bytes))
        };
        let row = ok(development_row(
            &case,
            &["corpus-student", "rank", "student.json", &sha],
            &request,
        ));
        assert_eq!(row["rank"]["samples"], json!([]));
        assert_eq!(row["output"], plans["output"]);
        assert_eq!(row["trials"][0]["index"], row["rank"]["selected"]);
        row
    };
    let chosen = run(&model, false);
    assert_eq!(chosen["rank"]["reason"], "student");
    assert_eq!(chosen["trials"][0]["recipe"]["kernel"], "blocked32");
    assert_eq!(run(&model, true)["rank"]["reason"], "invalid artifact");
    for (field, value, reason) in [
        ("target", json!("stale"), "invalid artifact"),
        ("calls", json!(10), "invalid artifact"),
        ("scale", json!(vec![0.; 40]), "invalid artifact"),
        ("hidden", json!([]), "invalid artifact"),
        ("intercept", json!(33.), "unsupported input"),
        ("domain", json!([256, 1024, 2, 9]), "unsupported input"),
        ("margin", json!(1.), "abstain"),
    ] {
        let mut changed = model.clone();
        changed[field] = value;
        let row = run(&changed, false);
        assert_eq!(row["rank"]["reason"], reason);
        assert_eq!(row["rank"]["selected"], plans["direct"]);
    }
}

#[test]
fn statistical_check_exercises_registered_models_and_masked_directions() {
    use serde_json::json;
    use std::{io::Write, process::Stdio};
    let case = Case::new("statistical");
    let run = |req: &Value| {
        let mut child = case
            .command(&["corpus-check", "statistical"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(child.stdin.take().unwrap(), "{req}").unwrap();
        child.wait_with_output().unwrap()
    };
    let mut req = json!({"family":"regression","law":"gaussian","rows":192,"seed":45,
        "mask":"periodic","fit":true});
    for law in ["gaussian", "logit"] {
        req["law"] = json!(law);
        let receipt = ok(run(&req));
        assert_eq!(receipt["request"], req);
        assert_eq!(receipt["timed"], false);
        assert!(receipt.get("trials").is_none());
        assert!(receipt.get("binding_ns").is_none());
        let routes = receipt["result"]["routes"].as_array().unwrap();
        let count = if law == "logit" && cfg!(alkat_l42_joint) {
            4
        } else {
            2
        };
        assert_eq!(routes.len(), count);
        for (i, route) in routes.iter().enumerate() {
            assert_eq!(route["fallbacks"], 0);
            assert_eq!(route["checks"].as_array().unwrap().len(), 4);
            assert_eq!(route["report"].as_array().unwrap().len(), 192);
            assert_eq!(route["accepted"] == 0, i == 0);
            if law == "logit" {
                assert_eq!(route["checks"], routes[0]["checks"]);
                assert_eq!(route["report"], routes[0]["report"]);
            }
        }
        let mut changed = req.clone();
        changed["mask"] = json!("block");
        assert_ne!(
            receipt["result"]["binding"],
            ok(run(&changed))["result"]["binding"]
        );
    }
    let mut coupled = req.clone();
    coupled["coupled"] = json!(true);
    assert!(!run(&coupled).status.success());
    coupled["law"] = json!("gaussian");
    let model = ok(run(&coupled));
    let assembly = model["dependencies"]["assembly"].as_array().unwrap();
    let priors: Vec<_> = assembly
        .iter()
        .filter(|n| n["roles"] == json!(["prior"]))
        .collect();
    assert_eq!(priors.len(), 2);
    assert_eq!(priors[1]["args"][1], priors[0]["args"][0]);
    assert_eq!(assembly.last().unwrap()["roles"], json!(["likelihood"]));
    coupled["fit"] = json!(false);
    assert!(!run(&coupled).status.success());
    req["rows"] = json!(513);
    req["fit"] = json!(false);
    // These are explicit strategy requests. The joint build admits
    // wider registered logit sites, while stock rows still stop at 512.
    let wide = cfg!(alkat_l42_joint);
    for (law, n, admitted) in [
        ("logit", 127, false),
        ("logit", 512, true),
        ("logit", 513, wide),
        ("logit", 4096, wide),
        ("gaussian", 513, false),
    ] {
        let mut probe = req.clone();
        probe["law"] = json!(law);
        probe["rows"] = json!(n);
        let result = ok(run(&probe));
        let routes = result["result"]["routes"].as_array().unwrap();
        assert_eq!(routes.len(), if wide && law == "logit" { 4 } else { 2 });
        for route in &routes[1..] {
            if admitted {
                assert!(route.get("rejected").is_none());
                assert_eq!(route["fallbacks"], 0);
                assert_eq!(route["accepted"], 3);
                assert_eq!(route["checks"], routes[0]["checks"]);
            } else {
                assert_eq!(route["rejected"], "Shape");
                assert!(route.get("checks").is_none());
            }
        }
    }
    for (field, value) in [
        ("rows", json!(0)),
        ("rows", json!(4097)),
        ("mask", json!("unknown")),
        ("active", json!(true)),
        ("law", json!("poisson")),
    ] {
        let mut changed = req.clone();
        changed[field] = value;
        assert!(!run(&changed).status.success());
    }
    let mut derivatives = Vec::new();
    for active in [[true, false], [false, true], [true, true]] {
        let req =
            json!({"family":"random_intercept","groups":7,"seed":42,"rows":191,"active":active});
        derivatives.push(ok(run(&req))["result"]["tangent"].as_f64().unwrap());
    }
    assert_eq!(derivatives[0] + derivatives[1], derivatives[2]);
}

#[test]
fn gaussian_blocks_cover_both_families_without_emitting_training_labels() {
    use serde_json::json;
    use std::{io::Write, process::Stdio};
    let case = Case::new("gaussian-blocks");
    for family in ["slopes", "anova"] {
        let request = json!({"family":family,"groups":8,"repeats":2,"irregular":true,"seed":123});
        let mut child = case
            .command(&["corpus-check", "gaussian-blocks"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(child.stdin.take().unwrap(), "{request}").unwrap();
        let row = ok(child.wait_with_output().unwrap());
        assert_eq!(row["request"], request);
        assert_eq!(row["timed"], false);
        assert!(row.get("trials").is_none());
        let routes = row["routes"].as_array().unwrap();
        assert_eq!(routes.len(), if family == "anova" { 8 } else { 4 });
        assert_eq!(routes[0]["checks"], routes[1]["checks"]);
        assert_eq!(routes[2]["checks"], routes[3]["checks"]);
        assert!(routes[1]["kernel"].as_str().is_some());
        if family == "anova" {
            assert!(routes[4]["features"][7].as_u64().unwrap() < 8);
            assert_eq!(routes[7]["name"], "dense");
            assert_eq!(routes[7]["features"][5], 4 + 7 + 2 * 8);
            assert_eq!(routes[7]["features"][6], 0);
        }
    }
}

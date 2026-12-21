#[cfg(feature = "enzyme")]
// This shared file also contains runtime native fixtures, unused by this exporter.
#[allow(dead_code)]
#[path = "src/conformance.rs"]
mod conformance;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(alkat_l42_joint)");
    let compiler = std::process::Command::new(std::env::var_os("RUSTC").unwrap())
        .arg("-vV")
        .output()
        .expect("query rustc");
    assert!(compiler.status.success());
    println!(
        "cargo:rustc-env=ALKAT_COMPILER={}",
        String::from_utf8(compiler.stdout)
            .unwrap()
            .replace('\n', " ")
    );
    println!(
        "cargo:rustc-env=ALKAT_TARGET={}",
        std::env::var("TARGET").unwrap()
    );
    println!(
        "cargo:rustc-env=ALKAT_TARGET_FEATURES={}",
        std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default()
    );
    println!("cargo:rerun-if-changed=src/conformance.rs");
    #[cfg(feature = "enzyme")]
    {
        let (x, y) = conformance::covariance_data();
        let model =
            conformance::build("covariance", 32, 2, &x, &y).expect("valid covariance fixture");
        let source =
            alkat::autodiff::codegen::enzyme_source(&model).expect("supported native normals");
        let path = std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
        std::fs::write(path.join("covariance.rs"), source).expect("write generated model");
    }
}

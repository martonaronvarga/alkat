<img src=".github/logo.svg" align="right" width="116" height="116" alt="Alkat's monochrome ASCII cube">

# Alkat

[![Rust CI](https://github.com/martonaronvarga/alkat/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/martonaronvarga/alkat/actions/workflows/ci.yml)

**A compiler and runtime for statistical models.**

**The model tells Alkat what it can avoid recomputing.** Alkat’s compiler can
use the structure of a statistical model as well as the arithmetic needed
to fit it. For supported Gaussian regressions, it can summarize the fixed
observations once and use that summary to evaluate the likelihood and
gradient as parameters change. On that path, the repeated pass over the data
goes away without changing the model. If the numerical checks don’t admit
the shortcut, Alkat falls back to the original calculation.
[See the Gaussian case study.](docs/native-model-performance.md#14-applying-the-sufficient-statistics-paper)

Use Alkat to fit by maximum likelihood, find a posterior mode, or sample with
NUTS. It’s designed for fitting inside a research pipeline, a simulation, or
an application that needs its estimates in-process. The current public
interface is a Rust library. If you already have a log density and gradient,
you can use the inference tools directly without rewriting your model.

[Installation](#installation) · [First fit](#fit-your-first-model) · [User guide](docs/README.md) · [Roadmap](docs/development.md) · [Reproduce a fit](docs/reproduction.md)

> **Experimental.** The native CPU path supports stable Rust 1.95 or later.
> APIs on `main` may change. There’s no general GPU backend, and compiler-based
> automatic differentiation is opt-in and limited to supported models.
> The [compatibility policy](docs/releases.md#versions-and-compatibility) starts
> with the planned signed Alkat 0.2.0 source release. No supported Alkat release
> has been published yet.

## Installation

Create a project with `cargo new my-fit` and add the dependency below to
`Cargo.toml`. Alkat isn’t on crates.io yet, so Cargo pulls it from Git. You’ll
need a C compiler for the `distributions` feature used in this example.

```toml
[dependencies]
alkat = { git = "https://github.com/martonaronvarga/alkat", branch = "main", features = ["distributions"] }
```

To pin an exact source revision, replace `branch` with `rev`. Once there’s
a published release, you can pin its `tag` instead. For a local checkout,
use a `path` to its `crates/alkat` directory. Keep your application’s
`Cargo.lock` and build with
`cargo build --locked` to use the same dependency versions again.

## Fit your first model

Suppose four noisy readings measure the same thing. What can they tell us
about the true mean? We’ll assume the measurement noise has a standard
deviation of 1 and give the unknown mean a normal prior centered at 0 with
a standard deviation of 2. Alkat builds the model and draws from its
posterior with four NUTS chains.

Save this as `src/main.rs`, then run `cargo run --release`.

```rust
use alkat::{
    distributions::modeling::ModelBuilderExt,
    ensemble::Execution,
    model::assembly::ModelBuilder,
    sampling::adapt::MetricKind,
    session::{SessionBuilder, Status, Warmup, storage::Discard},
};
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut builder = ModelBuilder::new();
    let mean = builder.real("mean")?;
    builder.normal_prior("mean prior", mean, 0.0, 2.0)?;
    for (i, y) in [1.2, 0.9, 1.4, 1.1].into_iter().enumerate() {
        builder.normal_likelihood(&format!("measurement {i}"), y, mean, 1.0)?;
    }
    let model = Arc::new(builder.compile()?.into_executable());

    let session = SessionBuilder::new(
        "normal-mean-demo",
        1,
        vec![vec![-1.0], vec![0.0], vec![1.0], vec![2.0]],
    )
    .seed([17; 32])
    .warmup(Warmup::Covariance {
        iterations: 500,
        metric: MetricKind::Diagonal,
        target: 0.8.try_into()?,
        search: None,
    })
    .draws(1_000)
    .build()?;

    let fit = session.run(|_| model.target(), Execution::Sequential, &Discard)?;
    println!("NUTS status is {:?}", fit.status);
    if fit.status == Status::Success {
        let draws = fit.chains.iter().flat_map(|chain| &chain.draws);
        let sum: f64 = draws.clone().map(|draw| draw.position[0]).sum();
        println!("Posterior mean is {:.2}", sum / draws.count() as f64);
    }
    Ok(())
}
```

A representative run prints the following.

```text
NUTS status is Success
Posterior mean is 1.06
```

We can solve this little model by hand. Its posterior mean is about 1.08,
close to the sampled estimate above. For models without a known answer,
`Success` is only a starting point. Look for divergences and hits to the
tree-depth limit, then check R-hat (aim for below 1.01), bulk and tail effective
sample sizes, and Monte Carlo error for the quantities you’ll report.
The [diagnostics guide](docs/diagnostics.md) explains what to do when those
checks raise a flag.

## Where to go next

- [Fit a hierarchical logistic model](crates/alkat/examples/hierarchical_logistic.rs) with partial pooling across groups.
- [Supply your own log density and gradient](docs/getting-started.md) and use the same NUTS interface.
- [Fit a model by maximum likelihood or find a posterior mode](docs/modeling.md#maximum-likelihood-and-posterior-modes).
- [Model reaction times and choices](docs/wiener.md) with the Wiener diffusion model.

See the [user guide](docs/README.md) for sampling, diagnostics and exporting draws,
or the [installation guide](docs/installation.md) for optional features.

## Contributing and license

[Contributing guide](CONTRIBUTING.md) · [Issues](https://github.com/martonaronvarga/alkat/issues) · [Licenses](LICENSING.md)

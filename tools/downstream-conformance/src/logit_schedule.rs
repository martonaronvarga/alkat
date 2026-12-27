//! Ordered logit fit shared by conformance and the paired CPU study.
//! This dependent crate has access only to the alkat facade.
use crate::profiling::EvaluationObserver;
use alkat::{
    diagnostics::modern::{Summary, summarize},
    distributions::modeling::{bernoulli_logit_region_observations, normal},
    math::buffer::OwnedBuffer,
    model::{
        TransformedTarget,
        assembly::{Executable, ModelBuilder, NativeModel},
        tensor::Shape,
    },
    sampling::{
        NutsOptions,
        adapt::{NutsWarmup, WarmupOptions},
        nuts::NutsTermination,
    },
    target::LogDensityGradient,
};
use rand::{SeedableRng, rngs::SmallRng};
use sha2::{Digest, Sha256};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub type Target = TransformedTarget<NativeModel>;
pub const ZERO: [[f64; 2]; 3] = [[0.; 2]; 3];
pub const DRAWS: usize = 1024;
pub const WARMUP: usize = 512;
pub const REPORTS: usize = 16;
pub const SEEDS: [u64; 2] = [190010, 190110];
pub const REPEATED: [(usize, usize); 6] = [
    (160, 2),
    (193, 4),
    (248, 8),
    (319, 13),
    (384, 24),
    (448, 56),
];
pub const MIXED: [(usize, usize); 8] = [
    (144, 3),
    (176, 23),
    (224, 28),
    (288, 288),
    (328, 41),
    (368, 47),
    (432, 19),
    (464, 116),
];
pub const LIVE: [(usize, usize); 5] = [(208, 16), (252, 63), (312, 39), (380, 95), (424, 424)];
pub const PARTIAL: [(usize, usize); 6] = [
    (152, 19),
    (200, 26),
    (272, 68),
    (336, 120),
    (392, 344),
    (480, 480),
];

// Intercept, slope and posterior success probability at x = 1.
// python/logit_schedule.py evaluates and checks the independent integrals.
pub fn reference(n: usize) -> [f64; 3] {
    match n {
        128 => [-0.1693425654744327, 0.8130396970106094, 0.6526802438256727],
        257 => [-0.17721425886455053, 0.851108819453149, 0.6608159374655268],
        512 => [-0.16371043098840987, 0.8222173168426589, 0.6581492301212191],
        129 => [0.04334989158756138, -0.7719000237275928, 0.3284818091168356],
        256 => [0., -0.696302117734287, 0.3340857053476964],
        511 => [0.09716290167994025, -0.7290041544980805, 0.3477736064524925],
        160 => [-0.06530294832929558, 0.7330424911263099, 0.659352574367498],
        193 => [-0.12294639465740272, 0.6779205813073794, 0.6339736314891767],
        248 => [-0.052822780643546986, 0.6605389871852447, 0.646194759219625],
        319 => [-0.05830602585991232, 0.6766691938071469, 0.6488286706851318],
        384 => [
            -0.045093585787820314,
            0.6681727129946743,
            0.6500417539604775,
        ],
        448 => [-0.0382626391525011, 0.635396912108067, 0.6442616773230365],
        144 => [
            -0.032448309963729056,
            -0.8651829866030202,
            0.2924159755272741,
        ],
        176 => [
            -0.005160791903868211,
            -0.7398615742965448,
            0.3245353455730635,
        ],
        224 => [
            -0.03637646043945299,
            -0.45374586978248305,
            0.38129216154076845,
        ],
        288 => [0.02906830969421378, -0.6518705695157057, 0.3505931992433029],
        328 => [
            0.025720754101209022,
            -0.6794026001874683,
            0.3434627076066751,
        ],
        368 => [
            -0.025435406086431408,
            -0.6106340262305434,
            0.3473232065485658,
        ],
        432 => [0.0802800028427342, -0.565407946247521, 0.381790111924872],
        464 => [
            -7.807985645053968e-16,
            -0.6493581125322943,
            0.34407203196417246,
        ],
        152 => [0.027238657324890107, 0.5445011278637479, 0.6370374078281513],
        200 => [0.06331249074427896, 0.5489275047612995, 0.6465845340233046],
        272 => [
            -0.015472695665544338,
            0.6196573920519032,
            0.6452844157425206,
        ],
        336 => [
            -0.012595597587058164,
            0.5959821934468165,
            0.6408728487017243,
        ],
        392 => [-0.04668061399755909, 0.6445799524790501, 0.6441484060480998],
        480 => [-0.03526408679412281, 0.63591196735857, 0.6450361631005141],
        208 => [-0.020333302533527824, 0.630365826906088, 0.6462888750663484],
        252 => [-0.03332504178460284, 0.6098359415492636, 0.6388944158194992],
        312 => [-0.013741544141075401, 0.7026142922573753, 0.664419758768136],
        380 => [-0.03402570680878817, 0.7315586488010699, 0.6665419794646348],
        424 => [
            -0.029912873681624475,
            0.6343552472828532,
            0.6457993471673241,
        ],
        _ => panic!("unknown logit fixture"),
    }
}

fn datum(n: usize, i: usize) -> (f64, bool) {
    if let Some(&(_, groups)) = PARTIAL.iter().chain(&LIVE).find(|&&(rows, _)| rows == n) {
        let j = match n {
            252 | 272 => i * groups / n,
            336 => {
                17 * (if i.is_multiple_of(3) {
                    8 + i / 3
                } else {
                    i % 8
                }) % groups
            }
            _ => i % groups,
        };
        return (
            2.75 * j as f64 / (groups - 1) as f64 - 1.375,
            (97 * i + 31 * (i % 7) + 13) % 223 < 63 + 95 * j / (groups - 1),
        );
    }
    if let Some(&(_, groups)) = MIXED.iter().find(|&&(rows, _)| rows == n) {
        let j = if matches!(n, 176 | 328 | 464) {
            i * groups / n
        } else {
            i % groups
        };
        return (
            2.5 * j as f64 / (groups - 1) as f64 - 1.25,
            (73 * i + 23 * (i % 5) + 17) % 211 < 148 - 85 * j / (groups - 1),
        );
    }
    if let Some(&(_, groups)) = REPEATED.iter().find(|&&(rows, _)| rows == n) {
        let j = if n.is_multiple_of(2) {
            i % groups
        } else {
            i * groups / n
        };
        return (
            3. * j as f64 / (groups - 1) as f64 - 1.5,
            (53 * i + 17) % 101 < 25 + 50 * j / (groups - 1),
        );
    }
    if matches!(n, 129 | 256 | 511) {
        return (
            [-1.25, -0.25, 0.25, 1.25][i % 4],
            (59 * i + 29) % 101 < [71, 61, 48, 30][i % 4],
        );
    }
    (
        [-1., -0.5, 0.5, 1.][i % 4],
        (37 * i + 13) % 101 < [26, 39, 55, 67][i % 4],
    )
}

pub fn model(n: usize) -> Result<Executable> {
    let mut b = ModelBuilder::new();
    let beta = b.real_vector("beta", &["intercept", "slope"])?;
    for (name, &p) in ["level", "trend"].iter().zip(beta.expressions()) {
        let term = normal(&mut b, p, 0., 1.)?;
        b.prior(name, term)?;
    }
    let pack = b.vector_value(&beta, Shape::new([2, 1])?)?;
    let mut r = b.region();
    let x = r.data("X", Shape::new([n, 2])?)?;
    let p = r.input("beta", Shape::new([2, 1])?)?;
    let eta = r.matmul(x, p)?;
    let eta = r.reshape(eta, Shape::new([n])?)?;
    let rows =
        bernoulli_logit_region_observations(&mut r, (0..n).map(|i| datum(n, i).1).collect(), eta)?;
    let sum = r.sum(rows)?;
    let data: Vec<_> = (0..n).flat_map(|i| [1., datum(n, i).0]).collect();
    let factor = b.call_region(&[pack], r.compile(sum)?.bind(&[("X", &data)])?)?;
    b.likelihood("responses", factor)?;
    Ok(b.finish()?.bind().compile()?.select_posterior()?)
}

fn row(n: usize, i: usize, q: [f64; 2]) -> (f64, [f64; 2]) {
    let (x, y) = datum(n, i);
    let z = q[0] + x * q[1];
    let sign = if y { 1. } else { -1. };
    let score = sign / (1. + (sign * z).exp());
    (
        (sign * z).min(0.) - (-z.abs()).exp().ln_1p(),
        [score, x * score],
    )
}

pub fn check_score(n: usize, target: &Target, q: [f64; 2]) -> Result<()> {
    let mut value = -std::f64::consts::TAU.ln() - 0.5 * (q[0] * q[0] + q[1] * q[1]);
    let mut score = q.map(|v| -v);
    for i in 0..n {
        let (lp, g) = row(n, i, q);
        value += lp;
        score[0] += g[0];
        score[1] += g[1];
    }
    let mut g = [0.; 2];
    let actual = target.logp_grad(&q, &mut g)?;
    for (a, b) in [(value, actual), (score[0], g[0]), (score[1], g[1])] {
        if (a - b).abs() > 2e-11 * (1. + a.abs()) || !b.is_finite() {
            return Err("density or score disagrees with direct formula".into());
        }
    }
    Ok(())
}

pub struct Draws {
    pub calls: usize,
    pub warmup_calls: usize,
    pub warmup_divergences: usize,
    pub divergences: usize,
    pub depth_hits: usize,
    chains: [[Vec<f64>; 3]; 4],
}

pub fn sample(target: &Target, seed: u64) -> Result<Draws> {
    let observer = EvaluationObserver::<_, false>::new(target);
    let mut result = Draws {
        calls: 0,
        warmup_calls: 0,
        warmup_divergences: 0,
        divergences: 0,
        depth_hits: 0,
        chains: std::array::from_fn(|_| std::array::from_fn(|_| Vec::with_capacity(DRAWS))),
    };
    for (i, c) in result.chains.iter_mut().enumerate() {
        let mut rng = SmallRng::seed_from_u64(seed + i as u64);
        let start = observer.calls();
        let init = OwnedBuffer::from_fn(2, |j| if i & (1 << j) == 0 { -0.25 } else { 0.25 });
        let (mut chain, _) = NutsWarmup::new(
            &observer,
            init,
            NutsOptions::new(0.1, 8)?,
            WarmupOptions::new(WARMUP).with_target(0.85.try_into()?),
        )?
        .run_observed(&mut rng, |o| {
            result.warmup_divergences += usize::from(matches!(
                o.transition.termination,
                NutsTermination::Divergence(_)
            ));
        })?;
        result.warmup_calls += observer.calls() - start;
        for _ in 0..DRAWS {
            let info = chain.step(&mut rng)?;
            result.divergences +=
                usize::from(matches!(info.termination, NutsTermination::Divergence(_)));
            result.depth_hits += usize::from(matches!(info.termination, NutsTermination::MaxDepth));
            let q = chain.point().position();
            c[0].push(q[0]);
            c[1].push(q[1]);
            c[2].push(1. / (1. + (-q[0] - q[1]).exp()));
        }
    }
    result.calls = observer.calls();
    Ok(result)
}

impl Draws {
    pub fn diagnostics(&self) -> Result<[Summary; 3]> {
        let summary =
            |j: usize| summarize(&self.chains.each_ref().map(|chain| chain[j].as_slice()));
        Ok([summary(0)?, summary(1)?, summary(2)?])
    }

    pub fn accepted(&self, n: usize, metrics: &[Summary; 3]) -> bool {
        self.divergences == 0
            && self.depth_hits == 0
            && metrics
                .iter()
                .zip(reference(n))
                .zip([0.01, 0.01, 0.0025])
                .all(|((s, truth), limit)| {
                    s.rhat < 1.01
                        && s.bulk_ess >= 400.
                        && s.tail_ess >= 400.
                        && s.mcse_mean <= limit
                        && (s.mean - truth).abs() <= 5. * s.mcse_mean
                })
    }

    pub fn digest(&self) -> String {
        let mut hash = Sha256::new();
        for v in self.chains.iter().flatten().flatten() {
            hash.update(v.to_le_bytes());
        }
        format!("{:x}", hash.finalize())
    }

    // Consume this exact fitted graph. Retain the report for four evenly
    // spaced draws from each chain and verify every original row separately.
    pub fn report(&self, n: usize, target: Target) -> Result<Vec<f64>> {
        let output = target
            .into_model()
            .batch_likelihood_for_factor("responses")?;
        if output.units().len() != n
            || !output
                .units()
                .iter()
                .enumerate()
                .all(|(i, u)| u.factor == "responses" && u.row == i)
        {
            return Err("pointwise unit mismatch".into());
        }
        let mut rows = vec![0.; n * REPORTS];
        for (i, chunk) in rows.chunks_exact_mut(n).enumerate() {
            output.evaluate(&self.report_point(i), chunk)?;
        }
        Ok(rows)
    }

    fn report_point(&self, i: usize) -> [f64; 2] {
        let chain = &self.chains[i % 4];
        let k = (i / 4 + 1) * DRAWS / (REPORTS / 4) - 1;
        [chain[0][k], chain[1][k]]
    }

    pub fn check_report(&self, n: usize, rows: &[f64]) -> Result<String> {
        if rows.len() != n * REPORTS {
            return Err("incomplete pointwise report".into());
        }
        let mut hash = Sha256::new();
        for (i, chunk) in rows.chunks_exact(n).enumerate() {
            let q = self.report_point(i);
            for (j, &v) in chunk.iter().enumerate() {
                if !v.is_finite() || (v - row(n, j, q).0).abs() > 1e-12 {
                    return Err("incorrect pointwise log likelihood".into());
                }
                hash.update(v.to_le_bytes());
            }
        }
        Ok(format!("{:x}", hash.finalize()))
    }
}

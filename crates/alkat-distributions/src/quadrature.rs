//! Shared deterministic quadrature rules.
use std::f64::consts::PI;

/// Gauss‑Legendre nodes and weights on `[0,1]` (scaled from `[-1,1]`).
/// n: number of points.
pub(crate) fn gauss_legendre_01(n: usize) -> (Vec<f64>, Vec<f64>) {
    // Legendre nodes/weights on [-1,1] using symmetric Newton method
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    let m = n.div_ceil(2);
    for i in 1..=m {
        // Initial guess
        let mut x = (PI * (i as f64 - 0.25) / (n as f64 + 0.5)).cos();
        let mut dp = 0.0;
        // Iterate to find root
        for _ in 0..20 {
            let (p1, p2) = legendre_poly(n as u32, x);
            dp = (n as f64) * (x * p1 - p2) / (x * x - 1.0);
            x -= p1 / dp;
            if x.abs() < 1e-15 {
                break;
            }
        }
        // Scale to [0,1]
        let t = 0.5 * (x + 1.0);
        let w = 1.0 / ((1.0 - x * x) * dp * dp);
        nodes[i - 1] = t;
        weights[i - 1] = w;
        nodes[n - i] = 1.0 - t;
        weights[n - i] = w;
    }
    (nodes, weights)
}

/// Evaluate Legendre polynomial of degree n at x.
fn legendre_poly(n: u32, x: f64) -> (f64, f64) {
    if n == 0 {
        return (1.0, 0.0);
    }
    if n == 1 {
        return (x, 1.0);
    }
    let mut p0 = 1.0;
    let mut p1 = x;
    let mut p = 0.0;
    for k in 1..n {
        let p2 = ((2 * k + 1) as f64 * x * p1 - k as f64 * p0) / (k + 1) as f64;
        p0 = p1;
        p1 = p2;
        p = p2;
    }
    // Return P_n(x) and P_{n-1}(x)
    (p, p0)
}

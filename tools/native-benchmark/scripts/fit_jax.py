"""One CPU, binary64. Fit a likelihood or integrate the balanced puzzles bank."""
import json
from pathlib import Path
import sys
import time


def regression(data, start):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from scipy.optimize import minimize

    family = data["family"]
    x = jnp.asarray(data["X"], dtype=jnp.float64)
    y = jnp.asarray(data["response"] if family == 1 else data["count"], dtype=jnp.float64)
    q = np.array(start["beta"] + start["log_sigma"])

    def loss(q, x, y):
        eta = x @ q[:x.shape[1]]
        if family == 1:
            return -jax.scipy.stats.norm.logpdf(y, eta, jnp.exp(q[-1])).sum()
        if family == 2:
            return jax.nn.softplus(jnp.where(y == 1, -eta, eta)).sum()
        return (jnp.exp(eta) - y * eta + jax.scipy.special.gammaln(1 + y)).sum()

    t = time.perf_counter()
    score = jax.jit(jax.value_and_grad(loss)).lower(q, x, y).compile()
    compilation = time.perf_counter() - t

    def objective(point):
        value, gradient = jax.block_until_ready(score(point, x, y))
        return float(value), np.asarray(gradient)

    t = time.perf_counter()
    fit = minimize(objective, q, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=100, maxfun=1000, ftol=0., gtol=len(y)*1e-7))
    return dict(estimate_free=fit.x.tolist(), success=bool(fit.success), termination=fit.message,
                final_gradient=(-fit.jac).tolist(), final_value=-float(fit.fun),
                seconds=time.perf_counter()-t, compile_seconds=compilation)


def balanced(y, h, x, w, log_t, dt):
    """Factor out the common scale with a Gamma integral. See puzzles.stan."""
    import jax.numpy as jnp
    from jax.scipy.special import gammaln

    n = y.shape[0]
    z = (y - y.mean()) @ h
    ss = jnp.square(z).sum()
    common = n * jnp.square(z.mean(axis=0)) / ss
    residual = jnp.square(z - z.mean(axis=0)).sum(axis=0) / ss
    nu = (4 * n - 1) / 2
    t = jnp.exp(log_t)

    def mix(i, random, fixed):
        u = 1 + (4 if i == 0 else 2) / x**2 if random else jnp.ones(1)
        v = (n if i == 3 else 2*n) * 0.25 / x**2 if fixed else jnp.zeros(1)
        total = u[:, None] + v if i else jnp.ones((len(u), 1))
        mass = jnp.outer(w if random else jnp.ones(1), w if fixed else jnp.ones(1))
        mass *= u[:, None]**(-(n-1)/2) / jnp.sqrt(total)
        s = residual[i] / u[:, None] + common[i] / total
        return jnp.exp(-jnp.outer(t, s.ravel())) @ mass.ravel()

    weights = dt * jnp.exp(nu * log_t - gammaln(nu)) * mix(0, True, False)
    ab0, ab1 = (mix(3, False, fixed) for fixed in (False, True))
    models = []
    for slopes in (False, True):
        a0, a1 = (mix(1, slopes, fixed) for fixed in (False, True))
        b0, b1 = (mix(2, slopes, fixed) for fixed in (False, True))
        models.extend([a0*b0*ab0, a1*b0*ab0, a0*b1*ab0, a1*b1*ab0, a1*b1*ab1])
    return jnp.log(jnp.stack(models) @ weights)


def puzzles(data):
    import jax
    import jax.numpy as jnp

    args = tuple(jnp.array(data[k], dtype=jnp.float64) for k in ("y", "H", "x", "w", "log_t", "dt"))
    jax.block_until_ready(args)
    start = time.perf_counter()
    compiled = jax.jit(balanced).lower(*args).compile()
    compilation = time.perf_counter() - start
    start = time.perf_counter()
    log_bf = jax.block_until_ready(compiled(*args))
    return dict(log_bf=log_bf.tolist(), seconds=time.perf_counter()-start, compile_seconds=compilation)


if __name__ == "__main__":
    import jax
    jax.config.update("jax_enable_compilation_cache", False)
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        raise RuntimeError("CPU float64 required")
    inputs = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    result = puzzles(*inputs) if len(inputs) == 1 else regression(*inputs)
    print(json.dumps(result, allow_nan=False))

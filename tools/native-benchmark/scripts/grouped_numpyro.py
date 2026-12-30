"""Fresh CPU worker. Keep the NumPyro NUTS state across precision checks."""
import json
import sys
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import NUTS
from numpyro.infer.util import log_density

CHAINS, WARMUP, DEPTH = 4, 512, 8


def make_model(data, integrated):
    x, y = np.array(data['x']), np.array(data['y'])
    group = np.array(data['group']) - 1
    sigma, size = data['sigma'], data['G']
    if not integrated:
        x, y, group = map(jnp.asarray, (x, y, group))

        def full():
            beta = numpyro.sample('beta', dist.Normal(0., 1.))
            u = numpyro.sample('u', dist.Normal(0., 1.).expand([size]).to_event(1))
            numpyro.sample('y', dist.Normal(beta*x + u[group], sigma), obs=y)
        return full

    # As in Stan, precompute the two eigenspaces of each intercept block.
    n = np.bincount(group, minlength=size)
    mx, my = (np.bincount(group, weights=t)/n for t in (x, y))
    dx, dy = x - mx[group], y - my[group]
    v = sigma**2
    w = n/(n+v)
    xx = dx@dx/v + w@(mx*mx)
    xy = dx@dy/v + w@(mx*my)
    yy = dy@dy/v + w@(my*my)
    norm = -0.5*(len(y)*np.log(2*np.pi*v) + np.log1p(n/v).sum())

    def marginal():
        beta = numpyro.sample('beta', dist.Normal(0., 1.))
        numpyro.factor('responses', norm - 0.5*(yy - 2*beta*xy + beta**2*xx))
    return marginal


def fit(mode, seed):
    if mode not in ('full', 'integrated') or not jax.config.x64_enabled or jax.default_backend() != 'cpu':
        raise ValueError('expected full or integrated CPU f64')
    data = json.loads(Path('data.json').read_text())
    reduced = mode == 'integrated'
    model = make_model(data, reduced)
    dim = 1 if reduced else data['G'] + 1

    def params(q):
        return {'beta': q[0]} if reduced else {'beta': q[0], 'u': q[1:]}

    def logp(q):
        return log_density(model, (), {}, params(q))[0]

    kernel = NUTS(model, step_size=0.1, dense_mass=False, target_accept_prob=0.8,
                  max_tree_depth=DEPTH, find_heuristic_step_size=False)

    def initialize(key, q):
        return kernel.init(key, WARMUP, init_params=params(q))

    def step(state, _):
        s = kernel.sample(state, (), {})
        q = jnp.atleast_1d(s.z['beta'])
        if not reduced:
            q = jnp.concatenate((q, s.z['u']))
        # NumPyro reports proposals. 127 is the largest possible count
        # before the eighth doubling, including partial last subtrees.
        stats = jnp.array([s.num_steps, s.diverging, s.num_steps >= 2**(DEPTH-1)])
        return s, jnp.concatenate((q, stats))

    # One compiled block for both phases. Synchronize before timing a boundary.
    first = jnp.arange(dim, dtype=jnp.float64)/32.
    keys = jax.random.split(jax.random.PRNGKey(seed), CHAINS)
    start = perf_counter()
    probe = jax.jit(jax.value_and_grad(logp)).lower(first).compile()
    init = jax.jit(initialize).lower(keys[0], first).compile()
    advance = jax.jit(lambda state: jax.lax.scan(step, state, None, length=WARMUP))
    block = advance.lower(init.out_info).compile()
    jit_s = perf_counter() - start
    probes = []
    for base in (-0.25, 0.5):
        lp, grad = probe(first + base)
        probes.append([float(lp), *grad.tolist()])
    start = perf_counter()
    states, work = [], np.zeros(3)
    for c, key in enumerate(keys):
        state = init(key, jnp.full((dim,), 0.1*(c-1.5)))
        state, rows = jax.block_until_ready(block(state))
        states.append(state)
        work += np.asarray(rows)[:, -3:].sum(axis=0)
    print(json.dumps(dict(probes=probes, warmup=CHAINS*WARMUP, warmup_s=perf_counter()-start,
                          jit_s=jit_s, warmup_steps=int(work[0]), warmup_divergences=int(work[1]),
                          warmup_saturations=int(work[2]), numpyro=numpyro.__version__,
                          jax=jax.__version__), allow_nan=False), flush=True)
    previous = 0
    for line in sys.stdin:
        end = int(line)
        if not previous < end <= 8192 or (end-previous) % WARMUP:
            raise ValueError('bad checkpoint')
        with Path(f'segment-{end}.bin').open('xb') as out:
            for c, state in enumerate(states):
                for _ in range(previous, end, WARMUP):
                    state, rows = jax.block_until_ready(block(state))
                    np.asarray(rows, dtype='<f8').tofile(out)
                states[c] = state
        previous = end
        print(json.dumps(dict(step_sizes=[float(s.adapt_state.step_size) for s in states]),
                         allow_nan=False), flush=True)


if __name__ == '__main__':
    fit(sys.argv[1], int(sys.argv[2]))

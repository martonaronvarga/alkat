"""Independent Gaussian integration for the sampled-scale grouped benchmark."""
import hashlib
import math

# Unequal group sizes, interleaved rows, correlated columns and group offsets.
CASES = {'one': (192, 8, 1), 'four': (512, 16, 4), 'eight': (960, 24, 8)}
SEEDS = (501, 502, 503)
# One factor at a time around the eight-column, 24-group center.
AXES = {'base': (960, 24, 8), 'p1': (960, 24, 1), 'p4': (960, 24, 4), 'p16': (960, 24, 16),
        'g8': (960, 8, 8), 'g32': (960, 32, 8), 'n480': (480, 24, 8), 'n1920': (1920, 24, 8)}
# The first bank exposed the tail stopping issue. Evaluate the revised
# rule on both that bank and a disjoint confirmation bank.
DEVELOPMENT = (521, 522, 523)
CONFIRMATION = (541, 542, 543)
AXIS_SEEDS = DEVELOPMENT + CONFIRMATION
# Independent width comparison after the first matched experiment.
BOUNDS = {**{k: AXES[k] for k in ('p1', 'p4', 'base')}, 'p12': (960, 24, 12), 'p16': AXES['p16']}
BOUND_SEEDS = tuple(range(561, 567))
MATCHED = AXES | BOUNDS
ORDERS = (24, 40)


def design(case):
    return MATCHED[case] if case in MATCHED else CASES[case]


def indices(n, g):
    size = n // g
    counts = [size + (2*(j % 4)-3)*(size//8) for j in range(g)]
    for rep in range(max(counts)):
        for i in range(g):
            j = (5*i+1) % g
            if rep < counts[j]:
                yield j, rep


def fixture(case, seed):
    n, g, p = design(case)
    x, y, groups = [], [], []
    paired = case in MATCHED and seed in CONFIRMATION + BOUND_SEEDS
    # In confirmation, share raw observations across widths, nest rows
    # by within-group occurrence and keep the same predictors and noise
    # when only the group assignment and true intercepts change.
    keys = indices(n, 24 if paired else g)
    for (j, _), (group, rep) in zip(indices(n, g), keys, strict=True):
        key = (f'grouped-axes/1/{seed}/{group}/{rep}' if paired else
               f'grouped-width/1/{case}/{seed}/{len(x)}')
        bits = hashlib.sha256(key.encode()).digest()
        row = [(b-127.5)/128 for b in bits[:p]]
        for a in range(1, p):
            row[a] += row[0]/4 + (group % 3-1)/8
        mean = row[0]/4 if paired else sum(v*(-1)**a / (4 if a < 2 else 8) for a, v in enumerate(row))
        intercept = (2*((7*j) % g)+1-g) / (1 << (g-1).bit_length())
        x.append(row)
        groups.append(j+1)
        y.append(intercept + mean + (sum(bits[-12:])-1530)/256)
    assert len(x) == n and groups[0] == 2
    return dict(N=n, G=g, P=p, group=groups, x=x, y=y)


def probe(data, integrated, q):
    """Row-wise rank-one inverse, including both half-normal constants and log charts."""
    n, g, p = data['N'], data['G'], data['P']
    ls, lt = q[-2:]
    v, t = math.exp(2*ls), math.exp(2*lt)
    b = q[:p]
    u = q[p:-2]
    if len(u) != (0 if integrated else g):
        raise ValueError('wrong grouped chart')
    value = (ls + lt + 2*math.log(2) - n*ls - len(u)*lt
             - 0.5*((n+len(q))*math.log(2*math.pi)+sum(z*z for z in b)+v+t))
    grad = [-z for z in b]+[-z/t for z in u]+[1-v-n, 1-t-len(u)]
    for j in range(g):
        rows = [(x, y-sum(z*a for z, a in zip(x, b, strict=True)))
                for x, y, group in zip(data['x'], data['y'], data['group'], strict=True) if group == j+1]
        m = len(rows)
        if integrated:
            w = t/(v+m*t)
            shift = w*sum(r for _, r in rows)
            value -= 0.5*math.log1p(m*t/v)
            grad[-2] += m*w
            grad[-1] += shift*shift/t-m*w
        else:
            shift = u[j]
            value -= 0.5*shift*shift/t
            grad[-1] += shift*shift/t
        for x, r in rows:
            z = (r-shift)/v
            value -= 0.5*z*(r if integrated else r-shift)
            grad[-2] += v*z*z
            if not integrated:
                grad[p+j] += z
            for i, a in enumerate(x):
                grad[i] += a*z
    return [value, *grad]


def posterior(data, order):
    """Integrate all coefficients and intercepts, then both positive scales."""
    import numpy as np
    from scipy.optimize import brentq
    from scipy.special import ndtr, logsumexp

    nodes, weights = np.polynomial.legendre.leggauss(order)

    def positive_grid(knots):
        pieces = [(a+(nodes+1)*(b-a)/2, weights*((b-a)/2)) for a, b in zip(knots, knots[1:])]
        # Rational final interval covers the entire half-line.
        pieces.append((knots[-1]+(1+nodes)/(1-nodes), 2*weights/(1-nodes)**2))
        return (np.concatenate(v) for v in zip(*pieces))

    sx, sw = positive_grid([0, .5, .8, 1, 1.25, 2])
    tx, tw = positive_grid([0, .25, .5, .75, 1, 1.5, 3])
    sigma, tau = np.repeat(sx, len(tx)), np.tile(tx, len(sx))
    v, t = sigma**2, tau**2
    n, p, g = data['N'], data['P'], data['G']
    a = np.column_stack((data['x'], data['y']))
    groups = np.asarray(data['group'])-1
    counts = np.bincount(groups, minlength=g)
    sums = np.zeros((g, p+1))
    np.add.at(sums, groups, a)
    # A'V^-1 A uses raw group sums, independent of both QR implementations.
    # Integrate beta against its proper standard normal prior by completing
    # the square. No plug-in scale values or fitted draws enter this reference.
    w = t[:, None]/(v[:, None]+counts*t[:, None])
    outer = sums[:, :, None]*sums[:, None, :]
    gram = (a.T@a - (w@outer.reshape(g, -1)).reshape(-1, p+1, p+1))/v[:, None, None]
    precision = gram[:, :p, :p] + np.eye(p)
    root = np.linalg.cholesky(precision)
    rhs = gram[:, :p, p]
    solve = np.linalg.solve(root, rhs[:, :, None])[:, :, 0]
    means = np.linalg.solve(root.transpose(0, 2, 1), solve[:, :, None])[:, :, 0]
    logdet = n*np.log(v) + np.log1p(counts*t[:, None]/v[:, None]).sum(axis=1)
    logdet += 2*np.log(np.diagonal(root, axis1=1, axis2=2)).sum(axis=1)
    logmass = (np.log(np.outer(sw, tw).ravel()) - 0.5*(v+t+logdet+gram[:, p, p]
               - np.sum(solve*solve, axis=1)))
    mass = np.exp(logmass-logsumexp(logmass))

    def variance(x):
        z = np.linalg.solve(root, x[:, None])[:, :, 0]
        return (z*z).sum(axis=1)

    u = w[:, 1]*(sums[1, p]-means@sums[1, :p])
    second = u*u + v*w[:, 1] + w[:, 1]**2*variance(sums[1, :p])
    named = mass@np.column_stack((means, u, second, u+means@a[0, :p], sigma, tau))
    sd = np.sqrt(variance(np.eye(p)[0]))
    tail = mass@ndtr((means[:, 0]-.25)/sd)
    q95 = brentq(lambda z: mass@ndtr((z-means[:, 0])/sd)-.95, -16., 16.)
    return [*named.tolist(), float(tail), q95]


def reference(case, seed):
    data = fixture(case, seed)
    a, b = [posterior(data, n) for n in ORDERS]
    delta = max(abs(x-y) for x, y in zip(a, b, strict=True))
    if not all(map(math.isfinite, a+b)) or delta > 1e-8:
        raise ValueError(f'unresolved scale quadrature {case} {seed} {delta}')
    return dict(oracle=b, max_change=delta)


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--axes', action='store_true')
    modes.add_argument('--bounds', action='store_true')
    args = parser.parse_args()
    cases, seeds = (AXES, AXIS_SEEDS) if args.axes else (CASES, SEEDS)
    if args.bounds:
        cases, seeds = BOUNDS, BOUND_SEEDS
    print(json.dumps({f'{case}-{s}': reference(case, s) for case in cases for s in seeds},
                     indent=2, allow_nan=False))

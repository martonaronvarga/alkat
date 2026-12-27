"""Independent posterior quadrature for the ordered Bernoulli CPU study."""
from math import exp, fsum, log1p

REPEATED = {160: 2, 193: 4, 248: 8, 319: 13, 384: 24, 448: 56}
MIXED = {144: 3, 176: 23, 224: 28, 288: 288, 328: 41, 368: 47, 432: 19, 464: 116}
LIVE = {208: 16, 252: 63, 312: 39, 380: 95, 424: 424}
PARTIAL = {152: 19, 200: 26, 272: 68, 336: 120, 392: 344, 480: 480}


def means(n, steps=256, radius=4):
    # Collapse only the independent oracle by covariate and outcome.
    if n in PARTIAL or n in LIVE:
        groups = (PARTIAL if n in PARTIAL else LIVE)[n]
        xs = [2.75*j/(groups-1) - 1.375 for j in range(groups)]
        rates = [63 + 95*j//(groups-1) for j in range(groups)]
    elif n in MIXED:
        groups = MIXED[n]
        xs = [2.5*j/(groups-1) - 1.25 for j in range(groups)]
        rates = [148 - 85*j//(groups-1) for j in range(groups)]
    elif n in REPEATED:
        groups = REPEATED[n]
        xs = [3*j/(groups-1) - 1.5 for j in range(groups)]
        rates = [25 + 50*j//(groups-1) for j in range(groups)]
        step, phase = 53, 17
    elif n in (129, 256, 511):
        xs = (-1.25, -0.25, 0.25, 1.25)
        rates = (71, 61, 48, 30)
        step, phase = 59, 29
    elif n in (128, 257, 512):
        xs = (-1., -0.5, 0.5, 1.)
        rates = (26, 39, 55, 67)
        step, phase = 37, 13
    else:
        raise ValueError("unregistered fixture")
    counts = [[0, 0] for _ in xs]
    for i in range(n):
        if n in PARTIAL or n in LIVE:
            if n == 336:
                # Interleave eight common predictors with 112 singletons.
                j = 17 * (8 + i//3 if i % 3 == 0 else i % 8) % groups
            else:
                j = i * groups // n if n in (252, 272) else i % groups
            y = (97*i + 31*(i % 7) + 13) % 223 < rates[j]
        elif n in MIXED:
            j = i * groups // n if n in (176, 328, 464) else i % groups
            y = (73*i + 23*(i % 5) + 17) % 211 < rates[j]
        else:
            j = i * len(xs) // n if n in REPEATED and n % 2 else i % len(xs)
            y = (step * i + phase) % 101 < rates[j]
        counts[j][y] += 1
    grid = [(i + 0.5) * (2 * radius / steps) - radius for i in range(steps)]
    terms = []
    for a in grid:
        for b in grid:
            logp = -0.5 * (a*a + b*b)
            for x, (no, yes) in zip(xs, counts):
                z = a + b*x
                logp -= no * log1p(exp(z)) + yes * log1p(exp(-z))
            terms.append((logp, a, b, 1 / (1 + exp(-a-b))))
    mode = max(row[0] for row in terms)
    weights = [exp(row[0]-mode) for row in terms]
    total = fsum(weights)
    return [fsum(w * row[j] for w, row in zip(weights, terms)) / total for j in (1, 2, 3)]


def reference(n):
    if n in MIXED or n in PARTIAL or n in LIVE:
        fine = means(n, 128, 2.75)
        expanded = means(n, 192, 3.25)
    else:
        fine = means(n)
        expanded = means(n, 384, 5)
    if any(abs(a-b) > 1e-10 for a, b in zip(fine, expanded)):
        raise ValueError("unresolved quadrature")
    return fine


if __name__ == "__main__":
    import json
    import sys
    sizes = [int(arg) for arg in sys.argv[1:]] or (128, 257, 512, 129, 256, 511, *REPEATED, *MIXED, *PARTIAL, *LIVE)
    print(json.dumps({n: reference(n) for n in sizes}))

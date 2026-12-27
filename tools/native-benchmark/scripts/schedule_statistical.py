"""Independent checks for the statistical corpus. No timing or policy fitting."""
import hashlib
import math
import struct

from schedule_corpus import canonical, require

POINTS = [[0., 0.], [0.125, -0.75], [-0.5, 0.375]]
MASKS = ("complete", "periodic", "block")
ROUTES = ("authored", "rows", "affine", "narrow")


def observations(req):
    """Regenerate retained data in original order, including skipped source indices."""
    n = req["rows"]
    offset = {"complete": lambda i: 0, "periodic": lambda i: i//3,
              "block": lambda i: int(i >= n//2)*(n//3)}[req["mask"]]
    result = []
    digest = hashlib.sha256()
    for i in range(n):
        pos = i + offset(i)
        bits = (req["seed"] + pos*0x9E3779B97F4A7C15) % 2**64
        x = ((bits >> 32) % 17)/8 - 1
        e = ((bits ^ (bits >> 27)) % 257)/256 - 0.5
        y = 0.25 + 0.5*x + e if req["law"] == "gaussian" else float(e < x/8)
        result.append((x, y))
        digest.update(struct.pack("<Qdd", pos, x, y))
    return result, digest.hexdigest()


def reference(req, data, q):
    a, b = q
    values, scores = [], []
    for x, y in data:
        z = a + b*x
        if req["law"] == "gaussian":
            values.append(-0.5*(math.log(math.tau)+(y-z)**2))
            scores.append(y-z)
        else:
            values.append(y*z - max(0., z) - math.log1p(math.exp(-abs(z))))
            scores.append(y - 1/(1+math.exp(-z)))
    lp = math.fsum(values)
    da = math.fsum(scores)
    db = math.fsum(x*s for (x, _), s in zip(data, scores, strict=True))
    if req["fit"]:
        coupled = req.get("coupled", False)
        require(not coupled or req["law"] == "gaussian", "unsupported coupled priors")
        residual = b-a if coupled else b
        lp -= math.log(math.tau) + (a*a+residual*residual)/2
        da += (residual if coupled else 0.)-a
        db -= residual
    return lp, [da, db], values


def close(x, y):
    return type(x) in (float, int) and math.isfinite(x) and abs(x-y) <= 2e-10*(1+abs(y))


def regression(req, result, joint):
    data, binding = observations(req)
    require(result["binding"] == binding, "retained data changed")
    logit, n, fit = req["law"] == "logit", req["rows"], req["fit"]
    # The corpus runner caps all inputs at 4096. Its explicit joint
    # logit strategies support this entire range above the lower bound.
    require(1 <= n <= 4096, "invalid regression extent")
    admitted = 128 <= n <= (4096 if joint and logit else 512)
    names = ROUTES if joint and logit else ROUTES[:2]
    kernels = (None, "bernoulli-logit.rows" if logit else "normal.rows",
               "bernoulli-logit.affine-tiles.v1", "bernoulli-logit.narrow-tiles.v1")
    vectors = {}
    rejected = {}
    for j, (name, route) in enumerate(zip(names, result["routes"], strict=True)):
        if j and not admitted:
            require(route == dict(name=name, rejected="Shape"), "missing shape rejection")
            rejected[name] = "Shape"
            continue
        require("rejected" not in route and route["name"] == name and route["kernel"] == kernels[j]
                and route["fallbacks"] == 0, "wrong or failed registered route")
        require(route["accepted"] >= len(POINTS)+int(fit) if j else route["accepted"] == 0,
                "registration never served score")
        require(len(route["checks"]) == len(POINTS)+fit, "missing score or fit")
        for i, check in enumerate(route["checks"]):
            q = check["q"]
            require(len(q) == 2 and all(abs(x) < 10 for x in q), "invalid parameters")
            if i < len(POINTS):
                require(q == POINTS[i], "changed score bank")
            lp, gradient, values = reference(req, data, q)
            require(close(check["lp"], lp) and all(close(a, b) for a, b in
                    zip(check["gradient"], gradient, strict=True)), "score mismatch")
            if i == len(POINTS):
                require(max(map(abs, gradient)) <= 1.01e-5, "unconverged posterior mode")
        require(all(close(a, b) for a, b in zip(route["report"], values if fit else [], strict=True)),
                "wrong named likelihood report")
        authored = result["routes"][0]
        if logit:
            require(all(canonical(route[k]) == canonical(authored[k]) for k in ("checks", "report")),
                    "ordered logit changed")
        elif fit:
            require(all(abs(a-b) <= 1e-6 for a, b in zip(q, authored["checks"][-1]["q"], strict=True)),
                    "Gaussian modes disagree")
        # Two real coefficients, no offset, one likelihood. Two Normal
        # priors add retained nodes. Tiles use three bounded row buffers.
        expected = 0 if not j else (168*(1+fit) + (24 if j == 1 else 24*min(n, 256)))
        # Coupling the slope location to the intercept removes a scalar
        # constant and its adjoint from the retained assembly workspace.
        if j and req.get("coupled"):
            expected -= 16
        require(route["workspace"] == expected, "wrong incremental sampling workspace")
        # Law inputs have their own schema. No seeds, scores, fit results,
        # diagnostics or hardware labels become schedule features.
        vectors[name] = [n, 2, int(logit), int(fit), *[int(req["mask"] == k) for k in MASKS],
                         len(set(x for x, _ in data)), *[int(k == name) for k in ROUTES], expected]
    return dict(binding=binding, vectors=vectors, rejected=rejected)


def random_intercept(req, result):
    groups, n = req["groups"], req["rows"]
    active = req["active"]
    mu = -0.25
    effects = [(i+1)/64-0.25 for i in range(groups)]
    eta = [mu+effects[(i//3+req["seed"]) % groups] for i in range(n)]
    value = -0.5*math.fsum(x*x for x in eta+effects)
    tangent = -(active[0]+active[1])*math.fsum(eta) - active[1]*math.fsum(effects)
    require(result == dict(value=value, tangent=tangent), "incorrect masked JVP")


def validate(req, row, binary, joint):
    require(canonical(row["request"]) == canonical(req) and row["binary"] == binary
            and row["joint"] is joint and row["timed"] is False and row["schema"] == 1,
            "changed statistical request")
    if req["family"] == "random_intercept":
        random_intercept(req, row["result"])
        return None
    return regression(req, row["result"], joint)

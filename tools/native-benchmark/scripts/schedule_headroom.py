"""L8.20b. Paired, in-scope opportunity estimates for single row reductions.

Fit a small rule table on new development shapes. Freeze its decisions and
the cheap comparator before opening validation measurements. Use stable
recipe keys throughout, since trial order may change on the reverse pass.
"""
from collections import defaultdict
import json
import math
from pathlib import Path
import random

import schedule_learning as sl
import schedule_physical as physical
import schedule_portfolio as sp
from schedule_corpus import canonical, require, runtime
from schedule_policy import installed, validate
from schedule_storage import check_portfolio
from schedule_study import save, sha

CALLS, CAPS = sp.CALLS, sp.CAPS
RULES = ("direct", "incumbent", "tanh", "tile64", "narrow", "panel4", "packed4",
         "dots1", "dots8", "minimum")
SCOPES = ("compact", "full")
GAIN = 0.05


def design():
    rng = random.Random(20201221)
    templates = [("design", k) for k in range(18, 24)] + [("gather", k) for k in (18, 19)]

    def partition(shapes):
        rows = []
        for n, p in shapes:
            rng.shuffle(templates)
            rows.extend(dict(family=f, variant=k, rows=n, parameters=p,
                             seed=rng.getrandbits(63), round=0) for f, k in templates)
        return rows

    return dict(schema=1, calls=list(CALLS), extra_bytes=CAPS, scopes=list(SCOPES),
                rules=list(RULES), margin=GAIN, minimum_wins=6,
                development=partition([(523, 4), (4111, 10), (32779, 9)]),
                validation=partition([(127, 2), (641, 7), (8319, 9), (16411, 17), (65129, 4)]))


def rules(compact):
    return [r for r in RULES if not compact or r != "incumbent"]


def cell(graph, cap, compact):
    # No seed, shape ID, outcome or validation statistic enters the lookup.
    return dict(cap=cap, compact=compact, source=graph["source"], tanh=graph["tanh"],
                square=graph["square"], delayed=graph["square_sum"])


def choices(recipes, direct, switch, compact):
    require(recipes and all(r["placement"] == "rows" for r in recipes[int(not compact):])
            and (compact or recipes[0] == dict(placement="materialized")), "wrong scope")
    fixed = next(i for i, r in enumerate(recipes) if r.get("kernel") == "fixed")
    by_kernel = {r.get("kernel"): i for i, r in enumerate(recipes)}
    result = {k: by_kernel.get(k, direct) for k in rules(compact)}
    result.update(direct=direct, minimum=fixed, tanh=0 if switch and not compact else direct)
    if not compact:
        result["incumbent"] = 0
    return result


def read_case(g, stock, d, scope, table):
    """Independently replay every rule and keep the admitted candidates only."""
    compact, timed = scope == "compact", g["timed"]
    items = d["legal"][int(compact):]
    trials = [g["trials"][x["index"]] for x in items]
    recipes = [t["recipe"] for t in trials]
    keys = [canonical(r) for r in recipes]
    direct = [x["index"] for x in items].index(d["index"])
    graph = g["physical"]
    switch = graph["tanh"] and 2*d["work"]["replayed"] > graph["shape"][0]
    expected = choices(recipes, direct, switch, compact)
    cap = d["extra_limit"]
    bucket = canonical(cell(graph, cap, compact))
    costs = d["scopes"][scope]
    require(costs["first"] == (compact == d["fixed"]["first"])
            and set(costs["rules"]) == set(expected)
            and len(costs["install_ns"]) == len(keys), "invalid planning controls")

    def duration(x):
        require((type(x) is int and x > 0) if timed else x is None, "invalid planning time")
        return x

    discovery = duration(costs["discovery_ns"])
    features = duration(costs["feature_ns"])
    cold = list(map(duration, costs["install_ns"]))
    for rule, selected in costs["rules"].items():
        require(selected["position"] == expected[rule], "rule escaped eligible choices")
        duration(selected["ns"])
    expected_table = table[bucket] if table else []
    for rule, selected in zip(expected_table, costs["fitted"], strict=True):
        require(rule in expected and selected["rule"] == rule
                and selected["position"] == expected[rule], "table replay changed")
        duration(selected["ns"])

    case = dict(bucket=bucket, keys=keys, positions=expected, trials=trials, req=g["request"],
                scope=scope, cap=cap, baseline=d["baseline_bytes"], items=items)
    if not timed:
        return case
    bind = g["binding_ns"]
    require(bind > 0 and stock["binding_ns"] > 0, "missing binding costs")
    # Forecast a fresh install for each selector. The native incumbent
    # already has a workspace constructor and needs no portfolio discovery.
    setup = [bind + discovery + ns for ns in cold]
    native = bind + trials[0]["preparation_ns"] if not compact else None
    if not compact:
        setup[0] = native
    controls = {}
    for rule, selected in costs["rules"].items():
        i = selected["position"]
        extra = (features if rule == "tanh" else 0) + selected["ns"]
        if rule == "incumbent":
            controls[rule] = (i, native)
        else:
            controls[rule] = (i, bind + discovery + cold[i] + extra)
    # The existing all-or-none helper bypasses portfolio planning.
    legacy = d["fixed"]
    controls["legacy"] = ([x["index"] for x in items].index(legacy["index"]), bind + legacy["setup_ns"])
    fitted = {}
    for calls, selected in zip(CALLS, costs["fitted"]):
        i = selected["position"]
        fitted[calls] = (i, bind + discovery + features + selected["ns"] + cold[i])
    # Trial spent_ns already includes the pool's preparation. Replace it
    # by the individual cold install. Count *all* short calibration attempts.
    debt = bind + discovery + sum(ns + t["spent_ns"] - t["preparation_ns"]
                                  for ns, t in zip(cold, trials, strict=True))
    retries = sum(len(t["calibration"])-1 for t in trials)
    case.update(setup=setup, controls=controls, fitted=fitted, debt=debt, retries=retries,
                reference=g["trials"][0], bind=bind, stock=stock, discovery=discovery, features=features)
    return case


def price(case, name, calls):
    i, setup = case["fitted"][calls] if name == "table" else case["controls"][name]
    return installed(case["trials"][i], calls, setup)


def fit(cases, timed):
    by_cell = defaultdict(list)
    by_budget = defaultdict(list)
    for case in cases.values():
        by_cell[case["bucket"]].append(case)
        by_budget[case["scope"], case["cap"]].append(case)

    def winner(group, names, n):
        if not timed:
            return "direct"
        return min(names, key=lambda rule: math.fsum(price(c, rule, n) for c in group))

    # The global cheap policy includes the old helper. The table can
    # only name rules implemented in the checked Rust portfolio.
    table = [dict(json.loads(k), choices=[winner(v, rules(v[0]["scope"] == "compact"), n)
                                         for n in CALLS]) for k, v in sorted(by_cell.items())]
    baseline = {f"{s}/{cap}/{n}": winner(v, rules(s == "compact")+["legacy"], n)
                for (s, cap), v in sorted(by_budget.items()) for n in CALLS}
    return table, baseline


def best(case, n):
    return min(range(len(case["keys"])),
               key=lambda i: (installed(case["trials"][i], n, case["setup"][i]), case["keys"][i]))


def eligible(case, i, name, n):
    """Require both the cold forecast and six paired steady blocks to improve."""
    j, _ = case["controls"][name]
    t, b = case["trials"][i], case["trials"][j]
    return (i != j and installed(t, n, case["setup"][i]) < (1-GAIN)*price(case, name, n)
            and sum(y["ns"]/y["calls"] < (1-GAIN)*x["ns"]/x["calls"]
                    for y, x in zip(t["blocks"], b["blocks"], strict=True)) >= 6)


def nominate(cases, baseline):
    result = {}
    for key, c in cases.items():
        for n in CALLS:
            name = baseline[f"{c['scope']}/{c['cap']}/{n}"]
            i = best(c, n)
            saving = price(c, name, n) - installed(c["trials"][i], n, c["setup"][i])
            result[f"{key}/{n}"] = dict(rule=name, recipe=c["keys"][i], debt=c["debt"],
                                         retries=c["retries"], saving=saving, passed=eligible(c, i, name, n))
    return result


def replicate(cases, nominees):
    result = {}
    for key, c in cases.items():
        for n in CALLS:
            tag = f"{key}/{n}"
            a = nominees[tag]
            i = c["keys"].index(a["recipe"])
            passed = a["passed"] and eligible(c, i, a["rule"], n)
            saving = price(c, a["rule"], n) - installed(c["trials"][i], n, c["setup"][i])
            debt = a["debt"]+c["debt"]
            result[tag] = dict(a, replicated=passed, debt=debt, recoverable=passed and min(
                               a["saving"], saving) > debt,
                               retries=a["retries"]+c["retries"])
    return result


def experiment(out, ctx, exes):
    plan = design()
    measured = ctx["mode"] != "corpus-check"
    cpus = ctx["cpus"]
    require(ctx["headroom"] == sha(Path(__file__)) and
            ctx["physical_features"] == sha(Path(physical.__file__)) and
            ctx["portfolio"] == [sha(Path(sp.__file__)), sha(Path(__file__).with_name("schedule_storage.py"))],
            "changed headroom protocol")
    require(ctx["workspace"] == 64*1024**2 and ctx["evaluations"] == 1024
            and ctx["audit"]["cpus"] == cpus and ctx["audit"]["stock"] == ctx["stock"]
            and ctx["audit"]["joint"] != ctx["joint"], "mismatched study context")
    if measured:
        require(sha(out/"audit/schedule") == ctx["audit"]["joint"] == sl.read(out/"audit/build.json")["binary"],
                "missing allocation build")

    def freeze(name, value):
        path = out / (name+".json")
        if exes is None:
            require(sl.read(path) == value, f"changed {name}")
        else:
            save(path, value)
        return path

    freeze("plan", plan)
    signatures = {}

    def phase(label, rows, reverse=False, table=None):
        config = dict(sp.MANIFEST, physical_features=physical.VERSION, reverse_setup=reverse,
                      headroom=table or [])
        manifest = freeze(label+"-manifest", config)
        lookup = {canonical({k: v for k, v in r.items() if k != "choices"}): r["choices"]
                  for r in config["headroom"]}
        audit = label == "preflight"
        timed = measured and not audit
        context = ctx["audit"] if audit else ctx
        requests = rows.copy()
        if reverse:
            for j in range(len(cpus)):
                requests[j::len(cpus)] = requests[j::len(cpus)][::-1]
        if exes is not None:
            pair = dict(exes, joint=exes["audit"]) if audit else exes
            sl.execute(out, pair, context, label, requests, manifest, timed, reverse, policy=True)
        cases = {}
        with (out/f"{label}-joint.jsonl").open() as joint, (out/f"{label}-stock.jsonl").open() as stock:
            for j, (a, b, req) in enumerate(zip(joint, stock, requests, strict=True)):
                g, c = json.loads(a), json.loads(b)
                validate(g, c, req, context, config, cpus[j % len(cpus)], timed)
                check_portfolio(g, CAPS, audit)
                vectors = physical.vectors(g, context)
                signature = dict(identity=g["identity"], bank=g["bank"], output=g["output"],
                                 vectors=vectors, masks={})
                for d in g["portfolio"]:
                    require(d["fixed"]["first"] == (bool(req["seed"] % 2) ^ reverse)
                            and set(d["scopes"]) == set(SCOPES), "unbalanced scope order")
                    for scope in SCOPES:
                        case = read_case(g, c, d, scope, lookup)
                        tag = f"{scope}/{d['extra_limit']}"
                        signature["masks"][tag] = case["keys"]
                        key = f"{req['seed']}/{tag}"
                        require(key not in cases, "duplicate case")
                        cases[key] = case
                require(signatures.setdefault(req["seed"], signature) == signature, "changed binding or choices")
        if exes is not None:
            print(label, len(requests), "bindings validated", flush=True)
        return cases

    dev, val = plan["development"], plan["validation"]
    phase("preflight", dev+val)
    report = dict(schema=1, mode=ctx["mode"], target=ctx["target"], qualified=False,
                  development=len(dev), validation=len(val), calls=list(CALLS),
                  bindings=len(signatures), pairs=sum(len(v["vectors"]) for v in signatures.values()))
    freeze("eligible", {str(k): v["masks"] for k, v in signatures.items()})
    development = phase("development", dev)
    table, baseline = fit(development, measured)
    freeze("development-policy", dict(baseline=baseline, table=table, timed=measured))
    discovery = phase("discovery", val, table=table)
    nominees = nominate(discovery, baseline) if measured else {}
    freeze("nominees", nominees)
    replica = phase("replication", val, reverse=True, table=table)
    decisions = replicate(replica, nominees) if measured else {}
    freeze("decisions", decisions)
    for label in ("confirmation", "reverse"):
        cases = phase(label, val, reverse=label == "reverse", table=table)
        if measured:
            report[label] = analyze(cases, decisions, development)
    return report


def outcome(case, n, decision):
    controls = case["controls"]
    trials = case["trials"]
    name = decision["rule"]
    base, base_setup = controls[name]
    nominee = case["keys"].index(decision["recipe"])
    selected = nominee if decision["replicated"] else base
    oracle = best(case, n)
    totals = {rule: price(case, rule, n) for rule in (*controls, "table")}
    totals.update(cheap=totals[name],
                  stock=case["stock"]["binding_ns"]+installed(case["stock"]["trials"][0], n),
                  reference=case["bind"]+installed(case["reference"], n),
                  oracle=installed(trials[oracle], n, case["setup"][oracle]),
                  nominee=installed(trials[nominee], n, case["setup"][nominee]))
    totals["replicated"] = totals["nominee"] if decision["replicated"] else totals["cheap"]
    totals["paid"] = totals["replicated"] + decision["debt"]
    totals["guarded"] = (totals["nominee"] if decision["recoverable"] else totals["cheap"]) + decision["debt"]
    req = case["req"]
    item = case["items"][selected]
    setup = case["setup"][selected] if decision["replicated"] else base_setup
    saving = runtime(trials[base])-runtime(trials[selected])
    delta = (decision["debt"] + installed(trials[selected], 1, setup)
             - installed(trials[base], 1, base_setup))
    crossover = 1+max(0, math.floor(delta/saving)+1) if saving > 0 else None
    return dict(request=req, costs=totals, rule=name, approved=decision["replicated"],
                recoverable=decision["recoverable"],
                candidates=len(trials), distinct_rules=len({i for i, _ in controls.values()}),
                table=trials[case["fitted"][n][0]]["recipe"], direct=trials[controls["direct"][0]]["recipe"],
                nominee=trials[nominee]["recipe"], selected=trials[selected]["recipe"],
                oracle=trials[oracle]["recipe"], cheapest=trials[base]["recipe"],
                binding_ns=case["bind"], discovery_ns=case["discovery"], features_ns=case["features"],
                setup_ns=setup-case["bind"], first_ns=trials[selected]["first_ns"],
                steady_ns=runtime(trials[selected]), tuning_ns=decision["debt"], retries=decision["retries"],
                workspace=item["workspace_bytes"], packing=item["packing_bytes"], crossover=crossover)


def summarize(rows, candidates):
    def total(name):
        return math.fsum(r["costs"][name] for r in rows)

    strongest = min(candidates, key=total)
    costs = [r["costs"] for r in rows]
    metrics = {}
    for name in costs[0]:
        ratios = [v["cheap"]/v[name] for v in costs]
        metrics[name] = dict(geomean=math.exp(math.fsum(map(math.log, ratios))/len(rows)),
                             worst=min(ratios), summed=total("cheap")/total(name),
                             vs_strongest=total(strongest)/total(name))
    return dict(n=len(rows), strongest=strongest, vs_cheap=metrics,
                matches=sum(r["nominee"] == r["oracle"] for r in rows),
                approved=sum(r["approved"] for r in rows),
                recoverable=sum(r["recoverable"] for r in rows),
                paid_wins=sum(v["paid"] < v["cheap"] for v in costs),
                net_at_repeats={str(k): k*total(strongest)/(k*total("replicated")
                                + sum(r["tuning_ns"] for r in rows)) for k in (1, 16, 1024)},
                regret=total("nominee")/total("oracle")-1,
                table_regret=total("table")/total("oracle")-1,
                peak_bytes=max(r["workspace"]+r["packing"] for r in rows),
                tuning_ns=sum(r["tuning_ns"] for r in rows),
                candidates=sum(r["candidates"] for r in rows),
                distinct_rules=sum(r["distinct_rules"] for r in rows))


def analyze(cases, decisions, development):
    result = {}
    for scope in SCOPES:
        for cap in CAPS:
            sub = {k: v for k, v in cases.items() if v["scope"] == scope and v["cap"] == cap}
            dev_ns = sum(c["debt"] for c in development.values() if c["scope"] == scope and c["cap"] == cap)
            for n in CALLS:
                rows = [outcome(c, n, decisions[f"{k}/{n}"]) for k, c in sorted(sub.items())]
                strata = defaultdict(list)
                for r in rows:
                    req = r["request"]
                    for group in ("all", req["family"], "tanh" if req["variant"] % 2 else "no-tanh",
                                  r["direct"]["storage"], f"rows-{req['rows']}"):
                        strata[group].append(r)
                names = rules(scope == "compact")+["legacy", "table"]
                summary = {k: summarize(v, names) for k, v in strata.items()}
                # Offline development is shared. Also show the full campaign
                # bill if this one batch must fund the table from scratch.
                summary["all"]["table_cold_vs_cheap"] = (
                    math.fsum(r["costs"]["cheap"] for r in rows)
                    / (dev_ns + math.fsum(r["costs"]["table"] for r in rows)))
                result[f"{scope}/{cap}/{n}"] = dict(rows=rows, summary=summary, development_ns=dev_ns)
    return result

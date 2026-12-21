"""Reconcile each CPU pair with its audited, untimed binding and legal recipes."""

from schedule_corpus import canonical, fingerprint, require, runtime
import schedule_learning as sl
import schedule_partitions as p
from schedule_sampling import evidence, price
from schedule_study import save, sha

BUILDS = ("stock", "joint", "audit")


def prepare(path, manifest, binaries):
    plan = sl.read(manifest)
    p.validate_design(plan)
    path.mkdir()
    save(path/"manifest.json", plan)
    save(path/"policy.json", p.POLICY)
    p.execute(path, plan, binaries)
    report, index = p.audit(path)
    save(path/"coverage.json", report)
    save(path/"index.json", index)
    save(path/"complete.json", dict(schema=1, files=sl.inventory(path)))
    return sha(path/"complete.json")


def reconcile(path, ctx, seen, cases):
    """Check all split barriers. Deduplicate selected physical inputs across roots."""
    p.verify(path)
    check = sl.read(path/"context.json")
    require(check["binaries"] == {tag: ctx[tag] for tag in BUILDS}, "changed preflight builds")
    plan = sl.read(path/"manifest.json")
    index = sl.read(path/"index.json")
    proof = {}
    for source in ("tensor", "statistical"):
        for tag in ("stock", "joint"):
            for row in p.read(path, source, tag):
                key = fingerprint(row["request"])
                if key not in index:
                    continue
                value = row["result"] if source == "statistical" else [row[k] for k in ("bank", "output")]
                proof.setdefault(key, {})[tag] = fingerprint(value)
    for case in plan["cases"]:
        req, split = case["request"], case["split"]
        key = fingerprint(req)
        item = index[key]
        seen.add("shape", req["rows"], split)
        seen.add("family", p.family(req), split)
        if "dependencies" in item:
            seen.add("typed_topology", p.graphs.topology(item["dependencies"]), split)
        for field in ("graph", "binding"):
            seen.add("all-"+field, item[field], split)
        for vector in item["vectors"].values():
            seen.add("feature", vector, split)
        if split != ("test" if ctx["split"] == "transfer" else ctx["split"]):
            continue
        seen.add("binding", item["binding"], split)
        require(key not in cases, "duplicate request")
        # Only the two target geometry channels can differ on the actual CPU.
        if item["source"] == "tensor":
            for vector in item["vectors"].values():
                for field in ("page", "l2"):
                    vector[p.physical.CHANNELS.index(field+"_bytes")] = ctx[field]
        cases[key] = dict(item, request=req, kind=case["kind"], proof=proof[key])


def catalog(out, ctx):
    cases = {}
    seen = p.Separation()
    for i, seal in enumerate(ctx["preflight"]):
        path = out/f"preflight-{i}"
        require(sha(path/"complete.json") == seal, "changed preflight")
        reconcile(path, ctx, seen, cases)
    require(cases, "no assigned bindings")
    return cases


def registered(case, row, tag, ctx, cpu, timed):
    req = case["request"]
    require(row["schema"] == 1 and row["request"] == req and row["binary"] == ctx[tag]
            and row["joint"] is (tag == "joint") and row["timed"] is timed
            and fingerprint(row["result"]) == case["proof"][tag], "changed registered output")
    result = p.statistical.regression(req, row["result"], tag == "joint")
    require(not result["rejected"] and fingerprint(result["binding"]) == case["binding"]
            and case["graph"] == fingerprint(["regression", p.family(req), req["rows"], req["fit"]])
            and (tag == "stock" or result["vectors"] == case["vectors"]), "changed registration")
    if timed:
        require(row["mode"] == ctx["mode"] and row["cpu"] == cpu
                and [t["recipe"] for t in row["trials"]] == list(result["vectors"]),
                "wrong CPU or registration order")
    else:
        if "dependencies" in case or "dependencies" in row:
            require(row.get("dependencies") == case.get("dependencies", p.graphs.expected(req)),
                    "changed registered dependencies")
        require(set(row)-{"dependencies"} == {"schema", "request", "result", "binary", "timed", "joint"},
                "unexpected registration labels")


def tensor(case, joint, stock, ctx, cpu, timed):
    req = case["request"]
    if "dependencies" in case and not timed:
        require(all(row.get("dependencies") == case["dependencies"] for row in (stock, joint)),
                "changed tensor dependencies")
    p.validate_policy(joint, stock, req, ctx, p.POLICY, cpu, timed)
    p.check_portfolio(joint, p.CAPS, False)
    vectors = p.physical.vectors(joint, ctx)
    masks = {str(d["extra_limit"]): sorted(canonical(joint["trials"][v["index"]]["recipe"])
                                           for v in d["legal"]) for d in joint["portfolio"]}
    graph, indices, values = joint["identity"]
    binding = [graph, joint["bank"]] if req["family"] == "maps2" else [indices, values]
    require(case["graph"] == fingerprint(graph) and case["binding"] == fingerprint(binding)
            and fingerprint([joint["bank"], joint["output"]]) == case["proof"]["joint"]
            and canonical(vectors) == canonical(case["vectors"]) and masks == case["masks"],
            "changed tensor binding, output, features or legal choices")


def block_order(row):
    require(type(row["binding_ns"]) is int and row["binding_ns"] > 0, "missing binding cost")
    trials = row["trials"]
    for i, t in enumerate(trials):
        runtime(t)
        require(t["index"] == i and t["calibration"][0]["round"] == 0, "unordered recipe")
        for b in t["blocks"] + t["calibration"]:
            r = b["round"]
            require(type(r) is int and 0 <= r < 7 and b["order"] == (i if r%2 == 0 else len(trials)-1-i),
                    "wrong block order")
        # Replay BlockTimer's integer calibration, including discarded
        # short blocks in later rounds. Each bank contains ten calls.
        count = 1
        pos = 0
        discarded = t["calibration"]
        for r, block in enumerate(t["blocks"]):
            while pos < len(discarded) and discarded[pos]["round"] == r:
                attempt = discarded[pos]
                ns = attempt["ns"]
                require(attempt["calls"] == count*10 and (pos == 0 or ns < 100_000_000),
                        "wrong calibration attempt")
                scaled = (count*120_000_000 + ns-1)//ns
                count = min(max(scaled, count+1), count*64)
                pos += 1
            require(block["calls"] == count*10, "changed calibrated bank count")
        require(pos == len(discarded), "unordered calibration")


def untimed(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key.endswith("_ns") or key == "ns":
                require(child is None, "timing label in checks")
            untimed(child)
    elif isinstance(value, list):
        for child in value:
            untimed(child)


def validate(case, rows, ctx, cpu):
    timed = ctx["mode"] != "corpus-check"
    if not timed:
        untimed(rows)
    if case["source"] == "statistical":
        for tag, row in rows.items():
            registered(case, row, tag, ctx, cpu, timed)
    else:
        tensor(case, rows["joint"], rows["stock"], ctx, cpu, timed)
    if timed:
        for row in rows.values():
            block_order(row)
        result = evidence(rows["joint"], case)
        # A noisy matched control also warrants a paired repeat. A
        # control never joins the candidate feature or training pool.
        for trial in rows["stock"]["trials"]:
            result["noise"] = max(result["noise"], price(trial, 1)["mad"])
        return result
    return None

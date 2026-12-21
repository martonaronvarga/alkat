"""Measure sensitivity to corpus size, initial weights and ranking objective offline."""
import argparse
from pathlib import Path
import math
import os
from statistics import geometric_mean, mean

import schedule_learning as sl
import schedule_model as codec
from schedule_corpus import require
from schedule_regret import winner
from schedule_study import save, sha, THREADS

SEEDS = (2019, 2027, 2039)
OBJECTIVES = ("reciprocal", "pairwise")


def evaluate(group, predictions):
    recipes, times = group["recipes"], group["times"]
    j = winner(recipes, predictions)
    direct = next((i for i, recipe in enumerate(recipes) if recipe["placement"] == "folded"), 0)
    return dict(request=group["request"], fingerprint=group["fingerprint"], index=j,
                selected=recipes[j], regret=times[j]/min(times)-1,
                reference=times[0]/times[j], direct=times[direct]/times[j])


def aggregate(rows):
    require(rows, "missing held-out graphs")
    return dict(rows=rows, mean_regret=mean(r["regret"] for r in rows),
                reference=geometric_mean(r["reference"] for r in rows),
                direct=geometric_mean(r["direct"] for r in rows),
                slower_than_direct=mean(r["direct"] < 1 for r in rows),
                worst_slowdown=max(1/r["direct"] for r in rows))


def curve(base, out, seed, replay=False):
    from schedule_train import Network, fit, tensors, torch

    seal = sl.read(base/"complete.json")
    ctx, plan = sl.read(base/"context.json"), sl.read(base/"plan.json")
    require(seed in SEEDS and plan == sl.corpus.design("robust") and ctx["trainer"] == sl.trainer()
            and seal["measured"] and sl.inventory(base) == seal["files"], "wrong training inputs")
    fingerprint = dict(base=sha(base/"complete.json"), script=sha(Path(__file__)),
                       ranking=sha(Path(__file__).with_name("schedule_regret.py")), seed=seed)
    if replay:
        record = sl.read(out/"complete.json")
        require(record == dict(fingerprint, files=sl.inventory(out)), "changed curve files")
    else:
        out.mkdir(parents=True, exist_ok=False)
    key = bytes.fromhex(ctx["target"])
    rates = sl.calibration(sl.read(base/"calibration.json"))
    initial = codec.export(key, codec.initial(seed, rates))

    def load(name, rows, proposer="initial"):
        groups, info = sl.decode_group(base, ctx, name, rows, base/(proposer+".bin"), True)
        require(not info["excluded"] and len(groups) == len(rows), "incomplete learning curve")
        return groups

    val = load("validation", plan["validation"])
    models, train = {}, []
    for i, batch in enumerate(plan["train"]):
        train.extend(load(f"round-{i}", batch, f"round-{i-1}" if i else "initial"))
        for objective in OBJECTIVES:
            name = f"{objective}-{len(train)}"
            blob, log = fit(initial, key, train, val, seed, objective=objective, selection="regret")
            path = out/(name+".bin")
            if replay:
                saved = sl.read(out/(name+".json"))
                require(saved.pop("cost_ns") > 0 and log.pop("cost_ns") > 0 and saved == log
                        and path.read_bytes() == blob, "training history or weights changed")
            else:
                save(out/(name+".json"), log)
                with path.open("xb") as f:
                    f.write(blob)
            models[name] = Network(blob, key, "cpu")
            print(seed, name, "best epoch", log["best_epoch"], flush=True)
    # No test or transfer labels participate in training or checkpoint choice.
    results = {}
    with torch.no_grad():
        for split in ("test", "transfer"):
            groups = load(split, plan[split])
            batches = [tensors(g, "cpu")[0] for g in groups]
            scores = {}
            for name, net in models.items():
                rows = []
                for group, inputs in zip(groups, batches, strict=True):
                    predicted = net(*inputs)[0].tolist()
                    require(all(math.isfinite(x) for x in predicted), "invalid prediction")
                    rows.append(evaluate(group, predicted))
                scores[name] = aggregate(rows)
            results[split] = scores
    require(sl.inventory(base) == seal["files"], "corpus changed during training")
    if replay:
        require(sl.read(out/"report.json") == results, "held-out results changed")
        print("Verified", out)
    else:
        save(out/"report.json", results)
        save(out/"complete.json", dict(fingerprint, files=sl.inventory(out)))
    return results


if __name__ == "__main__":
    os.environ.update(THREADS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "verify"))
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    args = parser.parse_args()
    curve(args.base.resolve(), args.out.resolve(), args.seed, args.action == "verify")

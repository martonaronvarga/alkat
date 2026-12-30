"""Audit over-budget pilot forecasts against direct integration on sparse-tight."""
import argparse
import csv
import json
import os
from pathlib import Path

import grouped_engines as e
import grouped_evidence as evidence
import grouped_session as g
from three_engine import ROOT, host_metadata, save, sha

CASE = 'sparse-tight'
SEEDS = (413, 531, 532, 533, 534, 535, 536)
ARMS = ('Statistical', g.JOINT, g.INFORMATION, 'Integrated')
TABLE = ROOT/'grouped-ceiling.csv'


def attempts():
    for i, seed in enumerate(SEEDS):
        j = i % len(ARMS)
        for arm in ARMS[j:]+ARMS[:j]:
            yield seed, arm, f'{CASE}-{seed}-{arm}'


def collect(folder, binary, output):
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError('pin one CPU')
    folder.mkdir(parents=True, exist_ok=False)
    plan = folder/'plan.json'
    save(plan, dict(host=host_metadata(), order=[name for _, _, name in attempts()],
                    design=CASE, limit=g.LIMIT, goals=g.precision_goals(CASE),
                    binary=sha(binary), reader=sha(__file__)))
    seal = sha(plan)
    for seed, arm, name in attempts():
        print(name, flush=True)
        e.attempt(binary, None, folder/name, CASE, seed, arm)
    if sha(plan) != seal or sha(binary) != json.loads(plan.read_text())['binary']:
        raise ValueError('changed worker')
    save(folder/'index.json', dict(plan=seal, fits={name: e.inventory(folder/name)
                                                   for _, _, name in attempts()}))
    rows, records = [], {}
    for seed, arm, name in attempts():
        path = folder/name
        row, _ = e.review(binary, path, CASE, seed, arm)
        v = json.loads((path/'fit.json').read_text()).get('native')
        if v:
            records.setdefault(seed, []).append(v)
        rows.append(row)
    for block in records.values():
        g.check_replay(block, g.precision_goals(CASE))
    with output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def report(path=TABLE):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    data = {(int(r['seed']), r['arm']): r for r in rows}
    if len(rows) != len(data) or data.keys() != {(s, a) for s, a, _ in attempts()}:
        raise ValueError('incomplete ceiling audit')
    result = {}
    for seed in SEEDS:
        cases = {}
        for arm in ARMS:
            r = data[seed, arm]
            if r['design'] != CASE:
                raise ValueError('unexpected design')
            evidence.validate(r)
            cases[arm] = dict(status=r['status'], forecast=r['forecast'], draws=r['draws'])
        result[seed] = cases
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--schedule', type=Path)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--csv', type=Path, default=TABLE)
    args = parser.parse_args()
    if args.schedule:
        if not args.folder or args.csv.exists():
            parser.error('specify --folder and a new --csv output')
        collect(args.folder.resolve(), args.schedule.resolve(), args.csv)
    print(json.dumps(report(args.csv), indent=2))

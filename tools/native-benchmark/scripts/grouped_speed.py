"""One-CPU replay of the fixed-scale integrated target before and after preparation."""
import argparse
import csv
import json
import math
import os
import sys
from itertools import combinations
from pathlib import Path
from statistics import median

import grouped_engines as e
import grouped_evidence as evidence
import grouped_session as g
from three_engine import host_metadata, save, sha

SEEDS = (451, 452, 453, 471, 472, 473)
ARMS = {'baseline': 'Integrated', 'candidate': 'Integrated', 'stan': 'StanIntegrated'}
TABLE = e.ROOT/'grouped-speed.csv'


def blocks():
    return e.journals('speed', seeds=SEEDS, arms=tuple(ARMS))


def plan():
    return dict(e.protocol('speed', seeds=SEEDS, arms=ARMS), schema='integrated-speed/1',
                workers=ARMS, order=[name for *_, name in blocks()])


def inputs(args):
    paths = dict(baseline=args.baseline, candidate=args.candidate, stan=args.stan/'grouped_integrated',
                 provenance=args.provenance, builds=args.stan/'builds.json')
    paths.update({p: e.ROOT/'stan'/p for p in ('grouped_integrated.stan', 'grouped_nuts.cpp')})
    paths.update({p: Path(__file__).with_name(p+'.py') for p in
                  ('grouped_speed', 'grouped_evidence', 'grouped_engines', 'grouped_session',
                   'bench', 'three_engine')})
    return {role: sha(path) for role, path in paths.items()}


def run(args):
    if len(os.sched_getaffinity(0)) != 1 or sys.byteorder != 'little':
        raise ValueError('requires one pinned CPU and little-endian f64')
    source = inputs(args)
    if source['baseline'] == source['candidate']:
        raise ValueError('expected two different builds')
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=False)
    manifest = folder/'plan.json'
    save(manifest, dict(protocol=plan(), host=host_metadata(), inputs=source,
                        provenance=args.provenance.read_text(), python=sys.version))
    seal = sha(manifest)
    for kind, seed, role, name in blocks():
        print(name, flush=True)
        # Keep the Stan draw reporter identical across the experiment.
        binary = args.candidate if role == 'candidate' else args.baseline
        e.attempt(binary, args.stan, folder/name, kind, seed, ARMS[role])
    if sha(manifest) != seal or inputs(args) != source:
        raise ValueError('inputs changed during measurement')
    save(folder/'index.json', dict(plan=seal, fits={name: e.inventory(folder/name)
                                                   for *_, name in blocks()}))


def export(args):
    folder = args.folder
    manifest = json.loads((folder/'plan.json').read_text())
    index = json.loads((folder/'index.json').read_text())
    if (manifest['protocol'] != plan() or len(manifest['host']['affinity']) != 1
            or manifest['inputs'] != inputs(args) or index['plan'] != sha(folder/'plan.json')
            or index['fits'].keys() != {name for *_, name in blocks()}):
        raise ValueError('incompatible measurement plan')
    rows = []
    for kind, seed, role, name in blocks():
        path = folder/name
        if e.inventory(path) != index['fits'][name]:
            raise ValueError(f'changed attempt {name}')
        binary = args.candidate if role == 'candidate' else args.baseline
        row, _ = e.review(binary, path, kind, seed, ARMS[role])
        record = json.loads((path/'fit.json').read_text()).get('native')
        if record and record['ok']:
            g.check_replay([record], g.precision_goals(kind))
            row.update(kernel_ns=record['kernel_ns'],
                       recovery_s=sum(c['recovery_s'] for c in record['checks']))
        rows.append(dict(build=role, **row))
    with args.csv.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    data = {(r['design'], int(r['seed']), r['build']): r for r in rows}
    if len(data) != len(rows) or data.keys() != {key[:3] for key in blocks()}:
        raise ValueError('missing or duplicate integrated attempts')
    for (_, _, role), row in data.items():
        evidence.validate(row)
        if row['arm'] != ARMS[role]:
            raise ValueError('wrong implementation')
        if row['status'] == 'ok' and role != 'stan':
            if (not 0 < float(row['kernel_ns']) < math.inf
                    or not 0 <= float(row['recovery_s']) <= float(row['report_s'])):
                raise ValueError('invalid native work')
    return data


def summary(data, designs=g.ADAPTIVE_CASES):
    result = {}
    for role in ARMS:
        rows = [data[k, s, role] for k in designs for s in SEEDS]
        result[role] = dict(passed=sum(r['status'] == 'ok' for r in rows), total=len(rows),
                            wall_s=sum(float(r['wall_s']) for r in rows))
    for k in designs:
        for s in SEEDS:
            values = [[dict(mean=float(r[m]), mcse_mean=float(r[m+'_mcse'])) for m in evidence.OUTPUTS]
                      for role in ARMS if (r := data[k, s, role])['status'] == 'ok']
            if any(not e.functional_agreement(a, b) for a, b in combinations(values, 2)):
                raise ValueError('disagreement on named moments')
    for role in ('baseline', 'stan'):
        pairs = [(data[k, s, role], data[k, s, 'candidate']) for k in designs for s in SEEDS]
        ratios = [float(a['wall_s'])/float(b['wall_s']) for a, b in pairs if a['status'] == b['status'] == 'ok']
        result[role]['over_candidate'] = (dict(median=median(ratios), candidate_wins=sum(r > 1 for r in ratios))
                                          if len(ratios) == len(pairs) else None)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for action in ('run', 'export'):
        p = commands.add_parser(action)
        p.add_argument('folder', type=Path)
        for option in ('baseline', 'candidate', 'stan', 'provenance'):
            p.add_argument('--'+option, type=Path, required=True)
        if action == 'export':
            p.add_argument('--csv', type=Path, required=True)
    commands.add_parser('report').add_argument('--csv', type=Path, default=TABLE)
    args = parser.parse_args()
    if args.command in ('run', 'export'):
        args.baseline, args.candidate, args.stan = args.baseline.resolve(), args.candidate.resolve(), args.stan.resolve()
        if args.command == 'run':
            run(args)
            sys.exit(0)
        export(args)
    data = read(args.csv)
    print(json.dumps(dict(overall=summary(data), designs={k: summary(data, [k]) for k in g.ADAPTIVE_CASES}),
                     indent=2, allow_nan=False))

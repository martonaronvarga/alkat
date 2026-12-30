"""Sampled-scale grouped NUTS with fixed or precision-based stopping."""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path
from statistics import median

import grouped_engines as e
import grouped_reference as ref
from three_engine import ROOT, THREADS, child, host_metadata, save, sha

DRAWS = 4096
TIMEOUT = 300
ARMS = dict(Authored='Authored', SquareRoot='SquareRoot', Marginal='Marginal',
            Control='MarginalSquareRoot', Prepared='MarginalSquareRoot', Stan='Marginal')
TABLE = ROOT/'grouped-width.csv'


AXIS_TABLE = ROOT/'grouped-axes.csv'
BOUND_TABLE = ROOT/'grouped-bounds.csv'
AXIS_ARMS = ('Control', 'Prepared', 'Stan')
LOOKS = (1024, 2048, 4096, 8192)


def experiment(axes=False, bounds=False):
    if axes and bounds:
        raise ValueError('choose one experiment')
    if bounds:
        return ref.BOUNDS, ref.BOUND_SEEDS, AXIS_ARMS, BOUND_TABLE
    if axes:
        return ref.AXES, ref.AXIS_SEEDS, AXIS_ARMS, AXIS_TABLE
    return ref.CASES, ref.SEEDS, tuple(ARMS), TABLE


def blocks(seed):
    cases, seeds, arms, _ = experiment(seed in ref.AXIS_SEEDS, seed in ref.BOUND_SEEDS)
    for i, case in enumerate(cases):
        j = (seeds.index(seed)*2+i) % len(arms)
        for arm in arms[j:]+arms[:j]:
            yield case, arm, f'{case}-{seed}-{arm}'


def inputs(args):
    paths = dict(control=args.control, candidate=args.candidate, stan=args.stan/'grouped_width',
                 builds=args.stan/'builds.json', oracle=args.oracle, provenance=args.provenance)
    paths.update({p: ROOT/'stan'/p for p in ('grouped_width.stan', 'grouped_nuts.cpp')})
    paths.update({p: Path(__file__).with_name(p+'.py') for p in
                  ('grouped_width', 'grouped_reference', 'grouped_engines', 'grouped_session',
                   'bench', 'three_engine')})
    return {role: sha(path) for role, path in paths.items()}


def setup_error(data, arm, setup):
    integrated = ARMS[arm].startswith('Marginal')
    dim = data['P']+2+(0 if integrated else data['G'])
    return e.check_setup(data, dim, setup, False, lambda d, n, b:
                         ref.probe(d, integrated, [b+j/32 for j in range(n)]))


def command(args, path, case, arm, replay=False):
    mode = ('report-' if replay else '')+ARMS[arm]
    worker = args.control if arm == 'Control' else args.candidate
    task = 'axes' if case in ref.MATCHED else 'width'
    return list(map(str, (worker, 'grouped-session', ref.design(case)[0], args.seed, task, mode, path)))


def diagnose(args, path, case, arm, ends=()):
    cmd = command(args, path, case, arm, True)
    if case in ref.MATCHED:
        cmd.extend(map(str, ends))
    output = subprocess.run(cmd, check=True,
                            capture_output=True, timeout=TIMEOUT)
    return json.loads(output.stdout)


def attempt(args, path, case, arm):
    path.mkdir()
    data = ref.fixture(case, args.seed)
    save(path/'data.json', data)
    start = time.perf_counter()
    try:
        if arm == 'Stan':
            def assess(ends):
                r = diagnose(args, path, case, arm, ends)
                return r, stopping(r, case, ends[-1])

            floor = LOOKS[0] if case in ref.MATCHED else DRAWS
            fit = e.stream([args.stan/'grouped_width', str(args.seed)], path, start, floor,
                           lambda setup: setup_error(data, arm, setup), assess, TIMEOUT)
        else:
            proc = child(command(args, path, case, arm), path/'process',
                         {**os.environ, **THREADS}, timeout=TIMEOUT)
            if proc['returncode']:
                raise ValueError(proc)
            fit = dict(command=proc['command'], wall_s=proc['wall_seconds'],
                       native=json.loads((path/'process/stdout.txt').read_text()))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        elapsed = time.perf_counter()-start
        fit = dict(wall_s=elapsed, failure=str(error),
                   status='timeout' if elapsed >= TIMEOUT else 'process')
    save(path/'fit.json', fit)


def plan(args):
    axes = args.seed in ref.AXIS_SEEDS + ref.BOUND_SEEDS
    schema = 'sampled-axes/2' if axes else 'sampled-width/1'
    return dict(schema='sampled-bounds/1' if args.seed in ref.BOUND_SEEDS else schema, seed=args.seed,
                draws=list(LOOKS) if axes else DRAWS, nuts=e.g.NUTS,
                order=[name for _, _, name in blocks(args.seed)],
                arms={a: ARMS[a] for a in AXIS_ARMS} if axes else ARMS,
                timeout_s=TIMEOUT, inputs=inputs(args))


def run(args):
    if len(os.sched_getaffinity(0)) != 1 or sys.byteorder != 'little':
        raise ValueError('requires one pinned CPU and little-endian f64')
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=False)
    protocol = plan(args)
    if protocol['inputs']['control'] == protocol['inputs']['candidate']:
        raise ValueError('expected two different builds')
    save(folder/'plan.json', dict(protocol=protocol, host=host_metadata(),
                                  provenance=args.provenance.read_text(), python=sys.version))
    seal = sha(folder/'plan.json')
    for case, arm, name in blocks(args.seed):
        print(name, flush=True)
        attempt(args, folder/name, case, arm)
    if sha(folder/'plan.json') != seal or plan(args) != protocol:
        raise ValueError('inputs changed during measurement')
    save(folder/'index.json', dict(plan=seal, fits={name: e.inventory(folder/name)
                                                   for _, _, name in blocks(args.seed)}))


def mean_goals(p, axes=False):
    goals = [.005]*p+[.01, .016, .01, .005, .005]
    return [x/2 for x in goals] if axes else goals


def stopping(report, case, end):
    """Match the native precision gate. Scientific references are checked only after stopping."""
    if case not in ref.MATCHED:
        return 'done'
    status = e.precision(report, mean_goals(ref.MATCHED[case][2], True), end)
    if status not in ('ok', 'continue', 'precision'):
        return status
    t = report['tails']
    invalid = invalid_tail(t)
    if invalid:
        return invalid
    if t['tail']['mcse'] > tail_goal(t['tail']['mean']) or t['q95_mcse'] > .01:
        return 'continue' if end < LOOKS[-1] else 'precision'
    return status


def tail_goal(prob):
    return min(.005, .05*min(prob, 1-prob))


def invalid_tail(t):
    for label in ('tail', 'indicator'):
        s = t[label]
        if (not all(map(math.isfinite, s.values())) or s['ess'] < 200 or s['rhat'] >= 1.01
                or not 0 < s['mean'] < 1 or s['mcse'] <= 0):
            return label
    if not 0 < t['q95_mcse'] < math.inf or not math.isfinite(t['q95']):
        return 'quantile'
    return None


def decision(report, p, oracle, axes=False):
    """Test mean, conditional exceedance and empirical quantile precision separately."""
    goals = mean_goals(p, axes)
    status = e.decision(dict(report, oracle=oracle[:-2]), goals, DRAWS)
    if status != 'ok':
        return 'precision' if status == 'continue' else status
    t = report['tails']
    invalid = invalid_tail(t)
    if invalid:
        return invalid
    prob, q = oracle[-2:]
    tail = t['tail']
    if (tail['mcse'] > tail_goal(prob)
            or abs(tail['mean']-prob) > 6*tail['mcse']):
        return 'tail'
    if t['q95_mcse'] > .01 or abs(t['q95']-q) > 6*t['q95_mcse']:
        return 'quantile'
    return 'ok'


def review(args, path, case, arm, oracle):
    data = ref.fixture(case, args.seed)
    p = data['P']
    fit = json.loads((path/'fit.json').read_text())
    row = dict(case=case, seed=args.seed, arm=arm, wall_s=fit['wall_s'])
    if json.loads((path/'data.json').read_text()) != data or not 0 < fit['wall_s'] < math.inf:
        raise ValueError('bad input or timing')
    if 'failure' in fit:
        if fit['status'] not in ('process', 'timeout'):
            raise ValueError('incompatible failure status')
        return dict(row, status=fit['status'])
    axes = case in ref.MATCHED
    dim = p+2+(0 if ARMS[arm].startswith('Marginal') else data['G'])
    if arm == 'Stan':
        setup, checks = fit['setup'], fit['checks']
        logs = [json.loads(line) for line in (path/'stdout.txt').read_text().splitlines()]
        steps = checks[0]['step_sizes']
        if (logs != [setup, *(dict(step_sizes=s['step_sizes']) for s in checks)]
                or len(steps) != 4 or any(s['step_sizes'] != steps for s in checks)
                or not all(0 < x < math.inf for x in steps)):
            raise ValueError('invalid Stan fit')
        row.update(setup_s=fit['ready_s']-setup['warmup_s'],
                   sampling_s=sum(c['sampling_s'] for c in checks))
    else:
        r = fit['native']
        if (r != json.loads((path/'process/stdout.txt').read_text()) or r['method'] != ARMS[arm]
                or r['dimension'] != dim or r['seed'] != args.seed):
            raise ValueError('wrong native fit')
        checks = r['checks'] if axes else [dict(r, end=DRAWS)]
        w = checks[0]['work']
        setup = dict(w, probes=r['probes'], jit_s=0, warmup_s=w['initialization_s'])
        row.update(setup_s=r['setup_s'], sampling_s=sum(c['session_s'] for c in checks)-setup['warmup_s'],
                   kernel_ns=r['kernel_ns'], accepted=sum(c['accepted'] for c in checks),
                   retries=sum(c['retries'] for c in checks))
    ends = []
    digest = hashlib.sha256()
    for i, check in enumerate(checks):
        end = check['end']
        if i >= len(LOOKS) or end != (LOOKS[i] if axes else DRAWS):
            raise ValueError('changed check boundary')
        ends.append(end)
        digest.update((path/f'segment-{end}.bin').read_bytes())
        report = diagnose(args, path, case, arm, ends)
        if len(report['coordinates']) != dim or len(report['estimates']) != p+5:
            raise ValueError('wrong report layout')
        state = stopping(report, case, end)
        if (state == 'continue') != (i+1 < len(checks)):
            raise ValueError('wrong stopping decision')
        if arm == 'Stan':
            if check['report'] != report or i+1 == len(checks) and state != fit['status']:
                raise ValueError('changed Stan checkpoint')
        else:
            w = check['work']
            if (any(w[k] != v for k, v in report['work'][-1].items())
                    or w['metric_updates'] != (0 if i else 16)
                    or i and (w['warmup'] or w['warmup_steps'])):
                raise ValueError('invalid checkpoint work')
            evaluations = 4+w['warmup_steps']+w['retained_steps']
            if (check['accepted']+check['retries'] != (evaluations if ARMS[arm].endswith('SquareRoot') else 0)
                    or min(check['accepted'], check['retries']) < 0):
                raise ValueError('bad preparation counts')
            if check['status'] != 'Success' or any(check['failures'].values()) or check['estimates'] is None:
                if i+1 < len(checks) or state in ('continue', 'ok'):
                    raise ValueError('unexpected native failure')
                return dict(row, status='session')
            if (check['tails'] != report['tails'] or axes and check['precise'] != (state == 'ok')
                    or check['estimates'] != [[s['mean'], s['mcse']] for s in report['estimates']]):
                raise ValueError(f'native replay differs for {path.name}')
    row['report_s'] = sum(c['report_s'] for c in checks)
    if any(s is None for s in report['estimates']+report['coordinates']):
        # Undefined split diagnostics are terminal. Keep the attempt even
        # when there is no numerical summary to publish.
        return dict(row, status=decision(report, p, oracle, axes))
    if axes:
        row.update(draws=ends[-1], looks=len(ends),
                   min_mean_ess=min(s['mean_ess'] for s in report['estimates']),
                   max_named_rhat=max(s['rhat'] for s in report['estimates']))
    status = decision(report, p, oracle, axes)
    if status == 'ok' and axes and state != 'ok':
        status = state
    if status == 'ok' and arm != 'Stan' and not checks[-1]['precise']:
        status = 'session'
    work = {k: sum(w[k] for w in report['work']) for k in report['work'][0]}
    t = report['tails']
    estimates = [[s['mean'], s['mcse']] for s in report['estimates']]
    estimates.extend([[t['tail']['mean'], t['tail']['mcse']], [t['q95'], t['q95_mcse']]])
    return dict(row, status=status, probe_error=setup_error(data, arm, setup),
                warmup_s=setup['warmup_s'], warmup_steps=setup['warmup_steps'],
                warmup_divergences=setup['warmup_divergences'], warmup_saturations=setup['warmup_saturations'],
                **work, draws_sha256=digest.hexdigest(), hits=t['hits'],
                max_rhat=max(s['rhat'] for s in report['coordinates']+report['estimates']),
                min_ess=min(min(s['bulk_ess'], s['tail_ess']) for s in report['coordinates']+report['estimates']),
                tail_ess=t['tail']['ess'], tail_rhat=t['tail']['rhat'], indicator_ess=t['indicator']['ess'],
                indicator_rhat=t['indicator']['rhat'], indicator_mcse=t['indicator']['mcse'],
                estimates=json.dumps(estimates, separators=(',', ':')), oracle=json.dumps(oracle, separators=(',', ':')))


def export(args):
    folder = args.folder
    manifest = json.loads((folder/'plan.json').read_text())
    index = json.loads((folder/'index.json').read_text())
    if (manifest['protocol'] != plan(args) or len(manifest['host']['affinity']) != 1
            or index['plan'] != sha(folder/'plan.json')
            or index['fits'].keys() != {name for _, _, name in blocks(args.seed)}):
        raise ValueError('incompatible measurement plan')
    refs = json.loads(args.oracle.read_text())
    rows = []
    for case, arm, name in blocks(args.seed):
        path = folder/name
        if e.inventory(path) != index['fits'][name]:
            raise ValueError(f'changed attempt {name}')
        record = refs[f'{case}-{args.seed}']
        oracle = record['oracle']
        if (len(oracle) != ref.design(case)[2]+7 or not all(map(math.isfinite, oracle))
                or not 0 <= record['max_change'] <= 1e-8 or not 0 < oracle[-2] < 1):
            raise ValueError('bad reference')
        row = review(args, path, case, arm, oracle)
        print(name, row['status'], flush=True)
        rows.append(row)
    with args.csv.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def validate(row, target):
    """Check the public summary. Re-export the draw archives to recompute diagnostics."""
    arm, case = row['arm'], row['case']
    wall = float(row['wall_s'])
    if not 0 < wall < math.inf or not row['status']:
        raise ValueError('invalid attempt')
    if row['status'] != 'ok':
        if row['status'] not in ('timeout', 'process', 'trajectory', 'estimator', 'coordinate',
                                 'precision', 'reference', 'tail', 'indicator', 'quantile', 'session'):
            raise ValueError('unrecognized failure')
        return
    warmup = 4*e.g.NUTS['warmup']
    axes = case in ref.MATCHED
    looks = int(row['looks']) if axes else 1
    if axes and (not 1 <= looks <= len(LOOKS) or int(row['draws']) != LOOKS[looks-1]
                 or not 200 <= float(row['min_mean_ess']) < math.inf
                 or not 0 < float(row['max_named_rhat']) < 1.01
                 or float(row['max_named_rhat']) > float(row['max_rhat'])):
        raise ValueError('invalid adaptive horizon')
    retained = 4*(LOOKS[looks-1] if axes else DRAWS)
    times = [float(row[k]) for k in ('setup_s', 'warmup_s', 'sampling_s', 'report_s')]
    if (not all(x > 0 for x in times) or sum(times) > wall+1e-8
            or not 0 <= float(row['probe_error']) <= 1e-8
            or not warmup <= int(row['warmup_steps']) <= warmup*e.g.MAX_STEPS
            or not retained <= int(row['retained_steps']) <= retained*e.g.MAX_STEPS
            or not all(0 <= int(row[k]) <= warmup for k in ('warmup_divergences', 'warmup_saturations'))
            or int(row['divergences']) or int(row['saturations'])
            or not 0 <= int(row['hits']) <= retained or len(bytes.fromhex(row['draws_sha256'])) != 32
            or not 0 < float(row['max_rhat']) <= 1.01
            or not all(0 < float(row[k]) < 1.01 for k in ('tail_rhat', 'indicator_rhat'))
            or not all(200 <= float(row[k]) < math.inf for k in ('min_ess', 'tail_ess', 'indicator_ess'))
            or not 0 < float(row['indicator_mcse']) < .05):
        raise ValueError('invalid fit diagnostics, work or time')
    if arm != 'Stan':
        a, b = int(row['accepted']), int(row['retries'])
        calls = 4*looks+int(row['warmup_steps'])+int(row['retained_steps'])
        if (min(a, b) < 0 or a+b != (calls if ARMS[arm].endswith('SquareRoot') else 0)
                or not 0 < float(row['kernel_ns']) < math.inf):
            raise ValueError('invalid native work')
    estimates, oracle = json.loads(row['estimates']), json.loads(row['oracle'])
    p = ref.design(case)[2]
    if (len(oracle) != p+7 or not 0 < oracle[-2] < 1
            or not all(abs(a-b) <= 1e-10 for a, b in zip(target, oracle, strict=True))
            or not 0 < estimates[-2][0] < 1):
        raise ValueError('inconsistent reference or probability')
    if axes and estimates[-2][1] > tail_goal(estimates[-2][0]):
        raise ValueError('invalid tail stopping decision')
    goals = mean_goals(p, axes)+[tail_goal(oracle[-2]), .01]
    for (x, se), mu, goal in zip(estimates, oracle, goals, strict=True):
        if not 0 < se <= goal or not abs(x-mu) <= 6*se:
            raise ValueError('invalid precision or reference agreement')


def read(paths=None, integrate=False, axes=False, bounds=False):
    cases, seeds, arms, table = experiment(axes, bounds)
    if paths is None:
        paths = [table]
    data = {}
    for path in paths:
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                key = row['case'], int(row['seed']), row['arm']
                if key in data:
                    raise ValueError('duplicate fit')
                data[key] = row
    if data.keys() != {(c, s, a) for c in cases for s in seeds for a in arms}:
        raise ValueError('incomplete sampled-scale comparison')
    for case in cases:
        for seed in seeds:
            rows = [data[case, seed, a] for a in arms]
            ok = [r for r in rows if r['status'] == 'ok']
            target = (ref.reference(case, seed)['oracle'] if integrate else
                      json.loads(ok[0]['oracle']) if ok else [])
            for r in rows:
                validate(r, target)
            estimates = [[dict(mean=x, mcse_mean=se) for x, se in json.loads(r['estimates'])] for r in ok]
            if any(not e.functional_agreement(a, b) for a, b in combinations(estimates, 2)):
                raise ValueError('disagreement between methods')
    return data


def summary(data, cases=ref.CASES, seeds=None):
    result = {}
    axes = next(iter(cases)) in ref.MATCHED
    if seeds is None:
        seeds = ref.BOUND_SEEDS if cases == ref.BOUNDS else (ref.AXIS_SEEDS if axes else ref.SEEDS)
    for arm in AXIS_ARMS if axes else ARMS:
        pairs = [(data[c, s, arm], data[c, s, 'Prepared']) for c in cases for s in seeds]
        ok = [r for r, _ in pairs if r['status'] == 'ok']
        ratios = [float(r['wall_s'])/float(b['wall_s']) for r, b in pairs if r['status'] == b['status'] == 'ok']
        item = result[arm] = dict(passed=len(ok), total=len(pairs),
                                  wall_s=math.fsum(float(r['wall_s']) for r, _ in pairs),
                                  median_over_prepared=median(ratios) if len(ratios) == len(pairs) else None)
        if not ok:
            continue
        if axes:
            item['draws_per_chain'] = [int(r['draws']) for r in ok]
        item['median_wall_s'] = median(float(r['wall_s']) for r in ok)
        item['max_probe_error'] = max(float(r['probe_error']) for r in ok)
        item['max_rhat'] = max(float(r[k]) for r in ok for k in ('max_rhat', 'tail_rhat', 'indicator_rhat'))
        for k in ('warmup_s', 'sampling_s', 'report_s', 'warmup_divergences', 'retained_steps'):
            item[k] = math.fsum(float(r[k]) for r in ok)
        item['max_reference_mcse'] = max(abs(x-mu)/se for r in ok for (x, se), mu in
                                         zip(json.loads(r['estimates']), json.loads(r['oracle']), strict=True))
        item['prepared_wins'] = sum(x > 1 for x in ratios)
        if arm != 'Stan':
            item['median_kernel_ns'] = median(float(r['kernel_ns']) for r in ok)
            item['retries'] = sum(int(r['retries']) for r in ok)
        if arm == 'Control':
            item['identical_archives'] = sum(a['draws_sha256'] == b['draws_sha256'] for a, b in pairs
                                             if a['status'] == b['status'] == 'ok')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for action in ('run', 'export'):
        p = commands.add_parser(action)
        p.add_argument('folder', type=Path)
        p.add_argument('--seed', type=int, required=True, choices=ref.SEEDS+ref.AXIS_SEEDS+ref.BOUND_SEEDS)
        for option in ('control', 'candidate', 'stan', 'oracle', 'provenance'):
            p.add_argument('--'+option, type=Path, required=True)
        if action == 'export':
            p.add_argument('--csv', type=Path, required=True)
    p = commands.add_parser('report')
    p.add_argument('--csv', nargs='+', type=Path)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--axes', action='store_true', help='use the matched precision experiment')
    modes.add_argument('--bounds', action='store_true', help='compare wide-model rounding bounds')
    p.add_argument('--integrate', action='store_true', help='rebuild posterior references with NumPy and SciPy')
    args = parser.parse_args()
    if args.command == 'report':
        cases, seeds, _, _ = experiment(args.axes, args.bounds)
        data = read(args.csv, args.integrate, args.axes, args.bounds)
        results = dict(overall=summary(data, cases, seeds),
                       cases={c: summary(data, [c], seeds) for c in cases})
        if args.axes:
            results['confirmation'] = summary(data, cases, ref.CONFIRMATION)
            results['confirmation_cases'] = {c: summary(data, [c], ref.CONFIRMATION) for c in cases}
        print(json.dumps(results, indent=2, allow_nan=False))
        sys.exit(0)
    args.control, args.candidate, args.stan = args.control.resolve(), args.candidate.resolve(), args.stan.resolve()
    (run if args.command == 'run' else export)(args)

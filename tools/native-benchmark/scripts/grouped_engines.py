"""Known-scale grouped NUTS. Compare complete sequential fits to named precision."""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from statistics import median

import grouped_session as g
from bench import functional_agreement
from three_engine import ROOT, THREADS, child, host_metadata, save, sha, stan_math_flags


KNOWN_SCALE = ('grouped', 'grouped_integrated')


def build_stan(out, cmdstan, cxx, models=KNOWN_SCALE):
    out.mkdir(parents=True, exist_ok=False)
    tbb = cmdstan / 'stan/lib/stan_math/lib/tbb'
    builds = []
    for model in models:
        header = out / (model + '.hpp')
        for label, command in (
            ('stanc', [cmdstan/'bin/stanc', f'--o={header}', ROOT/'stan'/f'{model}.stan']),
            ('cxx', [cxx, *stan_math_flags(cmdstan), '-I'+str(cmdstan/'stan/src'),
                     '-I'+str(cmdstan/'stan/lib/rapidjson_1.1.0'), '-include', header,
                     ROOT/'stan/grouped_nuts.cpp', '-L'+str(tbb), '-Wl,-rpath,'+str(tbb),
                     '-ltbb', '-o', out/model]),
        ):
            record = child(command, out/f'{model}-{label}', os.environ, timeout=1800)
            builds.append(record)
            save(out/'builds.json', builds)
            if record['returncode']:
                raise ValueError(f'{model} {label} failed, see {out}')


def fixture(kind, seed):
    counts, sigma, _ = g.CHOICE_CASES[kind]
    x, y, groups = zip(*g.observations(kind, seed))
    return dict(N=sum(counts), G=len(counts), group=[i+1 for i in groups],
                x=list(x), y=list(y), sigma=sigma)


BANKS = {'paired': (401, 402, 403), 'confirmation': (411, 412, 413)}
NATIVE = (*g.ADAPTIVE, 'Integrated')
EXTERNAL = ('Stan', 'StanIntegrated', 'NumPyro', 'NumPyroIntegrated')
ARMS = NATIVE + EXTERNAL
TIMEOUT = 90
SCRIPTS = ('bench', 'three_engine', 'grouped_session', 'grouped_engines', 'grouped_numpyro')


def reference(data, dim, base):
    """Normalized log density and score by a direct, row-wise rank-one solve."""
    v = data['sigma']**2
    q = [base + j/32 for j in range(dim)]
    grad = [-x for x in q]
    lp = -0.5*(sum(x*x for x in q) + dim*math.log(2*math.pi) + data['N']*math.log(2*math.pi*v))
    for group in range(1, data['G']+1):
        rows = [(x, y-x*base-(q[group] if dim > 1 else 0.))
                for x, y, i in zip(data['x'], data['y'], data['group'], strict=True) if i == group]
        shift = 0.
        if dim == 1:
            lp -= 0.5*math.log1p(len(rows)/v)
            shift = sum(r for _, r in rows)/(len(rows)+v)
        for x, r in rows:
            weighted = (r - shift)/v
            lp -= 0.5*r*weighted
            grad[0] += x*weighted
            if dim > 1:
                grad[group] += weighted
    return [lp, *grad]


def check_setup(data, dim, setup, numpyro, expected=reference):
    errors = [abs(a-b) for base, probe in zip((-.25, .5), setup['probes'], strict=True)
              for a, b in zip(probe, expected(data, dim, base), strict=True)]
    count = 4*g.NUTS['warmup']
    if (not all(x <= 1e-8 for x in errors) or setup['warmup'] != count
            or any(type(setup[k]) is not int for k in ('warmup', 'warmup_steps', 'warmup_divergences',
                                                        'warmup_saturations'))
            or not count <= setup['warmup_steps'] <= count*g.MAX_STEPS
            or any(not 0 <= setup[k] <= count for k in ('warmup_divergences', 'warmup_saturations'))
            or not 0 < setup['warmup_s'] < TIMEOUT
            or not (0 < setup['jit_s'] < TIMEOUT if numpyro else setup['jit_s'] == 0)):
        raise ValueError('incompatible target, warmup or JIT')
    return max(errors)


def precision(report, goals, end):
    """Stop a failed diagnostic immediately. Extend only for missed precision."""
    if any(w['divergences'] or w['saturations'] for w in report['work']):
        return 'trajectory'
    for named, values in ((False, report['coordinates']), (True, report['estimates'])):
        for s in values:
            if (not s or not all(math.isfinite(x) for x in s.values())
                    or (s['rhat'] >= 1.01 if named else s['rhat'] > 1.01)
                    or min(s['bulk_ess'], s['tail_ess']) < 200 or named and s['mcse'] <= 0):
                return 'estimator' if named else 'coordinate'
    estimates = report['estimates']
    if any(s['mcse'] > goal for s, goal in zip(estimates, goals, strict=True)):
        return 'continue' if g.LIMIT-end >= 4 else 'precision'
    return 'ok'


def decision(report, goals, end):
    status = precision(report, goals, end)
    if status != 'ok':
        return status
    estimates = report['estimates']
    if any(s['mean_ess'] < 200 or abs(s['mean']-mu) > 6*s['mcse']
           for s, mu in zip(estimates, report['oracle'], strict=True)):
        return 'reference'
    return 'ok'


def diagnose(schedule, path, kind, seed, layout, ends):
    n = sum(g.CHOICE_CASES[kind][0])
    cmd = [schedule, 'grouped-session', n, seed, 'report', kind, layout, path, *ends]
    output = subprocess.run(list(map(str, cmd)), check=True, capture_output=True, timeout=TIMEOUT)
    return json.loads(output.stdout)


def external(schedule, stan, path, kind, seed, arm):
    """Time one child, including imports and compilation. Never restart at a look."""
    start = time.perf_counter()
    data = fixture(kind, seed)
    save(path/'data.json', data)
    reduced, numpyro = arm.endswith('Integrated'), arm.startswith('NumPyro')
    dim = 1 if reduced else data['G']+1
    if numpyro:
        cmd = [sys.executable, '-B', Path(__file__).with_name('grouped_numpyro.py').resolve(),
               'integrated' if reduced else 'full', str(seed)]
    else:
        cmd = [stan/('grouped_integrated' if reduced else 'grouped'), str(seed)]
    def assess(ends):
        report = diagnose(schedule, path, kind, seed, dim, ends)
        return report, decision(report, g.precision_goals(kind), ends[-1])

    return stream(cmd, path, start, 1024, lambda setup: check_setup(data, dim, setup, numpyro), assess)


def stream(cmd, path, start, floor, validate, assess, timeout=TIMEOUT):
    """Run a persistent native or Python NUTS worker with one or more diagnostic looks."""
    checks, ends = [], []
    with (path/'stderr.txt').open('x') as err, (path/'stdout.txt').open('x') as log:
        proc = subprocess.Popen(cmd, cwd=path, stderr=err, stdout=subprocess.PIPE,
                                stdin=subprocess.PIPE, text=True, env={**os.environ, **THREADS})
        watchdog = threading.Timer(timeout, proc.kill)
        watchdog.start()

        def read():
            line = proc.stdout.readline()
            log.write(line)
            log.flush()
            if not line:
                raise ValueError('worker exited before checkpoint')
            return json.loads(line)

        try:
            setup = read()
            ready = time.perf_counter()
            validate(setup)
            end = floor
            while True:
                ends.append(end)
                begin = time.perf_counter()
                print(end, file=proc.stdin, flush=True)
                stage = read()
                sampled = time.perf_counter()
                report, status = assess(ends)
                checks.append(dict(end=end, report=report, step_sizes=stage['step_sizes'],
                                   sampling_s=sampled-begin, report_s=time.perf_counter()-sampled))
                if status != 'continue':
                    break
                end = min(2*end, g.LIMIT)
            proc.stdin.close()
            if proc.wait():
                raise ValueError('worker failed to finish')
        finally:
            watchdog.cancel()
            watchdog.join()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            proc.stdin.close()
    return dict(command=list(map(str, cmd)), setup=setup, checks=checks, ready_s=ready-start,
                status=status, wall_s=time.perf_counter()-start)


def attempt(schedule, stan, path, kind, seed, arm):
    path.mkdir()
    start = time.perf_counter()
    try:
        if arm in NATIVE:
            n = sum(g.CHOICE_CASES[kind][0])
            cmd = [schedule, 'grouped-session', n, seed, 'adaptive', kind, arm, path]
            proc = child(cmd, path/'process', {**os.environ, **THREADS}, timeout=TIMEOUT)
            if proc['returncode']:
                raise ValueError(proc)
            fit = dict(command=proc['command'], wall_s=proc['wall_seconds'],
                       native=json.loads((path/'process/stdout.txt').read_text()))
        else:
            fit = external(schedule, stan, path, kind, seed, arm)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        elapsed = time.perf_counter()-start
        fit = dict(wall_s=elapsed, failure=str(error),
                   status='timeout' if elapsed >= TIMEOUT else 'process')
    save(path/'fit.json', fit)


def protocol(bank, *, seeds=None, arms=None):
    seeds = BANKS[bank] if seeds is None else seeds
    arms = ARMS if arms is None else arms
    return dict(schema='known-scale-engines/1', bank=bank, seeds=list(seeds),
                arms=list(arms), timeout_s=TIMEOUT, estimators=list(g.ESTIMATORS),
                alkat_kernel=g.NUTS, stan_step_search=True, numpyro_step_search=False,
                chains=4, floor=1024, limit=g.LIMIT, threads=THREADS,
                gates=dict(rhat=1.01, ess=200, error_mcse=6, probe_atol=1e-8),
                fixtures={kind: dict(counts=counts, sigma=sigma, goals=list(goals),
                                     responses=[g.response_digest(kind, s) for s in seeds])
                          for kind in g.ADAPTIVE_CASES
                          for counts, sigma, goals in [g.CHOICE_CASES[kind]]})


def journals(bank, *, seeds=None, arms=None):
    seeds = BANKS[bank] if seeds is None else seeds
    arms = ARMS if arms is None else arms
    for i, seed in enumerate(seeds):
        for j, kind in enumerate(g.ADAPTIVE_CASES):
            offset = (i*len(g.ADAPTIVE_CASES)+j) % len(arms)
            for arm in arms[offset:]+arms[:offset]:
                yield kind, seed, arm, f'{kind}-{seed}-{arm}'


def inventory(folder):
    return {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}


def run(folder, schedule, stan, bank, provenance):
    if len(os.sched_getaffinity(0)) != 1 or sys.byteorder != 'little':
        raise ValueError('requires one pinned CPU and little-endian f64')
    folder.mkdir(parents=True, exist_ok=False)
    # Bind caller-provided files by role, even when their basenames collide.
    sources = {'schedule': schedule, 'provenance': provenance,
               **{name: stan/name for name in ('grouped', 'grouped_integrated', 'builds.json')},
               **{name: ROOT/'stan'/name for name in ('grouped.stan', 'grouped_integrated.stan',
                                                       'grouped_nuts.cpp')},
               **{s+'.py': Path(__file__).with_name(s+'.py') for s in SCRIPTS}}
    inputs = {name: sha(path) for name, path in sources.items()}
    plan = folder/'plan.json'
    save(plan, dict(protocol=protocol(bank), host=host_metadata(), inputs=inputs,
                    provenance=provenance.read_text(), python=sys.version))
    seal = sha(plan)
    for kind, seed, arm, name in journals(bank):
        print(name, flush=True)
        attempt(schedule, stan, folder/name, kind, seed, arm)
    if sha(plan) != seal or inputs != {name: sha(path) for name, path in sources.items()}:
        raise ValueError('inputs changed while measuring')
    save(folder/'index.json', dict(plan=seal, fits={name: inventory(folder/name)
                                                   for *_, name in journals(bank)}))


def verify_native(v, reports):
    for stage, report in zip(v['checks'], reports, strict=True):
        if any(stage['work'][k] != x for k, x in report['work'][-1].items()):
            raise ValueError('native trajectory mismatch')
        for s, mcse in zip(report['estimates'], stage['mcse'], strict=True):
            if s['mcse'] != mcse:
                raise ValueError('native precision mismatch')
    last = reports[-1]
    if v['oracle'] != last['oracle'] or v['draws'] != v['checks'][-1]['end']:
        raise ValueError('changed native reference')
    for observed, expected in zip(last['estimates'], v['estimates'], strict=True):
        if any(x != expected[k] for k, x in observed.items()):
            raise ValueError('native original-coordinate reconstruction mismatch')


def review(schedule, path, kind, seed, arm):
    fit = json.loads((path/'fit.json').read_text())
    row = dict(design=kind, seed=seed, arm=arm, wall_s=fit['wall_s'])
    if not math.isfinite(row['wall_s']) or row['wall_s'] <= 0:
        raise ValueError('invalid attempt timing')
    if 'failure' in fit:
        if fit['status'] not in ('process', 'timeout'):
            raise ValueError('invalid failure')
        return dict(row, status=fit['status']), None
    if arm in NATIVE:
        v = fit['native']
        if v != json.loads((path/'process/stdout.txt').read_text()) or (v['seed'], v['arm']) != (seed, arm):
            raise ValueError('mismatched Alkat record')
        row.update(method=v.get('method'), forecast=v.get('forecast'), draws=v.get('draws'),
                   calibration_s=v.get('pilot_s'))
        if not g.check(v, kind):
            return dict(row, status=v.get('error', 'native')), None
        checks, dim, next_end = v['checks'], v['dimension'], v['forecast']
        work = [s['work'] for s in checks]
        warmup = sum(w['initialization_s'] for w in work)
        row.update(setup_s=v['setup_s']+v['planning_s']-v['pilot_s'], jit_s=0., warmup_s=warmup,
                   warmup_steps=sum(w['warmup_steps'] for w in work),
                   warmup_divergences=sum(w['warmup_divergences'] for w in work),
                   warmup_saturations=sum(w['warmup_saturations'] for w in work),
                   sampling_s=v['sampling_s']-warmup, report_s=v['report_s'],
                   accepted=v['accepted'], retries=v['retries'])
    else:
        data = fixture(kind, seed)
        if data != json.loads((path/'data.json').read_text()):
            raise ValueError('changed data')
        dim = 1 if arm.endswith('Integrated') else data['G']+1
        setup, checks, next_end = fit['setup'], fit['checks'], 1024
        logs = [json.loads(line) for line in (path/'stdout.txt').read_text().splitlines()]
        if logs != [setup, *(dict(step_sizes=s['step_sizes']) for s in checks)]:
            raise ValueError('changed worker transcript')
        error = check_setup(data, dim, setup, arm.startswith('NumPyro'))
        row.update(method='integrated' if dim == 1 else 'full', probe_max_error=error,
                   setup_s=fit['ready_s']-setup['warmup_s']-setup['jit_s'], calibration_s=0.,
                   sampling_s=sum(c['sampling_s'] for c in checks), report_s=sum(c['report_s'] for c in checks),
                   **{k: v for k, v in setup.items() if k.startswith('warmup_') or k == 'jit_s'})
    clock = [row[k+'_s'] for k in ('setup', 'calibration', 'jit', 'warmup', 'sampling', 'report')]
    if (not all(math.isfinite(x) and x >= 0 for x in clock) or sum(clock) > row['wall_s']+1e-8
            or not checks or any(s['sampling_s'] <= 0 or s['report_s'] <= 0 for s in checks)):
        raise ValueError('invalid phase timing')
    reports, ends = [], []
    for i, stage in enumerate(checks):
        sizes = stage['step_sizes']
        if (stage['end'] != next_end or len(sizes) != 4 or sizes != checks[0]['step_sizes']
                or not all(math.isfinite(x) and x > 0 for x in sizes)):
            raise ValueError('changed boundary or adaptation')
        ends.append(next_end)
        r = diagnose(schedule, path, kind, seed, dim, ends)
        status = decision(r, g.precision_goals(kind), next_end)
        if arm in NATIVE:
            # The direct formula independently verifies the decision. Replay
            # rank statistics using the actual arithmetic of the selected plan.
            r = diagnose(schedule, path, kind, seed, v['method'], ends)
            if status != decision(r, g.precision_goals(kind), next_end):
                raise ValueError('independent report changed the precision decision')
        elif r != stage['report']:
            raise ValueError('raw draws do not reproduce diagnostics')
        reports.append(r)
        if (status == 'continue') != (i < len(checks)-1):
            raise ValueError('wrong precision stop')
        next_end = min(2*next_end, g.LIMIT)
    if arm in NATIVE:
        verify_native(v, reports)
        if status != 'ok':
            raise ValueError('failed native replay')
    elif fit['status'] != status:
        raise ValueError('changed external decision')
    row.update(status=status, draws=ends[-1], dimension=dim, looks=len(ends))
    for k in ('retained_steps', 'divergences', 'saturations'):
        row[k] = sum(w[k] for w in r['work'])
    if status != 'ok':
        return row, None
    row['max_rhat'] = max(s['rhat'] for report in reports
                          for s in report['coordinates']+report['estimates'])
    row['min_ess'] = min(min(s['bulk_ess'], s['tail_ess']) for report in reports
                         for s in report['coordinates']+report['estimates'])
    row['min_mean_ess'] = min(s['mean_ess'] for s in r['estimates'])
    for name, s, mu in zip(('beta', 'u', 'u2', 'prediction'), r['estimates'], r['oracle'], strict=True):
        row.update({name: s['mean'], name+'_mcse': s['mcse'], name+'_oracle': mu})
    return row, [dict(mean=s['mean'], mcse_mean=s['mcse']) for s in r['estimates']]


def summarize(rows, bank):
    by_key = {(r['design'], r['seed'], r['arm']): r for r in rows}
    keys = {(kind, seed, arm) for kind, seed, arm, _ in journals(bank)}
    if keys != set(by_key) or len(keys) != len(rows):
        raise ValueError('missing or duplicate attempts')
    result = {}
    for kind in g.ADAPTIVE_CASES:
        result[kind] = case = {}
        for arm in ARMS:
            records = [by_key[kind, seed, arm] for seed in BANKS[bank]]
            good = sum(r['status'] == 'ok' for r in records)
            case[arm] = dict(passed=good, failed=len(records)-good,
                             total_s=sum(r['wall_s'] for r in records),
                             median_s=median(r['wall_s'] for r in records) if good == len(records) else None)
    return result


def report(folder, schedule, export=None, reviewer=None):
    plan = json.loads((folder/'plan.json').read_text())
    index = json.loads((folder/'index.json').read_text())
    bank = plan['protocol']['bank']
    if (index['plan'] != sha(folder/'plan.json') or plan['protocol'] != protocol(bank)
            or len(plan['host']['affinity']) != 1 or plan['inputs']['schedule'] != sha(schedule)
            or set(index['fits']) != {name for *_, name in journals(bank)}):
        raise ValueError('incompatible measurement plan')
    reviewer = reviewer or schedule
    replay = dict(measured=sha(schedule), reviewer=sha(reviewer), reader=sha(__file__),
                  index=sha(folder/'index.json'))
    rows, native, estimates = [], {}, {}
    for kind, seed, arm, name in journals(bank):
        path = folder/name
        if inventory(path) != index['fits'][name]:
            raise ValueError(f'changed journal {name}')
        row, values = review(reviewer, path, kind, seed, arm)
        rows.append(row)
        if values:
            estimates[kind, seed, arm] = values
        if arm in NATIVE:
            record = json.loads((path/'fit.json').read_text()).get('native')
            if record:
                native.setdefault((kind, seed), []).append(record)
    for (kind, _), block in native.items():
        g.check_replay(block, g.precision_goals(kind))
    for r in rows:
        key = r['design'], r['seed']
        ref = estimates.get((*key, 'Authored'))
        actual = estimates.get((*key, r['arm']))
        if ref and actual and not functional_agreement(actual, ref):
            r['status'] = 'disagreement'
    result = summarize(rows, bank)
    if export:
        with export.open('x', newline='') as stream:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(stream, fieldnames=['bank', *fields], lineterminator='\n')
            writer.writeheader()
            writer.writerows(dict(bank=bank, **r) for r in rows)
    return dict(replay=replay, cases=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    build = commands.add_parser('build-stan')
    build.add_argument('output', type=Path)
    build.add_argument('--cmdstan', type=Path, required=True)
    build.add_argument('--cxx', default='clang++')
    build.add_argument('--models', nargs='+', choices=(*KNOWN_SCALE, 'grouped_width'), default=KNOWN_SCALE)
    measure = commands.add_parser('run')
    measure.add_argument('--stan', type=Path, required=True)
    measure.add_argument('--provenance', type=Path, required=True)
    measure.add_argument('--bank', choices=BANKS, required=True)
    replay = commands.add_parser('report')
    replay.add_argument('--csv', type=Path)
    replay.add_argument('--reviewer', type=Path,
                        help='separate offline replay build, retaining the original worker digest')
    for sub in (measure, replay):
        sub.add_argument('folder', type=Path)
        sub.add_argument('--schedule', required=True, type=Path)
    args = parser.parse_args()
    if args.action == 'build-stan':
        build_stan(args.output.resolve(), args.cmdstan.resolve(), args.cxx, args.models)
    elif args.action == 'run':
        run(args.folder.resolve(), args.schedule.resolve(), args.stan.resolve(), args.bank, args.provenance)
    else:
        print(json.dumps(report(args.folder.resolve(), args.schedule.resolve(), args.csv, args.reviewer), indent=2))


if __name__ == '__main__':
    main()

"""Recalculate known-scale NUTS results from the per-fit table, without engine installs."""
import csv
import json
import math
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import median

import grouped_engines as e
import grouped_session as g

TABLE = e.ROOT/'grouped-engines.csv'
PHASES = ('setup_s', 'calibration_s', 'jit_s', 'warmup_s', 'sampling_s', 'report_s')
OUTPUTS = ('beta', 'u', 'u2', 'prediction')


@lru_cache(maxsize=32)
def posterior(kind, seed):
    """Use the affine marginal score and total variance, independently of Rust."""
    data = e.fixture(kind, seed)
    score = e.reference(data, 1, 0.)[1]
    var = 1/(score-e.reference(data, 1, 1.)[1])
    beta = var*score
    rows = [(x, y) for x, y, i in zip(data['x'], data['y'], data['group'], strict=True) if i == 2]
    v = data['sigma']**2
    slope = sum(x for x, _ in rows)/(len(rows)+v)
    u = sum(y for _, y in rows)/(len(rows)+v) - beta*slope
    return beta, u, u*u + v/(len(rows)+v) + slope*slope*var, beta*data['x'][0]+u


def validate(row):
    arm, kind, seed = row['arm'], row['design'], int(row['seed'])
    wall = float(row['wall_s'])
    if not math.isfinite(wall) or wall <= 0 or not row['status']:
        raise ValueError('invalid attempt')
    if row['status'].startswith('draw limit exceeded at '):
        forecast = int(row['forecast'])
        if (arm not in e.NATIVE or int(row['draws']) != 0 or forecast <= g.LIMIT
                or row['status'] != f'draw limit exceeded at {forecast}'
                or not 0 <= float(row['calibration_s']) <= wall):
            raise ValueError('inconsistent planning failure')
    if row['status'] != 'ok':
        return
    times = [float(row[k]) for k in PHASES]
    if (not all(x >= 0 for x in times) or not 0 < sum(times) <= wall + 1e-8
            or not all(x > 0 for x in times[3:]) or (times[2] > 0) != arm.startswith('NumPyro')):
        raise ValueError('invalid elapsed time')
    method = row['method']
    marginal = method in (*g.REDUCED, 'integrated')
    draws = int(row['draws'])
    if (not 1024 <= draws <= g.LIMIT or int(row['dimension']) != (1 if marginal else 9)
            or not 4*draws <= int(row['retained_steps']) <= 4*draws*g.MAX_STEPS
            or not 2048 <= int(row['warmup_steps']) <= 2048*g.MAX_STEPS
            or int(row['divergences']) or int(row['saturations'])
            or not 0 < float(row['max_rhat']) <= 1.01
            or not all(200 <= float(row[k]) < math.inf for k in ('min_ess', 'min_mean_ess'))):
        raise ValueError('invalid diagnostic or trajectory summary')
    if arm in e.NATIVE:
        attempts = 4*int(row['looks']) + int(row['warmup_steps']) + int(row['retained_steps'])
        accepted, retries = int(row['accepted']), int(row['retries'])
        if (method not in g.METHODS[arm] or min(accepted, retries) < 0
                or accepted+retries != (attempts if method in g.BOUNDED else 0)
                or (method in g.BOUNDED and not accepted)):
            raise ValueError('native replacement coverage')
    elif (method != ('integrated' if arm.endswith('Integrated') else 'full')
          or not 0 <= float(row['probe_max_error']) <= 1e-8):
        raise ValueError('external target mismatch')
    for key, mu, goal in zip(OUTPUTS, posterior(kind, seed), g.precision_goals(kind), strict=True):
        mcse = float(row[key+'_mcse'])
        if (not math.isclose(mu, float(row[key+'_oracle']), rel_tol=0., abs_tol=1e-12)
                or not 0 < mcse <= goal or not abs(float(row[key])-mu) <= 6*mcse):
            raise ValueError('invalid original-coordinate report')


def read(path=TABLE, *others):
    rows = []
    for file in (path, *others):
        with file.open(newline='') as stream:
            rows.extend(csv.DictReader(stream))
    expected = {(bank, kind, seed, arm) for bank in e.BANKS for kind, seed, arm, _ in e.journals(bank)}
    index = {(r['bank'], r['design'], int(r['seed']), r['arm']): r for r in rows}
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError('incomplete or duplicate grouped engine table')
    for r in rows:
        validate(r)
    return index


def results(index, designs=g.ADAPTIVE_CASES):
    result = {}
    for arm in e.ARMS:
        rows = [r for r in index.values() if r['arm'] == arm and r['design'] in designs]
        ok = [r for r in rows if r['status'] == 'ok']
        result[arm] = record = dict(passed=len(ok), failed=len(rows)-len(ok),
                                    total_s=sum(float(r['wall_s']) for r in rows),
                                    methods=Counter(r['method'] for r in ok))
        if not ok:
            continue
        record['phases_s'] = {k: sum(float(r[k]) for r in ok) for k in PHASES}
        for other in ('Authored', 'Integrated', *e.EXTERNAL):
            ratios = []
            for r in ok:
                ref = index[r['bank'], r['design'], int(r['seed']), other]
                if ref['status'] == 'ok':
                    ratios.append(float(ref['wall_s'])/float(r['wall_s']))
            record[other] = dict(pairs=len(ratios), wins=sum(x > 1 for x in ratios),
                                 median_ratio=median(ratios) if len(ratios) == len(rows) else None)
    return result


if __name__ == '__main__':
    data = read(*map(Path, sys.argv[1:]))
    print(json.dumps(dict(overall=results(data), designs={k: results(data, [k]) for k in g.ADAPTIVE_CASES}),
                     indent=2, allow_nan=False))

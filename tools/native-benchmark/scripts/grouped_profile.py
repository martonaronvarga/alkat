"""Profile the checked marginal target in a disposable, instrumented build."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import grouped_width as w
from three_engine import ROOT, save, sha

TABLE = ROOT/'grouped-profile.csv'
PHASES = ('init', 'sample')
PROOFS = ('unavailable', 'shared', 'margin', 'outside')
OUTCOMES = ('accepted', 'local', 'density', 'coefficient', 'noise', 'intercept', 'chart')
FIELDS = ('calls', 'target_ns', 'live_ns', 'cut_ns', 'chart_ns', 'retry_ns')
ARMS = ('Control', 'Prepared')


def parse(lines):
    bins = {}
    for line in lines:
        tag, phase, proof, reason, *values = line.split()
        if (tag != 'TRACE' or phase not in PHASES or not 0 <= int(proof) < len(PROOFS)
                or not 0 <= int(reason) < len(OUTCOMES)):
            raise ValueError('unknown timing category')
        key = phase, PROOFS[int(proof)], OUTCOMES[int(reason)]
        counts = dict(zip(FIELDS, map(int, values), strict=True))
        check_times(*key, **counts)
        bins.setdefault(key, Counter()).update(counts)
    return bins


def check_times(phase, proof, outcome, calls, target_ns, live_ns, cut_ns, chart_ns, retry_ns):
    if (phase not in PHASES or proof not in PROOFS or outcome not in OUTCOMES or calls <= 0
            or not 0 <= live_ns <= cut_ns or min(chart_ns, retry_ns) < 0
            or target_ns < cut_ns+chart_ns+retry_ns or target_ns == 0
            or (retry_ns > 0) != (outcome != 'accepted')
            or (live_ns > 0) != (proof in ('margin', 'outside'))):
        raise ValueError('inconsistent target times')


def run(folder, schedule, probe, arm):
    """Only keep times for a profile reproducing the plain worker's work and draw bits."""
    if len(os.sched_getaffinity(0)) != 1 or sha(schedule) == sha(probe):
        raise ValueError('use separate builds and pin one CPU')
    folder.mkdir(parents=True, exist_ok=False)
    save(folder/'inputs.json', dict(schedule=sha(schedule), probe=sha(probe), arm=arm))
    for seed in w.ref.CONFIRMATION:
        for case in w.ref.BOUNDS:
            paths = [folder/f'{case}-{seed}-{label}' for label in ('plain', 'profile')]
            for path, worker in zip(paths, (schedule, probe), strict=True):
                w.attempt(SimpleNamespace(candidate=worker, seed=seed), path, case, 'Prepared')
            yield from verify(*paths, case, seed, arm)


def verify(plain, probe, case, seed, arm):
    results = []
    for path in (plain, probe):
        fit = json.loads((path/'fit.json').read_text())['native']
        checks = fit['checks']
        if (fit['method'] != w.ARMS[arm] or not checks[-1]['precise']
                or any(c['status'] != 'Success' or any(c['failures'].values()) for c in checks)):
            raise ValueError('incomplete fit')
        digest = hashlib.sha256()
        for c in checks:
            digest.update((path/f"segment-{c['end']}.bin").read_bytes())
        # Retain all work counts and exclude only elapsed times.
        work = [{k: v for k, v in c['work'].items() if k != 'initialization_s'} for c in checks]
        results.append((work, digest.hexdigest(), [
            {k: c[k] for k in ('end', 'accepted', 'retries', 'estimates', 'tails')} for c in checks
        ]))
    if results[0] != results[1]:
        raise ValueError('instrumentation changed the fit')
    bins = parse((probe/'process/stderr.txt').read_text().splitlines())
    for phase, field in zip(PHASES, ('warmup_steps', 'retained_steps'), strict=True):
        expected = sum(c['work'][field] for c in checks)
        if phase == 'init':
            expected += 4*len(checks)
        if sum(v['calls'] for k, v in bins.items() if k[0] == phase) != expected:
            raise ValueError('profile misses target calls')
    retries = sum(v['calls'] for k, v in bins.items() if k[2] != 'accepted')
    if retries != sum(c['retries'] for c in checks):
        raise ValueError('retry count mismatch')
    for (phase, proof, outcome), counts in sorted(bins.items()):
        yield dict(case=case, seed=seed, arm=arm, phase=phase, proof=proof, outcome=outcome,
                   **counts, draws_sha256=digest.hexdigest())


def report(paths):
    seen, totals, draws = set(), {}, {}
    for path in paths:
        with path.open(newline='') as stream:
            for r in csv.DictReader(stream):
                case, seed, arm = r['case'], int(r['seed']), r['arm']
                phase, proof, outcome = r['phase'], r['proof'], r['outcome']
                counts = {k: int(r[k]) for k in FIELDS}
                check_times(phase, proof, outcome, **counts)
                key = case, seed, arm, phase, proof, outcome
                digest = r['draws_sha256']
                if (key in seen or len(bytes.fromhex(digest)) != 32
                        or draws.setdefault(key[:3], digest) != digest):
                    raise ValueError('duplicate or inconsistent profile')
                seen.add(key)
                b = totals.setdefault(case, {}).setdefault(arm, {}).setdefault(phase, Counter())
                b.update(counts)
                b[proof] += counts['calls']
                if outcome != 'accepted':
                    b['retry_'+outcome] += counts['calls']
    if {k[:4] for k in seen} != {(c, s, a, p) for c in w.ref.BOUNDS for s in w.ref.CONFIRMATION
                                 for a in ARMS for p in PHASES}:
        raise ValueError('incomplete profiles')
    return totals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='command', required=True)
    p = cmd.add_parser('run')
    p.add_argument('folder', type=Path)
    p.add_argument('--schedule', type=Path, required=True)
    p.add_argument('--probe', type=Path, required=True)
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--csv', type=Path, required=True)
    cmd.add_parser('report').add_argument('--csv', nargs='+', type=Path, default=[TABLE])
    args = parser.parse_args()
    if args.command == 'report':
        print(json.dumps(report(args.csv), indent=2))
    else:
        rows = list(run(args.folder, args.schedule.resolve(), args.probe.resolve(), args.arm))
        with args.csv.open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)

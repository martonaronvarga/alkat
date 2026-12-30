"""Sampled-scale grouped fits, numerical references and replay."""
import csv
import json
import math
import os
import random
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import grouped_ceiling as ceiling
import grouped_profile as profile
import grouped_reference as ref
import grouped_width as w


class WidthTests(unittest.TestCase):
    def test_new_width_bank_is_paired_disjoint_and_balanced(self):
        self.assertTrue(set(ref.BOUND_SEEDS).isdisjoint(ref.SEEDS + ref.AXIS_SEEDS))
        with self.assertRaises(ValueError):
            w.experiment(axes=True, bounds=True)
        for case in ref.BOUNDS:
            order = []
            for seed in ref.BOUND_SEEDS:
                full, data = ref.fixture('p16', seed), ref.fixture(case, seed)
                self.assertEqual(full['y'], data['y'])
                self.assertEqual(full['group'], data['group'])
                self.assertEqual([x[:data['P']] for x in full['x']], data['x'])
                arms = [a for c, a, _ in w.blocks(seed) if c == case]
                self.assertCountEqual(arms, w.AXIS_ARMS)
                order.append(arms[0])
            self.assertCountEqual(order, list(w.AXIS_ARMS)*2)

    def test_timing_accounting_excludes_live_time_from_stage_totals(self):
        # Live certification is part of the constrained target. Chart
        # checks and a possible full retry are separate intervals.
        trace = 'TRACE init 2 4 1 101 27 60 10 30'
        bins = profile.parse([trace, trace])
        self.assertEqual(bins['init', 'margin', 'noise']['target_ns'], 202)
        for change in ['TRACE init 2 4 1 99 27 60 10 30', 'TRACE init 1 0 1 101 1 60 10 0',
                       'TRACE sample 2 0 1 101 61 60 10 0', 'TRACE init 2 4 1 101 27 60 10 0',
                       'TRACE init -1 0 1 101 0 60 10 0', 'TRACE unknown 1 0 1 101 0 60 10 0']:
            self.assertRaises(ValueError, profile.parse, [change])

    def test_published_bounds_validate_each_attempt_and_replay_work(self):
        data = w.read(bounds=True)
        report = w.summary(data, ref.BOUNDS)
        self.assertEqual(len(data), len(ref.BOUNDS)*len(ref.BOUND_SEEDS)*len(w.AXIS_ARMS))
        self.assertTrue(all(v['passed'] == v['total'] for v in report.values()))
        self.assertEqual(report['Prepared']['retries'], 0)
        self.assertGreater(report['Control']['retries'], 0)
        for case in ref.BOUNDS:
            for seed in ref.BOUND_SEEDS:
                a, b = [data[case, seed, arm] for arm in profile.ARMS]
                if a['retries'] == b['retries'] == '0':
                    self.assertEqual(a['draws_sha256'], b['draws_sha256'])
        row = data['p16', 561, 'Control']
        self.assertRaises(ValueError, w.validate, dict(row, retries=0), json.loads(row['oracle']))

    def test_attribution_matches_the_earlier_plain_fits(self):
        earlier = w.read(axes=True)
        with profile.TABLE.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        for case in ref.BOUNDS.keys() & ref.AXES.keys():
            for seed in ref.CONFIRMATION:
                fit = earlier[case, seed, 'Prepared']
                bins = [r for r in rows if (r['case'], int(r['seed']), r['arm']) == (case, seed, 'Control')]
                self.assertEqual({r['draws_sha256'] for r in bins}, {fit['draws_sha256']})
                self.assertEqual(sum(int(r['calls']) for r in bins if r['outcome'] != 'accepted'),
                                 int(fit['retries']))
                for phase, steps in [('init', int(fit['warmup_steps'])+4*int(fit['looks'])),
                                     ('sample', int(fit['retained_steps']))]:
                    self.assertEqual(sum(int(r['calls']) for r in bins if r['phase'] == phase), steps)
        self.assertEqual(set(profile.report([profile.TABLE])), set(ref.BOUNDS))
        self.assertRaises(ValueError, profile.report, [])
        self.assertRaises(ValueError, profile.report, [profile.TABLE, profile.TABLE])

    def test_confirmation_designs_hold_common_inputs_fixed(self):
        seed = ref.CONFIRMATION[0]
        base = ref.fixture('base', seed)
        for case in ('p1', 'p4', 'p16'):
            data = ref.fixture(case, seed)
            self.assertEqual(data['y'], base['y'])
            self.assertEqual(data['group'], base['group'])
            p = min(data['P'], base['P'])
            self.assertEqual([x[:p] for x in data['x']], [x[:p] for x in base['x']])
        for case in ('g8', 'g32'):
            data = ref.fixture(case, seed)
            self.assertEqual(data['x'], base['x'])
            self.assertNotEqual(data['group'], base['group'])
        for case in ('n480', 'n1920'):
            data = ref.fixture(case, seed)
            def rows(d, j):
                return [(x, y) for x, y, k in zip(d['x'], d['y'], d['group'], strict=True) if k == j]
            for j in range(1, base['G']+1):
                small, large = sorted((rows(base, j), rows(data, j)), key=len)
                self.assertLess(len(small), len(large))
                self.assertEqual(small, large[:len(small)])

    def test_ceiling_audit_counts_abstentions(self):
        audit = ceiling.report()
        for arm in ceiling.ARMS:
            failures = [seed for seed, cases in audit.items() if cases[arm]['status'] != 'ok']
            self.assertEqual(failures, [] if arm == 'Integrated' else [413, 534])
            for seed in failures:
                row = audit[seed][arm]
                self.assertGreater(int(row['forecast']), ceiling.g.LIMIT)
                self.assertEqual(int(row['draws']), 0)

    def test_normalization_and_every_score_in_both_charts(self):
        for case, (n, g, p) in ref.CASES.items():
            data = ref.fixture(case, 499)
            self.assertEqual(len(data['x']), n)
            self.assertEqual(data['group'][0], 2)
            self.assertEqual(set(data['group']), set(range(1, g+1)))
            counts = [data['group'].count(i+1) for i in range(g)]
            self.assertGreater(len(set(counts)), 1)
            beta = [(i-1)/16 for i in range(p)]
            scales = [-.12, .23]
            v, t = [math.exp(2*z) for z in scales]
            # Complete the full joint square at each intercept's conditional
            # mode. Its volume checks every parameter-dependent normalizer.
            residuals = [y-sum(a*b for a, b in zip(x, beta, strict=True))
                         for x, y in zip(data['x'], data['y'], strict=True)]
            modes, volume = [], 0.
            for j, count in enumerate(counts):
                precision = 1/t+count/v
                modes.append(sum(r for r, k in zip(residuals, data['group']) if k == j+1)/(v*precision))
                volume += .5*math.log(2*math.pi/precision)
            full = ref.probe(data, False, beta+modes+scales)
            self.assertAlmostEqual(full[0]+volume, ref.probe(data, True, beta+scales)[0], delta=1e-9)
            self.assertLess(max(map(abs, full[p+1:-2])), 1e-10)
            for integrated in (True, False):
                point = beta+([] if integrated else [z+.13 for z in modes])+scales
                for j, score in enumerate(ref.probe(data, integrated, point)[1:]):
                    def value(h):
                        q = point.copy()
                        q[j] += h
                        return ref.probe(data, integrated, q)[0]
                    self.assertAlmostEqual(score, (value(1e-5)-value(-1e-5))/2e-5, delta=2e-6)

    def test_independent_estimator_failures(self):
        s = dict(rhat=1., bulk_ess=900., tail_ess=900., mean_ess=900., mean=.2, mcse=.001)
        tail = dict(mean=.00004, mcse=1e-6, rhat=1., ess=2000.)
        t = dict(tail=tail, hits=0, q95=.4, q95_mcse=.003,
                 indicator=dict(mean=.05, mcse=.002, rhat=1., ess=2000.))
        report = dict(estimates=[s]*6, coordinates=[s]*3, tails=t,
                      work=[dict(divergences=0, saturations=0)])
        def status():
            return w.decision(report, 1, [.2]*6+[.00004, .4])
        self.assertEqual(status(), 'ok')
        tail['mcse'] = 3e-6
        self.assertEqual(status(), 'tail')
        tail['mcse'] = 1e-6
        t['indicator']['ess'] = 199
        self.assertEqual(status(), 'indicator')
        t['indicator']['ess'] = 200
        t['q95_mcse'] = .011
        self.assertEqual(status(), 'quantile')
        t['q95_mcse'] = .003
        t['q95'] = .45
        self.assertEqual(status(), 'quantile')
        report['work'][0]['divergences'] = 1
        self.assertEqual(status(), 'trajectory')

    def test_stopping_uses_estimated_tail_and_preserves_terminal_failures(self):
        s = dict(rhat=1., bulk_ess=900., tail_ess=900., mean=.2, mcse=.001)
        tail = dict(mean=.992, mcse=.00049, rhat=1., ess=2000.)
        t = dict(tail=tail, q95=.4, q95_mcse=.003,
                 indicator=dict(mean=.05, mcse=.002, rhat=1., ess=2000.))
        report = dict(estimates=[s]*21, coordinates=[s]*18, tails=t,
                      work=[dict(divergences=0, saturations=0)])
        self.assertEqual(w.stopping(report, 'p16', 1024), 'continue')
        self.assertEqual(w.stopping(report, 'p16', 8192), 'precision')
        tail['mcse'] = .00035
        self.assertEqual(w.stopping(report, 'p16', 2048), 'ok')
        t['q95_mcse'] = .011
        self.assertEqual(w.stopping(report, 'p16', 2048), 'continue')
        t['indicator']['ess'] = 199
        self.assertEqual(w.stopping(report, 'p16', 2048), 'indicator')
        report['work'][0]['saturations'] = 1
        self.assertEqual(w.stopping(report, 'p16', 2048), 'trajectory')

    def test_published_results_and_incomplete_pairs(self):
        data = w.read()
        result = w.summary(data)
        self.assertEqual(len(data), 54)
        self.assertEqual(result['Control']['identical_archives'], 9)
        self.assertTrue(all(v['passed'] == 9 for v in result.values()))
        row = data['one', 501, 'Prepared']
        self.assertEqual(int(row['hits']), 0)
        self.assertGreater(json.loads(row['estimates'])[-2][0], 0.)
        for k, v in [('retries', 17), ('probe_error', 'nan'), ('max_rhat', 1.02), ('tail_ess', 199),
                     ('indicator_mcse', 0), ('divergences', 1), ('warmup_steps', 1), ('wall_s', .001)]:
            self.assertRaises(ValueError, w.validate, dict(row, **{k: v}), json.loads(row['oracle']))
        row['status'] = 'timeout'
        self.assertIsNone(w.summary(data)['Stan']['median_over_prepared'])
        self.assertRaises(ValueError, w.read, (w.TABLE, w.TABLE))
        with tempfile.TemporaryDirectory() as tmp:
            partial = Path(tmp)/'partial.csv'
            with partial.open('w') as stream:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
                writer.writerow(row)
            self.assertRaises(ValueError, w.read, [partial])

    def test_matched_precision_tables_and_horizon_checks(self):
        data = w.read([w.AXIS_TABLE], axes=True)
        self.assertEqual(len(data), len(ref.AXES)*len(ref.AXIS_SEEDS)*len(w.AXIS_ARMS))
        for arm in w.AXIS_ARMS:
            row = data['p16', 523, arm]
            self.assertEqual((row['status'], row['looks'], row['draws']), ('ok', '2', '2048'))
            oracle = json.loads(row['oracle'])
            for key, value in [('looks', 1), ('draws', 1024), ('min_mean_ess', 199),
                               ('max_named_rhat', 1.01)]:
                self.assertRaises(ValueError, w.validate, dict(row, **{key: value}), oracle)
        for case in ref.AXES:
            for seed in ref.AXIS_SEEDS:
                a, b = [data[case, seed, arm] for arm in ('Control', 'Prepared')]
                self.assertEqual(a['draws_sha256'], b['draws_sha256'])
                self.assertEqual(a['retries'], b['retries'])
        row = data['p16', 523, 'Prepared']
        self.assertRaises(ValueError, w.validate, dict(row, retries=int(row['retries'])+1), oracle)
        row['status'] = 'tail'
        self.assertIsNone(w.summary(data, ref.AXES)['Control']['median_over_prepared'])
        self.assertIsNotNone(w.summary(data, ref.AXES, ref.CONFIRMATION)['Control']['median_over_prepared'])

    @unittest.skipUnless(os.environ.get('ALKAT_SCHEDULE'), 'requires the joint schedule binary')
    def test_continuation_replays_chain_order_and_latest_coordinate_window(self):
        args = SimpleNamespace(candidate=Path(os.environ['ALKAT_SCHEDULE']).resolve(), seed=541)
        gen = random.Random(919)
        # Two segments in each chain. A concatenation in file order would
        # change the split diagnostics without changing the mean.
        def segment():
            return b''.join(struct.pack('<9d', *(gen.uniform(-.6, .6) for _ in range(6)),
                                        3., 0., 0.) for _ in range(1024))
        first, last = ([segment() for _ in range(4)] for _ in range(2))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            w.save(folder/'data.json', ref.fixture('p4', args.seed))
            def replay(*ends):
                return w.diagnose(args, folder, 'p4', 'Prepared', ends)
            a, b = [folder/f'segment-{end}.bin' for end in (1024, 2048)]
            a.write_bytes(b''.join(first))
            b.write_bytes(b''.join(last))
            both = replay(1024, 2048)
            for ends in ((), (1024, 1024), (2048, 1024), (1024, 1025), (8193,)):
                self.assertRaises(subprocess.CalledProcessError, replay, *ends)
            a.write_bytes(b''.join(last))
            self.assertEqual(both['coordinates'], replay(1024)['coordinates'])
            b.write_bytes(b''.join(x+y for x, y in zip(first, last, strict=True)))
            merged = replay(2048)
            for key in ('estimates', 'tails'):
                self.assertEqual(both[key], merged[key])

    @unittest.skipUnless(os.environ.get('ALKAT_SCHEDULE'), 'requires the joint schedule binary')
    def test_sampled_scale_recovery_and_slope_tail_against_direct_sums(self):
        worker = Path(os.environ['ALKAT_SCHEDULE']).resolve()
        args = SimpleNamespace(candidate=worker, seed=499)
        data = ref.fixture('four', args.seed)
        gen = random.Random(391)
        # Repeated q vectors exercise both chart transforms and the actual
        # draw mapping. Use centered group residuals, independently of Rust.
        support = [[gen.uniform(-.6, .6) for _ in range(6)] for _ in range(128)]
        groups = [[(x, y) for x, y, k in zip(data['x'], data['y'], data['group']) if k == j+1]
                  for j in range(data['G'])]
        values = []
        for b in support:
            v, t = math.exp(2*b[-2]), math.exp(2*b[-1])
            xx, xy = 1., 0.
            for j, rows in enumerate(groups):
                xs = [x[0] for x, _ in rows]
                rs = [y-sum(a*z for a, z in zip(x[1:], b[1:4])) for x, y in rows]
                n = len(rows)
                mx, mr = sum(xs)/n, sum(rs)/n
                xx += sum((x-mx)**2 for x in xs)/v+n*mx*mx/(v+n*t)
                xy += sum((x-mx)*(r-mr) for x, r in zip(xs, rs))/v+n*mx*mr/(v+n*t)
                if j == 1:
                    var = 1/(1/t+n/v)
                    u = var*n*(mr-b[0]*mx)/v
                    second = u*u+var
            values.append((second, .5*math.erfc((.25-xy/xx)*math.sqrt(xx/2))))
        indices = [gen.randrange(len(support)) for _ in range(4*w.DRAWS)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            w.save(path/'data.json', data)
            raw = path/f'segment-{w.DRAWS}.bin'
            raw.write_bytes(b''.join(struct.pack('<9d', *support[i], 3., 0., 0.) for i in indices))
            report = w.diagnose(args, path, 'four', 'Prepared')
            for j, actual in enumerate((report['estimates'][5]['mean'], report['tails']['tail']['mean'])):
                self.assertAlmostEqual(actual, math.fsum(values[i][j] for i in indices)/len(indices), places=11)
            raw.write_bytes(raw.read_bytes()[:-8])
            self.assertRaises(subprocess.CalledProcessError, w.diagnose, args, path, 'four', 'Prepared')

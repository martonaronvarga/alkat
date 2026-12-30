"""Regression tests for the known-scale NUTS comparison and raw replay."""
import copy
import json
import math
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import grouped_engines as e
import grouped_evidence as evidence
import grouped_session as g
import grouped_speed as speed


class GroupedEngines(unittest.TestCase):
    def test_interleaving_and_integrated_normalizer(self):
        for kind in g.ADAPTIVE_CASES:
            data = e.fixture(kind, 399)
            n, sigma, _ = g.CHOICE_CASES[kind]
            self.assertEqual(data['group'][0], 2)
            self.assertEqual([data['group'].count(i+1) for i in range(8)], n)
            self.assertEqual(data['N'], len(data['y']))
            # Integrate the normalized full joint by evaluating each group's
            # quadratic at its mode and adding the exact Gaussian volume.
            v = sigma*sigma
            for b in (-.25, .5):
                lp = -0.5*((data['N']+9)*math.log(2*math.pi)+b*b) - data['N']*math.log(sigma)
                score = -b
                for i, count in enumerate(n):
                    rows = [(x, y-b*x) for x, y, j in zip(data['x'], data['y'], data['group'])
                            if j == i+1]
                    mode = sum(r for _, r in rows)/(count+v)
                    lp += 0.5*(math.log(2*math.pi*v/(count+v)) - mode**2
                               - sum((r-mode)**2 for _, r in rows)/v)
                    score += sum(x*(r-mode)/v for x, r in rows)
                value, grad = e.reference(data, 1, b)
                self.assertAlmostEqual(value, lp, places=9)
                self.assertAlmostEqual(grad, score, places=10)

    def test_full_probe_score_and_corruption(self):
        data = e.fixture('sparse-tight', 397)
        probes = [e.reference(data, 9, b) for b in (-.25, .5)]
        setup = dict(probes=probes, warmup=2048, warmup_s=.1, warmup_steps=4000,
                     warmup_divergences=8, warmup_saturations=0, jit_s=1.)
        self.assertEqual(e.check_setup(data, 9, setup, True), 0)
        self.assertRaises(ValueError, e.check_setup, data, 9, setup, False)
        self.assertRaises(ValueError, e.check_setup, data, 1, setup, True)
        eps = 1e-4
        # The probe direction moves every free coordinate by the same amount.
        diff = (e.reference(data, 9, .5+eps)[0]-e.reference(data, 9, .5-eps)[0])/(2*eps)
        self.assertAlmostEqual(sum(probes[1][1:]), diff, places=6)
        for error in (1e-7, math.nan):
            altered = copy.deepcopy(setup)
            altered['probes'][0][-1] += error
            self.assertRaises(ValueError, e.check_setup, data, 9, altered, True)

    def test_precision_is_the_only_reason_to_continue(self):
        good = dict(mean=0., mcse=.001, rhat=1., bulk_ess=200., tail_ess=200., mean_ess=200.)
        report = dict(coordinates=[dict(good, rhat=1.01)], estimates=[good.copy() for _ in range(4)],
                      oracle=[0.]*4, work=[dict(divergences=0, saturations=0)])
        self.assertEqual(e.decision(report, g.MCSE, 1024), 'ok')
        for change, expected in ((dict(mean=.007), 'reference'), (dict(mean_ess=199.), 'reference'),
                                 (dict(rhat=1.01), 'estimator'), (dict(tail_ess=199.), 'estimator'),
                                 (dict(mcse=0.), 'estimator'), (dict(mcse=math.nan), 'estimator')):
            report['estimates'][0] = dict(good, **change)
            self.assertEqual(e.decision(report, g.MCSE, 1024), expected)
        report['estimates'][0] = dict(good, mcse=.011)
        self.assertEqual(e.decision(report, g.MCSE, 1024), 'continue')
        self.assertEqual(e.decision(report, g.MCSE, g.LIMIT), 'precision')
        report['coordinates'][0] = None
        self.assertEqual(e.decision(report, g.MCSE, 1024), 'coordinate')
        report['work'][0]['saturations'] = 1
        self.assertEqual(e.decision(report, g.MCSE, 1024), 'trajectory')

    def test_disjoint_complete_banks_and_all_attempt_cost(self):
        seen = set().union(*g.PRECISION_BANKS)
        for bank, seeds in e.BANKS.items():
            self.assertTrue(seen.isdisjoint(seeds))
            seen.update(seeds)
            rows = [dict(design=k, seed=s, arm=a, status='ok', wall_s=1.)
                    for k, s, a, _ in e.journals(bank)]
            self.assertEqual(len(rows), len(seeds)*len(g.ADAPTIVE_CASES)*10)
            self.assertRaises(ValueError, e.summarize, rows[:-1], bank)
            self.assertRaises(ValueError, e.summarize, rows+[rows[0]], bank)
            rows[0].update(status='timeout', wall_s=90.)
            result = e.summarize(rows, bank)['even-loose']['Authored']
            self.assertEqual(result, dict(passed=2, failed=1, total_s=92., median_s=None))

    def test_subprocess_failure_stays_visible(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(e, 'external', side_effect=ValueError('bad probe')):
            path = Path(folder)/'fit'
            e.attempt(None, None, path, 'weak-loose', 399, 'Stan')
            row, values = e.review(None, path, 'weak-loose', 399, 'Stan')
            self.assertIsNone(values)
            self.assertEqual(row['status'], 'process')
            self.assertGreater(row['wall_s'], 0)
            self.assertIn('bad probe', (path/'fit.json').read_text())

    def test_worker_and_provenance_are_sealed_by_role(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('grouped', 'grouped_integrated', 'builds.json', 'renamed-worker'):
                (root/name).write_text(name)
            worker = root/'renamed-worker'
            provenance = root/'schedule'
            provenance.write_text('fixture')
            with (patch.object(e.os, 'sched_getaffinity', return_value={0}),
                  patch.object(e, 'host_metadata', return_value={'affinity': [0]}),
                  patch.object(e, 'journals', return_value=())):
                e.run(root/'run', worker, root, 'paired', provenance)
            inputs = json.loads((root/'run/plan.json').read_text())['inputs']
            self.assertEqual(inputs['schedule'], e.sha(worker))
            self.assertEqual(inputs['provenance'], e.sha(provenance))

    def test_integrated_builds_use_fresh_seeds_and_paired_gates(self):
        self.assertTrue(set(speed.SEEDS).isdisjoint(set().union(*e.BANKS.values())))
        table = speed.read(speed.TABLE)
        self.assertEqual(len(table), 72)
        key = ('even-loose', 451, 'candidate')
        original = table[key]
        table[key] = dict(original, beta='1e12')
        with self.assertRaisesRegex(ValueError, 'disagreement'):
            speed.summary(table)
        table[key] = dict(original, status='timeout')
        result = speed.summary(table)
        self.assertEqual(result['candidate']['passed'], 23)
        self.assertIsNone(result['baseline']['over_candidate'])
        self.assertIsNone(result['stan']['over_candidate'])

    def test_integrated_builds_reject_missing_or_relabelled_measurements(self):
        header, first, *rows = speed.TABLE.read_text().splitlines()
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory)/'data.csv'
            for records in (rows, [first, first, *rows], [first.replace('Integrated', 'Authored'), *rows]):
                table.write_text('\n'.join([header, *records]))
                with self.assertRaises(ValueError):
                    speed.read(table)

    def test_published_comparisons_require_all_pairs(self):
        table = evidence.read(evidence.TABLE)
        self.assertEqual(len(table), 240)
        key = ('paired', 'weak-loose', 401, 'Stan')
        table[key] = dict(table[key], status='timeout')
        result = evidence.results(table)
        self.assertIsNone(result['Integrated']['Stan']['median_ratio'])
        self.assertGreaterEqual(result['Stan']['failed'], 1)

    def test_published_summaries_bind_the_right_target_and_reference(self):
        table = evidence.read(evidence.TABLE)
        for arm, field in (('Stan', 'probe_max_error'), ('Integrated', 'accepted'),
                           ('NumPyroIntegrated', 'u2_oracle'), ('Authored', 'prediction_mcse')):
            row = next(r for r in table.values() if r['arm'] == arm and r['status'] == 'ok')
            with self.subTest(field=field), self.assertRaises(ValueError):
                evidence.validate(dict(row, **{field: '9999'}))


@unittest.skipUnless(os.environ.get('ALKAT_SCHEDULE'), 'requires the joint schedule binary')
class Archive(unittest.TestCase):
    def test_native_ranks_replay_with_the_production_reporter(self):
        # A compensated prediction can split a tie at the median of the
        # rounded, direct formula. Even a very small rank change must be
        # detected when replaying the actual native arithmetic.
        binary = Path(os.environ['ALKAT_SCHEDULE']).resolve()
        kind, seed = 'weak-loose', 401
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'Authored'
            e.attempt(binary, None, path, kind, seed, 'Authored')
            row, _ = e.review(binary, path, kind, seed, 'Authored')
            self.assertEqual(row['status'], 'ok')
            v = json.loads((path/'fit.json').read_text())['native']
            ends = [s['end'] for s in v['checks']]
            reports = [e.diagnose(binary, path, kind, seed, v['method'], ends[:i+1])
                       for i in range(len(ends))]
            e.verify_native(v, reports)
            prediction = reports[-1]['estimates'][3]
            prediction['rhat'] = math.nextafter(prediction['rhat'], math.inf)
            self.assertRaises(ValueError, e.verify_native, v, reports)

    def test_real_reporter_and_incomplete_archive(self):
        binary = Path(os.environ['ALKAT_SCHEDULE']).resolve()
        kind, seed = 'weak-loose', 398
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'Integrated'
            e.attempt(binary, None, path, kind, seed, 'Integrated')
            row, estimates = e.review(binary, path, kind, seed, 'Integrated')
            self.assertEqual(row['status'], 'ok')
            self.assertEqual(len(estimates), 4)
            self.assertGreater(row['accepted'], 0)
            self.assertEqual(row['calibration_s'], 0.)
            raw = path/'segment-1024.bin'
            content = raw.read_bytes()
            for corrupt in (content[:-8], struct.pack('<d', math.inf)+content[8:],
                            content[:8]+struct.pack('<d', 256.)+content[16:]):
                raw.write_bytes(corrupt)
                self.assertRaises(subprocess.CalledProcessError, e.diagnose,
                                  binary, path, kind, seed, 1, [1024])

    def test_second_moment_keeps_conditional_variance_across_segments(self):
        binary = Path(os.environ['ALKAT_SCHEDULE']).resolve()
        data = e.fixture('even-loose', 398)
        group = [(x, y) for x, y, i in zip(data['x'], data['y'], data['group']) if i == 2]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            total = []
            for block in (1, 2):
                beta = [math.sin(i*1.35+block) for i in range(128)]
                total.extend(beta)
                (path/f'segment-{32*block}.bin').write_bytes(
                    b''.join(struct.pack('<4d', b, 5., 0., 0.) for b in beta))
            report = e.diagnose(binary, path, 'even-loose', 398, 1, [32, 64])
            expected = sum((sum(y-x*b for x, y in group)/28)**2 + 4/28 for b in total)/len(total)
            self.assertAlmostEqual(report['estimates'][2]['mean'], expected)
            self.assertEqual([s['retained_steps'] for s in report['work']], [640, 640])

    def test_window_does_not_hide_earlier_divergence(self):
        binary = Path(os.environ['ALKAT_SCHEDULE']).resolve()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with (path/'segment-2049.bin').open('wb') as stream:
                for c in range(4):
                    stream.write(struct.pack('<4d', 100., 2., c == 0, 0.))
                    for i in range(2048):
                        stream.write(struct.pack('<4d', math.sin(i+c), 2., 0., 0.))
            r = e.diagnose(binary, path, 'even-loose', 398, 1, [2049])
            self.assertLess(abs(r['coordinates'][0]['mean']), .001)
            self.assertGreater(r['estimates'][0]['mean'], .04)
            self.assertEqual(e.decision(r, g.MCSE, 2049), 'trajectory')


if __name__ == '__main__':
    unittest.main()

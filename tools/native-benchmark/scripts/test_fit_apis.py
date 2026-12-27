import json
import math
from pathlib import Path
import tempfile
import unittest

import fit_apis as bench


class FitApiTests(unittest.TestCase):
    def test_quadrature_requires_convergence_and_independent_agreement(self):
        models = [dict(terms=t, log_bf=0., order_difference=1e-11) for t in bench.TERMS]

        def verify():
            text = json.dumps(dict(bank='balanced', draws=0, seed=None, models=models, seconds=.1))
            return bench.bank_result('balanced', None, text, [0.] * 10)

        self.assertTrue(verify()['passed'])
        models[0]['log_bf'] = 1e-7
        self.assertFalse(verify()['passed'])
        models[0]['order_difference'] = 1e-7
        with self.assertRaises(ValueError):
            verify()

    def test_require_complete_finite_banks_and_all_contrasts(self):
        truth = list(range(10))
        exact = bench.check_bank(truth, truth)
        self.assertTrue(exact['passed'])
        self.assertEqual(exact['log_contrasts'], [1.] * 4)
        for invalid in [truth[:-1], [math.nan] + truth[1:]]:
            with self.assertRaises(ValueError):
                bench.check_bank(invalid, truth)
        changed = truth.copy()
        changed[2] += 4.
        changed[3] -= 4.
        # Both marginals separately clear five SE. Independent contrast fails.
        self.assertFalse(bench.check_bank(changed, truth, [1.] * 10)['passed'])
        self.assertTrue(bench.check_bank(changed, truth, [1.] * 10, shared=True)['passed'])
        self.assertFalse(bench.check_bank(truth, truth, [-1.] * 10)['passed'])

    def test_check_model_identities_and_weight_quality_before_timing(self):
        models = [dict(terms=t, log_bf=0., mcse=.001, ess=2000., max_weight=.001)
                  for t in bench.TERMS]

        def verify():
            text = json.dumps(dict(bank='shared', draws=100000, models=models, seconds=.1))
            return bench.bank_result('shared', None, text, [0.] * 10)

        self.assertTrue(verify()['passed'])
        models.reverse()
        with self.assertRaises(ValueError):
            verify()
        models.reverse()
        models[0]['ess'] = 999
        with self.assertRaises(ValueError):
            verify()

    def test_duplicate_failed_or_missing_rounds_withhold_comparisons(self):
        cases = {'normal': ['batch', 'stan']}
        runs = [dict(case='normal', engine=engine, round=i, passed=True, wall_seconds=s)
                for engine, s in [('batch', 1), ('stan', 3)] for i in range(2)]

        def result(rows):
            return bench.summarize(rows, cases, 2)['normal']['stan']

        self.assertEqual(result(runs)['seconds_over_batch'], 3.)
        self.assertNotIn('wall_seconds', result(runs[:-1]))
        self.assertNotIn('wall_seconds', result(runs[:-1] + [runs[-2]]))
        runs[0]['passed'] = False
        self.assertNotIn('seconds_over_batch', result(runs))

    def test_single_complete_cmdstan_result(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/'result.csv'
            p.write_text('# metadata\nlp__,beta.1\n-1,.25\n# time\n')
            self.assertEqual(bench.parse_csv(p)['beta.1'], .25)
            for body in ('', '1\n', '1,2,3\n', '1,2\n3,4\n'):
                p.write_text('a,b\n' + body)
                with self.assertRaises(ValueError):
                    bench.parse_csv(p)

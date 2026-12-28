import unittest
import json
from unittest.mock import patch
import numpy as np
from scipy import stats
from extended.planning import repeat_scenarios,choose_repeats


class PlanningTests(unittest.TestCase):
    def test_nonfinite_library_tail_probabilities_have_a_checked_fallback(self):
        x=np.array([[.007,0,.002],[.007,0,.003],[.004,.001,0]])
        with patch('extended.planning.stats.nct.sf',return_value=float('nan')):
            rows=repeat_scenarios(x,.005,tests=6)
        json.dumps(rows,allow_nan=False)
        self.assertTrue(all(0<=r['power_at_margin']<=1 for r in rows))
        self.assertTrue(all(r['power_method']=='normal_chi_square_quadrature' for r in rows))

    def test_quadrature_matches_independent_library_values(self):
        from extended.planning import two_sided_power
        critical=float(stats.t.ppf(.975,7))
        for nc in [0.,1.,3.,7.,-3.]:
            expected=float(stats.nct.sf(critical,7,nc)+stats.nct.cdf(-critical,7,nc))
            with patch('extended.planning.stats.nct.sf',return_value=float('nan')):
                actual=two_sided_power(critical,7,nc)
            self.assertAlmostEqual(actual['power'],expected,places=8)
            self.assertLess(actual['numerical_error'],1e-8)

    def test_noise_and_margin_change_required_precision(self):
        x=np.array([[.1,.12,.08],[-.1,-.08,-.12],[.2,.22,.18]])
        a=repeat_scenarios(x,.1,tests=6)
        b=repeat_scenarios(x,.01,tests=6)
        self.assertGreater(a[0]['power_at_margin'],b[0]['power_at_margin'])
        self.assertLess(a[-1]['halfwidth95'],a[0]['halfwidth95'])

    def test_zero_variability_does_not_prove_adequate_power(self):
        rows=repeat_scenarios(np.zeros((3,3)),.005,tests=6)
        self.assertTrue(all(r['power_at_margin'] is None for r in rows))
        selected=choose_repeats([rows])
        self.assertFalse(selected['planning_goals_met'])
        self.assertGreaterEqual(selected['splits'],6)

    def test_selection_never_counts_seeds_as_independent_splits(self):
        rows=repeat_scenarios(np.array([[1,1,1],[2,2,2],[3,3,3]])*.001,.1,tests=6)
        choice=choose_repeats([rows])
        self.assertEqual(choice['splits'],6)
        self.assertEqual(choice['seeds'],3)


if __name__=='__main__':
    unittest.main()

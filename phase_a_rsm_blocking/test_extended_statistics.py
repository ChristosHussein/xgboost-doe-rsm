import unittest
import numpy as np
from scipy import stats
from extended_statistics import variance_components, paired_comparison, holm, convergence_at_time, target_attainment


class ExtendedStatisticsTests(unittest.TestCase):
    def test_variance_decomposition_recovers_balanced_fixture(self):
        y = np.arange(6)[:, None]+np.asarray([-.2, -.1, 0, .1, .2])
        result = variance_components(y)
        self.assertAlmostEqual(result['search_model_variance'], .025)
        self.assertEqual(result['inference_df'], 5)
        self.assertAlmostEqual(result['split_variance']+.025/5, np.var(y.mean(axis=1), ddof=1))

    def test_paired_tests_use_six_split_means_not_thirty_cells(self):
        a = np.ones((6, 5))
        b = a-np.asarray([.001, .002, .003, .004, .005, .006])[:, None]
        result = paired_comparison(a, b, baseline_development_loss=1, bootstrap_resamples=100)
        self.assertEqual(result['inference_df'], 5)
        self.assertAlmostEqual(result['paired_t_p'], stats.ttest_rel(a.mean(axis=1), b.mean(axis=1)).pvalue)
        self.assertTrue(result['tost']['0.01']['equivalent_unadjusted'])

    def test_degenerate_differences_are_not_reported_as_successful_tost(self):
        result = paired_comparison(np.ones((6, 5)), np.ones((6, 5)), baseline_development_loss=1)
        self.assertIsNone(result['paired_t_p'])
        self.assertEqual(result['tost'], {})

    def test_multiplicity_and_censoring(self):
        np.testing.assert_allclose(holm([.01, .04, .03]), [.03, .06, .06])
        rows = [dict(eval_index=1, cumulative_wall_clock_sec=2, incumbent_best_val_loss=.5),
                dict(eval_index=2, cumulative_wall_clock_sec=5, incumbent_best_val_loss=.3)]
        self.assertEqual(convergence_at_time(rows, [1, 2, 4, 5]), [None, .5, .5, .3])
        self.assertFalse(target_attainment(rows, .2)['reached'])
        self.assertEqual(target_attainment(rows, .4)['evaluations'], 2)


if __name__ == '__main__':
    unittest.main()

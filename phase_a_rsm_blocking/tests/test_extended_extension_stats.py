import unittest
import numpy as np
from sklearn.metrics import f1_score

from extended.extension_stats import (
    apply_primary_family_holm,
    calibrate_crossed_inference,
    combined_task_inference,
    crossed_anova_decomposition,
    paired_final_sample_bootstrap,
)


class ExtensionStatsTests(unittest.TestCase):
    def test_crossed_anova_recovers_pure_model_vs_optimizer_variance(self):
        rng = np.random.default_rng(123)
        # Pure model-schedule effect (zero optimizer variance, tiny noise)
        p, o, m = 4, 20, 3
        mod_eff = rng.normal(0.0, 0.2, size=(p, 1, m))
        noise = rng.normal(0.0, 0.005, size=(p, o, m))
        mat = -0.05 + mod_eff + noise
        dec = crossed_anova_decomposition(mat)
        self.assertGreater(dec['var_model_schedule'], 50.0 * dec['var_interaction'])
        self.assertLess(dec['var_optimizer'], 1e-4)
        self.assertGreater(dec['se_crossed_conditional'], 0.0)
        self.assertIsNotNone(dec['se_partition_cluster'])

    def test_classification_and_regression_bootstrap_exact_match(self):
        rng = np.random.default_rng(456)
        n = 120
        y_cls = rng.integers(0, 2, size=n)
        pa = y_cls.copy()
        pp = y_cls.copy()
        pa[rng.choice(n, 15, replace=False)] ^= 1
        pp[rng.choice(n, 25, replace=False)] ^= 1
        preds_a = np.vstack([pa, pa])
        preds_p = np.vstack([pp, pp])

        expected = (1.0 - f1_score(y_cls, pa, average='macro', labels=[0, 1])) - (
            1.0 - f1_score(y_cls, pp, average='macro', labels=[0, 1])
        )
        res_row = paired_final_sample_bootstrap(
            y_cls, preds_a, preds_p, task='classification', resamples=200, seed=77,
        )
        self.assertAlmostEqual(res_row['observed_mean_difference'], expected, places=12)
        self.assertGreater(res_row['se_final_sample'], 0.0)
        self.assertEqual(res_row['resampling_unit_policy'], 'paired_rows')

        # Grouped classification bootstrap
        groups = np.repeat(np.arange(40), 3)
        res_grp = paired_final_sample_bootstrap(
            y_cls, preds_a, preds_p, task='classification', groups=groups, resamples=100, seed=77,
        )
        self.assertEqual(res_grp['resampling_units'], 40)
        self.assertEqual(res_grp['resampling_unit_policy'], 'exact_feature_groups')

        # Block regression bootstrap (e.g., 24h blocks)
        y_reg = rng.normal(10.0, 2.0, size=96)
        ra = np.vstack([y_reg + rng.normal(0.0, 0.5, size=96), y_reg + rng.normal(0.0, 0.5, size=96)])
        rp = np.vstack([y_reg + rng.normal(0.0, 0.8, size=96), y_reg + rng.normal(0.0, 0.8, size=96)])
        res_blk = paired_final_sample_bootstrap(
            y_reg, ra, rp, task='regression', block_size=24, resamples=200, seed=88,
        )
        self.assertEqual(res_blk['resampling_units'], 4)
        self.assertEqual(res_blk['resampling_unit_policy'], 'contiguous_blocks_24')
        self.assertLess(res_blk['observed_mean_difference'], 0.0)

    def test_holm_and_verdict_distinctions(self):
        # Construct 4 clear tasks covering all distinct scientific verdicts
        def _mk(mean, se_s, se_f, margin):
            c = dict(mean_difference=mean, se_crossed_conditional=se_s, effective_df_crossed=20.0)
            f = dict(se_final_sample=se_f, bootstrap_ci95=[mean - 1.96 * se_f, mean + 1.96 * se_f], resampling_units=500)
            return combined_task_inference(c, f, practical_margin=margin)

        tasks = {
            't_meaningful': _mk(-0.08, 0.004, 0.004, 0.02),
            't_equiv': _mk(0.001, 0.003, 0.003, 0.02),
            't_inconclusive': _mk(-0.005, 0.02, 0.02, 0.02),
            't_sig_tiny': _mk(-0.008, 0.001, 0.001, 0.02),
        }
        adj = apply_primary_family_holm(tasks)
        self.assertEqual(adj['t_meaningful']['verdict'], 'MEANINGFUL_DIFFERENCE')
        self.assertEqual(adj['t_equiv']['verdict'], 'PRACTICALLY_EQUIVALENT')
        self.assertEqual(adj['t_inconclusive']['verdict'], 'INCONCLUSIVE_INSUFFICIENT_PRECISION')
        self.assertEqual(adj['t_sig_tiny']['verdict'], 'STATISTICALLY_SIGNIFICANT_WITHIN_MARGIN')

    def test_synthetic_inference_calibration(self):
        cal = calibrate_crossed_inference(trials=200, seed=20261119)
        null = cal['scenarios']['null_zero']
        alt = cal['scenarios']['nonzero_two_margins']
        self.assertLessEqual(null['diff_rejection_rate'], 0.12)
        self.assertGreaterEqual(null['ci95_empirical_coverage'], 0.88)
        self.assertGreaterEqual(alt['diff_rejection_rate'], 0.90)
        self.assertLessEqual(alt['tost_equivalence_rate'], 0.05)


if __name__ == '__main__':
    unittest.main()

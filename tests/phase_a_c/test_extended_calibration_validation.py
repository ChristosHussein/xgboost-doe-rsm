"""Unit tests for the expanded post-release statistical calibration suite."""
import unittest

from extended.extension_calibration_validation import run_expanded_calibration


class TestExpandedCalibration(unittest.TestCase):
    def test_small_trial_smoke_and_metadata(self):
        res = run_expanded_calibration(trials=60, seed=12345)
        self.assertEqual(res['status'], 'POST_RELEASE_METHODOLOGICAL_VALIDATION')
        self.assertFalse(res['replaces_prerelease_calibration'])
        self.assertTrue(res['synthetic_only'])
        self.assertFalse(res['final_outcomes_accessed'])
        self.assertEqual(res['trials_per_scenario'], 60)
        for key in (
            'null_zero',
            'margin_boundary',
            'nonzero_two_margins',
            'model_schedule_dominated',
            'heavy_tailed_t3',
            'heteroscedastic_cells',
            'partition_overlap_shift',
            'temporal_ar1_block24',
            'small_sample_qsar_like',
        ):
            self.assertIn(key, res['scenarios'])
            self.assertEqual(res['scenarios'][key]['ci95_coverage_unconditional']['trials'], 60)
        self.assertIn('global_null_diff_fwer', res['holm_4task_family'])
        self.assertIn('boundary_tost_fwer', res['holm_4task_family'])


if __name__ == '__main__':
    unittest.main()

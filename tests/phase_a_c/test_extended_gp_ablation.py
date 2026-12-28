"""Unit tests for the 2x2 factorial GP stabilization ablation and bound-independent diagnostics."""
import tempfile
import unittest
from pathlib import Path

from extended.extension_gp_ablation import (
    default_ablation_protocol,
    factorial_effects,
    run_ablation,
)
from extended.models import make_gp_regressor


class TestGpAblation(unittest.TestCase):
    def test_make_gp_regressor_four_variants(self):
        leg = make_gp_regressor(7, 'legacy')
        bnd = make_gp_regressor(7, 'bounds_only')
        rst = make_gp_regressor(7, 'restarts_only')
        stb = make_gp_regressor(7, 'stabilized')
        self.assertEqual(leg.n_restarts_optimizer, 0)
        self.assertEqual(bnd.n_restarts_optimizer, 0)
        self.assertEqual(rst.n_restarts_optimizer, 2)
        self.assertEqual(stb.n_restarts_optimizer, 2)
        self.assertEqual(leg.kernel.k1.k2.length_scale_bounds, (1e-5, 1e5))
        self.assertEqual(rst.kernel.k1.k2.length_scale_bounds, (1e-5, 1e5))
        self.assertEqual(bnd.kernel.k1.k2.length_scale_bounds, (0.1, 1e3))
        self.assertEqual(stb.kernel.k1.k2.length_scale_bounds, (0.1, 1e3))

    def test_factorial_effects_exact_recovery(self):
        # True model: y = 10 - 4*B - 2*R + 1*(B*R)
        recs = {
            'legacy': [{'x': 10.0}, {'x': 10.0}, {'x': 10.0}],
            'bounds_only': [{'x': 6.0}, {'x': 6.0}, {'x': 6.0}],
            'restarts_only': [{'x': 8.0}, {'x': 8.0}, {'x': 8.0}],
            'stabilized': [{'x': 5.0}, {'x': 5.0}, {'x': 5.0}],
        }
        eff = factorial_effects(recs, 'x')
        # Main effect Bounds = 0.5*((6-10) + (5-8)) = -3.5; Restarts = 0.5*((8-10)+(5-6)) = -1.5; Int = (5-6)-(8-10) = +1.0
        self.assertAlmostEqual(eff['main_effect_bounds']['mean'], -3.5)
        self.assertAlmostEqual(eff['main_effect_restarts']['mean'], -1.5)
        self.assertAlmostEqual(eff['interaction_bounds_x_restarts']['mean'], 1.0)
        self.assertAlmostEqual(eff['stabilized_minus_legacy']['mean'], -5.0)

    def test_smoke_ablation_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / 'gp_ablation_smoke.json'
            proto = default_ablation_protocol('smoke')
            res = run_ablation(out, proto, workers=1)
            self.assertEqual(res['status'], 'GP_ABLATION_COMPLETE')
            self.assertTrue(res['synthetic_only'])
            self.assertFalse(res['final_outcomes_accessed'])
            self.assertEqual(res['instance_count'], 4)
            self.assertLessEqual(res['max_oracle_shap_discrepancy'], 1e-10)
            for arm in ('legacy', 'bounds_only', 'restarts_only', 'stabilized'):
                self.assertIn(arm, res['length_scale_diagnostics'])
                self.assertEqual(len(res['records_by_arm'][arm][0]['fitted_length_scales']), 4)


if __name__ == '__main__':
    unittest.main()

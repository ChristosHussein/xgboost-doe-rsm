import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from extended.explanations import coalition_attributions, sensitivity_indices
from extended.extension_oracles import (
    INTERIOR_CENTER,
    ORACLE_CASES,
    default_oracle_protocol,
    oracle,
    oracle_indices,
    oracle_minimum,
    oracle_shap,
    run_oracle_suite,
)


class ExtendedOracleMechanismTests(unittest.TestCase):
    def test_interior_shifted_shap_and_sobol_match_exact_coalitions_and_mc(self):
        rng = np.random.default_rng(7)
        bg = rng.uniform(-1.0, 1.0, (12, 4))
        q = rng.uniform(-1.0, 1.0, (8, 4))
        phi, inter = oracle_shap('interior_shifted', bg, q)
        exact = coalition_attributions(lambda x: oracle('interior_shifted', x), bg, q)
        np.testing.assert_allclose(exact.raw_shap_values, phi, atol=1e-10)
        np.testing.assert_allclose(exact.raw_interaction_values, inter, atol=1e-10)

        truth = oracle_indices('interior_shifted')
        est = sensitivity_indices(lambda x: oracle('interior_shifted', x), seed=19, n=4096)
        np.testing.assert_allclose(est['first_order'], truth['first_order'], atol=0.02)
        np.testing.assert_allclose(est['total_order'], truth['total_order'], atol=0.02)
        self.assertGreater(truth['total_order'][0], truth['first_order'][0])
        self.assertGreater(truth['total_order'][2], truth['first_order'][2])

    def test_analytic_oracle_minima_are_valid_lower_bounds(self):
        rng = np.random.default_rng(101)
        pts = rng.uniform(-1.0, 1.0, (10000, 4))
        pts[:, 1] = (rng.integers(3, 10, 10000) - 6) / 3.0
        for case in ORACLE_CASES:
            f_star = oracle_minimum(case)
            self.assertGreaterEqual(float(np.min(oracle(case, pts))), f_star - 1e-12)
        # Interior optimum achieved strictly at INTERIOR_CENTER
        self.assertAlmostEqual(float(oracle('interior_shifted', [INTERIOR_CENTER])[0]), 2.0, places=12)

    def test_smoke_suite_preserves_shared_starts_zero_noiseless_optimism_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'dev_oracles'
            proto = default_oracle_protocol('smoke', 'development')
            res = run_oracle_suite(root, proto, resume=False)
            self.assertEqual(res['status'], 'ORACLE_MECHANISMS_COMPLETE')
            self.assertTrue(res['synthetic_only'])
            self.assertFalse(res['final_outcomes_accessed'])

            # Check exact shared 28-point starts within each geometry and zero optimism when noiseless
            for case in proto['cases']:
                for regime in proto['noise_regimes']:
                    recs = {
                        r['method']: r for r in res['records']
                        if r['case'] == case and r['noise_regime'] == regime and r['repeat'] == 0
                    }
                    ccd_cp28 = [recs[m]['checkpoint_selections'][0]['true_selected_loss']
                                for m in ('Planned_CCD', 'Sequential_CCD_GP', 'Random_Pool_CCD')]
                    self.assertEqual(len(set(ccd_cp28)), 1)
                    lhs_cp28 = [recs[m]['checkpoint_selections'][0]['true_selected_loss']
                                for m in ('Planned_LHS', 'Sequential_LHS_GP')]
                    self.assertEqual(len(set(lhs_cp28)), 1)
                    if regime == 'noiseless':
                        for r in recs.values():
                            for sel in r['checkpoint_selections']:
                                self.assertAlmostEqual(sel['selection_optimism'], 0.0, places=12)

            # Resume replays cleanly without changing records; changed protocol fails closed
            res_again = run_oracle_suite(root, proto, resume=True)
            self.assertEqual(res_again['records'], res['records'])
            bad_proto = dict(proto, repeats=2)
            with self.assertRaisesRegex(ValueError, 'contract changed'):
                run_oracle_suite(root, bad_proto, resume=True)

            # Development and confirmation groups use distinct master seeds
            self.assertNotEqual(
                default_oracle_protocol('smoke', 'development')['master_seed'],
                default_oracle_protocol('smoke', 'confirmation')['master_seed'],
            )

            # Oracle comparison report synthesizes legacy vs stabilized cleanly
            from extended.extension_oracle_report import build_oracle_comparison_report
            stab_dir = Path(tmp) / 'dev_oracles_stab'
            proto_stab = default_oracle_protocol('smoke', 'development', gp_variant='stabilized')
            run_oracle_suite(stab_dir, proto_stab, resume=False)
            rep = build_oracle_comparison_report(root, dev_stabilized_dir=stab_dir)
            self.assertEqual(set(rep['suites'].keys()), {'dev_legacy', 'dev_stabilized'})
            self.assertIn(rep['development_gp_engineering_comparison']['selected_variant'], {'legacy', 'stabilized'})


if __name__ == '__main__':
    unittest.main()

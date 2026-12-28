import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from extended.common import atomic_json, digest
from extended.extension_allocation import (
    _candidate_allocations,
    _crossed_variance_decomposition,
    _finite_sample_bootstrap_se,
    _load_verified_pilot_run,
    main,
)


class ExtensionAllocationTests(unittest.TestCase):
    def test_crossed_variance_decomposition_exact_additive_and_interaction(self):
        # Purely additive: opt effects [-2, -1, 1, 2], mod effects [-3, 3], zero interaction
        cells = []
        opt_eff = [-2.0, -1.0, 1.0, 2.0]
        mod_eff = [-3.0, 3.0]
        for o, oe in enumerate(opt_eff):
            for m, me in enumerate(mod_eff):
                cells.append(dict(optimizer_id=o, model_schedule_id=m, adaptive_minus_planned=oe + me))
        d = _crossed_variance_decomposition(cells)
        self.assertAlmostEqual(d['mean_diff'], 0.0, places=12)
        self.assertAlmostEqual(d['var_interaction'], 0.0, places=12)
        # Sample variance of [-2, -1, 1, 2] = (4+1+1+4)/3 = 10/3
        self.assertAlmostEqual(d['var_optimizer'], 10.0 / 3.0, places=12)
        # Sample variance of [-3, 3] = (9+9)/1 = 18.0
        self.assertAlmostEqual(d['var_model_schedule'], 18.0, places=12)

        with self.assertRaises(ValueError):
            _crossed_variance_decomposition([dict(optimizer_id=0, model_schedule_id=0, adaptive_minus_planned=1.0)])

    def test_finite_sample_bootstrap_zero_when_identical_and_block24h_for_chronological(self):
        y = np.arange(96, dtype=float)
        # Identical predictions -> zero SE
        recs_same = []
        for method in ('Planned_CCD', 'Sequential_CCD_GP'):
            recs_same.append(dict(
                optimizer_id=0, model_schedule_id=0, method_id=method, checkpoint_evaluations=56,
                labels=y.tolist(), predictions=(y + 1.0).tolist(), assessment_loss=1.0,
            ))
        b_same = _finite_sample_bootstrap_se(recs_same, 56, 'regression', True, n_resamples=50, seed=1)
        self.assertEqual(b_same['row_bootstrap_se_pilot'], 0.0)
        self.assertEqual(b_same['block24h_bootstrap_se_pilot'], 0.0)

        # Varying predictions across blocks -> positive SE
        err_p = np.where((np.arange(96) // 24) % 2 == 0, 1.0, 3.0)
        err_a = np.where((np.arange(96) // 24) % 2 == 0, 3.0, 1.0)
        recs_diff = [
            dict(optimizer_id=0, model_schedule_id=0, method_id='Planned_CCD', checkpoint_evaluations=56,
                 labels=y.tolist(), predictions=(y + err_p).tolist(),
                 assessment_loss=float(np.sqrt(np.mean(err_p**2)))),
            dict(optimizer_id=0, model_schedule_id=0, method_id='Sequential_CCD_GP', checkpoint_evaluations=56,
                 labels=y.tolist(), predictions=(y + err_a).tolist(),
                 assessment_loss=float(np.sqrt(np.mean(err_a**2)))),
        ]
        b_diff = _finite_sample_bootstrap_se(recs_diff, 56, 'regression', True, n_resamples=80, seed=2)
        self.assertGreater(b_diff['row_bootstrap_se_pilot'], 0.0)
        self.assertGreater(b_diff['block24h_bootstrap_se_pilot'], b_diff['row_bootstrap_se_pilot'])

    def test_candidate_allocations_fit_accounting_and_runtime_monotonicity(self):
        range_stub = {
            '0_28': dict(seconds_per_physical_evaluation=1.0, mean_proposal_seconds_per_step=0.0),
            '28_56': dict(seconds_per_physical_evaluation=1.0, mean_proposal_seconds_per_step=0.02),
            '56_112': dict(seconds_per_physical_evaluation=1.0, mean_proposal_seconds_per_step=0.04),
        }
        probe_costs = {
            'ds1': dict(
                methods={'Planned_CCD': range_stub, 'Sequential_CCD_GP': range_stub},
                calibration_total_seconds=10.0,
                assessment_total_seconds=2.0,
                assessment_fits=4,
                capacity_300_to_100_ratio=2.0,
            ),
        }
        precision = {
            'ds1': dict(
                practical_margin=0.05,
                crossed_variance_pooled=dict(
                    var_optimizer=0.01, var_model_schedule=0.005,
                    var_interaction=0.002, between_partition_variance=0.001,
                ),
                finite_sample_precision=dict(
                    conservative_se_final_holdout=0.01,
                    finite_sample_floor_exceeds_margin=False,
                ),
            ),
        }
        rows = _candidate_allocations(
            probe_costs, precision, overhead_multiplier=1.2,
            remaining_ceiling_hours=335.0, nominal_target_hours=240.0, datasets=['ds1'],
        )
        self.assertEqual(len(rows), 16)  # 2 budgets x 2 partitions x 2 optimizers x 2 schedules
        # Check P=4, O=20, M=2, max_evals=56 exact fit math:
        c56 = next(r for r in rows if r['allocation']['partitions'] == 4
                   and r['allocation']['optimizer_ids'] == 20
                   and r['allocation']['model_schedules'] == 2
                   and r['allocation']['max_evaluations'] == 56)
        # Logical: 2 * 4 * 20 * 2 * 56 * 5 = 89,600
        self.assertEqual(c56['fits']['logical_search_fits'], 89600)
        # Physical: shared init (4*2*28*5=1120) + cont (2*4*20*2*28*5=44800) + cal (4*30=120) + assess (2*4*20*2*2=640)
        self.assertEqual(c56['fits']['physical_primary_fits'], 1120 + 44800 + 120 + 640)

        c112 = next(r for r in rows if r['allocation']['partitions'] == 4
                    and r['allocation']['optimizer_ids'] == 20
                    and r['allocation']['model_schedules'] == 2
                    and r['allocation']['max_evaluations'] == 112)
        self.assertGreater(
            c112['measured_primary_runtime_hours']['overhead_adjusted_nominal_hours'],
            c56['measured_primary_runtime_hours']['overhead_adjusted_nominal_hours'],
        )

    def test_refuses_source_output_overwrite_and_unverified_pilot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilot_a = root / 'pilot_a'
            pilot_b = root / 'pilot_b'
            pilot_a.mkdir(); pilot_b.mkdir()
            with self.assertRaisesRegex(ValueError, 'inside a pilot source'):
                main(['--crossed-pilot', str(pilot_a), '--runtime-probe', str(pilot_b),
                      '--output', str(pilot_a / 'out.json')])
            existing = root / 'existing.json'
            existing.write_text('{}', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                main(['--crossed-pilot', str(pilot_a), '--runtime-probe', str(pilot_b),
                      '--output', str(existing)])
            # Unverified state in status.json must fail closed
            (pilot_a / 'campaign').mkdir()
            atomic_json(pilot_a / 'status.json', dict(state='RUNNING'))
            atomic_json(pilot_a / 'campaign' / 'source_freeze.json', dict(protocol=dict(use='DEVELOPMENT_SEARCH_POOL_ONLY')))
            atomic_json(pilot_a / 'campaign' / 'planning_report.json', {})
            atomic_json(pilot_a / 'campaign' / 'verification.json', dict(status='PILOT_VERIFIED', final_outcomes_used=False, main_assessment_used=False))
            with self.assertRaisesRegex(ValueError, 'not PILOT_VERIFIED'):
                _load_verified_pilot_run(pilot_a, 'DEVELOPMENT_SEARCH_POOL_ONLY')


if __name__ == '__main__':
    unittest.main()

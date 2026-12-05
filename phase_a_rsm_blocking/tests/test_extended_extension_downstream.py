import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from extended.extension_downstream import (
    run_crossed_response_checks,
    run_reference_baselines,
    run_timed_search_case,
)
from extended.models import fccd
from extended.seed_design import enumerate_cases
from extended.session import OperatorPauseRequested, configure, finish_session


class ExtensionDownstreamTests(unittest.TestCase):
    def test_timed_search_preserves_budget_across_pause_charges_cache_and_excludes_overrun(self):
        case = enumerate_cases(['fx'], [0], ['Planned_CCD'], [0], [0], master_seed=42)[0]
        init_pts = fccd()
        contract = dict(protocol='synthetic-timed-fixture')

        # Each evaluation takes 1.0 logical second; time limit = 30.5s -> 30 eligible, #31 overruns!
        def eval_fn(point, occ, idx):
            # Make overrun evaluation #30 have artificially lowest loss to prove it cannot be selected!
            loss = 0.001 if idx == 30 else float(1.0 + np.sum(point**2))
            return dict(val_loss=loss, elapsed_seconds=1.0, actual_model_fits=5)

        def cached_init(point, occ):
            return dict(val_loss=float(1.0 + np.sum(point**2)),
                        elapsed_seconds=1.0, logical_elapsed_seconds=1.0, actual_model_fits=5)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case_dir = root / 'timed_case'
            pause_file = root / 'operator.pause'
            calls = {'count': 0}

            def pausing_eval(point, occ, idx):
                calls['count'] += 1
                if idx == 29:
                    pause_file.write_text('{"paused":true}', encoding='utf-8')
                return eval_fn(point, occ, idx)

            sess = configure(None, root, pause_file=pause_file)
            sess.activate()
            try:
                with self.assertRaises(OperatorPauseRequested):
                    run_timed_search_case(
                        case_dir, case, contract,
                        time_limit_seconds=30.5,
                        evaluate_fn=pausing_eval,
                        initial_points=init_pts,
                        shared_initial_lookup=cached_init,
                        resume=False,
                    )
            finally:
                finish_session('PAUSED')

            # Simulate an uncommitted interrupted attempt entry before resuming
            with (case_dir / 'attempt_ledger.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(dict(at_utc='2026-11-19T00:00:00Z', event='attempt_start',
                                        evaluation_index=30, attempt_id=99)) + '\n')

            pause_file.unlink()
            sess2 = configure(None, root, pause_file=pause_file)
            sess2.activate()
            try:
                summary = run_timed_search_case(
                    case_dir, case, contract,
                    time_limit_seconds=30.5,
                    evaluate_fn=eval_fn,
                    initial_points=init_pts,
                    shared_initial_lookup=cached_init,
                    resume=True,
                )
            finally:
                finish_session('COMPLETED')

            # Initial 28 cached points were charged logically (28s) with 0 physical fits,
            # plus 2 eligible continuations (28, 29) -> 30 eligible; #30 overran (>30.5s)!
            self.assertEqual(summary['eligible_evaluations'], 30)
            self.assertEqual(summary['overrun_evaluations'], 1)
            self.assertGreater(summary['overrun_seconds'], 0.0)
            # Overrun point #30 had loss=0.001, so selection MUST NOT pick index 30!
            self.assertNotEqual(summary['selected']['evaluation_index'], 30)
            self.assertGreater(summary['selected']['val_loss'], 0.5)
            # 28 cached initial evals had 0 physical fits, only 3 continuations (28,29,30) ran physically = 15 fits
            self.assertEqual(summary['physical_model_fits'], 15)
            self.assertEqual(summary['logical_model_fits'], 31 * 5)
            self.assertEqual(summary['interrupted_uncommitted_attempts'], 1)

            # Second resume returns exact cached summary
            again = run_timed_search_case(
                case_dir, case, contract,
                time_limit_seconds=30.5,
                evaluate_fn=eval_fn,
                initial_points=init_pts,
                shared_initial_lookup=cached_init,
                resume=True,
            )
            self.assertEqual(again, summary)

    def test_crossed_response_checks_and_reference_baselines(self):
        pts = fccd()
        evals = [dict(coded=p.tolist(), val_loss=float(2.0 + p[0] + 0.5 * p[1]**2)) for p in pts]
        best = min(evals, key=lambda r: r['val_loss'])
        frozen_cases = [dict(case_id='c0', method_id='Planned_CCD', selected_coded=best['coded'], evaluations=evals)]

        def eval_panel(point, rep):
            return dict(
                val_loss=float(2.0 + point[0] + 0.5 * point[1]**2 + 0.01 * (rep - 1)),
                elapsed_seconds=0.02,
                actual_model_fits=5,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resp = run_crossed_response_checks(
                root / 'resp',
                dataset_id='synthetic_fx',
                partition_id=0,
                frozen_cases=frozen_cases,
                contract=dict(schema='fx'),
                evaluate_panel_fn=eval_panel,
                master_seed=123,
                global_points=8,
                local_points=4,
                replicates=2,
                attribution_samples=128,
                resume=False,
            )
            self.assertFalse(resp['final_outcomes_accessed'])
            self.assertEqual(resp['panel_model_fits'], (8 + 4) * 2 * 5)
            self.assertEqual({a['surrogate'] for a in resp['assessments']}, {'quadratic', 'gp'})
            for a in resp['assessments']:
                self.assertEqual(a['status'], 'OBSERVED')
                self.assertIn('global', a['regions'])
                self.assertIn('local', a['regions'])
                if a['surrogate'] == 'quadratic':
                    self.assertAlmostEqual(a['regions']['global']['rmse'], 0.005, places=6)
                else:
                    self.assertTrue(np.isfinite(a['regions']['global']['rmse']))
                    self.assertGreaterEqual(a['regions']['global']['coverage95_replicate_mean'], 0.0)
                    self.assertLessEqual(a['regions']['global']['coverage95_replicate_mean'], 1.0)
            # Resume replays cleanly
            resp_again = run_crossed_response_checks(
                root / 'resp',
                dataset_id='synthetic_fx',
                partition_id=0,
                frozen_cases=frozen_cases,
                contract=dict(schema='fx'),
                evaluate_panel_fn=eval_panel,
                master_seed=123,
                global_points=8,
                local_points=4,
                replicates=2,
                attribution_samples=128,
                resume=True,
            )
            self.assertEqual(resp_again, resp)

            # Test reference baselines on synthetic regression and classification
            rng = np.random.default_rng(9)
            x = rng.normal(size=(80, 4))
            y_reg = 2.0 * x[:, 0] - x[:, 1] + rng.normal(0, 0.2, 80)
            y_clf = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(int)
            reg_res = run_reference_baselines(
                root / 'base_reg', x[:60], y_reg[:60], x[60:], y_reg[60:],
                metadata=dict(task='regression', categorical_features=[]),
                calibrated_trees=20, seed=7, device='cpu', threads=1,
                contract=dict(schema='fx'), resume=False,
            )
            self.assertEqual(set(reg_res['baselines']), {'Baseline_Default_XGB', 'Baseline_Calibrated_XGB', 'Baseline_Linear'})
            self.assertTrue(all(np.isfinite(r['loss']) for r in reg_res['baselines'].values()))

            clf_res = run_reference_baselines(
                root / 'base_clf', x[:60], y_clf[:60], x[60:], y_clf[60:],
                metadata=dict(task='classification', categorical_features=[]),
                calibrated_trees=20, seed=7, device='cpu', threads=1,
                contract=dict(schema='fx'), resume=False,
            )
            self.assertTrue(all(0.0 <= r['loss'] <= 1.0 for r in clf_res['baselines'].values()))


if __name__ == '__main__':
    unittest.main()

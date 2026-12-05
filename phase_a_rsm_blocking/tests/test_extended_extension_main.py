import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification, make_regression

from extended.extension_main import (
    MAIN_PROTOCOL_VERSION,
    run_baselines_stage,
    run_final_and_analyze_stage,
    run_main_assess_stage,
    run_readiness_stage,
    run_refit_stage,
    run_responses_stage,
    run_search_stage,
    run_timed_stage,
    run_timing_stage,
)
from extended.holdout import (
    bind_access_policy,
    initialize_access_registry,
    load_development,
    prepare_holdout,
)


def _prepare_nested_synthetic(root: Path, registry: Path, name: str, task: str):
    if task == 'classification':
        x, y = make_classification(
            n_samples=160, n_features=6, n_informative=4, random_state=701,
        )
        y = y.astype(np.int64)
    else:
        x, y = make_regression(
            n_samples=160, n_features=6, n_informative=4, noise=5.0, random_state=702,
        )
        y = y.astype(np.float64)
    arr_hash = hashlib.sha256(np.column_stack([x, y]).tobytes()).hexdigest()
    meta = dict(
        dataset=name,
        scientific=False,
        task=task,
        features=[f'f{i}' for i in range(x.shape[1])],
        categorical_features=[],
        group_columns=[],
        split_policy='random_final',
        chronological=False,
        stratify=task == 'classification',
        sha256=arr_hash,
        source=dict(provider='SYNTHETIC', dataset_id=name, version='v1'),
    )
    outer = root / 'sealed' / name
    inner = root / 'search' / name
    prepare_holdout(x, y, meta, outer, seed=101, final_fraction=0.2, stratify=meta['stratify'])
    outer_b = load_development(outer)
    prepare_holdout(outer_b.x, outer_b.y, meta, inner, seed=102, final_fraction=0.2, stratify=meta['stratify'])
    inner_b = load_development(inner)
    bind_access_policy(outer_b, registry)
    bind_access_policy(inner_b, registry)
    return outer_b, inner_b


def _smoke_protocol(mode='smoke'):
    return dict(
        version=MAIN_PROTOCOL_VERSION,
        mode=mode,
        master_seed=919191,
        datasets=['syn_reg', 'syn_cls'],
        folds=2,
        partition_ids=[0, 1],
        optimizer_ids=[0, 1],
        model_schedule_ids=[0, 1],
        primary_methods=['Planned_CCD', 'Sequential_CCD_GP'],
        secondary_methods=['Random_Pool_CCD', 'Planned_LHS', 'Sequential_LHS_GP',
                           'Native_LHS', 'Random_Search', 'TPE_SingleObj'],
        secondary_partition_ids=[0],
        secondary_optimizer_ids=[0],
        secondary_model_schedule_ids=[0],
        initial_evaluations=28,
        checkpoints=[28, 29],
        capacity_grid=[4, 6],
        device='cpu',
        fit_threads=1,
        timing=dict(enabled=False),
        gp_proposal_kwargs=dict(pool_size=64),
        timed_search=dict(
            enabled=True,
            partition_ids=[0],
            optimizer_ids=[0],
            model_schedule_ids=[0],
            default_time_limit_seconds=0.25,
            max_evaluations_cap=30,
        ),
        response_checks=dict(
            partition_ids=[0],
            optimizer_ids=[0],
            model_schedule_ids=[0],
            global_points=8,
            local_points=8,
            replicates=2,
            attribution_samples=64,
        ),
        inference_timing=dict(sessions=2, warmups=1, calls=4, min_gap_seconds=0.0),
        bootstrap_resamples=60,
    )


class ExtensionMainEngineTests(unittest.TestCase):
    def test_full_ten_stage_lifecycle_and_fail_closed_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = root / 'access_registry.json'
            initialize_access_registry(registry)

            outer_r, inner_r = _prepare_nested_synthetic(root, registry, 'syn_reg', 'regression')
            outer_c, inner_c = _prepare_nested_synthetic(root, registry, 'syn_cls', 'classification')
            outer_bundles = {'syn_reg': outer_r, 'syn_cls': outer_c}
            inner_bundles = {'syn_reg': inner_r, 'syn_cls': inner_c}

            proto = _smoke_protocol(mode='smoke')
            dest = root / 'campaign'

            # Stage 2: Search + idempotent resume check
            sf = run_search_stage(inner_bundles, proto, dest, resume=False)
            self.assertFalse(sf['final_outcomes_accessed'])
            sf_again = run_search_stage(inner_bundles, proto, dest, resume=True)
            self.assertEqual(sf, sf_again)

            # Stage 3-5: Timed, responses, baselines (outer registry must stay empty)
            tf = run_timed_stage(inner_bundles, proto, dest, resume=False)
            self.assertTrue(tf['enabled'])
            resp = run_responses_stage(inner_bundles, proto, dest, resume=False)
            self.assertEqual(len(resp['panels']), 2)
            base = run_baselines_stage(inner_bundles, proto, dest, resume=False)
            self.assertIn('syn_reg', base['datasets'])

            # Probe mode must refuse main_assess and readiness
            probe_proto = _smoke_protocol(mode='probe')
            with self.assertRaisesRegex(ValueError, 'Probe mode|probe'):
                run_main_assess_stage(inner_bundles, probe_proto, dest, resume=False)

            # Stage 6: Tier-2 main assessment opens search/final.npz WITHOUT writing outer registry
            reg_before = registry.read_text(encoding='utf-8')
            ma = run_main_assess_stage(inner_bundles, proto, dest, resume=False)
            self.assertFalse(ma['outer_final_outcomes_accessed'])
            self.assertEqual(registry.read_text(encoding='utf-8'), reg_before)

            # Stage 7-8: Outer refit and separated CPU timing sessions
            mm = run_refit_stage(outer_bundles, proto, dest, resume=False)
            self.assertGreater(mm['distinct_models'], 4)
            tm = run_timing_stage(outer_bundles, proto, dest, resume=False)
            self.assertEqual(tm['sessions'], 2)
            self.assertEqual(registry.read_text(encoding='utf-8'), reg_before)

            # Premature final release before readiness must fail
            with self.assertRaises(FileNotFoundError):
                run_final_and_analyze_stage(outer_bundles, proto, dest, resume=False)

            # Stage 9: Readiness passes
            rd = run_readiness_stage(proto, dest)
            self.assertEqual(rd['status'], 'READY_FOR_FINAL_RELEASE')
            self.assertEqual(registry.read_text(encoding='utf-8'), reg_before)

            # Tampering a frozen model artifact must block final release
            any_key = next(iter(mm['models']))
            mpath = dest / 'models' / any_key / 'model.joblib'
            orig_bytes = mpath.read_bytes()
            mpath.write_bytes(orig_bytes + b'x')
            with self.assertRaisesRegex(ValueError, 'tampered|changed'):
                run_readiness_stage(proto, dest)
            mpath.write_bytes(orig_bytes)
            rd = run_readiness_stage(proto, dest)

            # Stage 10: Gated final release + crossed Holm analysis
            analysis = run_final_and_analyze_stage(outer_bundles, proto, dest, resume=False)
            self.assertEqual(set(analysis['primary_family_holm'].keys()), {'syn_reg', 'syn_cls'})
            for ds in ('syn_reg', 'syn_cls'):
                self.assertIn('verdict', analysis['primary_family_holm'][ds])
                self.assertIsNotNone(analysis['primary_family_holm'][ds]['diff_p_holm'])
                self.assertIsNotNone(analysis['primary_family_holm'][ds]['tost_p_holm'])

            # Persistent registry now records both datasets -> second campaign is blocked!
            reg_after = json.loads(registry.read_text(encoding='utf-8'))
            self.assertGreaterEqual(len(reg_after), 3)  # __registry_id__ + 2 datasets
            with self.assertRaisesRegex(ValueError, 'already opened'):
                run_refit_stage(outer_bundles, proto, dest, resume=True)


if __name__ == '__main__':
    unittest.main()

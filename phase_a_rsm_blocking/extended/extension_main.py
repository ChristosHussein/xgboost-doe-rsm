"""Full 10-stage crossed main-campaign engine for the research extension.

Preserves strict 3-tier data separation:
- Tier 1 (`search/<ds>/development.npz`): calibration, search, timed search,
  post-freeze response panels, and internal development baselines.
- Tier 2 (`search/<ds>/final.npz` = main_assessment): opened ONLY after
  `search_freeze.json` and `timed_freeze.json` are immutable; never writes to
  or unlocks the outer `data/prospective_final_access.json` registry.
- Tier 3 (`sealed/<ds>/final.npz` = final_holdout): opened ONLY after
  `refit`, `timing`, and `readiness` (`READY_FOR_FINAL_RELEASE`) pass, via the
  one-way persistent access registry before deserializing arrays.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import optuna
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import xgboost as xgb

from extended.common import RunEvidence, atomic_json, digest, exclusive_run
from extended.extension_downstream import (
    run_crossed_response_checks,
    run_reference_baselines,
    run_timed_search_case,
)
from extended.extension_search import (
    _array_hash,
    _capacity_calibration,
    _evaluate,
    _fold_seeds,
    _partition,
)
from extended.extension_stats import (
    apply_primary_family_holm,
    calibrate_crossed_inference,
    combined_task_inference,
    crossed_anova_decomposition,
    paired_final_sample_bootstrap,
)
from extended.holdout import (
    DevelopmentData,
    assert_development_unopened,
    load_development,
)
from extended.models import (
    canonical,
    fccd,
    fit_model,
    gp_proposal,
    initial_lhs,
    nested_space_filling_step,
    predict_probabilities,
    preprocessor,
    profile_booster,
    random_pool_proposal,
    rmse,
    space_filling,
)
from extended.seed_design import (
    enumerate_cases,
    initialization_seed,
    model_fit_seed,
    optimizer_seed,
    partition_seed,
)
from extended.session import checkpoint_boundary
from extended.timing import _linear_profile

MAIN_PROTOCOL_VERSION = 'research-extension-main-v1'
PRIMARY_METHODS = ('Planned_CCD', 'Sequential_CCD_GP')
SECONDARY_METHODS = (
    'Random_Pool_CCD',
    'Planned_LHS',
    'Sequential_LHS_GP',
    'Native_LHS',
    'Random_Search',
    'TPE_SingleObj',
)
ALL_METHODS = PRIMARY_METHODS + SECONDARY_METHODS


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _method_init_family(method: str) -> str:
    if method in ('Planned_CCD', 'Sequential_CCD_GP', 'Random_Pool_CCD'):
        return 'ccd'
    if method in ('Planned_LHS', 'Sequential_LHS_GP'):
        return 'lhs'
    return 'standalone'


def _initial_points_for(method: str, initial_count: int, init_seed: int, opt_seed: int) -> np.ndarray | None:
    fam = _method_init_family(method)
    if fam == 'ccd':
        if initial_count != 28:
            raise ValueError('CCD initialization requires initial_evaluations == 28')
        return np.asarray([canonical(p) for p in fccd()], dtype=float)
    if fam == 'lhs':
        return initial_lhs(initial_count, seed=init_seed)
    if method == 'Native_LHS':
        return space_filling(initial_count, seed=opt_seed)
    return None


def _build_optuna_study(method: str, opt_seed: int):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if method == 'Random_Search':
        sampler = optuna.samplers.RandomSampler(seed=opt_seed)
    elif method == 'TPE_SingleObj':
        sampler = optuna.samplers.TPESampler(seed=opt_seed, n_startup_trials=10)
    else:
        return None
    return optuna.create_study(direction='minimize', sampler=sampler)


def _optuna_ask_canonical(study) -> tuple[object, np.ndarray]:
    trial = study.ask()
    point = canonical([
        trial.suggest_float('rate_code', -1.0, 1.0),
        (trial.suggest_int('depth', 3, 9) - 6) / 3.0,
        trial.suggest_float('subsample_code', -1.0, 1.0),
        trial.suggest_float('lambda_code', -1.0, 1.0),
    ])
    return trial, point


def _case_list_for_dataset(dataset: str, protocol: dict) -> list[dict]:
    """Enumerate primary + prespecified secondary cases for one dataset."""
    cases = enumerate_cases(
        [dataset],
        protocol['partition_ids'],
        list(protocol['primary_methods']),
        protocol['optimizer_ids'],
        protocol['model_schedule_ids'],
        master_seed=protocol['master_seed'],
        initialization_ids=['ccd'],
    )
    for c in cases:
        c['tier'] = 'primary'

    sec_methods = list(protocol.get('secondary_methods', []))
    if sec_methods:
        sec_parts = protocol.get('secondary_partition_ids', protocol['partition_ids'])
        sec_opts = protocol.get('secondary_optimizer_ids', protocol['optimizer_ids'][:2])
        sec_mods = protocol.get('secondary_model_schedule_ids', protocol['model_schedule_ids'][:1])
        for m in sec_methods:
            fam = _method_init_family(m)
            sub = enumerate_cases(
                [dataset],
                sec_parts,
                [m],
                sec_opts,
                sec_mods,
                master_seed=protocol['master_seed'],
                initialization_ids=[fam],
            )
            for c in sub:
                c['tier'] = 'secondary'
                cases.append(c)
    return cases


def _case_dir(dataset_root: Path, case: dict) -> Path:
    return (
        dataset_root / 'fixed_search' / str(case['partition_id']) / case['initialization_id']
        / str(case['optimizer_id']) / str(case['model_schedule_id']) / case['method_id']
    )


def validate_main_protocol(protocol: dict) -> None:
    if protocol.get('version') != MAIN_PROTOCOL_VERSION:
        raise ValueError(f'Unsupported main protocol version: {protocol.get("version")}')
    if protocol.get('mode') not in ('smoke', 'probe', 'full'):
        raise ValueError('Protocol mode must be smoke, probe, or full')
    for key in (
        'master_seed', 'datasets', 'folds', 'partition_ids', 'optimizer_ids',
        'model_schedule_ids', 'primary_methods', 'initial_evaluations',
        'checkpoints', 'capacity_grid', 'device', 'fit_threads',
    ):
        if key not in protocol:
            raise ValueError(f'Main protocol missing required key: {key}')
    if set(protocol['primary_methods']) != set(PRIMARY_METHODS):
        raise ValueError('primary_methods must be Planned_CCD and Sequential_CCD_GP')
    unknown = set(protocol.get('secondary_methods', [])) - set(SECONDARY_METHODS)
    if unknown:
        raise ValueError(f'Unknown secondary_methods: {sorted(unknown)}')
    cps = protocol['checkpoints']
    init = int(protocol['initial_evaluations'])
    if not cps or cps[0] != init or sorted(set(cps)) != cps:
        raise ValueError('checkpoints must be strictly increasing starting at initial_evaluations')



# Re-export stage entrypoints split across Tier-1 search and Tier-2/3 evaluation modules.
from extended.extension_main_search import (  # noqa: E402, F401
    run_baselines_stage,
    run_responses_stage,
    run_search_stage,
    run_timed_stage,
)
from extended.extension_main_eval import (  # noqa: E402, F401
    _all_selections_with_baselines,
    _fit_one_model,
    _load_tier2_main_assessment_arrays,
    _model_key_dict,
    _open_tier3_final_arrays,
    _verify_search_and_timed_freezes,
    run_final_and_analyze_stage,
    run_main_assess_stage,
    run_readiness_stage,
    run_refit_stage,
    run_timing_stage,
)

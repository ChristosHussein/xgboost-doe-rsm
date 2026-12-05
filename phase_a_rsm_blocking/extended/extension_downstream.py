"""Downstream building blocks for the research extension main campaign.

Provides:
1. Resumable equal-wall-clock timed search with durable per-arm charged-time
   accounting and explicit interrupted-attempt disclosure (excludes paused/off
   time; never renews an arm's time allowance on resume; marks overrun fits
   ineligible while retaining their cost).
2. Post-freeze crossed response-panel checks (global + local unseen panels with
   independent model-seed replicates, crossed quadratic/GP surrogates, dual
   latent/future interval coverage, and matched SHAP/functional-ANOVA targets).
3. Reference baselines (Default XGBoost, Capacity-Calibrated XGBoost, Linear)
   on the exact partition splits.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import warnings

import numpy as np
from scipy.stats import norm, spearmanr, t
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from extended.common import RunEvidence, atomic_json, digest, exclusive_run
from extended.explanations import explain_response
from extended.models import (
    canonical,
    fccd,
    fit_model,
    gp_proposal,
    initial_lhs,
    nested_space_filling_step,
    preprocessor,
    random_pool_proposal,
)
from extended.responses import panel_coordinates, response_model
from extended.seed_design import model_fit_seed
from extended.session import checkpoint_boundary


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return None
    val = float(spearmanr(a, b).statistic)
    return val if np.isfinite(val) else None


def _count_interrupted_attempts(ledger_path: Path) -> int:
    """Count prior started evaluation attempts that never reached a durable commit."""
    if not ledger_path.is_file():
        return 0
    started = set()
    committed = set()
    for line in ledger_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = (rec['evaluation_index'], rec['attempt_id'])
        if rec['event'] == 'attempt_start':
            started.add(key)
        elif rec['event'] == 'attempt_commit':
            committed.add(key)
    return len(started - committed)


def _append_attempt(ledger_path: Path, event: str, evaluation_index: int, attempt_id: int, **extra):
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(
            at_utc=_now(), event=event, evaluation_index=int(evaluation_index),
            attempt_id=int(attempt_id), **extra,
        ), sort_keys=True) + '\n')


def run_timed_search_case(
    case_dir: Path,
    case: dict,
    contract: dict,
    *,
    time_limit_seconds: float,
    evaluate_fn,
    initial_points: np.ndarray,
    shared_initial_lookup=None,
    max_evaluations_cap: int = 512,
    gp_pool_size: int = 2048,
    gp_variant: str = 'legacy',
    resume: bool = False,
) -> dict:
    """Run or resume one equal-wall-clock search arm without renewing its time budget.

    ``evaluate_fn(point, occurrence, evaluation_index)`` must return a dict with
    ``val_loss``, ``elapsed_seconds``, ``actual_model_fits``, and optional ``coded``.
    ``shared_initial_lookup(point, occurrence)`` if provided may return a cached
    initial evaluation dict (its ``logical_elapsed_seconds`` is STILL charged to
    the arm's wall-clock allowance so caching never confers an unfair time bonus).
    """
    if time_limit_seconds <= 0 or not np.isfinite(time_limit_seconds):
        raise ValueError('time_limit_seconds must be finite and positive')
    case_dir = Path(case_dir).resolve()
    initial = len(initial_points)
    timed_contract = dict(
        contract, case=case, time_limit_seconds=float(time_limit_seconds),
        max_evaluations_cap=int(max_evaluations_cap), timed_accounting_version='timed-arm-v1',
    )
    run_key = digest(timed_contract)[:20]
    ledger_path = case_dir / 'attempt_ledger.jsonl'

    with exclusive_run(case_dir):
        evidence = RunEvidence(case_dir, timed_contract, run_key, resume=resume)
        if (case_dir / 'timed_summary.json').exists():
            return evidence.read('timed_summary')

        saved = evidence.evaluations()
        history: list[dict] = []
        occurrences: Counter = Counter()
        charged_seconds = 0.0
        stopped_by_limit = False

        # Replay committed evaluations deterministically and restore exact charged time
        for idx, row in enumerate(saved):
            if row.get('evaluation_index') != idx:
                raise ValueError(f'Non-contiguous timed evaluation index at {idx}')
            expected_before = charged_seconds
            if not np.isclose(float(row['arm_charged_seconds_before']), expected_before, rtol=1e-12, atol=1e-9):
                raise ValueError('Timed search charged-time ledger is inconsistent on resume')
            charged_seconds = float(row['arm_charged_seconds_after'])
            pt = canonical(row['coded'])
            occurrences[tuple(pt.tolist())] += 1
            history.append(row)
            if not row['eligible_within_time_budget'] or charged_seconds >= time_limit_seconds:
                stopped_by_limit = True

        method = case['method_id']
        idx = len(history)
        while not stopped_by_limit and idx < max_evaluations_cap:
            checkpoint_boundary()
            if charged_seconds >= time_limit_seconds:
                stopped_by_limit = True
                break
            attempt_id = _count_interrupted_attempts(ledger_path) + 1
            _append_attempt(ledger_path, 'attempt_start', idx, attempt_id, charged_before=charged_seconds)

            prop_started = time.perf_counter()
            step_seed = int(np.random.SeedSequence([int(case['optimizer_seed']), idx]).generate_state(1)[0])
            if idx < initial:
                point = canonical(initial_points[idx])
            elif method in ('Planned_CCD', 'Planned_LHS'):
                point = nested_space_filling_step(history, seed=step_seed)
            elif method == 'Random_Pool_CCD':
                point = random_pool_proposal(history, seed=step_seed, pool_size=gp_pool_size)
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    point = gp_proposal(history, seed=step_seed, pool_size=gp_pool_size, gp_variant=gp_variant)
            prop_elapsed = time.perf_counter() - prop_started

            occ = occurrences[tuple(point.tolist())]
            copied = False
            cached = shared_initial_lookup(point, occ) if (idx < initial and shared_initial_lookup is not None) else None
            if cached is not None:
                res = cached
                copied = True
            else:
                res = evaluate_fn(point, occ, idx)

            logical_eval_s = float(res.get('logical_elapsed_seconds', res['elapsed_seconds']))
            physical_eval_s = 0.0 if copied else float(res['elapsed_seconds'])
            before_s = charged_seconds
            after_s = before_s + prop_elapsed + logical_eval_s
            eligible = bool(after_s <= time_limit_seconds)

            row = dict(
                evaluation_index=idx,
                coded=point.tolist(),
                occurrence_id=occ,
                val_loss=float(res['val_loss']),
                actual_model_fits=int(res['actual_model_fits']),
                physical_model_fits=0 if copied else int(res['actual_model_fits']),
                logical_model_fits=int(res['actual_model_fits']),
                copied_cache=copied,
                proposal_elapsed_seconds=prop_elapsed,
                logical_elapsed_seconds=logical_eval_s,
                physical_elapsed_seconds=physical_eval_s,
                arm_charged_seconds_before=before_s,
                arm_charged_seconds_after=after_s,
                eligible_within_time_budget=eligible,
            )
            evidence.write(f'evaluation_{idx:06d}', row)
            _append_attempt(ledger_path, 'attempt_commit', idx, attempt_id,
                            charged_after=after_s, eligible=eligible)
            occurrences[tuple(point.tolist())] += 1
            history.append(row)
            charged_seconds = after_s
            idx += 1
            if not eligible or charged_seconds >= time_limit_seconds:
                stopped_by_limit = True

        eligible_rows = [r for r in history if r['eligible_within_time_budget']]
        overrun_rows = [r for r in history if not r['eligible_within_time_budget']]
        selected = (
            min(eligible_rows, key=lambda r: (r['val_loss'], r['evaluation_index']))
            if eligible_rows else None
        )
        summary = dict(
            case_identity=case['case_identity'],
            method_id=method,
            time_limit_seconds=float(time_limit_seconds),
            arm_charged_seconds_total=charged_seconds,
            total_evaluations_recorded=len(history),
            eligible_evaluations=len(eligible_rows),
            overrun_evaluations=len(overrun_rows),
            overrun_seconds=float(max(0.0, charged_seconds - time_limit_seconds)),
            interrupted_uncommitted_attempts=_count_interrupted_attempts(ledger_path),
            interruption_note='Paused/offline wall-clock time is excluded; uncommitted interrupted attempts are disclosed separately from committed charged time.',
            selected=(
                dict(evaluation_index=selected['evaluation_index'],
                     coded=selected['coded'], val_loss=selected['val_loss'])
                if selected is not None else None
            ),
            logical_model_fits=sum(r['logical_model_fits'] for r in history),
            physical_model_fits=sum(r['physical_model_fits'] for r in history),
        )
        evidence.write('timed_summary', summary)
        return summary


def run_crossed_response_checks(
    output_dir: Path,
    *,
    dataset_id: str,
    partition_id: int,
    frozen_cases: list[dict],
    contract: dict,
    evaluate_panel_fn,
    master_seed: int,
    global_points: int = 32,
    local_points: int = 16,
    replicates: int = 3,
    attribution_samples: int = 2048,
    gp_variant: str = 'legacy',
    resume: bool = False,
) -> dict:
    """Post-freeze global + local surrogate fidelity and attribution audit for crossed cases.

    ``frozen_cases`` is a list of dicts with keys ``case_id``, ``method_id``,
    ``selected_coded`` (frozen selection), and ``evaluations`` (list of
    ``{'coded': [...], 'val_loss': float}``).
    ``evaluate_panel_fn(point, replicate_index)`` returns ``{'val_loss': float, 'elapsed_seconds': float, 'actual_model_fits': int}``.
    """
    if not frozen_cases:
        raise ValueError('At least one frozen case is required for response checks')
    output_dir = Path(output_dir).resolve()
    seed = int(np.random.SeedSequence([master_seed, partition_id, 11]).generate_state(1)[0])
    # Equal mixture across compared arms: if total cases exceed local_points,
    # subsample deterministically per method so every arm keeps equal representation.
    by_method: dict[str, list] = {}
    for c in frozen_cases:
        if c.get('selected_coded') is not None:
            by_method.setdefault(c['method_id'], []).append(c['selected_coded'])
    if not by_method:
        raise ValueError('No valid frozen selections supplied for response checks')
    if local_points < len(by_method):
        raise ValueError(f'local_points ({local_points}) must be >= number of compared methods ({len(by_method)})')
    all_centres = [pt for m in sorted(by_method) for pt in by_method[m]]
    if len(all_centres) <= local_points:
        centres = all_centres
    else:
        rng_c = np.random.default_rng(seed + 5)
        per_m = max(1, local_points // len(by_method))
        centres = []
        for m in sorted(by_method):
            pts_m = by_method[m]
            picks = rng_c.choice(len(pts_m), size=min(per_m, len(pts_m)), replace=False)
            centres.extend(pts_m[int(k)] for k in sorted(picks))
    panels = panel_coordinates(centres, seed=seed, global_count=global_points, local_count=local_points)

    panel_contract = dict(
        contract, dataset_id=dataset_id, partition_id=partition_id,
        freeze_digest=digest([dict(case_id=c['case_id'], selected_coded=c['selected_coded']) for c in frozen_cases]),
        global_points=global_points, local_points=local_points, replicates=replicates,
    )
    run_key = digest(panel_contract)[:20]

    with exclusive_run(output_dir):
        run = RunEvidence(output_dir, panel_contract, run_key, resume=resume)
        if (output_dir / 'response_summary.json').exists():
            return run.read('response_summary')

        targets = []
        total_panel_seconds = 0.0
        total_panel_fits = 0
        for region, pts in panels.items():
            for pi, point in enumerate(pts):
                vals = []
                for rep in range(replicates):
                    checkpoint_boundary()
                    rec_name = f'{region}_{pi:04d}_rep_{rep:02d}'
                    if (output_dir / f'{rec_name}.json').exists():
                        obs = run.read(rec_name)
                        if obs['coded'] != point.tolist():
                            raise ValueError('Response panel coordinate changed on resume')
                    else:
                        obs = evaluate_panel_fn(point, rep)
                        obs = dict(obs, coded=point.tolist(), region=region, point_index=pi, replicate=rep)
                        run.write(rec_name, obs)
                    vals.append(float(obs['val_loss']))
                    total_panel_seconds += float(obs.get('elapsed_seconds', 0.0))
                    total_panel_fits += int(obs.get('actual_model_fits', 0))
                targets.append(dict(
                    region=region, coded=point.tolist(), values=vals,
                    mean=float(np.mean(vals)),
                    variance=float(np.var(vals, ddof=1)) if len(vals) > 1 else None,
                ))

        # Shared attribution background and query across all cases and surrogate families
        bg_seed = int(np.random.SeedSequence([master_seed, partition_id, 18]).generate_state(1)[0])
        from extended.models import space_filling
        attr_bg = space_filling(min(32, max(16, global_points)), seed=bg_seed)
        attr_query = panels['global'][:min(16, len(panels['global']))]

        assessments = []
        for c_idx, case_item in enumerate(frozen_cases):
            xs = [e['coded'] for e in case_item['evaluations']]
            ys = [e['val_loss'] for e in case_item['evaluations']]
            for family in ('quadratic', 'gp'):
                checkpoint_boundary()
                fit_started = time.perf_counter()
                fit_seed = int(np.random.SeedSequence([master_seed, partition_id, c_idx, 12]).generate_state(1)[0])
                try:
                    fitted = response_model(xs, ys, family, seed=fit_seed, gp_variant=gp_variant)
                except ValueError as err:
                    assessments.append(dict(
                        case_id=case_item['case_id'], method_id=case_item['method_id'],
                        surrogate=family, status='NOT_IDENTIFIABLE', reason=str(err),
                    ))
                    continue
                fit_seconds = time.perf_counter() - fit_started
                expl = explain_response(
                    fitted, attr_bg, attr_query,
                    seed=fit_seed + 7, samples=attribution_samples,
                )
                crit = float(t.ppf(0.975, fitted.df)) if fitted.df else float(norm.ppf(0.975))
                region_stats = {}
                for region in ('global', 'local'):
                    obs_rows = [r for r in targets if r['region'] == region]
                    pts_r = [r['coded'] for r in obs_rows]
                    actual_mean = np.asarray([r['mean'] for r in obs_rows], dtype=float)
                    mean_rep, sd_rep = fitted.predict(pts_r, replicates=replicates)
                    mean_lat, sd_lat = fitted.predict(pts_r, replicates=float('inf'))
                    region_stats[region] = dict(
                        rmse=float(np.sqrt(np.mean((actual_mean - mean_rep) ** 2))),
                        spearman_rho=_spearman(actual_mean, mean_rep),
                        coverage95_replicate_mean=float(np.mean(np.abs(actual_mean - mean_rep) <= crit * sd_rep)),
                        mean_width95_replicate_mean=float(np.mean(2.0 * crit * sd_rep)),
                        coverage95_latent_mean=float(np.mean(np.abs(actual_mean - mean_lat) <= crit * sd_lat)),
                        mean_width95_latent_mean=float(np.mean(2.0 * crit * sd_lat)),
                    )
                assessments.append(dict(
                    case_id=case_item['case_id'],
                    method_id=case_item['method_id'],
                    surrogate=family,
                    status='OBSERVED',
                    training_evaluations=len(xs),
                    fit_seconds=fit_seconds,
                    fit_warnings=fitted.warnings,
                    regions=region_stats,
                    explanations=expl,
                ))

        summary = dict(
            dataset_id=dataset_id,
            partition_id=partition_id,
            replicates=replicates,
            panel_evaluation_seconds=total_panel_seconds,
            panel_model_fits=total_panel_fits,
            targets=targets,
            assessments=assessments,
            final_outcomes_accessed=False,
        )
        run.write('response_summary', summary)
        return summary


def run_reference_baselines(
    output_dir: Path,
    x_train,
    y_train,
    x_eval,
    y_eval,
    *,
    metadata: dict,
    calibrated_trees: int,
    seed: int,
    device: str = 'cpu',
    threads: int = 4,
    contract: dict,
    eval_label: str = 'PILOT_DEVELOPMENT_ONLY',
    resume: bool = False,
) -> dict:
    """Fit and evaluate untuned Default XGBoost, Calibrated XGBoost, and Linear baselines."""
    output_dir = Path(output_dir).resolve()
    task = metadata['task']
    classification = task == 'classification'
    base_contract = dict(
        contract, calibrated_trees=int(calibrated_trees), seed=int(seed),
        device=device, threads=int(threads), eval_label=eval_label,
    )
    run_key = digest(base_contract)[:20]

    with exclusive_run(output_dir):
        run = RunEvidence(output_dir, base_contract, run_key, resume=resume)
        if (output_dir / 'baselines_summary.json').exists():
            return run.read('baselines_summary')

        records = {}
        for name in ('Baseline_Default_XGB', 'Baseline_Calibrated_XGB', 'Baseline_Linear'):
            checkpoint_boundary()
            if (output_dir / f'{name}.json').exists():
                records[name] = run.read(name)
                continue
            started = time.perf_counter()
            transform = preprocessor(x_train, metadata)
            if name == 'Baseline_Linear':
                est = (LogisticRegression(max_iter=2000, random_state=seed)
                       if classification else Ridge(alpha=1.0))
                model = make_pipeline(transform, StandardScaler(), est)
            else:
                trees = 100 if name == 'Baseline_Default_XGB' else int(calibrated_trees)
                est = (xgb.XGBClassifier if classification else xgb.XGBRegressor)(
                    n_estimators=trees, tree_method='hist', device=device, n_jobs=threads,
                    random_state=seed, objective='binary:logistic' if classification else 'reg:squarederror',
                )
                model = make_pipeline(transform, est)
            model.fit(x_train, y_train)
            if name != 'Baseline_Linear':
                model[-1].get_booster().set_param({'device': 'cpu'})
            pred = model.predict(x_eval)
            y_arr = np.asarray(y_eval)
            if classification:
                mf1 = float(f1_score(y_arr, pred, average='macro', labels=[0, 1], zero_division=0))
                metrics = dict(macro_f1=mf1)
                loss = 1.0 - mf1
            else:
                err = float(np.sqrt(np.mean((y_arr.astype(float) - np.asarray(pred, dtype=float)) ** 2)))
                metrics = dict(rmse=err)
                loss = err
            rec = dict(
                baseline=name,
                label=eval_label,
                loss=loss,
                metrics=metrics,
                elapsed_seconds=time.perf_counter() - started,
                actual_model_fits=1,
                eval_rows=len(y_arr),
            )
            run.write(name, rec)
            records[name] = rec

        summary = dict(
            label=eval_label,
            baselines=records,
            total_elapsed_seconds=float(sum(r['elapsed_seconds'] for r in records.values())),
            total_model_fits=len(records),
        )
        run.write('baselines_summary', summary)
        return summary

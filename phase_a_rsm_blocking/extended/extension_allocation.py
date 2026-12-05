"""Read-only combined pilot cost, crossed variance, and precision planner.

Reconstructs verified evidence from both the crossed development pilot and the
longer-search runtime scaling probe without touching sealed main-assessment or
final holdout arrays. Outputs remain MAIN_NOT_READY until unmeasured downstream
stage costs, precision limits, and protocol freeze gates are resolved.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from extended.common import atomic_json, digest
from extended.extension_planning import reconstruct_pilot
from extended.planning import two_sided_power

SCHEMA = 'research-extension-combined-allocation-v1'
PRIMARY_METHODS = ('Planned_CCD', 'Sequential_CCD_GP')
PRACTICAL_MARGINS = dict(regression_relative_rmse=0.01, classification_abs_macro_f1=0.005)
DEFAULT_NOMINAL_HOURS = 240.0
DEFAULT_CEILING_HOURS = 336.0
DEFAULT_BOOTSTRAP_RESAMPLES = 500
DEFAULT_BOOTSTRAP_SEED = 20261119


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _load_verified_pilot_run(run_dir: Path, expected_use: str) -> tuple[dict, dict, dict]:
    """Load status, protocol, and freshly reconstructed planning report for one pilot run."""
    run_dir = Path(run_dir).resolve()
    status_path = run_dir / 'status.json'
    campaign_dir = run_dir / 'campaign'
    freeze_path = campaign_dir / 'source_freeze.json'
    saved_plan_path = campaign_dir / 'planning_report.json'
    verify_path = campaign_dir / 'verification.json'
    for required in (status_path, freeze_path, saved_plan_path, verify_path):
        if not required.is_file():
            raise FileNotFoundError(f'Required pilot artifact is missing: {required}')
    status = _read_json(status_path)
    if status.get('state') != 'PILOT_VERIFIED':
        raise ValueError(f'Pilot run is not PILOT_VERIFIED: {status_path} ({status.get("state")})')
    verification = _read_json(verify_path)
    if (verification.get('status') != 'PILOT_VERIFIED'
            or verification.get('final_outcomes_used') is not False
            or verification.get('main_assessment_used') is not False):
        raise ValueError(f'Pilot verification failed sealed-data checks: {verify_path}')
    protocol = _read_json(freeze_path)['protocol']
    if protocol.get('use') != expected_use:
        raise ValueError(f'Unexpected pilot protocol use: {protocol.get("use")} != {expected_use}')
    reconstructed = reconstruct_pilot(campaign_dir, protocol)
    saved_plan = _read_json(saved_plan_path)
    if reconstructed != saved_plan:
        raise ValueError(f'Saved planning report disagrees with reconstructed pilot evidence: {saved_plan_path}')
    if reconstructed.get('final_outcomes_used') or reconstructed.get('main_assessment_used'):
        raise ValueError('Pilot planning report claims sealed outcome usage')
    return status, protocol, reconstructed


def _read_manifest_counts(cache_dir: Path, datasets: list[str]) -> dict[str, dict]:
    """Read row counts and manifest hashes ONLY — never deserialize sealed .npz files."""
    cache_dir = Path(cache_dir).resolve()
    counts = {}
    for ds in datasets:
        sealed_manifest_path = cache_dir / 'sealed' / ds / 'manifest.json'
        search_manifest_path = cache_dir / 'search' / ds / 'manifest.json'
        if not sealed_manifest_path.is_file() or not search_manifest_path.is_file():
            raise FileNotFoundError(f'Missing sealed/search manifest metadata for {ds}')
        sealed_m = _read_json(sealed_manifest_path)
        search_m = _read_json(search_manifest_path)
        meta = search_m['identity']['metadata']
        counts[ds] = dict(
            dataset_id=ds,
            task=meta['task'],
            chronological=bool(meta.get('chronological', False)),
            outer_development_rows=int(sealed_m['development_rows']),
            final_holdout_rows=int(sealed_m['final_rows']),
            inner_search_rows=int(search_m['development_rows']),
            main_assessment_rows=int(search_m['final_rows']),
            sealed_manifest_sha256=_sha256(sealed_manifest_path),
            search_manifest_sha256=_sha256(search_manifest_path),
        )
    return counts


def _range_cost_breakdown(campaign_dir: Path, datasets: list[str], ranges: list[tuple[int, int]]) -> dict[str, dict]:
    """Reconstruct exact per-range evaluation and proposal timings from pilot_summary.json."""
    out = {}
    for ds in datasets:
        summary = _read_json(campaign_dir / ds / 'pilot_summary.json')
        by_method = {}
        for method in PRIMARY_METHODS:
            cases = [c for c in summary['cases'] if c['method_id'] == method]
            method_ranges = {}
            for lo, hi in ranges:
                label = f'{lo}_{hi}'
                rows = [e for c in cases for e in c['evaluations'][lo:hi]]
                phys_fits = sum(int(e['physical_model_fits']) for e in rows)
                log_fits = sum(int(e['logical_model_fits']) for e in rows)
                phys_eval_s = float(sum(float(e['elapsed_seconds']) for e in rows))
                log_eval_s = float(sum(float(e.get('logical_elapsed_seconds', e['elapsed_seconds'])) for e in rows))
                prop_times = [float(e['proposal_elapsed_seconds']) for e in rows]
                n_steps = len(rows)
                unique_evals = sum(1 for e in rows if int(e['physical_model_fits']) > 0)
                method_ranges[label] = dict(
                    start=lo,
                    end=hi,
                    steps=n_steps,
                    unique_physical_evaluations=unique_evals,
                    physical_model_fits=phys_fits,
                    logical_model_fits=log_fits,
                    physical_evaluation_seconds=phys_eval_s,
                    logical_evaluation_seconds=log_eval_s,
                    seconds_per_physical_evaluation=(phys_eval_s / unique_evals) if unique_evals else 0.0,
                    seconds_per_physical_fit=(phys_eval_s / phys_fits) if phys_fits else 0.0,
                    proposal_seconds=float(sum(prop_times)),
                    mean_proposal_seconds_per_step=float(np.mean(prop_times)) if prop_times else 0.0,
                    max_proposal_seconds_per_step=float(np.max(prop_times)) if prop_times else 0.0,
                )
            by_method[method] = method_ranges
        cal_rows = summary.get('capacity_calibration', [])
        cal_by_cap = {}
        for cap in sorted({int(r['capacity']) for r in cal_rows}):
            cap_times = [float(r['elapsed_seconds']) for r in cal_rows if int(r['capacity']) == cap]
            cal_by_cap[str(cap)] = dict(
                mean_eval_seconds=float(np.mean(cap_times)),
                count=len(cap_times),
            )
        cal_100 = cal_by_cap.get('100', {}).get('mean_eval_seconds')
        cal_300 = cal_by_cap.get('300', {}).get('mean_eval_seconds')
        cal_600 = cal_by_cap.get('600', {}).get('mean_eval_seconds')
        out[ds] = dict(
            selected_capacities=summary['partition_capacities'],
            methods=by_method,
            calibration_seconds_by_capacity=cal_by_cap,
            capacity_300_to_100_ratio=(cal_300 / cal_100) if (cal_100 and cal_300) else None,
            capacity_600_to_100_ratio=(cal_600 / cal_100) if (cal_100 and cal_600) else None,
            calibration_total_seconds=float(sum(float(r['elapsed_seconds']) for r in cal_rows)),
            assessment_total_seconds=float(sum(float(v.get('elapsed_seconds', 0.0)) for v in summary['assessment'].values())),
            assessment_fits=int(sum(int(v.get('actual_model_fits', 0)) for v in summary['assessment'].values())),
        )
    return out


def _crossed_variance_decomposition(paired_cells: list[dict]) -> dict:
    """Two-way crossed random-effects ANOVA variance components on D[o, m]."""
    opt_ids = sorted({c['optimizer_id'] for c in paired_cells})
    mod_ids = sorted({c['model_schedule_id'] for c in paired_cells})
    O, M = len(opt_ids), len(mod_ids)
    mat = np.full((O, M), np.nan, dtype=float)
    for c in paired_cells:
        mat[opt_ids.index(c['optimizer_id']), mod_ids.index(c['model_schedule_id'])] = float(c['adaptive_minus_planned'])
    if not np.isfinite(mat).all() or O < 2 or M < 2:
        raise ValueError('Crossed variance decomposition requires a complete >=2x2 optimizer-by-model matrix')
    grand = float(mat.mean())
    opt_means = mat.mean(axis=1)
    mod_means = mat.mean(axis=0)
    resid = mat - opt_means[:, None] - mod_means[None, :] + grand
    ms_opt = float(M * np.sum((opt_means - grand) ** 2) / (O - 1))
    ms_mod = float(O * np.sum((mod_means - grand) ** 2) / (M - 1))
    ms_inter = float(np.sum(resid ** 2) / ((O - 1) * (M - 1)))
    var_opt = max(0.0, (ms_opt - ms_inter) / M)
    var_mod = max(0.0, (ms_mod - ms_inter) / O)
    var_inter = max(0.0, ms_inter)
    return dict(
        optimizers=O,
        model_schedules=M,
        mean_diff=grand,
        cell_sd=float(np.std(mat.ravel(), ddof=1)),
        ms_optimizer=ms_opt,
        ms_model_schedule=ms_mod,
        ms_interaction=ms_inter,
        var_optimizer=var_opt,
        var_model_schedule=var_mod,
        var_interaction=var_inter,
    )


def _finite_sample_bootstrap_se(
    assess_records: list[dict],
    checkpoint: int,
    task: str,
    chronological: bool,
    *,
    n_resamples: int,
    seed: int,
) -> dict:
    """Paired bootstrap SE of the mean difference across crossed models on fixed assessment rows."""
    recs = [r for r in assess_records if int(r['checkpoint_evaluations']) == checkpoint]
    by_pair: dict[tuple[int, int], dict[str, dict]] = {}
    for r in recs:
        by_pair.setdefault((int(r['optimizer_id']), int(r['model_schedule_id'])), {})[r['method_id']] = r
    pairs = [pair for _, pair in sorted(by_pair.items())]
    if not pairs or any(set(p) != set(PRIMARY_METHODS) for p in pairs):
        raise ValueError('Incomplete paired assessment records for finite-sample bootstrap')
    y = np.asarray(pairs[0]['Planned_CCD']['labels'])
    n_rows = len(y)
    p_preds = [np.asarray(p['Planned_CCD']['predictions']) for p in pairs]
    a_preds = [np.asarray(p['Sequential_CCD_GP']['predictions']) for p in pairs]
    rng = np.random.default_rng(seed)

    def _eval_idx(idx: np.ndarray) -> float:
        yy = y[idx]
        diffs = []
        for yp, ya in zip(p_preds, a_preds):
            if task == 'regression':
                lp = float(np.sqrt(np.mean((yy.astype(float) - yp[idx].astype(float)) ** 2)))
                la = float(np.sqrt(np.mean((yy.astype(float) - ya[idx].astype(float)) ** 2)))
            else:
                lp = 1.0 - float(f1_score(yy, yp[idx], average='macro', labels=[0, 1], zero_division=0))
                la = 1.0 - float(f1_score(yy, ya[idx], average='macro', labels=[0, 1], zero_division=0))
            diffs.append(la - lp)
        return float(np.mean(diffs))

    row_boots = [_eval_idx(rng.integers(0, n_rows, size=n_rows)) for _ in range(n_resamples)]
    row_se = float(np.std(row_boots, ddof=1))

    block24_se = None
    if chronological and n_rows >= 48:
        block_len = 24
        n_blocks = n_rows // block_len
        block_boots = []
        for _ in range(n_resamples):
            bids = rng.integers(0, n_blocks, size=n_blocks)
            idx = np.concatenate([np.arange(b * block_len, (b + 1) * block_len) for b in bids])
            block_boots.append(_eval_idx(idx))
        block24_se = float(np.std(block_boots, ddof=1))

    baseline_planned_loss = float(np.mean([float(p['Planned_CCD']['assessment_loss']) for p in pairs]))
    return dict(
        pilot_assessment_rows=n_rows,
        baseline_planned_loss=baseline_planned_loss,
        row_bootstrap_se_pilot=row_se,
        block24h_bootstrap_se_pilot=block24_se,
        effective_se_pilot=max(row_se, block24_se) if block24_se is not None else row_se,
        bootstrap_resamples=n_resamples,
    )


def _precision_by_dataset(
    crossed_campaign_dir: Path,
    crossed_plan: dict,
    manifest_counts: dict[str, dict],
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, dict]:
    """Combine crossed search variance decomposition with finite-sample precision floors."""
    checkpoint = 56
    out = {}
    for ds_idx, (ds, info) in enumerate(sorted(manifest_counts.items())):
        summary = _read_json(crossed_campaign_dir / ds / 'pilot_summary.json')
        task = info['task']
        chronological = info['chronological']
        part_rows = [
            c for c in crossed_plan['crossed_assessment']
            if c['dataset_id'] == ds and int(c['checkpoint_evaluations']) == checkpoint
        ]
        if not part_rows:
            raise ValueError(f'Missing checkpoint-{checkpoint} crossed assessment for {ds}')
        decomps = []
        boot_parts = []
        for p_row in sorted(part_rows, key=lambda r: int(r['partition_id'])):
            pid = int(p_row['partition_id'])
            decomps.append(dict(partition_id=pid, **_crossed_variance_decomposition(p_row['paired_cells'])))
            assess_recs = summary['assessment'][str(pid)]['records']
            b_info = _finite_sample_bootstrap_se(
                assess_recs, checkpoint, task, chronological,
                n_resamples=n_resamples, seed=seed + ds_idx * 100 + pid,
            )
            scale_final = math.sqrt(b_info['pilot_assessment_rows'] / info['final_holdout_rows'])
            scale_main_assess = math.sqrt(b_info['pilot_assessment_rows'] / info['main_assessment_rows'])
            b_info['scaled_se_main_assessment'] = b_info['effective_se_pilot'] * scale_main_assess
            b_info['scaled_se_final_holdout'] = b_info['effective_se_pilot'] * scale_final
            boot_parts.append(dict(partition_id=pid, **b_info))

        # Pooled across pilot partitions
        var_opt = float(np.mean([d['var_optimizer'] for d in decomps]))
        var_mod = float(np.mean([d['var_model_schedule'] for d in decomps]))
        var_inter = float(np.mean([d['var_interaction'] for d in decomps]))
        part_means = [d['mean_diff'] for d in decomps]
        var_part = float(np.var(part_means, ddof=1)) if len(part_means) > 1 else 0.0
        baseline_loss = float(np.mean([b['baseline_planned_loss'] for b in boot_parts]))
        margin = (PRACTICAL_MARGINS['classification_abs_macro_f1'] if task == 'classification'
                  else PRACTICAL_MARGINS['regression_relative_rmse'] * baseline_loss)

        conservative_final_se = float(max(b['scaled_se_final_holdout'] for b in boot_parts))
        conservative_main_assess_se = float(max(b['scaled_se_main_assessment'] for b in boot_parts))
        irreducible_final_halfwidth95 = 1.959963984540054 * conservative_final_se
        floor_exceeds_margin = bool(irreducible_final_halfwidth95 > margin)

        out[ds] = dict(
            dataset_id=ds,
            task=task,
            chronological=chronological,
            checkpoint_used=checkpoint,
            baseline_planned_loss=baseline_loss,
            practical_margin=margin,
            margin_definition=('0.005 absolute macro F1' if task == 'classification'
                               else '1% of mean planned pilot assessment RMSE'),
            crossed_variance_pooled=dict(
                var_optimizer=var_opt,
                var_model_schedule=var_mod,
                var_interaction=var_inter,
                between_partition_variance=var_part,
                note='Descriptive two-way crossed estimates from 2 partitions x 4 optimizers x 2 model schedules; partitions overlap.',
            ),
            per_partition_decomposition=decomps,
            finite_sample_precision=dict(
                per_partition_bootstrap=boot_parts,
                conservative_se_main_assessment=conservative_main_assess_se,
                conservative_se_final_holdout=conservative_final_se,
                irreducible_final_halfwidth95=irreducible_final_halfwidth95,
                finite_sample_floor_exceeds_margin=floor_exceeds_margin,
                warning=(
                    f'Irreducible final-holdout 95% half-width ({irreducible_final_halfwidth95:.5f}) '
                    f'exceeds the practical margin ({margin:.5f}) on n_final={info["final_holdout_rows"]}; '
                    'adding optimizer seeds cannot resolve equivalence on this holdout size.'
                    if floor_exceeds_margin else
                    f'Final-holdout size (n_final={info["final_holdout_rows"]}) has irreducible 95% half-width '
                    f'({irreducible_final_halfwidth95:.5f}) below the practical margin ({margin:.5f}).'
                ),
            ),
        )
    return out


def _candidate_allocations(
    probe_costs: dict[str, dict],
    precision_info: dict[str, dict],
    *,
    overhead_multiplier: float,
    remaining_ceiling_hours: float,
    nominal_target_hours: float,
    datasets: list[str],
) -> list[dict]:
    """Evaluate candidate main allocations (P x O x M x max_evals) for cost and precision."""
    n_tasks = len(datasets)
    alpha_adj = 0.05 / n_tasks
    rows = []
    for max_evals in (56, 112):
        checkpoints = [28, 56] if max_evals == 56 else [28, 56, 112]
        for partitions in (4, 6):
            for optimizers in (20, 30):
                for schedules in (2, 3):
                    total_logical_fits = 0
                    total_physical_fits = 0
                    raw_search_s = 0.0
                    raw_prop_s = 0.0
                    raw_cal_assess_s = 0.0
                    cap300_raw_s = 0.0
                    per_dataset_precision = {}

                    for ds in datasets:
                        cost = probe_costs[ds]
                        m_plan = cost['methods']['Planned_CCD']
                        m_adap = cost['methods']['Sequential_CCD_GP']

                        # Exact fit counts for primary matched pair (Planned_CCD + Sequential_CCD_GP)
                        shared_init_evals = partitions * schedules * 28
                        cont_28_56_each = partitions * optimizers * schedules * 28
                        cont_56_112_each = partitions * optimizers * schedules * (56 if max_evals == 112 else 0)
                        phys_search_evals = shared_init_evals + 2 * (cont_28_56_each + cont_56_112_each)
                        log_search_evals = 2 * partitions * optimizers * schedules * max_evals
                        cal_fits = partitions * 6 * 5
                        assess_fits = 2 * partitions * optimizers * schedules * len(checkpoints)
                        total_logical_fits += log_search_evals * 5
                        total_physical_fits += phys_search_evals * 5 + cal_fits + assess_fits

                        # Exact measured range-based search & proposal timings
                        init_s = shared_init_evals * m_plan['0_28']['seconds_per_physical_evaluation']
                        p_28_56_s = cont_28_56_each * m_plan['28_56']['seconds_per_physical_evaluation']
                        a_28_56_s = cont_28_56_each * m_adap['28_56']['seconds_per_physical_evaluation']
                        p_prop_s = cont_28_56_each * m_plan['28_56']['mean_proposal_seconds_per_step']
                        a_prop_s = cont_28_56_each * m_adap['28_56']['mean_proposal_seconds_per_step']
                        p_56_112_s = a_56_112_s = 0.0
                        if max_evals == 112:
                            p_56_112_s = cont_56_112_each * m_plan['56_112']['seconds_per_physical_evaluation']
                            a_56_112_s = cont_56_112_each * m_adap['56_112']['seconds_per_physical_evaluation']
                            p_prop_s += cont_56_112_each * m_plan['56_112']['mean_proposal_seconds_per_step']
                            a_prop_s += cont_56_112_each * m_adap['56_112']['mean_proposal_seconds_per_step']

                        ds_eval_s = init_s + p_28_56_s + a_28_56_s + p_56_112_s + a_56_112_s
                        ds_prop_s = p_prop_s + a_prop_s
                        cal_per_part = cost['calibration_total_seconds']
                        assess_per_fit = (cost['assessment_total_seconds'] / max(1, cost['assessment_fits']))
                        ds_cal_assess_s = partitions * cal_per_part + assess_fits * assess_per_fit

                        ratio_300 = cost['capacity_300_to_100_ratio'] or 2.2
                        raw_search_s += ds_eval_s
                        raw_prop_s += ds_prop_s
                        raw_cal_assess_s += ds_cal_assess_s
                        cap300_raw_s += (ds_eval_s * ratio_300) + ds_prop_s + (partitions * cal_per_part + assess_fits * assess_per_fit * ratio_300)

                        # Crossed + finite-sample precision (2x variance inflation on pilot search components)
                        pr = precision_info[ds]
                        vc = pr['crossed_variance_pooled']
                        margin = pr['practical_margin']
                        # Search variance conditional on the P partitions (averaged over P*O*M cells)
                        var_search_cond = 2.0 * (
                            vc['var_optimizer'] / (partitions * optimizers)
                            + vc['var_model_schedule'] / (partitions * schedules)
                            + vc['var_interaction'] / (partitions * optimizers * schedules)
                        )
                        # Including between-partition variance (conservative upper bound)
                        var_search_with_part = var_search_cond + 2.0 * vc['between_partition_variance'] / partitions
                        se_search_cond = math.sqrt(var_search_cond)
                        se_final_sample = pr['finite_sample_precision']['conservative_se_final_holdout']
                        se_combined_cond = math.sqrt(var_search_cond + se_final_sample ** 2)
                        se_combined_with_part = math.sqrt(var_search_with_part + se_final_sample ** 2)
                        df_working = max(2, partitions * min(optimizers, schedules) - 1)
                        crit_adj = float(stats.t.ppf(1.0 - alpha_adj / 2.0, df_working))
                        power_cond = (
                            two_sided_power(crit_adj, df_working, margin / se_combined_cond)['power']
                            if se_combined_cond > 0 else None
                        )
                        half95_cond = float(stats.t.ppf(0.975, df_working) * se_combined_cond)
                        per_dataset_precision[ds] = dict(
                            practical_margin=margin,
                            se_search_conditional_2x=se_search_cond,
                            se_final_sample_irreducible=se_final_sample,
                            se_combined_conditional=se_combined_cond,
                            se_combined_with_partition_var=se_combined_with_part,
                            halfwidth95_combined_conditional=half95_cond,
                            power_at_margin_combined_conditional=power_cond,
                            halfwidth_within_margin=bool(half95_cond <= margin),
                            finite_sample_floor_exceeds_margin=pr['finite_sample_precision']['finite_sample_floor_exceeds_margin'],
                        )

                    raw_total_h = (raw_search_s + raw_prop_s + raw_cal_assess_s) / 3600.0
                    eff_mult = max(1.15, overhead_multiplier)
                    nominal_primary_h = raw_total_h * eff_mult
                    contingency_2x_h = nominal_primary_h * 2.0
                    cap300_stress_h = (cap300_raw_s / 3600.0) * eff_mult
                    rows.append(dict(
                        allocation=dict(
                            partitions=partitions,
                            optimizer_ids=optimizers,
                            model_schedules=schedules,
                            max_evaluations=max_evals,
                            checkpoints=checkpoints,
                            total_crossed_cells_per_method_per_dataset=partitions * optimizers * schedules,
                        ),
                        fits=dict(
                            logical_search_fits=total_logical_fits,
                            physical_primary_fits=total_physical_fits,
                        ),
                        measured_primary_runtime_hours=dict(
                            raw_compute_hours=raw_total_h,
                            proposal_compute_hours=raw_prop_s / 3600.0,
                            overhead_adjusted_nominal_hours=nominal_primary_h,
                            contingency_2x_hours=contingency_2x_h,
                            capacity_300_stress_hours=cap300_stress_h,
                            fits_within_240h_nominal_primary_only=bool(nominal_primary_h <= nominal_target_hours),
                            fits_within_remaining_ceiling_contingency_2x=bool(contingency_2x_h <= remaining_ceiling_hours),
                            note='Primary search + calibration + checkpoint assessment ONLY; excludes unmeasured response panels, timed arms, secondary comparators, refits, timing sessions, and oracle runs.',
                        ),
                        precision_by_dataset=per_dataset_precision,
                    ))
    return rows


def _summarize_downstream_probe(probe_run: Path, datasets: list[str]) -> dict:
    """Extract measured per-dataset unit costs from a completed development-only main-engine probe."""
    probe_run = Path(probe_run).resolve()
    status = _read_json(probe_run / 'status.json')
    if status.get('state') != 'PROBE_COMPLETE' or status.get('mode') != 'probe':
        raise ValueError(f'Downstream probe must be PROBE_COMPLETE in probe mode: {probe_run}')
    camp = probe_run / 'campaign'
    sf = _read_json(camp / 'search_freeze.json')
    tf = _read_json(camp / 'timed_freeze.json')
    resp = _read_json(camp / 'response_analysis.json')
    base = _read_json(camp / 'baselines_summary.json')
    mm = _read_json(camp / 'model_manifest.json')
    tm = _read_json(camp / 'timing_summary.json')
    if (sf.get('final_outcomes_accessed') or tf.get('final_outcomes_accessed')
            or resp.get('final_outcomes_accessed') or mm.get('final_outcomes_accessed')
            or tm.get('final_outcomes_accessed')):
        raise ValueError('Downstream probe claims final outcome access')

    per_ds = {}
    for ds in datasets:
        # Secondary comparator unit cost (all secondary methods combined for 1 cell)
        sec_eval_s = 0.0
        sec_prop_s = 0.0
        sec_methods = sorted({
            s['method_id'] for s in sf['selections']
            if s['dataset'] == ds and s['tier'] == 'secondary'
        })
        ds_root = camp / ds
        for s in sf['selections']:
            if (s['dataset'] == ds and s['tier'] == 'secondary'
                    and s['checkpoint'] == max(c['checkpoint'] for c in sf['selections'] if c['dataset'] == ds)):
                cdir = (
                    ds_root / 'fixed_search' / str(s['partition_id']) / s['initialization_id']
                    / str(s['optimizer_id']) / str(s['model_schedule_id']) / s['method_id']
                )
                for p in sorted(cdir.glob('evaluation_*.json')):
                    row = _read_json(p)['payload']
                    sec_eval_s += float(row['physical_elapsed_seconds'])
                    sec_prop_s += float(row['proposal_elapsed_seconds'])

        timed_rows = [r for r in tf.get('records', []) if r['dataset'] == ds]
        timed_pair_s = float(sum(float(r['arm_charged_seconds_total']) for r in timed_rows))
        panel_rows = [p for p in resp['panels'] if p['dataset_id'] == ds]
        panel_eval_s = float(sum(float(p['panel_evaluation_seconds']) for p in panel_rows))
        panel_fit_s = float(sum(
            float(a.get('fit_seconds', 0.0)) for p in panel_rows for a in p['assessments']
        ))
        base_s = float(sum(float(v['total_elapsed_seconds']) for v in base['datasets'][ds].values()))
        ds_models = [m for m in mm['models'].values() if m['identity']['dataset'] == ds]
        mean_refit_s = float(np.mean([float(m['fit_seconds']) for m in ds_models])) if ds_models else 0.0
        mean_model_bytes = float(np.mean([int(m['artifact_bytes']) for m in ds_models])) if ds_models else 0.0
        ds_timings = [
            row['elapsed_seconds']
            for k, rows in tm['models'].items()
            if mm['models'][k]['identity']['dataset'] == ds
            for row in rows
        ]
        mean_timing_per_model_session_s = float(np.mean(ds_timings)) if ds_timings else 0.0
        per_ds[ds] = dict(
            secondary_methods_measured=sec_methods,
            secondary_block_per_cell_seconds=sec_eval_s + sec_prop_s,
            timed_primary_pair_per_cell_seconds=timed_pair_s,
            response_panel_per_partition_seconds=panel_eval_s + panel_fit_s,
            baselines_per_partition_seconds=base_s,
            mean_refit_seconds_per_distinct_model=mean_refit_s,
            mean_model_artifact_bytes=mean_model_bytes,
            mean_timing_seconds_per_model_per_session=mean_timing_per_model_session_s,
        )
    return dict(
        probe_run=str(probe_run),
        status_sha256=_sha256(probe_run / 'status.json'),
        active_seconds_at_completion=float(status['active_seconds']),
        per_dataset_unit_costs=per_ds,
    )


def build_combined_allocation_analysis(
    crossed_pilot_run: Path,
    runtime_probe_run: Path,
    cache_dir: Path,
    *,
    extra_pilot_pairs: list[tuple[Path, Path]] | None = None,
    downstream_probe_run: Path | None = None,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    nominal_hours: float = DEFAULT_NOMINAL_HOURS,
    ceiling_hours: float = DEFAULT_CEILING_HOURS,
) -> dict:
    """Reconstruct and synthesize completed development pilots and optional probes into an auditable planning report."""
    crossed_pilot_run = Path(crossed_pilot_run).resolve()
    runtime_probe_run = Path(runtime_probe_run).resolve()
    cache_dir = Path(cache_dir).resolve()

    pilot_pairs = [(crossed_pilot_run, runtime_probe_run)] + [
        (Path(c).resolve(), Path(r).resolve()) for c, r in (extra_pilot_pairs or [])
    ]

    datasets: list[str] = []
    manifest_counts: dict[str, dict] = {}
    crossed_ranges: dict[str, dict] = {}
    probe_ranges: dict[str, dict] = {}
    precision_info: dict[str, dict] = {}
    probe_internal_loss: list[dict] = []
    extra_sources = []

    crossed_status0, crossed_proto0, crossed_plan0 = _load_verified_pilot_run(
        crossed_pilot_run, 'DEVELOPMENT_SEARCH_POOL_ONLY',
    )
    probe_status0, probe_proto0, probe_plan0 = _load_verified_pilot_run(
        runtime_probe_run, 'RUNTIME_PROBE_DEVELOPMENT_ONLY',
    )
    ledger_path = Path(probe_status0['budget_ledger']).resolve()
    if not ledger_path.is_file():
        raise FileNotFoundError(f'Shared active-time budget ledger is missing: {ledger_path}')
    ledger = _read_json(ledger_path)
    crossed_active_s = float(crossed_status0['active_seconds'])
    probe_cumulative_active_s = float(probe_status0['active_seconds'])
    ledger_active_s = float(ledger['active_seconds'])
    if probe_cumulative_active_s < crossed_active_s:
        raise ValueError('Cumulative active_seconds decreased after runtime probe')
    if not extra_pilot_pairs and downstream_probe_run is None:
        if not math.isclose(probe_cumulative_active_s, ledger_active_s, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError('Runtime probe status active_seconds disagrees with shared active_time_budget.json')
    elif ledger_active_s + 1e-6 < probe_cumulative_active_s:
        raise ValueError('Shared active_time_budget.json is less than prior verified probe active_seconds')
    probe_active_delta_s = probe_cumulative_active_s - crossed_active_s
    max_active_hours = float(ledger['max_active_hours'])
    remaining_ceiling_hours = max(0.0, max_active_hours - ledger_active_s / 3600.0)

    total_logical_fits = 0
    total_physical_fits = 0
    total_eval_s = 0.0
    total_prop_s = 0.0
    total_cal_s = 0.0
    total_assess_s = 0.0

    for idx_pair, (c_run, p_run) in enumerate(pilot_pairs):
        if idx_pair == 0:
            c_status, c_proto, c_plan = crossed_status0, crossed_proto0, crossed_plan0
            p_status, p_proto, p_plan = probe_status0, probe_proto0, probe_plan0
        else:
            c_status, c_proto, c_plan = _load_verified_pilot_run(c_run, 'DEVELOPMENT_SEARCH_POOL_ONLY')
            p_status, p_proto, p_plan = _load_verified_pilot_run(p_run, 'RUNTIME_PROBE_DEVELOPMENT_ONLY')
            extra_sources.append(dict(
                crossed_pilot_run=str(c_run),
                crossed_pilot_status_sha256=_sha256(c_run / 'status.json'),
                runtime_probe_run=str(p_run),
                runtime_probe_status_sha256=_sha256(p_run / 'status.json'),
            ))
        if c_proto['datasets'] != p_proto['datasets']:
            raise ValueError('Crossed pilot and runtime probe dataset scopes differ')
        pair_ds = list(c_proto['datasets'])
        datasets.extend(pair_ds)
        mc = _read_manifest_counts(cache_dir, pair_ds)
        manifest_counts.update(mc)
        crossed_ranges.update(_range_cost_breakdown(c_run / 'campaign', pair_ds, [(0, 28), (28, 56)]))
        probe_ranges.update(_range_cost_breakdown(p_run / 'campaign', pair_ds, [(0, 28), (28, 56), (56, 112)]))
        precision_info.update(_precision_by_dataset(
            c_run / 'campaign', c_plan, mc,
            n_resamples=bootstrap_resamples, seed=bootstrap_seed + idx_pair,
        ))
        total_logical_fits += sum(int(r['logical_model_fits']) for r in p_plan['runtime_observed'])
        total_physical_fits += sum(int(r['physical_model_fits']) for r in p_plan['runtime_observed'])
        total_eval_s += sum(float(r['evaluation_seconds']) for r in p_plan['runtime_observed'])
        total_prop_s += sum(float(r['proposal_seconds']) for r in p_plan['runtime_observed'])
        total_cal_s += sum(float(r['calibration_seconds']) for r in p_plan['runtime_observed'])
        total_assess_s += sum(float(r['assessment_seconds']) for r in p_plan['runtime_observed'])
        for c in p_plan['crossed_assessment']:
            diffs = [cell['adaptive_minus_planned'] for cell in c['paired_cells']]
            planned = [cell['planned_assessment_loss'] for cell in c['paired_cells']]
            adaptive = [cell['adaptive_assessment_loss'] for cell in c['paired_cells']]
            probe_internal_loss.append(dict(
                dataset_id=c['dataset_id'],
                partition_id=c['partition_id'],
                checkpoint_evaluations=c['checkpoint_evaluations'],
                mean_planned_internal_loss=float(np.mean(planned)),
                mean_adaptive_internal_loss=float(np.mean(adaptive)),
                mean_adaptive_minus_planned=float(np.mean(diffs)),
                label='DIAGNOSTIC_INTERNAL_ONLY',
            ))

    probe_measured_compute_s = sum(
        float(r['evaluation_seconds']) + float(r['proposal_seconds'])
        + float(r['calibration_seconds']) + float(r['assessment_seconds'])
        for r in probe_plan0['runtime_observed']
    )
    probe_overhead_multiplier = (
        probe_active_delta_s / probe_measured_compute_s if probe_measured_compute_s > 0 else 1.0
    )

    allocations = _candidate_allocations(
        probe_ranges, precision_info,
        overhead_multiplier=probe_overhead_multiplier,
        remaining_ceiling_hours=remaining_ceiling_hours,
        nominal_target_hours=nominal_hours,
        datasets=datasets,
    )

    downstream_summary = (
        _summarize_downstream_probe(downstream_probe_run, datasets)
        if downstream_probe_run is not None else None
    )

    precision_flagged_tasks = [
        ds for ds, pr in precision_info.items()
        if pr['finite_sample_precision']['finite_sample_floor_exceeds_margin']
    ]

    missing_costs = [] if downstream_summary is not None else [
        'response checks (global + local unseen panels with independent model-seed replicates)',
        'equal-wall-clock timed searches for primary pair at frozen reference duration',
        'secondary initialization/comparator blocks (LHS initialization, native LHS, Random, TPE)',
        'frozen model refits on full search/development pools before assessment/final release',
        'separated CPU inference latency sessions with mandatory inter-session gaps',
        'extended known-oracle mechanism suite (Experiment B)',
    ]

    return dict(
        schema=SCHEMA,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        status='MAIN_NOT_READY',
        readiness='UNRESOLVED',
        final_outcomes_used=False,
        main_assessment_used=False,
        sources=dict(
            crossed_pilot_run=str(crossed_pilot_run),
            crossed_pilot_status_sha256=_sha256(crossed_pilot_run / 'status.json'),
            crossed_pilot_planning_sha256=_sha256(crossed_pilot_run / 'campaign' / 'planning_report.json'),
            runtime_probe_run=str(runtime_probe_run),
            runtime_probe_status_sha256=_sha256(runtime_probe_run / 'status.json'),
            runtime_probe_planning_sha256=_sha256(runtime_probe_run / 'campaign' / 'planning_report.json'),
            extra_pilot_sources=extra_sources,
            downstream_probe_source=downstream_summary['probe_run'] if downstream_summary else None,
            active_time_budget_path=str(ledger_path),
            active_time_budget_sha256=_sha256(ledger_path),
        ),
        dataset_population_metadata=manifest_counts,
        active_time_accounting=dict(
            crossed_pilot_active_seconds=crossed_active_s,
            runtime_probe_active_delta_seconds=probe_active_delta_s,
            cumulative_active_seconds=ledger_active_s,
            cumulative_active_hours=ledger_active_s / 3600.0,
            max_active_hours=max_active_hours,
            remaining_active_hours=remaining_ceiling_hours,
            nominal_target_hours=nominal_hours,
            uncertain_interrupted_sessions=int(ledger['uncertain_interrupted_sessions']),
            probe_measured_compute_seconds=probe_measured_compute_s,
            probe_active_to_compute_multiplier=probe_overhead_multiplier,
        ),
        runtime_probe_bindings=dict(
            total_logical_fits=total_logical_fits,
            total_physical_fits=total_physical_fits,
            total_evaluation_seconds=total_eval_s,
            total_proposal_seconds=total_prop_s,
            total_calibration_seconds=total_cal_s,
            total_assessment_seconds=total_assess_s,
            by_dataset_and_range=probe_ranges,
            crossed_pilot_by_dataset_and_range=crossed_ranges,
            diagnostic_internal_loss=probe_internal_loss,
        ),
        downstream_stage_measurements=downstream_summary,
        precision_and_finite_sample_analysis=precision_info,
        candidate_allocations=allocations,
        missing_later_stage_costs=missing_costs,
        blocking_gates=[
            (
                'All downstream stage unit costs have been measured on search-pool data.'
                if downstream_summary is not None else
                'Unmeasured downstream stage costs (response panels, timed arms, refits, timing sessions, oracle suite) must be measured or explicitly bounded before a full-campaign runtime forecast can pass.'
            ),
            (
                f'Finite-sample precision floor exceeds practical margin on: {", ".join(precision_flagged_tasks)}. '
                'Document this precision limit explicitly or obtain a larger fresh source before freezing main protocol; do not widen the margin post-hoc or pour runtime into seeds.'
                if precision_flagged_tasks else
                'All tasks pass finite-sample floor check against practical margins.'
            ),
            'Extended known-oracle mechanism suite (development vs. confirmation split) and full main-stage runner with stage-level pause/resume must pass verification before freezing main protocol.',
            'Researcher approval is required for the concrete main allocation, secondary comparator scope, and frozen measurement contract.',
        ],
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--crossed-pilot', type=Path,
                        default=ROOT / 'output/research_extension_campaign/run')
    parser.add_argument('--runtime-probe', type=Path,
                        default=ROOT / 'output/research_extension_runtime_probe/run')
    parser.add_argument('--extra-crossed-pilot', type=Path, action='append', default=[])
    parser.add_argument('--extra-runtime-probe', type=Path, action='append', default=[])
    parser.add_argument('--downstream-probe', type=Path, default=None)
    parser.add_argument('--cache', type=Path, default=ROOT / 'data/regression_suite')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bootstrap-resamples', type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    args = parser.parse_args(argv)
    if len(args.extra_crossed_pilot) != len(args.extra_runtime_probe):
        parser.error('--extra-crossed-pilot and --extra-runtime-probe must be supplied in matched pairs')

    out_path = args.output.resolve()
    if _is_within(out_path, args.crossed_pilot) or _is_within(out_path, args.runtime_probe):
        raise ValueError('Refusing to write allocation analysis inside a pilot source directory')
    if out_path.exists():
        raise FileExistsError(f'Refusing to overwrite existing planning artifact: {out_path}')

    report = build_combined_allocation_analysis(
        args.crossed_pilot, args.runtime_probe, args.cache,
        extra_pilot_pairs=list(zip(args.extra_crossed_pilot, args.extra_runtime_probe)),
        downstream_probe_run=args.downstream_probe,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    atomic_json(out_path, report)
    print(json.dumps(dict(
        status=report['status'],
        output=str(out_path),
        cumulative_active_hours=round(report['active_time_accounting']['cumulative_active_hours'], 4),
        probe_overhead_multiplier=round(report['active_time_accounting']['probe_active_to_compute_multiplier'], 4),
        candidate_allocations=len(report['candidate_allocations']),
        precision_flagged_tasks=[
            ds for ds, pr in report['precision_and_finite_sample_analysis'].items()
            if pr['finite_sample_precision']['finite_sample_floor_exceeds_margin']
        ],
    ), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

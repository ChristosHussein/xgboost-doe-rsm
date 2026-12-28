"""Deterministic post-hoc diagnostics on frozen Phase C campaign and oracle evidence.

Zero new model training. Computes:
  1. Equal-wall-clock paired crossed inference, evaluation throughput, and GP proposal overhead (Point 8).
  2. Generalization-gap and baseline-contrast diagnostics across checkpoints, including QSAR (Point 9).
  3. Full quadratic vs. stabilized GP global & local surrogate comparisons, paired CIs, and interval widths (Points 10 & 12).
  4. Coded-space design-geometry metrics (fill distance, nearest-neighbor distance, panel distance, concentration) (Point 11).
  5. Paired 3-session CPU latency differences, tail percentiles, repeatability SD, and selected tree depth (Point 13).
  6. Experiment B oracle breakdown by response structure (smooth vs. threshold) and noise regime (Point 16).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr, t

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from extended.common import atomic_json, digest
from extended.extension_stats import crossed_anova_decomposition

SCHEMA = 'research-extension-posthoc-diagnostics-v1'
DATASETS = ('abalone', 'bike_sharing', 'magic_gamma_telescope', 'qsar_biodegradation')


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _paired_t_summary(diffs: np.ndarray) -> dict:
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    crit = float(t.ppf(0.975, n - 1)) if n > 1 else 0.0
    p_val = float(2.0 * t.sf(abs(mean) / se, n - 1)) if se > 0 and n > 1 else (1.0 if mean == 0 else 0.0)
    return dict(mean=mean, sd=sd, se=se, ci95=[mean - crit * se, mean + crit * se], p_value=p_val, n=n)


def _decode_depth(coded) -> int:
    return int(round(6.0 + 3.0 * float(coded[1])))


def _cover_grid(seed: int = 20261206, count: int = 2048) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1.0, 1.0, size=(count, 4))
    pts[:, 1] = (rng.integers(3, 10, size=count) - 6.0) / 3.0
    return pts


def _fixed_search_case_dir(camp: Path, ds: str, p_id: int, o_id: int, m_id: int, mid: str) -> Path:
    """Return fixed-search trajectory directory matching extension_main._case_dir."""
    return camp / ds / 'fixed_search' / str(p_id) / 'ccd' / str(o_id) / str(m_id) / mid


def compute_diagnostics(root: Path = ROOT) -> dict:
    started = time.perf_counter()
    camp = root / 'output/research_extension_main/run/campaign'
    ora_path = root / 'output/research_extension/oracle_mechanisms_confirm/oracle_mechanism_results.json'

    fr_path = camp / 'final_results.json'
    tf_path = camp / 'timed_freeze.json'
    ra_path = camp / 'response_analysis.json'
    ts_path = camp / 'timing_summary.json'
    sf_path = camp / 'search_freeze.json'

    fr = json.loads(fr_path.read_text(encoding='utf-8'))
    tf = json.loads(tf_path.read_text(encoding='utf-8'))
    ra = json.loads(ra_path.read_text(encoding='utf-8'))
    ts = json.loads(ts_path.read_text(encoding='utf-8'))
    ora = json.loads(ora_path.read_text(encoding='utf-8'))

    # 1. Equal-wall-clock paired inference & per-evaluation overhead (Point 8)
    timed_final_map = {}
    timed_depth_map = {}
    for r in fr['records']:
        if r['budget_kind'] == 'wall_clock':
            key = (r['dataset'], r['method_id'], int(r['partition_id']), int(r['optimizer_id']), int(r['model_schedule_id']))
            timed_final_map[key] = float(r['test_loss'])
            timed_depth_map[key] = _decode_depth(r['coded'])

    timed_rec_map = {}
    for r in tf['records']:
        key = (r['dataset'], r['method_id'], int(r['partition_id']), int(r['optimizer_id']), int(r['model_schedule_id']))
        timed_rec_map[key] = r

    timed_analysis = {}
    for ds in DATASETS:
        # 4 partitions x 10 optimizers x 2 model schedules
        diff_arr = np.empty((4, 10, 2), dtype=float)
        elig_seq, elig_plan = [], []
        overruns_seq, overruns_plan = [], []
        charged_seq, charged_plan = [], []
        sel_depth_seq, sel_depth_plan = [], []
        prop_s_seq, fit_s_seq, eval_depth_seq = [], [], []
        prop_s_plan, fit_s_plan, eval_depth_plan = [], [], []
        for p in range(4):
            for o in range(10):
                for m in range(2):
                    ls = timed_final_map[(ds, 'Sequential_CCD_GP__timed', p, o, m)]
                    lp = timed_final_map[(ds, 'Planned_CCD__timed', p, o, m)]
                    diff_arr[p, o, m] = ls - lp
                    sel_depth_seq.append(timed_depth_map[(ds, 'Sequential_CCD_GP__timed', p, o, m)])
                    sel_depth_plan.append(timed_depth_map[(ds, 'Planned_CCD__timed', p, o, m)])
                    rs = timed_rec_map[(ds, 'Sequential_CCD_GP', p, o, m)]
                    rp = timed_rec_map[(ds, 'Planned_CCD', p, o, m)]
                    elig_seq.append(int(rs['eligible_evaluations']))
                    elig_plan.append(int(rp['eligible_evaluations']))
                    overruns_seq.append(int(rs['overrun_evaluations']))
                    overruns_plan.append(int(rp['overrun_evaluations']))
                    charged_seq.append(float(rs['arm_charged_seconds_total']))
                    charged_plan.append(float(rp['arm_charged_seconds_total']))
                    # Read per-evaluation proposal vs fit time from archived raw timed_search files
                    for mid, p_acc, f_acc, d_acc in [
                        ('Sequential_CCD_GP', prop_s_seq, fit_s_seq, eval_depth_seq),
                        ('Planned_CCD', prop_s_plan, fit_s_plan, eval_depth_plan),
                    ]:
                        case_dir = camp / ds / 'timed_search' / str(p) / str(o) / str(m) / mid
                        if case_dir.is_dir():
                            eval_files = sorted(case_dir.glob('evaluation_*.json'))
                            ps, fs, ds_list = [], [], []
                            for ef in eval_files:
                                pay = json.loads(ef.read_text(encoding='utf-8'))['payload']
                                ps.append(float(pay.get('proposal_elapsed_seconds', 0.0)))
                                fs.append(float(pay.get('logical_elapsed_seconds', 0.0)))
                                ds_list.append(_decode_depth(pay['coded']))
                            p_acc.append(float(np.sum(ps)))
                            f_acc.append(float(np.sum(fs)))
                            d_acc.append(float(np.mean(ds_list)))

        crossed = crossed_anova_decomposition(diff_arr)
        df_s = float(crossed['effective_df_crossed'])
        t95 = float(t.ppf(0.975, df_s))
        se_s = float(crossed['se_crossed_conditional'])
        mean_d = float(crossed['mean_difference'])
        p_raw = float(2.0 * t.sf(abs(mean_d) / se_s, df_s)) if se_s > 0 else 1.0
        elig_diff = np.asarray(elig_seq, dtype=float) - np.asarray(elig_plan, dtype=float)
        all_eval_depths = eval_depth_seq + eval_depth_plan
        all_eligs = elig_seq + elig_plan
        rho_depth_elig = float(spearmanr(all_eval_depths, all_eligs).statistic) if len(all_eval_depths) == len(all_eligs) and len(all_eligs) > 2 else None
        timed_analysis[ds] = dict(
            status='POST_HOC_SEARCH_CONDITIONAL',
            time_limit_seconds=float(timed_rec_map[(ds, 'Planned_CCD', 0, 0, 0)]['time_limit_seconds']),
            cells=80,
            mean_loss_seq=float(np.mean([timed_final_map[(ds, 'Sequential_CCD_GP__timed', p, o, m)] for p in range(4) for o in range(10) for m in range(2)])),
            mean_loss_plan=float(np.mean([timed_final_map[(ds, 'Planned_CCD__timed', p, o, m)] for p in range(4) for o in range(10) for m in range(2)])),
            mean_diff=mean_d,
            se_search_conditional=se_s,
            effective_df_crossed=df_s,
            ci95_search_only=[mean_d - t95 * se_s, mean_d + t95 * se_s],
            p_raw_search_only=p_raw,
            eligible_evals_seq=dict(mean=float(np.mean(elig_seq)), sd=float(np.std(elig_seq, ddof=1))),
            eligible_evals_plan=dict(mean=float(np.mean(elig_plan)), sd=float(np.std(elig_plan, ddof=1))),
            eligible_evals_diff=_paired_t_summary(elig_diff),
            overrun_rate_seq=float(np.mean([x > 0 for x in overruns_seq])),
            overrun_rate_plan=float(np.mean([x > 0 for x in overruns_plan])),
            mean_charged_s_seq=float(np.mean(charged_seq)),
            mean_charged_s_plan=float(np.mean(charged_plan)),
            mean_selected_depth_seq=float(np.mean(sel_depth_seq)),
            mean_selected_depth_plan=float(np.mean(sel_depth_plan)),
            mean_evaluated_depth_seq=float(np.mean(eval_depth_seq)) if eval_depth_seq else None,
            mean_evaluated_depth_plan=float(np.mean(eval_depth_plan)) if eval_depth_plan else None,
            mean_total_proposal_s_seq=float(np.mean(prop_s_seq)) if prop_s_seq else None,
            mean_total_fit_s_seq=float(np.mean(fit_s_seq)) if fit_s_seq else None,
            proposal_share_pct_seq=float(100.0 * np.sum(prop_s_seq) / (np.sum(prop_s_seq) + np.sum(fit_s_seq))) if prop_s_seq else None,
            mean_total_proposal_s_plan=float(np.mean(prop_s_plan)) if prop_s_plan else None,
            spearman_eval_depth_vs_eligible_evals=rho_depth_elig,
        )

    # 2. Generalization-gap & baseline-contrast diagnostics (Point 9)
    generalization_gaps = {}
    for ds in DATASETS:
        ds_gap = {}
        for mid in ('Planned_CCD', 'Sequential_CCD_GP', 'Planned_LHS', 'Sequential_LHS_GP'):
            by_cp = {}
            for cp in (28, 56, 112):
                recs = [r for r in fr['records'] if r['dataset'] == ds and r['budget_kind'] == 'fixed_fits' and r['checkpoint'] == cp and r['method_id'] == mid]
                val_arr = np.asarray([float(r['selected_val_loss']) for r in recs], dtype=float)
                tst_arr = np.asarray([float(r['test_loss']) for r in recs], dtype=float)
                gap_arr = tst_arr - val_arr
                by_cp[str(cp)] = dict(
                    mean_val_loss=float(np.mean(val_arr)),
                    mean_test_loss=float(np.mean(tst_arr)),
                    mean_gap_test_minus_val=float(np.mean(gap_arr)),
                    sd_gap=float(np.std(gap_arr, ddof=1)),
                    n=len(recs),
                )
            ds_gap[mid] = by_cp
        # Partition-level contrast against untuned Linear / Logistic baseline (P=4 overlapping partitions)
        lin_by_p = {int(r['partition_id']): float(r['test_loss']) for r in fr['records']
                    if r['dataset'] == ds and r['budget_kind'] == 'untuned' and r['method_id'] == 'Baseline_Linear'}
        def_by_p = {int(r['partition_id']): float(r['test_loss']) for r in fr['records']
                    if r['dataset'] == ds and r['budget_kind'] == 'untuned' and r['method_id'] == 'Baseline_Default_XGB'}
        baseline_contrasts = {}
        for mid in ('Planned_CCD', 'Sequential_CCD_GP'):
            part_diffs_lin, part_diffs_def = [], []
            for p in range(4):
                vals = [float(r['test_loss']) for r in fr['records']
                        if r['dataset'] == ds and r['budget_kind'] == 'fixed_fits' and r['checkpoint'] == 112 and r['method_id'] == mid and int(r['partition_id']) == p]
                m_p = float(np.mean(vals))
                part_diffs_lin.append(m_p - lin_by_p[p])
                part_diffs_def.append(m_p - def_by_p[p])
            baseline_contrasts[mid] = dict(
                minus_linear_by_partition=part_diffs_lin,
                minus_linear_mean=float(np.mean(part_diffs_lin)),
                minus_linear_partition_sd=float(np.std(part_diffs_lin, ddof=1)),
                minus_default_xgb_mean=float(np.mean(part_diffs_def)),
                minus_default_xgb_partition_sd=float(np.std(part_diffs_def, ddof=1)),
            )
        generalization_gaps[ds] = dict(checkpoints=ds_gap, baseline_contrasts=baseline_contrasts)

    # 3. Complete surrogate comparison (Quad vs GP, global & local, widths, coverage, paired CIs) (Points 10 & 12)
    surrogate_comparison = {}
    for ds in DATASETS:
        ds_panels = [p for p in ra['panels'] if p['dataset_id'] == ds]
        ds_comp = {}
        # Index assessments by (partition_id, case_id, method_id, surrogate)
        by_key = {}
        for panel in ds_panels:
            pid = int(panel['partition_id'])
            for a in panel['assessments']:
                by_key[(pid, a['case_id'], a['method_id'], a['surrogate'])] = a
        for mid in ('Planned_CCD', 'Sequential_CCD_GP'):
            arm_d = {}
            for reg in ('global', 'local'):
                for surr in ('quadratic', 'gp'):
                    items = [a['regions'][reg] for (pid, cid, m, s), a in by_key.items() if m == mid and s == surr]
                    arm_d[f'{surr}_{reg}'] = dict(
                        rmse=float(np.mean([x['rmse'] for x in items])),
                        spearman_rho=float(np.mean([x['spearman_rho'] for x in items if x['spearman_rho'] is not None])),
                        coverage95_latent=float(100.0 * np.mean([x['coverage95_latent_mean'] for x in items])),
                        coverage95_replicate=float(100.0 * np.mean([x['coverage95_replicate_mean'] for x in items])),
                        width95_latent=float(np.mean([x['mean_width95_latent_mean'] for x in items])),
                        width95_replicate=float(np.mean([x['mean_width95_replicate_mean'] for x in items])),
                        n=len(items),
                    )
                # Paired GP minus Quadratic RMSE across matched cases
                case_keys = sorted({(pid, cid) for (pid, cid, m, s) in by_key if m == mid and s == 'gp'})
                diffs = np.asarray([
                    by_key[(pid, cid, mid, 'gp')]['regions'][reg]['rmse']
                    - by_key[(pid, cid, mid, 'quadratic')]['regions'][reg]['rmse']
                    for (pid, cid) in case_keys
                ], dtype=float)
                quad_mean = arm_d[f'quadratic_{reg}']['rmse']
                arm_d[f'gp_minus_quad_{reg}_rmse'] = dict(
                    **_paired_t_summary(diffs),
                    rel_pct_change=float(100.0 * np.mean(diffs) / quad_mean),
                    gp_wins=int(np.sum(diffs < -1e-12)),
                )
            ds_comp[mid] = arm_d
        # Paired Planned_CCD minus Sequential_CCD_GP global GP RMSE (matched by partition, schedule, optimizer order within panel)
        plan_g = [a['regions']['global']['rmse'] for panel in ds_panels for a in panel['assessments'] if a['method_id'] == 'Planned_CCD' and a['surrogate'] == 'gp']
        seq_g = [a['regions']['global']['rmse'] for panel in ds_panels for a in panel['assessments'] if a['method_id'] == 'Sequential_CCD_GP' and a['surrogate'] == 'gp']
        plan_q = [a['regions']['global']['rmse'] for panel in ds_panels for a in panel['assessments'] if a['method_id'] == 'Planned_CCD' and a['surrogate'] == 'quadratic']
        seq_q = [a['regions']['global']['rmse'] for panel in ds_panels for a in panel['assessments'] if a['method_id'] == 'Sequential_CCD_GP' and a['surrogate'] == 'quadratic']
        ds_comp['planned_minus_seq_gp_global'] = dict(
            **_paired_t_summary(np.asarray(plan_g) - np.asarray(seq_g)),
            planned_wins=int(np.sum(np.asarray(plan_g) < np.asarray(seq_g))),
        )
        ds_comp['planned_minus_seq_quad_global'] = dict(
            **_paired_t_summary(np.asarray(plan_q) - np.asarray(seq_q)),
            planned_wins=int(np.sum(np.asarray(plan_q) < np.asarray(seq_q))),
        )
        surrogate_comparison[ds] = ds_comp

    # 4. Design-geometry & domain-coverage analysis (Point 11) from raw fixed_search trajectories
    cover = _cover_grid(seed=20261206, count=2048)
    # Map case_id -> (dataset, partition_id, model_schedule_id, optimizer_id, method_id, selected_coded)
    case_meta = {}
    for r in fr['records']:
        if r['budget_kind'] == 'fixed_fits' and r['checkpoint'] == 112 and r['method_id'] in ('Planned_CCD', 'Sequential_CCD_GP'):
            case_meta[r['case_id']] = r

    design_geometry = {}
    for ds in DATASETS:
        ds_panels = [p for p in ra['panels'] if p['dataset_id'] == ds]
        arm_geom = {'Planned_CCD': [], 'Sequential_CCD_GP': []}
        all_fill, all_panel_dist, all_gp_rmse = [], [], []
        for panel in ds_panels:
            g_pts = np.asarray([t_row['coded'] for t_row in panel['targets'] if t_row['region'] == 'global'], dtype=float)
            l_pts = np.asarray([t_row['coded'] for t_row in panel['targets'] if t_row['region'] == 'local'], dtype=float)
            for a in panel['assessments']:
                if a['surrogate'] != 'gp' or a['method_id'] not in arm_geom:
                    continue
                meta = case_meta.get(a['case_id'])
                if meta is None:
                    continue
                p_id, m_id, o_id, mid = int(meta['partition_id']), int(meta['model_schedule_id']), int(meta['optimizer_id']), meta['method_id']
                cdir = _fixed_search_case_dir(camp, ds, p_id, o_id, m_id, mid)
                eval_files = sorted(cdir.glob('evaluation_*.json'))
                if len(eval_files) != 112:
                    raise FileNotFoundError(f'Expected 112 fixed_search evaluations in {cdir}, found {len(eval_files)}')
                pts = np.asarray([json.loads(ef.read_text(encoding='utf-8'))['payload']['coded'] for ef in eval_files], dtype=float)
                uniq = np.unique(pts, axis=0)
                sel = np.asarray(meta['coded'], dtype=float).reshape(1, 4)
                infill = pts[28:]
                # Fill distance & mean cover distance over 2048-point domain cover
                d_cov = cdist(cover, uniq).min(axis=1)
                fill_dist = float(np.max(d_cov))
                mean_cov_dist = float(np.mean(d_cov))
                # Mean nearest-neighbor distance among unique observed coordinates
                d_mat = cdist(uniq, uniq)
                np.fill_diagonal(d_mat, np.inf)
                mean_nn = float(np.mean(d_mat.min(axis=1)))
                # Distance from reserved global & local panel targets to observed points
                d_glob = float(np.mean(cdist(g_pts, uniq).min(axis=1)))
                d_loc = float(np.mean(cdist(l_pts, uniq).min(axis=1)))
                # Concentration of infill points around final selected optimum
                d_sel = cdist(infill, sel).ravel()
                frac_r05 = float(np.mean(d_sel <= 0.5))
                frac_r10 = float(np.mean(d_sel <= 1.0))
                mean_dist_sel = float(np.mean(d_sel))
                boundary_frac = float(np.mean(np.max(np.abs(infill), axis=1) >= 0.9))
                gp_g_rmse = float(a['regions']['global']['rmse'])
                row = dict(
                    fill_distance=fill_dist,
                    mean_cover_distance=mean_cov_dist,
                    mean_nn_distance=mean_nn,
                    unique_points=int(len(uniq)),
                    mean_dist_global_panel=d_glob,
                    mean_dist_local_panel=d_loc,
                    infill_frac_within_0_5=frac_r05,
                    infill_frac_within_1_0=frac_r10,
                    infill_mean_dist_to_selected=mean_dist_sel,
                    infill_boundary_frac=boundary_frac,
                    gp_global_rmse=gp_g_rmse,
                )
                arm_geom[mid].append(row)
                all_fill.append(fill_dist)
                all_panel_dist.append(d_glob)
                all_gp_rmse.append(gp_g_rmse)

        summary_arms = {}
        for mid, rows in arm_geom.items():
            arm_fill = [r['fill_distance'] for r in rows]
            arm_panel = [r['mean_dist_global_panel'] for r in rows]
            arm_rmse = [r['gp_global_rmse'] for r in rows]
            sp_fill = spearmanr(arm_fill, arm_rmse)
            sp_panel = spearmanr(arm_panel, arm_rmse)
            summary_arms[mid] = {
                k: float(np.mean([r[k] for r in rows]))
                for k in (
                    'fill_distance', 'mean_cover_distance', 'mean_nn_distance', 'unique_points',
                    'mean_dist_global_panel', 'mean_dist_local_panel',
                    'infill_frac_within_0_5', 'infill_frac_within_1_0',
                    'infill_mean_dist_to_selected', 'infill_boundary_frac',
                )
            }
            summary_arms[mid]['n'] = len(rows)
            summary_arms[mid]['spearman_fill_vs_gp_global_rmse'] = float(sp_fill.statistic)
            summary_arms[mid]['spearman_fill_vs_gp_global_rmse_pvalue'] = float(sp_fill.pvalue)
            summary_arms[mid]['spearman_panel_dist_vs_gp_global_rmse'] = float(sp_panel.statistic)
        design_geometry[ds] = dict(
            arms=summary_arms,
            spearman_fill_vs_gp_global_rmse=float(spearmanr(all_fill, all_gp_rmse).statistic),
            spearman_panel_dist_vs_gp_global_rmse=float(spearmanr(all_panel_dist, all_gp_rmse).statistic),
        )

    # 5. Separated 3-session CPU latency paired diagnostics (Point 13)
    latency_analysis = {}
    for ds in DATASETS:
        lat_map = {}
        sess_sd_map = {}
        depth_map = {}
        for r in fr['records']:
            if r['dataset'] == ds and r['budget_kind'] == 'fixed_fits' and r['checkpoint'] == 112 and r['method_id'] in ('Planned_CCD', 'Sequential_CCD_GP'):
                key = (r['method_id'], int(r['partition_id']), int(r['optimizer_id']), int(r['model_schedule_id']))
                sess_meds = [float(x['median_us']) for x in ts['models'][r['model_key']]]
                lat_map[key] = float(np.median(sess_meds))
                sess_sd_map[key] = float(np.std(sess_meds, ddof=1)) if len(sess_meds) > 1 else 0.0
                depth_map[key] = _decode_depth(r['coded'])
        diff_lat = np.empty((4, 20, 3), dtype=float)
        diff_depth = np.empty((4, 20, 3), dtype=float)
        p_lats, s_lats, p_sds, s_sds, p_depths, s_depths = [], [], [], [], [], []
        for p in range(4):
            for o in range(20):
                for m in range(3):
                    lp = lat_map[('Planned_CCD', p, o, m)]
                    ls = lat_map[('Sequential_CCD_GP', p, o, m)]
                    diff_lat[p, o, m] = ls - lp
                    diff_depth[p, o, m] = depth_map[('Sequential_CCD_GP', p, o, m)] - depth_map[('Planned_CCD', p, o, m)]
                    p_lats.append(lp); s_lats.append(ls)
                    p_sds.append(sess_sd_map[('Planned_CCD', p, o, m)]); s_sds.append(sess_sd_map[('Sequential_CCD_GP', p, o, m)])
                    p_depths.append(depth_map[('Planned_CCD', p, o, m)]); s_depths.append(depth_map[('Sequential_CCD_GP', p, o, m)])
        cr = crossed_anova_decomposition(diff_lat)
        se_s = float(cr['se_crossed_conditional'])
        df_s = float(cr['effective_df_crossed'])
        t95 = float(t.ppf(0.975, df_s))
        md = float(cr['mean_difference'])
        latency_analysis[ds] = dict(
            status='POST_HOC_MICROBENCHMARK_DIAGNOSTIC',
            planned=dict(mean_us=float(np.mean(p_lats)), median_us=float(np.median(p_lats)), p95_us=float(np.quantile(p_lats, 0.95)), mean_session_sd_us=float(np.mean(p_sds)), mean_depth=float(np.mean(p_depths))),
            sequential=dict(mean_us=float(np.mean(s_lats)), median_us=float(np.median(s_lats)), p95_us=float(np.quantile(s_lats, 0.95)), mean_session_sd_us=float(np.mean(s_sds)), mean_depth=float(np.mean(s_depths))),
            seq_minus_planned_us=dict(mean=md, se_search_conditional=se_s, ci95_search_only=[md - t95 * se_s, md + t95 * se_s], pct_change=float(100.0 * md / np.mean(p_lats))),
            seq_minus_planned_depth_mean=float(np.mean(diff_depth)),
        )

    # 6. Experiment B disaggregated oracle breakdown by structure x noise regime (Point 16)
    recs = ora['records']
    cases = sorted({r['case'] for r in recs})
    regimes = sorted({r['noise_regime'] for r in recs})
    by_case = {}
    for c in cases:
        sub = [r for r in recs if r['case'] == c]
        m_reg = {}
        for mid in ('Planned_CCD', 'Sequential_CCD_GP', 'Random_Pool_CCD', 'Planned_LHS', 'Sequential_LHS_GP'):
            vals = [float(s['true_regret']) for r in sub if r['method'] == mid for s in r['checkpoint_selections'] if s['checkpoint'] == 112]
            m_reg[mid] = float(np.mean(vals))
        pairs = defaultdict(dict)
        for r in sub:
            s112 = next(s for s in r['checkpoint_selections'] if s['checkpoint'] == 112)
            pairs[(r['noise_regime'], r['repeat'])][r['method']] = float(s112['true_regret'])
        diffs = [v['Sequential_CCD_GP'] - v['Planned_CCD'] for v in pairs.values()]
        by_case[c] = dict(
            smooth=(c != 'threshold'),
            mean_regret=m_reg,
            seq_minus_plan_mean=float(np.mean(diffs)),
            seq_wins=int(sum(d < -1e-12 for d in diffs)),
            total_pairs=len(diffs),
        )
    by_regime = {}
    for reg in regimes:
        sub = [r for r in recs if r['noise_regime'] == reg]
        m_reg = {}
        for mid in ('Planned_CCD', 'Sequential_CCD_GP', 'Random_Pool_CCD', 'Planned_LHS', 'Sequential_LHS_GP'):
            vals = [float(s['true_regret']) for r in sub if r['method'] == mid for s in r['checkpoint_selections'] if s['checkpoint'] == 112]
            m_reg[mid] = float(np.mean(vals))
        pairs = defaultdict(dict)
        for r in sub:
            s112 = next(s for s in r['checkpoint_selections'] if s['checkpoint'] == 112)
            pairs[(r['case'], r['repeat'])][r['method']] = float(s112['true_regret'])
        diffs = [v['Sequential_CCD_GP'] - v['Planned_CCD'] for v in pairs.values()]
        by_regime[reg] = dict(
            mean_regret=m_reg,
            seq_minus_plan_mean=float(np.mean(diffs)),
            seq_wins=int(sum(d < -1e-12 for d in diffs)),
            total_pairs=len(diffs),
        )
    matrix_case_regime = {}
    for c in cases:
        matrix_case_regime[c] = {}
        for reg in regimes:
            sub = [r for r in recs if r['case'] == c and r['noise_regime'] == reg]
            gp_v = [float(s['true_regret']) for r in sub if r['method'] == 'Sequential_CCD_GP' for s in r['checkpoint_selections'] if s['checkpoint'] == 112]
            pl_v = [float(s['true_regret']) for r in sub if r['method'] == 'Planned_CCD' for s in r['checkpoint_selections'] if s['checkpoint'] == 112]
            matrix_case_regime[c][reg] = dict(
                seq_ccd_gp=float(np.mean(gp_v)),
                planned_ccd=float(np.mean(pl_v)),
                diff=float(np.mean(gp_v) - np.mean(pl_v)),
            )

    payload = dict(
        schema=SCHEMA,
        status='POST_HOC_ARCHIVED_DIAGNOSTICS_COMPLETE',
        retraining_performed=False,
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=float(time.perf_counter() - started),
        source_sha256={
            'final_results.json': _sha256(fr_path),
            'timed_freeze.json': _sha256(tf_path),
            'response_analysis.json': _sha256(ra_path),
            'timing_summary.json': _sha256(ts_path),
            'search_freeze.json': _sha256(sf_path),
            'oracle_mechanisms_confirm': _sha256(ora_path),
        },
        timed_analysis=timed_analysis,
        generalization_gaps=generalization_gaps,
        surrogate_comparison=surrogate_comparison,
        design_geometry=design_geometry,
        latency_analysis=latency_analysis,
        oracle_breakdown=dict(by_case=by_case, by_regime=by_regime, matrix_case_regime=matrix_case_regime),
    )
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'output/research_extension/campaign_posthoc_diagnostics.json')
    args = parser.parse_args()
    res = compute_diagnostics(ROOT)
    atomic_json(args.output, res)
    print(f"Post-hoc archived diagnostics complete in {res['elapsed_seconds']:.1f}s -> {args.output}")


if __name__ == '__main__':
    main()

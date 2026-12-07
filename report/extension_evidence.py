"""Build Phase C (research extension) metrics, tables, and figures from frozen evidence."""
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t


DATASETS = [
    ('abalone', 'Abalone', 'Abalone', 'Regression (RMSE)', '.5f', '.6f'),
    ('bike_sharing', 'BikeSharing', 'Bike Sharing', 'Temporal reg. (RMSE)', '.3f', '.4f'),
    ('magic_gamma_telescope', 'Magic', 'MAGIC Gamma', 'Classif. (F1 loss)', '.5f', '.6f'),
    ('qsar_biodegradation', 'Qsar', 'QSAR Biodeg.', 'Classif. (F1 loss)', '.5f', '.6f'),
]

ORACLE_METHODS = [
    ('Random_Pool_CCD', 'RandPool', 'Random-pool CCD'),
    ('Planned_CCD', 'PlanCcd', 'Planned CCD'),
    ('Sequential_CCD_GP', 'SeqCcd', 'Sequential CCD--GP'),
    ('Planned_LHS', 'PlanLhs', 'Planned LHS'),
    ('Sequential_LHS_GP', 'SeqLhs', 'Sequential LHS--GP'),
]

REAL_METHODS = [
    ('Sequential_CCD_GP', 'SeqCcd', 'Sequential CCD--GP'),
    ('Planned_CCD', 'PlanCcd', 'Planned CCD'),
    ('Sequential_LHS_GP', 'SeqLhs', 'Sequential LHS--GP'),
    ('Planned_LHS', 'PlanLhs', 'Planned LHS'),
    ('Random_Pool_CCD', 'RandPool', 'Random-pool CCD'),
    ('Native_LHS', 'NatLhs', 'Native LHS'),
    ('Random_Search', 'RandSearch', 'Random search'),
    ('TPE_SingleObj', 'Tpe', 'Single-obj. TPE'),
]

VERDICT_TEXT = {
    'STATISTICALLY_SIGNIFICANT_MAGNITUDE_UNCERTAIN': 'Significant (mag. uncertain)',
    'PRACTICALLY_EQUIVALENT': 'Practically equivalent',
    'INCONCLUSIVE_INSUFFICIENT_PRECISION': 'Inconclusive (precision)',
    'PRACTICALLY_SIGNIFICANT': 'Practically significant',
}

ABLATION_ARMS = [
    ('legacy', 'Leg', 'Legacy GP (base)'),
    ('bounds_only', 'Bnd', 'Bounds-only GP'),
    ('restarts_only', 'Rst', 'Restarts-only GP'),
    ('stabilized', 'Stab', 'Stabilized GP (both)'),
]

ORACLE_CASES = [
    ('additive', 'Add', 'Additive (smooth)'),
    ('interaction', 'Int', 'Interaction (smooth)'),
    ('interior_shifted', 'Shift', 'Interior shifted (smooth)'),
    ('nonlinear', 'Nonlin', 'Nonlinear (smooth)'),
    ('threshold', 'Thresh', 'Threshold (discontinuous)'),
]

ORACLE_REGIMES = [
    ('noiseless', 'Noiseless', 'Noiseless regime'),
    ('low', 'Low', 'Low-noise regime'),
    ('high', 'High', 'High-noise regime'),
    ('heteroscedastic', 'Hetero', 'Heteroscedastic regime'),
]

EXP_CAL_SCENARIOS = [
    ('null_zero', 'Null', 'Null (zero effect)'),
    ('margin_boundary', 'Bnd', 'Margin boundary'),
    ('nonzero_two_margins', 'TwoM', 'Nonzero (two margins)'),
    ('model_schedule_dominated', 'ModDom', 'Model-schedule dominated'),
    ('heavy_tailed_t3', 'Heavy', 'Heavy-tailed (df three)'),
    ('heteroscedastic_cells', 'Hetero', 'Heteroscedastic cells'),
    ('temporal_ar1_block24', 'Temp', 'Temporal AR-one (daily blocks)'),
    ('small_sample_qsar_like', 'Small', 'Small-sample QSAR-like'),
    ('partition_overlap_shift', 'PartShift', 'Partition-overlap shift'),
]


def _display(values):
    rounded = np.round(np.asarray(values, dtype=float), 8)
    return np.where(rounded == 0, 0.0, rounded)


def _read(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def _paired_t_ci(diffs):
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    crit = float(student_t.ppf(0.975, n - 1)) if n > 1 else 0.0
    return mean, mean - crit * se, mean + crit * se


def _summarize_oracle_raw(data: dict) -> dict:
    """Compute Experiment B oracle summary statistics directly from raw trajectory records."""
    recs = data['records']
    cases = sorted({r['case'] for r in recs})
    regimes = sorted({r['noise_regime'] for r in recs})
    checkpoints = sorted({s['checkpoint'] for r in recs for s in r['checkpoint_selections']})
    max_cp = max(checkpoints)

    regret_by_cp_method = {}
    for cp in checkpoints:
        for method_id, _, _ in ORACLE_METHODS:
            strata_means = []
            for case in cases:
                for reg in regimes:
                    vals = [
                        float(s['true_regret'])
                        for r in recs
                        if r['case'] == case and r['noise_regime'] == reg and r['method'] == method_id
                        for s in r['checkpoint_selections']
                        if s['checkpoint'] == cp
                    ]
                    if vals:
                        strata_means.append(float(np.mean(vals)))
            regret_by_cp_method[(cp, method_id)] = float(np.mean(strata_means))

    def _paired_wins(m_a, m_b):
        wins, ties, losses, diffs = 0, 0, 0, []
        for case in cases:
            for reg in regimes:
                by_rm = {}
                for r in recs:
                    if r['case'] == case and r['noise_regime'] == reg:
                        s_max = next(s for s in r['checkpoint_selections'] if s['checkpoint'] == max_cp)
                        by_rm[(r['repeat'], r['method'])] = float(s_max['true_regret'])
                for rep in sorted({rep for rep, _ in by_rm}):
                    d = by_rm[(rep, m_a)] - by_rm[(rep, m_b)]
                    diffs.append(d)
                    if d < -1e-12:
                        wins += 1
                    elif d > 1e-12:
                        losses += 1
                    else:
                        ties += 1
        return dict(wins=wins, ties=ties, losses=losses, total=len(diffs), mean_diff=float(np.mean(diffs)))

    def _surrogate_strata_means(method_id, family):
        g_rmse, l_rmse, shap_rmse, sobol_rmse = [], [], [], []
        for case in cases:
            for reg in regimes:
                items = [
                    s for r in recs
                    if r['case'] == case and r['noise_regime'] == reg and r['method'] == method_id
                    for s in r['surrogates']
                    if s['checkpoint'] == max_cp and s['surrogate'] == family and s['status'] == 'OBSERVED'
                ]
                g_rmse.append(float(np.mean([s['regions']['global']['latent_rmse'] for s in items])))
                l_rmse.append(float(np.mean([s['regions']['local']['latent_rmse'] for s in items])))
                shap_rmse.append(float(np.mean([s['attribution']['shap_value_rmse'] for s in items])))
                sobol_rmse.append(float(np.mean([s['attribution']['total_effect_rmse'] for s in items])))
        return dict(
            global_rmse=float(np.mean(g_rmse)),
            local_rmse=float(np.mean(l_rmse)),
            shap_rmse=float(np.mean(shap_rmse)),
            sobol_rmse=float(np.mean(sobol_rmse)),
        )

    gp_fits = [
        s for r in recs for s in r['surrogates']
        if s['checkpoint'] == max_cp and s['surrogate'] == 'gp' and s['status'] == 'OBSERVED'
    ]
    collapse_count = sum(
        1 for s in gp_fits
        if any('length_scale is close to the specified lower bound' in w for w in s.get('fit_warnings', []))
    )
    max_discrep = max(float(c['max_absolute_discrepancy']) for c in data['oracle_checks'])

    return dict(
        trajectories=len(recs),
        cases=len(cases),
        regimes=len(regimes),
        strata=len(cases) * len(regimes),
        checkpoints=checkpoints,
        max_cp=max_cp,
        regret_by_cp_method=regret_by_cp_method,
        gp_seq_ccd=_surrogate_strata_means('Sequential_CCD_GP', 'gp'),
        quad_seq_ccd=_surrogate_strata_means('Sequential_CCD_GP', 'quadratic'),
        collapse_count=collapse_count,
        gp_fit_count=len(gp_fits),
        collapse_pct=100.0 * collapse_count / len(gp_fits),
        max_discrep=max_discrep,
        seq_vs_plan=_paired_wins('Sequential_CCD_GP', 'Planned_CCD'),
        seq_vs_rand=_paired_wins('Sequential_CCD_GP', 'Random_Pool_CCD'),
        lhs_seq_vs_plan=_paired_wins('Sequential_LHS_GP', 'Planned_LHS'),
        records=recs,
    )


def emit_extension(root: Path, out: Path, metric, table, save_figure):
    """Emit all Phase C metrics, LaTeX tables, and deterministic vector figures."""
    ext_root = root / 'output/research_extension'
    camp_root = root / 'output/research_extension_main/run/campaign'
    proto_path = root / 'output/research_extension_main/worker/frozen_protocol.json'
    budget_path = root / 'output/research_extension_campaign/run/active_time_budget.json'

    oracle_paths = {
        'DevLeg': ext_root / 'oracle_mechanisms_dev/oracle_mechanism_results.json',
        'DevStab': ext_root / 'oracle_mechanisms_dev_stabilized/oracle_mechanism_results.json',
        'Confirm': ext_root / 'oracle_mechanisms_confirm/oracle_mechanism_results.json',
    }
    oracle_stats = {tag: _summarize_oracle_raw(_read(path)) for tag, path in oracle_paths.items()}

    # 1. Experiment B: Known-oracle mechanism suite metrics, summary table, and disaggregated breakdown
    c_conf = oracle_stats['Confirm']
    metric('COracleTrajPerSuite', c_conf['trajectories'], oracle_paths['Confirm'], 'len(records)', '.0f', 'protocol')
    metric('COracleTotalTraj', sum(s['trajectories'] for s in oracle_stats.values()), oracle_paths['Confirm'], '3 * len(records) across dev legacy, dev stabilized, confirmation', '.0f', 'protocol')
    metric('COracleCases', c_conf['cases'], oracle_paths['Confirm'], 'distinct analytical oracle cases', '.0f', 'protocol')
    metric('COracleNoiseRegimes', c_conf['regimes'], oracle_paths['Confirm'], 'distinct oracle noise regimes', '.0f', 'protocol')
    metric('COracleStrata', c_conf['strata'], oracle_paths['Confirm'], 'case x noise_regime strata count', '.0f', 'protocol')
    metric('COracleMaxDiscrep', max(s['max_discrep'] for s in oracle_stats.values()), oracle_paths['DevLeg'], 'max oracle_checks.max_absolute_discrepancy across all three suites', '.2e')
    metric('COracleConfirmDiscrep', c_conf['max_discrep'], oracle_paths['Confirm'], 'max oracle_checks.max_absolute_discrepancy on confirmation suite', '.2e')
    metric('COracleLegacyCollapseCount', oracle_stats['DevLeg']['collapse_count'], oracle_paths['DevLeg'], 'GP lower-bound length-scale collapse count at cp=112', '.0f')
    metric('COracleConfirmCollapseCount', c_conf['collapse_count'], oracle_paths['Confirm'], 'GP lower-bound length-scale collapse count at cp=112', '.0f')
    metric('COracleConfirmSeqPlanWins', c_conf['seq_vs_plan']['wins'], oracle_paths['Confirm'], 'Sequential_CCD_GP vs Planned_CCD paired wins at cp=112', '.0f')
    metric('COracleConfirmSeqPlanTies', c_conf['seq_vs_plan']['ties'], oracle_paths['Confirm'], 'Sequential_CCD_GP vs Planned_CCD paired ties at cp=112', '.0f')
    metric('COracleConfirmSeqPlanLosses', c_conf['seq_vs_plan']['losses'], oracle_paths['Confirm'], 'Sequential_CCD_GP vs Planned_CCD paired losses at cp=112', '.0f')
    metric('COracleConfirmPairTotal', c_conf['seq_vs_plan']['total'], oracle_paths['Confirm'], 'paired oracle instances per contrast at cp=112', '.0f', 'protocol')
    metric('COracleConfirmSeqPlanDiff', c_conf['seq_vs_plan']['mean_diff'], oracle_paths['Confirm'], 'Sequential_CCD_GP minus Planned_CCD mean regret at cp=112', '.4f')
    metric('COracleConfirmSeqRandWins', c_conf['seq_vs_rand']['wins'], oracle_paths['Confirm'], 'Sequential_CCD_GP vs Random_Pool_CCD paired wins at cp=112', '.0f')
    metric('COracleConfirmLhsWins', c_conf['lhs_seq_vs_plan']['wins'], oracle_paths['Confirm'], 'Sequential_LHS_GP vs Planned_LHS paired wins at cp=112', '.0f')
    metric('COracleConfirmGpOlsRatio', c_conf['quad_seq_ccd']['global_rmse'] / c_conf['gp_seq_ccd']['global_rmse'], oracle_paths['Confirm'], 'quadratic / stabilized GP global RMSE ratio on Sequential_CCD_GP', '.2f')

    oracle_rows = []
    for method_id, mtag, mlabel in ORACLE_METHODS:
        row = [mlabel + ' regret']
        for stag in ['DevLeg', 'DevStab', 'Confirm']:
            val = oracle_stats[stag]['regret_by_cp_method'][(112, method_id)]
            row.append(metric(f'COra{stag}{mtag}Regret', val, oracle_paths[stag], f'{method_id} mean true regret across strata at cp=112', '.4f'))
        oracle_rows.append(row)
    for key, rtag, rlabel, fmt in [
        (('gp_seq_ccd', 'global_rmse'), 'GpGlobal', 'GP global RMSE (Seq. CCD)', '.4f'),
        (('quad_seq_ccd', 'global_rmse'), 'QuadGlobal', 'Quadratic global RMSE (Seq. CCD)', '.4f'),
        (('gp_seq_ccd', 'local_rmse'), 'GpLocal', 'GP local RMSE (Seq. CCD)', '.4f'),
        (('gp_seq_ccd', 'shap_rmse'), 'GpShap', 'GP oracle SHAP RMSE', '.4f'),
        (('gp_seq_ccd', 'sobol_rmse'), 'GpSobol', 'GP oracle Sobol RMSE', '.4f'),
    ]:
        row = [rlabel]
        for stag in ['DevLeg', 'DevStab', 'Confirm']:
            val = oracle_stats[stag][key[0]][key[1]]
            row.append(metric(f'COra{stag}{rtag}', val, oracle_paths[stag], f'Sequential_CCD_GP {key[0]}.{key[1]} at cp=112', fmt))
        oracle_rows.append(row)
    collapse_row = ['GP length-scale collapse (\\%)']
    for stag in ['DevLeg', 'DevStab', 'Confirm']:
        collapse_row.append(metric(f'COra{stag}CollapsePct', oracle_stats[stag]['collapse_pct'], oracle_paths[stag], 'percent of 500 GP fits hitting lower length-scale bound at cp=112', '.1f'))
    oracle_rows.append(collapse_row)
    table('c_oracles', ['Outcome (budget \\m{CCkptMax})', 'Dev (legacy GP)', 'Dev (stabilized GP)', 'Held-out confirm.'], oracle_rows)

    # Disaggregated Experiment B confirmation breakdown by structure & noise regime (Point 16)
    conf_recs = c_conf['records']
    brk_rows = []
    smooth_wins = 0
    smooth_total = 0
    case_regrets = {}
    for cid, ctag, clabel in ORACLE_CASES:
        sub = [r for r in conf_recs if r['case'] == cid]
        mvals = {}
        for mid in ('Planned_CCD', 'Sequential_CCD_GP', 'Sequential_LHS_GP'):
            mvals[mid] = float(np.mean([
                float(s['true_regret']) for r in sub if r['method'] == mid
                for s in r['checkpoint_selections'] if s['checkpoint'] == 112
            ]))
        pairs = defaultdict(dict)
        for r in sub:
            s112 = next(s for s in r['checkpoint_selections'] if s['checkpoint'] == 112)
            pairs[(r['noise_regime'], r['repeat'])][r['method']] = float(s112['true_regret'])
        diffs = [v['Sequential_CCD_GP'] - v['Planned_CCD'] for v in pairs.values()]
        wins = int(sum(d < -1e-12 for d in diffs))
        tot = len(diffs)
        if cid != 'threshold':
            smooth_wins += wins
            smooth_total += tot
        case_regrets[cid] = mvals
        brk_rows.append([
            clabel,
            metric(f'COraCase{ctag}Plan', mvals['Planned_CCD'], oracle_paths['Confirm'], f'confirm case {cid}: Planned_CCD regret', '.4f'),
            metric(f'COraCase{ctag}Seq', mvals['Sequential_CCD_GP'], oracle_paths['Confirm'], f'confirm case {cid}: Sequential_CCD_GP regret', '.4f'),
            metric(f'COraCase{ctag}Lhs', mvals['Sequential_LHS_GP'], oracle_paths['Confirm'], f'confirm case {cid}: Sequential_LHS_GP regret', '.4f'),
            '$' + metric(f'COraCase{ctag}Diff', float(np.mean(diffs)), oracle_paths['Confirm'], f'confirm case {cid}: Seq minus Plan regret', '+.4f') + '$',
            metric(f'COraCase{ctag}Wins', wins, oracle_paths['Confirm'], f'confirm case {cid}: Seq wins vs Plan', '.0f') + '/'
            + metric(f'COraCase{ctag}Total', tot, oracle_paths['Confirm'], f'confirm case {cid}: pair total', '.0f', 'protocol'),
        ])
    metric('COraSmoothWins', smooth_wins, oracle_paths['Confirm'], 'confirm smooth cases combined Seq wins vs Plan', '.0f')
    metric('COraSmoothTotal', smooth_total, oracle_paths['Confirm'], 'confirm smooth cases combined pair total', '.0f', 'protocol')

    regime_regrets = {}
    for rid, rtag, rlabel in ORACLE_REGIMES:
        sub = [r for r in conf_recs if r['noise_regime'] == rid]
        mvals = {}
        for mid in ('Planned_CCD', 'Sequential_CCD_GP', 'Sequential_LHS_GP'):
            mvals[mid] = float(np.mean([
                float(s['true_regret']) for r in sub if r['method'] == mid
                for s in r['checkpoint_selections'] if s['checkpoint'] == 112
            ]))
        pairs = defaultdict(dict)
        for r in sub:
            s112 = next(s for s in r['checkpoint_selections'] if s['checkpoint'] == 112)
            pairs[(r['case'], r['repeat'])][r['method']] = float(s112['true_regret'])
        diffs = [v['Sequential_CCD_GP'] - v['Planned_CCD'] for v in pairs.values()]
        wins = int(sum(d < -1e-12 for d in diffs))
        tot = len(diffs)
        regime_regrets[rid] = mvals
        brk_rows.append([
            rlabel,
            metric(f'COraReg{rtag}Plan', mvals['Planned_CCD'], oracle_paths['Confirm'], f'confirm regime {rid}: Planned_CCD regret', '.4f'),
            metric(f'COraReg{rtag}Seq', mvals['Sequential_CCD_GP'], oracle_paths['Confirm'], f'confirm regime {rid}: Sequential_CCD_GP regret', '.4f'),
            metric(f'COraReg{rtag}Lhs', mvals['Sequential_LHS_GP'], oracle_paths['Confirm'], f'confirm regime {rid}: Sequential_LHS_GP regret', '.4f'),
            '$' + metric(f'COraReg{rtag}Diff', float(np.mean(diffs)), oracle_paths['Confirm'], f'confirm regime {rid}: Seq minus Plan regret', '+.4f') + '$',
            metric(f'COraReg{rtag}Wins', wins, oracle_paths['Confirm'], f'confirm regime {rid}: Seq wins vs Plan', '.0f') + '/'
            + metric(f'COraReg{rtag}Total', tot, oracle_paths['Confirm'], f'confirm regime {rid}: pair total', '.0f', 'protocol'),
        ])
    table('c_oracle_breakdown', ['Stratum (structure or noise)', 'Planned CCD', 'Seq. CCD--GP', 'Seq. LHS--GP', 'Seq. $-$ Plan.', 'Seq. wins'], brk_rows)

    # 1b. Fresh 2x2 GP Stabilization Factorial Ablation & Bound-Independent Collapse Diagnostics (Points 2 & 3)
    abl_path = ext_root / 'gp_ablation_results.json'
    abl = _read(abl_path)
    assert abl['status'] == 'GP_ABLATION_COMPLETE'
    fs_abl = abl['factorial_summary']
    ls_diag = abl['length_scale_diagnostics']
    pvs = abl['planned_vs_stabilized']

    metric('CAblInstances', abl['instance_count'], abl_path, 'instance_count per arm', '.0f', 'protocol')
    metric('CAblTotalTraj', abl['instance_count'] * len(abl['records_by_arm']), abl_path, 'total matched trajectories in fresh ablation suite', '.0f', 'protocol')
    metric('CAblMaxDiscrep', abl['max_oracle_shap_discrepancy'], abl_path, 'max_oracle_shap_discrepancy', '.2e')
    metric('CAblMicroCut', 0.05, abl_path, 'bound-independent micro length-scale cutoff', '.2f', 'protocol')
    metric('CAblNearCut', 0.105, abl_path, 'common near-stabilized-floor cutoff', '.3f', 'protocol')

    abl_rows = []
    sobol_meds = {}
    for arm_id, atag, alabel in ABLATION_ARMS:
        recs_a = abl['records_by_arm'][arm_id]
        m_reg = fs_abl['true_regret']['arm_means'][arm_id]
        m_glob = fs_abl['global_latent_rmse']['arm_means'][arm_id]
        m_loc = fs_abl['local_latent_rmse']['arm_means'][arm_id]
        m_shap = fs_abl['shap_value_rmse']['arm_means'][arm_id]
        m_sobol = fs_abl['sobol_total_rmse']['arm_means'][arm_id]
        sob_arr = np.asarray([float(r['sobol_total_rmse']) for r in recs_a], dtype=float)
        sobol_meds[arm_id] = float(np.median(sob_arr))
        m_hit = 100.0 * fs_abl['bound_hit_lower']['arm_means'][arm_id]
        m_mic = 100.0 * fs_abl['common_micro_lt_0_05']['arm_means'][arm_id]
        m_near = 100.0 * fs_abl['common_near_floor_le_0_105']['arm_means'][arm_id]
        m_prop = fs_abl['total_proposal_seconds']['arm_means'][arm_id]
        m_fit = fs_abl['final_gp_fit_seconds']['arm_means'][arm_id]
        m_lcov = 100.0 * fs_abl['global_latent_cov95']['arm_means'][arm_id]
        m_ncov = 100.0 * fs_abl['global_noisy_cov95']['arm_means'][arm_id]
        m_fail = 100.0 * fs_abl['convergence_failure']['arm_means'][arm_id]
        metric(f'CAbl{atag}Sobol', m_sobol, abl_path, f'{arm_id}: sobol_total_rmse mean', '.4f' if m_sobol < 10.0 else '.2e')
        metric(f'CAbl{atag}SobolMed', sobol_meds[arm_id], abl_path, f'{arm_id}: sobol_total_rmse median', '.4f')
        metric(f'CAbl{atag}SobolBlowups', int(np.sum(sob_arr > 1.0)), abl_path, f'{arm_id}: count of sobol_total_rmse > 1.0', '.0f')
        metric(f'CAbl{atag}FitSec', m_fit, abl_path, f'{arm_id}: final_gp_fit_seconds mean', '.3f')
        metric(f'CAbl{atag}LatCov', m_lcov, abl_path, f'{arm_id}: global_latent_cov95 pct', '.1f')
        metric(f'CAbl{atag}NoisyCov', m_ncov, abl_path, f'{arm_id}: global_noisy_cov95 pct', '.1f')
        metric(f'CAbl{atag}FailPct', m_fail, abl_path, f'{arm_id}: convergence_failure pct', '.1f')
        metric(f'CAbl{atag}LsMed', ls_diag[arm_id]['min_ls_quantiles']['median'], abl_path, f'{arm_id}: median min_length_scale', '.3f')
        metric(f'CAbl{atag}LsQten', ls_diag[arm_id]['min_ls_quantiles']['q10'], abl_path, f'{arm_id}: q10 min_length_scale', '.4f')
        abl_rows.append([
            alabel,
            metric(f'CAbl{atag}Regret', m_reg, abl_path, f'{arm_id}: true_regret mean', '.4f'),
            metric(f'CAbl{atag}Global', m_glob, abl_path, f'{arm_id}: global_latent_rmse mean', '.4f'),
            metric(f'CAbl{atag}Local', m_loc, abl_path, f'{arm_id}: local_latent_rmse mean', '.4f'),
            metric(f'CAbl{atag}Shap', m_shap, abl_path, f'{arm_id}: shap_value_rmse mean', '.4f'),
            metric(f'CAbl{atag}HitPct', m_hit, abl_path, f'{arm_id}: bound_hit_lower pct', '.1f'),
            metric(f'CAbl{atag}MicroPct', m_mic, abl_path, f'{arm_id}: common_micro_lt_0_05 pct', '.1f'),
            metric(f'CAbl{atag}NearPct', m_near, abl_path, f'{arm_id}: common_near_floor_le_0_105 pct', '.1f'),
            metric(f'CAbl{atag}PropSec', m_prop, abl_path, f'{arm_id}: total_proposal_seconds mean', '.2f'),
        ])
    rst_ls = np.asarray([r['fitted_length_scales'] for r in abl['records_by_arm']['restarts_only']], dtype=float)
    metric('CAblRstDepthMicroPct', 100.0 * float(np.mean(rst_ls[:, 1] < 0.05)), abl_path, 'restarts_only: pct with x2 (depth) length_scale < 0.05', '.1f')
    metric('CAblRstSobolMax', float(np.max([r['sobol_total_rmse'] for r in abl['records_by_arm']['restarts_only']])), abl_path, 'restarts_only: max catastrophic sobol_total_rmse', '.2e')

    for eff_key, etag, elabel in [
        ('main_effect_bounds', 'Bounds', 'Main effect: Tight bounds'),
        ('main_effect_restarts', 'Restarts', 'Main effect: Restarts'),
        ('interaction_bounds_x_restarts', 'Inter', 'Interaction (bounds $\\times$ restarts)'),
    ]:
        row = [elabel]
        for mkey, mtag, scale, fmt in [
            ('true_regret', 'Regret', 1.0, '+.4f'),
            ('global_latent_rmse', 'Global', 1.0, '+.4f'),
            ('local_latent_rmse', 'Local', 1.0, '+.4f'),
            ('shap_value_rmse', 'Shap', 1.0, '+.4f'),
            ('bound_hit_lower', 'HitPct', 100.0, '+.1f'),
            ('common_micro_lt_0_05', 'MicroPct', 100.0, '+.1f'),
            ('common_near_floor_le_0_105', 'NearPct', 100.0, '+.1f'),
            ('total_proposal_seconds', 'PropSec', 1.0, '+.2f'),
        ]:
            ev = fs_abl[mkey][eff_key]
            row.append('$' + metric(f'CAblEff{etag}{mtag}', scale * ev['mean'], abl_path, f'{mkey}.{eff_key}.mean', fmt) + '$')
            if mkey in ('true_regret', 'global_latent_rmse', 'local_latent_rmse', 'shap_value_rmse'):
                metric(f'CAblEff{etag}{mtag}Lo', scale * ev['ci95'][0], abl_path, f'{mkey}.{eff_key}.ci95[0]', fmt)
                metric(f'CAblEff{etag}{mtag}Hi', scale * ev['ci95'][1], abl_path, f'{mkey}.{eff_key}.ci95[1]', fmt)
        abl_rows.append(row)

    table(
        'c_ablation',
        [
            'Arm / factorial effect', 'Regret', 'Global RMSE', 'Local RMSE', 'SHAP RMSE',
            'Bound hit (\\%)', 'Micro ($<\\m{CAblMicroCut}$, \\%)', 'Near ($\\le\\m{CAblNearCut}$, \\%)', 'Prop. (s)',
        ],
        abl_rows,
    )

    # Extra bound-independent collapse-to-RMSE link and fresh Planned_CCD replication macros
    for mkey, mtag in [('true_regret', 'Regret'), ('global_latent_rmse', 'Global'), ('shap_value_rmse', 'Shap')]:
        sl = fs_abl[mkey]['stabilized_minus_legacy']
        metric(f'CAblStabLeg{mtag}Diff', sl['mean'], abl_path, f'{mkey}.stabilized_minus_legacy.mean', '+.4f')
        metric(f'CAblStabLeg{mtag}Lo', sl['ci95'][0], abl_path, f'{mkey}.stabilized_minus_legacy.ci95[0]', '+.4f')
        metric(f'CAblStabLeg{mtag}Hi', sl['ci95'][1], abl_path, f'{mkey}.stabilized_minus_legacy.ci95[1]', '+.4f')
    if ls_diag['legacy']['mean_global_rmse_when_micro'] is not None:
        metric('CAblLegRmseMicro', ls_diag['legacy']['mean_global_rmse_when_micro'], abl_path, 'legacy mean_global_rmse_when_micro', '.4f')
    if ls_diag['legacy']['mean_global_rmse_when_nonmicro'] is not None:
        metric('CAblLegRmseNonMicro', ls_diag['legacy']['mean_global_rmse_when_nonmicro'], abl_path, 'legacy mean_global_rmse_when_nonmicro', '.4f')
    if ls_diag['legacy']['spearman_min_ls_vs_global_rmse'] is not None:
        metric('CAblLegLsRho', ls_diag['legacy']['spearman_min_ls_vs_global_rmse'], abl_path, 'legacy spearman_min_ls_vs_global_rmse', '+.3f')
    if ls_diag['stabilized']['spearman_min_ls_vs_global_rmse'] is not None:
        metric('CAblStabLsRho', ls_diag['stabilized']['spearman_min_ls_vs_global_rmse'], abl_path, 'stabilized spearman_min_ls_vs_global_rmse', '+.3f')
    metric('CAblPlanRegret', pvs['mean_regret_planned_ccd'], abl_path, 'planned_vs_stabilized.mean_regret_planned_ccd', '.4f')
    metric('CAblStabPlanDiff', pvs['mean_diff'], abl_path, 'planned_vs_stabilized.mean_diff', '+.4f')
    metric('CAblStabPlanLo', pvs['ci95'][0], abl_path, 'planned_vs_stabilized.ci95[0]', '+.4f')
    metric('CAblStabPlanHi', pvs['ci95'][1], abl_path, 'planned_vs_stabilized.ci95[1]', '+.4f')
    metric('CAblStabPlanWins', pvs['wins_stabilized'], abl_path, 'planned_vs_stabilized.wins_stabilized', '.0f')
    metric('CAblStabPlanTies', pvs['ties'], abl_path, 'planned_vs_stabilized.ties', '.0f')
    metric('CAblStabPlanLosses', pvs['losses_stabilized'], abl_path, 'planned_vs_stabilized.losses_stabilized', '.0f')

    # 2. Protocol constants, active compute ledger, pre-release & post-release expanded calibration
    proto = _read(proto_path)
    budget = _read(budget_path)
    cal = _read(camp_root / 'inference_calibration.json')
    readiness = _read(camp_root / 'readiness.json')
    assert readiness['status'] == 'READY_FOR_FINAL_RELEASE'

    metric('CDatasetCount', len(proto['datasets']), proto_path, 'len(datasets)', '.0f', 'protocol')
    metric('CPartitions', len(proto['partition_ids']), proto_path, 'len(partition_ids)', '.0f', 'protocol')
    metric('COptSeeds', len(proto['optimizer_ids']), proto_path, 'len(optimizer_ids)', '.0f', 'protocol')
    metric('CModelSchedules', len(proto['model_schedule_ids']), proto_path, 'len(model_schedule_ids)', '.0f', 'protocol')
    metric('CPrimaryCells', len(proto['partition_ids']) * len(proto['optimizer_ids']) * len(proto['model_schedule_ids']), proto_path, 'P * O * M primary crossed cells per arm per dataset', '.0f', 'protocol')
    metric('CSecCells', len(proto['secondary_partition_ids']) * len(proto['secondary_optimizer_ids']) * len(proto['secondary_model_schedule_ids']), proto_path, 'secondary crossed cells per arm per dataset', '.0f', 'protocol')
    metric('CTimedCells', len(proto['timed_search']['partition_ids']) * len(proto['timed_search']['optimizer_ids']) * len(proto['timed_search']['model_schedule_ids']), proto_path, 'equal-wall-clock cells per arm per dataset', '.0f', 'protocol')
    metric('CCkptInit', proto['checkpoints'][0], proto_path, 'checkpoints[0]', '.0f', 'protocol')
    metric('CCkptMid', proto['checkpoints'][1], proto_path, 'checkpoints[1]', '.0f', 'protocol')
    metric('CCkptMax', proto['checkpoints'][2], proto_path, 'checkpoints[2]', '.0f', 'protocol')
    metric('CFolds', proto['folds'], proto_path, 'folds', '.0f', 'protocol')
    metric('CFitThreads', proto['fit_threads'], proto_path, 'fit_threads', '.0f', 'protocol')
    metric('CCapGridLow', proto['capacity_grid'][0], proto_path, 'capacity_grid[0]', '.0f', 'protocol')
    metric('CCapGridMid', proto['capacity_grid'][1], proto_path, 'capacity_grid[1]', '.0f', 'protocol')
    metric('CCapGridHigh', proto['capacity_grid'][2], proto_path, 'capacity_grid[2]', '.0f', 'protocol')
    metric('CBootstrapResamples', proto['bootstrap_resamples'], proto_path, 'bootstrap_resamples', '.0f', 'protocol')
    metric('CGpPoolSize', proto['gp_proposal_kwargs']['pool_size'], proto_path, 'gp_proposal_kwargs.pool_size', '.0f', 'protocol')
    metric('CRespGlobalPts', proto['response_checks']['global_points'], proto_path, 'response_checks.global_points', '.0f', 'protocol')
    metric('CRespLocalPts', proto['response_checks']['local_points'], proto_path, 'response_checks.local_points', '.0f', 'protocol')
    metric('CRespReplicates', proto['response_checks']['replicates'], proto_path, 'response_checks.replicates', '.0f', 'protocol')
    metric('CRespPanels', len(proto['datasets']) * len(proto['response_checks']['partition_ids']), proto_path, 'total post-freeze unseen response panels', '.0f', 'protocol')
    metric('CRespCellsPerTask', len(proto['response_checks']['partition_ids']) * len(proto['response_checks']['optimizer_ids']) * len(proto['response_checks']['model_schedule_ids']), proto_path, 'paired response-surface cells per arm per dataset', '.0f', 'protocol')
    metric('CTimingSessions', proto['inference_timing']['sessions'], proto_path, 'inference_timing.sessions', '.0f', 'protocol')
    metric('CTimingWarmups', proto['inference_timing']['warmups'], proto_path, 'inference_timing.warmups', '.0f', 'protocol')
    metric('CTimingCalls', proto['inference_timing']['calls'], proto_path, 'inference_timing.calls', '.0f', 'protocol')
    metric('CTimingGapSec', proto['inference_timing']['min_gap_seconds'], proto_path, 'inference_timing.min_gap_seconds', '.0f', 'protocol')
    metric('CIntervalLevel', 95.0, camp_root / 'inference_calibration.json', 'nominal 95% confidence interval level', '.0f', 'protocol')
    metric('CActiveHours', budget['active_seconds'] / 3600.0, budget_path, 'active_seconds / 3600', '.2f')
    metric('CBudgetMaxHours', budget['max_active_hours'], budget_path, 'max_active_hours', '.0f', 'protocol')
    metric('CInterruptedSessions', budget['uncertain_interrupted_sessions'], budget_path, 'uncertain_interrupted_sessions', '.0f')
    metric('CCalTrials', cal['scenarios']['null_zero']['trials'], camp_root / 'inference_calibration.json', 'scenarios.null_zero.trials', '.0f', 'protocol')
    metric('CCalNullCov', 100.0 * cal['scenarios']['null_zero']['ci95_empirical_coverage'], camp_root / 'inference_calibration.json', '100 * scenarios.null_zero.ci95_empirical_coverage', '.0f')
    metric('CCalNullRej', 100.0 * cal['scenarios']['null_zero']['diff_rejection_rate'], camp_root / 'inference_calibration.json', '100 * scenarios.null_zero.diff_rejection_rate', '.0f')
    metric('CCalNullTost', 100.0 * cal['scenarios']['null_zero']['tost_equivalence_rate'], camp_root / 'inference_calibration.json', '100 * scenarios.null_zero.tost_equivalence_rate', '.0f')
    metric('CCalNonzeroCov', 100.0 * cal['scenarios']['nonzero_two_margins']['ci95_empirical_coverage'], camp_root / 'inference_calibration.json', '100 * scenarios.nonzero_two_margins.ci95_empirical_coverage', '.0f')
    metric('CCalNonzeroRej', 100.0 * cal['scenarios']['nonzero_two_margins']['diff_rejection_rate'], camp_root / 'inference_calibration.json', '100 * scenarios.nonzero_two_margins.diff_rejection_rate', '.0f')

    # Post-release 5,000-trial expanded calibration table (Point 6)
    exp_cal_path = ext_root / 'expanded_statistical_calibration.json'
    exp_cal = _read(exp_cal_path)
    assert exp_cal['status'] == 'POST_RELEASE_METHODOLOGICAL_VALIDATION'
    assert exp_cal['replaces_prerelease_calibration'] is False
    metric('CExpCalTrials', exp_cal['trials_per_scenario'], exp_cal_path, 'trials_per_scenario', '.0f', 'protocol')
    hf = exp_cal['holm_4task_family']
    metric('CExpCalHolmNullFwer', 100.0 * hf['global_null_diff_fwer']['rate'], exp_cal_path, '100 * holm_4task_family.global_null_diff_fwer.rate', '.2f')
    metric('CExpCalHolmTostFwer', 100.0 * hf['boundary_tost_fwer']['rate'], exp_cal_path, '100 * holm_4task_family.boundary_tost_fwer.rate', '.2f')
    metric('CExpCalHolmMixedFwer', 100.0 * hf['mixed_null_tasks_diff_fwer']['rate'], exp_cal_path, '100 * holm_4task_family.mixed_null_tasks_diff_fwer.rate', '.2f')
    metric('CExpCalHolmMixedPower', 100.0 * hf['mixed_active_task_power']['rate'], exp_cal_path, '100 * holm_4task_family.mixed_active_task_power.rate', '.1f')

    cal_rows = []
    for sc_id, stag, slabel in EXP_CAL_SCENARIOS:
        sc = exp_cal['scenarios'][sc_id]
        cal_rows.append([
            slabel,
            metric(f'CExpCal{stag}CondCov', 100.0 * sc['ci95_coverage_conditional_on_partitions']['rate'], exp_cal_path, f'{sc_id}: conditional ci95 coverage pct', '.1f'),
            metric(f'CExpCal{stag}UncondCov', 100.0 * sc['ci95_coverage_unconditional']['rate'], exp_cal_path, f'{sc_id}: unconditional ci95 coverage pct', '.1f'),
            metric(f'CExpCal{stag}DiffRej', 100.0 * sc['diff_rejection']['rate'], exp_cal_path, f'{sc_id}: diff rejection pct', '.1f'),
            metric(f'CExpCal{stag}Tost', 100.0 * sc['tost_equivalence']['rate'], exp_cal_path, f'{sc_id}: tost equivalence pct', '.1f'),
            metric(f'CExpCal{stag}Prec', 100.0 * sc['precision_adequate']['rate'], exp_cal_path, f'{sc_id}: precision adequate pct', '.1f'),
        ])
    table('c_calibration', ['Scenario (\\m{CExpCalTrials} trials)', 'Cond. cov. (\\%)', 'Uncond. cov. (\\%)', 'Diff. rej. (\\%)', 'TOST equiv. (\\%)', 'Prec. ok (\\%)'], cal_rows)

    # 3. Load main campaign records + archived post-hoc diagnostics
    fa_path = camp_root / 'final_analysis.json'
    fr_path = camp_root / 'final_results.json'
    ma_path = camp_root / 'main_assessment_results.json'
    tf_path = camp_root / 'timed_freeze.json'
    ra_path = camp_root / 'response_analysis.json'
    ts_path = camp_root / 'timing_summary.json'
    ph_path = ext_root / 'campaign_posthoc_diagnostics.json'

    fa = _read(fa_path)
    fr = _read(fr_path)
    ma = _read(ma_path)
    tf = _read(tf_path)
    ra = _read(ra_path)
    ts = _read(ts_path)
    ph = _read(ph_path)
    assert ph['retraining_performed'] is False

    metric('CFinalRecords', len(fr['records']), fr_path, 'len(records) in final_results.json', '.0f')
    metric('CDistinctModels', fr['distinct_models'], fr_path, 'distinct_models in final_results.json', '.0f')
    metric('CTimedRunsTotal', len(tf['records']), tf_path, 'len(records) in timed_freeze.json', '.0f')
    total_fixed_searches = (
        len(proto['datasets']) * len(proto['primary_methods']) * len(proto['partition_ids']) * len(proto['optimizer_ids']) * len(proto['model_schedule_ids'])
        + len(proto['datasets']) * len(proto['secondary_methods']) * len(proto['secondary_partition_ids']) * len(proto['secondary_optimizer_ids']) * len(proto['secondary_model_schedule_ids'])
    )
    metric('CFixedSearchesTotal', total_fixed_searches, proto_path, 'total fixed-fit search trajectories across primary and secondary blocks', '.0f', 'protocol')

    # Phase C methods summary protocol table (c_arms_protocol.tex)
    metric('CCcdUniqueInit', proto['checkpoints'][0] - 3, proto_path, 'distinct FCCD coordinates at cp=28 (16 corners + 8 axial + 1 center)', '.0f', 'protocol')
    metric('CCcdUniqueMid', proto['checkpoints'][1] - 3, proto_path, 'distinct CCD-family coordinates at cp=56', '.0f', 'protocol')
    metric('CCcdUniqueMax', proto['checkpoints'][2] - 3, proto_path, 'distinct CCD-family coordinates at cp=112', '.0f', 'protocol')
    metric('CCcdCenterRepeats', 4, proto_path, 'FCCD center-point evaluations (1 unique + 3 extra repeats)', '.0f', 'protocol')
    metric('CCcdExtraRepeats', 3, proto_path, 'extra repeated evaluations from 4 FCCD center runs', '.0f', 'protocol')
    metric('CTpeStartup', 10, proto_path, 'Optuna TPESampler n_startup_trials', '.0f', 'protocol')
    arms_headers = ['Method arm (tier)', 'Initial design', 'Augmentation rule', 'Distinct / repeats', 'Selection (cells)']
    arms_rows = [
        [
            'Planned CCD (primary)',
            'Shared FCCD (\\m{CCkptInit} evals; \\m{CCcdCenterRepeats} center)',
            'Nested maximin LHS (twelve draws)',
            '\\m{CCcdUniqueInit}/\\m{CCcdUniqueMid}/\\m{CCcdUniqueMax} (+\\m{CCcdExtraRepeats} rep.)',
            'Min CV loss (\\m{CPrimaryCells})',
        ],
        [
            'Seq.\\ CCD--GP (primary)',
            'Shared FCCD (\\m{CCkptInit} evals; \\m{CCcdCenterRepeats} center)',
            'Stabilized GP--EI (\\m{CGpPoolSize}-pt pool)',
            '\\m{CCcdUniqueInit}/\\m{CCcdUniqueMid}/\\m{CCcdUniqueMax} (+\\m{CCcdExtraRepeats} rep.)',
            'Min CV loss (\\m{CPrimaryCells})',
        ],
        [
            'Random-pool CCD (sec.)',
            'Shared FCCD (\\m{CCkptInit} evals; \\m{CCcdCenterRepeats} center)',
            'Uniform draw from \\m{CGpPoolSize}-pt pool',
            '\\m{CCcdUniqueInit}/\\m{CCcdUniqueMid}/\\m{CCcdUniqueMax} (+\\m{CCcdExtraRepeats} rep.)',
            'Min CV loss (\\m{CSecCells})',
        ],
        [
            'Planned LHS (sec.)',
            'Shared rank-fifteen LHS (\\m{CCkptInit} pts)',
            'Nested maximin LHS (twelve draws)',
            '\\m{CCkptInit}/\\m{CCkptMid}/\\m{CCkptMax} (no rep.)',
            'Min CV loss (\\m{CSecCells})',
        ],
        [
            'Seq.\\ LHS--GP (sec.)',
            'Shared rank-fifteen LHS (\\m{CCkptInit} pts)',
            'Stabilized GP--EI (\\m{CGpPoolSize}-pt pool)',
            '\\m{CCkptInit}/\\m{CCkptMid}/\\m{CCkptMax} (no rep.)',
            'Min CV loss (\\m{CSecCells})',
        ],
        [
            'Native LHS (sec.)',
            'Standalone LHS (opt.\\ seed; no rank check)',
            'Nested maximin LHS (twelve draws)',
            '\\m{CCkptInit}/\\m{CCkptMid}/\\m{CCkptMax} (no rep.)',
            'Min CV loss (\\m{CSecCells})',
        ],
        [
            'Random search (sec.)',
            'Optuna uniform continuous + integer depth',
            'Independent Optuna random draws',
            'Up to \\m{CCkptInit}/\\m{CCkptMid}/\\m{CCkptMax}',
            'Min CV loss (\\m{CSecCells})',
        ],
        [
            'Single-obj.\\ TPE (sec.)',
            'Optuna TPE (\\m{CTpeStartup} startup trials)',
            'Optuna single-objective TPE',
            'Up to \\m{CCkptInit}/\\m{CCkptMid}/\\m{CCkptMax}',
            'Min CV loss (\\m{CSecCells})',
        ],
        [
            'Timed primary pair',
            'Shared FCCD (cached logical time charged)',
            'Primary rules until frozen time cap',
            'Eligible before cap (overruns dropped)',
            'Min eligible (\\m{CTimedCells})',
        ],
    ]
    arms_tex = (
        '\\begin{tabular}{lllll}\n\\toprule\n'
        + ' & '.join(arms_headers) + ' \\\\\n\\midrule\n'
        + ''.join(' & '.join(r) + ' \\\\\n' for r in arms_rows)
        + '\\bottomrule\n\\end{tabular}\n'
    )
    (out / 'tables' / 'c_arms_protocol.tex').write_text(arms_tex, encoding='utf-8', newline='\n')

    # Dataset table (c_datasets.tex)
    ds_rows = []
    for ds_id, dtag, dlabel, task_str, _, mfmt in DATASETS:
        search_m = root / f'data/regression_suite/search/{ds_id}/manifest.json'
        sealed_m = root / f'data/regression_suite/sealed/{ds_id}/manifest.json'
        sm = _read(search_m)
        fm = _read(sealed_m)
        trees_vals = sorted({int(r['trees']) for r in fr['records'] if r['dataset'] == ds_id and r['budget_kind'] == 'fixed_fits'})
        t_min = metric(f'CDs{dtag}TreesMin', trees_vals[0], fr_path, f'{ds_id}: min calibrated trees across partitions', '.0f', 'protocol')
        if len(trees_vals) == 1:
            trees_cell = t_min
        else:
            t_max = metric(f'CDs{dtag}TreesMax', trees_vals[-1], fr_path, f'{ds_id}: max calibrated trees across partitions', '.0f', 'protocol')
            trees_cell = f'{t_min}--{t_max}'
        n_search = metric(f'CDs{dtag}SearchRows', sm['development_rows'], search_m, f'{ds_id}: search development_rows', '.0f', 'protocol')
        n_assess = metric(f'CDs{dtag}AssessRows', sm['final_rows'], search_m, f'{ds_id}: main_assessment final_rows', '.0f', 'protocol')
        n_final = metric(f'CDs{dtag}FinalRows', fm['final_rows'], sealed_m, f'{ds_id}: sealed final_rows', '.0f', 'protocol')
        margin = metric(f'CDs{dtag}Margin', proto['practical_margins_by_dataset'][ds_id], proto_path, f'{ds_id}: frozen practical margin', mfmt, 'protocol')
        ds_rows.append([dlabel, task_str, n_search, n_assess, n_final, trees_cell, margin])
    table('c_datasets', ['Dataset', 'Task (loss)', 'Search', 'Assess.', 'Final', 'Trees', 'Margin'], ds_rows)

    metric('CBikeBlockUnits', fa['task_details']['bike_sharing']['final_sample_bootstrap']['resampling_units'], fa_path, 'bike_sharing: 24-hour contiguous bootstrap blocks', '.0f', 'protocol')
    metric('CBikeBlockHours', 24.0, fa_path, 'bike_sharing: contiguous_blocks_24 block length in hours', '.0f', 'protocol')

    # 4. Primary confirmatory Holm family table (c_primary.tex)
    prim_rows = []
    for ds_id, dtag, dlabel, _, _, fmt in DATASETS:
        pf = fa['primary_family_holm'][ds_id]
        diff_m = metric(f'CPrim{dtag}Diff', pf['mean_difference'], fa_path, f'{ds_id}: mean_difference', fmt)
        se_s = metric(f'CPrim{dtag}SeSearch', pf['se_search_conditional'], fa_path, f'{ds_id}: se_search_conditional', fmt)
        se_f = metric(f'CPrim{dtag}SeFinal', pf['se_final_sample'], fa_path, f'{ds_id}: se_final_sample', fmt)
        ci_lo = metric(f'CPrim{dtag}CiLo', pf['ci95_combined'][0], fa_path, f'{ds_id}: ci95_combined[0]', fmt)
        ci_hi = metric(f'CPrim{dtag}CiHi', pf['ci95_combined'][1], fa_path, f'{ds_id}: ci95_combined[1]', fmt)
        metric(f'CPrim{dtag}HalfW', pf['halfwidth95_combined'], fa_path, f'{ds_id}: halfwidth95_combined', fmt)
        p_holm = metric(f'CPrim{dtag}PHolm', pf['diff_p_holm'], fa_path, f'{ds_id}: diff_p_holm', '.4f' if pf['diff_p_holm'] >= 1e-4 else '.2e')
        p_tost = metric(f'CPrim{dtag}PTost', pf['tost_p_holm'], fa_path, f'{ds_id}: tost_p_holm', '.4f' if pf['tost_p_holm'] >= 1e-4 else '.2e')
        prim_rows.append([
            dlabel,
            f'${diff_m}$',
            se_s,
            se_f,
            f'$[{ci_lo},\\,{ci_hi}]$',
            p_holm,
            p_tost,
            VERDICT_TEXT[pf['verdict']],
        ])
    table('c_primary', ['Dataset', 'Mean diff.', 'Search SE', 'Final SE', '\\m{CIntervalLevel}\\% combined CI', '$p_{\\mathrm{Holm}}$', '$p_{\\mathrm{TOST}}$', 'Verdict'], prim_rows)

    # 5. Secondary comparators, equal-wall-clock timed arms, baselines, generalization gaps (c_methods.tex)
    by_final = defaultdict(list)
    by_val = defaultdict(list)
    for r in fr['records']:
        by_final[(r['dataset'], r['budget_kind'], r['checkpoint'], r['method_id'])].append(float(r['test_loss']))
        if r.get('selected_val_loss') is not None:
            by_val[(r['dataset'], r['budget_kind'], r['checkpoint'], r['method_id'])].append(float(r['selected_val_loss']))

    by_tier2 = defaultdict(list)
    for r in ma['records']:
        by_tier2[(r['dataset'], r['budget_kind'], r['checkpoint'], r['method_id'])].append(float(r['loss']))

    for ds_id, dtag, _, _, fmt, _ in DATASETS:
        t2_diff = float(np.mean(by_tier2[(ds_id, 'fixed_fits', 112, 'Sequential_CCD_GP')]) - np.mean(by_tier2[(ds_id, 'fixed_fits', 112, 'Planned_CCD')]))
        metric(f'CTierTwo{dtag}Diff', t2_diff, ma_path, f'{ds_id}: Tier-2 main_assessment Sequential_CCD_GP minus Planned_CCD at cp=112', fmt)

    # QSAR generalization gap macros reconstructed directly from final_results.json (Point 9)
    for mid, mtag in [('Planned_CCD', 'Plan'), ('Sequential_CCD_GP', 'Seq'), ('Planned_LHS', 'PlanLhs'), ('Sequential_LHS_GP', 'SeqLhs')]:
        for cp, cptag in [(28, 'Init'), (56, 'Mid'), (112, 'Max')]:
            metric(f'CGenQsar{mtag}Val{cptag}', float(np.mean(by_val[('qsar_biodegradation', 'fixed_fits', cp, mid)])), fr_path, f'qsar {mid} cp={cp} mean selected_val_loss', '.5f')
            metric(f'CGenQsar{mtag}Test{cptag}', float(np.mean(by_final[('qsar_biodegradation', 'fixed_fits', cp, mid)])), fr_path, f'qsar {mid} cp={cp} mean test_loss', '.5f')
    qsar_lin = float(np.mean(by_final[('qsar_biodegradation', 'untuned', None, 'Baseline_Linear')]))
    metric('CGenQsarPlanLinDiff', float(np.mean(by_final[('qsar_biodegradation', 'fixed_fits', 112, 'Planned_CCD')])) - qsar_lin, fr_path, 'qsar Planned_CCD minus Baseline_Linear test_loss', '+.5f')
    metric('CGenQsarSeqLinDiff', float(np.mean(by_final[('qsar_biodegradation', 'fixed_fits', 112, 'Sequential_CCD_GP')])) - qsar_lin, fr_path, 'qsar Sequential_CCD_GP minus Baseline_Linear test_loss', '+.5f')

    timed_by_dm = defaultdict(list)
    for r in tf['records']:
        timed_by_dm[(r['dataset'], r['method_id'])].append(r)

    for ds_id, dtag, _, _, _, _ in DATASETS:
        metric(f'CTimed{dtag}Limit', timed_by_dm[(ds_id, 'Planned_CCD')][0]['time_limit_seconds'], tf_path, f'{ds_id}: frozen equal-wall-clock limit seconds', '.0f', 'protocol')
        metric(f'CTimed{dtag}SeqElig', float(np.mean([r['eligible_evaluations'] for r in timed_by_dm[(ds_id, 'Sequential_CCD_GP')]])), tf_path, f'{ds_id}: Sequential_CCD_GP mean eligible timed evaluations', '.2f')
        metric(f'CTimed{dtag}PlanElig', float(np.mean([r['eligible_evaluations'] for r in timed_by_dm[(ds_id, 'Planned_CCD')]])), tf_path, f'{ds_id}: Planned_CCD mean eligible timed evaluations', '.2f')

    meth_rows = []
    for method_id, mtag, mlabel in REAL_METHODS:
        row = [mlabel]
        for ds_id, dtag, _, _, fmt, _ in DATASETS:
            val = float(np.mean(by_final[(ds_id, 'fixed_fits', 112, method_id)]))
            row.append(metric(f'CMeth{dtag}{mtag}', val, fr_path, f'{ds_id}: {method_id} cp=112 mean final test_loss', fmt))
        meth_rows.append(row)

    for method_id, mtag, mlabel in [
        ('Sequential_CCD_GP__timed', 'SeqCcdTimed', 'Sequential CCD--GP (timed)'),
        ('Planned_CCD__timed', 'PlanCcdTimed', 'Planned CCD (timed)'),
    ]:
        row = [mlabel]
        for ds_id, dtag, _, _, fmt, _ in DATASETS:
            val = float(np.mean(by_final[(ds_id, 'wall_clock', None, method_id)]))
            row.append(metric(f'CMeth{dtag}{mtag}', val, fr_path, f'{ds_id}: {method_id} mean final test_loss', fmt))
        meth_rows.append(row)

    for method_id, mtag, mlabel in [
        ('Baseline_Default_XGB', 'BaseDef', 'Default XGBoost'),
        ('Baseline_Calibrated_XGB', 'BaseCal', 'Calibrated XGBoost'),
        ('Baseline_Linear', 'BaseLin', 'Linear / logistic baseline'),
    ]:
        row = [mlabel]
        for ds_id, dtag, _, _, fmt, _ in DATASETS:
            val = float(np.mean(by_final[(ds_id, 'untuned', None, method_id)]))
            row.append(metric(f'CMeth{dtag}{mtag}', val, fr_path, f'{ds_id}: {method_id} mean final test_loss', fmt))
        meth_rows.append(row)

    table('c_methods', ['Arm / baseline', 'Abalone (RMSE)', 'Bike (RMSE)', 'MAGIC (F1 loss)', 'QSAR (F1 loss)'], meth_rows)

    # 6. Full post-freeze response-surface fidelity (Quad vs GP global+local + widths + paired wins) (Points 10 & 12)
    resp_by_dmsr = defaultdict(list)
    resp_by_case = defaultdict(dict)
    for panel in ra['panels']:
        ds_id = panel['dataset_id']
        for a in panel['assessments']:
            for reg, rv in a['regions'].items():
                resp_by_dmsr[(ds_id, a['method_id'], a['surrogate'], reg)].append(rv)
                resp_by_case[(ds_id, a['method_id'], reg, a['case_id'])][a['surrogate']] = rv

    resp_rows = []
    for ds_id, dtag, dlabel, _, fmt, _ in DATASETS:
        for i, (method_id, mtag, mlabel) in enumerate([('Planned_CCD', 'Plan', 'Planned CCD'), ('Sequential_CCD_GP', 'Seq', 'Seq. CCD--GP')]):
            qg = float(np.mean([v['rmse'] for v in resp_by_dmsr[(ds_id, method_id, 'quadratic', 'global')]]))
            ql = float(np.mean([v['rmse'] for v in resp_by_dmsr[(ds_id, method_id, 'quadratic', 'local')]]))
            gg = float(np.mean([v['rmse'] for v in resp_by_dmsr[(ds_id, method_id, 'gp', 'global')]]))
            gl = float(np.mean([v['rmse'] for v in resp_by_dmsr[(ds_id, method_id, 'gp', 'local')]]))
            clat = 100.0 * float(np.mean([v['coverage95_latent_mean'] for v in resp_by_dmsr[(ds_id, method_id, 'gp', 'global')]]))
            crep = 100.0 * float(np.mean([v['coverage95_replicate_mean'] for v in resp_by_dmsr[(ds_id, method_id, 'gp', 'global')]]))
            qcrep = 100.0 * float(np.mean([v['coverage95_replicate_mean'] for v in resp_by_dmsr[(ds_id, method_id, 'quadratic', 'global')]]))
            gw_lat = float(np.mean([v['mean_width95_latent_mean'] for v in resp_by_dmsr[(ds_id, method_id, 'gp', 'global')]]))
            gw_rep = float(np.mean([v['mean_width95_replicate_mean'] for v in resp_by_dmsr[(ds_id, method_id, 'gp', 'global')]]))
            qw_rep = float(np.mean([v['mean_width95_replicate_mean'] for v in resp_by_dmsr[(ds_id, method_id, 'quadratic', 'global')]]))

            # Paired GP minus Quad RMSE differences
            g_diffs = [
                v['gp']['rmse'] - v['quadratic']['rmse']
                for (d_, m_, reg_, _), v in resp_by_case.items()
                if d_ == ds_id and m_ == method_id and reg_ == 'global' and 'gp' in v and 'quadratic' in v
            ]
            l_diffs = [
                v['gp']['rmse'] - v['quadratic']['rmse']
                for (d_, m_, reg_, _), v in resp_by_case.items()
                if d_ == ds_id and m_ == method_id and reg_ == 'local' and 'gp' in v and 'quadratic' in v
            ]
            metric(f'CResp{dtag}{mtag}QuadCovRep', qcrep, ra_path, f'{ds_id} {method_id} quadratic global 95% replicate coverage', '.1f')
            metric(f'CResp{dtag}{mtag}QuadWRep', qw_rep, ra_path, f'{ds_id} {method_id} quadratic global 95% replicate width', fmt)
            metric(f'CResp{dtag}{mtag}GpQuadGPct', 100.0 * float(np.mean(g_diffs)) / qg, ra_path, f'{ds_id} {method_id} GP vs Quad global RMSE pct change', '+.1f')
            metric(f'CResp{dtag}{mtag}GpQuadGWins', sum(x < 0 for x in g_diffs), ra_path, f'{ds_id} {method_id} GP wins vs Quad global', '.0f')
            metric(f'CResp{dtag}{mtag}GpQuadLPct', 100.0 * float(np.mean(l_diffs)) / ql, ra_path, f'{ds_id} {method_id} GP vs Quad local RMSE pct change', '+.1f')
            metric(f'CResp{dtag}{mtag}GpQuadLWins', sum(x < 0 for x in l_diffs), ra_path, f'{ds_id} {method_id} GP wins vs Quad local', '.0f')

            resp_rows.append([
                dlabel if i == 0 else '',
                mlabel,
                metric(f'CResp{dtag}{mtag}QuadG', qg, ra_path, f'{ds_id} {method_id} quadratic global RMSE', fmt),
                metric(f'CResp{dtag}{mtag}QuadL', ql, ra_path, f'{ds_id} {method_id} quadratic local RMSE', fmt),
                metric(f'CResp{dtag}{mtag}GpG', gg, ra_path, f'{ds_id} {method_id} GP global RMSE', fmt),
                metric(f'CResp{dtag}{mtag}GpL', gl, ra_path, f'{ds_id} {method_id} GP local RMSE', fmt),
                metric(f'CResp{dtag}{mtag}CovLat', clat, ra_path, f'{ds_id} {method_id} GP global 95% latent coverage', '.1f') + '\\% / '
                + metric(f'CResp{dtag}{mtag}CovRep', crep, ra_path, f'{ds_id} {method_id} GP global 95% replicate coverage', '.1f') + '\\%',
                metric(f'CResp{dtag}{mtag}GpWLat', gw_lat, ra_path, f'{ds_id} {method_id} GP global 95% latent width', fmt) + ' / '
                + metric(f'CResp{dtag}{mtag}GpWRep', gw_rep, ra_path, f'{ds_id} {method_id} GP global 95% replicate width', fmt),
            ])
        sc_ps = ph['surrogate_comparison'][ds_id]['planned_minus_seq_gp_global']
        metric(f'CResp{dtag}PlanSeqGpGWins', sc_ps['planned_wins'], ph_path, f'{ds_id}: Planned_CCD wins over Sequential_CCD_GP on GP global RMSE (of 32)', '.0f')

    table('c_responses', ['Dataset', 'Arm', 'Quad. glob.', 'Quad. loc.', 'GP glob.', 'GP loc.', 'GP cov. (lat./rep.)', 'GP width (lat./rep.)'], resp_rows)

    # 6b. Coded-space design-geometry table (Point 11)
    metric('CGeomRadHalf', 0.5, ph_path, 'coded-space concentration radius 0.5', '.1f', 'protocol')
    metric('CGeomRadOne', 1.0, ph_path, 'coded-space concentration radius 1.0', '.1f', 'protocol')
    geom_rows = []
    for ds_id, dtag, dlabel, _, _, _ in DATASETS:
        gd = ph['design_geometry'][ds_id]
        rho_f = metric(f'CGeom{dtag}RhoFill', gd['spearman_fill_vs_gp_global_rmse'], ph_path, f'{ds_id}: spearman(fill_distance, gp_global_rmse)', '+.3f')
        metric(f'CGeom{dtag}RhoPanel', gd['spearman_panel_dist_vs_gp_global_rmse'], ph_path, f'{ds_id}: spearman(panel_dist, gp_global_rmse)', '+.3f')
        for i, (method_id, mtag, mlabel) in enumerate([('Planned_CCD', 'Plan', 'Planned CCD'), ('Sequential_CCD_GP', 'Seq', 'Seq. CCD--GP')]):
            ga = gd['arms'][method_id]
            geom_rows.append([
                dlabel if i == 0 else '',
                mlabel,
                metric(f'CGeom{dtag}{mtag}Fill', ga['fill_distance'], ph_path, f'{ds_id} {method_id} fill_distance', '.3f'),
                metric(f'CGeom{dtag}{mtag}GlobDist', ga['mean_dist_global_panel'], ph_path, f'{ds_id} {method_id} mean_dist_global_panel', '.3f'),
                metric(f'CGeom{dtag}{mtag}LocDist', ga['mean_dist_local_panel'], ph_path, f'{ds_id} {method_id} mean_dist_local_panel', '.3f'),
                metric(f'CGeom{dtag}{mtag}ConcHalf', 100.0 * ga['infill_frac_within_0_5'], ph_path, f'{ds_id} {method_id} infill pct within 0.5', '.1f'),
                metric(f'CGeom{dtag}{mtag}ConcOne', 100.0 * ga['infill_frac_within_1_0'], ph_path, f'{ds_id} {method_id} infill pct within 1.0', '.1f'),
                metric(f'CGeom{dtag}{mtag}Bnd', 100.0 * ga['infill_boundary_frac'], ph_path, f'{ds_id} {method_id} infill boundary pct', '.1f'),
                ('$' + rho_f + '$') if i == 0 else '',
            ])
    table(
        'c_geometry',
        ['Dataset', 'Arm', 'Fill dist.', 'Glob. dist.', 'Loc. dist.', 'Infill $\\le\\m{CGeomRadHalf}$ (\\%)', 'Infill $\\le\\m{CGeomRadOne}$ (\\%)', 'Bnd. (\\%)', '$\\rho_{\\mathrm{fill}}$'],
        geom_rows,
    )

    # 6c. Equal-wall-clock paired inference, throughput/overhead & separated CPU latency table (Points 8 & 13)
    lat_by_dm = defaultdict(list)
    for r in fr['records']:
        if r['budget_kind'] == 'fixed_fits' and r['checkpoint'] == 112 and r['method_id'] in ('Planned_CCD', 'Sequential_CCD_GP'):
            sess = ts['models'][r['model_key']]
            lat_by_dm[(r['dataset'], r['method_id'])].append(float(np.median([x['median_us'] for x in sess])))

    tl_rows = []
    for ds_id, dtag, dlabel, _, fmt, _ in DATASETS:
        ta = ph['timed_analysis'][ds_id]
        la = ph['latency_analysis'][ds_id]
        metric(f'CLat{dtag}Plan', float(np.mean(lat_by_dm[(ds_id, 'Planned_CCD')])), ts_path, f'{ds_id} Planned_CCD mean 3-session CPU median latency us', '.1f')
        metric(f'CLat{dtag}Seq', float(np.mean(lat_by_dm[(ds_id, 'Sequential_CCD_GP')])), ts_path, f'{ds_id} Sequential_CCD_GP mean 3-session CPU median latency us', '.1f')
        metric(f'CLat{dtag}PlanMed', la['planned']['median_us'], ts_path, f'{ds_id} Planned_CCD median latency us', '.1f')
        metric(f'CLat{dtag}SeqMed', la['sequential']['median_us'], ts_path, f'{ds_id} Sequential_CCD_GP median latency us', '.1f')
        metric(f'CLat{dtag}PlanPnf', la['planned']['p95_us'], ts_path, f'{ds_id} Planned_CCD p95 latency us', '.1f')
        metric(f'CLat{dtag}SeqPnf', la['sequential']['p95_us'], ts_path, f'{ds_id} Sequential_CCD_GP p95 latency us', '.1f')
        metric(f'CLat{dtag}DiffPct', la['seq_minus_planned_us']['pct_change'], ts_path, f'{ds_id} Seq minus Plan CPU latency pct change', '+.2f')
        metric(f'CLat{dtag}SessSdPlan', la['planned']['mean_session_sd_us'], ts_path, f'{ds_id} Planned_CCD session repeatability SD us', '.1f')
        metric(f'CLat{dtag}SessSdSeq', la['sequential']['mean_session_sd_us'], ts_path, f'{ds_id} Sequential_CCD_GP session repeatability SD us', '.1f')
        metric(f'CTimed{dtag}PVal', ta['p_raw_search_only'], ph_path, f'{ds_id} timed search-conditional p-value', '.4f')
        metric(f'CTimed{dtag}PropSec', ta['mean_total_proposal_s_seq'], ph_path, f'{ds_id} timed mean total GP proposal seconds', '.2f')
        metric(f'CTimed{dtag}EvalDepthPlan', ta['mean_evaluated_depth_plan'], ph_path, f'{ds_id} timed Planned_CCD mean evaluated depth', '.2f')
        metric(f'CTimed{dtag}EvalDepthSeq', ta['mean_evaluated_depth_seq'], ph_path, f'{ds_id} timed Sequential_CCD_GP mean evaluated depth', '.2f')

        t_diff = metric(f'CTimed{dtag}Diff', ta['mean_diff'], fr_path, f'{ds_id} timed Seq minus Plan mean test_loss', '+' + fmt)
        t_lo = metric(f'CTimed{dtag}CiLo', ta['ci95_search_only'][0], fr_path, f'{ds_id} timed search-conditional CI95 low', '+' + fmt)
        t_hi = metric(f'CTimed{dtag}CiHi', ta['ci95_search_only'][1], fr_path, f'{ds_id} timed search-conditional CI95 high', '+' + fmt)
        l_diff = metric(f'CLat{dtag}Diff', la['seq_minus_planned_us']['mean'], ts_path, f'{ds_id} paired Seq minus Plan CPU latency us', '+.2f')
        l_lo = metric(f'CLat{dtag}DiffLo', la['seq_minus_planned_us']['ci95_search_only'][0], ts_path, f'{ds_id} paired CPU latency CI95 low us', '+.2f')
        l_hi = metric(f'CLat{dtag}DiffHi', la['seq_minus_planned_us']['ci95_search_only'][1], ts_path, f'{ds_id} paired CPU latency CI95 high us', '+.2f')

        tl_rows.append([
            dlabel,
            f'${t_diff}$ $[{t_lo},\\,{t_hi}]$',
            '$' + metric(f'CTimed{dtag}EvalDiff', ta['eligible_evals_diff']['mean'], tf_path, f'{ds_id} timed eligible eval diff Seq minus Plan', '+.2f') + '$',
            metric(f'CTimed{dtag}PropPct', ta['proposal_share_pct_seq'], ph_path, f'{ds_id} timed GP proposal share pct', '.2f'),
            '$' + metric(f'CTimed{dtag}DepthRho', ta['spearman_eval_depth_vs_eligible_evals'], ph_path, f'{ds_id} timed Spearman(eval_depth, eligible_evals)', '+.3f') + '$',
            f'${l_diff}$ $[{l_lo},\\,{l_hi}]$',
            metric(f'CLat{dtag}SessSdMean', 0.5 * (la['planned']['mean_session_sd_us'] + la['sequential']['mean_session_sd_us']), ts_path, f'{ds_id} mean session repeatability SD us', '.1f'),
            '$' + metric(f'CLat{dtag}DepthDiff', la['seq_minus_planned_depth_mean'], fr_path, f'{ds_id} selected max_depth Seq minus Plan', '+.2f') + '$',
        ])
    table(
        'c_timed_latency',
        ['Dataset', 'Timed diff. (\\m{CIntervalLevel}\\% CI)', 'Eval. $\\Delta$', 'GP prop. (\\%)', 'Depth $\\rho$', 'CPU lat. $\\Delta$ (\\m{CIntervalLevel}\\% CI, $\\mu$s)', 'Sess. SD', 'Depth $\\Delta$'],
        tl_rows,
    )

    # 7. Deterministic vector figures (all rounded to 1e-8, explicit loc=, rational markers ONLY)
    rc = {'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight', 'pdf.compression': 0}

    # Figure C1: Experiment B Oracle Mechanisms
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
        ax = axes[0]
        cats = ['Seq. CCD\nRegret', 'GP Global\nRMSE', 'GP Local\nRMSE', 'GP SHAP\nRMSE', 'GP Sobol\nRMSE', 'Collapse\nRate']
        suite_specs = [
            ('DevLeg', 'Dev (legacy GP)', '#b5523b'),
            ('DevStab', 'Dev (stabilized GP)', '#3566a1'),
            ('Confirm', 'Held-out confirm.', '#27856c'),
        ]
        x = np.arange(len(cats))
        w = 0.25
        for idx, (stag, slabel, col) in enumerate(suite_specs):
            s = oracle_stats[stag]
            vals = _display([
                s['regret_by_cp_method'][(112, 'Sequential_CCD_GP')],
                s['gp_seq_ccd']['global_rmse'],
                s['gp_seq_ccd']['local_rmse'],
                s['gp_seq_ccd']['shap_rmse'],
                s['gp_seq_ccd']['sobol_rmse'],
                s['collapse_pct'] / 100.0,
            ])
            ax.bar(x + (idx - 1) * w, vals, width=w, label=slabel, color=col)
        ax.set_xticks(x, cats, fontsize=8.5)
        ax.set_ylabel('Mean error / rate (lower is better)')
        ax.set_title('GP stabilization: dev vs. held-out confirmation')
        ax.legend(loc='upper right', fontsize=8, frameon=False)

        ax2 = axes[1]
        cps = np.array([28, 56, 112])
        mstyles = [
            ('Sequential_CCD_GP', 'Sequential CCD-GP', '#d47b26', '-o'),
            ('Sequential_LHS_GP', 'Sequential LHS-GP', '#27856c', '-s'),
            ('Planned_CCD', 'Planned CCD', '#3566a1', '--^'),
            ('Planned_LHS', 'Planned LHS', '#7b61a8', '--P'),
            ('Random_Pool_CCD', 'Random-pool CCD', '#7f7f7f', ':x'),
        ]
        for mid, mlabel, col, fmt_s in mstyles:
            ys = _display([c_conf['regret_by_cp_method'][(int(cp), mid)] for cp in cps])
            ax2.plot(cps, ys, fmt_s, color=col, linewidth=1.8, markersize=5, label=mlabel)
        ax2.set_xticks(cps)
        ax2.set(xlabel='Complete evaluation budget', ylabel='Mean true regret (20 strata)', title='Held-out confirmation regret trajectories')
        ax2.legend(loc='upper right', fontsize=8, frameon=False)
        save_figure(fig, 'phase_c_oracles.pdf', list(oracle_paths.values()))

    # Figure C1b: Fresh 2x2 GP Stabilization Factorial Ablation & Length-Scale Diagnostics (Points 2 & 3)
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))
        ax = axes[0]
        m_specs = [
            ('true_regret', 'Regret'),
            ('global_latent_rmse', 'Global\nRMSE'),
            ('local_latent_rmse', 'Local\nRMSE'),
            ('shap_value_rmse', 'SHAP\nRMSE'),
            ('sobol_median', 'Sobol\n(median)'),
        ]
        arm_cols = [
            ('legacy', 'Legacy', '#b5523b'),
            ('bounds_only', 'Bounds only', '#e08b3c'),
            ('restarts_only', 'Restarts only', '#7b61a8'),
            ('stabilized', 'Stabilized (both)', '#27856c'),
        ]
        x = np.arange(len(m_specs))
        w = 0.2
        for idx, (aid, alabel, col) in enumerate(arm_cols):
            vals = _display([sobol_meds[aid] if mk == 'sobol_median' else fs_abl[mk]['arm_means'][aid] for mk, _ in m_specs])
            ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=alabel)
        ax.set_xticks(x, [lbl for _, lbl in m_specs], fontsize=8.5)
        ax.set_ylabel('Mean error across 100 fresh instances')
        ax.set_title('2x2 factorial GP stabilization ablation')
        ax.legend(loc='upper right', fontsize=7.8, frameon=False)

        ax2 = axes[1]
        y_pos = np.arange(len(arm_cols))[::-1]
        for idx, (aid, alabel, col) in enumerate(arm_cols):
            q = ls_diag[aid]['min_ls_quantiles']
            y = float(y_pos[idx])
            q10, q25, q50, q75, q90 = _display([q['q10'], q['q25'], q['median'], q['q75'], q['q90']])
            ax2.plot([q10, q90], [y, y], color=col, linewidth=1.6, zorder=2)
            ax2.plot([q25, q75], [y, y], color=col, linewidth=5.5, solid_capstyle='butt', zorder=3)
            ax2.scatter([q50], [y], color='#111111', marker='o', s=32, zorder=4)
        ax2.axvline(0.05, color='#b5523b', linestyle=':', linewidth=1.2, label='Micro cutoff (0.05)')
        ax2.axvline(0.10, color='#3566a1', linestyle='--', linewidth=1.2, label='Stabilized bound (0.10)')
        ax2.set_xscale('log')
        ax2.set_yticks(y_pos, [lbl for _, lbl, _ in arm_cols])
        ax2.set_xlabel('Learned min ARD length scale (log; q10-q90, IQR, median)')
        ax2.set_title('Bound-independent length-scale distribution')
        ax2.legend(loc='lower left', fontsize=7.8, frameon=True, facecolor='white', framealpha=0.9)
        save_figure(fig, 'phase_c_ablation.pdf', [abl_path])

    # Figure C1c: Disaggregated Experiment B Confirmation Regret by Structure and Noise Regime (Point 16)
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8))
        w = 0.25
        m_bars = [
            ('Planned_CCD', 'Planned CCD', '#3566a1'),
            ('Sequential_CCD_GP', 'Seq. CCD-GP', '#d47b26'),
            ('Sequential_LHS_GP', 'Seq. LHS-GP', '#27856c'),
        ]
        ax = axes[0]
        x1 = np.arange(len(ORACLE_CASES))
        for idx, (mid, mlabel, col) in enumerate(m_bars):
            vals = _display([case_regrets[cid][mid] for cid, _, _ in ORACLE_CASES])
            ax.bar(x1 + (idx - 1) * w, vals, width=w, color=col, label=mlabel)
        ax.set_xticks(x1, ['Additive', 'Interaction', 'Interior\nshifted', 'Nonlinear', 'Threshold\n(discont.)'], fontsize=8.3)
        ax.set_ylabel('Mean true regret (budget 112)')
        ax.set_title('Oracle regret by response structure')
        ax.legend(loc='upper right', fontsize=8, frameon=False)

        ax2 = axes[1]
        x2 = np.arange(len(ORACLE_REGIMES))
        for idx, (mid, mlabel, col) in enumerate(m_bars):
            vals = _display([regime_regrets[rid][mid] for rid, _, _ in ORACLE_REGIMES])
            ax2.bar(x2 + (idx - 1) * w, vals, width=w, color=col, label=mlabel)
        ax2.set_xticks(x2, ['Noiseless', 'Low\nnoise', 'High\nnoise', 'Hetero-\nscedastic'], fontsize=8.5)
        ax2.set_ylim(0, 0.46)
        ax2.set_ylabel('Mean true regret (budget 112)')
        ax2.set_title('Oracle regret by evaluation noise regime')
        ax2.legend(loc='upper center', ncol=3, fontsize=7.6, frameon=False)
        save_figure(fig, 'phase_c_oracle_regimes.pdf', [oracle_paths['Confirm']])

    # Figure C2: Margin-Normalized Primary Confirmatory Forest Plot (fixed-fit + equal-wall-clock CI, rational markers)
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(9.8, 4.0))
        ax.axvspan(-1.0, 1.0, color='#e6f0fa', alpha=0.85, zorder=0, label='Frozen practical margin ($\\pm 1$ margin)')
        ax.axvline(0.0, color='#222222', linestyle='--', linewidth=1.0, zorder=1)
        ax.axvline(-1.0, color='#6c8ebf', linestyle=':', linewidth=0.9, zorder=1)
        ax.axvline(1.0, color='#6c8ebf', linestyle=':', linewidth=0.9, zorder=1)

        ypos = np.arange(len(DATASETS))[::-1]
        for idx, (ds_id, _, dlabel, _, _, _) in enumerate(DATASETS):
            y = float(ypos[idx])
            pf = fa['primary_family_holm'][ds_id]
            ta = ph['timed_analysis'][ds_id]
            margin = float(pf['practical_margin'])
            mean_n = float(_display(pf['mean_difference'] / margin))
            c_lo, c_hi = _display([pf['ci95_combined'][0] / margin, pf['ci95_combined'][1] / margin])
            s_lo, s_hi = _display([pf['ci95_search_only'][0] / margin, pf['ci95_search_only'][1] / margin])
            f_lo, f_hi = _display([pf['ci95_final_sample_only'][0] / margin, pf['ci95_final_sample_only'][1] / margin])
            tm_n = float(_display(ta['mean_diff'] / margin))
            tm_lo, tm_hi = _display([ta['ci95_search_only'][0] / margin, ta['ci95_search_only'][1] / margin])
            t2_n = float(_display((np.mean(by_tier2[(ds_id, 'fixed_fits', 112, 'Sequential_CCD_GP')]) - np.mean(by_tier2[(ds_id, 'fixed_fits', 112, 'Planned_CCD')])) / margin))

            ax.plot([c_lo, c_hi], [y, y], color='#1f4e79', linewidth=3.0, solid_capstyle='round', zorder=3, label='Combined 95% CI (fixed-fit)' if idx == 0 else None)
            ax.plot([s_lo, s_hi], [y + 0.16, y + 0.16], color='#d47b26', linewidth=1.5, zorder=2, label='Search-only 95% CI' if idx == 0 else None)
            ax.plot([f_lo, f_hi], [y - 0.16, y - 0.16], color='#27856c', linewidth=1.5, zorder=2, label='Final-sample 95% CI' if idx == 0 else None)
            ax.plot([tm_lo, tm_hi], [y - 0.30, y - 0.30], color='#b5523b', linewidth=1.3, linestyle='--', zorder=2, label='Equal wall-clock 95% CI (search-only)' if idx == 0 else None)
            ax.scatter([mean_n], [y], color='#1f4e79', marker='o', s=44, zorder=4)
            ax.scatter([t2_n], [y + 0.16], color='#7b61a8', marker='^', s=32, zorder=4, label='Tier-2 assessment mean' if idx == 0 else None)
            ax.scatter([tm_n], [y - 0.30], color='#b5523b', marker='s', s=26, zorder=4)

        ax.set_yticks(ypos, [d[2] for d in DATASETS])
        ax.set_xlim(-3.45, 3.8)
        ax.set_xlabel('Normalized difference: (Sequential CCD-GP minus Planned CCD) / frozen margin   [negative favors GP]')
        ax.set_title('Confirmatory primary family: margin-normalized contrasts and uncertainty decomposition')
        ax.legend(loc='upper right', fontsize=7.6, ncol=1, frameon=True, facecolor='white', framealpha=0.95)
        save_figure(fig, 'phase_c_forest.pdf', [fa_path, fr_path, ma_path, ph_path])

    # Figure C3: Nested Checkpoint Trajectories across the 4 Real Datasets
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.0))
        cps = np.array([28, 56, 112])
        plot_arms = [
            ('Sequential_CCD_GP', 'Sequential CCD-GP', '#d47b26', '-o'),
            ('Planned_CCD', 'Planned CCD', '#3566a1', '--^'),
            ('Sequential_LHS_GP', 'Sequential LHS-GP', '#27856c', '-s'),
            ('Planned_LHS', 'Planned LHS', '#7b61a8', '--P'),
            ('TPE_SingleObj', 'Single-obj. TPE', '#b5523b', '-.+'),
            ('Random_Search', 'Random search', '#7f7f7f', ':x'),
        ]
        for ax, (ds_id, _, dlabel, task_str, _, _) in zip(axes.flat, DATASETS):
            for mid, mlabel, col, fmt_s in plot_arms:
                ys = _display([np.mean(by_final[(ds_id, 'fixed_fits', int(cp), mid)]) for cp in cps])
                ax.plot(cps, ys, fmt_s, color=col, linewidth=1.6, markersize=4.5, label=mlabel)
            def_y = float(_display(np.mean(by_final[(ds_id, 'untuned', None, 'Baseline_Default_XGB')])))
            lin_y = float(_display(np.mean(by_final[(ds_id, 'untuned', None, 'Baseline_Linear')])))
            if ds_id in ('magic_gamma_telescope', 'qsar_biodegradation'):
                ax.axhline(def_y, color='#444444', linestyle='--', linewidth=0.9, label='Default XGBoost')
            if ds_id == 'qsar_biodegradation':
                ax.axhline(lin_y, color='#111111', linestyle=':', linewidth=1.1, label='Logistic baseline')
            ax.set_xticks(cps)
            ax.set_title(f'{dlabel}: {task_str}')
            ax.set_xlabel('Evaluation budget')
            ax.set_ylabel('Final holdout loss')
            if ds_id == 'qsar_biodegradation':
                ax.legend(fontsize=7.2, loc='center right', frameon=True, facecolor='white', framealpha=0.85)
        axes[0, 0].legend(fontsize=7.5, loc='upper right', frameon=True, facecolor='white', framealpha=0.85)
        save_figure(fig, 'phase_c_checkpoints.pdf', [fr_path])

    # Figure C4: Post-Freeze Response-Surface Fidelity (Quad & GP global+local) and Dual Coverage
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))
        x = np.arange(len(DATASETS))
        w = 0.16
        ax = axes[0]
        bars = [
            ('Planned_CCD', 'quadratic', 'global', 'Planned Quad. global', '#9ecae1'),
            ('Planned_CCD', 'gp', 'global', 'Planned GP global', '#3566a1'),
            ('Sequential_CCD_GP', 'quadratic', 'local', 'Seq. Quad. local', '#fdae6b'),
            ('Sequential_CCD_GP', 'gp', 'global', 'Seq. GP global', '#e6550d'),
            ('Sequential_CCD_GP', 'gp', 'local', 'Seq. GP local', '#27856c'),
        ]
        for idx, (mid, surr, reg, blabel, col) in enumerate(bars):
            vals = []
            for ds_id, _, _, _, _, _ in DATASETS:
                denom = float(np.mean([v['rmse'] for v in resp_by_dmsr[(ds_id, 'Planned_CCD', 'quadratic', 'global')]]))
                num = float(np.mean([v['rmse'] for v in resp_by_dmsr[(ds_id, mid, surr, reg)]]))
                vals.append(num / denom)
            ax.bar(x + (idx - 2.0) * w, _display(vals), width=w, color=col, label=blabel)
        ax.axhline(1.0, color='#333333', linestyle='--', linewidth=0.9)
        ax.set_ylim(0, 1.62)
        ax.set_xticks(x, [d[2] for d in DATASETS], fontsize=8.5)
        ax.set_ylabel('RMSE / Planned-CCD quadratic global RMSE')
        ax.set_title('Post-freeze surrogate error (global and local)')
        ax.legend(fontsize=7.1, loc='upper center', ncol=2, frameon=False)

        ax2 = axes[1]
        w2 = 0.2
        cov_bars = [
            ('Planned_CCD', 'coverage95_latent_mean', 'Planned GP (latent)', '#6baed6'),
            ('Planned_CCD', 'coverage95_replicate_mean', 'Planned GP (3-rep.)', '#2171b5'),
            ('Sequential_CCD_GP', 'coverage95_latent_mean', 'Seq. GP (latent)', '#fdae6b'),
            ('Sequential_CCD_GP', 'coverage95_replicate_mean', 'Seq. GP (3-rep.)', '#d94801'),
        ]
        for idx, (mid, ckey, clabel, col) in enumerate(cov_bars):
            vals = [
                100.0 * float(np.mean([v[ckey] for v in resp_by_dmsr[(ds_id, mid, 'gp', 'global')]]))
                for ds_id, _, _, _, _, _ in DATASETS
            ]
            ax2.bar(x + (idx - 1.5) * w2, _display(vals), width=w2, color=col, label=clabel)
        ax2.axhline(95.0, color='#222222', linestyle='--', linewidth=1.0)
        ax2.set_ylim(0, 128)
        ax2.set_xticks(x, [d[2] for d in DATASETS], fontsize=8.5)
        ax2.set_ylabel('Empirical 95% interval coverage (%)')
        ax2.set_title('Stabilized GP global dual interval coverage')
        ax2.legend(fontsize=7.3, loc='upper center', ncol=2, frameon=False)
        save_figure(fig, 'phase_c_responses.pdf', [ra_path])

    # Figure C5: Design Geometry and Optimization vs Global Response-Modeling Trade-Off (Point 11)
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8))
        ax = axes[0]
        x = np.arange(len(DATASETS))
        w = 0.2
        g_bars = [
            ('Planned_CCD', 'fill_distance', 'Planned: fill dist.', '#3566a1'),
            ('Sequential_CCD_GP', 'fill_distance', 'Seq.: fill dist.', '#d47b26'),
            ('Planned_CCD', 'mean_dist_global_panel', 'Planned: panel dist.', '#9ecae1'),
            ('Sequential_CCD_GP', 'mean_dist_global_panel', 'Seq.: panel dist.', '#fdae6b'),
        ]
        for idx, (mid, gkey, glabel, col) in enumerate(g_bars):
            vals = _display([ph['design_geometry'][ds_id]['arms'][mid][gkey] for ds_id, _, _, _, _, _ in DATASETS])
            ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=glabel)
        ax.set_xticks(x, [d[2] for d in DATASETS], fontsize=8.5)
        ax.set_ylim(0, 1.42)
        ax.set_ylabel('Coded-space Euclidean distance')
        ax.set_title('Sampling geometry: coverage vs. adaptive concentration')
        ax.legend(loc='upper center', ncol=2, fontsize=7.5, frameon=False)

        ax2 = axes[1]
        ax2.axvline(0.0, color='#222222', linestyle='--', linewidth=0.9)
        ax2.axhline(1.0, color='#222222', linestyle='--', linewidth=0.9)
        ds_markers = [('o', '#3566a1'), ('s', '#d47b26'), ('^', '#27856c'), ('P', '#b5523b')]
        offsets = [(-0.10, 0.06), (0.06, -0.09), (0.06, 0.05), (-0.42, 0.08)]
        for (ds_id, _, dlabel, _, _, _), (mk, col), (dx, dy) in zip(DATASETS, ds_markers, offsets):
            pf = fa['primary_family_holm'][ds_id]
            opt_norm = float(_display(pf['mean_difference'] / float(pf['practical_margin'])))
            gg_plan = float(np.mean([v['rmse'] for v in resp_by_dmsr[(ds_id, 'Planned_CCD', 'gp', 'global')]]))
            gg_seq = float(np.mean([v['rmse'] for v in resp_by_dmsr[(ds_id, 'Sequential_CCD_GP', 'gp', 'global')]]))
            rmse_ratio = float(_display(gg_seq / gg_plan))
            ax2.scatter([opt_norm], [rmse_ratio], color=col, marker=mk, s=75, zorder=4, label=dlabel)
            ax2.annotate(dlabel, (opt_norm, rmse_ratio), xytext=(opt_norm + dx, rmse_ratio + dy), fontsize=8.2, color='#222222')
        ax2.set_xlim(-1.15, 1.85)
        ax2.set_ylim(0.92, 2.40)
        ax2.set_xlabel('Optimization diff. (Seq. - Plan.) / margin  [left favors Seq.]')
        ax2.set_ylabel('Global GP RMSE ratio (Seq. / Plan.)  [>1 favors Plan.]')
        ax2.set_title('Optimization vs. global response-modeling trade-off')
        ax2.legend(loc='upper right', fontsize=7.8, frameon=True, facecolor='white', framealpha=0.9)
        save_figure(fig, 'phase_c_tradeoff.pdf', [fa_path, ra_path, ph_path])

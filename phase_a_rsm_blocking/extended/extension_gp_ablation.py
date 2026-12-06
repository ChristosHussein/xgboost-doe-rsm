"""Controlled 2x2 factorial GP stabilization ablation on a fresh synthetic oracle suite.

Isolates the main effects and interaction of:
  - Factor A (Bounds): legacy kernel bounds vs. domain-bounded length scales + interior noise init
  - Factor B (Restarts): n_restarts_optimizer=0 vs. n_restarts_optimizer=2

Uses a fresh, independently seeded synthetic confirmation suite (master_seed=20261206),
disjoint from development (941207) and original held-out confirmation (941889), and records
specification-independent learned length-scale diagnostics alongside regret, surrogate RMSE,
interval coverage, SHAP/Sobol attribution error, and GP fitting/proposal wall-clock overhead.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from scipy.stats import norm, spearmanr, t

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from extended.common import atomic_json, digest, seed_for
from extended.explanations import coalition_attributions, explain_response
from extended.extension_oracles import (
    NOISE_REGIMES,
    ORACLE_CASES,
    _observe_point,
    noise_sigma,
    oracle,
    oracle_indices,
    oracle_minimum,
    oracle_shap,
)
from extended.models import fccd, gp_proposal, nested_space_filling_step, space_filling
from extended.responses import panel_coordinates, response_model

SCHEMA = 'research-extension-gp-ablation-v1'
ABLATION_ARMS = ('legacy', 'bounds_only', 'restarts_only', 'stabilized')
FRESH_MASTER_SEED = 20261206


def default_ablation_protocol(mode: str = 'full') -> dict:
    if mode not in ('smoke', 'full'):
        raise ValueError('mode must be smoke or full')
    smoke = mode == 'smoke'
    return dict(
        schema=SCHEMA,
        mode=mode,
        instance_group='ablation_confirmation_fresh',
        master_seed=FRESH_MASTER_SEED,
        disjoint_from_seeds=[941207, 941889],
        cases=['additive', 'threshold'] if smoke else list(ORACLE_CASES),
        noise_regimes=['noiseless', 'high'] if smoke else list(NOISE_REGIMES),
        arms=list(ABLATION_ARMS),
        include_planned_ccd_baseline=True,
        initial_evaluations=28,
        checkpoints=[28, 34] if smoke else [28, 56, 112],
        repeats=1 if smoke else 5,
        global_panel_size=16 if smoke else 32,
        local_panel_size=10 if smoke else 16,
        attribution_samples=256 if smoke else 2048,
        gp_pool_size=256 if smoke else 2048,
        common_collapse_thresholds=[0.05, 0.105],
        synthetic_only=True,
        final_outcomes_accessed=False,
    )


def _extract_gp_diagnostics(fitted) -> dict:
    kernel = fitted.fit.kernel_
    ls = np.asarray(kernel.k1.k2.length_scale, dtype=float).ravel()
    sig_var = float(kernel.k1.k1.constant_value)
    noise_lvl = float(kernel.k2.noise_level)
    warns = list(fitted.warnings)
    min_ls = float(np.min(ls))
    return dict(
        fitted_length_scales=[float(v) for v in ls],
        min_length_scale=min_ls,
        median_length_scale=float(np.median(ls)),
        geom_mean_length_scale=float(np.exp(np.mean(np.log(np.maximum(ls, 1e-30))))),
        fitted_signal_var=sig_var,
        fitted_noise_level=noise_lvl,
        bound_hit_lower=any('length_scale is close to the specified lower bound' in w for w in warns),
        bound_hit_upper=any('length_scale is close to the specified upper bound' in w for w in warns),
        convergence_failure=any('lbfgs failed' in w.lower() or 'abnormal' in w.lower() for w in warns),
        common_micro_lt_0_05=bool(min_ls < 0.05),
        common_near_floor_le_0_105=bool(min_ls <= 0.105),
        warning_count=len(warns),
    )


def _run_single_instance(task: tuple[str, str, int, dict]) -> dict:
    """Run all 4 GP stabilization arms + matched Planned_CCD on one matched oracle instance."""
    case, regime, repeat, protocol = task
    f_star = oracle_minimum(case)
    true_indices = oracle_indices(case)
    initial = int(protocol['initial_evaluations'])
    checkpoints = [int(c) for c in protocol['checkpoints']]
    max_evals = checkpoints[-1]
    base_seed = seed_for(protocol['master_seed'], f'ablation:{case}:{regime}', repeat, stream=31)

    background = space_filling(int(protocol['global_panel_size']), seed=base_seed)
    query_global = space_filling(int(protocol['global_panel_size']), seed=base_seed + 1)
    truth_phi, truth_inter = oracle_shap(case, background, query_global)
    exact = coalition_attributions(lambda x, c=case: oracle(c, x), background, query_global)
    discrep = max(
        float(np.max(np.abs(exact.raw_shap_values - truth_phi))),
        float(np.max(np.abs(exact.raw_interaction_values - truth_inter))),
    )
    if discrep > 1e-10:
        raise ValueError(f'Closed-form oracle_shap disagrees with coalitions: {case} {discrep}')

    # Shared initial 28-point FCCD with identical noise draws across ALL arms
    init_pts = fccd()
    init_hist = []
    for idx, pt in enumerate(init_pts):
        n_seed = seed_for(protocol['master_seed'], f'ablation_init:{case}:{regime}', repeat, idx, stream=32)
        init_hist.append(_observe_point(case, regime, pt, n_seed))

    # Run all 4 GP arms + Planned_CCD baseline
    histories = {}
    proposal_times = {}
    for arm in protocol['arms']:
        hist = [dict(r) for r in init_hist]
        prop_s = 0.0
        for step in range(initial, max_evals):
            p_seed = seed_for(protocol['master_seed'], f'ablation_prop:{case}:{regime}', repeat, step, stream=33)
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pt = gp_proposal(hist, seed=p_seed, pool_size=int(protocol['gp_pool_size']), gp_variant=arm)
            prop_s += time.perf_counter() - t0
            n_seed = seed_for(protocol['master_seed'], f'ablation_obs:{case}:{regime}', repeat, step, stream=34)
            hist.append(_observe_point(case, regime, pt, n_seed))
        histories[arm] = hist
        proposal_times[arm] = float(prop_s)

    # Matched Planned_CCD baseline on identical initial history
    plan_hist = [dict(r) for r in init_hist]
    t0 = time.perf_counter()
    for step in range(initial, max_evals):
        p_seed = seed_for(protocol['master_seed'], f'ablation_plan:{case}:{regime}', repeat, step, stream=35)
        pt = nested_space_filling_step(plan_hist, seed=p_seed)
        n_seed = seed_for(protocol['master_seed'], f'ablation_obs:{case}:{regime}', repeat, step, stream=34)
        plan_hist.append(_observe_point(case, regime, pt, n_seed))
    histories['Planned_CCD'] = plan_hist
    proposal_times['Planned_CCD'] = float(time.perf_counter() - t0)

    # Common local panel centered on an equal mixture of all 5 arms' final selections
    final_centres = [
        min(histories[name], key=lambda r: r['val_loss'])['coded']
        for name in [*protocol['arms'], 'Planned_CCD']
    ]
    panels = panel_coordinates(
        final_centres,
        seed=base_seed + 9,
        global_count=int(protocol['global_panel_size']),
        local_count=int(protocol['local_panel_size']),
    )
    global_pts = query_global
    local_pts = panels['local']
    global_truth = oracle(case, global_pts)
    local_truth = oracle(case, local_pts)
    rng_noisy = np.random.default_rng(base_seed + 11)
    global_noisy = global_truth + np.array([rng_noisy.normal(0.0, noise_sigma(regime, p)) if noise_sigma(regime, p) > 0 else 0.0 for p in global_pts])
    local_noisy = local_truth + np.array([rng_noisy.normal(0.0, noise_sigma(regime, p)) if noise_sigma(regime, p) > 0 else 0.0 for p in local_pts])

    arm_records = {}
    for name in [*protocol['arms'], 'Planned_CCD']:
        hist = histories[name]
        ckpts = {}
        for cp in checkpoints:
            sel = min(hist[:cp], key=lambda r: r['val_loss'])
            ckpts[str(cp)] = dict(
                true_regret=float(sel['latent'] - f_star),
                selection_optimism=float(sel['latent'] - sel['val_loss']),
            )
        rec = dict(
            case=case,
            noise_regime=regime,
            repeat=repeat,
            arm=name,
            checkpoints=ckpts,
            true_regret=ckpts[str(max_evals)]['true_regret'],
            total_proposal_seconds=proposal_times[name],
        )
        if name in protocol['arms']:
            xs = [r['coded'] for r in hist]
            ys = [r['val_loss'] for r in hist]
            fit_seed = seed_for(protocol['master_seed'], f'ablation_fit:{case}:{regime}', repeat, stream=36)
            t0 = time.perf_counter()
            fitted = response_model(xs, ys, 'gp', seed=fit_seed, gp_variant=name)
            fit_s = float(time.perf_counter() - t0)
            crit = float(norm.ppf(0.975))
            g_mean, g_sd_lat = fitted.predict(global_pts, replicates=float('inf'))
            _, g_sd_rep = fitted.predict(global_pts, replicates=1)
            l_mean, l_sd_lat = fitted.predict(local_pts, replicates=float('inf'))
            _, l_sd_rep = fitted.predict(local_pts, replicates=1)
            expl = explain_response(fitted, background, query_global, seed=fit_seed + 7, samples=int(protocol['attribution_samples']))
            est_phi = np.asarray(expl['shap_values'], dtype=float)
            est_inter = np.asarray(expl['shap_interactions'], dtype=float)
            est_tot = np.asarray(expl['functional_anova']['total_order'], dtype=float)
            true_tot = np.asarray(true_indices['total_order'], dtype=float)
            rec.update(
                final_gp_fit_seconds=fit_s,
                global_latent_rmse=float(np.sqrt(np.mean((global_truth - g_mean) ** 2))),
                local_latent_rmse=float(np.sqrt(np.mean((local_truth - l_mean) ** 2))),
                global_latent_cov95=float(np.mean(np.abs(global_truth - g_mean) <= crit * g_sd_lat)),
                global_noisy_cov95=float(np.mean(np.abs(global_noisy - g_mean) <= crit * g_sd_rep)),
                local_latent_cov95=float(np.mean(np.abs(local_truth - l_mean) <= crit * l_sd_lat)),
                local_noisy_cov95=float(np.mean(np.abs(local_noisy - l_mean) <= crit * l_sd_rep)),
                global_latent_width95=float(np.mean(2.0 * crit * g_sd_lat)),
                global_noisy_width95=float(np.mean(2.0 * crit * g_sd_rep)),
                shap_value_rmse=float(np.sqrt(np.mean((est_phi - truth_phi) ** 2))),
                shap_interaction_rmse=float(np.sqrt(np.mean((est_inter - truth_inter) ** 2))),
                sobol_total_rmse=float(np.sqrt(np.mean((est_tot - true_tot) ** 2))),
                **_extract_gp_diagnostics(fitted),
            )
        arm_records[name] = rec
    return dict(oracle_check=dict(case=case, noise_regime=regime, repeat=repeat, max_absolute_discrepancy=discrep), arms=arm_records)


def factorial_effects(records_by_arm: dict[str, list[dict]], metric_key: str) -> dict:
    """Compute paired 2x2 factorial main effects and interaction with 95% t-CIs."""
    leg = np.asarray([float(r[metric_key]) for r in records_by_arm['legacy']], dtype=float)
    bnd = np.asarray([float(r[metric_key]) for r in records_by_arm['bounds_only']], dtype=float)
    rst = np.asarray([float(r[metric_key]) for r in records_by_arm['restarts_only']], dtype=float)
    stb = np.asarray([float(r[metric_key]) for r in records_by_arm['stabilized']], dtype=float)
    n = len(leg)

    def _summarize(diff: np.ndarray) -> dict:
        mean = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
        se = sd / np.sqrt(n) if n > 1 else 0.0
        crit = float(t.ppf(0.975, n - 1)) if n > 1 else 0.0
        p_val = float(2.0 * t.sf(abs(mean) / se, n - 1)) if se > 0 and n > 1 else (1.0 if mean == 0 else 0.0)
        return dict(mean=mean, sd=sd, se=se, ci95=[mean - crit * se, mean + crit * se], p_value=p_val, n=n)

    return dict(
        arm_means=dict(
            legacy=float(np.mean(leg)),
            bounds_only=float(np.mean(bnd)),
            restarts_only=float(np.mean(rst)),
            stabilized=float(np.mean(stb)),
        ),
        main_effect_bounds=_summarize(0.5 * ((bnd - leg) + (stb - rst))),
        main_effect_restarts=_summarize(0.5 * ((rst - leg) + (stb - bnd))),
        interaction_bounds_x_restarts=_summarize((stb - bnd) - (rst - leg)),
        stabilized_minus_legacy=_summarize(stb - leg),
    )


def run_ablation(output_path: Path, protocol: dict, *, workers: int = 8) -> dict:
    started = time.perf_counter()
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Freeze protocol prior to executing ablation instances
    protocol_path = output_path.parent / 'gp_ablation_protocol.json'
    atomic_json(protocol_path, dict(protocol=protocol, protocol_sha256=digest(protocol)))

    tasks = [
        (case, regime, rep, protocol)
        for case in protocol['cases']
        for regime in protocol['noise_regimes']
        for rep in range(int(protocol['repeats']))
    ]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            outputs = list(pool.map(_run_single_instance, tasks))
    else:
        outputs = [_run_single_instance(tk) for tk in tasks]

    oracle_checks = [o['oracle_check'] for o in outputs]
    records_by_arm = {name: [o['arms'][name] for o in outputs] for name in [*protocol['arms'], 'Planned_CCD']}

    metrics_to_analyze = [
        'true_regret',
        'global_latent_rmse',
        'local_latent_rmse',
        'shap_value_rmse',
        'sobol_total_rmse',
        'global_latent_cov95',
        'global_noisy_cov95',
        'final_gp_fit_seconds',
        'total_proposal_seconds',
        'bound_hit_lower',
        'common_micro_lt_0_05',
        'common_near_floor_le_0_105',
        'convergence_failure',
    ]
    factorial_summary = {m: factorial_effects(records_by_arm, m) for m in metrics_to_analyze}

    # Bound-independent length-scale distribution & RMSE association (Point 3)
    ls_diagnostics = {}
    for arm in protocol['arms']:
        recs = records_by_arm[arm]
        mins = np.asarray([r['min_length_scale'] for r in recs], dtype=float)
        g_rmse = np.asarray([r['global_latent_rmse'] for r in recs], dtype=float)
        l_rmse = np.asarray([r['local_latent_rmse'] for r in recs], dtype=float)
        micro = mins < 0.05
        near = mins <= 0.105
        ls_diagnostics[arm] = dict(
            min_ls_quantiles=dict(
                q10=float(np.quantile(mins, 0.10)),
                q25=float(np.quantile(mins, 0.25)),
                median=float(np.median(mins)),
                q75=float(np.quantile(mins, 0.75)),
                q90=float(np.quantile(mins, 0.90)),
            ),
            bound_hit_lower_rate=float(np.mean([r['bound_hit_lower'] for r in recs])),
            common_micro_lt_0_05_rate=float(np.mean(micro)),
            common_near_floor_le_0_105_rate=float(np.mean(near)),
            mean_global_rmse_when_micro=float(np.mean(g_rmse[micro])) if np.any(micro) else None,
            mean_global_rmse_when_nonmicro=float(np.mean(g_rmse[~micro])) if np.any(~micro) else None,
            mean_global_rmse_when_near_floor=float(np.mean(g_rmse[near])) if np.any(near) else None,
            mean_global_rmse_when_above_floor=float(np.mean(g_rmse[~near])) if np.any(~near) else None,
            spearman_min_ls_vs_global_rmse=float(spearmanr(mins, g_rmse).statistic) if np.std(mins) > 1e-12 else None,
            spearman_min_ls_vs_local_rmse=float(spearmanr(mins, l_rmse).statistic) if np.std(mins) > 1e-12 else None,
        )

    # Matched stabilized Sequential_CCD_GP vs Planned_CCD fresh confirmation replication
    diff_stb_plan = np.asarray([r['true_regret'] for r in records_by_arm['stabilized']]) - np.asarray(
        [r['true_regret'] for r in records_by_arm['Planned_CCD']]
    )
    n = len(diff_stb_plan)
    se = float(np.std(diff_stb_plan, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    crit = float(t.ppf(0.975, n - 1)) if n > 1 else 0.0
    mean_d = float(np.mean(diff_stb_plan))
    planned_vs_stabilized = dict(
        mean_regret_planned_ccd=float(np.mean([r['true_regret'] for r in records_by_arm['Planned_CCD']])),
        mean_regret_stabilized=float(np.mean([r['true_regret'] for r in records_by_arm['stabilized']])),
        mean_diff=mean_d,
        ci95=[mean_d - crit * se, mean_d + crit * se],
        wins_stabilized=int(np.sum(diff_stb_plan < -1e-12)),
        ties=int(np.sum(np.abs(diff_stb_plan) <= 1e-12)),
        losses_stabilized=int(np.sum(diff_stb_plan > 1e-12)),
        total_pairs=n,
    )

    payload = dict(
        schema=SCHEMA,
        status='GP_ABLATION_COMPLETE',
        synthetic_only=True,
        final_outcomes_accessed=False,
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=float(time.perf_counter() - started),
        protocol=protocol,
        protocol_sha256=digest(protocol),
        max_oracle_shap_discrepancy=float(max(c['max_absolute_discrepancy'] for c in oracle_checks)),
        instance_count=len(tasks),
        factorial_summary=factorial_summary,
        length_scale_diagnostics=ls_diagnostics,
        planned_vs_stabilized=planned_vs_stabilized,
        records_by_arm=records_by_arm,
    )
    atomic_json(output_path, payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['smoke', 'full'], default='full')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output', type=Path, default=ROOT / 'output/research_extension/gp_ablation_results.json')
    args = parser.parse_args()
    proto = default_ablation_protocol(args.mode)
    res = run_ablation(args.output, proto, workers=args.workers)
    print(f"GP ablation complete: {res['instance_count']} instances/arm in {res['elapsed_seconds']:.1f}s -> {args.output}")


if __name__ == '__main__':
    main()

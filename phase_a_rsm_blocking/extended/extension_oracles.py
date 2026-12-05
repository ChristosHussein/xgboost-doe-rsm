"""Extended known-oracle mechanism suite (Experiment B) for the research extension.

Crosses response structure (boundary vs. shifted interior optima, smooth,
interaction, nonlinear, threshold) with evaluation noise regimes (noiseless,
low, high, heteroscedastic) and nested checkpoints (28, 56, 112), comparing
matched CCD/LHS initializations, planned nested space-filling, GP expected
improvement, and a same-candidate-pool random control.

Uses synthetic analytical functions only; zero real dataset access.
"""
from __future__ import annotations

import argparse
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

from extended.common import RunEvidence, atomic_json, digest, exclusive_run, seed_for
from extended.explanations import (
    coalition_attributions,
    explain_response,
    oracle as _base_oracle,
    oracle_indices as _base_oracle_indices,
    oracle_shap as _base_oracle_shap,
)
from extended.models import (
    canonical,
    fccd,
    gp_proposal,
    initial_lhs,
    nested_space_filling_step,
    random_pool_proposal,
    space_filling,
)
from extended.responses import panel_coordinates, response_model
from extended.session import checkpoint_boundary

SCHEMA = 'research-extension-oracles-v1'
ORACLE_CASES = ('additive', 'interaction', 'nonlinear', 'threshold', 'interior_shifted')
NOISE_REGIMES = ('noiseless', 'low', 'high', 'heteroscedastic')
METHODS = (
    'Planned_CCD',
    'Sequential_CCD_GP',
    'Random_Pool_CCD',
    'Planned_LHS',
    'Sequential_LHS_GP',
)
INTERIOR_CENTER = (0.35, 1.0 / 3.0, -0.40, 0.25)


def oracle(name: str, x) -> np.ndarray:
    """Evaluate noise-free analytic oracle on coded 4-factor coordinates."""
    arr = np.atleast_2d(np.asarray(x, dtype=float))
    if name == 'interior_shifted':
        c0, c1, c2, c3 = INTERIOR_CENTER
        u0, u1, u2, u3 = arr[:, 0] - c0, arr[:, 1] - c1, arr[:, 2] - c2, arr[:, 3] - c3
        return 2.0 + 1.5 * u0**2 + 1.2 * u1**2 + 0.8 * u2**2 + 0.5 * u3**2 + 1.0 * u0 * u2
    return _base_oracle(name, arr)


def oracle_minimum(name: str) -> float:
    """Exact analytic global minimum on [-1,1] x discrete_depth x [-1,1]^2."""
    if name == 'additive':
        return 0.5
    if name in {'interaction', 'heteroscedastic'}:
        return -2.5
    if name == 'nonlinear':
        return 0.8
    if name == 'threshold':
        return 1.9
    if name == 'interior_shifted':
        return 2.0
    raise ValueError(f'Unknown oracle case: {name}')


def oracle_shap(name: str, background, query) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form interventional Shapley values and pairwise interaction matrix."""
    if name != 'interior_shifted':
        return _base_oracle_shap(name, background, query)
    b = np.atleast_2d(np.asarray(background, dtype=float))
    q = np.atleast_2d(np.asarray(query, dtype=float))
    c0, c1, c2, c3 = INTERIOR_CENTER
    terms_q = np.column_stack([
        1.5 * (q[:, 0] - c0) ** 2,
        1.2 * (q[:, 1] - c1) ** 2,
        0.8 * (q[:, 2] - c2) ** 2,
        0.5 * (q[:, 3] - c3) ** 2,
    ])
    terms_b = np.column_stack([
        1.5 * (b[:, 0] - c0) ** 2,
        1.2 * (b[:, 1] - c1) ** 2,
        0.8 * (b[:, 2] - c2) ** 2,
        0.5 * (b[:, 3] - c3) ** 2,
    ])
    phi = terms_q - terms_b.mean(axis=0)
    interactions = np.zeros((len(q), 4, 4), dtype=float)
    g_q, h_q = q[:, 0] - c0, q[:, 2] - c2
    g_b, h_b = b[:, 0] - c0, b[:, 2] - c2
    mg, mh = float(g_b.mean()), float(h_b.mean())
    joint = float((g_b * h_b).mean())
    phi[:, 0] += 0.5 * ((g_q - mg) * (h_q + mh) + mg * mh - joint)
    phi[:, 2] += 0.5 * ((h_q - mh) * (g_q + mg) + mg * mh - joint)
    interactions[:, 0, 2] = 0.5 * (g_q * h_q - g_q * mh - mg * h_q + joint)
    interactions[:, 2, 0] = interactions[:, 0, 2]
    for i in range(4):
        interactions[:, i, i] = phi[:, i] - interactions[:, i, :].sum(axis=1)
    return phi, interactions


def oracle_indices(name: str) -> dict:
    """Exact analytic functional-ANOVA Sobol indices under the independent uniform law."""
    if name != 'interior_shifted':
        return _base_oracle_indices(name)
    c0, c1, c2, c3 = INTERIOR_CENTER
    depth = np.arange(-3, 4, dtype=float) / 3.0
    var_x1 = float(np.mean(depth**2))
    var_x1_sq = float(np.mean(depth**4) - np.mean(depth**2) ** 2)
    var_u_sq = 4.0 / 45.0  # Var(U^2) for U ~ Uniform[-1, 1]
    var_u = 1.0 / 3.0
    # Hoeffding decomposition: u0*u2 = x0*x2 - c2*x0 - c0*x2 + c0*c2 adds orthogonal linear terms
    v0 = (1.5**2) * var_u_sq + ((3.0 * c0 + c2) ** 2) * var_u
    v1 = (1.2**2) * var_x1_sq + ((2.4 * c1) ** 2) * var_x1
    v2 = (0.8**2) * var_u_sq + ((1.6 * c2 + c0) ** 2) * var_u
    v3 = (0.5**2) * var_u_sq + ((1.0 * c3) ** 2) * var_u
    v02 = var_u * var_u  # Var(1.0 * x0 * x2) = 1/9
    first = np.asarray([v0, v1, v2, v3], dtype=float)
    pairs = np.zeros((4, 4), dtype=float)
    pairs[0, 2] = pairs[2, 0] = v02
    variance = float(first.sum() + pairs.sum() / 2.0)
    return dict(
        first_order=(first / variance).tolist(),
        total_order=((first + pairs.sum(axis=1)) / variance).tolist(),
        pair_variance=pairs.tolist(),
        latent_variance=variance,
    )


def noise_sigma(regime: str, point: np.ndarray) -> float:
    """Noise standard deviation at coded coordinate under the declared noise regime."""
    if regime == 'noiseless':
        return 0.0
    if regime == 'low':
        return 0.02
    if regime == 'high':
        return 0.15
    if regime == 'heteroscedastic':
        return float(0.03 * (1.0 + 2.0 * abs(float(point[0]))))
    raise ValueError(f'Unknown noise regime: {regime}')


def default_oracle_protocol(mode: str, group: str, *, gp_variant: str = 'legacy') -> dict:
    if mode not in ('smoke', 'full'):
        raise ValueError('Oracle mode must be smoke or full')
    if group not in ('development', 'confirmation'):
        raise ValueError('Oracle instance group must be development or confirmation')
    if gp_variant not in ('legacy', 'stabilized'):
        raise ValueError('gp_variant must be legacy or stabilized')
    smoke = mode == 'smoke'
    proto = dict(
        schema=SCHEMA,
        mode=mode,
        instance_group=group,
        master_seed=941207 if group == 'development' else 941889,
        cases=['additive', 'interior_shifted'] if smoke else list(ORACLE_CASES),
        noise_regimes=['noiseless', 'high'] if smoke else list(NOISE_REGIMES),
        methods=list(METHODS),
        initial_evaluations=28,
        checkpoints=[28, 34] if smoke else [28, 56, 112],
        repeats=1 if smoke else 5,
        global_panel_size=16 if smoke else 32,
        local_panel_size=10 if smoke else 16,
        attribution_samples=256 if smoke else 2048,
        gp_pool_size=256 if smoke else 2048,
        synthetic_only=True,
    )
    if gp_variant != 'legacy':
        proto['gp_variant'] = gp_variant
    return proto


def _observe_point(case: str, regime: str, point: np.ndarray, noise_seed: int) -> dict:
    sigma = noise_sigma(regime, point)
    truth = float(oracle(case, point.reshape(1, 4))[0])
    draw = float(np.random.default_rng(noise_seed).normal(0.0, sigma)) if sigma > 0.0 else 0.0
    return dict(
        coded=point.tolist(),
        latent=truth,
        noise_sigma=sigma,
        noise_seed=int(noise_seed),
        val_loss=truth + draw,
    )


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return None
    val = float(spearmanr(a, b).statistic)
    return val if np.isfinite(val) else None


def run_oracle_suite(destination: Path, protocol: dict, *, resume: bool = False) -> dict:
    """Execute or resume the extended known-oracle mechanism suite with durable checkpoints."""
    if protocol.get('schema') != SCHEMA or protocol.get('synthetic_only') is not True:
        raise ValueError('Unsupported or non-synthetic oracle protocol')
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    contract_path = destination / 'oracle_contract.json'
    contract = dict(protocol=protocol, protocol_sha256=digest(protocol))
    if contract_path.exists():
        if not resume:
            raise FileExistsError('Existing oracle suite requires resume=True')
        if json.loads(contract_path.read_text(encoding='utf-8')) != contract:
            raise ValueError('Oracle protocol contract changed on resume')
    else:
        if any(p.name != '.lock' for p in destination.iterdir()):
            raise ValueError('Nonempty oracle destination has no contract')
        atomic_json(contract_path, contract)

    initial = int(protocol['initial_evaluations'])
    checkpoints = [int(c) for c in protocol['checkpoints']]
    max_evals = checkpoints[-1]
    if checkpoints[0] != initial or sorted(set(checkpoints)) != checkpoints:
        raise ValueError('Checkpoints must be strictly increasing starting at initial_evaluations')

    started_all = time.perf_counter()
    oracle_checks = []
    all_records = []
    group_tag = protocol['instance_group']

    for case in protocol['cases']:
        f_star = oracle_minimum(case)
        true_indices = oracle_indices(case)
        for regime in protocol['noise_regimes']:
            for repeat in range(int(protocol['repeats'])):
                checkpoint_boundary()
                base_seed = seed_for(protocol['master_seed'], f'{group_tag}:{case}:{regime}', repeat, stream=16)
                background = space_filling(protocol['global_panel_size'], seed=base_seed)
                query_global = space_filling(protocol['global_panel_size'], seed=base_seed + 1)

                # Verify exact closed-form Shapley oracle against coalition enumeration
                truth_phi, truth_inter = oracle_shap(case, background, query_global)
                exact = coalition_attributions(lambda x, c=case: oracle(c, x), background, query_global)
                discrepancy = max(
                    float(np.max(np.abs(exact.raw_shap_values - truth_phi))),
                    float(np.max(np.abs(exact.raw_interaction_values - truth_inter))),
                )
                if discrepancy > 1e-10:
                    raise ValueError(f'Closed-form oracle_shap disagrees with coalitions for {case}: {discrepancy}')
                oracle_checks.append(dict(case=case, noise_regime=regime, repeat=repeat,
                                          max_absolute_discrepancy=discrepancy))

                # Shared geometry initializations (CCD vs. full-rank LHS) — identical observations per geometry!
                rng = np.random.default_rng(base_seed)
                ccd_core = fccd() * rng.choice([-1.0, 1.0], 4)
                ccd_core = np.asarray([canonical(p) for p in ccd_core[rng.permutation(len(ccd_core))]])
                lhs_core = initial_lhs(initial, seed=base_seed + 7)
                init_obs = {}
                for geom_name, core_pts in (('ccd', ccd_core), ('lhs', lhs_core)):
                    obs_list = []
                    for idx, pt in enumerate(core_pts):
                        nseed = seed_for(protocol['master_seed'], f'{group_tag}:{case}:{regime}:{geom_name}', repeat, idx, 17)
                        obs_list.append(_observe_point(case, regime, pt, nseed))
                    init_obs[geom_name] = obs_list

                # Run all 5 methods and freeze checkpoint selections before building local panel
                histories_by_method: dict[str, list[dict]] = {}
                selections_by_method: dict[str, list[dict]] = {}
                for method in protocol['methods']:
                    geom = 'lhs' if 'LHS' in method else 'ccd'
                    mdir = destination / 'runs' / case / regime / f'repeat_{repeat:02d}' / method
                    with exclusive_run(mdir):
                        run = RunEvidence(mdir, contract, [group_tag, case, regime, repeat, method], resume=resume)
                        if (mdir / 'trajectory.json').exists():
                            saved = run.read('trajectory')
                        else:
                            saved = run.evaluations()
                        if len(saved) > max_evals:
                            raise ValueError('Unexpected extra oracle evaluations on disk')
                        history = []
                        for idx in range(max_evals):
                            checkpoint_boundary()
                            step_seed = seed_for(protocol['master_seed'], f'{group_tag}:{case}:{regime}:opt', repeat, idx, 23)
                            if idx < initial:
                                point = np.asarray(init_obs[geom][idx]['coded'], dtype=float)
                            elif method in ('Planned_CCD', 'Planned_LHS'):
                                point = nested_space_filling_step(history, seed=step_seed)
                            elif method == 'Random_Pool_CCD':
                                point = random_pool_proposal(history, seed=step_seed, pool_size=protocol['gp_pool_size'])
                            else:
                                with warnings.catch_warnings():
                                    warnings.simplefilter('ignore')
                                    point = gp_proposal(
                                        history, seed=step_seed,
                                        pool_size=protocol['gp_pool_size'],
                                        gp_variant=protocol.get('gp_variant', 'legacy'),
                                    )
                            if idx < len(saved):
                                row = saved[idx]
                                if row['coded'] != point.tolist():
                                    raise ValueError(f'Oracle trajectory replay mismatch at {method} idx={idx}')
                            else:
                                if idx < initial:
                                    row = dict(init_obs[geom][idx], evaluation_index=idx)
                                else:
                                    nseed = seed_for(protocol['master_seed'], f'{group_tag}:{case}:{regime}:{method}', repeat, idx, 17)
                                    row = dict(_observe_point(case, regime, point, nseed), evaluation_index=idx)
                            history.append(row)
                        if not (mdir / 'trajectory.json').exists() and len(saved) < max_evals:
                            run.write('trajectory', history)
                        histories_by_method[method] = history
                        sels = []
                        init_best_idx = min(range(initial), key=lambda j: history[j]['val_loss'])
                        init_true_loss = float(history[init_best_idx]['latent'])
                        for cp in checkpoints:
                            best_idx = min(range(cp), key=lambda j: history[j]['val_loss'])
                            obs_loss = float(history[best_idx]['val_loss'])
                            true_loss = float(history[best_idx]['latent'])
                            sels.append(dict(
                                checkpoint=cp,
                                selected_index=best_idx,
                                selected_coded=history[best_idx]['coded'],
                                observed_val_loss=obs_loss,
                                true_selected_loss=true_loss,
                                true_regret=true_loss - f_star,
                                true_gain_over_initial=init_true_loss - true_loss,
                                selection_optimism=true_loss - obs_loss,
                            ))
                        selections_by_method[method] = sels

                # Common local check panel centered on frozen final-checkpoint selections across all arms
                centres = [selections_by_method[m][-1]['selected_coded'] for m in protocol['methods']]
                panels = panel_coordinates(
                    centres,
                    seed=base_seed + 31,
                    global_count=protocol['global_panel_size'],
                    local_count=protocol['local_panel_size'],
                )
                panels['global'] = query_global  # Align global check panel with attribution query panel

                # Evaluate surrogate fidelity and attribution accuracy at final checkpoint (and checkpoints)
                panel_truth = {reg: oracle(case, pts) for reg, pts in panels.items()}
                panel_noisy = {}
                for reg, pts in panels.items():
                    noisy_vals = []
                    for pi, pt in enumerate(pts):
                        nseed = seed_for(protocol['master_seed'], f'{group_tag}:{case}:{regime}:panel:{reg}', repeat, pi, 29)
                        noisy_vals.append(_observe_point(case, regime, pt, nseed)['val_loss'])
                    panel_noisy[reg] = np.asarray(noisy_vals, dtype=float)

                for method in protocol['methods']:
                    mdir = destination / 'runs' / case / regime / f'repeat_{repeat:02d}' / method
                    with exclusive_run(mdir):
                        run = RunEvidence(mdir, contract, [group_tag, case, regime, repeat, method], resume=True)
                        if (mdir / 'summary.json').exists():
                            all_records.append(run.read('summary'))
                            continue
                        history = histories_by_method[method]
                        surrogate_rows = []
                        for cp in checkpoints:
                            sub = history[:cp]
                            xs = [r['coded'] for r in sub]
                            ys = [r['val_loss'] for r in sub]
                            for family in ('quadratic', 'gp'):
                                checkpoint_boundary()
                                try:
                                    fitted = response_model(
                                        xs, ys, family, seed=base_seed + cp,
                                        gp_variant=protocol.get('gp_variant', 'legacy'),
                                    )
                                except ValueError as err:
                                    surrogate_rows.append(dict(
                                        checkpoint=cp, surrogate=family, status='NOT_IDENTIFIABLE', reason=str(err),
                                    ))
                                    continue
                                crit = float(t.ppf(0.975, fitted.df)) if fitted.df else float(norm.ppf(0.975))
                                region_metrics = {}
                                for reg, pts in panels.items():
                                    mean_lat, sd_lat = fitted.predict(pts, replicates=float('inf'))
                                    mean_noisy, sd_noisy = fitted.predict(pts, replicates=1)
                                    actual_lat = panel_truth[reg]
                                    actual_noisy = panel_noisy[reg]
                                    region_metrics[reg] = dict(
                                        latent_rmse=float(np.sqrt(np.mean((actual_lat - mean_lat) ** 2))),
                                        spearman_rho=_spearman(actual_lat, mean_lat),
                                        latent_coverage95=float(np.mean(np.abs(actual_lat - mean_lat) <= crit * sd_lat)),
                                        latent_mean_width95=float(np.mean(2.0 * crit * sd_lat)),
                                        noisy_coverage95=float(np.mean(np.abs(actual_noisy - mean_noisy) <= crit * sd_noisy)),
                                        noisy_mean_width95=float(np.mean(2.0 * crit * sd_noisy)),
                                    )
                                # Attribution accuracy against exact oracle truth at final checkpoint
                                attrib = None
                                if cp == max_evals:
                                    expl = explain_response(
                                        fitted, background, query_global,
                                        seed=base_seed + 41, samples=protocol['attribution_samples'],
                                    )
                                    phi_hat = np.asarray(expl['shap_values'])
                                    inter_hat = np.asarray(expl['shap_interactions'])
                                    est_tot = expl['functional_anova']['total_order']
                                    attrib = dict(
                                        shap_value_rmse=float(np.sqrt(np.mean((phi_hat - truth_phi) ** 2))),
                                        shap_interaction_rmse=float(np.sqrt(np.mean((inter_hat - truth_inter) ** 2))),
                                        total_effect_rmse=(
                                            float(np.sqrt(np.mean((np.asarray(est_tot) - true_indices['total_order']) ** 2)))
                                            if est_tot is not None else None
                                        ),
                                        estimated_total_order=est_tot,
                                        oracle_total_order=true_indices['total_order'],
                                    )
                                surrogate_rows.append(dict(
                                    checkpoint=cp,
                                    surrogate=family,
                                    status='OBSERVED',
                                    regions=region_metrics,
                                    attribution=attrib,
                                    fit_warnings=fitted.warnings,
                                ))
                        payload = dict(
                            instance_group=group_tag,
                            case=case,
                            noise_regime=regime,
                            repeat=repeat,
                            method=method,
                            oracle_minimum=f_star,
                            checkpoint_selections=selections_by_method[method],
                            surrogates=surrogate_rows,
                        )
                        run.write('summary', payload)
                        all_records.append(payload)

    # Aggregate mechanism summary table by (case, noise_regime, method, checkpoint)
    grouped = {}
    for rec in all_records:
        for sel in rec['checkpoint_selections']:
            key = (rec['case'], rec['noise_regime'], rec['method'], sel['checkpoint'])
            grouped.setdefault(key, []).append(sel)
    summary_table = []
    for (case, regime, method, cp), items in sorted(grouped.items()):
        summary_table.append(dict(
            case=case,
            noise_regime=regime,
            method=method,
            checkpoint=cp,
            repeats=len(items),
            mean_true_regret=float(np.mean([i['true_regret'] for i in items])),
            mean_true_gain_over_initial=float(np.mean([i['true_gain_over_initial'] for i in items])),
            mean_selection_optimism=float(np.mean([i['selection_optimism'] for i in items])),
        ))

    result = dict(
        schema=SCHEMA,
        status='ORACLE_MECHANISMS_COMPLETE',
        instance_group=group_tag,
        synthetic_only=True,
        final_outcomes_accessed=False,
        protocol_sha256=digest(protocol),
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.perf_counter() - started_all,
        oracle_checks=oracle_checks,
        summary_table=summary_table,
        records=all_records,
    )
    atomic_json(destination / 'oracle_mechanism_results.json', result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    parser.add_argument('--group', choices=['development', 'confirmation'], default='development')
    parser.add_argument('--gp-variant', choices=['legacy', 'stabilized'], default='legacy')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    proto = default_oracle_protocol(args.mode, args.group, gp_variant=args.gp_variant)
    res = run_oracle_suite(args.output_dir, proto, resume=args.resume)
    print(json.dumps(dict(
        status=res['status'],
        instance_group=res['instance_group'],
        records=len(res['records']),
        elapsed_seconds=round(res['elapsed_seconds'], 2),
        output=str(args.output_dir.resolve() / 'oracle_mechanism_results.json'),
    ), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

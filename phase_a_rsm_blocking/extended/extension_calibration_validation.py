"""Expanded post-release Monte Carlo calibration for crossed + bootstrap confirmatory inference.

Preserves the original 100-trial pre-release calibration artifact untouched and provides
5,000-trial validation with binomial Monte Carlo 95% intervals across null, equivalence
boundary, two-margin alternative, unequal variance components, heavy tails, heteroscedasticity,
overlapping-partition dependence, temporal AR(1) 24-hour blocking, small-sample classification
(n=212), and 4-task Holm-Bonferroni family-wise error control.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from extended.common import atomic_json, digest
from extended.extension_stats import apply_primary_family_holm, combined_task_inference, crossed_anova_decomposition

SCHEMA = 'crossed-inference-calibration-expanded-v1'


def _mc_summary(hits: np.ndarray) -> dict:
    arr = np.asarray(hits, dtype=float)
    n = len(arr)
    rate = float(np.mean(arr))
    se = float(np.sqrt(max(0.0, rate * (1.0 - rate)) / n)) if n > 0 else 0.0
    return dict(
        rate=rate,
        mc_se=se,
        mc_ci95=[max(0.0, rate - 1.96 * se), min(1.0, rate + 1.96 * se)],
        trials=n,
    )


def _simulate_single_task(
    rng: np.random.Generator,
    *,
    true_delta: float,
    margin: float,
    p_count: int = 4,
    o_count: int = 20,
    m_count: int = 3,
    sd_opt: float = 0.015,
    sd_mod: float = 0.015,
    sd_int: float = 0.025,
    sd_final_row: float = 0.30,
    n_test: int = 1000,
    heavy_df: float | None = None,
    heteroscedastic: bool = False,
    part_corr_sd: float = 0.0,
    ar1_phi: float = 0.0,
    block_size: int = 1,
    classification_small: bool = False,
) -> tuple[dict, float]:
    """Generate one synthetic crossed search + final-sample realization and return inference + conditional target."""
    def _draw(shape, scale):
        if scale == 0.0:
            return np.zeros(shape, dtype=float)
        if heavy_df is not None:
            # Variance-standardized Student-t
            z = rng.standard_t(heavy_df, size=shape) / np.sqrt(heavy_df / (heavy_df - 2.0))
            return z * scale
        return rng.normal(0.0, scale, size=shape)

    # Optional overlapping-partition / shared-development shift (unconditional vs conditional target)
    part_shift = _draw((p_count, 1, 1), part_corr_sd)
    u_opt = _draw((p_count, o_count, 1), sd_opt)
    u_mod = _draw((p_count, 1, m_count), sd_mod)
    if heteroscedastic:
        scales = np.linspace(0.5, 1.5, o_count)[None, :, None]
        u_int = _draw((p_count, o_count, m_count), sd_int) * scales
    else:
        u_int = _draw((p_count, o_count, m_count), sd_int)

    # Final-sample noise realization (independent of crossed search errors unless coupled below)
    if classification_small:
        # Mirror QSAR n_test=212 binary classification paired macro-F1 difference with ~0.0043 SE
        n_units = n_test
        row_diffs = rng.normal(0.0, sd_final_row, size=n_units)
        final_shift = float(np.mean(row_diffs))
        se_final = float(np.std(row_diffs, ddof=1) / np.sqrt(n_units))
    elif ar1_phi > 0.0 and block_size > 1:
        # AR(1) temporally autocorrelated row errors grouped into contiguous 24h blocks
        innov_sd = sd_final_row * np.sqrt(1.0 - ar1_phi ** 2)
        eps = rng.normal(0.0, innov_sd, size=n_test)
        e = np.empty(n_test, dtype=float)
        e[0] = rng.normal(0.0, sd_final_row)
        for idx in range(1, n_test):
            e[idx] = ar1_phi * e[idx - 1] + eps[idx]
        n_units = int(np.ceil(n_test / block_size))
        block_means = np.array([e[s : min(s + block_size, n_test)].mean() for s in range(0, n_test, block_size)])
        final_shift = float(np.mean(e))
        se_final = float(np.std(block_means, ddof=1) / np.sqrt(n_units))
    else:
        n_units = n_test
        row_errs = _draw((n_test,), sd_final_row)
        final_shift = float(np.mean(row_errs))
        se_final = float(np.std(row_errs, ddof=1) / np.sqrt(n_test))

    arr = true_delta + part_shift + u_opt + u_mod + u_int + final_shift
    crossed = crossed_anova_decomposition(arr)
    fs = dict(
        se_final_sample=se_final,
        bootstrap_ci95=[crossed['mean_difference'] - 1.96 * se_final, crossed['mean_difference'] + 1.96 * se_final],
        resampling_units=n_units,
    )
    inf = combined_task_inference(crossed, fs, practical_margin=margin)
    conditional_target = float(true_delta + part_shift.mean())
    return inf, conditional_target


def run_expanded_calibration(trials: int = 5000, *, seed: int = 20261206) -> dict:
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    margin = 0.05

    scenario_specs = [
        ('null_zero', dict(true_delta=0.0, margin=margin)),
        ('margin_boundary', dict(true_delta=-margin, margin=margin)),
        ('nonzero_two_margins', dict(true_delta=-2.0 * margin, margin=margin)),
        ('model_schedule_dominated', dict(true_delta=0.0, margin=margin, sd_opt=0.005, sd_mod=0.035, sd_int=0.015)),
        ('heavy_tailed_t3', dict(true_delta=0.0, margin=margin, heavy_df=3.0)),
        ('heteroscedastic_cells', dict(true_delta=0.0, margin=margin, heteroscedastic=True)),
        ('partition_overlap_shift', dict(true_delta=0.0, margin=margin, part_corr_sd=0.025)),
        ('temporal_ar1_block24', dict(true_delta=0.0, margin=0.719, sd_opt=0.10, sd_mod=0.25, sd_int=1.50, sd_final_row=4.0, n_test=3476, ar1_phi=0.70, block_size=24)),
        ('small_sample_qsar_like', dict(true_delta=0.0, margin=0.005, sd_opt=0.004, sd_mod=0.006, sd_int=0.016, sd_final_row=0.062, n_test=212, classification_small=True)),
    ]

    scenarios = {}
    for name, kwargs in scenario_specs:
        cov_uncond = np.empty(trials, dtype=float)
        cov_cond = np.empty(trials, dtype=float)
        diff_rej = np.empty(trials, dtype=float)
        tost_eq = np.empty(trials, dtype=float)
        prec_ok = np.empty(trials, dtype=float)
        true_delta = kwargs['true_delta']
        for b in range(trials):
            inf, cond_target = _simulate_single_task(rng, **kwargs)
            lo, hi = inf['ci95_combined']
            cov_uncond[b] = float(lo <= true_delta <= hi)
            cov_cond[b] = float(lo <= cond_target <= hi)
            diff_rej[b] = float(inf['diff_p_raw'] < 0.05)
            tost_eq[b] = float(inf['tost_p_raw'] < 0.05)
            prec_ok[b] = float(inf['precision_adequate_for_margin'])
        scenarios[name] = dict(
            true_delta=true_delta,
            margin=kwargs['margin'],
            ci95_coverage_unconditional=_mc_summary(cov_uncond),
            ci95_coverage_conditional_on_partitions=_mc_summary(cov_cond),
            diff_rejection=_mc_summary(diff_rej),
            tost_equivalence=_mc_summary(tost_eq),
            precision_adequate=_mc_summary(prec_ok),
        )

    # 4-task Holm-Bonferroni FWER (global null + mixed 1-active / 3-null)
    fwer_global_null_diff = np.empty(trials, dtype=float)
    fwer_global_null_tost_boundary = np.empty(trials, dtype=float)
    fwer_mixed_null_diff = np.empty(trials, dtype=float)
    power_mixed_active_diff = np.empty(trials, dtype=float)
    for b in range(trials):
        # Global null difference family
        fam_null = {f't{i}': _simulate_single_task(rng, true_delta=0.0, margin=margin)[0] for i in range(4)}
        holm_null = apply_primary_family_holm(fam_null)
        fwer_global_null_diff[b] = float(any(v['difference_rejected_holm'] for v in holm_null.values()))
        # Global boundary TOST family (all 4 at exact margin -> any equivalence claim is a family-wise Type I error)
        fam_bnd = {f't{i}': _simulate_single_task(rng, true_delta=-margin, margin=margin)[0] for i in range(4)}
        holm_bnd = apply_primary_family_holm(fam_bnd)
        fwer_global_null_tost_boundary[b] = float(any(v['equivalence_supported_holm'] for v in holm_bnd.values()))
        # Mixed family: t0 active (-2*margin), t1..t3 null (0)
        fam_mix = {'t0': _simulate_single_task(rng, true_delta=-2.0 * margin, margin=margin)[0]}
        for i in range(1, 4):
            fam_mix[f't{i}'] = _simulate_single_task(rng, true_delta=0.0, margin=margin)[0]
        holm_mix = apply_primary_family_holm(fam_mix)
        power_mixed_active_diff[b] = float(holm_mix['t0']['difference_rejected_holm'])
        fwer_mixed_null_diff[b] = float(any(holm_mix[f't{i}']['difference_rejected_holm'] for i in range(1, 4)))

    holm_fwer = dict(
        global_null_diff_fwer=_mc_summary(fwer_global_null_diff),
        boundary_tost_fwer=_mc_summary(fwer_global_null_tost_boundary),
        mixed_null_tasks_diff_fwer=_mc_summary(fwer_mixed_null_diff),
        mixed_active_task_power=_mc_summary(power_mixed_active_diff),
    )

    payload = dict(
        schema=SCHEMA,
        status='POST_RELEASE_METHODOLOGICAL_VALIDATION',
        replaces_prerelease_calibration=False,
        synthetic_only=True,
        final_outcomes_accessed=False,
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=float(time.perf_counter() - started),
        seed=int(seed),
        trials_per_scenario=int(trials),
        design=dict(partitions=4, optimizers=20, model_schedules=3, alpha=0.05),
        scenarios=scenarios,
        holm_4task_family=holm_fwer,
    )
    payload['content_sha256'] = digest(payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=20261206)
    parser.add_argument('--output', type=Path, default=ROOT / 'output/research_extension/expanded_statistical_calibration.json')
    args = parser.parse_args()
    res = run_expanded_calibration(trials=args.trials, seed=args.seed)
    atomic_json(args.output, res)
    print(f"Expanded calibration ({args.trials} trials/scenario) complete in {res['elapsed_seconds']:.1f}s -> {args.output}")
    for name, s in res['scenarios'].items():
        print(
            f"  {name:26s}: cov_uncond={100*s['ci95_coverage_unconditional']['rate']:5.1f}% "
            f"cov_cond={100*s['ci95_coverage_conditional_on_partitions']['rate']:5.1f}% "
            f"diff_rej={100*s['diff_rejection']['rate']:5.1f}% tost={100*s['tost_equivalence']['rate']:5.1f}%"
        )
    hf = res['holm_4task_family']
    print(
        f"  4-task Holm FWER: null_diff={100*hf['global_null_diff_fwer']['rate']:.2f}% "
        f"boundary_tost={100*hf['boundary_tost_fwer']['rate']:.2f}% "
        f"mixed_null_fwer={100*hf['mixed_null_tasks_diff_fwer']['rate']:.2f}% "
        f"mixed_power={100*hf['mixed_active_task_power']['rate']:.2f}%"
    )


if __name__ == '__main__':
    main()

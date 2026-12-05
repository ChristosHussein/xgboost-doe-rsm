"""Crossed-design paired inference and calibration for the research extension.

Separates and combines:
1. Crossed search/model randomization uncertainty (two-way crossed ANOVA within
   each development partition, with partition sensitivity reported separately
   because overlapping partitions are not independent datasets).
2. Model-conditional finite final-sample uncertainty (paired row, exact-group,
   or chronological 24h-block bootstrap over frozen test predictions).
3. Predeclared task-level Holm corrections for separate difference and TOST
   equivalence families, distinguishing non-significance, practical equivalence,
   and insufficient precision.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

from extended.statistics import holm


def crossed_anova_decomposition(matrix_3d: np.ndarray) -> dict:
    """Decompose a P x O x M paired contrast array into crossed variance components.

    Treats optimizer seeds (O) and model-seed schedules (M) as crossed random
    factors within each partition (P). Overlapping partitions are summarized
    descriptively (between-partition variance and partition-cluster SE) rather
    than assumed to be independent dataset draws.
    """
    arr = np.asarray(matrix_3d, dtype=float)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 2 or arr.shape[2] < 2:
        raise ValueError('Expected a P x O x M array with P >= 1, O >= 2, M >= 2')
    if not np.isfinite(arr).all():
        raise ValueError('Non-finite values in crossed contrast array')

    p_count, o_count, m_count = arr.shape
    per_partition = []
    for p in range(p_count):
        mat = arr[p]
        grand = float(mat.mean())
        opt_means = mat.mean(axis=1)
        mod_means = mat.mean(axis=0)
        ss_opt = float(m_count * np.sum((opt_means - grand) ** 2))
        ss_mod = float(o_count * np.sum((mod_means - grand) ** 2))
        resid = mat - opt_means[:, None] - mod_means[None, :] + grand
        ss_int = float(np.sum(resid ** 2))
        ms_opt = ss_opt / (o_count - 1)
        ms_mod = ss_mod / (m_count - 1)
        ms_int = ss_int / ((o_count - 1) * (m_count - 1))
        var_int = max(0.0, ms_int)
        var_opt = max(0.0, (ms_opt - ms_int) / m_count)
        var_mod = max(0.0, (ms_mod - ms_int) / o_count)
        per_partition.append(dict(
            partition_index=p,
            mean_diff=grand,
            cell_sd=float(np.std(mat, ddof=1)),
            ms_optimizer=ms_opt,
            ms_model_schedule=ms_mod,
            ms_interaction=ms_int,
            var_optimizer=var_opt,
            var_model_schedule=var_mod,
            var_interaction=var_int,
        ))

    var_opt_pool = float(np.mean([r['var_optimizer'] for r in per_partition]))
    var_mod_pool = float(np.mean([r['var_model_schedule'] for r in per_partition]))
    var_int_pool = float(np.mean([r['var_interaction'] for r in per_partition]))
    part_means = np.asarray([r['mean_diff'] for r in per_partition], dtype=float)
    grand_mean = float(part_means.mean())
    between_part_var = float(np.var(part_means, ddof=1)) if p_count > 1 else 0.0

    # Conditional search/model variance of the grand mean across the P fixed partitions
    var_cond_within = (var_opt_pool / o_count + var_mod_pool / m_count + var_int_pool / (o_count * m_count))
    se_crossed_conditional = float(np.sqrt(max(0.0, var_cond_within / p_count)))
    se_partition_cluster = float(np.std(part_means, ddof=1) / np.sqrt(p_count)) if p_count > 1 else None

    # Conservative Satterthwaite-style effective df bounded below by min(O-1, M-1) * P (min 1)
    # Using the exact linear combination of pooled mean squares:
    # Var(mean) = [MS_opt + MS_mod - MS_int] / (P * O * M)
    ms_opt_pool = float(np.mean([r['ms_optimizer'] for r in per_partition]))
    ms_mod_pool = float(np.mean([r['ms_model_schedule'] for r in per_partition]))
    ms_int_pool = float(np.mean([r['ms_interaction'] for r in per_partition]))
    df_opt = p_count * (o_count - 1)
    df_mod = p_count * (m_count - 1)
    df_int = p_count * (o_count - 1) * (m_count - 1)
    # Conservative positive variance estimate (truncated variance components)
    denom_satt = (
        (ms_opt_pool ** 2) / df_opt
        + (ms_mod_pool ** 2) / df_mod
        + (ms_int_pool ** 2) / df_int
    )
    if denom_satt > 0 and (ms_opt_pool + ms_mod_pool) > 0:
        eff_df = float(((ms_opt_pool + ms_mod_pool) ** 2) / denom_satt)
        eff_df = float(max(1.0, min(eff_df, float(df_opt + df_mod + df_int))))
    else:
        eff_df = float(max(1, min(df_opt, df_mod)))

    return dict(
        shape=dict(partitions=p_count, optimizers=o_count, model_schedules=m_count),
        mean_difference=grand_mean,
        partition_means=part_means.tolist(),
        between_partition_variance=between_part_var,
        var_optimizer=var_opt_pool,
        var_model_schedule=var_mod_pool,
        var_interaction=var_int_pool,
        se_crossed_conditional=se_crossed_conditional,
        effective_df_crossed=eff_df,
        se_partition_cluster=se_partition_cluster,
        per_partition=per_partition,
        scope_note='Conditional on the sampled overlapping development partitions; not independent-dataset generalization.',
    )


def _metric_loss(y_true: np.ndarray, y_pred: np.ndarray, task: str) -> float:
    if task == 'classification':
        return float(1.0 - f1_score(y_true, y_pred, average='macro', labels=[0, 1], zero_division=0))
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def paired_final_sample_bootstrap(
    y_true: np.ndarray,
    preds_adaptive: np.ndarray,
    preds_planned: np.ndarray,
    *,
    task: str,
    block_size: int = 1,
    groups: np.ndarray | None = None,
    resamples: int = 2000,
    seed: int = 9101,
) -> dict:
    """Model-conditional paired resampling of final-sample examples/blocks/groups.

    ``preds_adaptive`` and ``preds_planned`` have shape ``(C, N)`` where ``C``
    is the number of matched frozen cases and ``N`` is the number of test rows.
    """
    y = np.asarray(y_true)
    pa = np.asarray(preds_adaptive)
    pp = np.asarray(preds_planned)
    if pa.ndim != 2 or pp.ndim != 2 or pa.shape != pp.shape or pa.shape[1] != len(y):
        raise ValueError('Expected paired (C, N) prediction matrices matching y_true length N')
    n_cases, n_rows = pa.shape
    if n_rows < 2 or resamples < 50:
        raise ValueError('Need at least 2 test rows and 50 bootstrap resamples')
    if groups is not None and block_size > 1:
        raise ValueError('Specify either groups or chronological block_size > 1, not both')

    rng = np.random.default_rng(seed)
    if task == 'regression':
        sq_a = (y[None, :].astype(float) - pa.astype(float)) ** 2
        sq_p = (y[None, :].astype(float) - pp.astype(float)) ** 2
        observed = float(np.mean(np.sqrt(sq_a.mean(axis=1)) - np.sqrt(sq_p.mean(axis=1))))
    elif task == 'classification':
        y_int = y.astype(np.int64)
        pa_int = pa.astype(np.int64)
        pp_int = pp.astype(np.int64)
        # Vectorized confusion counts per case & row for fast exact macro-F1 bootstrap
        obs_diffs = [_metric_loss(y_int, pa_int[c], task) - _metric_loss(y_int, pp_int[c], task)
                     for c in range(n_cases)]
        observed = float(np.mean(obs_diffs))
    else:
        raise ValueError(f'Unknown task type: {task}')

    # Precompute resampling unit index lists
    if groups is not None:
        g = np.asarray(groups)
        if len(g) != n_rows:
            raise ValueError('groups length must match y_true')
        _, inv = np.unique(g, return_inverse=True)
        n_units = int(inv.max()) + 1
        unit_indices = [np.flatnonzero(inv == u) for u in range(n_units)]
        unit_label = 'exact_feature_groups'
    elif block_size > 1:
        starts = list(range(0, n_rows, int(block_size)))
        unit_indices = [np.arange(s, min(s + int(block_size), n_rows)) for s in starts]
        n_units = len(unit_indices)
        unit_label = f'contiguous_blocks_{int(block_size)}'
    else:
        n_units = n_rows
        unit_indices = None
        unit_label = 'paired_rows'

    boot = np.empty(resamples, dtype=float)
    if task == 'regression':
        if unit_indices is None:
            for b in range(resamples):
                w = rng.multinomial(n_rows, np.full(n_rows, 1.0 / n_rows))
                ma = (sq_a @ w) / n_rows
                mp = (sq_p @ w) / n_rows
                boot[b] = float(np.mean(np.sqrt(ma) - np.sqrt(mp)))
        else:
            unit_sum_a = np.column_stack([sq_a[:, idx].sum(axis=1) for idx in unit_indices])
            unit_sum_p = np.column_stack([sq_p[:, idx].sum(axis=1) for idx in unit_indices])
            unit_len = np.asarray([len(idx) for idx in unit_indices], dtype=float)
            for b in range(resamples):
                w = rng.multinomial(n_units, np.full(n_units, 1.0 / n_units))
                denom = float(unit_len @ w)
                ma = (unit_sum_a @ w) / denom
                mp = (unit_sum_p @ w) / denom
                boot[b] = float(np.mean(np.sqrt(ma) - np.sqrt(mp)))
    else:
        # Exact vectorized per-row indicator matrices for TP/FP/FN across classes 0 and 1
        tp1_a = ((y_int[None, :] == 1) & (pa_int == 1)).astype(np.float64)
        fp1_a = ((y_int[None, :] == 0) & (pa_int == 1)).astype(np.float64)
        fn1_a = ((y_int[None, :] == 1) & (pa_int == 0)).astype(np.float64)
        tn1_a = ((y_int[None, :] == 0) & (pa_int == 0)).astype(np.float64)

        tp1_p = ((y_int[None, :] == 1) & (pp_int == 1)).astype(np.float64)
        fp1_p = ((y_int[None, :] == 0) & (pp_int == 1)).astype(np.float64)
        fn1_p = ((y_int[None, :] == 1) & (pp_int == 0)).astype(np.float64)
        tn1_p = ((y_int[None, :] == 0) & (pp_int == 0)).astype(np.float64)

        if unit_indices is not None:
            def _agg(m):
                return np.column_stack([m[:, idx].sum(axis=1) for idx in unit_indices])
            tp1_a, fp1_a, fn1_a, tn1_a = _agg(tp1_a), _agg(fp1_a), _agg(fn1_a), _agg(tn1_a)
            tp1_p, fp1_p, fn1_p, tn1_p = _agg(tp1_p), _agg(fp1_p), _agg(fn1_p), _agg(tn1_p)

        def _macro_f1_loss(tp1, fp1, fn1, tn1):
            d1 = 2.0 * tp1 + fp1 + fn1
            f1_1 = np.where(d1 > 0, 2.0 * tp1 / np.where(d1 > 0, d1, 1.0), 0.0)
            d0 = 2.0 * tn1 + fn1 + fp1
            f1_0 = np.where(d0 > 0, 2.0 * tn1 / np.where(d0 > 0, d0, 1.0), 0.0)
            return 1.0 - 0.5 * (f1_0 + f1_1)

        probs = np.full(n_units, 1.0 / n_units)
        for b in range(resamples):
            w = rng.multinomial(n_units, probs).astype(np.float64)
            la = _macro_f1_loss(tp1_a @ w, fp1_a @ w, fn1_a @ w, tn1_a @ w)
            lp = _macro_f1_loss(tp1_p @ w, fp1_p @ w, fn1_p @ w, tn1_p @ w)
            boot[b] = float(np.mean(la - lp))

    se_final = float(np.std(boot, ddof=1))
    return dict(
        observed_mean_difference=observed,
        se_final_sample=se_final,
        bootstrap_ci95=[float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        bootstrap_ci90=[float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))],
        resamples=int(resamples),
        test_rows=int(n_rows),
        resampling_units=int(n_units),
        resampling_unit_policy=unit_label,
        scope_note='Model-conditional finite final-sample uncertainty only; holds fitted models fixed.',
    )


def combined_task_inference(
    crossed: dict,
    final_sample: dict,
    *,
    practical_margin: float,
    alpha: float = 0.05,
) -> dict:
    """Combine crossed search/model SE with finite final-sample SE for one task."""
    if practical_margin <= 0 or not np.isfinite(practical_margin):
        raise ValueError('practical_margin must be finite and positive')
    mean = float(crossed['mean_difference'])
    se_search = float(crossed['se_crossed_conditional'])
    se_final = float(final_sample['se_final_sample'])
    se_combined = float(np.sqrt(se_search ** 2 + se_final ** 2))

    # Effective df combining finite-df crossed term and large-sample bootstrap term
    df_search = float(crossed['effective_df_crossed'])
    df_final = float(max(1, final_sample['resampling_units'] - 1))
    if se_combined > 0:
        num = (se_search ** 2 + se_final ** 2) ** 2
        den = ((se_search ** 4) / df_search if se_search > 0 else 0.0) + (
            (se_final ** 4) / df_final if se_final > 0 else 0.0
        )
        eff_df = float(max(1.0, num / den)) if den > 0 else df_final
        t95 = float(stats.t.ppf(1.0 - alpha / 2.0, eff_df))
        t90 = float(stats.t.ppf(1.0 - alpha, eff_df))
        ci95 = [mean - t95 * se_combined, mean + t95 * se_combined]
        ci90 = [mean - t90 * se_combined, mean + t90 * se_combined]
        diff_p = float(2.0 * stats.t.sf(abs(mean) / se_combined, eff_df))
        tost_lower = float(stats.t.sf((mean + practical_margin) / se_combined, eff_df))
        tost_upper = float(stats.t.cdf((mean - practical_margin) / se_combined, eff_df))
        tost_p = float(max(tost_lower, tost_upper))
    else:
        eff_df = df_final
        ci95 = [mean, mean]
        ci90 = [mean, mean]
        diff_p = 1.0 if mean == 0.0 else 0.0
        tost_p = 0.0 if abs(mean) < practical_margin else 1.0

    # Also report pure search-only and pure final-sample-only CIs side by side
    t95_s = float(stats.t.ppf(1.0 - alpha / 2.0, df_search))
    ci95_search_only = [mean - t95_s * se_search, mean + t95_s * se_search]

    return dict(
        mean_difference=mean,
        practical_margin=float(practical_margin),
        se_search_conditional=se_search,
        se_final_sample=se_final,
        se_combined=se_combined,
        effective_df_combined=eff_df,
        ci95_combined=ci95,
        ci90_combined=ci90,
        ci95_search_only=ci95_search_only,
        ci95_final_sample_only=final_sample['bootstrap_ci95'],
        diff_p_raw=diff_p,
        tost_p_raw=tost_p,
        halfwidth95_combined=float(0.5 * (ci95[1] - ci95[0])),
        precision_adequate_for_margin=bool(0.5 * (ci95[1] - ci95[0]) < practical_margin),
    )


def apply_primary_family_holm(task_results: dict[str, dict], *, alpha: float = 0.05) -> dict[str, dict]:
    """Apply separate Holm corrections to task-level difference and TOST families."""
    names = sorted(task_results.keys())
    diff_raw = [task_results[k]['diff_p_raw'] for k in names]
    tost_raw = [task_results[k]['tost_p_raw'] for k in names]
    diff_adj = holm(diff_raw)
    tost_adj = holm(tost_raw)

    out = {}
    for name, dp, tp in zip(names, diff_adj, tost_adj):
        item = dict(task_results[name])
        margin = item['practical_margin']
        lo95, hi95 = item['ci95_combined']
        diff_sig = bool(dp is not None and dp < alpha)
        equiv_sig = bool(tp is not None and tp < alpha)
        outside_margin = bool(hi95 < -margin or lo95 > margin)
        if diff_sig and outside_margin:
            verdict = 'MEANINGFUL_DIFFERENCE'
        elif diff_sig and equiv_sig:
            verdict = 'STATISTICALLY_SIGNIFICANT_WITHIN_MARGIN'
        elif equiv_sig:
            verdict = 'PRACTICALLY_EQUIVALENT'
        elif diff_sig:
            verdict = 'STATISTICALLY_SIGNIFICANT_MAGNITUDE_UNCERTAIN'
        else:
            verdict = 'INCONCLUSIVE_INSUFFICIENT_PRECISION'
        item.update(
            diff_p_holm=dp,
            tost_p_holm=tp,
            difference_rejected_holm=diff_sig,
            equivalence_supported_holm=equiv_sig,
            verdict=verdict,
        )
        out[name] = item
    return out


def calibrate_crossed_inference(
    *,
    partitions: int = 4,
    optimizers: int = 20,
    model_schedules: int = 3,
    n_test: int = 1000,
    margin: float = 0.05,
    trials: int = 200,
    seed: int = 20261119,
) -> dict:
    """Synthetic null & nonzero calibration check for crossed + finite-sample inference."""
    rng = np.random.default_rng(seed)
    scenarios = dict(
        null_zero=0.0,
        nonzero_two_margins=-2.0 * margin,
    )
    report = {}
    for label, true_delta in scenarios.items():
        diff_rejections = 0
        equiv_supports = 0
        ci_covers_truth = 0
        for _ in range(trials):
            # Simulate crossed search/model noise + independent finite-sample error
            u_opt = rng.normal(0.0, 0.015, size=(partitions, optimizers, 1))
            u_mod = rng.normal(0.0, 0.015, size=(partitions, 1, model_schedules))
            u_int = rng.normal(0.0, 0.025, size=(partitions, optimizers, model_schedules))
            se_final_true = 0.012
            final_err = float(rng.normal(0.0, se_final_true))
            mat = true_delta + final_err + u_opt + u_mod + u_int
            crossed = crossed_anova_decomposition(mat)
            # Simulated noisy estimate of SE_final from n_test rows (chi-square sampling)
            se_final_hat = float(se_final_true * np.sqrt(rng.chisquare(n_test - 1) / (n_test - 1)))
            fake_final = dict(
                se_final_sample=se_final_hat,
                bootstrap_ci95=[crossed['mean_difference'] - 1.96 * se_final_hat,
                                crossed['mean_difference'] + 1.96 * se_final_hat],
                resampling_units=n_test,
            )
            inf = combined_task_inference(crossed, fake_final, practical_margin=margin)
            if inf['diff_p_raw'] < 0.05:
                diff_rejections += 1
            if inf['tost_p_raw'] < 0.05:
                equiv_supports += 1
            if inf['ci95_combined'][0] <= true_delta <= inf['ci95_combined'][1]:
                ci_covers_truth += 1
        report[label] = dict(
            true_delta=float(true_delta),
            margin=float(margin),
            trials=int(trials),
            diff_rejection_rate=diff_rejections / trials,
            tost_equivalence_rate=equiv_supports / trials,
            ci95_empirical_coverage=ci_covers_truth / trials,
        )
    return dict(
        schema='crossed-inference-calibration-v1',
        synthetic_only=True,
        design=dict(partitions=partitions, optimizers=optimizers, model_schedules=model_schedules, n_test=n_test),
        scenarios=report,
    )

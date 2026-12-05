"""Prospective split-cluster analyses; search seeds are not independent splits.

Intervals/tests are conditional working analyses of overlapping random
partitions. They do not establish independent-dataset generalization.
"""
from itertools import combinations

import numpy as np
from scipy import stats


def _matrix(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or min(values.shape) < 2 or not np.isfinite(values).all():
        raise ValueError('Expected a complete finite split-by-seed matrix')
    return values


def variance_components(values):
    y = _matrix(values)
    splits, seeds = y.shape
    means = y.mean(axis=1)
    within = float(np.sum((y-means[:, None])**2)/(splits*(seeds-1)))
    between_ms = float(seeds*np.var(means, ddof=1))
    between = max(0., (between_ms-within)/seeds)
    standard_error = float(np.std(means, ddof=1)/np.sqrt(splits))
    half = stats.t.ppf(.975, splits-1)*standard_error
    return dict(mean=float(y.mean()), ci95=[float(y.mean()-half), float(y.mean()+half)],
        split_variance=between, search_model_variance=within, split_mean_square=between_ms,
        total_sd=float(np.sqrt(between+within)), split_sd=float(np.sqrt(between)),
        search_model_sd=float(np.sqrt(within)),
        split_variance_share=between/(between+within) if between+within else None,
        split_count=splits, seeds_per_split=seeds, inference_df=splits-1,
        interpretation='Within-split variance combines search, model randomness and their interaction; between-split variation also includes capacity calibration; repeated partitions overlap.')


def paired_comparison(first, second, *, baseline_development_loss, bootstrap_seed=9101,
                      bootstrap_resamples=10000,margins=(.01,.005)):
    a, b = _matrix(first), _matrix(second)
    if a.shape != b.shape or baseline_development_loss <= 0 or not np.isfinite(baseline_development_loss):
        raise ValueError('Paired complete matrices and frozen positive development baseline required')
    difference = (a-b).mean(axis=1)
    n = len(difference)
    mean = float(difference.mean())
    sd = float(difference.std(ddof=1))
    se = sd/np.sqrt(n)
    rng = np.random.default_rng(bootstrap_seed)
    sampled = difference[rng.integers(0, n, (bootstrap_resamples, n))].mean(axis=1)
    result = dict(mean_difference=mean, split_differences=difference.tolist(),
        ci95=[float(mean-stats.t.ppf(.975, n-1)*se), float(mean+stats.t.ppf(.975, n-1)*se)],
        ci90=[float(mean-stats.t.ppf(.95, n-1)*se), float(mean+stats.t.ppf(.95, n-1)*se)],
        bootstrap_ci95=np.quantile(sampled, [.025, .975]).tolist(),
        bootstrap_unit='paired split clusters, retaining all search seeds',
        baseline_development_loss=float(baseline_development_loss),
        inference_df=n-1, independent_search_pairs_claimed=False)
    if se == 0:
        result.update(status='DEGENERATE_SPLIT_DIFFERENCES', paired_t_p=None, wilcoxon_p=None,
                      cohens_dz=None, tost={})
        return result
    result.update(status='WORKING_SPLIT_CLUSTER_ANALYSIS',
        paired_t_p=float(2*stats.t.sf(abs(mean/se), n-1)),
        wilcoxon_p=float(stats.wilcoxon(difference).pvalue), cohens_dz=mean/sd, tost={})
    for relative in margins:
        margin = relative*baseline_development_loss
        lower = stats.t.sf((mean+margin)/se, n-1)
        upper = stats.t.cdf((mean-margin)/se, n-1)
        p = float(max(lower, upper))
        result['tost'][str(relative)] = dict(margin=margin, p_value=p,
            equivalent_unadjusted=p < .05,
            meaningful_difference_supported=bool(result['ci95'][1] < -margin or result['ci95'][0] > margin))
    return result


def holm(p_values):
    """Return adjusted values in input order; undefined tests stay undefined."""
    result = [None]*len(p_values)
    defined = sorted((float(p), i) for i, p in enumerate(p_values) if p is not None)
    running = 0.
    for rank, (p, index) in enumerate(defined):
        if not 0 <= p <= 1:
            raise ValueError('Invalid p-value')
        running = max(running, min(1., (len(defined)-rank)*p))
        result[index] = running
    return result


def convergence_at_time(records, grid):
    """Right-continuous incumbent after completed evaluations; never interpolate future data."""
    times = np.asarray([r['cumulative_wall_clock_sec'] for r in records])
    scores = np.asarray([r['incumbent_best_val_loss'] for r in records])
    if not len(times) or np.any(np.diff(times) < 0):
        raise ValueError('Ordered completed evaluation timestamps required')
    ids = np.searchsorted(times, grid, side='right')-1
    return [None if i < 0 else float(scores[i]) for i in ids]


def target_attainment(records, target):
    for row in records:
        if row['incumbent_best_val_loss'] <= target:
            return dict(reached=True, evaluations=row['eval_index'], seconds=row['cumulative_wall_clock_sec'])
    return dict(reached=False, evaluations=None, seconds=None,
                censoring='Not reached within the recorded budget; not assigned zero time')

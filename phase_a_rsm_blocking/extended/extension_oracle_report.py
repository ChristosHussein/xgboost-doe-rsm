"""Read-only comparison and paper-binding report generator for Experiment B oracles.

Synthesizes completed Experiment B oracle mechanism suites:
- Development legacy GP vs. development stabilized GP (method engineering selection)
- Disjoint held-out confirmation suite (out-of-sample validation after freeze)

Verifies synthetic-only provenance, exact Shapley coalition checks, and computes
structured summary tables for regret, selection optimism, global/local surrogate
RMSE, dual latent/noisy 95% coverage, oracle SHAP/Sobol attribution error, and
GP length-scale collapse rates.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from extended.common import atomic_json

SCHEMA = 'research-extension-oracle-report-v1'
METHODS = (
    'Planned_CCD',
    'Sequential_CCD_GP',
    'Random_Pool_CCD',
    'Planned_LHS',
    'Sequential_LHS_GP',
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_verified_suite(suite_dir: Path, expected_group: str) -> tuple[dict, str]:
    suite_dir = Path(suite_dir).resolve()
    res_path = suite_dir / 'oracle_mechanism_results.json'
    if not res_path.is_file():
        raise FileNotFoundError(f'Missing completed oracle results: {res_path}')
    data = json.loads(res_path.read_text(encoding='utf-8'))
    if (data.get('status') != 'ORACLE_MECHANISMS_COMPLETE'
            or data.get('synthetic_only') is not True
            or data.get('final_outcomes_accessed') is not False):
        raise ValueError(f'Oracle suite failed completion or synthetic-only check: {res_path}')
    if data.get('instance_group') != expected_group:
        raise ValueError(f'Expected instance_group={expected_group}, got {data.get("instance_group")}')
    checks = data.get('oracle_checks', [])
    if not checks or max(float(c['max_absolute_discrepancy']) for c in checks) > 1e-10:
        raise ValueError(f'Oracle coalition verification check missing or exceeded 1e-10: {res_path}')
    return data, _sha256(res_path)


def summarize_suite(data: dict) -> dict:
    """Aggregate regret, optimism, surrogate fidelity, coverage, attribution, and collapse rates."""
    recs = data['records']
    cases = sorted({r['case'] for r in recs})
    regimes = sorted({r['noise_regime'] for r in recs})
    checkpoints = sorted({s['checkpoint'] for r in recs for s in r['checkpoint_selections']})
    max_cp = max(checkpoints)

    # 1. Optimization performance table by (case, regime, checkpoint, method)
    opt_rows = []
    for case in cases:
        for reg in regimes:
            for cp in checkpoints:
                for m in METHODS:
                    sels = [
                        s for r in recs
                        if r['case'] == case and r['noise_regime'] == reg and r['method'] == m
                        for s in r['checkpoint_selections'] if s['checkpoint'] == cp
                    ]
                    if not sels:
                        continue
                    opt_rows.append(dict(
                        case=case,
                        noise_regime=reg,
                        checkpoint=cp,
                        method=m,
                        repeats=len(sels),
                        mean_true_regret=float(np.mean([s['true_regret'] for s in sels])),
                        sd_true_regret=float(np.std([s['true_regret'] for s in sels], ddof=1)) if len(sels) > 1 else 0.0,
                        mean_gain_over_initial=float(np.mean([s['true_gain_over_initial'] for s in sels])),
                        mean_selection_optimism=float(np.mean([s['selection_optimism'] for s in sels])),
                    ))

    # 2. Matched pairwise contrasts at max_cp
    contrasts = [
        ('Sequential_CCD_GP', 'Planned_CCD', 'adaptive_minus_planned_ccd'),
        ('Sequential_CCD_GP', 'Random_Pool_CCD', 'adaptive_minus_random_pool_ccd'),
        ('Planned_CCD', 'Random_Pool_CCD', 'planned_minus_random_pool_ccd'),
        ('Sequential_LHS_GP', 'Planned_LHS', 'adaptive_minus_planned_lhs'),
        ('Sequential_CCD_GP', 'Sequential_LHS_GP', 'ccd_minus_lhs_adaptive'),
        ('Planned_CCD', 'Planned_LHS', 'ccd_minus_lhs_planned'),
    ]
    paired_contrasts = []
    for case in cases:
        for reg in regimes:
            by_rm = {}
            for r in recs:
                if r['case'] == case and r['noise_regime'] == reg:
                    s_max = [s for s in r['checkpoint_selections'] if s['checkpoint'] == max_cp][0]
                    by_rm[(r['repeat'], r['method'])] = float(s_max['true_regret'])
            repeats = sorted({rep for rep, _ in by_rm})
            for m_a, m_b, cname in contrasts:
                diffs = [by_rm[(rep, m_a)] - by_rm[(rep, m_b)]
                         for rep in repeats if (rep, m_a) in by_rm and (rep, m_b) in by_rm]
                if not diffs:
                    continue
                paired_contrasts.append(dict(
                    case=case,
                    noise_regime=reg,
                    checkpoint=max_cp,
                    contrast=cname,
                    method_a=m_a,
                    method_b=m_b,
                    repeats=len(diffs),
                    mean_regret_diff=float(np.mean(diffs)),
                    sd_regret_diff=float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
                    wins_method_a=int(sum(d < -1e-12 for d in diffs)),
                    ties=int(sum(abs(d) <= 1e-12 for d in diffs)),
                    wins_method_b=int(sum(d > 1e-12 for d in diffs)),
                ))

    # 3. Surrogate & attribution fidelity at max_cp by (case, regime, method, surrogate)
    surr_rows = []
    total_gp_fits = 0
    total_gp_lower_bound_collapse = 0
    for case in cases:
        for reg in regimes:
            for m in METHODS:
                for fam in ('quadratic', 'gp'):
                    items = [
                        s for r in recs
                        if r['case'] == case and r['noise_regime'] == reg and r['method'] == m
                        for s in r['surrogates']
                        if s['checkpoint'] == max_cp and s['surrogate'] == fam and s['status'] == 'OBSERVED'
                    ]
                    if not items:
                        continue
                    ls_collapse = sum(
                        1 for s in items
                        if any('length_scale is close to the specified lower bound' in w for w in s.get('fit_warnings', []))
                    )
                    if fam == 'gp':
                        total_gp_fits += len(items)
                        total_gp_lower_bound_collapse += ls_collapse
                    sobol_vals = [
                        s['attribution']['total_effect_rmse'] for s in items
                        if s.get('attribution') and s['attribution'].get('total_effect_rmse') is not None
                    ]
                    surr_rows.append(dict(
                        case=case,
                        noise_regime=reg,
                        checkpoint=max_cp,
                        method=m,
                        surrogate=fam,
                        repeats=len(items),
                        mean_global_latent_rmse=float(np.mean([s['regions']['global']['latent_rmse'] for s in items])),
                        mean_local_latent_rmse=float(np.mean([s['regions']['local']['latent_rmse'] for s in items])),
                        mean_global_latent_cov95=float(np.mean([s['regions']['global']['latent_coverage95'] for s in items])),
                        mean_global_noisy_cov95=float(np.mean([s['regions']['global']['noisy_coverage95'] for s in items])),
                        mean_local_latent_cov95=float(np.mean([s['regions']['local']['latent_coverage95'] for s in items])),
                        mean_shap_rmse=float(np.mean([s['attribution']['shap_value_rmse'] for s in items if s.get('attribution')])),
                        mean_shap_interaction_rmse=float(np.mean([s['attribution']['shap_interaction_rmse'] for s in items if s.get('attribution')])),
                        mean_sobol_total_rmse=float(np.mean(sobol_vals)) if sobol_vals else None,
                        length_scale_lower_collapse_count=int(ls_collapse),
                    ))

    # 4. Overall headline means across all 20 (case x regime) strata for Sequential_CCD_GP at max_cp
    seq_ccd_opt = [r for r in opt_rows if r['checkpoint'] == max_cp and r['method'] == 'Sequential_CCD_GP']
    plan_ccd_opt = [r for r in opt_rows if r['checkpoint'] == max_cp and r['method'] == 'Planned_CCD']
    rand_ccd_opt = [r for r in opt_rows if r['checkpoint'] == max_cp and r['method'] == 'Random_Pool_CCD']
    seq_ccd_gp_surr = [r for r in surr_rows if r['method'] == 'Sequential_CCD_GP' and r['surrogate'] == 'gp']
    seq_ccd_q_surr = [r for r in surr_rows if r['method'] == 'Sequential_CCD_GP' and r['surrogate'] == 'quadratic']

    headline = dict(
        checkpoint=max_cp,
        strata_count=len(seq_ccd_opt),
        mean_regret_planned_ccd=float(np.mean([r['mean_true_regret'] for r in plan_ccd_opt])),
        mean_regret_sequential_ccd_gp=float(np.mean([r['mean_true_regret'] for r in seq_ccd_opt])),
        mean_regret_random_pool_ccd=float(np.mean([r['mean_true_regret'] for r in rand_ccd_opt])),
        mean_gp_global_rmse_on_seq_ccd=float(np.mean([r['mean_global_latent_rmse'] for r in seq_ccd_gp_surr])),
        mean_gp_local_rmse_on_seq_ccd=float(np.mean([r['mean_local_latent_rmse'] for r in seq_ccd_gp_surr])),
        mean_gp_shap_rmse_on_seq_ccd=float(np.mean([r['mean_shap_rmse'] for r in seq_ccd_gp_surr])),
        mean_gp_sobol_rmse_on_seq_ccd=float(np.mean([r['mean_sobol_total_rmse'] for r in seq_ccd_gp_surr if r['mean_sobol_total_rmse'] is not None])),
        mean_quad_global_rmse_on_seq_ccd=float(np.mean([r['mean_global_latent_rmse'] for r in seq_ccd_q_surr])),
        gp_length_scale_lower_collapse_rate=(total_gp_lower_bound_collapse / total_gp_fits) if total_gp_fits else 0.0,
        gp_length_scale_lower_collapse_count=int(total_gp_lower_bound_collapse),
        gp_total_fits_at_max_cp=int(total_gp_fits),
    )

    return dict(
        instance_group=data['instance_group'],
        protocol_sha256=data['protocol_sha256'],
        elapsed_seconds=float(data['elapsed_seconds']),
        max_oracle_shap_discrepancy=float(max(c['max_absolute_discrepancy'] for c in data['oracle_checks'])),
        headline=headline,
        optimization_table=opt_rows,
        paired_contrasts=paired_contrasts,
        surrogate_table=surr_rows,
    )


def build_oracle_comparison_report(
    dev_legacy_dir: Path,
    *,
    dev_stabilized_dir: Path | None = None,
    confirm_dir: Path | None = None,
) -> dict:
    dev_leg_data, dev_leg_sha = _load_verified_suite(dev_legacy_dir, 'development')
    report = dict(
        schema=SCHEMA,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        synthetic_only=True,
        final_outcomes_accessed=False,
        sources=dict(dev_legacy=dict(path=str(Path(dev_legacy_dir).resolve()), sha256=dev_leg_sha)),
        suites=dict(dev_legacy=summarize_suite(dev_leg_data)),
    )
    if dev_stabilized_dir is not None:
        dev_stab_data, dev_stab_sha = _load_verified_suite(dev_stabilized_dir, 'development')
        report['sources']['dev_stabilized'] = dict(path=str(Path(dev_stabilized_dir).resolve()), sha256=dev_stab_sha)
        report['suites']['dev_stabilized'] = summarize_suite(dev_stab_data)
        h_leg = report['suites']['dev_legacy']['headline']
        h_stab = report['suites']['dev_stabilized']['headline']
        report['development_gp_engineering_comparison'] = dict(
            legacy_mean_regret_seq_ccd=h_leg['mean_regret_sequential_ccd_gp'],
            stabilized_mean_regret_seq_ccd=h_stab['mean_regret_sequential_ccd_gp'],
            legacy_mean_gp_global_rmse=h_leg['mean_gp_global_rmse_on_seq_ccd'],
            stabilized_mean_gp_global_rmse=h_stab['mean_gp_global_rmse_on_seq_ccd'],
            legacy_mean_gp_local_rmse=h_leg['mean_gp_local_rmse_on_seq_ccd'],
            stabilized_mean_gp_local_rmse=h_stab['mean_gp_local_rmse_on_seq_ccd'],
            legacy_mean_gp_shap_rmse=h_leg['mean_gp_shap_rmse_on_seq_ccd'],
            stabilized_mean_gp_shap_rmse=h_stab['mean_gp_shap_rmse_on_seq_ccd'],
            legacy_collapse_rate=h_leg['gp_length_scale_lower_collapse_rate'],
            stabilized_collapse_rate=h_stab['gp_length_scale_lower_collapse_rate'],
            selected_variant=(
                'stabilized'
                if (h_stab['mean_gp_global_rmse_on_seq_ccd'] < h_leg['mean_gp_global_rmse_on_seq_ccd']
                    and h_stab['mean_regret_sequential_ccd_gp'] <= h_leg['mean_regret_sequential_ccd_gp'] + 1e-6)
                else 'legacy'
            ),
            selection_scope='DEVELOPMENT_ORACLE_INSTANCES_ONLY',
        )
    if confirm_dir is not None:
        conf_data, conf_sha = _load_verified_suite(confirm_dir, 'confirmation')
        report['sources']['confirmation'] = dict(path=str(Path(confirm_dir).resolve()), sha256=conf_sha)
        report['suites']['confirmation'] = summarize_suite(conf_data)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev-legacy', type=Path, required=True)
    parser.add_argument('--dev-stabilized', type=Path, default=None)
    parser.add_argument('--confirm', type=Path, default=None)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    rep = build_oracle_comparison_report(
        args.dev_legacy, dev_stabilized_dir=args.dev_stabilized, confirm_dir=args.confirm,
    )
    atomic_json(out, rep)
    print(json.dumps(dict(
        output=str(out),
        suites=sorted(rep['suites'].keys()),
        development_gp_engineering_comparison=rep.get('development_gp_engineering_comparison'),
    ), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

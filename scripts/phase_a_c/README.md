# Phase A & Phase C Experiment Code

This package contains:
1. **Phase A (California Housing RSM & Blocking):** blocked factorial screening, Face-Centered CCD, quadratic response surface modeling, lack-of-fit diagnostics, hardware-pinned CPU latency measurement, and repeated multi-objective optimizer benchmarks (`pipeline.py`, `analysis.py`, `latency.py`, `final_evaluation.py`, `scientific_stats.py`, `config.yaml`, `runners/run_benchmarks.py`).
2. **Phase C (Primary Confirmatory Study):** the `extended/` engine, analytical oracle suites, 2×2 GP stabilization ablation, 5,000-trial statistical calibration suite, archived post-hoc diagnostics, and resumable 10-stage sealed tabular campaign (`extended/`, `src/`, `runners/`).

## Quick Commands

Run from the repository root:

```bash
# Phase A smoke benchmark
python run_experiment.py --phase a --mode smoke

# Phase A full benchmark replication (writes to a fresh directory)
python run_experiment.py --phase a --mode full

# Phase C smoke run of the extended regression/classification harness
python scripts/phase_a_c/runners/run_extended_regression_study.py --mode smoke --stage all --n-splits 2 --n-seeds 2 --budget 60 --methods Planned_CCD Sequential_CCD_GP Maximin_LHS --time-fractions --cache results/extended_ci_cache --output-dir results/extended_ci_smoke

# Phase C standalone analytical oracles, GP ablation, and calibration suites
python scripts/phase_a_c/extended/extension_oracles.py --group confirmation --gp-variant stabilized --output-dir output/oracle_new
python scripts/phase_a_c/extended/extension_gp_ablation.py --mode full --workers 8 --output output/gp_ablation_new.json
python scripts/phase_a_c/extended/extension_calibration_validation.py --trials 5000 --output output/calibration_new.json
python scripts/phase_a_c/extended/extension_posthoc_diagnostics.py --output output/posthoc_new.json
```

Published outputs are stored under `../../results/phase_a/` and `../../results/phase_c/`. Unit tests are under `../../tests/phase_a_c/`.

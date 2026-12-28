# Planned Versus Adaptive Experimental Designs for XGBoost

Experimental code, unit tests, and published results investigating when planned and adaptive experimental designs provide complementary advantages for XGBoost hyperparameter optimization, global response modeling, and statistical explanation.

## Study Phases

- **Phase A (Preliminary Study — California Housing Regression):** Blocked Central Composite Design (CCD), quadratic response surfaces, lack-of-fit and confirmation diagnostics, and repeated multi-objective optimizer benchmarks (`scripts/phase_a_c/`, `results/phase_a/`).
- **Phase B (Preliminary Study — IMDb Sentiment Classification):** Static CCD, sequential CCD, and MO-TPE on sparse TF-IDF features with shared folds and equal fit budgets, ANOVA vs. surrogate SHAP comparisons, reserved confirmation, and local word-perturbation analysis (`scripts/phase_b/`, `results/phase_b/`).
- **Phase C (Primary Confirmatory Study):** Controlled analytical oracle suites (1,500 synthetic trajectories plus an independently seeded 500-trajectory 2×2 factorial GP stabilization ablation), a four-dataset, three-tier sealed tabular campaign (`abalone`, `bike_sharing`, `magic_gamma_telescope`, `qsar_biodegradation`; 2,880 fixed-fit searches up to 112 complete 5-fold evaluations, 640 equal-wall-clock searches, 16 post-freeze unseen response panels, untuned baselines, 3-session pinned CPU latency microbenchmarks, Holm-adjusted crossed ANOVA + paired bootstrap inference), archived post-hoc diagnostics, and a 5,000-trial statistical calibration stress suite (`scripts/phase_a_c/extended/`, `results/phase_c/`).

## Repository Structure

```text
.
├── run_experiment.py           # Unified CLI entrypoint for Phase A & B smoke and full runs
├── pyproject.toml              # Project metadata and pytest path configuration
├── requirements.txt            # Pinned Python dependencies (Python 3.11)
├── paper/                      # Self-contained LaTeX manuscript, figures, tables, and compiled PDF
│   ├── report.tex              # Main LaTeX source
│   ├── numbers.tex             # Generated numeric macros referenced by report.tex
│   ├── references.tex          # Bibliography
│   ├── report.pdf              # Compiled PDF
│   ├── tables/                 # LaTeX table fragments
│   └── figures/                # Paper figures (PDF/PNG)
├── scripts/                    # All experiment implementation and runner code
│   ├── README.md
│   ├── phase_a_c/              # Phase A (RSM & blocking) and Phase C (extended/ confirmatory suite)
│   │   ├── extended/           # Phase C engine, oracles, 2x2 GP ablation, calibration, diagnostics
│   │   ├── runners/            # CLI runners and campaign supervisors
│   │   └── src/                # Dataset registry
│   └── phase_b/                # Phase B (sequential CCD + XAI on IMDb)
│       ├── run_phase_b.py
│       ├── protocol_extensions.py
│       └── xgb_doe_xai/
├── results/                    # Published experimental results categorized by phase
│   ├── README.md
│   ├── phase_a/                # Raw California Housing observations + SHA-256 manifest
│   ├── phase_b/                # Lossless phase_b.zip archive + readable summaries + manifest
│   └── phase_c/                # Unpacked Phase C JSON outputs + SHA-256 manifest
└── tests/                      # Unit and integration test suites
    ├── phase_a_c/              # Phase A & Phase C tests (158 tests)
    └── phase_b/                # Phase B protocol tests
```

## Setup

```bash
git clone https://github.com/ChristosHussein/xgboost-doe-rsm.git
cd xgboost-doe-rsm
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running Tests and Smoke Checks

```bash
# Run full unit test suite with pytest
python -m pytest

# Or via unittest directly
PYTHONPATH=scripts/phase_a_c python -m unittest discover -s tests/phase_a_c -t . -p "test_*.py"
PYTHONPATH=scripts/phase_b python -m unittest discover -s tests/phase_b -t . -p "test_protocol_extensions.py"

# Fast end-to-end smoke checks across Phases A, B, and C
python run_experiment.py --smoke
python scripts/phase_a_c/runners/run_extended_regression_study.py --mode smoke --stage all --n-splits 2 --n-seeds 2 --budget 60 --methods Planned_CCD Sequential_CCD_GP Maximin_LHS --time-fractions --cache results/extended_ci_cache --output-dir results/extended_ci_smoke
```

## Reproducing Experiments

- **Phase A (California Housing):**
  ```bash
  python run_experiment.py --phase a --mode smoke
  python run_experiment.py --phase a --mode full
  ```
- **Phase B (IMDb Sentiment):** The raw IMDb dataset (`imdb.csv`, 62 MB) is excluded from Git and downloaded automatically during the `prepare` stage:
  ```bash
  python scripts/phase_b/run_phase_b.py --stage prepare --data-dir scripts/phase_b/data
  python scripts/phase_b/run_phase_b.py --stage all --dataset full_imdb --data-dir scripts/phase_b/data --output-dir results/run_phase_b --device cpu
  ```
- **Phase C (Analytical Oracles, GP Ablation, Calibration, and Sealed Tabular Campaign):**
  ```bash
  # Analytical oracle confirmation suite
  python scripts/phase_a_c/extended/extension_oracles.py --group confirmation --gp-variant stabilized --output-dir output/oracle_new

  # 2x2 factorial GP stabilization ablation (500 trajectories)
  python scripts/phase_a_c/extended/extension_gp_ablation.py --mode full --workers 8 --output output/gp_ablation_new.json

  # 5,000-trial statistical calibration stress suite
  python scripts/phase_a_c/extended/extension_calibration_validation.py --trials 5000 --output output/calibration_new.json

  # Archived post-hoc campaign diagnostics
  python scripts/phase_a_c/extended/extension_posthoc_diagnostics.py --output output/posthoc_new.json
  ```

See [scripts/README.md](scripts/README.md) for the complete script inventory and [results/README.md](results/README.md) for a guide to every published observation file across Phases A, B, and C.

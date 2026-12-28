# Phase B: Explainable Sequential Design for Sentiment Classification

IMDb documents are represented with fold-local TF-IDF features and classified with XGBoost. Static CCD, sequential CCD, and MO-TPE run on shared development folds under equal model-fit budgets to optimize classification loss and single-row CPU prediction latency, paired with ANOVA vs. surrogate SHAP comparisons and local word-perturbation analysis.

## Layout

- `run_phase_b.py` — main CLI supporting stages `prepare`, `calibrate`, `run`, `words`, `generate-findings`, `smoke`, and `all`.
- `protocol_extensions.py` — capacity-matched thresholds, frozen panel evaluation, and consistent TF-IDF word perturbations.
- `xgb_doe_xai/` — core data partitioning, CCD design, surrogate modeling, SHAP/ANOVA attribution, and latency profiling library.

## Running Phase B

The raw IMDb dataset (`imdb.csv`, 62 MB) is not committed to Git and is fetched automatically during `--stage prepare` from pinned public sources.

From the repository root:

```bash
# Fast synthetic smoke test (no download required)
python scripts/phase_b/run_phase_b.py --stage smoke --device cpu --threshold-mode capacity_matched --latency-panel-size 32 --consistent-tfidf-perturbations --output-dir results/protocol_smoke --findings-dir results/protocol_smoke/findings
python scripts/phase_b/run_phase_b.py --check results/protocol_smoke/smoke_study

# Download and prepare IMDb / Yelp datasets locally into scripts/phase_b/data/
python scripts/phase_b/run_phase_b.py --stage prepare --data-dir scripts/phase_b/data

# Full study into a fresh output directory (use --device cuda or --device cpu)
python scripts/phase_b/run_phase_b.py --stage all --dataset full_imdb --data-dir scripts/phase_b/data --output-dir results/run_phase_b --device cpu
```

Published Phase B observations and summaries are stored under `../../results/phase_b/`. Protocol tests are in `../../tests/phase_b/test_protocol_extensions.py`.

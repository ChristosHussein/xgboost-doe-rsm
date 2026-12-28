# Experiment Scripts

All source code required to execute and reproduce Phases A, B, and C lives under `scripts/`, with a top-level convenience runner in `../run_experiment.py`.

---

## `phase_a_c/` — Phase A (California Housing RSM) & Phase C (Confirmatory Study)

See also [`phase_a_c/README.md`](phase_a_c/README.md).

### Core Phase A Modules

- `config.yaml` — Experiment configuration, factor bounds, and protocol constants for Phase A.
- `pipeline.py` — Blocked Central Composite Design (CCD) and experimental design pipeline for XGBoost HPO.
- `analysis.py` — Statistical analysis, ANOVA, and quadratic response surface decomposition.
- `latency.py` — Shared, auditable single-row inference-latency measurement harness.
- `final_evaluation.py` — Guarded external-holdout evaluation for frozen configurations only.
- `scientific_stats.py` — Pure statistical helpers for reproducible scientific comparisons.
- `desirability_provenance.py` — Deterministic provenance helpers for Derringer–Suich desirability selections.

### `phase_a_c/src/` — Dataset Registry

- `datasets_registry.py` — Explicit tabular dataset identities and SHA-256 hash-verified local caches.

### `phase_a_c/extended/` — Phase C Confirmatory Engine

- `extension_main.py` — Full 10-stage crossed main-campaign engine for the primary confirmatory study.
- `extension_main_search.py` — Tier-1 development stages (fixed-fit search, equal-wall-clock search, response panels, untuned baselines).
- `extension_main_eval.py` — Tier-2/3 assessment, model refit, timing sessions, readiness checks, and final analysis stages.
- `extension_downstream.py` — Downstream evaluation and aggregation building blocks for the main campaign.
- `extension_stats.py` — Crossed-design paired inference (Holm-adjusted ANOVA + paired bootstrap) and calibration helpers.
- `extension_oracles.py` — Controlled analytical oracle mechanism suite (smooth and threshold response structures across 4 noise regimes).
- `extension_oracle_report.py` — Read-only comparison and paper-binding report generator for the analytical oracle suite.
- `extension_gp_ablation.py` — Controlled 2×2 factorial GP stabilization ablation on an independently seeded synthetic oracle suite (500 trajectories).
- `extension_calibration_validation.py` — 5,000-trial Monte Carlo calibration stress suite for crossed + bootstrap confirmatory inference.
- `extension_posthoc_diagnostics.py` — Deterministic post-hoc diagnostics on frozen Phase C campaign and oracle evidence.
- `extension_search.py` — Development-only crossed pilot collection.
- `extension_planning.py` — Reconstructs development-only crossed pilot contrasts and measured costs.
- `extension_allocation.py` — Read-only combined pilot cost, crossed variance, and precision planner.
- `followup_diagnostics.py` — Read-only reconstruction of paired saved-development search diagnostics.
- `analysis.py` — Reconstructs analyses from frozen extended-regression observations.
- `models.py` — Development-only regression search and optimizer building blocks.
- `responses.py` — Post-freeze unseen hyperparameter response-surface checks, separate from final test data.
- `explanations.py` — Known-structure controls and matched surrogate attribution targets (ANOVA vs. SHAP).
- `holdout.py` — Development-only data access and one-way, campaign-bound final holdout release.
- `fresh_data.py` — One-time UCI source reservation and development-only search-pool access.
- `tasks.py` — Explicit prospective task definitions; raw acquisition is preparation-only.
- `timing.py` — Batch timing of frozen models in separated, CPU-pinned measurement sessions.
- `budget.py` — Persistent supervisor-owned active-time accounting.
- `session.py` — Bounded execution sessions, independent of scientific search budgets.
- `campaign_freeze.py` — Shared source-freezing and environment-provenance helpers for campaign runners.
- `readiness.py` — Fail-closed verification gates before any real final labels are deserialized.
- `final.py` — Global selection freeze enforcement preceding every campaign's test evaluation.
- `seed_design.py` — Stable crossed seed streams for paired method comparisons.
- `statistics.py` — Prospective split-cluster statistical analyses (treating splits, not search seeds, as independent units).
- `common.py` — Shared evidence, hashing, and seed primitives.
- `planning.py` — Development-only assessment and conditional repeat/cost planning.

### `phase_a_c/runners/` — CLI Entrypoints & Supervisors

- `run_benchmarks.py` — Runs the Phase A revision-v2 benchmark and gated final evaluation.
- `run_confirmation.py` — Gated final evaluation for already-frozen Phase A configuration selections.
- `reproduce_all.py` — Reproduces the guarded Phase A revision-v2 workflow without touching v1 artifacts.
- `measure_latency.py` — Controlled latency benchmarking across Phase A configurations.
- `fit_latency_models.py` — Fits descriptive latency models within an explicitly identified protocol.
- `run_extended_regression_study.py` — Prospective regression campaign CLI (preparation, calibration, and search).
- `run_research_programme.py` — Prepares and calibrates approved public-data studies without touching housing evidence.
- `run_followup_campaign.py` — Durable local supervisor for the development-to-main campaign.
- `run_research_extension.py` — Prepares, runs, plans, and verifies the development-only research extension pilot.
- `supervise_research_extension.py` — Supervises the 4-stage extension pilot with durable active-time accounting.
- `run_research_extension_main.py` — Stage worker for the 10-stage crossed research extension main engine.
- `supervise_research_extension_main.py` — Supervises the 10-stage main research extension with pause/resume and active-time ledger.
- `profile_extended_models.py` — Isolated CPU process for a single prospective timing session (no final-data API).
- `probe_extended_regression_cost.py` — Bounded development-only full-input runtime scaling probes.

---

## `phase_b/` — Phase B (IMDb Sentiment Classification & XAI)

See also [`phase_b/README.md`](phase_b/README.md).

- `run_phase_b.py` — Main CLI orchestrator supporting `prepare`, `calibrate`, `run`, `words`, `generate-findings`, `smoke`, and `all`.
- `protocol_extensions.py` — Opt-in replication protocols (capacity-matched threshold calibration, panel final evaluation, and consistent TF-IDF word perturbations).

### `phase_b/xgb_doe_xai/` — Core Package

- `config.py` — Hyperparameter domain, coding transformations, and benchmark constraints.
- `data.py` — Data ingestion, TF-IDF representations, and strictly isolated train/validation/test partitions.
- `features.py` — Canonical sparse matrix storage at XGBoost boundaries without altering feature values.
- `design.py` — Experimental design matrix generation (FCCD) and adaptive infill augmentation.
- `surrogates.py` — Parametric 2nd-order RSM and non-parametric surrogate models.
- `benchmarks.py` — XGBoost training harness, Derringer–Suich desirability, and matched MO-TPE benchmarking.
- `execution.py` — Explicit real-data input handling and shared development/final classification execution.
- `study.py` — Runs the matched static DOE, sequential DOE, and MO-TPE study replicates.
- `profiler.py` — Unified warmed inference-latency profiling harness.
- `xai.py` — Methodological framework bridging 2nd-order ANOVA and SHAP interaction attributions.
- `local_explanations.py` — Local RSM and exact SHAP explanations for word-feature perturbations.
- `word_study.py` — Replayable local word-perturbation explanations on development documents.
- `final_evaluation.py` — Explicit final-evaluation gate with hash verification.
- `research_analysis.py` — Predeclared descriptive uncertainty and shared-target efficiency summaries.
- `reporting.py` — Formats ANOVA tables, SHAP comparisons, and benchmark summaries.
- `study_reporting.py` — Reconstructs study summaries and verifies the per-run artifact registry.

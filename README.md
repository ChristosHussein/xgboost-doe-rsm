# Explainable experimental design for XGBoost

Can designed experiments select useful XGBoost configurations, explain hyperparameter effects, and guide further evaluations efficiently?

- **Phase A:** California Housing regression — blocked CCD, response surfaces, lack-of-fit diagnostics, confirmation bias, and repeated optimizer benchmark.
- **Phase B:** IMDb sentiment classification — static and sequential CCD versus MO-TPE, ANOVA–SHAP comparison, reserved configuration confirmation, local word-response study, and post-hoc sensitivity analyses.
- **Phase C (Research Extension):** Known-oracle mechanism suite (1,500 synthetic trajectories isolating GP length-scale collapse and adaptive regret gains) plus a four-dataset, three-tier sealed confirmatory campaign (`abalone`, `bike_sharing`, `magic_gamma_telescope`, `qsar_biodegradation`; 2,880 fixed-fit searches up to 112 five-fold evaluations, 640 equal-wall-clock searches, 16 post-freeze unseen response panels, untuned baselines, 3-session CPU timing, and Holm-adjusted crossed ANOVA + paired final-sample bootstrap inference).

The complete paper is [report/report.pdf](report/report.pdf), with source in [report/report.tex](report/report.tex).

## Final Consensus

Stabilized `Sequential_CCD_GP` is mechanistically sound and dominates `Planned_CCD` on smooth known-oracle surfaces (`0.0700` vs. `0.3590` regret; `91/100` paired confirmation wins; `2.07×` better global RMSE than quadratic OLS after eliminating `25.0% -> 0.4%` GP length-scale collapse). On real sealed tabular benchmarks, gains are modest and regime-dependent: statistically significant on `abalone` (`−0.015184` RMSE, `p_Holm = 0.0002`, inside the `0.022667` practical margin), practically equivalent on `magic_gamma_telescope` (`−0.000748`, `p_TOST = 5.05e-16`), search-variance-limited on `bike_sharing` (`−0.4474`), and finite-sample-limited on `qsar_biodegradation` (`+0.006929`, where logistic regression at `0.12813` outperforms all tuned XGBoost arms). Across all four real datasets, space-filling `Planned_CCD` delivers lower global surrogate RMSE and better interval coverage than adaptive sampling.

## Structure

- `phase_a_rsm_blocking/`: housing methods/results, `extended/` Phase C confirmatory engine and oracle suite, `scripts/` runners and Windows PowerShell supervisors, and `tests/` unit/integration suite.
- `phase_b_sequential_xai/`: sentiment methods and prepared IMDb dataset.
- `results/phase_b/` & `results/phase_b_calibration/`: restored from `evidence/phase_b.zip`.
- `output/research_extension*/`: restored from `evidence/research_extension.zip`.
- `findings/phase_a/` and `findings/phase_b/`: historical figures and tables.
- `report/`: unified paper (`report.tex`, `report.pdf`) and result-driven build/verification pipeline (`build_evidence.py`, `extension_evidence.py`, `verify_evidence.py`, `verify_report.py`, `restore_evidence.py`).
- `evidence/`: lossless published observation archives (`phase_a_sources.zip`, `phase_b.zip`, `research_extension.zip`) and SHA-256 manifests.

## Verify Published Results Without Retraining

```powershell
git clone https://github.com/ChristosHussein/xgboost-doe-rsm.git
cd xgboost-doe-rsm
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python report/restore_evidence.py
python report/verify_report.py --check --self-test
python report/build_evidence.py --check
```

`restore_evidence.py` verifies archive and per-file SHA-256 checksums, restores all Phase B and Phase C observations into their ignored directories, and refuses to overwrite conflicting local files. `verify_report.py --check --self-test` checks zero unbound numeric literals, 760 bound claim occurrences, independent reconstruction of 424 metrics from raw records, and 10 negative mutation tests.

## Run Tests and Replications

```powershell
# Full Phase A/C unit and integration suite (151 tests)
python -m unittest discover -s phase_a_rsm_blocking/tests -t phase_a_rsm_blocking -p "test_*.py"

# Phase B protocol and report post-hoc tests
python -m unittest discover -s phase_b_sequential_xai -p test_protocol_extensions.py
python -m unittest discover -s report -p test_posthoc_analysis.py

# Smoke verification
python run_experiment.py --smoke
```

Phase A full CPU replication:

```powershell
python run_experiment.py --phase a --mode full
```

Phase B CUDA (or `--device cpu`) replication in a fresh output directory:

```powershell
python phase_b_sequential_xai/run_phase_b.py --stage all --dataset full_imdb --data-dir phase_b_sequential_xai/data --calibration-dir results/imdb_new/calibration --output-dir results/imdb_new --findings-dir findings/imdb_new --device cuda
```

Phase C known-oracle confirmation suite:

```powershell
python phase_a_rsm_blocking/extended/extension_oracles.py --group confirmation --gp-variant stabilized --output-dir output/oracle_new
```

To regenerate the paper from saved observations, run `python report/build_evidence.py`, then compile `report/report.tex` twice with `pdflatex` from `report/`.

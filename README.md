# Planned Versus Adaptive Experimental Designs for XGBoost

Under what conditions do planned and adaptive experimental designs provide complementary advantages for hyperparameter optimization, global response modeling, and reliable statistical explanation?

- **Phase C (Primary Confirmatory Study):** Controlled analytical oracle suites (1,500 synthetic trajectories plus an independently seeded 500-trajectory 2×2 factorial GP stabilization ablation with bound-independent length-scale diagnostics) and a four-dataset, three-tier sealed tabular campaign (`abalone`, `bike_sharing`, `magic_gamma_telescope`, `qsar_biodegradation`; 2,880 fixed-fit searches up to 112 complete 5-fold evaluations, 640 equal-wall-clock searches, 16 post-freeze unseen response panels, untuned baselines, 3-session pinned CPU latency microbenchmarks, Holm-adjusted crossed ANOVA + model-conditional paired bootstrap inference, and a 5,000-trial post-release statistical calibration stress suite).
- **Phase A (Historical Motivation — Appendix B):** California Housing regression — blocked CCD, quadratic response surfaces, lack-of-fit diagnostics, confirmation bias, and repeated optimizer benchmark.
- **Phase B (Historical Motivation — Appendix C):** IMDb sentiment classification — static and sequential CCD versus MO-TPE, ANOVA–SHAP diagnostics, reserved confirmation, local word-perturbation study, and post-hoc sensitivity checks.

The complete restructured paper is [report/report.pdf](report/report.pdf), with LaTeX source in [report/report.tex](report/report.tex).

## Main Findings

1. **GP Stabilization Mechanism (2×2 Factorial Ablation, 100 Fresh Instances):** Tightening kernel length-scale and noise bounds alone (`bounds_only`) drives nearly all predictive and attribution gains (global latent RMSE `0.3729 → 0.0612`, local RMSE `0.4656 → 0.0304`, SHAP RMSE `0.1451 → 0.0248`), whereas optimizer restarts alone (`restarts_only`) leave `33.0%` bound-independent micro-length-scale collapse (`< 0.05`), trigger `5` catastrophic Sobol variance-denominator explosions, and triple proposal time (`13.28 s → 42.75 s`) without improving accuracy once tightened bounds are active.
2. **Smooth vs. Discontinuous Oracles:** Stabilized `Sequential_CCD_GP` beats `Planned_CCD` across all four smooth analytical structures (`80/80` paired confirmation wins; `0.0700` vs. `0.3590` overall regret), while narrowing sharply on a discontinuous threshold surface (`11/20` wins).
3. **Sealed Four-Dataset Tabular Results:** Real-data optimization gains are modest and regime-dependent: statistically significant on `abalone` (`−0.015184` RMSE, `p_Holm = 0.0002`, inside the `0.022667` practical margin, though multiplicity-adjusted TOST `p_TOST = 0.0675` does not establish formal equivalence), practically equivalent on `magic_gamma_telescope` (`−0.000748`, `p_TOST = 5.05e-16`), search-variance-limited on `bike_sharing` (`−0.4474`), and finite-sample-limited on `qsar_biodegradation` (`+0.006929`, where logistic regression at `0.12813` beats all tuned XGBoost arms and both adaptive GP arms show a selection-overfitting pattern across budgets).
4. **Optimization vs. Global Response-Modeling Trade-Off & Efficiency:** Across all four real datasets, space-filling `Planned_CCD` achieves lower global surrogate RMSE and better 95% coverage than adaptive sampling (driven by lower coded-space fill distance, `ρ_fill = +0.448` to `+0.741`), while stabilized GP beats quadratic OLS on three of four datasets (`abalone`, `bike_sharing`, `magic_gamma_telescope`). Equal-wall-clock GP proposal overhead stays at `2.16%–4.97%` (throughput swings are driven by tree-depth fit cost), and separated single-row CPU inference latencies differ by `+0.38%` to `+2.22%` with all four 95% CIs straddling zero.

## Structure

- `phase_a_rsm_blocking/`: historical housing methods/results, `extended/` Phase C confirmatory engine, analytical oracles, 2×2 GP ablation (`extension_gp_ablation.py`), 5,000-trial calibration (`extension_calibration_validation.py`), archived diagnostics (`extension_posthoc_diagnostics.py`), `scripts/`, and `tests/`.
- `phase_b_sequential_xai/`: sentiment methods and prepared IMDb dataset.
- `results/phase_b/` & `results/phase_b_calibration/`: restored from `evidence/phase_b.zip`.
- `output/research_extension*/`: restored from `evidence/research_extension.zip`.
- `findings/phase_a/` and `findings/phase_b/`: historical figures and tables.
- `report/`: restructured paper (`report.tex`, `report.pdf`) and result-driven build/verification pipeline (`build_evidence.py`, `extension_evidence.py`, `verify_evidence.py`, `verify_report.py`, `restore_evidence.py`).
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

`restore_evidence.py` verifies archive and per-file SHA-256 checksums, restores all Phase B and Phase C observations (135 files across both archives), and refuses to overwrite conflicting local files. `verify_report.py --check --self-test` verifies zero unbound numeric literals, 1,372 bound claim occurrences, independent reconstruction of 827 metrics from raw records (plus 366 source-traced metrics), and 12 negative mutation tests.

## Run Tests and Replications

```powershell
# Full Phase A/C unit and integration suite (157 tests)
python -m unittest discover -s phase_a_rsm_blocking/tests -t phase_a_rsm_blocking -p "test_*.py"

# Phase B protocol and report post-hoc tests
python -m unittest discover -s phase_b_sequential_xai -p test_protocol_extensions.py
python -m unittest discover -s report -p test_posthoc_analysis.py

# Smoke verification
python run_experiment.py --smoke

# Phase C standalone synthetic & archived analyses
python phase_a_rsm_blocking/extended/extension_oracles.py --group confirmation --gp-variant stabilized --output-dir output/oracle_new
python phase_a_rsm_blocking/extended/extension_gp_ablation.py --mode full --workers 8 --output output/gp_ablation_new.json
python phase_a_rsm_blocking/extended/extension_calibration_validation.py --trials 5000 --output output/calibration_new.json
python phase_a_rsm_blocking/extended/extension_posthoc_diagnostics.py --output output/posthoc_new.json
```

To regenerate the paper from restored observations, run `python report/build_evidence.py`, then compile `report/report.tex` three times with `pdflatex` from `report/`.

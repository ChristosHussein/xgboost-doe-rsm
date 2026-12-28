# Phase C Results — Primary Confirmatory Study

All `26` unpacked JSON records from the Phase C confirmatory study, with exact SHA-256 digests in [`manifest.json`](manifest.json).

## Contents

- **`oracles/`**: controlled analytical oracle mechanism suites (5 response structures × 4 noise regimes, checkpoints 28/56/112):
  - `dev_legacy/oracle_mechanism_results.json`
  - `dev_stabilized/oracle_mechanism_results.json`
  - `confirmation/oracle_mechanism_results.json`
- **`gp_ablation/gp_ablation_results.json`**: independently seeded 500-trajectory 2×2 factorial GP stabilization ablation with bound-independent length-scale diagnostics.
- **`calibration/expanded_statistical_calibration.json`**: 5,000-trial post-release statistical calibration stress suite.
- **`posthoc_diagnostics/campaign_posthoc_diagnostics.json`**: archived post-hoc campaign diagnostics (equal-wall-clock inference & proposal overhead, QSAR generalization gaps, full quadratic vs. stabilized GP global/local accuracy and coverage, coded-space design geometry, cross-trajectory explanation dispersion, 3-session CPU latency, and oracle structure × noise breakdown).
- **`main_campaign/`**: sealed four-dataset tabular campaign (`abalone`, `bike_sharing`, `magic_gamma_telescope`, `qsar_biodegradation`):
  - `frozen_protocol.json`, `prepare_receipt.json`, `readiness.json`, `active_time_budget.json`
  - `baselines_summary.json`, `main_assessment_results.json`, `response_analysis.json`
  - `timed_freeze.json`, `timing_summary.json`, `inference_calibration.json`
  - `final_results.json`, `final_analysis.json`
- **`dataset_manifests/`**: sealed outer and inner search split SHA-256 manifests for all four tabular datasets (`sealed/<dataset>/manifest.json`, `search/<dataset>/manifest.json`).

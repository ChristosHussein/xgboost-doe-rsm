# Published experimental evidence

`phase_b.zip` is a lossless snapshot of the Phase B sentiment study and its development calibration (`manifest.json`). `research_extension.zip` is a lossless snapshot of the Phase C known-oracle mechanism suites, the independently seeded 2x2 GP stabilization ablation (`gp_ablation_results.json`), the post-release 5,000-trial expanded statistical calibration (`expanded_statistical_calibration.json`), the archived post-hoc campaign diagnostics (`campaign_posthoc_diagnostics.json`), the frozen confirmatory protocol, four-dataset main-campaign observations, response panels, equal-wall-clock timed records, separated CPU timing records, and split-metadata manifests (`research_extension_manifest.json`). Both manifests record archive checksums and per-file SHA-256 checksums, preserving exact bytes.

From the repository root:

```powershell
python report/restore_evidence.py
python report/verify_report.py --check
```

The restoration command verifies checksums, extracts missing observations and refuses to overwrite conflicting local results. It does not train models or modify recorded measurements. The source hashes in the restored measurement contract identify the experimental implementation; the publication manifest identifies the final manuscript and PDF.

Phase A observations remain under `phase_a_rsm_blocking/results/`. The prepared dataset under `phase_b_sequential_xai/data/` and the reference dependency pins accompany the code. Dataset and method references are given in the paper.

`phase_a_sources.zip` preserves the original housing benchmark source files. Their hashes are checked against the recorded benchmark provenance. The verifier accepts documentation-only changes in Python files only when the executable syntax tree is identical; changes to experimental logic fail verification.

Word-classifier replay checks primary probabilities within two float32 rounding units across platforms. It independently refits the saved local surfaces, checks Shapley values against propagated rounding bounds and requires the published RMSE precision to remain unchanged. Original observations and experimental code are preserved; exact saved-result calculations and file checksums use the frozen evidence.

# Phase B Results — IMDb Sentiment Classification

Lossless experimental records for the IMDb sentiment sequential CCD, MO-TPE, ANOVA–SHAP agreement, development calibration, and local word-perturbation study.

## Contents

- **`phase_b.zip`** (~87 MB): lossless snapshot of all `109` raw Phase B and development calibration files (kept compressed because `evaluations.jsonl` is 225.7 MB uncompressed, above GitHub's 100 MB single-file limit).
- **`manifest.json`**: SHA-256 checksum of `phase_b.zip`, all `109` archived files, and all `14` extracted summary files.
- **`summary/`**: directly browsable key summaries extracted byte-for-byte from `phase_b.zip`:
  - `experiment_summary.json`, `imdb_analysis.json`, `imdb_summary.json`, `imdb_report.md`
  - `finalized_selections.json`, `selected.json`, `measurement_contract.json`, `confirmation.json`
  - `calibration_contract.json`, `imdb_calibration.json`, `imdb_config.json`
  - `word_study_contract.json`, `word_study_observations.json`, `study_figures.png`

## Extracting the Full Raw Archive

From the repository root (note: extracted raw files in `results/phase_b/imdb/` and `results/phase_b_calibration/` are gitignored):

```bash
python -c "import zipfile; zipfile.ZipFile('results/phase_b/phase_b.zip').extractall('.')"
```

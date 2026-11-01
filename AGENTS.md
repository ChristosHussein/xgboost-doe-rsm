# Research safeguards

## Prospective final-data isolation

- Search, calibration, engineering/statistical pilots, effect-size planning and protocol changes use development data only. Use `extended_holdout.load_development`; do not load raw complete sources for development once a holdout has been reserved.
- Never inspect or deserialize a real prospective `final.npz`, final labels, final predictions or test metrics before the separate final-release stage passes the frozen-campaign and readiness checks. Checksumming opaque files for integrity and the designated initial preparation/splitting process are permitted; neither permits inspecting test outcomes.
- Fit and save every frozen evaluation model and complete the declared pre-final measurement/verification stages before opening final labels. The final stage performs prediction and reporting, not training or search.
- Preserve the dataset manifest, access policy, persistent final-access registry and access receipts. Never delete, reset, relocate or relabel these to obtain another apparently fresh evaluation. A changed seed, split, output directory, preprocessing variant or campaign name does not restore independent final evidence.
- If a source's final outcomes have been opened, do not revise methods against those outcomes and present a later evaluation on that source as independent confirmation. Obtain genuinely new evaluation data, or explicitly classify further work as retrospective/exploratory.
- Prior California Housing/IMDb evaluation exposure and earlier development use of the regression suite must remain declared. New partitions cannot erase that history. Distinguish replication benchmarks from new-to-this-pipeline final holdouts.
- Synthetic/offline fixtures are allowed for access-control and execution tests. Label their outputs as synthetic; never publish their scores as real benchmark findings.
- After legitimate final release, saved-output reconstruction and report auditing are allowed. They must preserve the collection contract/archive and record analysis-version changes; they must not silently change a frozen protocol or tune a new primary study using test results.

## Evidence and working files

- Preserve historical raw observations and the published report's evidence. Keep source snapshots, environment versions and identities for every new collection. Tests alone do not establish scientific correctness.
- Scientific output distinguishes measured results, derived results, proposed design constants and engineering runtime scenarios. Missing power/runtime evidence is not a passed readiness gate.
- Keep the `specifications/` folder and supervisor correspondence local. Do not stage or push them, raw prospective data, access registries or temporary research outputs.
- Work on `main` as requested by the researcher; do not create extra branches by default. Preserve unrelated uncommitted report changes and archives.

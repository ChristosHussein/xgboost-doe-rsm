# Follow-up implementation tasks

Status: implementation and offline verification completed for the prospective
pipeline; full-input pilots and main execution are staged by the local supervisor.
The exact current stage is in `output/prospective_study/status.json`. Detailed
design rationale is local in `specifications/Follow-up action plan.md`.

## Protocol and positioning
- [ ] Define primary research questions and contrasts; position against SeqUD and BOBAX without unsupported novelty claims.
- [ ] Review practical effect sizes, classification task identities, sealed final-data policy and a bounded pilot budget.

Acceptance: versioned protocol distinguishes approved values, proposals, primary hypotheses and secondary diagnostics.

## Matched design comparison
- [ ] Generalize the runner's fixed budget and implement identical, full-rank initialization for planned/adaptive arms.
- [ ] Add preplanned space-filling augmentation and a standalone maximin LHS baseline.
- [ ] Keep model selection common in primary contrasts; separately account for surrogate-proposed candidate confirmation.
- [ ] Enforce declared latency constraints consistently for every constrained selection policy; make timed planned coverage/replication explicit.
- [ ] Record each arm's logical budget and the actual physical fits/cost of shared observations.

Acceptance: rank/identity/budget fixtures pass; shared starting information is identical; integer projection does not silently destroy coverage. Dependencies: protocol.

## Task adapters and evaluation separation
- [ ] Add audited classification ingestion, fold-local preprocessing and classification metrics.
- [ ] Reserve final holdouts before pilot decisions; maintain development-only splits and a global final-access gate.
- [ ] Fit both quadratic and GP surrogates on every sampling arm's observations.
- [ ] Generate common global/local check panels after selection freeze and prevent their outcomes entering acquisition or fitting.

Acceptance: classification and regression offline smoke paths work; incorrect sources, leakage and panel misuse fail. Dependencies: task protocol and matched design slice.

## Effects and measurement
- [ ] Add analytic/simulation ground-truth checks for matched attribution targets, interactions and misspecification.
- [ ] Add prespecified off-centre replication and location-specific noise summaries.
- [ ] Add representative latency panels and measurements in sessions at separated times.
- [ ] Complete cost, timing-overrun and timed-arm analysis across all declared arms.

Acceptance: raw observations independently reconstruct effects/cost; round/session distinctions and all failed outcomes remain visible. Dependencies: task adapters and response-panel pipeline.

## Pilots and readiness
- [ ] Run a separately budgeted subset engineering pilot after cheap checks pass.
- [ ] Run a development-only full-input statistical pilot and save uncertainty in paired variance estimates.
- [ ] Select split/seed counts and allocation sensitivity using prospective precision/power scenarios and cost.
- [ ] Save a complete revised runtime/storage forecast, source snapshot and measurement contract.
- [ ] Add cheap Linux/Windows CI fixtures and negative provenance/leakage tests; verify interruption/resume.

Acceptance: no final holdout accessed, no unsupported power/runtime promise, all main-run acceptance checks pass. Dependencies: measurement and analysis slices.

## Main campaign and reporting
- [ ] Review the concrete experiment description and resource forecast before launch.
- [ ] Run the frozen main campaign with checkpoints, preserving historical observations.
- [ ] Independently reconstruct primary/secondary comparisons, uncertainty, practical-equivalence outcomes and regional response-prediction checks.
- [ ] Refocus the paper; move local word explanations to an appendix and regenerate the overview from the final protocol.
- [ ] Bind all empirical numbers/plots to verified evidence and render/check the final PDF.

Acceptance: no new findings written before evidence exists; study limitations and unsuccessful results are retained. Dependencies: readiness gate and actual collection.

## Next extension — active implementation checklist

Detailed design and acceptance criteria are in the local
`specifications/Research extension implementation.md`. Historical items above
are preserved and must not be used to infer the new extension's readiness.

- [x] Draft a staged design under the researcher-approved runtime ceiling, with independent evaluation and explicit primary/secondary scope.
- [x] Implement the read-only development diagnostic with negative evidence tests; lead-review and independently compare saved-output reconstruction.
- [x] Add explicit operator pause/status/resume controls and verify synthetic forced-termination recovery without changing historical workers.
- [x] Add a persistent overall recorded-active-time budget, safe exhaustion stop and explicit uncertainty for unclean interruption tails; verify with offline fixtures.
- [x] Implement and verify the crossed seed/case-identity foundation; integration into collection and downstream stages remains pending.
- [x] Integrate crossed seeds, shared initialization, nested planned points, calibration and internal assessment into a resumable development pilot.
- [x] Prepare the new sources with separate sealed main-assessment/final pools; verify guarded search-only loading and preserve the exposure registry.
- [x] Verify the complete synthetic CPU/CUDA pilot workflows, graceful pause and forced-termination resume; provide a frozen CUDA worker and launch controls at PREPARED.
- [x] Complete and reconstruct the original crossed development pilot; retain MAIN_NOT_READY pending the subsequent gates.
- [x] Add and test a separately frozen longer-search runtime probe with shared cumulative-budget ownership and profile-aware pause/resume controls.
- [x] Reconstruct completed runtime-probe and crossed-pilot costs, crossed variance components, finite-sample bootstrap precision floors, and candidate primary allocations in `extended_extension_allocation.py` (`output/research_extension/combined_pilot_allocation_analysis.json`, status `MAIN_NOT_READY`).
- [x] Implement full-rank mixed-integer `initial_lhs`, strictly nested `nested_space_filling_step`, and same-candidate-pool `random_pool_proposal` control in `extended_models.py` with bit-for-bit preservation tests.
- [x] Implement the extended known-oracle mechanism suite (`extended_extension_oracles.py`) with `interior_shifted` vs. boundary optima, 4 noise regimes, matched CCD/LHS/random-pool arms, nested checkpoints `[28, 56, 112]`, and disjoint development/confirmation instance groups.
- [x] Implement resumable per-arm equal-wall-clock timed search (`attempt_ledger.jsonl` + overrun exclusion), post-freeze crossed response-panel checks, and untuned reference baselines in `extended_extension_downstream.py` with offline pause/resume tests.
- [x] Audit, prepare, and seal larger untouched UCI binary classification task `magic_gamma_telescope` (UCI ID 159, `n_final=3,811`, `main_assessment=3,040`, `search=12,169`; `source_exposure_audit_addendum_magic.json`) while retaining `qsar_biodegradation` as a documented small-sample classification contrast.
- [x] Implement and verify the full 10-stage crossed main-campaign engine (`extended_extension_main.py`, `extended_extension_stats.py`, `run_research_extension_main.py`, `supervise_research_extension_main.py`, `Research extension main.ps1`) with strict 3-tier data separation, Holm-corrected crossed + paired-bootstrap inference, calibration check, and end-to-end offline/tamper/early-release tests (`147/147` tests passing).
- [x] Add principled GP kernel stabilization (`gp_variant='stabilized'`) motivated by the development oracle length-scale collapse finding, keeping `gp_variant='legacy'` default for full backward compatibility, and document all provenance/hashes in `specifications/Extension allocation, GP stabilization, and source expansion.md`.
- [x] Complete Experiment B development comparison (`legacy` vs. `stabilized` GP: `25.0% -> 0.0%` collapse, `5.95×` global RMSE & `12.01×` local RMSE improvement), freeze `gp_variant='stabilized'`, and confirm out-of-sample on the disjoint held-out `confirmation` suite (`oracle_mechanisms_full_report.json`: `0.0700` regret, `91/100` wins vs `Planned_CCD`, `0.4%` collapse).
- [x] Complete development-only `magic_gamma_telescope` crossed pilot + 112-checkpoint runtime probe (`PILOT_VERIFIED`: `300` trees, final 95% half-width `0.00213 < 0.00500`) and all-4-dataset downstream stage-cost probe (`PROBE_COMPLETE`, `0` stabilized GP warnings) on an idle RTX 5080 sharing `active_time_budget.json`.
- [x] Generate unified 4-dataset allocation (`unified_4dataset_allocation_analysis.json`) and complete 10-stage runtime forecast (`frozen_main_runtime_forecast.json`: `118.01 h` nominal / `236.03 h` 2× stress within `336 h` ceiling), freeze main protocol + worker snapshot (`output/research_extension_main/`), document everything in `specifications/Frozen main protocol and runtime forecast.md`, and launch main collection (`--through readiness`).
- [x] Complete active main campaign through `READY_FOR_FINAL_RELEASE`, review readiness report, release outer final holdouts (`--through final_and_analyze`), independently reconstruct tables/figures, and update the manuscript (`report/report.tex` -> `report/report.pdf`) with verified bound evidence (`paper-2026-12-r5`, `760` bound occurrences, `424` independently reconstructed metrics, `10` negative mutation tests passing).
- [x] Execute `paper-2026-12-r6` major revision: restructure manuscript around Phase C (moving detailed Phase A/B tables, diagnostics, and local word study to Appendices B and C), complete 500-trajectory independently seeded 2×2 GP stabilization factorial ablation with bound-independent length-scale diagnostics, complete 5,000-trial post-release statistical calibration stress suite, extract archived post-hoc campaign diagnostics (equal-wall-clock paired CIs/overhead, QSAR generalization gaps, full Quad vs. GP global/local + widths, coded-space design geometry, paired 3-session CPU latency, Experiment B structure×noise breakdown), add full mathematical specifications and 16 verified references, package 26-file lossless `evidence/research_extension.zip`, and verify (`1,372` bound occurrences, `827` independently reconstructed metrics, `12` negative mutation tests).

Each unchecked item is pending, not silently included in the first diagnostic
implementation. Every code slice requires focused tests and lead review.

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

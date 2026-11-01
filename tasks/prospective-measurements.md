# Prospective measurement map

This is a design/capture specification, not an empirical results summary. The
historical report and its observations remain a separate study. Each running
campaign freezes this map's executable definitions in measurement_contract.json
and keeps its collection code in source_snapshot.zip.

| Metric identity | Authoritative observation | Derivation and interpretation |
| --- | --- | --- |
| selection.loss.validation | method/evaluation_*.json: val_loss, fold_results | Mean five-fold RMSE or macro-F1 loss; development only. |
| selection.loss.final | final/model-key/outcome.json: labels, predictions, probabilities | Independently reconstructed RMSE, macro F1 and log loss; frozen policy selections only. |
| design.response.global/local | response_checks/task/split/seed/region_point_repeat.json | Common post-freeze coordinate targets; evaluate both quadratic and GP fitted to the same arm's observations. Mean of two model-seed replications. |
| response.prediction.error | response_checks/.../summary.json | RMSE against the common target means, separated by task, sampling arm, surrogate and region. |
| response.interval.coverage | same summary: predictions, standard_deviations, interval_critical_value | Fraction of target means in working 95% intervals; empirical adequacy, not assumed calibrated coverage. |
| latency.session | timing/session_*/measurement_*.json: raw_us, timestamps, panel/model hashes | Median of 500 warmed single-input CPU timings; three separately started batch processes separated by at least 600 seconds. No pooling calls as independent sessions. |
| cost.search.logical/physical | evaluation records and shared_design/ | Logical folds charged to every arm; actual uncached fits assigned once to their physical ledger. |
| cost.time | evaluation timestamps, selection.json, execution_sessions/ | Completed-step convergence and actual search/proposal/confirmation time. Session overhead and aborted partial evaluations remain distinct. |
| effects.shap | response summary: explanations | Exact four-factor interventional coalition values on a common empirical background, matched across surrogate families. |
| effects.functional_anova | same explanations: functional_anova | Total/first effects of the fitted mean under the declared independent input law; distinct from SHAP and partial ANOVA sums of squares. |
| controls.oracle.error | simulation_controls/.../evaluation_*.json and summary.json | Known noise-free function, analytic Shapley/interaction values and analytic total effects; preserve failed recovery cases. |
| planning.paired.variance | development_assessment/model-key/outcome.json | Internal development assessment predictions, never final holdout. Variance of paired arm differences, not variance of marginal scores. |

Analysis unit: average paired search/model seeds within each development
partition. Folds, repeated calls and overlapping partitions are not independent
datasets. Split-cluster tests/intervals are conditional working analyses;
dataset-level summaries retain the distinction between new and replication tasks.

Primary family: planned versus adaptive accuracy selection, fixed-fit and 100%
time budgets, on Airfoil, Spambase and Bank. Apply Holm separately to difference
tests and each equivalence-margin family. All other contrasts are secondary.
Use 1% of a frozen development default RMSE as the primary regression margin
(0.5% secondary), and 0.005 absolute macro F1 for classification. Latency 5% and
response prediction error 10% are secondary practical references. No test-derived
margin and no claim that nonsignificance proves equivalence.

Pilot planning assumes Gaussian random effects on paired differences, stresses
variance twofold and considers six/eight/ten/twelve partitions with three/five
seeds. Choose the smallest allocation meeting conditional detection-power and
precision goals; if none meets them within the finite allocation ceiling, use
the ceiling and declare unmet goals. Zero estimated variation is uninformative.
The pilot and final sources are never conflated. Resource scenarios must cite
actual full-input pilot costs and label extrapolation/overhead assumptions.

Final release requires complete frozen selections, development-only refits,
independently checked response targets and timing, known-structure controls,
source/data integrity and the persistent one-campaign source-access gate. The
final stage predicts with saved models and performs no training or search.

Future tables/figures/prose must bind each displayed value to the relevant metric
identity, task, arm, split/seed, policy, region, units and evidence hash. This map
does not authorize publication of unchecked numbers or automatically certify the
current paper for the prospective study.

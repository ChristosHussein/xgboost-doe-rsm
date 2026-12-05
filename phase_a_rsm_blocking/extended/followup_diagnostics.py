"""Read-only reconstruction of paired saved-development search diagnostics."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

METHODS = ("Planned_CCD", "Sequential_CCD_GP")
TOLERANCE = 1e-12


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _read(path, source_hashes):
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read valid JSON evidence: {path}") from exc
    source_hashes[path.relative_to(source_hashes.root).as_posix()] = hashlib.sha256(raw).hexdigest()
    return value


def _finite(value, label, *, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    if nonnegative and value < 0:
        raise ValueError(f"{label} must be nonnegative")
    return float(value)


def _verified_run(directory, expected_run_key, expected_contract_sha256, source_hashes):
    identity = _read(directory / "identity.json", source_hashes)
    if identity != {"contract_sha256": expected_contract_sha256, "run_key": expected_run_key}:
        raise ValueError(f"Run identity differs: {directory}")
    records = {}
    for path in sorted(directory.glob("*.json")):
        if path.name == "identity.json":
            continue
        record = _read(path, source_hashes)
        if record.get("identity") != identity or record.get("payload_sha256") != _digest(record.get("payload")):
            raise ValueError(f"Run record identity or payload checksum differs: {path}")
        records[path.stem] = record["payload"]
    return records


def analyze(study):
    study = Path(study).resolve()
    if not study.is_dir():
        raise ValueError(f"Study directory does not exist: {study}")
    source_hashes = _SourceHashes(study)
    measurement = _read(study / "measurement_contract.json", source_hashes)
    analysis = _read(study / "analysis.json", source_hashes)
    protocol = measurement.get("protocol") if isinstance(measurement, dict) else None
    if not isinstance(protocol, dict) or protocol.get("version") != "prospective-study-v4":
        raise ValueError("Unsupported measurement contract")
    if not isinstance(analysis, dict):
        raise ValueError("Invalid analysis document")
    if not set(METHODS).issubset(protocol.get("methods", [])):
        raise ValueError("Both fixed Planned_CCD and Sequential_CCD_GP arms are required")
    datasets = protocol.get("datasets")
    if isinstance(datasets, dict):
        datasets = list(datasets)
    splits, seeds = protocol.get("splits"), protocol.get("seeds")
    initial = protocol.get("initial_evaluations")
    coordinates = protocol.get("configuration_evaluations")
    folds, budget = protocol.get("folds"), protocol.get("search_fit_budget")
    if (not isinstance(datasets, list) or not datasets
            or any(not isinstance(x, str) or not x or x in {".", ".."} or "/" in x or "\\" in x or ":" in x for x in datasets)
            or len(set(datasets)) != len(datasets)
            or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in (splits, seeds, initial, coordinates, folds, budget))
            or initial > coordinates or coordinates * folds != budget):
        raise ValueError("Invalid fixed-search count contract")
    diagnostic = analysis.get("development_diagnostics")
    if not isinstance(diagnostic, dict) or not isinstance(diagnostic.get("cases"), list):
        raise ValueError("Missing analysis development_diagnostics cases")
    cases = {}
    for case in diagnostic["cases"]:
        if not isinstance(case, dict):
            raise ValueError("Invalid analysis development case")
        key = (case.get("dataset"), case.get("split_id"), case.get("seed_id"), case.get("method"))
        if key in cases:
            raise ValueError(f"Duplicate analysis case: {key}")
        cases[key] = case
    searches = []
    for dataset in datasets:
        for split in range(splits):
            calibration_dir = study / dataset / f"split_{split:02d}" / "calibration"
            calibration = _verified_run(calibration_dir, [dataset, split, "calibration"], _digest(protocol), source_hashes)
            if "summary" not in calibration:
                raise ValueError(f"Missing calibration summary: {calibration_dir}")
            for seed in range(seeds):
                pair = {}
                for method in METHODS:
                    key = (dataset, split, seed, method)
                    if key not in cases:
                        raise ValueError(f"Missing analysis development case: {key}")
                    case = cases[key]
                    contract_sha = _digest({"protocol": protocol, "calibration": calibration["summary"]})
                    directory = study / dataset / f"split_{split:02d}" / f"seed_{seed:02d}" / method
                    records = _verified_run(directory, [dataset, split, seed, method], contract_sha, source_hashes)
                    selection = records.get("selection")
                    if not isinstance(selection, dict) or selection.get("selection_frozen") is not True:
                        raise ValueError(f"Missing frozen selection record: {directory}")
                    names = sorted(name for name in records if name.startswith("evaluation_"))
                    expected_names = [f"evaluation_{i:06d}" for i in range(coordinates)]
                    if names != expected_names:
                        raise ValueError(f"Evaluation count or order differs: {directory}")
                    rows = [records[name] for name in names]
                    values = []
                    running = []
                    previous_time = -math.inf
                    for index, row in enumerate(rows):
                        if (row.get("coordinate_index") != index or row.get("eval_index") != (index + 1) * folds
                                or row.get("eligible_within_time_budget", True) is not True):
                            raise ValueError(f"Evaluation coordinate order or fixed-ledger eligibility differs: {directory}")
                        coded = row.get("coded")
                        if (not isinstance(coded, list) or len(coded) != 4
                                or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in coded)):
                            raise ValueError(f"Invalid coded coordinate: {directory} at {index}")
                        for seed_name in ("model_seed", "split_seed"):
                            seed_value = row.get(seed_name)
                            if isinstance(seed_value, bool) or not isinstance(seed_value, int) or seed_value < 0:
                                raise ValueError(f"Missing or invalid {seed_name}: {directory} at {index}")
                        score = _finite(row.get("val_loss"), f"{directory} val_loss[{index}]")
                        current_time = _finite(row.get("cumulative_wall_clock_sec"), f"{directory} cumulative time[{index}]", nonnegative=True)
                        if current_time < previous_time:
                            raise ValueError(f"Cumulative search time decreases: {directory} at {index}")
                        previous_time = current_time
                        values.append(score)
                        running.append(min(values))
                    logical_fits = sum(_finite(row.get("logical_model_fits"), f"{directory} logical fits", nonnegative=True) for row in rows)
                    if (_finite(selection.get("search_fits"), f"{directory} charged search fits", nonnegative=True) != budget
                            or logical_fits != budget):
                        raise ValueError(f"Charged search fit count differs: {directory}")
                    if _finite(case.get("completed_coordinates"), f"{key} analysis coordinate count", nonnegative=True) != coordinates:
                        raise ValueError(f"Analysis coordinate count differs: {key}")
                    if (_finite(case.get("charged_search_fits"), f"{key} analysis charged fits", nonnegative=True) != budget
                            or abs(_finite(case.get("search_seconds"), f"{key} analysis search time", nonnegative=True)
                                   - _finite(selection.get("search_seconds"), f"{key} search time", nonnegative=True)) > TOLERANCE
                            or abs(_finite(case.get("physical_process_search_seconds"), f"{key} analysis process time", nonnegative=True)
                                   - _finite(selection.get("physical_process_search_seconds"), f"{key} process time", nonnegative=True)) > TOLERANCE):
                        raise ValueError(f"Analysis cost fields differ from ledger: {key}")
                    convergence = case.get("convergence")
                    if not isinstance(convergence, list) or len(convergence) != coordinates:
                        raise ValueError(f"Analysis running-minimum count differs: {key}")
                    for index, (saved, reconstructed) in enumerate(zip(convergence, running)):
                        if not isinstance(saved, dict) or saved.get("fits") != (index + 1) * folds:
                            raise ValueError(f"Analysis convergence order differs: {key}")
                        saved_min = _finite(saved.get("incumbent_loss"), f"{key} saved incumbent[{index}]")
                        if abs(saved_min - reconstructed) > TOLERANCE:
                            raise ValueError(f"Saved running minimum differs from payload: {key} at {index}")
                    pair[method] = rows
                    searches.append({
                        "dataset": dataset, "split": split, "seed": seed, "method": method,
                        "initial_min_validation_loss": min(values[:initial]),
                        "final_min_validation_loss": running[-1],
                        "validation_incumbent_gain_after_common_initial": min(values[:initial]) - running[-1],
                        "initial_evaluations": initial, "configuration_evaluations": coordinates,
                        "charged_logical_search_fits": int(selection["search_fits"]),
                        "charged_logical_search_seconds": _finite(selection.get("search_seconds"), f"{key} search time", nonnegative=True),
                        "physical_process_search_seconds": _finite(selection.get("physical_process_search_seconds"), f"{key} process time", nonnegative=True),
                    })
                for index in range(initial):
                    left, right = pair[METHODS[0]][index], pair[METHODS[1]][index]
                    if (left.get("coded") != right.get("coded") or left.get("val_loss") != right.get("val_loss")
                            or left.get("model_seed") != right.get("model_seed")
                            or left.get("split_seed") != right.get("split_seed")):
                        raise ValueError(f"Paired initial observations differ for {(dataset, split, seed)} at {index}")
                for left, right in zip(pair[METHODS[0]], pair[METHODS[1]]):
                    if left.get("model_seed") != right.get("model_seed") or left.get("split_seed") != right.get("split_seed"):
                        raise ValueError(f"Paired model/split seed schedule differs for {(dataset, split, seed)}")
    groups = []
    for dataset in datasets:
        for method in METHODS:
            gains = [row["validation_incumbent_gain_after_common_initial"] for row in searches
                     if row["dataset"] == dataset and row["method"] == method]
            groups.append({"dataset": dataset, "method": method, "search_count": len(gains),
                           "improved_searches": sum(gain > 0 for gain in gains),
                           "no_improvement_searches": sum(gain <= 0 for gain in gains),
                           "mean_gain": statistics.mean(gains), "median_gain": statistics.median(gains),
                           "count_unit": "searches; not independent dataset replications"})
    return {
        "schema_version": "extended-followup-diagnostics-v1", "status": "POST_HOC_EXPLORATORY",
        "analysis_version": {"generator": "extended_followup_diagnostics.py",
                             "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "evidence_class": ("synthetic fixture" if isinstance(measurement.get("environment"), dict)
                           and measurement["environment"].get("synthetic") is True
                           else "saved development evidence"), "metric": {
            "name": "fixed_ccd.validation_incumbent_gain_after_common_initial",
            "definition": "minimum validation loss among common initial evaluations minus minimum validation loss through all configuration evaluations",
            "exact_ties": "retained as equal minima; gain is exactly zero when the final minimum equals the initial minimum",
            "analysis_comparison_absolute_tolerance": TOLERANCE,
        },
        "cost_interpretation": "charged logical search seconds and physical process seconds are reported separately; neither predicts new-dataset runtime",
        "source_sha256": dict(sorted(source_hashes.items())), "searches": searches, "groups": groups,
    }


class _SourceHashes(dict):
    def __init__(self, root):
        super().__init__()
        self.root = root


def run(study, output):
    study = Path(study).resolve()
    output = Path(output).resolve()
    try:
        output.relative_to(study)
    except ValueError:
        pass
    else:
        raise ValueError("Output path must be outside the source study")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    result = analyze(study)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(_canonical(result) + b"\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    result = run(args.study, args.output)
    print(json.dumps({"status": result["status"], "searches": len(result["searches"]), "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

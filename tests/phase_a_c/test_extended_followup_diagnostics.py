import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import extended.followup_diagnostics as diag


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical(value) + b"\n")


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "study"
        self.root.mkdir()
        datasets = {"toy_regression": {"task": "regression"}, "toy_classification": {"task": "classification"}}
        self.protocol = {
            "version": "prospective-study-v4", "datasets": datasets, "splits": 2,
            "seeds": 1, "folds": 1, "search_fit_budget": 3,
            "configuration_evaluations": 3, "initial_evaluations": 1,
            "methods": ["Planned_CCD", "Sequential_CCD_GP"],
        }
        write_json(self.root / "measurement_contract.json", {"protocol": self.protocol, "environment": {"synthetic": True}})
        cases = []
        for dataset in datasets:
            for split in range(2):
                for method, tail in (("Planned_CCD", [4.0, 3.0]), ("Sequential_CCD_GP", [2.0, 2.5])):
                    values = [5.0 + split, *(value + split for value in tail)]
                    self._ledger(dataset, split, method, values)
                    cases.append({
                        "dataset": dataset, "split_id": split, "seed_id": 0, "method": method,
                        "completed_coordinates": 3, "charged_search_fits": 3,
                        "search_seconds": 12.0, "physical_process_search_seconds": 14.0,
                        "convergence": [
                            {"fits": i + 1, "incumbent_loss": min(values[:i + 1])}
                            for i in range(3)
                        ],
                    })
        write_json(self.root / "analysis.json", {"development_diagnostics": {"cases": cases}})

    def _ledger(self, dataset, split, method, values):
        path = self.root / dataset / f"split_{split:02d}" / "seed_00" / method
        calibration = {"trees": 2, "latency_cap_us": 100.0}
        calibration_path = self.root / dataset / f"split_{split:02d}" / "calibration"
        calibration_identity = {"contract_sha256": digest(self.protocol), "run_key": [dataset, split, "calibration"]}
        write_json(calibration_path / "identity.json", calibration_identity)
        write_json(calibration_path / "summary.json", {
            "identity": calibration_identity, "payload": calibration,
            "payload_sha256": digest(calibration),
        })
        identity = {"contract_sha256": digest({"protocol": self.protocol, "calibration": calibration}),
                    "run_key": [dataset, split, 0, method]}
        write_json(path / "identity.json", identity)
        selection = {"selection_frozen": True, "search_fits": 3,
                     "search_seconds": 12.0, "physical_process_search_seconds": 14.0}
        write_json(path / "selection.json", {"identity": identity, "payload": selection, "payload_sha256": digest(selection)})
        for index, score in enumerate(values):
            payload = {
                "coordinate_index": index, "eval_index": index + 1,
                "coded": [float(index), 0.0, 0.5, -0.5], "val_loss": score,
                "model_seed": 77, "split_seed": 11, "logical_model_fits": 1,
                "cumulative_wall_clock_sec": index + 1.0, "eligible_within_time_budget": True,
            }
            write_json(path / f"evaluation_{index:06d}.json", {"identity": identity, "payload": payload, "payload_sha256": digest(payload)})

    def test_reconstructs_paired_gains_and_keeps_datasets_separate(self):
        output = Path(self.temp.name) / "diagnostic.json"
        result = diag.run(self.root, output)
        self.assertEqual(result["status"], "POST_HOC_EXPLORATORY")
        self.assertEqual(len(result["searches"]), 8)
        self.assertEqual(len(result["groups"]), 4)
        by_key = {(row["dataset"], row["split"], row["method"]): row for row in result["searches"]}
        self.assertEqual(by_key["toy_regression", 0, "Planned_CCD"]["validation_incumbent_gain_after_common_initial"], 2.0)
        self.assertEqual(by_key["toy_classification", 1, "Sequential_CCD_GP"]["validation_incumbent_gain_after_common_initial"], 3.0)
        self.assertEqual(result["groups"][0]["search_count"], 2)
        self.assertEqual(result["groups"][0]["improved_searches"], 2)
        self.assertIn("not independent dataset replications", result["groups"][0]["count_unit"])
        self.assertIn("measurement_contract.json", result["source_sha256"])
        self.assertEqual(len(result["analysis_version"]["generator_sha256"]), 64)
        self.assertEqual(result["evidence_class"], "synthetic fixture")
        self.assertEqual(json.loads(output.read_text()), result)

    def test_rejects_nonfinite_payload_and_corrupt_payload_hash(self):
        record = self.root / "toy_regression/split_00/seed_00/Planned_CCD/evaluation_000001.json"
        original = json.loads(record.read_text())
        original["payload"]["val_loss"] = float("nan")
        record.write_text(json.dumps(original))
        with self.assertRaises(ValueError):
            diag.analyze(self.root)
        original["payload"]["val_loss"] = 4.0
        original["payload_sha256"] = "corrupt"
        write_json(record, original)
        with self.assertRaisesRegex(ValueError, "checksum"):
            diag.analyze(self.root)

    def test_rejects_missing_and_misaligned_evidence(self):
        directory = self.root / "toy_regression/split_00/seed_00/Planned_CCD"
        missing = directory / "evaluation_000002.json"
        saved = missing.read_bytes()
        missing.unlink()
        with self.assertRaisesRegex(ValueError, "count or order"):
            diag.analyze(self.root)
        missing.write_bytes(saved)
        record = directory / "evaluation_000001.json"
        item = json.loads(record.read_text())
        item["payload"]["coordinate_index"] = 2
        item["payload_sha256"] = digest(item["payload"])
        write_json(record, item)
        with self.assertRaisesRegex(ValueError, "coordinate order"):
            diag.analyze(self.root)

    def test_rejects_unpaired_initial_coordinate(self):
        record = self.root / "toy_regression/split_00/seed_00/Sequential_CCD_GP/evaluation_000000.json"
        item = json.loads(record.read_text())
        item["payload"]["coded"] = [8.0, 0.0, 0.5, -0.5]
        item["payload_sha256"] = digest(item["payload"])
        write_json(record, item)
        with self.assertRaisesRegex(ValueError, "initial"):
            diag.analyze(self.root)

    def test_rejects_decreasing_cumulative_time(self):
        record = self.root / "toy_regression/split_00/seed_00/Planned_CCD/evaluation_000001.json"
        item = json.loads(record.read_text())
        item["payload"]["cumulative_wall_clock_sec"] = 0.5
        item["payload_sha256"] = digest(item["payload"])
        write_json(record, item)
        with self.assertRaisesRegex(ValueError, "time decreases"):
            diag.analyze(self.root)

    def test_refuses_source_tree_and_existing_output(self):
        with self.assertRaises(ValueError):
            diag.run(self.root, self.root / "diagnostic.json")
        output = Path(self.temp.name) / "diagnostic.json"
        output.write_text("keep")
        with self.assertRaises(FileExistsError):
            diag.run(self.root, output)
        self.assertEqual(output.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()

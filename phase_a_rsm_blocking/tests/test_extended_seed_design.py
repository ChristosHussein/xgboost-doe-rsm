import hashlib
import json
import unittest

from extended.seed_design import (
    CASE_SCHEMA,
    DOMAIN_VERSION,
    case_identity,
    enumerate_cases,
    initialization_seed,
    model_fit_seed,
    optimizer_seed,
    partition_seed,
)


class CrossedSeedDesignTests(unittest.TestCase):
    def test_initialization_is_common_across_optimizer_methods_and_schedules(self):
        seed = initialization_seed(42, "abalone", 2)
        self.assertEqual(seed, initialization_seed(42, "abalone", 2))
        cases = enumerate_cases(
            dataset_ids=["abalone"], partition_ids=[2], method_ids=["planned", "gp"],
            optimizer_ids=[4, 5], model_schedule_ids=[0, 1],
        )
        self.assertEqual(len(cases), 8)
        self.assertEqual(len({case["initialization_seed"] for case in cases}), 1)
        for optimizer_id in (4, 5):
            paired = [case for case in cases if case["optimizer_id"] == optimizer_id]
            self.assertEqual(len({case["optimizer_seed"] for case in paired}), 1)

    def test_initialization_identity_distinguishes_design_geometry(self):
        ccd = enumerate_cases(["abalone"], [0], ["gp"], [0], [0])
        lhs = enumerate_cases(["abalone"], [0], ["gp"], [0], [0], initialization_ids=["lhs"])
        self.assertNotEqual(ccd[0]["case_identity"], lhs[0]["case_identity"])
        self.assertNotEqual(ccd[0]["initialization_seed"], lhs[0]["initialization_seed"])

    def test_model_seed_is_coordinate_schedule_fold_replicate_scoped(self):
        point = [-0.25, 1 / 3, 0.2, -0.4]
        common = model_fit_seed(42, "abalone", 2, point, 0, 1, 0)
        self.assertEqual(common, model_fit_seed(42, "abalone", 2, point, 0, 1, 0))
        self.assertEqual(common, model_fit_seed(42, "abalone", 2, point, 0, 1, 0))
        self.assertNotEqual(common, model_fit_seed(42, "abalone", 2, point, 1, 1, 0))
        self.assertNotEqual(common, model_fit_seed(42, "abalone", 2, point, 0, 1, 1))
        self.assertNotEqual(common, model_fit_seed(42, "abalone", 2, point, 0, 2, 0))
        self.assertNotEqual(common, model_fit_seed(42, "abalone", 3, point, 0, 1, 0))

    def test_model_seed_ignores_optimizer_method_and_acquisition_order(self):
        point = [0.3, -1 / 3, -0.6, 0.8]
        cases = enumerate_cases(
            dataset_ids=["bike"], partition_ids=[1], method_ids=["planned", "gp"],
            optimizer_ids=[9, 3], model_schedule_ids=[2, 1],
        )
        fit_seeds = {
            case["case_identity"]: model_fit_seed(
                13, case["dataset_id"], case["partition_id"], point,
                case["model_schedule_id"], 3, 0,
            )
            for case in cases
        }
        for schedule_id in (1, 2):
            paired = [fit_seeds[case["case_identity"]] for case in cases
                      if case["model_schedule_id"] == schedule_id]
            self.assertEqual(len(set(paired)), 1)
        self.assertEqual(
            len({model_fit_seed(13, "bike", 1, point, schedule, 3, 0) for schedule in (1, 2)}), 2
        )
        shuffled = list(reversed(cases))
        replay = json.loads(json.dumps(shuffled))
        self.assertEqual([case_identity(c) for c in shuffled], [case_identity(c) for c in replay])
        self.assertEqual(fit_seeds, {
            case["case_identity"]: model_fit_seed(
                13, case["dataset_id"], case["partition_id"], point,
                case["model_schedule_id"], 3, 0,
            )
            for case in replay
        })

    def test_case_enumeration_has_stable_unique_identity_and_explicit_domain(self):
        cases = enumerate_cases(
            dataset_ids=["bike", "abalone"], partition_ids=[1, 0], method_ids=["gp", "planned"],
            optimizer_ids=[3, 4], model_schedule_ids=[1, 0],
        )
        reversed_cases = enumerate_cases(
            dataset_ids=["abalone", "bike"], partition_ids=[0, 1], method_ids=["planned", "gp"],
            optimizer_ids=[4, 3], model_schedule_ids=[0, 1],
        )
        self.assertEqual(len(cases), 32)
        self.assertEqual([case_identity(c) for c in cases], [case_identity(c) for c in reversed_cases])
        self.assertEqual(len({case_identity(c) for c in cases}), len(cases))
        self.assertTrue(all(case["domain_version"] == DOMAIN_VERSION for case in cases))
        self.assertTrue(all(case["schema"] == CASE_SCHEMA for case in cases))

    def test_seed_matches_independent_known_hash_calculation(self):
        payload = {
            "schema": "crossed-seed-v1",
            "domain_version": DOMAIN_VERSION,
            "master_seed": 42,
            "stream": "optimizer",
            "keys": ["abalone", 2, 7],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        expected = int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big")
        self.assertEqual(optimizer_seed(42, "abalone", 2, 7), expected)
        self.assertEqual(expected, 3544626206)
        self.assertEqual(partition_seed(42, "abalone", 2), partition_seed(42, "abalone", 2))
        self.assertNotEqual(partition_seed(42, "abalone", 2), optimizer_seed(42, "abalone", 2, 7))

    def test_depth_aliases_and_negative_zero_canonicalize_without_rounding_continuous_values(self):
        left = model_fit_seed(5, "abalone", 0, [0.125, 1 / 3, -0.0, -0.25], 0, 0, 0)
        right = model_fit_seed(5, "abalone", 0, [0.125, 0.333333333333, 0.0, -0.25], 0, 0, 0)
        self.assertEqual(left, right)
        near_left = model_fit_seed(5, "abalone", 0, [0.1250000000001, 1 / 3, 0.0, -0.25], 0, 0, 0)
        self.assertNotEqual(left, near_left)

    def test_invalid_ids_and_coordinates_fail_closed(self):
        for invalid in (True, -1, 1.5, "2"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                initialization_seed(42, "abalone", invalid)
        for point in ([0, 0, float("nan"), 0], [0, 0, 1.01, 0], [0, 0, 0], [0, 0, 0, True]):
            with self.subTest(point=point), self.assertRaises(ValueError):
                model_fit_seed(42, "abalone", 0, point, 0, 0, 0)
        with self.assertRaises(ValueError):
            enumerate_cases(["abalone", "abalone"], [0], ["gp"], [0], [0])
        case = enumerate_cases(["abalone"], [0], ["gp"], [0], [0])[0]
        case["schema"] = "unknown"
        with self.assertRaises(ValueError):
            case_identity(case)
        case["schema"] = CASE_SCHEMA
        case["domain_version"] = "unknown"
        with self.assertRaises(ValueError):
            case_identity(case)


if __name__ == "__main__":
    unittest.main()

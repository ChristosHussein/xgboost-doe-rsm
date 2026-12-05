"""Stable crossed seed streams for the proposed follow-up study.

This module assigns pseudorandom streams; distinct IDs do not imply independent
datasets or statistically independent evidence.
"""

import hashlib
from itertools import product
import json
import math
from numbers import Integral, Real


DOMAIN_VERSION = "xgb-four-factor-coded-v1"
SEED_SCHEMA = "crossed-seed-v1"
CASE_SCHEMA = "crossed-case-v1"


def _nonnegative_id(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _label(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _seed(master_seed, stream, keys):
    master_seed = _nonnegative_id(master_seed, "master_seed")
    payload = {
        "schema": SEED_SCHEMA,
        "domain_version": DOMAIN_VERSION,
        "master_seed": master_seed,
        "stream": stream,
        "keys": keys,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big")


def initialization_seed(master_seed, dataset_id, partition_id, initialization_id="ccd"):
    """Common initialization stream, fixed across methods, optimizer IDs and schedules."""
    dataset_id = _label(dataset_id, "dataset_id")
    partition_id = _nonnegative_id(partition_id, "partition_id")
    initialization_id = _label(initialization_id, "initialization_id")
    return _seed(master_seed, "initialization", [dataset_id, partition_id, initialization_id])


def partition_seed(master_seed, dataset_id, partition_id):
    """Seed a partition-level random stream independently of optimizer/model streams."""
    dataset_id = _label(dataset_id, "dataset_id")
    partition_id = _nonnegative_id(partition_id, "partition_id")
    return _seed(master_seed, "partition", [dataset_id, partition_id])


def optimizer_seed(master_seed, dataset_id, partition_id, optimizer_id):
    """Optimizer stream shared by paired methods and crossed model schedules."""
    dataset_id = _label(dataset_id, "dataset_id")
    partition_id = _nonnegative_id(partition_id, "partition_id")
    optimizer_id = _nonnegative_id(optimizer_id, "optimizer_id")
    return _seed(master_seed, "optimizer", [dataset_id, partition_id, optimizer_id])


def _configuration(coordinates):
    try:
        values = list(coordinates)
    except TypeError as error:
        raise ValueError("coordinates must contain four finite coded values") from error
    if len(values) != 4 or any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
        raise ValueError("coordinates must contain four finite coded values")
    values = [float(value) for value in values]
    if any(not math.isfinite(value) or value < -1 or value > 1 for value in values):
        raise ValueError("coordinates must be finite and inside [-1, 1]")
    values = [0.0 if value == 0 else value for value in values]

    # Match extended_models.decode without importing its training stack
    # (NumPy, SciPy, sklearn and XGBoost). Canonicalize discrete depth aliases
    # with the same round-to-even rule while retaining continuous decode precision.
    learning_rate, depth, subsample, log_regularization = values
    canonical_depth = (round(6 + 3 * depth) - 6) / 3
    decoded = {
        "learning_rate": float(.175 + .125 * learning_rate),
        "max_depth": int(round(6 + 3 * canonical_depth)),
        "subsample": float(.75 + .25 * subsample),
        "reg_lambda": float(10 ** log_regularization),
    }
    decoded = {key: (0.0 if isinstance(value, float) and value == 0 else value)
               for key, value in decoded.items()}
    return decoded


def model_fit_seed(master_seed, dataset_id, partition_id, coordinates,
                   model_schedule_id, fold_id, replicate_id):
    """Seed the exact decoded config/schedule/fold/repeat, independent of search order.

    Fit the same decoded hyperparameters represented by ``coordinates``; do not
    round continuous coordinates before fitting after deriving this seed.
    """
    dataset_id = _label(dataset_id, "dataset_id")
    partition_id = _nonnegative_id(partition_id, "partition_id")
    model_schedule_id = _nonnegative_id(model_schedule_id, "model_schedule_id")
    fold_id = _nonnegative_id(fold_id, "fold_id")
    replicate_id = _nonnegative_id(replicate_id, "replicate_id")
    config = _configuration(coordinates)
    return _seed(master_seed, "model_fit", [dataset_id, partition_id, config,
                                             model_schedule_id, fold_id, replicate_id])


def _unique_sorted(values, name, validator):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} values must be a nonempty sequence")
    try:
        result = [validator(value, name) for value in values]
    except TypeError as error:
        raise ValueError(f"{name} values must be a nonempty sequence") from error
    if not result or len(set(result)) != len(result):
        raise ValueError(f"{name} values must be nonempty and unique")
    return sorted(result)


def enumerate_cases(dataset_ids, partition_ids, method_ids, optimizer_ids, model_schedule_ids,
                    *, master_seed=0, initialization_ids=("ccd",)):
    """Return deterministic crossed cases, sorted by their declared identifiers."""
    master_seed = _nonnegative_id(master_seed, "master_seed")
    datasets = _unique_sorted(dataset_ids, "dataset_id", _label)
    partitions = _unique_sorted(partition_ids, "partition_id", _nonnegative_id)
    methods = _unique_sorted(method_ids, "method_id", _label)
    optimizers = _unique_sorted(optimizer_ids, "optimizer_id", _nonnegative_id)
    schedules = _unique_sorted(model_schedule_ids, "model_schedule_id", _nonnegative_id)
    initializations = _unique_sorted(initialization_ids, "initialization_id", _label)

    cases = []
    for dataset_id, partition_id, initialization_id, method_id, optimizer_id, schedule_id in product(
            datasets, partitions, initializations, methods, optimizers, schedules):
        case = {
            "schema": CASE_SCHEMA,
            "domain_version": DOMAIN_VERSION,
            "master_seed": master_seed,
            "dataset_id": dataset_id,
            "partition_id": partition_id,
            "initialization_id": initialization_id,
            "method_id": method_id,
            "optimizer_id": optimizer_id,
            "model_schedule_id": schedule_id,
            "initialization_seed": initialization_seed(
                master_seed, dataset_id, partition_id, initialization_id),
            "optimizer_seed": optimizer_seed(master_seed, dataset_id, partition_id, optimizer_id),
        }
        case["case_identity"] = case_identity(case)
        cases.append(case)
    return cases


def case_identity(case):
    """Canonical serialized identity for one dataset/partition/method/seed case."""
    if not isinstance(case, dict):
        raise ValueError("case must be a mapping")
    if case.get("schema") != CASE_SCHEMA:
        raise ValueError("case schema is not supported")
    if case.get("domain_version") != DOMAIN_VERSION:
        raise ValueError("case domain version is not supported")
    identity = {
        "schema": CASE_SCHEMA,
        "domain_version": DOMAIN_VERSION,
        "master_seed": _nonnegative_id(case.get("master_seed"), "master_seed"),
        "dataset_id": _label(case.get("dataset_id"), "dataset_id"),
        "partition_id": _nonnegative_id(case.get("partition_id"), "partition_id"),
        "initialization_id": _label(case.get("initialization_id"), "initialization_id"),
        "method_id": _label(case.get("method_id"), "method_id"),
        "optimizer_id": _nonnegative_id(case.get("optimizer_id"), "optimizer_id"),
        "model_schedule_id": _nonnegative_id(case.get("model_schedule_id"), "model_schedule_id"),
    }
    return json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

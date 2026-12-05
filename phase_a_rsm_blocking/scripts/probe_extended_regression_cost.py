"""Bounded development-only full-input timing probes, not benchmark findings."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, KFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'phase_a_rsm_blocking'))
from extended.common import atomic_json, seed_for
from src.datasets_registry import DATASETS, load_dataset


class TimeBound(xgb.callback.TrainingCallback):
    def __init__(self, seconds):
        self.seconds = seconds

    def before_training(self, model):
        self.started = time.perf_counter()
        return model

    def after_iteration(self, model, epoch, evals_log):
        return time.perf_counter()-self.started >= self.seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=ROOT/'data/regression_suite')
    parser.add_argument('--seconds-per-fit', type=float, default=10.)
    args = parser.parse_args()
    if not 0 < args.seconds_per_fit <= 60:
        parser.error('Choose a positive per-fit bound no greater than 60 seconds')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('Use a fresh cost-probe directory')
    datasets = {}
    for name in DATASETS:
        datasets[name] = load_dataset(name, args.cache)
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                         check=True, capture_output=True, text=True).stdout.strip()
    atomic_json(args.output_dir/'contract.json', dict(declared_at_utc=datetime.now(timezone.utc).isoformat(),
        purpose='DEVELOPMENT COST PLANNING ONLY; no test outcomes or accuracy comparisons',
        datasets={k:v[2] for k,v in datasets.items()}, trees=600, depths=[3, 6, 9],
        per_fit_soft_bound_seconds=args.seconds_per_fit, accelerator=gpu,
        soft_bound='Checked after boosting iterations; setup and a single iteration can overrun.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest()))
    records = []
    for name, (x, y, _) in datasets.items():
        split_seed = seed_for(621031, name, 0)
        development, _ = train_test_split(np.arange(len(y)), test_size=.2, random_state=split_seed)
        inner_train, _ = next(KFold(5, shuffle=True, random_state=split_seed).split(development))
        ids = development[inner_train]
        for depth in [3, 6, 9]:
            model = xgb.XGBRegressor(n_estimators=600, learning_rate=.05, max_depth=depth,
                subsample=1., reg_lambda=.1, n_jobs=4, device='cuda', tree_method='hist',
                random_state=seed_for(621031, name, 0, stream=2),
                callbacks=[TimeBound(args.seconds_per_fit)])
            started = time.perf_counter()
            model.fit(x[ids], y[ids])
            elapsed = time.perf_counter()-started
            booster = model.get_booster()
            actual_device = json.loads(booster.save_config())['learner']['generic_param']['device']
            if not actual_device.startswith('cuda'):
                raise RuntimeError('CUDA probe silently fell back to CPU')
            row = dict(dataset=name, rows=len(ids), depth=depth, requested_trees=600,
                completed_trees=booster.num_boosted_rounds(), seconds=elapsed,
                censored=booster.num_boosted_rounds() < 600, device=actual_device)
            records.append(row)
            atomic_json(args.output_dir/f'{name}_depth_{depth}.json', row)
            print(json.dumps(row), flush=True)
    atomic_json(args.output_dir/'summary.json', dict(records=records,
        interpretation='Full-input fit-cost observations only. Censored probes are lower bounds, not completed fits. No optimizer runtime or equivalence result is claimed.'))


if __name__ == '__main__':
    main()

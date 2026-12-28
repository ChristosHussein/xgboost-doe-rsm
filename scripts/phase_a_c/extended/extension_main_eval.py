"""Tier-2/3 assessment, refit, timing, readiness, and final analysis stages for the main research extension."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import xgboost as xgb

from extended.common import RunEvidence, atomic_json, digest, exclusive_run
from extended.extension_main import (
    ALL_METHODS,
    PRIMARY_METHODS,
    _case_list_for_dataset,
    _now,
    _sha_file,
    validate_main_protocol,
)
from extended.extension_stats import (
    apply_primary_family_holm,
    calibrate_crossed_inference,
    combined_task_inference,
    crossed_anova_decomposition,
    paired_final_sample_bootstrap,
)
from extended.holdout import DevelopmentData, assert_development_unopened
from extended.models import (
    canonical,
    fit_model,
    predict_probabilities,
    preprocessor,
    profile_booster,
    rmse,
)
from extended.seed_design import model_fit_seed
from extended.session import checkpoint_boundary
from extended.timing import _linear_profile


def _verify_search_and_timed_freezes(destination: Path, protocol: dict) -> tuple[dict, dict]:
    sf_path = destination / 'search_freeze.json'
    tf_path = destination / 'timed_freeze.json'
    sf = json.loads(sf_path.read_text(encoding='utf-8'))
    tf = json.loads(tf_path.read_text(encoding='utf-8'))
    if sf['protocol_sha256'] != digest(protocol) or tf['protocol_sha256'] != digest(protocol):
        raise ValueError('Frozen search/timed records do not match protocol')
    for rel, expected in sf['source_files'].items():
        if _sha_file(destination / rel) != expected:
            raise ValueError(f'Search evidence tampered after freeze: {rel}')
    for rel, expected in tf.get('source_files', {}).items():
        if _sha_file(destination / rel) != expected:
            raise ValueError(f'Timed evidence tampered after freeze: {rel}')
    return sf, tf


def _load_tier2_main_assessment_arrays(search_bundle: DevelopmentData, destination: Path, protocol: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tier-2 gate: open search/<ds>/final.npz ONLY after search & timed freeze verification.

    Never writes to or unlocks the outer persistent final-access registry.
    """
    if protocol['mode'] == 'probe':
        raise ValueError('Development probes cannot open main_assessment (search/final.npz)')
    _verify_search_and_timed_freezes(destination, protocol)
    directory = search_bundle.directory
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if _sha_file(directory / 'manifest.json') != search_bundle.manifest_sha256:
        raise ValueError('Search-pool manifest changed before main_assessment')
    if _sha_file(directory / 'final.npz') != manifest['files']['final.npz']:
        raise ValueError('main_assessment array file changed')
    name = manifest['identity']['dataset']
    receipt = dict(
        tier='TIER2_MAIN_ASSESSMENT',
        dataset=name,
        protocol_sha256=digest(protocol),
        search_freeze_sha256=_sha_file(destination / 'search_freeze.json'),
        timed_freeze_sha256=_sha_file(destination / 'timed_freeze.json'),
        manifest_sha256=search_bundle.manifest_sha256,
        opened_at_utc=_now(),
    )
    receipt_dir = destination / 'main_assessment_access'
    receipt_dir.mkdir(parents=True, exist_ok=True)
    rpath = receipt_dir / f'{name}.json'
    if not rpath.exists():
        atomic_json(rpath, receipt)
    with np.load(directory / 'final.npz', allow_pickle=False) as data:
        arrays = [data[k] for k in ('x', 'y', 'row_ids')]
    for arr in arrays:
        arr.setflags(write=False)
    return tuple(arrays)


def _model_key_dict(sel: dict, pool_tier: str) -> dict:
    return dict(
        pool_tier=pool_tier,
        dataset=sel['dataset'],
        partition_id=sel['partition_id'],
        model_schedule_id=sel.get('model_schedule_id', 0),
        method_id=sel['method_id'],
        coded=sel['coded'],
        trees=int(sel['trees']),
    )


def _fit_one_model(x_train, y_train, metadata: dict, sel: dict, seed: int, protocol: dict):
    classification = metadata['task'] == 'classification'
    method = sel['method_id']
    if method == 'Baseline_Linear':
        est = (LogisticRegression(max_iter=2000, random_state=seed)
               if classification else Ridge(alpha=1.0))
        model = make_pipeline(preprocessor(x_train, metadata), StandardScaler(), est)
        model.fit(x_train, y_train)
        return model, 'cpu'
    if method in ('Baseline_Default_XGB', 'Baseline_Calibrated_XGB'):
        est = (xgb.XGBClassifier if classification else xgb.XGBRegressor)(
            n_estimators=int(sel['trees']), tree_method='hist', device=protocol['device'],
            n_jobs=int(protocol['fit_threads']), random_state=seed,
            objective='binary:logistic' if classification else 'reg:squarederror',
        )
        model = make_pipeline(preprocessor(x_train, metadata), est)
        model.fit(x_train, y_train)
        dev = json.loads(model[-1].get_booster().save_config())['learner']['generic_param']['device']
        model[-1].get_booster().set_param({'device': 'cpu'})
        return model, dev
    model = fit_model(
        x_train, y_train, sel['coded'], trees=int(sel['trees']), seed=seed,
        device=protocol['device'], threads=int(protocol['fit_threads']), task=metadata,
    )
    dev = json.loads(model[-1].get_booster().save_config())['learner']['generic_param']['device']
    model[-1].get_booster().set_param({'device': 'cpu'})
    return model, dev


def _all_selections_with_baselines(sf: dict, tf: dict, protocol: dict) -> list[dict]:
    sels = list(sf['selections']) + list(tf.get('selections', []))
    for dataset in protocol['datasets']:
        ds_summary = sf['dataset_summaries'][dataset]
        for pid in protocol['partition_ids']:
            cap = int(ds_summary['partition_capacities'][str(pid)])
            for bname, btrees in (
                ('Baseline_Default_XGB', min(protocol['capacity_grid'])),
                ('Baseline_Calibrated_XGB', cap),
                ('Baseline_Linear', 0),
            ):
                sels.append(dict(
                    dataset=dataset, partition_id=pid, initialization_id='baseline',
                    optimizer_id=0, model_schedule_id=0, method_id=bname,
                    tier='baseline', budget_kind='untuned', checkpoint=None,
                    trees=int(btrees), coded=[1.0, 0.0, 1.0, 0.0],
                ))
    return sels


def run_main_assess_stage(
    search_bundles: dict[str, DevelopmentData],
    protocol: dict,
    destination: Path,
    *,
    resume: bool = False,
) -> dict:
    """Stage 6: Tier-2 independent evaluation on search/<ds>/final.npz after freeze."""
    if protocol.get('mode') == 'probe':
        raise ValueError('Probe mode cannot open main_assessment (search/final.npz)')
    destination = Path(destination).resolve()
    sf, tf = _verify_search_and_timed_freezes(destination, protocol)
    all_sels = _all_selections_with_baselines(sf, tf, protocol)

    tier2_arrays = {}
    unique_evals = {}
    records = []
    for sel in all_sels:
        checkpoint_boundary()
        if sel['coded'] is None:
            records.append(dict(sel, status='NO_ELIGIBLE_SELECTION'))
            continue
        ds = sel['dataset']
        bundle = search_bundles[ds]
        metadata = bundle.metadata['identity']['metadata']
        if ds not in tier2_arrays:
            tier2_arrays[ds] = _load_tier2_main_assessment_arrays(bundle, destination, protocol)
        tx, ty, _ = tier2_arrays[ds]

        m_ident = _model_key_dict(sel, 'tier2_search_pool')
        mkey = digest(m_ident)
        if mkey not in unique_evals:
            edir = destination / 'main_assessment' / mkey
            with exclusive_run(edir):
                ev = RunEvidence(edir, dict(protocol_sha256=digest(protocol), identity=m_ident), mkey, resume=resume)
                if (edir / 'outcome.json').exists():
                    out = ev.read('outcome')
                else:
                    started = time.perf_counter()
                    seed = model_fit_seed(
                        protocol['master_seed'], ds, sel['partition_id'],
                        canonical(sel['coded']), sel.get('model_schedule_id', 0), 0, 99,
                    )
                    model, dev = _fit_one_model(bundle.x, bundle.y, metadata, sel, seed, protocol)
                    pred = model.predict(tx)
                    classification = metadata['task'] == 'classification'
                    if classification:
                        probs = predict_probabilities(model, tx)
                        mf1 = float(f1_score(ty, pred, average='macro', labels=[0, 1], zero_division=0))
                        ll = float(log_loss(ty, probs, labels=[0, 1]))
                        loss = 1.0 - mf1
                        metrics = dict(macro_f1=mf1, log_loss=ll)
                    else:
                        err = rmse(ty, pred)
                        loss = err
                        metrics = dict(rmse=err)
                    out = dict(
                        status='OBSERVED',
                        evaluation_tier='TIER2_MAIN_ASSESSMENT',
                        loss=loss,
                        metrics=metrics,
                        training_device=dev,
                        fit_and_eval_seconds=time.perf_counter() - started,
                        eval_rows=len(ty),
                        predictions=np.asarray(pred).tolist(),
                    )
                    ev.write('outcome', out)
            unique_evals[mkey] = {k: v for k, v in out.items() if k != 'predictions'}
        records.append(dict(sel, model_key=mkey, **unique_evals[mkey]))

    payload = dict(
        schema='main-assessment-results-v1',
        protocol_sha256=digest(protocol),
        search_freeze_sha256=_sha_file(destination / 'search_freeze.json'),
        timed_freeze_sha256=_sha_file(destination / 'timed_freeze.json'),
        distinct_models=len(unique_evals),
        records=records,
        outer_final_outcomes_accessed=False,
    )
    atomic_json(destination / 'main_assessment_results.json', payload)
    return payload


def run_refit_stage(
    outer_dev_bundles: dict[str, DevelopmentData],
    protocol: dict,
    destination: Path,
    *,
    resume: bool = False,
) -> dict:
    """Stage 7: Fit & persist immutable models on outer development pool (never opens final)."""
    destination = Path(destination).resolve()
    sf, tf = _verify_search_and_timed_freezes(destination, protocol)
    all_sels = _all_selections_with_baselines(sf, tf, protocol)

    models = {}
    for sel in all_sels:
        checkpoint_boundary()
        if sel['coded'] is None:
            continue
        ds = sel['dataset']
        bundle = outer_dev_bundles[ds]
        assert_development_unopened(bundle)
        metadata = bundle.metadata['identity']['metadata']
        m_ident = _model_key_dict(sel, 'tier3_outer_dev')
        mkey = digest(m_ident)
        if mkey in models:
            continue
        mdir = destination / 'models' / mkey
        with exclusive_run(mdir):
            run = RunEvidence(mdir, dict(protocol_sha256=digest(protocol), identity=m_ident), mkey, resume=resume)
            if (mdir / 'fit.json').exists():
                fit = run.read('fit')
                if _sha_file(mdir / 'model.joblib') != fit['model_sha256']:
                    raise ValueError(f'Prepared model artifact tampered: {mkey}')
            else:
                started = time.perf_counter()
                seed = model_fit_seed(
                    protocol['master_seed'], ds, sel['partition_id'],
                    canonical(sel['coded']), sel.get('model_schedule_id', 0), 0, 199,
                )
                model, dev = _fit_one_model(bundle.x, bundle.y, metadata, sel, seed, protocol)
                tmp = mdir / f'model.joblib.{os.getpid()}.tmp'
                joblib.dump(model, tmp, compress=3)
                os.replace(tmp, mdir / 'model.joblib')
                fit = dict(
                    identity=m_ident,
                    model_sha256=_sha_file(mdir / 'model.joblib'),
                    training_device=dev,
                    training_rows=len(bundle.y),
                    task=metadata['task'],
                    final_model_seed=seed,
                    fit_seconds=time.perf_counter() - started,
                    artifact_bytes=(mdir / 'model.joblib').stat().st_size,
                    outer_manifest_sha256=bundle.manifest_sha256,
                )
                run.write('fit', fit)
        models[mkey] = fit

    manifest = dict(
        schema='main-model-manifest-v1',
        protocol_sha256=digest(protocol),
        search_freeze_sha256=_sha_file(destination / 'search_freeze.json'),
        timed_freeze_sha256=_sha_file(destination / 'timed_freeze.json'),
        models=models,
        distinct_models=len(models),
        total_fit_seconds=float(sum(m['fit_seconds'] for m in models.values())),
        final_outcomes_accessed=False,
    )
    atomic_json(destination / 'model_manifest.json', manifest)
    return manifest


def run_timing_stage(
    outer_dev_bundles: dict[str, DevelopmentData],
    protocol: dict,
    destination: Path,
    *,
    resume: bool = False,
) -> dict:
    """Stage 8: Separated CPU single-thread inference latency sessions on frozen models."""
    destination = Path(destination).resolve()
    manifest = json.loads((destination / 'model_manifest.json').read_text(encoding='utf-8'))
    if manifest['protocol_sha256'] != digest(protocol):
        raise ValueError('model_manifest protocol mismatch before timing')

    tcfg = protocol.get('inference_timing', {})
    sessions = int(tcfg.get('sessions', 2))
    warmups = int(tcfg.get('warmups', 10))
    calls = int(tcfg.get('calls', 50))
    min_gap = float(tcfg.get('min_gap_seconds', 0.0))

    model_timings: dict[str, list[dict]] = {}
    source_hashes = {}
    total_timing_seconds = 0.0

    for sess in range(sessions):
        if sess > 0 and min_gap > 0:
            prev = json.loads((destination / 'timing' / f'session_{sess - 1:02d}' / 'summary.json').read_text(encoding='utf-8'))['payload']
            while True:
                checkpoint_boundary()
                elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(prev['ended_at_utc'])).total_seconds()
                rem = min_gap - elapsed
                if rem <= 0:
                    break
                time.sleep(min(15.0, rem))

        sdir = destination / 'timing' / f'session_{sess:02d}'
        s_ident = dict(protocol_sha256=digest(protocol), manifest_sha256=_sha_file(destination / 'model_manifest.json'), session=sess)
        with exclusive_run(sdir):
            run = RunEvidence(sdir, s_ident, f'timing_{sess:02d}', resume=resume)
            if (sdir / 'summary.json').exists():
                summary = run.read('summary')
            else:
                measurements = []
                for idx, mkey in enumerate(sorted(manifest['models'].keys())):
                    checkpoint_boundary()
                    mname = f'measurement_{idx:06d}'
                    if (sdir / f'{mname}.json').exists():
                        row = run.read(mname)
                    else:
                        fit = manifest['models'][mkey]
                        bundle = outer_dev_bundles[fit['identity']['dataset']]
                        assert_development_unopened(bundle)
                        mpath = destination / 'models' / mkey / 'model.joblib'
                        if _sha_file(mpath) != fit['model_sha256']:
                            raise ValueError(f'Model artifact changed before timing: {mkey}')
                        model = joblib.load(mpath)
                        panel = model[:-1].transform(bundle.x[:min(64, len(bundle.x))])
                        started = time.perf_counter()
                        with threadpool_limits(limits=1):
                            if fit['identity']['method_id'] == 'Baseline_Linear':
                                timing = _linear_profile(model[-1], panel, warmups=warmups, calls=calls)
                            else:
                                timing = profile_booster(model[-1].get_booster(), panel, warmup=warmups, calls=calls)
                        row = dict(
                            model_key=mkey,
                            session=sess,
                            model_sha256=fit['model_sha256'],
                            elapsed_seconds=time.perf_counter() - started,
                            **timing,
                        )
                        run.write(mname, row)
                    measurements.append(row)
                summary = dict(
                    session=sess,
                    ended_at_utc=_now(),
                    measurements=measurements,
                    elapsed_seconds=float(sum(r['elapsed_seconds'] for r in measurements)),
                    final_outcomes_accessed=False,
                )
                run.write('summary', summary)

        total_timing_seconds += float(summary['elapsed_seconds'])
        for row in summary['measurements']:
            compact = {k: v for k, v in row.items() if k != 'raw_us'}
            model_timings.setdefault(row['model_key'], []).append(compact)
        for p in sdir.glob('*.json'):
            source_hashes[p.relative_to(destination).as_posix()] = _sha_file(p)

    payload = dict(
        schema='main-timing-summary-v1',
        protocol_sha256=digest(protocol),
        model_manifest_sha256=_sha_file(destination / 'model_manifest.json'),
        sessions=sessions,
        min_gap_seconds=min_gap,
        models=model_timings,
        total_timing_seconds=total_timing_seconds,
        source_sha256=source_hashes,
        final_outcomes_accessed=False,
    )
    atomic_json(destination / 'timing_summary.json', payload)
    return payload


def run_readiness_stage(protocol: dict, destination: Path) -> dict:
    """Stage 9: Strict pre-final readiness gate (fails closed on missing/tampered artifacts)."""
    destination = Path(destination).resolve()
    if protocol['mode'] == 'probe':
        raise ValueError('Probe mode cannot pass final-release readiness')
    _verify_search_and_timed_freezes(destination, protocol)

    required = [
        'search_freeze.json',
        'timed_freeze.json',
        'response_analysis.json',
        'baselines_summary.json',
        'main_assessment_results.json',
        'model_manifest.json',
        'timing_summary.json',
    ]
    verified = {}
    for fname in required:
        p = destination / fname
        if not p.is_file():
            raise ValueError(f'Missing required pre-final artifact: {fname}')
        data = json.loads(p.read_text(encoding='utf-8'))
        if data.get('protocol_sha256') != digest(protocol):
            raise ValueError(f'Protocol mismatch in pre-final artifact: {fname}')
        verified[fname] = _sha_file(p)

    # Verify every frozen model artifact hash still matches model_manifest.json
    manifest = json.loads((destination / 'model_manifest.json').read_text(encoding='utf-8'))
    for mkey, fit in manifest['models'].items():
        if _sha_file(destination / 'models' / mkey / 'model.joblib') != fit['model_sha256']:
            raise ValueError(f'Frozen model artifact changed before readiness: {mkey}')

    # Verify timing hashes
    timing = json.loads((destination / 'timing_summary.json').read_text(encoding='utf-8'))
    for rel, expected in timing['source_sha256'].items():
        if _sha_file(destination / rel) != expected:
            raise ValueError(f'Timing evidence changed before readiness: {rel}')

    # Run deterministic synthetic inference calibration check
    cal = calibrate_crossed_inference(
        partitions=max(2, len(protocol['partition_ids'])),
        optimizers=max(2, len(protocol['optimizer_ids'])),
        model_schedules=max(2, len(protocol['model_schedule_ids'])),
        trials=100,
        seed=int(protocol['master_seed']),
    )
    atomic_json(destination / 'inference_calibration.json', cal)
    verified['inference_calibration.json'] = _sha_file(destination / 'inference_calibration.json')

    readiness = dict(
        schema='main-readiness-v1',
        status='READY_FOR_FINAL_RELEASE',
        protocol_sha256=digest(protocol),
        search_freeze_sha256=verified['search_freeze.json'],
        timed_freeze_sha256=verified['timed_freeze.json'],
        verified_artifacts=verified,
        checked_at_utc=_now(),
        final_outcomes_accessed=False,
    )
    atomic_json(destination / 'readiness.json', readiness)
    return readiness


def _open_tier3_final_arrays(
    outer_bundle: DevelopmentData,
    destination: Path,
    protocol: dict,
    readiness: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tier-3 one-way gated final release bound to the persistent access registry."""
    if protocol['mode'] == 'probe':
        raise ValueError('Probe mode cannot open outer final holdouts')
    if protocol['mode'] == 'smoke' and outer_bundle.metadata['identity']['metadata'].get('scientific'):
        raise ValueError('Smoke mode cannot open scientific final holdouts')
    if readiness.get('status') != 'READY_FOR_FINAL_RELEASE' or readiness.get('protocol_sha256') != digest(protocol):
        raise ValueError('Readiness gate has not passed for final release')
    for fname, expected in readiness['verified_artifacts'].items():
        if _sha_file(destination / fname) != expected:
            raise ValueError(f'Pre-final artifact changed after readiness: {fname}')

    directory = outer_bundle.directory
    if _sha_file(directory / 'manifest.json') != outer_bundle.manifest_sha256:
        raise ValueError('Outer holdout manifest changed')
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    name = manifest['identity']['dataset']
    if _sha_file(directory / 'final.npz') != manifest['files']['final.npz']:
        raise ValueError('Outer final.npz changed')

    policy_path = directory / 'access_policy.json'
    scientific = bool(manifest['identity']['metadata'].get('scientific', False))
    if policy_path.exists():
        policy = json.loads(policy_path.read_text(encoding='utf-8'))
        reg_path = Path(policy['registry_path'])
        key = policy['source_family_sha256']
        id_path = reg_path.with_name(reg_path.stem + '_identity.json')
        if not reg_path.exists() or not id_path.exists():
            raise ValueError('Persistent exposure registry is missing')
    elif scientific:
        raise ValueError('Scientific dataset requires persistent access policy')
    else:
        reg_path = directory.parent / 'final_access_registry.json'
        key = manifest['identity']['source_sha256']

    receipt = dict(
        protocol_sha256=digest(protocol),
        readiness_sha256=_sha_file(destination / 'readiness.json'),
        manifest_sha256=outer_bundle.manifest_sha256,
        campaign_directory=str(destination.resolve()),
    )
    with exclusive_run(reg_path.parent / (reg_path.stem + '_lock')):
        reg = json.loads(reg_path.read_text(encoding='utf-8')) if reg_path.exists() else {}
        prev = reg.get(key)
        if prev and prev.get('receipt') != receipt:
            raise ValueError(f'Source dataset {name} was already opened by another campaign')
        if not prev:
            reg[key] = dict(receipt=receipt, opened_at_utc=_now())
            atomic_json(reg_path, reg)
        atomic_json(destination / 'final_access' / f'{name}.json', reg[key])
        with np.load(directory / 'final.npz', allow_pickle=False) as data:
            arrays = [data[k] for k in ('x', 'y', 'row_ids')]
    for arr in arrays:
        arr.setflags(write=False)
    return tuple(arrays)


def run_final_and_analyze_stage(
    outer_dev_bundles: dict[str, DevelopmentData],
    protocol: dict,
    destination: Path,
    *,
    resume: bool = False,
) -> dict:
    """Stage 10: One-way final holdout prediction (zero training) + crossed Holm analysis."""
    destination = Path(destination).resolve()
    readiness = json.loads((destination / 'readiness.json').read_text(encoding='utf-8'))
    sf, tf = _verify_search_and_timed_freezes(destination, protocol)
    manifest = json.loads((destination / 'model_manifest.json').read_text(encoding='utf-8'))
    all_sels = _all_selections_with_baselines(sf, tf, protocol)

    final_arrays = {}
    unique_outcomes = {}
    records = []

    for sel in all_sels:
        checkpoint_boundary()
        if sel['coded'] is None:
            records.append(dict(sel, status='NO_ELIGIBLE_SELECTION'))
            continue
        ds = sel['dataset']
        m_ident = _model_key_dict(sel, 'tier3_outer_dev')
        mkey = digest(m_ident)
        if mkey not in unique_outcomes:
            fdir = destination / 'final' / mkey
            with exclusive_run(fdir):
                ev = RunEvidence(fdir, dict(protocol_sha256=digest(protocol), identity=m_ident), mkey, resume=resume)
                if (fdir / 'outcome.json').exists():
                    out = ev.read('outcome')
                else:
                    fit = manifest['models'][mkey]
                    mpath = destination / 'models' / mkey / 'model.joblib'
                    if _sha_file(mpath) != fit['model_sha256']:
                        raise ValueError(f'Prepared model tampered before final evaluation: {mkey}')
                    model = joblib.load(mpath)
                    if ds not in final_arrays:
                        final_arrays[ds] = _open_tier3_final_arrays(
                            outer_dev_bundles[ds], destination, protocol, readiness,
                        )
                    tx, ty, tids = final_arrays[ds]
                    pred = model.predict(tx)
                    classification = fit['task'] == 'classification'
                    if classification:
                        probs = predict_probabilities(model, tx)
                        mf1 = float(f1_score(ty, pred, average='macro', labels=[0, 1], zero_division=0))
                        ll = float(log_loss(ty, probs, labels=[0, 1]))
                        loss = 1.0 - mf1
                        metrics = dict(macro_f1=mf1, log_loss=ll)
                    else:
                        err = rmse(ty, pred)
                        loss = err
                        metrics = dict(rmse=err)
                    out = dict(
                        status='OBSERVED',
                        evaluation_tier='TIER3_FINAL_HOLDOUT',
                        task=fit['task'],
                        test_loss=loss,
                        metrics=metrics,
                        model_sha256=fit['model_sha256'],
                        test_rows=len(ty),
                        test_predictions=np.asarray(pred).tolist(),
                    )
                    ev.write('outcome', out)
            unique_outcomes[mkey] = out
        compact = {k: v for k, v in unique_outcomes[mkey].items() if k != 'test_predictions'}
        records.append(dict(sel, model_key=mkey, **compact))

    final_results = dict(
        schema='main-final-results-v1',
        protocol_sha256=digest(protocol),
        readiness_sha256=_sha_file(destination / 'readiness.json'),
        distinct_models=len(unique_outcomes),
        records=records,
    )
    atomic_json(destination / 'final_results.json', final_results)

    # Primary crossed + model-conditional bootstrap analysis at largest frozen checkpoint
    max_cp = int(protocol['checkpoints'][-1])
    pids = list(protocol['partition_ids'])
    oids = list(protocol['optimizer_ids'])
    mids = list(protocol['model_schedule_ids'])
    margins = protocol.get('practical_margins_by_dataset', {})
    boot_resamples = int(protocol.get('bootstrap_resamples', 1000))

    raw_task_inferences = {}
    task_details = {}
    for ds in protocol['datasets']:
        bundle = outer_dev_bundles[ds]
        metadata = bundle.metadata['identity']['metadata']
        task = metadata['task']
        chronological = bool(metadata.get('chronological', False))
        if ds not in final_arrays:
            final_arrays[ds] = _open_tier3_final_arrays(bundle, destination, protocol, readiness)
        tx, ty, _ = final_arrays[ds]

        # Build P x O x M paired contrast matrix (Sequential_CCD_GP - Planned_CCD)
        lookup = {}
        for r in records:
            if (r['dataset'] == ds and r['tier'] == 'primary'
                    and r['checkpoint'] == max_cp and r['status'] == 'OBSERVED'):
                lookup[(r['partition_id'], r['optimizer_id'], r['model_schedule_id'], r['method_id'])] = r

        mat = np.empty((len(pids), len(oids), len(mids)), dtype=float)
        preds_a, preds_p = [], []
        planned_losses = []
        for pi, p in enumerate(pids):
            for oi, o in enumerate(oids):
                for mi, m in enumerate(mids):
                    ra = lookup[(p, o, m, 'Sequential_CCD_GP')]
                    rp = lookup[(p, o, m, 'Planned_CCD')]
                    mat[pi, oi, mi] = float(ra['test_loss'] - rp['test_loss'])
                    planned_losses.append(float(rp['test_loss']))
                    preds_a.append(unique_outcomes[ra['model_key']]['test_predictions'])
                    preds_p.append(unique_outcomes[rp['model_key']]['test_predictions'])

        crossed = crossed_anova_decomposition(mat)
        block_size = 24 if chronological and len(ty) >= 48 else 1
        groups = None
        if not chronological:
            uniq, inv = np.unique(tx, axis=0, return_inverse=True)
            if len(uniq) < len(tx):
                groups = inv
        fin_boot = paired_final_sample_bootstrap(
            ty, np.asarray(preds_a), np.asarray(preds_p),
            task=task, block_size=block_size, groups=groups,
            resamples=boot_resamples, seed=int(protocol['master_seed']) + 77,
        )
        if ds in margins:
            margin = float(margins[ds])
        elif task == 'classification':
            margin = 0.005
        else:
            # Never derive practical margins from final outcomes; use frozen development baseline only.
            base_sum = json.loads((destination / 'baselines_summary.json').read_text(encoding='utf-8'))
            dev_losses = [
                float(p_rec['baselines']['Baseline_Calibrated_XGB']['loss'])
                for p_rec in base_sum['datasets'][ds].values()
            ]
            margin = 0.01 * float(np.mean(dev_losses))
        inf = combined_task_inference(crossed, fin_boot, practical_margin=margin)
        raw_task_inferences[ds] = inf
        task_details[ds] = dict(crossed=crossed, final_sample_bootstrap=fin_boot)

    holm_primary = apply_primary_family_holm(raw_task_inferences)
    analysis = dict(
        schema='main-final-analysis-v1',
        protocol_sha256=digest(protocol),
        final_results_sha256=_sha_file(destination / 'final_results.json'),
        primary_checkpoint=max_cp,
        primary_contrast='Sequential_CCD_GP minus Planned_CCD (negative favors GP)',
        primary_family_holm=holm_primary,
        task_details=task_details,
    )
    atomic_json(destination / 'final_analysis.json', analysis)
    return analysis

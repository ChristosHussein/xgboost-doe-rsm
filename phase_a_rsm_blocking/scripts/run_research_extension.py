"""Prepare, run, plan, and verify the development-only research extension pilot."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'phase_a_rsm_blocking'
sys.path.insert(0, str(PACKAGE))

from extended.campaign_freeze import (
    REQUIREMENTS_FILES,
    build_source_manifest,
    collect_extension_source_files,
    freeze_campaign_source,
    package_versions as _package_versions,
    sha_file,
)
from extended.common import atomic_json, digest, exclusive_run
from extended.session import (configure, checkpoint_boundary, finish_session,
    OperatorPauseRequested, GlobalBudgetStopRequested, SessionBudgetReached)

EXIT_ROLLOVER, EXIT_PAUSE, EXIT_BUDGET = 75, 76, 77
PROTOCOL_VERSION = 'research-extension-pilot-v1'
REAL_TASKS = ['abalone', 'bike_sharing', 'qsar_biodegradation']
PILOT_PACKAGES = ('numpy', 'scipy', 'scikit-learn', 'xgboost', 'optuna', 'pandas', 'threadpoolctl')


def source_files() -> list[str]:
    """Freeze all scientific extension modules and their local src dependencies."""
    return collect_extension_source_files(ROOT, [
        'phase_a_rsm_blocking/scripts/run_research_extension.py',
        'phase_a_rsm_blocking/scripts/supervise_research_extension.py',
    ])


def package_versions() -> dict:
    return _package_versions(PILOT_PACKAGES)


def protocol(mode: str, device: str, profile: str = 'pilot') -> dict:
    valid_profiles = ('pilot', 'runtime_probe', 'magic_pilot', 'magic_runtime_probe')
    if profile not in valid_profiles or (profile != 'pilot' and mode != 'pilot'):
        raise ValueError('Non-default pilot profiles require pilot mode')
    smoke = mode == 'smoke'
    datasets = ['synthetic_fixture'] if smoke else (
        ['magic_gamma_telescope'] if profile.startswith('magic_') else REAL_TASKS
    )
    result = dict(version=PROTOCOL_VERSION, mode=mode, master_seed=812731,
        datasets=datasets,
        folds=2 if smoke else 5, partition_ids=[0] if smoke else [0, 1],
        temporal_train_fractions={'0':0.8} if smoke else {'0':0.6,'1':0.8},
        optimizer_ids=[0, 1] if smoke else [0, 1, 2, 3],
        model_schedule_ids=[0, 1], initialization='ccd',
        methods=['Planned_CCD', 'Sequential_CCD_GP'], initial_evaluations=28,
        checkpoints=[28, 30] if smoke else [28, 56],
        capacity_grid=[12, 20] if smoke else [100, 300, 600],
        device=device, fit_threads=1 if smoke else 4,
        timing=dict(enabled=True, warmup=5, calls=10, scope='FROZEN_ENGINEERING_ONLY'),
        smoke_tree_limit=20 if smoke else None,
        use='SYNTHETIC_DEVELOPMENT_ONLY' if smoke else 'DEVELOPMENT_SEARCH_POOL_ONLY')
    if profile in ('runtime_probe', 'magic_runtime_probe'):
        result.update(partition_ids=[0], optimizer_ids=[4, 5], model_schedule_ids=[0],
            checkpoints=[28, 56, 112], temporal_train_fractions={'0':0.8},
            use='RUNTIME_PROBE_DEVELOPMENT_ONLY')
    return result


def source_manifest() -> dict:
    return build_source_manifest(ROOT, source_files())


def freeze_source(output: Path, selected_protocol: dict, *, resume: bool) -> dict:
    return freeze_campaign_source(
        ROOT,
        output,
        selected_protocol,
        source_manifest(),
        resume=resume,
        packages=package_versions(),
        mismatch_message='Existing pilot requires --resume with the exact frozen source, requirements, protocol, and environment',
        empty_dir_message='New pilot requires a fresh output directory',
    )


def synthetic_bundle(output: Path):
    """Small deterministic fixture; no network, cache, or real access registry."""
    from extended.holdout import DevelopmentData
    rng = np.random.default_rng(812731)
    x = rng.normal(size=(120, 6)).astype(np.float64)
    y = (1.5*x[:, 0] - .7*x[:, 1] + .25*x[:, 2]**2 + rng.normal(0, .2, len(x))).astype(np.float64)
    row_ids = np.arange(len(y), dtype=np.int64)
    path = output / 'synthetic_development.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            saved = (data['x'], data['y'], data['row_ids'])
        if not (np.array_equal(saved[0], x) and np.array_equal(saved[1], y) and np.array_equal(saved[2], row_ids)):
            raise ValueError('Synthetic fixture differs from the frozen fixture')
    else:
        np.savez_compressed(path, x=x, y=y, row_ids=row_ids)
    metadata = {'identity': {'metadata': {'dataset':'synthetic_fixture','task':'regression',
        'features':[f'x{i}' for i in range(x.shape[1])], 'categorical_features':[],
        'split_policy':'random', 'prior_use':'SYNTHETIC_FIXTURE'}},
        'exposure_history':'SYNTHETIC_FIXTURE'}
    manifest = dict(identity=dict(dataset='synthetic_fixture', source_sha256=sha_file(path)),
        files={'synthetic_development.npz':sha_file(path)})
    manifest_path = output/'synthetic_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Synthetic data manifest changed')
    if not manifest_path.exists():
        atomic_json(manifest_path, manifest)
    x.setflags(write=False); y.setflags(write=False); row_ids.setflags(write=False)
    return DevelopmentData(x,y,row_ids,output,digest(manifest),metadata)


def prepare(args, selected_protocol):
    checkpoint_boundary()
    if args.mode == 'smoke':
        bundle = synthetic_bundle(args.output_dir)
        prepared = {'synthetic_fixture': dict(manifest_sha256=bundle.manifest_sha256,
            rows=len(bundle.y), source_sha256=sha_file(args.output_dir/'synthetic_development.npz'),
            use='SYNTHETIC_DEVELOPMENT_ONLY')}
    else:
        from extended.fresh_data import prepare_task
        prepared = {}
        for name in selected_protocol['datasets']:
            checkpoint_boundary()
            manifest = prepare_task(name, args.cache, args.access_registry, download=args.download)
            prepared[name] = dict(manifest_sha256=digest(manifest), metadata=manifest.get('identity',{}).get('metadata',{}),
                                  dataset_manifest=manifest)
    receipt = dict(protocol_sha256=digest(selected_protocol), prepared=prepared,
                   completed_at_utc=datetime.now(timezone.utc).isoformat())
    path = args.output_dir/'prepare_receipt.json'
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'))
        if old != receipt and not args.resume:
            raise ValueError('Preparation receipt already exists; use --resume')
        # Timestamp may differ on replay; saved receipt is the authority.
        if old.get('protocol_sha256') != receipt['protocol_sha256'] or old.get('prepared') != receipt['prepared']:
            raise ValueError('Prepared source identity changed')
        return old
    atomic_json(path, receipt)
    return receipt


def load_bundles(args, selected_protocol=None):
    if args.mode == 'smoke':
        return {'synthetic_fixture': synthetic_bundle(args.output_dir)}
    from extended.fresh_data import load_search_pool
    tasks = selected_protocol['datasets'] if selected_protocol is not None else REAL_TASKS
    return {name: load_search_pool(name, args.cache, args.access_registry) for name in tasks}


def data_contract(bundles, selected_protocol, output):
    from extended.extension_search import _array_hash
    datasets={}
    for name,bundle in bundles.items():
        metadata=bundle.metadata['identity']['metadata']
        datasets[name]=dict(manifest_sha256=bundle.manifest_sha256,
            x_sha256=_array_hash(bundle.x),
            y_sha256=_array_hash(bundle.y),
            row_ids_sha256=_array_hash(bundle.row_ids),
            source_metadata=metadata)
    return dict(protocol=selected_protocol, protocol_sha256=digest(selected_protocol),
                source_freeze_sha256=sha_file(output/'source_freeze.json'),
                source_archive_sha256=sha_file(output/'source_snapshot.zip'),
                measurement_definitions={
                    'cv_loss':dict(field='fold_scores -> val_loss',unit='RMSE or 1 - macro F1',derivation='Arithmetic mean across the declared common folds.'),
                    'pilot_assessment_loss':dict(field='assessment.assessment_loss',unit='RMSE or 1 - macro F1',derivation='Single internal pilot-development assessment partition; not main assessment or final.'),
                    'paired_checkpoint_contrast':dict(field='planning_report.crossed_assessment[].paired_cells[].adaptive_minus_planned',unit='RMSE or macro-F1 loss',derivation='Sequential_CCD_GP assessment loss minus Planned_CCD assessment loss at the same dataset, partition, optimizer, model schedule, and checkpoint.'),
                    'fit_counts':dict(fields=['actual_model_fits','logical_model_fits','physical_model_fits'],unit='fits',derivation='Captured by the search engine; physical cache reuse remains distinct from logical charged work.'),
                    'elapsed_costs':dict(fields=['elapsed_seconds','proposal_elapsed_seconds','assessment.elapsed_seconds'],unit='seconds',derivation='Measured wall-clock durations captured by the worker.'),
                    'crossed_spread':dict(fields=['optimizer_mean_sd_conditional_on_sampled_models','model_mean_sd_conditional_on_sampled_optimizers','interaction_residual_rms'],unit='RMSE or macro-F1 loss',derivation='Descriptive crossed decomposition of the matched pilot contrast matrix; not an independent variance-component estimate.'),
                    'partition_overlap':dict(field='protocol.temporal_train_fractions',unit='fraction of search-pool rows used for training',derivation=('For chronological tasks, partition 0 uses the 0.8 training fraction; assessment follows within the search pool.' if selected_protocol['use']=='RUNTIME_PROBE_DEVELOPMENT_ONLY' else 'For chronological tasks, partition 0 and 1 use expanding windows of 0.6 and 0.8 for real pilots (0.8 for the single smoke partition); these are overlapping sensitivity windows, not independent partitions. Assessment follows each window within its search pool.')),
                },
                datasets=datasets)


def run_pilot(args, selected_protocol):
    receipt_path=args.output_dir/'prepare_receipt.json'
    if not receipt_path.is_file():
        raise ValueError('Run --stage prepare before --stage pilot')
    receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
    if receipt['protocol_sha256'] != digest(selected_protocol):
        raise ValueError('Preparation and pilot protocols differ')
    bundles=load_bundles(args, selected_protocol)
    contract=data_contract(bundles,selected_protocol,args.output_dir)
    contract_path=args.output_dir/'measurement_contract.json'
    if contract_path.exists():
        old=json.loads(contract_path.read_text(encoding='utf-8'))
        if old != contract:
            raise ValueError('Resume data, source, or protocol contract differs')
        if not args.resume:
            raise FileExistsError('Existing pilot requires --resume')
    else:
        atomic_json(contract_path,contract)
    from extended.extension_search import run_pilot_dataset
    summaries=[]
    for name,bundle in bundles.items():
        checkpoint_boundary()
        summaries.append(run_pilot_dataset(bundle, selected_protocol, args.output_dir,
                                           resume=args.resume))
    result=dict(schema=PROTOCOL_VERSION,status='PILOT_RUNNABLE',datasets=summaries,
                final_outcomes_used=False,main_assessment_used=False,
                completed_at_utc=datetime.now(timezone.utc).isoformat())
    path=args.output_dir/'pilot_run.json'
    if path.exists() and json.loads(path.read_text()) != result and not args.resume:
        raise ValueError('Existing pilot summary requires --resume')
    atomic_json(path,result)
    return result


def plan(args, selected_protocol):
    from extended.extension_planning import summarize_pilot
    return summarize_pilot(args.output_dir, selected_protocol)


def verify(args, selected_protocol):
    contract_path=args.output_dir/'measurement_contract.json'
    run_path=args.output_dir/'pilot_run.json'
    plan_path=args.output_dir/'planning_report.json'
    for path in (contract_path,run_path,plan_path):
        if not path.is_file():
            raise ValueError(f'Required completed stage is missing: {path.name}')
    contract=json.loads(contract_path.read_text())
    if contract['protocol_sha256'] != digest(selected_protocol):
        raise ValueError('Verification protocol differs from the frozen measurement contract')
    report=json.loads(plan_path.read_text())
    if report.get('status') != 'MAIN_NOT_READY' or report.get('readiness') != 'UNRESOLVED':
        raise ValueError('Pilot planning must keep downstream readiness unresolved')
    from extended.extension_planning import reconstruct_pilot
    reconstructed=reconstruct_pilot(args.output_dir, selected_protocol)
    if reconstructed != report:
        raise ValueError('Saved planning report differs from reconstructed pilot evidence')
    pilot=json.loads(run_path.read_text(encoding='utf-8'))
    if pilot.get('schema') != PROTOCOL_VERSION or pilot.get('status') != 'PILOT_RUNNABLE':
        raise ValueError('Pilot run receipt has unexpected schema or status')
    persisted=[]
    for dataset_id in selected_protocol['datasets']:
        persisted.append(json.loads((args.output_dir/dataset_id/'pilot_summary.json').read_text(encoding='utf-8')))
    if pilot.get('datasets') != persisted:
        raise ValueError('Pilot run receipt differs from durable per-dataset summaries')
    result=dict(status='PILOT_VERIFIED', readiness='MAIN_NOT_READY',
        protocol_sha256=contract['protocol_sha256'], planning_report_sha256=sha_file(plan_path),
        final_outcomes_used=False, main_assessment_used=False,
        checks=['frozen contract matches','pilot evidence reconstructs','planning report retains unresolved precision/readiness'])
    atomic_json(args.output_dir/'verification.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','pilot','plan','verify'],required=True)
    parser.add_argument('--mode',choices=['smoke','pilot'],required=True)
    parser.add_argument('--profile',choices=['pilot','runtime_probe','magic_pilot','magic_runtime_probe'])
    parser.add_argument('--cache',type=Path,default=ROOT/'data/regression_suite')
    parser.add_argument('--access-registry',type=Path,default=ROOT/'data/prospective_final_access.json')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--download',action='store_true',help='Allow source downloads during the designated prepare stage only')
    parser.add_argument('--pause-file',type=Path)
    parser.add_argument('--budget-stop-file',type=Path)
    parser.add_argument('--run-hours',type=float,help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.stage != 'prepare' and args.download:
        parser.error('--download is only valid with --stage prepare')
    if args.mode == 'smoke' and args.download:
        parser.error('Synthetic smoke never downloads sources')
    args.output_dir=args.output_dir.resolve()
    saved_freeze=args.output_dir/'source_freeze.json'
    saved_profile=None
    if args.resume and saved_freeze.exists():
        saved=json.loads(saved_freeze.read_text(encoding='utf-8'))['protocol']
        is_magic = saved.get('datasets') == ['magic_gamma_telescope']
        is_probe = saved.get('use') == 'RUNTIME_PROBE_DEVELOPMENT_ONLY'
        saved_profile = ('magic_runtime_probe' if is_probe else 'magic_pilot') if is_magic else ('runtime_probe' if is_probe else 'pilot')
    selected_protocol=protocol(args.mode,args.device,args.profile or saved_profile or 'pilot')
    try:
        with exclusive_run(args.output_dir):
            freeze_source(args.output_dir,selected_protocol,resume=args.resume)
            session=configure(args.run_hours,args.output_dir,pause_file=args.pause_file,budget_stop_file=args.budget_stop_file)
            session.activate(); checkpoint_boundary()
            if args.stage=='prepare': result=prepare(args,selected_protocol)
            elif args.stage=='pilot': result=run_pilot(args,selected_protocol)
            elif args.stage=='plan': result=plan(args,selected_protocol)
            else: result=verify(args,selected_protocol)
            checkpoint_boundary(); finish_session('COMPLETED')
        paths={'prepare':'prepare_receipt.json','pilot':'pilot_run.json',
               'plan':'planning_report.json','verify':'verification.json'}
        print(json.dumps(dict(stage=args.stage,status=result.get('status','PREPARED'),
            output=str(args.output_dir/paths[args.stage]),datasets=len(selected_protocol['datasets'])),indent=2))
        return 0
    except SessionBudgetReached:
        finish_session('PAUSED'); return EXIT_ROLLOVER
    except OperatorPauseRequested:
        finish_session('PAUSED'); return EXIT_PAUSE
    except GlobalBudgetStopRequested:
        finish_session('PAUSED'); return EXIT_BUDGET

if __name__=='__main__':
    raise SystemExit(main())

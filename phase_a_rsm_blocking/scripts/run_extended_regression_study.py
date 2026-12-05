"""Prospective regression campaign: explicit preparation, calibration and search.

Never writes into the historical result directories. See --help for stages.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import platform
import os
from importlib.metadata import version
import sys
import time
import subprocess
import zipfile
import xgboost as xgb

import numpy as np
import optuna
from sklearn.model_selection import train_test_split,GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'phase_a_rsm_blocking'))
from src.datasets_registry import load_dataset, DATASETS
from extended.common import atomic_json, digest, exclusive_run, RunEvidence, seed_for,timed_cases
from extended.models import (fccd, sequential_core, canonical, decode, development_evaluation,
                             gp_proposal, surface_candidates, fit_model, profile_booster, rmse,
                             space_filling, choose_observed,initial_design,replication_schedule)
from extended.final import final_evaluation,prepare_models
from extended.analysis import analyse
from extended.session import (configure, checkpoint_boundary, finish_session,
                              SessionBudgetReached, OperatorPauseRequested, GlobalBudgetStopRequested)
from extended.holdout import prepare_holdout, load_development, DevelopmentData,bind_access_policy,assert_development_unopened
from extended.tasks import load_task, TASKS,group_ids
from extended.responses import collect_response_checks
from extended.timing import run_timing_sessions
from extended.explanations import collect_simulations
from extended.planning import assess_development

METHODS = ['Planned_CCD', 'Sequential_CCD_GP', 'Maximin_LHS', 'TPE_SingleObj', 'MO_TPE', 'Constrained_TPE', 'Random_Search']


def read(path):
    return json.loads(Path(path).read_text())


def source_hashes():
    paths = [Path(__file__), *sorted((ROOT/'phase_a_rsm_blocking'/'extended').rglob('*.py')),
             ROOT/'phase_a_rsm_blocking/scripts/profile_extended_models.py',
             ROOT/'phase_a_rsm_blocking/scripts/run_followup_campaign.py',ROOT/'tasks/prospective-measurements.md',
             ROOT/'phase_a_rsm_blocking/src/datasets_registry.py',ROOT/'phase_a_rsm_blocking/src/__init__.py',
             ROOT/'phase_b_sequential_xai/xgb_doe_xai/xai.py',ROOT/'AGENTS.md']
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in paths}


def plan(args, datasets):
    accelerator = None
    if args.device == 'cuda':
        if not xgb.build_info().get('USE_CUDA'):
            raise RuntimeError('Installed XGBoost has no CUDA support')
        probe = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                               text=True, capture_output=True, check=True)
        accelerator = probe.stdout.strip()
        if not accelerator:
            raise RuntimeError('No CUDA accelerator was identified')
    processor=platform.processor()
    if sys.platform=='win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            processor=winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    return dict(version='prospective-study-v4', mode=args.mode, device=args.device,
        holdout_manifests={name:data['holdout_manifest_sha256'] for name,data in datasets.items()},
        final_access='Separate explicit final stage; persistent one-campaign source consumption registry',
        accelerator=accelerator,
        dependencies={name:version(name) for name in ['numpy', 'scipy', 'scikit-learn', 'xgboost', 'optuna', 'pandas']},
        platform=platform.platform(), processor=processor,
        numerical_thread_environment={key:os.environ.get(key) for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        measurement_map='tasks/prospective-measurements.md',
        primary_family=dict(tasks=['airfoil','spambase','bank_marketing'],methods=['Planned_CCD','Sequential_CCD_GP'],
            budgets=['fixed_fits','time_100'],policy='accuracy',multiplicity='Holm separately for difference and each equivalence margin'),
        master_seed=621033 if args.mode=='full' else 621031, datasets=datasets, splits=args.n_splits, seeds=args.n_seeds,
        planning_report=args.planning_evidence,
        response_checks=dict(global_points=8 if args.mode=='smoke' else 32,local_points=16,
                             replicates=2),
        simulation_controls=dict(repeats=1 if args.mode=='smoke' else 10,
                                 sensitivity_samples=256 if args.mode=='smoke' else 4096),
        folds=args.folds, search_fit_budget=args.budget, methods=args.methods,
        initial_evaluations=args.initial_evaluations,offcentre_repeats=args.offcentre_repeats,
        configuration_evaluations=args.budget//args.folds,
        acquisition='GP EI with posterior-mean incumbent and latent uncertainty; all replicate observations retained',
        primary_comparison=['Planned_CCD','Sequential_CCD_GP'],
        all_timed_methods=args.all_timed_methods,test_incumbent_curves=args.test_incumbent_curves,
        selection='Common observed-point accuracy and rectangle compromise; constraints apply to both policies',
        fit_accounting='search_fits counts logical folds; physical_search_fits counts uncached model fits; shared initialization is charged equally',
        baseline_methods=['Baseline_Default_XGB','Baseline_Calibrated_XGB','Baseline_Linear'],
        baseline_capacity='untuned XGBoost uses 100 trees in full mode, independently of calibrated search capacity',
        bounds=dict(learning_rate=[.05, .30], depth=[3, 9], subsample=[.5, 1], reg_lambda=[.1, 10]),
        capacity_grid=[2, 4] if args.mode == 'smoke' else [100, 300, 600],
        capacity_rule='smallest capacity within 1% relative RMSE or 0.005 absolute classification loss of the largest-capacity low-rate score',
        selection_policies=['accuracy', 'compromise'],
        postsearch_confirmation='two candidates times nuisance folds per method, separate from search budget',
        split='Persistent final holdout; all repeated partitions/CV inside remaining development data; group/chronological policies recorded per task',
        inference='split-level paired means; overlapping partitions limit external inference',
        stochastic_variance='combined search/model variation, not pure optimizer variation',
        equivalence='1% primary, 0.5% secondary of development default baseline; never test-derived',
        time_comparison='separate real time-budgeted searches; convergence curves use development histories',
        time_fractions=args.time_fractions, time_max_coordinates=10000,
        timed_selection='common observed-point accuracy and rectangle compromise for every arm',
        timed_overrun='One complete-fold evaluation may overrun; ineligible for selection if it finishes after deadline; actual cost retained',
        timing=dict(warmups=2 if args.mode == 'smoke' else 100,
                    calls=5 if args.mode == 'smoke' else 500,
                    sessions=2 if args.mode=='smoke' else 3,min_gap_seconds=0 if args.mode=='smoke' else 600,
                    operation='fresh single-row DMatrix plus CPU prediction, nthread=1'),
        sources=source_hashes())


def partition(x, y, dataset, split, master,task=None):
    seed = seed_for(master, dataset, split)
    ids = np.arange(len(y))
    task=task or {}
    groups=group_ids(x,task)
    if groups is not None:
        development,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(x,y,groups))
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(x[development],y[development],groups[development]))
        train,validation=development[a],development[b]
    elif task.get('split_policy')=='chronological_final':
        boundary=int(len(ids)*np.random.default_rng(seed).uniform(.65,.95))
        development,test=ids[:boundary],ids[boundary:]
        train,validation=np.split(development,[int(len(development)*.75)])
    else:
        labels=y if task.get('task')=='classification' else None
        development, test = train_test_split(ids, test_size=.2, random_state=seed,stratify=labels)
        train, validation = train_test_split(development, test_size=.25, random_state=seed,
            stratify=y[development] if labels is not None else None)
    return dict(seed=seed, train=train, validation=validation, development=development, test=test)


def evaluate(x, y, coordinate, protocol, seed, split_seed, trees,*,dataset):
    return development_evaluation(x, y, coordinate, folds=protocol['folds'],
        split_seed=split_seed, model_seed=seed, trees=trees, device=protocol['device'],
        warmup=protocol['timing']['warmups'], calls=protocol['timing']['calls'],task=protocol['datasets'][dataset],
        timing_panel=np.asarray(protocol['datasets'][dataset]['latency_panel']))


def calibration(x, y, dataset, split, partitions, protocol, destination, resume):
    """Capacity and baseline scale use only this outer split's development rows."""
    directory = destination/dataset/f'split_{split:02d}'/'calibration'
    with exclusive_run(directory):
        store = RunEvidence(directory, protocol, [dataset, split, 'calibration'], resume=resume)
        records = store.evaluations()
        for trees in protocol['capacity_grid']:
            for rate in [-1., 1.]:
                index = protocol['capacity_grid'].index(trees)*2+int(rate == 1)
                if index < len(records):
                    continue
                checkpoint_boundary()
                row = evaluate(x[partitions['development']], y[partitions['development']],
                    [rate, 0, 1, 0], protocol,
                    seed_for(protocol['master_seed'], dataset, split, stream=2), partitions['seed'], trees,dataset=dataset)
                row.update(trees=trees, rate_code=rate)
                store.write(f'evaluation_{index:06d}', row); records.append(row)
        largest = next(r['val_loss'] for r in records if r['trees'] == max(protocol['capacity_grid']) and r['rate_code'] == -1)
        tolerance=.005 if protocol['datasets'][dataset].get('task')=='classification' else .01*largest
        trees = min(r['trees'] for r in records if r['rate_code'] == -1 and r['val_loss'] <= largest+tolerance)
        selected = [r for r in records if r['trees'] == trees]
        result = dict(trees=trees, latency_cap_us=float(np.median([r['latency_us'] for r in selected])),
            reference_loss=float(2*max(r['val_loss'] for r in records)),
            reference_latency=float(2*max(r['latency_us'] for r in records)),
            baseline_development_loss=next(r['val_loss'] for r in records if r['trees'] == min(protocol['capacity_grid']) and r['rate_code'] == 1),
            capacity_adequacy='relative to tested grid only; no absolute convergence guarantee')
        store.write('summary', result)
        return result


def selection_score(record, capacity):
    return max(0., capacity['reference_loss']-record['val_loss'])*max(0., capacity['reference_latency']-record['latency_us'])


def search(x, y, dataset, split, inner, method, partitions, protocol, capacity, destination, resume,
           *, time_limit=None, method_id=None):
    method_id = method_id or method
    directory = destination/dataset/f'split_{split:02d}'/f'seed_{inner:02d}'/method_id
    identity = dict(protocol=protocol, calibration=capacity)
    if time_limit is not None:
        identity['time_limit_seconds'] = time_limit
    with exclusive_run(directory):
        store = RunEvidence(directory, identity, [dataset, split, inner, method_id], resume=resume)
        records = store.evaluations()
        if (directory/'selection.json').exists():
            if time_limit is None and len(records)*protocol['folds'] != protocol['search_fit_budget']:
                raise ValueError('Completed selection has an incomplete evaluation ledger')
            return store.read('selection')
        setup_started = time.perf_counter()
        optimizer_seed = seed_for(protocol['master_seed'], dataset, split, inner, 1)
        model_seed = seed_for(protocol['master_seed'], dataset, split, inner, 2)
        order_seed = seed_for(protocol['master_seed'], dataset, split, inner, 3)
        rng = np.random.default_rng(order_seed)
        repeats=replication_schedule(protocol['configuration_evaluations'],protocol['offcentre_repeats'],
                                    seed=order_seed,initial=protocol['initial_evaluations'])
        if method in {'Planned_CCD','Sequential_CCD_GP'}:
            design = initial_design(protocol['initial_evaluations'])*rng.choice([-1.,1.],4)
            design = design[rng.permutation(len(design))]
            if method=='Planned_CCD':
                added=space_filling(protocol['configuration_evaluations']-len(design)-len(repeats),seed=optimizer_seed,exclude=design)
                points=list(design);j=0
                for i in range(len(design),protocol['configuration_evaluations']):
                    if i in repeats:
                        points.append(np.asarray(repeats[i]))
                    else:
                        points.append(added[j]);j+=1
                design=np.asarray(points)
        elif method=='Maximin_LHS':
            design=space_filling(protocol['configuration_evaluations'],seed=optimizer_seed)
        else:
            design = []
        if method == 'Random_Search':
            sampler = optuna.samplers.RandomSampler(seed=optimizer_seed)
        else:
            sampler = optuna.samplers.TPESampler(seed=optimizer_seed,n_startup_trials=10)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(directions=['minimize', 'minimize'] if method == 'MO_TPE' else ['minimize'], sampler=sampler)
        coordinates = protocol['search_fit_budget']//protocol['folds'] if time_limit is None else protocol['time_max_coordinates']
        history = []
        cumulative = 0.
        last_accounted = setup_started
        for index in range(coordinates):
            if time_limit is not None and cumulative >= time_limit:
                break
            checkpoint_boundary()
            if index>=len(records) and time_limit is not None and cumulative+(time.perf_counter()-last_accounted)>=time_limit:
                cumulative+=time.perf_counter()-last_accounted
                break
            started = time.perf_counter()
            trial = None
            if method in {'Planned_CCD','Maximin_LHS'} and index==len(design):
                design=np.vstack([design,space_filling(28,seed=optimizer_seed+index,exclude=design)])
            if method=='Sequential_CCD_GP' and index in repeats:
                point=np.asarray(repeats[index])
            elif index < len(design):
                point = design[index]
            elif method == 'Sequential_CCD_GP':
                point = gp_proposal(history, seed=optimizer_seed+index)
            else:
                trial = study.ask()
                point = canonical([trial.suggest_float('rate_code', -1, 1),
                    (trial.suggest_int('depth', 3, 9)-6)/3,
                    trial.suggest_float('subsample_code', -1, 1), trial.suggest_float('lambda_code', -1, 1)])
            if index < len(records):
                row = records[index]
                if row['coded'] != canonical(point).tolist():
                    raise ValueError('Resume proposal replay differs from its saved observation')
            else:
                physical_fits=protocol['folds']
                shared_cache_hit=False
                if time_limit is None and method in {'Planned_CCD','Sequential_CCD_GP'} and (index<protocol['initial_evaluations'] or index in repeats):
                    shared_directory=directory.parent/'shared_design'
                    with exclusive_run(shared_directory):
                        shared=RunEvidence(shared_directory,identity,[dataset,split,inner,'shared_design'],
                                           resume=(shared_directory/'identity.json').exists())
                        shared_name=f'evaluation_{index:06d}'
                        if (shared_directory/(shared_name+'.json')).exists():
                            row=shared.read(shared_name)
                            shared_cache_hit=True
                            if row['coded']!=canonical(point).tolist():
                                raise ValueError('Shared initial coordinates differ')
                        else:
                            row=evaluate(x[partitions['development']],y[partitions['development']],point,protocol,
                                int(np.random.SeedSequence([model_seed,index]).generate_state(1)[0]),
                                partitions['seed'],capacity['trees'],dataset=dataset)
                            shared.write(shared_name,row)
                        row=dict(row)
                        physical_fits=0  # Physical initial fits belong to the shared ledger.
                else:
                    row = evaluate(x[partitions['development']], y[partitions['development']], point,
                        protocol, int(np.random.SeedSequence([model_seed, index]).generate_state(1)[0]),
                        partitions['seed'], capacity['trees'],dataset=dataset)
                now=time.perf_counter()
                elapsed = now-last_accounted
                last_accounted=now
                if shared_cache_hit:
                    elapsed+=row['elapsed_seconds']
                cumulative += elapsed
                row.update(eval_index=(index+1)*protocol['folds'], coordinate_index=index,
                    logical_model_fits=protocol['folds'],actual_model_fits=physical_fits,
                    cumulative_wall_clock_sec=cumulative, optimizer_seed=optimizer_seed,
                    split_seed=partitions['seed'], model_seed=model_seed,
                    incumbent_best_val_loss=min([r['val_loss'] for r in history]+[row['val_loss']]))
                row['eligible_within_time_budget'] = time_limit is None or cumulative <= time_limit
                store.write(f'evaluation_{index:06d}', row)
            cumulative = row['cumulative_wall_clock_sec']
            history.append(row)
            if trial is not None:
                if method == 'Constrained_TPE':
                    trial.set_constraint('latency_us', row['latency_us']-capacity['latency_cap_us'])
                study.tell(trial, [row['val_loss'], row['latency_us']] if method == 'MO_TPE' else row['val_loss'])
        selection_started = time.perf_counter()
        eligible_history = [r for r in history if r.get('eligible_within_time_budget', True)]
        if time_limit is not None and cumulative < time_limit:
            raise RuntimeError('Timed search hit the declared proposal safeguard before its deadline')
        proposals=choose_observed(history,method,capacity)
        physical_search_seconds=time.perf_counter()-setup_started
        selection_seconds = time.perf_counter()-selection_started
        confirmed = {}
        for index, (policy, point) in enumerate(proposals.items()):
            checkpoint_boundary()
            name = 'confirmation_'+policy
            if (directory/(name+'.json')).exists():
                confirmed[policy] = store.read(name)
            elif point is None:
                confirmed[policy] = dict(status='NO_FEASIBLE_SELECTION', coded=None)
                store.write(name, confirmed[policy])
            else:
                confirmed[policy] = evaluate(x[partitions['development']], y[partitions['development']],
                    point, protocol, int(np.random.SeedSequence([model_seed, 10000+index]).generate_state(1)[0]),
                    partitions['seed'], capacity['trees'],dataset=dataset)
                store.write(name, confirmed[policy])
        result = dict(method=method_id, base_method=method, dataset=dataset, split_id=split, seed_id=inner,
            budget_kind='fixed_fits' if time_limit is None else 'wall_clock', time_limit_seconds=time_limit,
            eligible_coordinates=len(eligible_history), overrun_seconds=max(0., cumulative-time_limit) if time_limit is not None else 0.,
            initial_design_complete=(len(eligible_history)>=protocol['initial_evaluations']) if method in {'Planned_CCD','Sequential_CCD_GP'} else None,
            eligible_adaptive_evaluations=sum(r['coordinate_index']>=protocol['initial_evaluations'] and r['coordinate_index'] not in repeats for r in eligible_history) if method=='Sequential_CCD_GP' else None,
            split_seed=partitions['seed'], optimizer_seed=optimizer_seed, model_seed=model_seed,
            search_seconds=cumulative+selection_seconds,
            selection_proposal_seconds=selection_seconds,
            search_fits=sum(r['logical_model_fits'] for r in history),
            physical_search_fits=sum(r['actual_model_fits'] for r in history),
            physical_process_search_seconds=physical_search_seconds,
            confirmation_fits=sum(r.get('actual_model_fits', 0) for r in confirmed.values()),
            proposals=proposals, confirmations=confirmed, trees=capacity['trees'],
            selection_frozen=True, test_outcomes_used=False)
        store.write('selection', result)
        return result


def timed_searches(arrays, protocol, destination, resume):
    for dataset, bundle in arrays.items():
        x, y = bundle.x, bundle.y
        for split in range(protocol['splits']):
            parts = partition(x, y, dataset, split, protocol['master_seed'],task=protocol['datasets'][dataset])
            cap_dir = destination/dataset/f'split_{split:02d}'/'calibration'
            from extended.final import load_verified
            cap_identity,cap_records=load_verified(cap_dir)
            if cap_identity['contract_sha256']!=digest(protocol):
                raise ValueError('Timed-search calibration belongs to another campaign')
            capacity=cap_records['summary'];durations=[]
            for inner in range(protocol['seeds']):
                identity,records=load_verified(destination/dataset/f'split_{split:02d}'/f'seed_{inner:02d}'/'Planned_CCD')
                if identity['contract_sha256']!=digest(dict(protocol=protocol,calibration=capacity)) or not records['selection']['selection_frozen']:
                    raise ValueError('Timed-search reference is not a verified frozen planned search')
                durations.append(records['selection']['search_seconds'])
            reference = float(np.mean(durations))
            for inner in range(protocol['seeds']):
                schedule = timed_cases(protocol)
                rng = np.random.default_rng(seed_for(protocol['master_seed'], dataset, split, inner, 6))
                for index in rng.permutation(len(schedule)):
                    method, fraction = schedule[index]
                    method_id = method+f'__time_{round(100*fraction):03d}'
                    result = search(x, y, dataset, split, inner, method, parts, protocol, capacity,
                                    destination, resume, time_limit=fraction*reference, method_id=method_id)
                    print(f'{dataset} split={split} seed={inner} {method_id} fits={result["search_fits"]} eligible={result["eligible_coordinates"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['smoke', 'pilot', 'full'], default='smoke')
    parser.add_argument('--stage', choices=['prepare', 'calibrate', 'search', 'timed', 'responses', 'assessment', 'simulations', 'refit', 'timing', 'readiness', 'final', 'analyse', 'all'], default='all')
    parser.add_argument('--datasets', nargs='+')
    parser.add_argument('--methods',nargs='+',choices=METHODS)
    parser.add_argument('--initial-evaluations',type=int,choices=[20,28],default=28)
    parser.add_argument('--offcentre-repeats',type=int,default=0)
    parser.add_argument('--cache', type=Path, default=ROOT/'data/regression_suite')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--release-final', action='store_true', help='Explicit final outcome access, only with --stage final; permanently records source exposure')
    parser.add_argument('--planning-report',type=Path,help='Verified development-only repeat/budget plan required before full collection')
    parser.add_argument('--access-registry',type=Path,default=ROOT/'data/prospective_final_access.json',
        help='Persistent scientific source-exposure registry; shared by all campaign/cache directories')
    parser.add_argument('--time-fractions',type=float,nargs='*',help='Real timed-search fractions; an explicitly empty list disables timed searches for a bounded pilot')
    parser.add_argument('--all-timed-methods',action='store_true',help='Apply every short diagnostic budget to every method; default short budgets target the matched pair')
    parser.add_argument('--test-incumbent-curves',action='store_true',help='Additional post-freeze final refits for development incumbents; default final assessment covers policy selections')
    parser.add_argument('--run-hours', type=float, help='Pause safely after this execution-session duration; may change on resume')
    parser.add_argument('--shutdown-after-session', action='store_true', help='Windows only: request unforced shutdown after safe pause or normal completion')
    parser.add_argument('--pause-file', type=Path, help='Supervisor-owned operator pause marker checked at safe evaluation boundaries')
    parser.add_argument('--budget-stop-file', type=Path, help='Supervisor-owned global budget stop marker checked at safe evaluation boundaries')
    parser.add_argument('--n-splits', type=int)
    parser.add_argument('--n-seeds', type=int)
    parser.add_argument('--budget', type=int)
    parser.add_argument('--max-rows', type=int, help='Explicitly labelled development pilot subset size; forbidden in full mode')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    if args.stage=='analyse':
        try:
            session = configure(args.run_hours, args.output_dir, args.shutdown_after_session, args.pause_file,
                                args.budget_stop_file)
        except ValueError as error:
            parser.error(str(error))
        session.activate()
        checkpoint_boundary()
        analyse(args.output_dir)
        checkpoint_boundary()
        print('Existing saved observations independently reconstructed against their frozen source archive.')
        return
    args.planning_evidence=read(args.planning_report) if args.planning_report else None
    if args.mode=='full' and args.stage!='prepare':
        if not args.planning_evidence or args.planning_evidence.get('status')!='READY_FOR_MAIN':
            parser.error('Full collection requires a verified development-only --planning-report; final outcomes remain sealed')
    if args.release_final and args.stage != 'final':
        parser.error('--release-final is restricted to the separate final stage')
    if args.stage == 'final' and (not args.release_final or args.mode == 'pilot'):
        parser.error('Final outcomes require --stage final --release-final and are forbidden in real-data pilots')
    try:
        session = configure(args.run_hours, args.output_dir, args.shutdown_after_session, args.pause_file,
                            args.budget_stop_file)
    except ValueError as error:
        parser.error(str(error))
    smoke = args.mode == 'smoke'
    args.methods=args.methods or METHODS
    recommendation=args.planning_evidence['recommendation'] if args.planning_evidence else {}
    args.n_splits = args.n_splits if args.n_splits is not None else recommendation.get('splits',2 if smoke else 6)
    args.n_seeds = args.n_seeds if args.n_seeds is not None else recommendation.get('seeds',2 if smoke else 5)
    if args.mode=='full' and args.planning_evidence:
        recommendation=args.planning_evidence['recommendation']
        if (args.n_splits,args.n_seeds)!=(recommendation['splits'],recommendation['seeds']):
            parser.error('Requested repeat counts differ from the frozen planning recommendation')
    args.time_fractions=args.time_fractions if args.time_fractions is not None else ([.25,1.] if smoke else [.25,.5,.75,1.])
    if any(not 0<f<=2 or not np.isfinite(f) for f in args.time_fractions) or len(set(args.time_fractions))!=len(args.time_fractions):
        parser.error('Time fractions must be distinct, finite and positive, at most twice the reference time')
    args.folds = 2 if smoke else 5
    args.budget = args.budget if args.budget is not None else 56*args.folds
    if min(args.n_splits, args.n_seeds) < (1 if args.mode == 'pilot' else 2) or args.budget%args.folds or args.budget<=args.initial_evaluations*args.folds:
        parser.error('Require positive split/seed counts and complete-fold evaluations beyond the common initial design')
    if args.time_fractions and 'Planned_CCD' not in args.methods:
        parser.error('Timed searches require the Planned_CCD reference arm')
    if args.offcentre_repeats:
        if args.time_fractions or not set(args.methods)<={'Planned_CCD','Sequential_CCD_GP'}:
            parser.error('Replication allocation sensitivity uses fixed-budget matched DOE arms only')
        try:
            replication_schedule(args.budget//args.folds,args.offcentre_repeats,seed=1,initial=args.initial_evaluations)
        except ValueError as error:
            parser.error(str(error))
    if args.max_rows is not None and (args.mode != 'pilot' or args.max_rows < 100):
        parser.error('Subsetting is restricted to explicitly labelled pilot mode with at least 100 rows')
    names = args.datasets or (['friedman_smoke','classification_smoke'] if smoke else list(TASKS))
    if smoke and any(name not in {'friedman_smoke','classification_smoke','diabetes'} for name in names):
        parser.error('Smoke mode is restricted to named offline fixtures; real final data cannot be released through it')
    if not smoke and any(name not in TASKS for name in names):
        parser.error('Full scientific studies cannot substitute offline fixtures')
    datasets = {}
    arrays = {}
    for name in names:
        sealed = args.cache/'sealed'/name
        if (args.stage == 'prepare' or smoke) and not (sealed/'manifest.json').exists():
            x, y, metadata = load_task(name, args.cache, fixtures=smoke, download=args.stage == 'prepare')
            chronological=metadata.get('split_policy')=='chronological_final'
            prepare_holdout(x,y,metadata,sealed,seed=seed_for(621031,name,0,stream=20),
                chronological=chronological,stratify=metadata.get('task')=='classification' and not chronological,
                groups=group_ids(x,metadata))
            del x,y
        bundle = load_development(sealed)
        policy=None
        if not smoke:
            policy=bind_access_policy(bundle,args.access_registry)
            if args.stage not in {'prepare','final'}:
                assert_development_unopened(bundle)
        x, y = bundle.x, bundle.y
        metadata = dict(bundle.metadata['identity']['metadata'],
            holdout_manifest_sha256=bundle.manifest_sha256, development_rows=len(y),
            exposure_history=bundle.metadata['exposure_history'],sealed_directory=str(sealed.resolve()),
            access_policy_sha256=digest(policy) if policy else None,
            evaluation_role='new_pipeline_holdout' if bundle.metadata['exposure_history'].startswith('NEW_TO_') else 'replication_or_fixture',
            latency_panel=x[np.linspace(0,len(x)-1,min(32,len(x)),dtype=int)].tolist(),
            latency_panel_source='fixed label-free inputs from the sealed development pool; identical in calibration, search and verification')
        if args.max_rows is not None and len(y) > args.max_rows:
            if metadata.get('split_policy')=='chronological_final':
                ids=np.linspace(0,len(y)-1,args.max_rows,dtype=int)
            elif metadata.get('task')=='classification':
                ids,_=train_test_split(np.arange(len(y)),train_size=args.max_rows,
                    random_state=seed_for(621031,name,0,stream=9),stratify=y)
            else:
                ids = np.random.default_rng(seed_for(621031, name, 0, stream=9)).choice(len(y), args.max_rows, replace=False)
            x, y = x[ids], y[ids]
            metadata = dict(metadata, pilot_subset_indices=ids.tolist(), pilot_rows=len(ids),
                            use='DEVELOPMENT PILOT ONLY; not the full dataset')
        arrays[name] = DevelopmentData(x,y,bundle.row_ids[ids] if args.max_rows is not None and len(bundle.y)>args.max_rows else bundle.row_ids,
                                     bundle.directory,bundle.manifest_sha256,bundle.metadata)
        datasets[name] = metadata
    if args.stage == 'prepare':
        print(json.dumps(datasets, indent=2)); return
    protocol = plan(args, datasets)
    contract_path = args.output_dir/'measurement_contract.json'
    if contract_path.exists():
        saved = read(contract_path)
        if not args.resume or saved['protocol'] != protocol:
            raise ValueError('Existing campaign requires --resume and an identical protocol/source/data contract')
    else:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError('New campaigns require a fresh output directory')
        args.output_dir.mkdir(parents=True,exist_ok=True)
        source_archive=args.output_dir/'source_snapshot.zip'
        with zipfile.ZipFile(source_archive,'x',compression=zipfile.ZIP_DEFLATED) as archive:
            for name,expected in protocol['sources'].items():
                content=(ROOT/name).read_bytes().replace(b'\r\n',b'\n')
                if hashlib.sha256(content).hexdigest()!=expected:
                    raise ValueError('Source changed while freezing the campaign')
                archive.writestr(name,content)
        atomic_json(contract_path, dict(declared_at_utc=datetime.now(timezone.utc).isoformat(),
            protocol=protocol,source_archive_sha256=hashlib.sha256(source_archive.read_bytes()).hexdigest(),
            environment=dict(platform=platform.platform(), python=sys.version)))
        if args.planning_evidence:
            atomic_json(args.output_dir/'planning_report.json',args.planning_evidence)
    session.activate()
    checkpoint_boundary()
    if args.stage == 'analyse':
        analyse(args.output_dir)
        print('Saved extended outcomes and analyses verified.')
        return
    if args.stage == 'final':
        final_evaluation(args.output_dir, protocol, arrays, partition, resume=args.resume)
        print('Verified global selection freeze and completed gated test evaluation.')
        return
    if args.stage=='refit':
        prepare_models(args.output_dir,protocol,arrays,resume=args.resume)
        return
    if args.stage=='timing':
        run_timing_sessions(args.output_dir,protocol,arrays,resume=args.resume)
        return
    if args.stage == 'timed':
        timed_searches(arrays, protocol, args.output_dir, args.resume)
        return
    if args.stage=='responses':
        collect_response_checks(args.output_dir,protocol,arrays,partition,evaluate,resume=args.resume)
        return
    if args.stage=='simulations':
        collect_simulations(args.output_dir,protocol,resume=args.resume)
        return
    if args.stage=='assessment':
        assess_development(args.output_dir,protocol,arrays,partition,resume=args.resume)
        return
    if args.stage=='readiness':
        from extended.readiness import verify_readiness
        verify_readiness(args.output_dir,protocol,arrays)
        return
    for dataset, bundle in arrays.items():
        x,y = bundle.x,bundle.y
        for split in range(args.n_splits):
            parts = partition(x, y, dataset, split, protocol['master_seed'],task=protocol['datasets'][dataset])
            capacity = calibration(x, y, dataset, split, parts, protocol, args.output_dir, args.resume)
            print(f'{dataset} split={split} calibrated trees={capacity["trees"]}', flush=True)
            if args.stage == 'calibrate':
                continue
            for inner in range(args.n_seeds):
                schedule = np.random.default_rng(seed_for(protocol['master_seed'], dataset, split, inner, 5)).permutation(protocol['methods'])
                for method in schedule:
                    result = search(x, y, dataset, split, inner, method, parts, protocol,
                                    capacity, args.output_dir, args.resume)
                    print(f'{dataset} split={split} seed={inner} method={method} fits={result["search_fits"]}', flush=True)
    print('Development stage complete. No test-set outcomes collected during search.', flush=True)
    if args.stage == 'all':
        timed_searches(arrays, protocol, args.output_dir, args.resume)
        collect_response_checks(args.output_dir,protocol,arrays,partition,evaluate,resume=args.resume)
        if smoke:
            assess_development(args.output_dir,protocol,arrays,partition,resume=args.resume)
            collect_simulations(args.output_dir,protocol,resume=args.resume)
            prepare_models(args.output_dir,protocol,arrays,resume=args.resume)
            run_timing_sessions(args.output_dir,protocol,arrays,resume=args.resume)
            outcomes = final_evaluation(args.output_dir, protocol, arrays, partition, resume=args.resume)
            print(f'Synthetic-only gated evaluation: {len(outcomes)} records.',flush=True)
            analyse(args.output_dir)
        else:
            print('Development collection complete. Final outcomes remain sealed; use the separate final release stage after readiness checks.',flush=True)


if __name__ == '__main__':
    try:
        main()
    except SessionBudgetReached:
        finish_session('PAUSED_AT_SAFE_CHECKPOINT', request_shutdown=True)
        print('Session paused safely. Resume with the same command plus --resume.', flush=True)
        raise SystemExit(75)
    except OperatorPauseRequested:
        finish_session('PAUSED_BY_USER', request_shutdown=False)
        print('Paused by user at a safe checkpoint. Resume through the supervisor with --resume-paused.', flush=True)
        raise SystemExit(76)
    except GlobalBudgetStopRequested:
        finish_session('BUDGET_EXHAUSTED', request_shutdown=False)
        print('Global active-time budget exhausted; stopped at a safe checkpoint.', flush=True)
        raise SystemExit(77)
    except BaseException:
        finish_session('FAILED_OR_INTERRUPTED', request_shutdown=False)
        raise
    else:
        finish_session('COMPLETED_REQUESTED_STAGE', request_shutdown=True)

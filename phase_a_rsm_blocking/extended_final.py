"""A global selection freeze precedes every new campaign's test evaluation."""
from pathlib import Path
import hashlib
import json
import time
import zipfile
import os
import joblib

import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import f1_score,log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from extended_common import atomic_json, canonical, digest, exclusive_run, RunEvidence, seed_for,timed_cases
from extended_models import fit_model, profile_booster, pinned_cpu, rmse,preprocessor,predict_probabilities
from extended_session import checkpoint_boundary
from extended_holdout import DevelopmentData, open_final


def load_verified(directory):
    identity = json.loads((directory/'identity.json').read_text())
    result = {}
    for path in sorted(directory.glob('*.json')):
        if path.name == 'identity.json':
            continue
        record = json.loads(path.read_text())
        if record['identity'] != identity or record['payload_sha256'] != digest(record['payload']):
            raise ValueError('Changed run observation: '+str(path))
        result[path.stem] = record['payload']
    return identity, result


def freeze_selections(destination, protocol):
    """Collect final policies, validation incumbents and time-cutoff candidates."""
    destination = Path(destination)
    selections, source_files = [], {}
    histories = {}
    for dataset in protocol['datasets']:
        for split in range(protocol['splits']):
            static_times = []
            for inner in range(protocol['seeds']):
                for method in protocol['methods']:
                    directory = destination/dataset/f'split_{split:02d}'/f'seed_{inner:02d}'/method
                    identity, rows = load_verified(directory)
                    if identity['run_key'] != [dataset, split, inner, method] or not rows['selection']['selection_frozen']:
                        raise ValueError('Missing or wrong frozen selection')
                    selection = rows['selection']
                    calibration = identity['contract_sha256']
                    # The source digest must be checked against the declared protocol and calibration below.
                    cap_dir = destination/dataset/f'split_{split:02d}'/'calibration'
                    cap_identity, cap_rows = load_verified(cap_dir)
                    if cap_identity['contract_sha256'] != digest(protocol):
                        raise ValueError('Calibration uses a different campaign')
                    if calibration != digest(dict(protocol=protocol, calibration=cap_rows['summary'])):
                        raise ValueError('Search uses a different campaign or capacity')
                    trajectory = [rows[f'evaluation_{i:06d}'] for i in range(protocol['search_fit_budget']//protocol['folds'])]
                    if sum(r.get('logical_model_fits',r['actual_model_fits']) for r in trajectory) != protocol['search_fit_budget']:
                        raise ValueError('Incomplete search fit budget')
                    histories[dataset, split, inner, method] = (selection, trajectory)
                    if method in {'Static_FCCD','Planned_CCD'}:
                        static_times.append(selection['search_seconds'])
                    for path in directory.glob('*.json'):
                        source_files[path.relative_to(destination).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in cap_dir.glob('*.json'):
                        source_files[path.relative_to(destination).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
                    shared_dir=directory.parent/'shared_design'
                    if shared_dir.exists():
                        shared_identity,shared_rows=load_verified(shared_dir)
                        if shared_identity['contract_sha256']!=calibration:
                            raise ValueError('Shared initial evidence belongs to a different protocol')
                        for path in shared_dir.glob('*.json'):
                            source_files[path.relative_to(destination).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
            time_reference = float(np.mean(static_times)) if static_times else None
            for inner in range(protocol['seeds']):
                variants = [(method, method, None) for method in protocol['methods']]
                variants += [(method+f'__time_{round(100*fraction):03d}', method, fraction)
                             for method,fraction in timed_cases(protocol)]
                for method, base_method, fraction in variants:
                    if fraction is None:
                        selection, trajectory = histories[dataset, split, inner, method]
                    else:
                        directory = destination/dataset/f'split_{split:02d}'/f'seed_{inner:02d}'/method
                        identity, run = load_verified(directory)
                        expected = dict(protocol=protocol, calibration=cap_rows['summary'], time_limit_seconds=fraction*time_reference)
                        if (identity['run_key'] != [dataset, split, inner, method]
                                or identity['contract_sha256'] != digest(expected)):
                            raise ValueError('Timed search is not bound to the correct Static CCD reference')
                        selection = run['selection']
                        if selection['time_limit_seconds'] != fraction*time_reference or not selection['selection_frozen']:
                            raise ValueError('Incomplete or incorrect timed search')
                        all_rows = [run[k] for k in sorted(run) if k.startswith('evaluation_')]
                        if sum(r.get('logical_model_fits',r['actual_model_fits']) for r in all_rows) != selection['search_fits']:
                            raise ValueError('Timed fit count does not match its ledger')
                        for r in all_rows:
                            if r['eligible_within_time_budget'] != (r['cumulative_wall_clock_sec'] <= fraction*time_reference):
                                raise ValueError('A timed observation has incorrect deadline eligibility')
                        trajectory = [r for r in all_rows if r['eligible_within_time_budget']]
                        for path in directory.glob('*.json'):
                            source_files[path.relative_to(destination).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
                    candidates = [(policy, point) for policy, point in selection['proposals'].items()]
                    if protocol.get('test_incumbent_curves',False):
                        best = float('inf')
                        for row in trajectory:
                            if row['val_loss'] < best:
                                best = row['val_loss']
                                candidates.append((f'incumbent_{row["eval_index"]}', row['coded']))
                    for label, point in candidates:
                        selections.append(dict(dataset=dataset, split_id=split, seed_id=inner, method=method,
                            base_method=base_method, budget_kind='fixed_fits' if fraction is None else 'wall_clock',
                            time_fraction=fraction,
                            policy=label, coded=point, trees=selection['trees'],
                            static_time_reference_seconds=time_reference))
                for method in protocol['baseline_methods']:
                    selections.append(dict(dataset=dataset, split_id=split, seed_id=inner,
                        method=method, policy='untuned', coded=[1., 0., 1., 0.],
                        trees=cap_rows['summary']['trees'] if method=='Baseline_Calibrated_XGB' else min(protocol['capacity_grid'])))
    payload = dict(protocol_sha256=digest(protocol), selections=selections, source_files=source_files,
        warning='Fixed-fit time_fraction checkpoints are retrospective; __time methods are separate measured time-budgeted searches.')
    path = destination/'frozen_selections.json'
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise ValueError('Refusing changed global selections after freeze')
    else:
        atomic_json(path, payload)
    return payload


def verify_gate(destination, protocol, frozen,*,source_mode='current'):
    root = Path(__file__).resolve().parents[1]
    if source_mode=='archive':
        if not (Path(destination)/'final_results.json').exists():
            raise ValueError('Archive verification is restricted to already-collected final outcomes')
        declaration=json.loads((Path(destination)/'measurement_contract.json').read_text())
        archive=Path(destination)/'source_snapshot.zip'
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=declaration['source_archive_sha256']:
            raise ValueError('Frozen collection source archive changed')
        with zipfile.ZipFile(archive) as contents:
            for name,expected in protocol['sources'].items():
                if hashlib.sha256(contents.read(name)).hexdigest()!=expected:
                    raise ValueError('Collection source snapshot differs from its contract')
    elif source_mode=='current':
        for name, expected in protocol['sources'].items():
            if hashlib.sha256((root/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected:
                raise ValueError('Source changed since the prospective contract was frozen: '+name)
    else:
        raise ValueError('Unknown source verification mode')
    if frozen['protocol_sha256'] != digest(protocol):
        raise ValueError('Frozen selection protocol differs')
    for name, expected in frozen['source_files'].items():
        if hashlib.sha256((Path(destination)/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Development evidence changed after the selection freeze')


def model_identity(selected):
    return {k:selected[k] for k in ['dataset','split_id','seed_id','method','coded','trees']}


def prepare_models(destination,protocol,arrays,*,resume):
    """Fit and persist every frozen model using development data only."""
    destination=Path(destination)
    frozen=freeze_selections(destination,protocol)
    verify_gate(destination,protocol,frozen)
    models={}
    for selected in frozen['selections']:
        if selected['coded'] is None:
            continue
        checkpoint_boundary()
        identity=model_identity(selected);key=digest(identity)
        if key in models:
            continue
        bundle=arrays[selected['dataset']]
        if not isinstance(bundle,DevelopmentData):
            raise ValueError('Model preparation accepts development data only')
        task={'task':'regression','categorical_features':[],**protocol['datasets'][selected['dataset']]}
        classification=task['task']=='classification'
        directory=destination/'models'/key
        with exclusive_run(directory):
            run=RunEvidence(directory,dict(protocol=protocol,freeze_sha256=digest(frozen)),identity,resume=resume)
            if (directory/'fit.json').exists():
                fit=run.read('fit')
                if hashlib.sha256((directory/'model.joblib').read_bytes()).hexdigest()!=fit['model_sha256']:
                    raise ValueError('Prepared model artifact changed')
            else:
                started=time.perf_counter()
                seed=seed_for(protocol.get('master_seed',621031),selected['dataset'],selected['split_id'],selected['seed_id'],4)
                if selected['method'] in {'Baseline_Ridge','Baseline_Linear'}:
                    model=make_pipeline(preprocessor(bundle.x,task),StandardScaler(),
                        LogisticRegression(max_iter=2000,random_state=seed) if classification else Ridge(alpha=1.))
                    model.fit(bundle.x,bundle.y)
                    training_device='cpu'
                else:
                    model=fit_model(bundle.x,bundle.y,selected['coded'],trees=selected['trees'],seed=seed,
                                    device=protocol.get('device','cpu'),task=task)
                    training_device=json.loads(model[-1].get_booster().save_config())['learner']['generic_param']['device']
                    model[-1].get_booster().set_param({'device':'cpu'})
                temporary=directory/'model.joblib.tmp'
                joblib.dump(model,temporary,compress=3)
                os.replace(temporary,directory/'model.joblib')
                fit=dict(identity=identity,model_sha256=hashlib.sha256((directory/'model.joblib').read_bytes()).hexdigest(),
                    training_device=training_device,training_rows=len(bundle.y),task=task['task'],
                    final_model_seed=seed,fit_seconds=time.perf_counter()-started,
                    artifact_bytes=(directory/'model.joblib').stat().st_size,
                    holdout_manifest_sha256=bundle.manifest_sha256)
                run.write('fit',fit)
        models[key]=fit
    result=dict(protocol_sha256=digest(protocol),freeze_sha256=digest(frozen),models=models,
                distinct_development_refits=len(models),final_outcomes_accessed=False)
    verify_gate(destination,protocol,frozen)
    atomic_json(destination/'model_manifest.json',result)
    return result


def load_prepared_model(destination,protocol,frozen,key):
    if len(key)!=64 or any(c not in '0123456789abcdef' for c in key):
        raise ValueError('Invalid prepared model identity')
    directory=Path(destination)/'models'/key
    identity,records=load_verified(directory)
    fit=records['fit']
    if (identity['contract_sha256']!=digest(dict(protocol=protocol,freeze_sha256=digest(frozen)))
            or digest(identity['run_key'])!=key or identity['run_key']!=fit['identity']
            or hashlib.sha256((directory/'model.joblib').read_bytes()).hexdigest()!=fit['model_sha256']):
        raise ValueError('Prepared model artifact or identity changed')
    return joblib.load(directory/'model.joblib')


def final_evaluation(destination, protocol, arrays, partition_fn, *, resume):
    """Predict with immutable pre-fitted models; never train after release."""
    destination=Path(destination)
    frozen=freeze_selections(destination,protocol)
    verify_gate(destination,protocol,frozen)
    manifest=json.loads((destination/'model_manifest.json').read_text())
    if manifest['protocol_sha256']!=digest(protocol) or manifest['freeze_sha256']!=digest(frozen):
        raise ValueError('Prepared models differ from frozen selections')
    for key,fit in manifest['models'].items():
        if hashlib.sha256((destination/'models'/key/'model.joblib').read_bytes()).hexdigest()!=fit['model_sha256']:
            raise ValueError('A prepared model changed before final release')
    timing=json.loads((destination/'timing_summary.json').read_text())
    if timing['protocol_sha256']!=digest(protocol):
        raise ValueError('Timing belongs to another protocol')
    for name,expected in timing['source_sha256'].items():
        if hashlib.sha256((destination/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Timing evidence changed before final release')
    records=[];unique={};final_arrays={}
    for selected in frozen['selections']:
        checkpoint_boundary()
        if selected['coded'] is None:
            records.append(dict(selected,status='NO_COMPLETED_ELIGIBLE_SELECTION'))
            continue
        identity=model_identity(selected);key=digest(identity)
        if key not in unique:
            fit=manifest['models'][key]
            directory=destination/'final'/key
            with exclusive_run(directory):
                run=RunEvidence(directory,dict(protocol=protocol,freeze_sha256=digest(frozen)),identity,resume=resume)
                if (directory/'outcome.json').exists():
                    outcome=run.read('outcome')
                else:
                    model=load_prepared_model(destination,protocol,frozen,key)
                    bundle=arrays[selected['dataset']]
                    if not isinstance(bundle,DevelopmentData):
                        raise ValueError('Final evaluation requires separately sealed development data')
                    if selected['dataset'] not in final_arrays:
                        final_arrays[selected['dataset']]=open_final(bundle,destination,protocol,frozen)
                    test_x,test_y,test_ids=final_arrays[selected['dataset']]
                    classification=fit['task']=='classification'
                    prediction=model.predict(test_x)
                    probabilities=predict_probabilities(model,test_x) if classification else None
                    scale=1. if classification else float(np.std(test_y,ddof=1))
                    if scale<=0:
                        raise ValueError('Undefined final regression normalization')
                    metrics=(dict(macro_f1=float(f1_score(test_y,prediction,average='macro',labels=[0,1],zero_division=0)),
                                  log_loss=float(log_loss(test_y,probabilities,labels=[0,1])))
                             if classification else dict(rmse=rmse(test_y,prediction)))
                    loss=1-metrics['macro_f1'] if classification else metrics['rmse']
                    outcome=dict(status='OBSERVED',task=fit['task'],test_loss=loss,normalized_loss=loss/scale,
                        target_sd=scale,test_labels=test_y.tolist(),test_predictions=prediction.tolist(),
                        test_probabilities=probabilities.tolist() if classification else None,test_indices=test_ids.tolist(),
                        final_model_seed=fit['final_model_seed'],final_fit_seconds=fit['fit_seconds'],
                        model_sha256=fit['model_sha256'],inference_sessions=timing['models'].get(key,[]),
                        session_scope=timing['scope'],**metrics)
                    run.write('outcome',outcome)
                unique[key]={k:v for k,v in outcome.items() if k not in
                    {'test_labels','test_predictions','test_indices','test_probabilities'}}
        records.append(dict(selected,outcome_key=key,**unique[key]))
    verify_gate(destination,protocol,frozen)
    atomic_json(destination/'final_results.json',dict(protocol_sha256=digest(protocol),
        frozen_selections_sha256=digest(frozen),records=records,distinct_final_model_fits=len(unique)))
    return records

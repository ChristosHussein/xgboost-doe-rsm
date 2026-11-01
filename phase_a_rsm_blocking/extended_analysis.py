"""Reconstruct analyses from frozen extended-regression observations."""
from itertools import combinations
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy import stats

from extended_common import atomic_json, digest,timed_cases
from extended_final import verify_gate, load_verified
from extended_statistics import variance_components, paired_comparison, holm, target_attainment


def rectangle_hypervolume(rows,reference):
    """Union of dominated rectangles; both objectives are minimized."""
    loss,frontier=reference
    area=0.
    for row in sorted(rows,key=lambda r:r['val_loss']):
        if row['val_loss']<loss and row['latency_us']<frontier:
            area+=(loss-row['val_loss'])*(frontier-row['latency_us'])
            frontier=row['latency_us']
    return float(area)


def development_diagnostics(destination,contract):
    """Completed cost/tradeoff ledgers; never substitute these for test scores."""
    cases=[];physical=0;logical=0
    for dataset in contract['datasets']:
        for split in range(contract['splits']):
            _,cal=load_verified(destination/dataset/f'split_{split:02d}'/'calibration')
            physical+=sum(r.get('actual_model_fits',0) for k,r in cal.items() if k.startswith('evaluation_'))
            cap=cal['summary']
            for inner in range(contract['seeds']):
                parent=destination/dataset/f'split_{split:02d}'/f'seed_{inner:02d}'
                if (parent/'shared_design').exists():
                    _,shared=load_verified(parent/'shared_design')
                    physical+=sum(r['actual_model_fits'] for k,r in shared.items() if k.startswith('evaluation_'))
                methods=[*contract['methods'],*[m+f'__time_{round(100*f):03d}' for m,f in timed_cases(contract)]]
                for method in methods:
                    _,raw=load_verified(parent/method)
                    rows=[raw[k] for k in sorted(raw) if k.startswith('evaluation_')]
                    eligible=[r for r in rows if r.get('eligible_within_time_budget',True)]
                    physical+=sum(r['actual_model_fits'] for r in rows)
                    physical+=sum(r.get('actual_model_fits',0) for k,r in raw.items() if k.startswith('confirmation_'))
                    logical+=sum(r['logical_model_fits'] for r in rows)
                    selection=raw['selection']
                    cases.append(dict(dataset=dataset,split_id=split,seed_id=inner,method=method,
                        completed_coordinates=len(rows),eligible_coordinates=len(eligible),
                        charged_search_fits=sum(r['logical_model_fits'] for r in rows),
                        uncached_search_fits=sum(r['actual_model_fits'] for r in rows),
                        search_seconds=selection['search_seconds'],physical_process_search_seconds=selection['physical_process_search_seconds'],
                        overrun_seconds=selection['overrun_seconds'],
                        validation_hypervolume=rectangle_hypervolume(eligible,(cap['reference_loss'],cap['reference_latency'])),
                        hypervolume_scope='development observations; fixed calibration rectangle',
                        feasible_fraction=float(np.mean([r['latency_us']<=cap['latency_cap_us'] for r in eligible])) if eligible else None,
                        convergence=[dict(fits=r['eval_index'],seconds=r['cumulative_wall_clock_sec'],
                            incumbent_loss=r['incumbent_best_val_loss'],eligible=r.get('eligible_within_time_budget',True)) for r in rows]))
    for directory in (destination/'response_checks').glob('*/split_*/seed_*'):
        _,raw=load_verified(directory)
        physical+=sum(r.get('actual_model_fits',0) for k,r in raw.items() if k!='summary')
    refits=len(json.loads((destination/'model_manifest.json').read_text())['models'])
    return dict(cases=cases,completed_physical_fits_including_calibration_confirmation_response_refits=physical+refits,
        charged_logical_search_fits=logical,prepared_final_models=refits,
        accounting_limit='Completed fits only; interrupted partial evaluations may consume additional compute.')


def reconstruct_metrics(outcome):
    """Independent point-metric calculation; no generator scoring helpers."""
    y=np.asarray(outcome['test_labels'])
    prediction=np.asarray(outcome['test_predictions'])
    if y.ndim!=1 or prediction.shape!=y.shape or not len(y):
        raise ValueError('Invalid saved outcome vectors')
    if outcome.get('task','regression')=='classification':
        p=np.asarray(outcome['test_probabilities'],dtype=float)
        if (p.shape!=(len(y),2) or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1)
                or not np.allclose(p.sum(axis=1),1,atol=1e-6,rtol=0)
                or not set(np.unique(y))<={0,1} or not set(np.unique(prediction))<={0,1}):
            raise ValueError('Invalid binary classification probabilities or labels')
        f1=[]
        for label in [0,1]:
            tp=np.sum((y==label)&(prediction==label))
            fp=np.sum((y!=label)&(prediction==label))
            fn=np.sum((y==label)&(prediction!=label))
            f1.append(float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.)
        macro=float(np.mean(f1));eps=np.finfo(float).eps
        loss=float(-np.log(np.clip(p[np.arange(len(y)),y.astype(int)],eps,1-eps)).mean())
        return dict(test_loss=1-macro,normalized_loss=1-macro,target_sd=1.,macro_f1=macro,log_loss=loss)
    residual=y-prediction
    error=float(np.linalg.norm(residual)/np.sqrt(len(y)))
    scale=float(np.std(y,ddof=1))
    if scale<=0:
        raise ValueError('Undefined regression normalization')
    return dict(test_loss=error,normalized_loss=error/scale,target_sd=scale,rmse=error)


def verified_metrics(outcome,row):
    reconstructed=reconstruct_metrics(outcome)
    for name,value in reconstructed.items():
        if not np.isclose(outcome[name],value,rtol=1e-12,atol=1e-12) or row[name]!=outcome[name]:
            raise ValueError('Final point metric does not match saved predictions or its authoritative observation')
    # Alias equality compares the saved value, not another arithmetic ordering.
    return {name:outcome[name] for name in reconstructed}


def analyse(destination,*,write=True):
    destination = Path(destination)
    contract = json.loads((destination/'measurement_contract.json').read_text())['protocol']
    frozen = json.loads((destination/'frozen_selections.json').read_text())
    verify_gate(destination, contract, frozen,source_mode='archive')
    final_path = destination/'final_results.json'
    final = json.loads(final_path.read_text())
    if final['frozen_selections_sha256'] != digest(frozen) or final['protocol_sha256'] != digest(contract):
        raise ValueError('Final outcome ledger uses different frozen selections')
    sources = {'measurement_contract.json':hashlib.sha256((destination/'measurement_contract.json').read_bytes()).hexdigest(),
               'frozen_selections.json':hashlib.sha256((destination/'frozen_selections.json').read_bytes()).hexdigest(),
               'final_results.json':hashlib.sha256(final_path.read_bytes()).hexdigest(), **frozen['source_files']}
    # Independently recompute point metrics from saved predictions, not the generator's RMSE helper.
    checked = {}
    if len(final['records']) != len(frozen['selections']):
        raise ValueError('Final ledger does not cover every frozen selection')
    for selected, row in zip(frozen['selections'], final['records']):
        if any(row.get(k) != v for k, v in selected.items()):
            raise ValueError('Final outcome is bound to the wrong frozen selection')
        if row.get('outcome_key') is None:
            if selected['coded'] is not None:
                raise ValueError('Missing eligible final outcome')
            continue
        key = row['outcome_key']
        if key in checked:
            if any(row[k] != checked[key][k] for k in checked[key]):
                raise ValueError('Aliased final outcome differs from its authoritative observation')
            continue
        identity, outcomes = load_verified(destination/'final'/key)
        outcome = outcomes['outcome']
        if identity['contract_sha256'] != digest(dict(protocol=contract, freeze_sha256=digest(frozen))):
            raise ValueError('Final model belongs to a different prospective contract')
        authoritative=verified_metrics(outcome,row)
        for path in (destination/'final'/key).glob('*.json'):
            sources[path.relative_to(destination).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        expected_key = {k:row[k] for k in ['dataset', 'split_id', 'seed_id', 'method', 'coded', 'trees']}
        if identity['run_key'] != expected_key or key != digest(expected_key):
            raise ValueError('Final model identity differs from its reported method or coordinate')
        checked[key] = authoritative
    if final['distinct_final_model_fits'] != len(checked):
        raise ValueError('Final fit accounting differs from the saved outcomes')
    result = dict(status='SMOKE_ONLY' if contract['mode'] != 'full' else 'CONDITIONAL_REPEATED_HOLDOUT_ANALYSIS',
        protocol_sha256=digest(contract), verified_final_models=len(checked), datasets={}, source_sha256=sources,
        analysis_source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),Path(__file__).with_name('extended_statistics.py'),Path(__file__).with_name('extended_final.py')]},
        limitations=['Repeated partitions share original observations; split-level tests are working conditional analyses.',
            'Within-split variation combines search and model randomness.',
            'Separate actual time-budgeted optimizer arms are not represented by retrospective time cutoffs.',
            'Calibration and final-model refits are reported separately from the common search-fit budget.'])
    global_comparisons=[]
    for dataset in contract['datasets']:
        subset = [r for r in final['records'] if r['dataset'] == dataset]
        shape = (contract['splits'], contract['seeds'])
        summaries, matrices, target_rows = {}, {}, []
        baselines = {(r['split_id'], r['seed_id']):r for r in subset if r['method'] == 'Baseline_Default_XGB'}
        variants=[*contract['methods'],*[m+f'__time_{round(100*f):03d}' for m,f in timed_cases(contract)],*contract['baseline_methods']]
        for method in variants:
            policies = ['untuned'] if method in contract['baseline_methods'] else ['accuracy', 'compromise']
            for policy in policies:
                rows = [r for r in subset if r['method'] == method and r['policy'] == policy]
                if len(rows) != shape[0]*shape[1]:
                    raise ValueError('Missing selected-model outcomes')
                observed = [r for r in rows if r['status'] == 'OBSERVED']
                name = method+':'+policy
                if len(observed) != len(rows):
                    summaries[name] = dict(status='INCOMPLETE_ELIGIBILITY', observed=len(observed), planned=len(rows))
                    continue
                matrix = np.full(shape, np.nan)
                normalized = np.full(shape, np.nan)
                relative = []
                for r in observed:
                    matrix[r['split_id'], r['seed_id']] = r['test_loss']
                    normalized[r['split_id'], r['seed_id']] = r['normalized_loss']
                    base = baselines[r['split_id'], r['seed_id']]['test_loss']
                    if base>0:
                        relative.append(100*(base-r['test_loss'])/base)
                matrices[name] = matrix
                summaries[name] = dict(status='OBSERVED', loss=variance_components(matrix),
                    normalized_loss=variance_components(normalized), mean_relative_reduction_percent=float(np.mean(relative)) if relative else None,
                    mean_latency_us=float(np.mean([np.mean([s['median_us'] for s in r['inference_sessions']]) for r in observed])))
        comparisons = []
        primary = [m for m in ['Planned_CCD','Sequential_CCD_GP','Maximin_LHS','TPE_SingleObj','Random_Search'] if m in contract['methods']]
        # Use each split's development baseline as a fixed positive scale for relative TOST.
        scales = []
        for split in range(contract['splits']):
            _, records = load_verified(destination/dataset/f'split_{split:02d}'/'calibration')
            scales.append(records['summary']['baseline_development_loss'])
            all_history = []
            for inner in range(contract['seeds']):
                for method in contract['methods']:
                    _, run = load_verified(destination/dataset/f'split_{split:02d}'/f'seed_{inner:02d}'/method)
                    trajectory = [run[k] for k in sorted(run) if k.startswith('evaluation_')]
                    all_history.append((inner, method, trajectory))
            best = min(row['val_loss'] for _, _, trajectory in all_history for row in trajectory)
            for fraction in [.005, .01, .02]:
                for inner, method, trajectory in all_history:
                    target_rows.append(dict(split_id=split, seed_id=inner, method=method,
                        relative_tolerance=fraction, target=best*(1+fraction),
                        **target_attainment(trajectory, best*(1+fraction))))
        pairs=[]
        declared_variants={*contract['methods'],*[m+f'__time_{round(100*f):03d}' for m,f in timed_cases(contract)]}
        for fraction in [None,*contract.get('time_fractions',[])]:
            suffix='' if fraction is None else f'__time_{round(100*fraction):03d}'
            pairs.extend((a+suffix,b+suffix) for a,b in combinations(primary,2)
                         if a+suffix in declared_variants and b+suffix in declared_variants)
        for first, second in pairs:
            first_key, second_key = first+':accuracy', second+':accuracy'
            if first_key not in matrices or second_key not in matrices:
                comparisons.append(dict(first=first,second=second,status='INCOMPLETE_ELIGIBILITY'))
                continue
            classification=contract['datasets'][dataset].get('task')=='classification'
            if not classification and min(scales)<=0:
                comparisons.append(dict(first=first,second=second,status='UNDEFINED_DEVELOPMENT_SCALE'))
                continue
            raw = paired_comparison(matrices[first_key], matrices[second_key], baseline_development_loss=1. if classification else float(np.mean(scales)))
            scale=np.ones(shape[0]) if classification else np.asarray(scales)
            relative = paired_comparison(matrices[first_key]/scale[:, None],
                matrices[second_key]/scale[:, None], baseline_development_loss=1.,
                margins=(.005,) if classification else (.01,.005))
            is_primary=(dataset in ['airfoil','spambase','bank_marketing'] and
                (first,second) in [('Planned_CCD','Sequential_CCD_GP'),('Planned_CCD__time_100','Sequential_CCD_GP__time_100')])
            item=dict(first=first,second=second,status='ANALYSED',family='primary' if is_primary else 'secondary',raw_difference=raw,
                primary_comparison=relative,scale='absolute macro F1 difference (loss direction)' if classification else 'frozen development baseline relative RMSE')
            comparisons.append(item)
            global_comparisons.append(item)
        result['datasets'][dataset] = dict(summaries=summaries, paired_comparisons=comparisons,
            time_to_target=target_rows,task=contract['datasets'][dataset].get('task','regression'))
    for family in ['primary','secondary']:
        rows=[r for r in global_comparisons if r['family']==family]
        adjusted=holm([r['primary_comparison']['paired_t_p'] for r in rows])
        for row,p in zip(rows,adjusted):
            row['difference_holm_p']=p
        for margin in ['0.01','0.005']:
            adjusted=holm([r['primary_comparison']['tost'].get(margin,{}).get('p_value') for r in rows])
            for row,p in zip(rows,adjusted):
                if margin in row['primary_comparison']['tost']:
                    row.setdefault('tost_holm_p',{})[margin]=p
    result['multiplicity_family']='Primary: matched planned/adaptive accuracy pair, fixed fits and time100 on three new tasks. Secondary comparisons separate. Difference and each equivalence margin controlled separately.'
    if contract.get('version')=='prospective-study-v4':
        result['development_diagnostics']=development_diagnostics(destination,contract)
    if write:
        atomic_json(destination/'analysis.json', result)
    return result

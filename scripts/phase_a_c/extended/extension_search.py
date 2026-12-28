"""Development-only crossed pilot collection for the research extension."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import time

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import f1_score

from extended.common import RunEvidence, atomic_json, digest, exclusive_run
from extended.models import (canonical, decode, development_evaluation, fccd,
                             fit_model, space_filling, gp_proposal)
from extended.seed_design import (enumerate_cases, model_fit_seed,
                                  partition_seed)
from extended.session import checkpoint_boundary
from extended.tasks import group_ids


def _array_hash(value):
    a = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(json.dumps(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def _partition(x, y, metadata, seed, partition_id, protocol):
    """Return a deterministic 80/20 search/assessment split without group leakage."""
    n = len(y)
    if metadata.get('split_policy') == 'chronological_final':
        fractions=protocol.get('temporal_train_fractions', {'0':.6,'1':.8})
        fraction=(fractions.get(str(partition_id)) if isinstance(fractions,dict)
                  else fractions[partition_id] if partition_id<len(fractions) else None)
        if fraction is None or not 0 < fraction < 1:
            raise ValueError('Temporal partition requires a declared training fraction')
        cut=max(1,min(n-1,int(np.floor(fraction*n))))
        end=max(cut+1,min(n,int(np.floor((fraction+.2)*n))))
        return np.arange(cut), np.arange(cut,end)
    groups = group_ids(x, metadata)
    if groups is None:
        groups=np.unique(np.asarray(x),axis=0,return_inverse=True)[1]
    if len(np.unique(groups))==n:
        groups=None
    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
        return next(splitter.split(x, y, groups))
    labels = y if metadata.get('task') == 'classification' and len(np.unique(y)) > 1 else None
    a, b = train_test_split(np.arange(n), test_size=.2, random_state=seed, stratify=labels)
    return np.sort(a), np.sort(b)


def _fold_seeds(protocol, dataset, partition, coordinates, schedule, occurrence):
    return [model_fit_seed(protocol['master_seed'], dataset, partition, coordinates,
                           schedule, fold, occurrence)
            for fold in range(protocol['folds'])]


def _evaluate(x, y, point, seeds, protocol, task):
    timing = protocol.get('timing', {})
    warmup = int(timing.get('warmup', 5)) if timing.get('enabled', True) else 0
    calls = int(timing.get('calls', 10)) if timing.get('enabled', True) else 1
    cv_task=dict(task)
    if cv_task.get('split_policy')!='chronological_final':
        groups=group_ids(x,cv_task)
        unique_groups=(len(np.unique(groups)) if groups is not None else len(np.unique(x,axis=0)))
        cv_task['group_columns']=(list(range(np.asarray(x).shape[1]))
            if unique_groups<len(x) else [])
    return development_evaluation(x, y, point, folds=protocol['folds'],
        split_seed=protocol['_cv_seed'], model_seed=protocol['master_seed'],
        trees=protocol.get('trees', 300), device=protocol.get('device', 'cpu'),
        warmup=warmup, calls=calls, task=cv_task, fold_seeds=seeds,
        threads=protocol.get('fit_threads',4))


def _dataset_id(bundle, metadata):
    return str(metadata.get('dataset', bundle.metadata.get('dataset', 'unknown')))


def _case_dir(root, case):
    return (root / str(case['partition_id']) / case['initialization_id'] /
            str(case['optimizer_id']) / str(case['model_schedule_id']) / case['method_id'])


def _capacity_calibration(root, x, y, metadata, protocol, dataset, partition, indices,
                          contract, resume):
    records = []
    capacities = protocol.get('capacity_grid', [100, 300, 600])
    points = [canonical([-1, 0, 0, 0]), canonical([1, 0, 0, 0])]
    reference = None
    for point_index, point in enumerate(points):
        largest = None
        for capacity in capacities:
            occurrence = point_index
            seeds = _fold_seeds(protocol, dataset, partition, point, 0, occurrence)
            local = dict(protocol, trees=int(capacity), _cv_seed=partition_seed(
                protocol['master_seed'], dataset, partition))
            identity=dict(contract=contract, partition_id=partition, capacity=int(capacity),
                          coordinate=point.tolist(), occurrence_id=occurrence, fold_seeds=seeds)
            run_key=digest(identity)
            evidence_dir=root/'capacity_calibration'/str(partition)/run_key
            with exclusive_run(evidence_dir):
                evidence=RunEvidence(evidence_dir,identity,run_key,resume=resume)
                try: result=evidence.read('evaluation')
                except FileNotFoundError:
                    result=_evaluate(x[indices], y[indices], point, seeds, local, metadata)
                    evidence.write('evaluation',result)
            row = dict(partition_id=partition, capacity=int(capacity), coordinate=point.tolist(),
                occurrence_id=occurrence, fold_seeds=seeds,
                model_seeds=[f['model_seed'] for f in result['folds']],
                training_devices=[f.get('training_device') for f in result['folds']],
                fold_scores=[dict(fold_id=f['fold_id'], val_loss=f['val_loss'],
                                  metrics={k: f[k] for k in ('rmse','macro_f1','log_loss') if k in f})
                             for f in result['folds']], val_loss=result['val_loss'],
                elapsed_seconds=result['elapsed_seconds'], actual_model_fits=result['actual_model_fits'],
                evidence_key=run_key)
            records.append(row); largest = row
            if capacity == capacities[-1] and point_index == 0: reference = largest
            checkpoint_boundary()
        if reference and point_index == 0:
            low_rows = [r for r in records if r['coordinate'] == point.tolist()]
            metric = 'rmse' if metadata['task'] == 'regression' else 'macro_f1'
            largest_value = (reference['val_loss'] if metric == 'rmse' else
                             1-reference['val_loss'])
            tolerance = .005 if metric != 'rmse' else .01*abs(largest_value)
            chosen = next((r['capacity'] for r in low_rows
                           if (r['val_loss'] <= reference['val_loss']+tolerance
                               if metric == 'rmse' else
                               (1-r['val_loss']) >= largest_value-tolerance)), capacities[-1])
    selection_identity=dict(contract=contract,partition_id=partition,capacity_grid=list(capacities),
                            selection_rule='smallest within frozen tolerance of largest at low learning rate')
    selection_key=digest(selection_identity)
    selection_dir=root/'capacity_calibration'/str(partition)/'selection'
    with exclusive_run(selection_dir):
        selection=RunEvidence(selection_dir,selection_identity,selection_key,resume=resume)
        payload=dict(capacity=int(chosen),low_rate_largest_capacity=int(capacities[-1]),
                     reference_val_loss=reference['val_loss'],tolerance=tolerance)
        try:
            previous=selection.read('selection')
            if previous != payload: raise ValueError('Saved capacity selection does not replay')
        except FileNotFoundError:
            selection.write('selection',payload)
    return records, int(chosen)


def _assessment(x_search, y_search, x_assess, y_assess, metadata, protocol,
                dataset, partition, cases, root, contract, resume):
    rows=[]
    trees=int(protocol.get('trees',300))
    for case, checkpoint, selection in cases:
        if selection is None: continue
        identity=dict(contract=contract,partition_id=partition,case=case,
                      checkpoint_evaluations=checkpoint,selection=selection)
        run_key=digest(identity)
        evidence_dir=root/str(partition)/run_key
        with exclusive_run(evidence_dir):
            evidence=RunEvidence(evidence_dir,identity,run_key,resume=resume)
            try:
                payload=evidence.read('assessment')
            except FileNotFoundError:
                point=canonical(selection['coded'])
                seed=model_fit_seed(protocol['master_seed'],dataset,partition,point,
                                    case['model_schedule_id'],0,0)
                started=time.perf_counter()
                model=fit_model(x_search,y_search,point,trees=trees,seed=seed,
                    device=protocol.get('device','cpu'),threads=protocol.get('fit_threads',4),task=metadata)
                training_device=json.loads(model[-1].get_booster().save_config())['learner']['generic_param']['device']
                pred=model.predict(x_assess)
                metric=(dict(macro_f1=float(f1_score(y_assess,pred,average='macro',labels=[0,1],zero_division=0))
                             ) if metadata['task']=='classification' else
                        dict(rmse=float(np.sqrt(np.mean((np.asarray(y_assess)-pred)**2)))))
                assessment_loss=1-metric['macro_f1'] if 'macro_f1' in metric else metric['rmse']
                payload=dict(case_id=case['case_identity'],partition_id=partition,
                    optimizer_id=case['optimizer_id'],model_schedule_id=case['model_schedule_id'],
                    method_id=case['method_id'],checkpoint_evaluations=checkpoint,
                    selected_evaluation_index=selection['evaluation_index'],label='PILOT_DEVELOPMENT_ONLY',
                    selected_coded=point.tolist(),selected_val_loss=selection['val_loss'],
                    assessment_rows=len(y_assess),labels=np.asarray(y_assess).tolist(),
                    predictions=np.asarray(pred).tolist(),assessment_loss=assessment_loss,metrics=metric,
                    model_seed=seed,training_device=training_device,threads=int(protocol.get('fit_threads',4)),
                    elapsed_seconds=time.perf_counter()-started,actual_model_fits=1)
                evidence.write('assessment',payload)
            rows.append(payload)
            checkpoint_boundary()
    return dict(label='PILOT_DEVELOPMENT_ONLY',records=rows,
                elapsed_seconds=float(sum(r['elapsed_seconds'] for r in rows)),
                actual_model_fits=len(rows))


def run_pilot_dataset(bundle, protocol, destination, *, resume=False):
    """Run paired CCD/GP searches using only the supplied DevelopmentData."""
    if protocol.get('version') != 'research-extension-pilot-v1':
        raise ValueError('Unsupported pilot protocol')
    if protocol.get('mode') not in ('smoke','pilot') or 'final' in protocol:
        raise ValueError('Pilot engine cannot access or accept final data')
    required=('master_seed','folds','partition_ids','optimizer_ids','model_schedule_ids',
              'initialization','methods','initial_evaluations','checkpoints','capacity_grid','device','fit_threads')
    missing=[key for key in required if key not in protocol]
    if missing:
        raise ValueError('Pilot protocol is missing required fields: '+', '.join(missing))
    if (not protocol['partition_ids'] or any(p not in (0,1) for p in protocol['partition_ids'])
            or len(set(protocol['partition_ids']))!=len(protocol['partition_ids'])):
        raise ValueError('Pilot partition scope must be a nonempty subset of [0, 1]')
    if protocol['initialization']!='ccd':
        raise ValueError('Unsupported initialization scope')
    allowed=set(required)|{'version','mode','datasets','temporal_train_fractions','smoke_tree_limit',
        'use','trees','timing'}
    if set(protocol)-allowed:
        raise ValueError('Unknown pilot protocol fields: '+', '.join(sorted(set(protocol)-allowed)))
    for key in ('optimizer_ids','model_schedule_ids'):
        values=protocol[key]
        if not values or len(set(values))!=len(values) or any(
                isinstance(v,bool) or not isinstance(v,int) or v<0 for v in values):
            raise ValueError(f'{key} must be a nonempty unique sequence of nonnegative integers')
    if 'datasets' in protocol and (not protocol['datasets'] or
            len(set(protocol['datasets']))!=len(protocol['datasets'])):
        raise ValueError('Dataset scope must be nonempty and unique')
    if (isinstance(protocol['folds'],bool) or not isinstance(protocol['folds'],int)
            or protocol['folds']<2 or protocol['initial_evaluations']!=28):
        raise ValueError('Pilot requires at least two folds and the frozen 28-point CCD initialization')
    checkpoints=protocol['checkpoints']; initial=protocol['initial_evaluations']
    capacities=protocol['capacity_grid']
    if (not checkpoints or checkpoints[0]!=initial or sorted(set(checkpoints))!=checkpoints
            or any(isinstance(v,bool) or not isinstance(v,int) or v<initial for v in checkpoints)):
        raise ValueError('Checkpoints must be unique increasing integers beginning at initial_evaluations')
    if (not capacities or sorted(set(capacities))!=capacities
            or any(isinstance(v,bool) or not isinstance(v,int) or v<1 for v in capacities)):
        raise ValueError('Capacity grid must be nonempty, unique, increasing, and positive')
    if (protocol['device'] not in ('cpu','cuda') or isinstance(protocol['fit_threads'],bool)
            or not isinstance(protocol['fit_threads'],int) or protocol['fit_threads']<1):
        raise ValueError('Pilot device or per-fit thread count is invalid')
    metadata = bundle.metadata['identity']['metadata']
    dataset = _dataset_id(bundle, metadata)
    if protocol['mode']=='smoke' and metadata.get('scientific',False):
        raise ValueError('Smoke mode accepts synthetic fixtures only')
    if protocol['mode']=='pilot' and (metadata.get('scientific') is not True or
            not metadata.get('parent_manifest_sha256') or
            not metadata.get('source_manifest_sha256') or
            not metadata.get('source_snapshot_sha256')):
        raise ValueError('Pilot mode requires a linked development search-pool bundle')
    x, y = np.asarray(bundle.x), np.asarray(bundle.y)
    if len(x) != len(y) or len(y) < max(40, protocol.get('folds', 5)+2):
        raise ValueError('Search-pool data is too small for the declared pilot')
    input_hashes = dict(x_sha256=_array_hash(x), y_sha256=_array_hash(y),
                        row_ids_sha256=_array_hash(bundle.row_ids))
    contract = dict(schema='pilot-contract-v1', protocol_sha256=digest(protocol),
        dataset_id=dataset, manifest_sha256=bundle.manifest_sha256,
        source_identity=metadata, input_hashes=input_hashes)
    if protocol.get('datasets') and dataset not in protocol['datasets']:
        raise ValueError('Bundle dataset is outside the frozen protocol scope')
    root=Path(destination)/dataset
    contract_path=root/'pilot_contract.json'
    if contract_path.exists():
        if not resume: raise FileExistsError('Existing pilot requires resume=True')
        if json.loads(contract_path.read_text()) != contract:
            raise ValueError('Pilot contract, source, or search-pool data changed')
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError('Nonempty destination has no matching pilot contract')
        atomic_json(contract_path, contract)
    root.mkdir(parents=True,exist_ok=True)
    methods=protocol['methods']
    if (not isinstance(methods,list) or len(methods)!=2 or len(set(methods))!=2
            or set(methods) != {'Planned_CCD','Sequential_CCD_GP'}):
        raise ValueError('Pilot requires paired Planned_CCD and Sequential_CCD_GP methods')
    checkpoints=protocol['checkpoints']; initial=int(protocol['initial_evaluations'])
    expected_root={'pilot_contract.json','capacity_calibration','shared_initial','assessment',
                   'search_freeze','pilot_summary.json',*(str(p) for p in protocol['partition_ids'])}
    if any(p.name not in expected_root for p in root.iterdir()):
        raise ValueError('Pilot destination contains unknown dataset or partition scope')
    summary=dict(schema='research-extension-pilot-v1',status='PILOT_RUNNABLE',dataset_id=dataset,
        contract=contract,capacity_calibration=[],partition_capacities={},cases=[],assessment={},runtime_totals={})
    cases_all=enumerate_cases([dataset],protocol.get('partition_ids',[0,1]),methods,
        protocol['optimizer_ids'],protocol['model_schedule_ids'],
        master_seed=protocol['master_seed'],initialization_ids=[protocol['initialization']])
    assessment_jobs=[]
    for partition in protocol.get('partition_ids',[0,1]):
        partition_key=partition_seed(protocol['master_seed'],dataset,partition)
        search_idx,assessment_idx=_partition(x,y,metadata,partition_key,partition,protocol)
        partition_record=dict(partition_id=partition,
            search_row_ids_sha256=_array_hash(bundle.row_ids[search_idx]),
            assessment_row_ids_sha256=_array_hash(bundle.row_ids[assessment_idx]),
            search_rows=len(search_idx),assessment_rows=len(assessment_idx),
            temporal_expanding_window=metadata.get('split_policy')=='chronological_final')
        summary.setdefault('partitions',[]).append(partition_record)
        if len(search_idx) <= protocol['folds']:
            raise ValueError('Partition leaves too few search rows for CV')
        cvseed=partition_seed(protocol['master_seed'],dataset,partition)
        local=dict(protocol,_cv_seed=cvseed)
        cal,capacity=_capacity_calibration(root,x,y,metadata,protocol,dataset,partition,
                                            search_idx,contract,resume)
        summary['capacity_calibration'].extend(cal)
        summary['partition_capacities'][str(partition)]=capacity
        local['trees']=capacity
        xx,yy=x[search_idx],y[search_idx]
        included=[c for c in cases_all if c['partition_id']==partition]
        assess_cases=[]
        for case in included:
            case_path=_case_dir(root,case)
            case_contract=dict(contract,case=case,capacity=capacity)
            case_id=hashlib.sha256(case['case_identity'].encode()).hexdigest()[:20]
            with exclusive_run(case_path):
                evidence=RunEvidence(case_path,case_contract,case_id,resume=resume)
                saved=evidence.evaluations()
                allowed_case_files={'.lock','identity.json',*(f'evaluation_{i:06d}.json' for i in range(len(saved)))}
                if any(p.name not in allowed_case_files for p in case_path.iterdir()):
                    raise ValueError('Case contains an unknown evidence record')
                if len(saved)>checkpoints[-1]: raise ValueError('Unexpected extra saved evaluations')
                history=[]; occurrences=Counter(); case_rows=[]
                for i in range(checkpoints[-1]):
                    checkpoint_boundary()
                    proposal_started=time.perf_counter()
                    if i < initial: point=canonical(fccd()[i])
                    elif case['method_id']=='Planned_CCD':
                        step_seed=int(np.random.SeedSequence([case['optimizer_seed'],i]).generate_state(1)[0])
                        point=canonical(space_filling(1,seed=step_seed,
                            exclude=np.asarray([r['coded'] for r in history]))[0])
                    else:
                        step_seed=int(np.random.SeedSequence([case['optimizer_seed'],i]).generate_state(1)[0])
                        point=canonical(gp_proposal(history,seed=step_seed))
                    proposal_elapsed=time.perf_counter()-proposal_started
                    occurrence=occurrences[tuple(point.tolist())]; occurrences[tuple(point.tolist())]+=1
                    seeds=_fold_seeds(protocol,dataset,partition,point,case['model_schedule_id'],occurrence)
                    if i < len(saved):
                        row=saved[i]
                        if (row['coded'] != point.tolist() or row['fold_seeds'] != seeds
                                or row['occurrence_id'] != occurrence):
                            raise ValueError('Saved search trajectory does not replay under current contract')
                    else:
                        shared_key=dict(contract=contract,partition_id=partition,
                            model_schedule_id=case['model_schedule_id'],coded=point.tolist(),
                            occurrence_id=occurrence,fold_seeds=seeds,capacity=capacity)
                        shared_id=digest(shared_key)
                        shared_dir=root/'shared_initial'/shared_id
                        copied=False
                        cache_started=time.perf_counter()
                        if i < initial and shared_dir.exists():
                            with exclusive_run(shared_dir):
                                shared=RunEvidence(shared_dir,shared_key,shared_id,resume=True)
                                try:
                                    result=shared.read('evaluation'); copied=True
                                except FileNotFoundError:
                                    result=_evaluate(xx,yy,point,seeds,local,metadata)
                                    result.update(shared_key=shared_key,partition_id=partition,
                                        coded=point.tolist(),occurrence_id=occurrence,
                                        capacity=capacity,model_schedule_id=case['model_schedule_id'])
                                    shared.write('evaluation',result)
                        else:
                            result=_evaluate(xx,yy,point,seeds,local,metadata)
                            if i < initial:
                                result.update(shared_key=shared_key,partition_id=partition,
                                    coded=point.tolist(),occurrence_id=occurrence,
                                    capacity=capacity,model_schedule_id=case['model_schedule_id'])
                                with exclusive_run(shared_dir):
                                    shared=RunEvidence(shared_dir,shared_key,shared_id,resume=False)
                                    shared.write('evaluation',result)
                        cache_read_elapsed=time.perf_counter()-cache_started if i < initial and copied else 0.
                        owns_shared_fit=(i < initial and case['method_id']=='Planned_CCD' and
                            case['optimizer_id']==min(protocol['optimizer_ids']))
                        row=dict(case_id=case_id,case_identity=case['case_identity'],
                            evaluation_index=i,coded=point.tolist(),occurrence_id=occurrence,
                            fold_seeds=seeds,fold_scores=[dict(fold_id=f['fold_id'],val_loss=f['val_loss'],
                                metrics={k:f[k] for k in ('rmse','macro_f1','log_loss') if k in f}) for f in result['folds']],
                            model_seeds=[f['model_seed'] for f in result['folds']],
                            training_devices=[f.get('training_device') for f in result['folds']],
                            val_loss=result['val_loss'],actual_model_fits=result['actual_model_fits'],
                            logical_model_fits=result['actual_model_fits'],
                            physical_model_fits=(result['actual_model_fits'] if i >= initial or owns_shared_fit else 0),
                            physical_fit_attribution=('DIRECT_CASE_FIT' if i>=initial else
                                'SHARED_INITIAL_LEDGER_UNIQUE_CHARGE' if owns_shared_fit else
                                'SHARED_INITIAL_COPY_LOGICAL_CHARGE'),
                            elapsed_seconds=(result['elapsed_seconds'] if i >= initial or owns_shared_fit else 0.),
                            physical_elapsed_seconds=(result['elapsed_seconds'] if i >= initial or owns_shared_fit else 0.),
                            logical_elapsed_seconds=result['elapsed_seconds'],
                            cache_read_elapsed_seconds=cache_read_elapsed,
                            proposal_elapsed_seconds=proposal_elapsed,
                            copied_cache=copied,response=result['response'])
                        row['best_so_far']=min(r['val_loss'] for r in case_rows+[row])
                        evidence.write(f'evaluation_{i:06d}',row)
                    expected_best=min(r['val_loss'] for r in case_rows+[row])
                    if row.get('best_so_far',expected_best)!=expected_best:
                        raise ValueError('Saved cumulative convergence record does not replay')
                    row['best_so_far']=expected_best
                    history.append(dict(coded=row['coded'],val_loss=row['val_loss']))
                    case_rows.append(row)
                    if i+1 in checkpoints:
                        best=min(range(i+1),key=lambda j:case_rows[j]['val_loss'])
                        assess_cases.append((case,i+1,dict(coded=case_rows[best]['coded'],
                            val_loss=case_rows[best]['val_loss'],evaluation_index=best)))
                if len(saved)>checkpoints[-1]: raise ValueError('Unexpected extra saved evaluations')
                selections=[]
                for cp in checkpoints:
                    j=min(range(cp),key=lambda k:case_rows[k]['val_loss'])
                    selections.append(dict(evaluations=cp,selected_evaluation_index=j,
                        coded=case_rows[j]['coded'],val_loss=case_rows[j]['val_loss']))
                summary['cases'].append(dict(case_id=case_id,case_key=case,partition_id=partition,
                    initialization_id=case['initialization_id'],method_id=case['method_id'],
                    optimizer_id=case['optimizer_id'],model_schedule_id=case['model_schedule_id'],
                    initialization_seed=case['initialization_seed'],optimizer_seed=case['optimizer_seed'],
                    checkpoint_selections=selections,evaluations=case_rows))
        partition_cases=[c for c in summary['cases'] if c['partition_id']==partition]
        freeze=dict(partition_id=partition,
            cases=[dict(case_key=c['case_key'],checkpoint_selections=c['checkpoint_selections'])
                   for c in partition_cases])
        freeze_key=digest(dict(contract=contract,freeze=freeze))
        freeze_dir=root/'search_freeze'/str(partition)
        with exclusive_run(freeze_dir):
            frozen=RunEvidence(freeze_dir,dict(contract=contract,partition_id=partition),
                              freeze_key,resume=resume)
            try:
                if frozen.read('search_freeze') != freeze:
                    raise ValueError('Frozen search selection changed')
            except FileNotFoundError:
                frozen.write('search_freeze',freeze)
        assessment_jobs.append((partition,xx,yy,x[assessment_idx],y[assessment_idx],local,assess_cases))
    for partition,xx,yy,xa,ya,local,assess_cases in assessment_jobs:
        summary['assessment'][str(partition)]=_assessment(xx,yy,xa,ya,metadata,local,dataset,
            partition,assess_cases,root/'assessment',contract,resume)
    all_rows=[r for c in summary['cases'] for r in c['evaluations']]
    shared_records=[]
    for path in (root/'shared_initial').glob('*/evaluation.json'):
        raw=json.loads(path.read_text())
        key=raw.get('payload',{}).get('shared_key')
        if not isinstance(key,dict) or digest(key)!=path.parent.name:
            raise ValueError('Shared initialization ledger identity differs')
        ledger=RunEvidence(path.parent,key,digest(key),resume=True)
        payload=ledger.read('evaluation')
        if any(p.name not in {'.lock','identity.json','evaluation.json'} for p in path.parent.iterdir()):
            raise ValueError('Shared initialization ledger contains unknown evidence')
        shared_records.append(payload)
    if (len(list((root/'shared_initial').iterdir()))!=len(shared_records)
            or len(shared_records)!=initial*len(protocol['model_schedule_ids'])*len(protocol['partition_ids'])):
        raise ValueError('Shared initialization ledger is incomplete or has unknown scope')
    summary['shared_initial_physical']={'evaluation_count':len(shared_records),
        'model_fits':sum(r['actual_model_fits'] for r in shared_records),
        'elapsed_seconds':sum(r['elapsed_seconds'] for r in shared_records),
        'attribution':'Unique shared source work is charged to canonical Planned_CCD case rows; this is accounting attribution, not method-specific physical cost. Ledger total is not added a second time.'}
    summary['runtime_totals']=dict(schema='pilot-runtime-totals-v1',status='PILOT_RUNNABLE',
        logical_model_fits=sum(r['logical_model_fits'] for r in all_rows),
        physical_model_fits=(sum(r['physical_model_fits'] for r in all_rows)+
            sum(r['actual_model_fits'] for r in summary['capacity_calibration'])+
            sum(v.get('actual_model_fits',0) for v in summary['assessment'].values())),
        proposal_elapsed_seconds=sum(r['proposal_elapsed_seconds'] for r in all_rows),
        evaluation_elapsed_seconds=sum(r['elapsed_seconds'] for r in all_rows),
        logical_evaluation_elapsed_seconds=sum(r['logical_elapsed_seconds'] for r in all_rows),
        assessment_elapsed_seconds=sum(v.get('elapsed_seconds',0) for v in summary['assessment'].values()),
        calibration_elapsed_seconds=sum(r['elapsed_seconds'] for r in summary['capacity_calibration']),
        cache_read_elapsed_seconds=sum(r['cache_read_elapsed_seconds'] for r in all_rows),
        elapsed_seconds=sum(r['elapsed_seconds'] for r in all_rows)+
            sum(r['elapsed_seconds'] for r in summary['capacity_calibration'])+
            sum(v.get('elapsed_seconds',0) for v in summary['assessment'].values())+
            sum(r['proposal_elapsed_seconds'] for r in all_rows)+
            sum(r['cache_read_elapsed_seconds'] for r in all_rows),
        copied_cache_evaluations=sum(bool(r['copied_cache']) for c in summary['cases'] for r in c['evaluations']),
        replay_overhead='NOT_MEASURED; supervisor active-time ledger records full run overhead')
    atomic_json(root/'pilot_summary.json',summary)
    return summary

"""Reconstruct development-only crossed pilot contrasts and measured costs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from extended.common import atomic_json, digest

SCHEMA = 'research-extension-pilot-v1'


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _assessment_rows(assessment):
    if not isinstance(assessment, dict) or assessment.get('label') != 'PILOT_DEVELOPMENT_ONLY':
        raise ValueError('Missing or invalid development-only assessment partition record')
    rows=assessment.get('records')
    if not isinstance(rows,list):
        raise ValueError('Assessment records are missing')
    return rows


def _case_key(row):
    required = ('partition_id','optimizer_id','model_schedule_id','method_id','checkpoint_evaluations')
    if any(k not in row for k in required):
        raise ValueError('Assessment row is missing crossed design keys')
    return tuple(row[k] for k in required)


def _crossed_assessment(dataset_id, rows, protocol, task):
    selected = {}
    for row in rows:
        if row.get('label') != 'PILOT_DEVELOPMENT_ONLY':
            raise ValueError('Assessment row is not labelled PILOT_DEVELOPMENT_ONLY')
        key = _case_key(row)
        if 'assessment_loss' not in row:
            raise ValueError('Assessment loss is missing')
        if row.get('final_outcomes_used', False):
            raise ValueError('Pilot assessment claims final outcome use')
        value=float(row['assessment_loss'])
        if not np.isfinite(value):
            raise ValueError('Non-finite assessment loss in pilot record')
        if key in selected:
            raise ValueError('Duplicate assessment crossed cell')
        labels=np.asarray(row.get('labels')); predictions=np.asarray(row.get('predictions'))
        if labels.ndim!=1 or predictions.shape!=labels.shape or len(labels)!=row.get('assessment_rows'):
            raise ValueError('Assessment labels/predictions have invalid dimensions')
        if task=='classification':
            reconstructed=1-float(f1_score(labels,predictions,average='macro',labels=[0,1],zero_division=0))
        else:
            reconstructed=float(np.sqrt(np.mean((labels.astype(float)-predictions.astype(float))**2)))
        if not np.isclose(reconstructed,value,rtol=1e-12,atol=1e-12):
            raise ValueError('Assessment loss does not reconstruct from saved labels and predictions')
        selected[key]=value
    expected={(p,o,m,method,cp) for p in protocol['partition_ids']
        for o in protocol['optimizer_ids'] for m in protocol['model_schedule_ids']
        for method in protocol['methods'] for cp in protocol['checkpoints']}
    if set(selected)!=expected:
        missing=expected-set(selected); extra=set(selected)-expected
        raise ValueError(f'Assessment crossed product is incomplete or has unknown keys; missing={len(missing)} extra={len(extra)}')
    groups={}
    for (partition,optimizer,schedule,method,checkpoint),loss in selected.items():
        groups.setdefault((partition,checkpoint),{}).setdefault((optimizer,schedule),{})[method]=loss
    results=[]
    for (partition,checkpoint),cells in sorted(groups.items()):
        paired=[]
        for (optimizer,schedule),methods in sorted(cells.items()):
            if set(methods)!=set(protocol['methods']):
                raise ValueError('Assessment paired method cell is incomplete or duplicated')
            paired.append(dict(optimizer_id=optimizer,model_schedule_id=schedule,
                planned_assessment_loss=methods['Planned_CCD'],
                adaptive_assessment_loss=methods['Sequential_CCD_GP'],
                adaptive_minus_planned=methods['Sequential_CCD_GP']-methods['Planned_CCD']))
        effect=np.array([r['adaptive_minus_planned'] for r in paired],dtype=float)
        opt_ids=sorted({r['optimizer_id'] for r in paired})
        schedule_ids=sorted({r['model_schedule_id'] for r in paired})
        matrix=np.full((len(opt_ids),len(schedule_ids)),np.nan)
        for r in paired:
            matrix[opt_ids.index(r['optimizer_id']),schedule_ids.index(r['model_schedule_id'])]=r['adaptive_minus_planned']
        complete=bool(matrix.size and np.isfinite(matrix).all())
        if complete:
            optimizer_means=matrix.mean(axis=1)
            model_means=matrix.mean(axis=0)
            interaction=matrix-optimizer_means[:,None]-model_means[None,:]+matrix.mean()
            optimizer_sd=float(np.std(optimizer_means,ddof=1)) if len(optimizer_means)>1 else None
            model_sd=float(np.std(model_means,ddof=1)) if len(model_means)>1 else None
            interaction_rms=float(np.sqrt(np.mean(interaction**2)))
        else:
            optimizer_sd=model_sd=interaction_rms=None
        results.append(dict(dataset_id=dataset_id,partition_id=partition,
            checkpoint_evaluations=checkpoint,paired_cells=paired,
            complete_crossed_matrix=complete,optimizer_mean_sd_conditional_on_sampled_models=optimizer_sd,
            model_mean_sd_conditional_on_sampled_optimizers=model_sd,
            interaction_residual_rms=interaction_rms,
            interpretation='Descriptive crossed pilot structure; no independent variance-component or population-level inference.'))
    return results


def _verify_shared_initial(root, summary, contract, protocol):
    initial=int(protocol['initial_evaluations'])
    capacities=summary.get('partition_capacities',{})
    expected={}
    for case_row in summary.get('cases',[]):
        case=case_row['case_key']; part=case['partition_id']
        for evaluation in case_row['evaluations'][:initial]:
            key=(part,case['model_schedule_id'],tuple(evaluation['coded']),evaluation['occurrence_id'])
            shared_key=dict(contract=contract,partition_id=part,
                model_schedule_id=case['model_schedule_id'],coded=evaluation['coded'],
                occurrence_id=evaluation['occurrence_id'],fold_seeds=evaluation['fold_seeds'],
                capacity=capacities[str(part)])
            previous=expected.setdefault(key,(shared_key,evaluation))
            if previous[0]!=shared_key:
                raise ValueError('Shared initial cell has inconsistent fit identity across cases')
    observed={}
    shared_root=root/'shared_initial'
    for path in shared_root.glob('*/evaluation.json'):
        envelope=_json(path)
        payload=envelope.get('payload')
        shared_key=payload.get('shared_key') if isinstance(payload,dict) else None
        if not isinstance(shared_key,dict) or digest(shared_key)!=path.parent.name:
            raise ValueError('Shared initial ledger identity does not reconstruct')
        identity=dict(contract_sha256=digest(shared_key),run_key=digest(shared_key))
        _check_envelope(path,identity)
        if any(p.name not in {'.lock','identity.json','evaluation.json'} for p in path.parent.iterdir()):
            raise ValueError('Shared initial ledger contains unexpected files')
        key=(shared_key['partition_id'],shared_key['model_schedule_id'],
             tuple(shared_key['coded']),shared_key['occurrence_id'])
        if key in observed or key not in expected or expected[key][0]!=shared_key:
            raise ValueError('Shared initial ledger has duplicate or unexpected fit')
        summary_row=expected[key][1]
        if (payload['val_loss']!=summary_row['val_loss'] or
                payload['actual_model_fits']!=summary_row['actual_model_fits'] or
                [f['model_seed'] for f in payload['folds']]!=summary_row['model_seeds']):
            raise ValueError('Shared initial fit differs from its case summary')
        observed[key]=payload
    if set(observed)!=set(expected) or len(list(shared_root.iterdir()))!=len(observed):
        raise ValueError('Shared initial physical ledger is incomplete')
    totals=summary.get('shared_initial_physical',{})
    expected_totals=dict(evaluation_count=len(observed),
        model_fits=sum(p['actual_model_fits'] for p in observed.values()),
        elapsed_seconds=sum(p['elapsed_seconds'] for p in observed.values()),
        attribution='Unique shared source work is charged to canonical Planned_CCD case rows; this is accounting attribution, not method-specific physical cost. Ledger total is not added a second time.')
    if totals!=expected_totals:
        raise ValueError('Shared initial cost summary does not reconstruct from fit records')
    return expected_totals


def _runtime(dataset_id, summary, shared):
    totals=summary.get('runtime_totals') or {}
    cases=summary.get('cases') or []
    evals=[e for case in cases for e in case.get('evaluations',[])]
    if not evals:
        raise ValueError('Pilot evaluation evidence is missing')
    required = ('actual_model_fits', 'logical_model_fits', 'physical_model_fits',
                'elapsed_seconds', 'proposal_elapsed_seconds', 'copied_cache')
    for evaluation in evals:
        if any(key not in evaluation for key in required):
            raise ValueError('Evaluation cost evidence is incomplete')
        for key in required[:-1]:
            value=evaluation[key]
            if isinstance(value, bool) or not isinstance(value, (int,float)) or not np.isfinite(value) or value < 0:
                raise ValueError(f'Invalid evaluation cost field: {key}')
    actual_search=sum(e['actual_model_fits'] for e in evals)
    logical=sum(e['logical_model_fits'] for e in evals)
    physical_search=sum(e['physical_model_fits'] for e in evals)
    evaluation_seconds=sum(e['elapsed_seconds'] for e in evals)
    logical_evaluation_seconds=sum(e.get('logical_elapsed_seconds',e['elapsed_seconds']) for e in evals)
    proposal_seconds=sum(e['proposal_elapsed_seconds'] for e in evals)
    assessment_records=summary.get('assessment') or {}
    assessment_seconds=0.0
    if isinstance(assessment_records,dict):
        for value in assessment_records.values():
            if isinstance(value,dict) and isinstance(value.get('elapsed_seconds'),(int,float)):
                assessment_seconds += float(value['elapsed_seconds'])
    calibration=summary.get('capacity_calibration') or []
    for row in calibration:
        if any(key not in row for key in ('elapsed_seconds','actual_model_fits')):
            raise ValueError('Capacity calibration cost evidence is incomplete')
    calibration_seconds=sum(float(row['elapsed_seconds']) for row in calibration)
    calibration_fits=sum(int(row['actual_model_fits']) for row in calibration)
    assessment_fits=sum(int(v.get('actual_model_fits',0)) for v in assessment_records.values()
                        if isinstance(v,dict))
    cache_read_seconds=sum(e.get('cache_read_elapsed_seconds',0.) for e in evals)
    evaluation_seconds=sum(e['elapsed_seconds'] for e in evals)
    expected=dict(logical_model_fits=logical,
        physical_model_fits=physical_search+calibration_fits+assessment_fits,
        proposal_elapsed_seconds=proposal_seconds,
        evaluation_elapsed_seconds=evaluation_seconds,
        logical_evaluation_elapsed_seconds=logical_evaluation_seconds,
        assessment_elapsed_seconds=assessment_seconds,
        calibration_elapsed_seconds=calibration_seconds,
        cache_read_elapsed_seconds=cache_read_seconds,
        elapsed_seconds=evaluation_seconds+assessment_seconds+calibration_seconds+proposal_seconds+cache_read_seconds,
        copied_cache_evaluations=sum(bool(e['copied_cache']) for e in evals))
    for key,value in expected.items():
        if key not in totals or not np.isclose(float(totals[key]),float(value),rtol=1e-12,atol=1e-9):
            raise ValueError(f'Runtime summary does not reconstruct from evidence: {key}')
    return dict(dataset_id=dataset_id,
        actual_model_fits=actual_search+calibration_fits+assessment_fits,
        physical_model_fits=expected['physical_model_fits'],logical_model_fits=logical,
        physical_evaluation_seconds=sum(e.get('physical_elapsed_seconds',e['elapsed_seconds']) for e in evals),
        evaluation_seconds=evaluation_seconds,proposal_seconds=proposal_seconds,
        assessment_seconds=assessment_seconds,calibration_seconds=calibration_seconds,
        copied_cache_evaluations=expected['copied_cache_evaluations'],
        copied_cache_duration='NOT_MEASURED')


def _check_envelope(path, expected_identity, expected_payload=None):
    record=_json(path)
    if record.get('identity')!=expected_identity or record.get('payload_sha256')!=digest(record.get('payload')):
        raise ValueError(f'RunEvidence identity/checksum failed: {path}')
    if expected_payload is not None and record.get('payload')!=expected_payload:
        raise ValueError(f'Summary disagrees with immutable evidence: {path}')
    return record['payload']


def _verify_calibration(root, summary, contract, protocol, task):
    grid=protocol['capacity_grid']
    points=[[-1,0,0,0],[1,0,0,0]]
    records=summary.get('capacity_calibration')
    expected={(part,int(capacity),tuple(point),occurrence)
              for part in protocol['partition_ids'] for occurrence,point in enumerate(points)
              for capacity in grid}
    indexed={}
    for row in records if isinstance(records,list) else []:
        try:
            key=(row['partition_id'],int(row['capacity']),tuple(row['coordinate']),row['occurrence_id'])
        except (KeyError,TypeError):
            raise ValueError('Capacity calibration row is missing design coordinates')
        if key not in expected or key in indexed:
            raise ValueError('Unexpected or duplicate capacity calibration cell')
        identity=dict(contract=contract,partition_id=key[0],capacity=key[1],
                      coordinate=list(key[2]),occurrence_id=key[3],fold_seeds=row.get('fold_seeds'))
        run_key=digest(identity)
        if row.get('evidence_key')!=run_key:
            raise ValueError('Capacity calibration evidence identity does not reconstruct')
        payload=_check_envelope(root/'capacity_calibration'/str(key[0])/run_key/'evaluation.json',
            dict(contract_sha256=digest(identity),run_key=run_key))
        fold_scores=[dict(fold_id=f['fold_id'],val_loss=f['val_loss'],
            metrics={k:f[k] for k in ('rmse','macro_f1','log_loss') if k in f}) for f in payload['folds']]
        reconstructed=dict(partition_id=key[0],capacity=key[1],coordinate=list(key[2]),
            occurrence_id=key[3],fold_seeds=row.get('fold_seeds'),
            model_seeds=[f['model_seed'] for f in payload['folds']],
            training_devices=[f.get('training_device') for f in payload['folds']],
            fold_scores=fold_scores,val_loss=payload['val_loss'],
            elapsed_seconds=payload['elapsed_seconds'],actual_model_fits=payload['actual_model_fits'],
            evidence_key=run_key)
        if row!=reconstructed:
            raise ValueError('Capacity calibration summary differs from immutable evidence')
        indexed[key]=row
    if set(indexed)!=expected:
        raise ValueError('Capacity calibration does not cover the complete partition by rate by capacity grid')
    for part in protocol['partition_ids']:
        identity=dict(contract=contract,partition_id=part,capacity_grid=list(grid),
            selection_rule='smallest within frozen tolerance of largest at low learning rate')
        run_key=digest(identity)
        payload=_check_envelope(root/'capacity_calibration'/str(part)/'selection'/'selection.json',
            dict(contract_sha256=digest(identity),run_key=run_key))
        low=[indexed[(part,int(capacity),tuple(points[0]),0)] for capacity in grid]
        largest=low[-1]
        tolerance=.01*abs(largest['val_loss']) if task=='regression' else .005
        chosen=next((row['capacity'] for row in low
            if (row['val_loss']<=largest['val_loss']+tolerance if task=='regression'
                else 1-row['val_loss'] >= 1-largest['val_loss']-tolerance)),grid[-1])
        expected_payload=dict(capacity=int(chosen),low_rate_largest_capacity=int(grid[-1]),
            reference_val_loss=largest['val_loss'],tolerance=tolerance)
        if payload!=expected_payload or summary.get('partition_capacities',{}).get(str(part))!=chosen:
            raise ValueError('Capacity selection does not reconstruct from calibration evidence')


def _verify_ledgers(destination,dataset_id,summary,protocol):
    from extended.seed_design import enumerate_cases
    root=Path(destination)/dataset_id
    contract=summary.get('contract')
    if not isinstance(contract,dict) or contract.get('protocol_sha256')!=digest(protocol):
        raise ValueError('Dataset pilot contract differs from the frozen protocol')
    if _json(root/'pilot_contract.json')!=contract:
        raise ValueError('Dataset summary differs from frozen pilot contract')
    outer=_json(Path(destination)/'measurement_contract.json')['datasets'][dataset_id]
    if (contract.get('manifest_sha256')!=outer['manifest_sha256'] or
        contract.get('input_hashes',{}).get('x_sha256')!=outer['x_sha256'] or
        contract.get('input_hashes',{}).get('y_sha256')!=outer['y_sha256'] or
        contract.get('input_hashes',{}).get('row_ids_sha256')!=outer['row_ids_sha256']):
        raise ValueError('Dataset summary contract disagrees with outer frozen data identity')
    _verify_calibration(root,summary,contract,protocol,contract['source_identity']['task'])
    cases=summary.get('cases')
    expected_cases=enumerate_cases([dataset_id],protocol['partition_ids'],protocol['methods'],
        protocol['optimizer_ids'],protocol['model_schedule_ids'],master_seed=protocol['master_seed'],
        initialization_ids=[protocol['initialization']])
    if not isinstance(cases,list) or len(cases)!=len(expected_cases):
        raise ValueError('Pilot summary case count differs from the frozen crossed design')
    seen=set(); indexed={}
    for row in cases:
        case=row.get('case_key')
        if case not in expected_cases or case['case_identity'] in seen:
            raise ValueError('Unknown or duplicate pilot case')
        seen.add(case['case_identity']); indexed[case['case_identity']]=row
        capacity=summary.get('partition_capacities',{}).get(str(case['partition_id']))
        # The pilot engine records the selected capacity in its summary contract when available.
        if capacity is None:
            capacity=summary.get('selected_capacities',{}).get(str(case['partition_id']))
        if capacity is None:
            raise ValueError('Selected per-partition capacity is absent from pilot summary')
        case_contract=dict(contract,case=case,capacity=capacity)
        case_id=hashlib.sha256(case['case_identity'].encode()).hexdigest()[:20]
        directory=(root/str(case['partition_id'])/case['initialization_id']/str(case['optimizer_id'])/
                   str(case['model_schedule_id'])/case['method_id'])
        evaluations=row.get('evaluations')
        if not isinstance(evaluations,list) or len(evaluations)!=protocol['checkpoints'][-1]:
            raise ValueError('Case evaluation ledger is incomplete')
        expected_files={f'evaluation_{i:06d}.json' for i in range(len(evaluations))}
        if {p.name for p in directory.glob('evaluation_*.json')} != expected_files:
            raise ValueError('Case evaluation ledger contains missing or unexpected records')
        identity={'contract_sha256':digest(case_contract),'run_key':case_id}
        for i,evaluation in enumerate(evaluations):
            if evaluation.get('evaluation_index')!=i:
                raise ValueError('Case evaluation indices are not a contiguous sequence')
            _check_envelope(directory/f'evaluation_{i:06d}.json',identity,evaluation)
        expected_selections=[]
        for cp in protocol['checkpoints']:
            best=min(range(cp),key=lambda j:evaluations[j]['val_loss'])
            expected_selections.append(dict(evaluations=cp,selected_evaluation_index=best,
                coded=evaluations[best]['coded'],val_loss=evaluations[best]['val_loss']))
        if row.get('checkpoint_selections')!=expected_selections:
            raise ValueError('Checkpoint selections do not reconstruct from evaluation evidence')
    if len(seen)!=len(expected_cases):
        raise ValueError('Pilot cases do not cover the frozen crossed design')
    for part in protocol['partition_ids']:
        partition_cases=[c for c in cases if c['partition_id']==part]
        freeze=dict(partition_id=part,
            cases=[dict(case_key=c['case_key'],checkpoint_selections=c['checkpoint_selections'])
                   for c in partition_cases])
        freeze_key=digest(dict(contract=contract,freeze=freeze))
        _check_envelope(root/'search_freeze'/str(part)/'search_freeze.json',
            dict(contract_sha256=digest(dict(contract=contract,partition_id=part)),run_key=freeze_key),freeze)
    # Assessments are independently reconstructed from their immutable per-fit envelopes below.
    flat=[]
    for part in protocol['partition_ids']:
        assessment=summary.get('assessment',{}).get(str(part))
        rows=_assessment_rows(assessment)
        for row in rows:
            case=next((c for c in expected_cases if c['partition_id']==part and
                c['optimizer_id']==row.get('optimizer_id') and c['model_schedule_id']==row.get('model_schedule_id') and
                c['method_id']==row.get('method_id')),None)
            if case is None: raise ValueError('Assessment refers to unknown case')
            case_summary=indexed[case['case_identity']]
            selection=next((s for s in case_summary['checkpoint_selections'] if s['evaluations']==row.get('checkpoint_evaluations')),None)
            if selection is None or selection['selected_evaluation_index']!=row.get('selected_evaluation_index'):
                raise ValueError('Assessment checkpoint selection does not match search ledger')
            identity_data=dict(contract=contract,partition_id=part,case=case,
                checkpoint_evaluations=selection['evaluations'],selection=dict(coded=selection['coded'],
                    val_loss=selection['val_loss'],evaluation_index=selection['selected_evaluation_index']))
            run_key=digest(identity_data)
            envelope_identity={'contract_sha256':digest(identity_data),'run_key':run_key}
            p=root/'assessment'/str(part)/run_key/'assessment.json'
            payload=_check_envelope(p,envelope_identity,row)
            if payload['case_id']!=case['case_identity']:
                raise ValueError('Assessment case identity mismatch')
            flat.append(row)
    expected_assessments=len(expected_cases)*len(protocol['checkpoints'])
    if len(flat)!=expected_assessments:
        raise ValueError('Assessment ledgers are incomplete')
    return _verify_shared_initial(root,summary,contract,protocol)


def reconstruct_pilot(destination, protocol):
    destination=Path(destination)
    contract=_json(destination/'measurement_contract.json')
    if contract.get('protocol_sha256') != digest(protocol):
        raise ValueError('Planning protocol differs from frozen pilot contract')
    freeze_path=destination/'source_freeze.json'
    archive_path=destination/'source_snapshot.zip'
    if (not freeze_path.is_file() or not archive_path.is_file() or
            hashlib.sha256(freeze_path.read_bytes()).hexdigest()!=contract.get('source_freeze_sha256') or
            hashlib.sha256(archive_path.read_bytes()).hexdigest()!=contract.get('source_archive_sha256')):
        raise ValueError('Measurement contract source snapshot identity is missing or changed')
    if _json(freeze_path).get('protocol')!=protocol:
        raise ValueError('Frozen source snapshot protocol differs from planning protocol')
    summaries=[]
    for dataset_id in protocol['datasets']:
        path=destination/dataset_id/'pilot_summary.json'
        if not path.is_file():
            raise FileNotFoundError(f'Missing dataset pilot evidence: {path}')
        summary=_json(path)
        if summary.get('schema') != SCHEMA or summary.get('status') != 'PILOT_RUNNABLE':
            raise ValueError('Unexpected pilot summary schema/status')
        if summary.get('final_outcomes_used',False) or summary.get('main_assessment_used',False):
            raise ValueError('Pilot summary claims sealed outcome or main assessment use')
        if summary.get('protocol_sha256') not in (None, digest(protocol)):
            raise ValueError('Pilot summary protocol hash differs from frozen protocol')
        if summary.get('dataset_id') not in (None, dataset_id):
            raise ValueError('Pilot summary dataset identity differs from its directory')
        outer_dataset=contract.get('datasets',{}).get(dataset_id,{})
        dataset_contract=summary.get('contract') or {}
        if dataset_contract.get('source_identity')!=outer_dataset.get('source_metadata'):
            raise ValueError('Pilot summary source metadata differs from the frozen measurement contract')
        summaries.append((dataset_id,summary))

    crossed=[];runtime=[];source_hashes={}
    for dataset_id,summary in summaries:
        shared=_verify_ledgers(destination,dataset_id,summary,protocol)
        assessment=summary.get('assessment') or {}
        if isinstance(assessment,dict) and assessment.get('label') not in (None,'PILOT_DEVELOPMENT_ONLY'):
            raise ValueError('Assessment is not development-only')
        metadata=(summary.get('contract') or {}).get('source_identity',{})
        task=metadata.get('task') or ('regression' if dataset_id=='synthetic_fixture' else None)
        if task not in ('classification','regression'):
            raise ValueError(f'Cannot establish task metric for {dataset_id}')
        rows=[row for part in protocol['partition_ids']
              for row in _assessment_rows(assessment.get(str(part)))]
        crossed.extend(_crossed_assessment(dataset_id,rows,protocol,task))
        runtime.append(_runtime(dataset_id,summary,shared))
        for path in (destination/dataset_id).rglob('*.json'):
            source_hashes[path.relative_to(destination).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()

    report=dict(schema='research-extension-planning-v1',status='MAIN_NOT_READY',readiness='UNRESOLVED',
        protocol_sha256=digest(protocol),measurement_contract_sha256=hashlib.sha256((destination/'measurement_contract.json').read_bytes()).hexdigest(),
        evidence_sha256=source_hashes,crossed_assessment=crossed,runtime_observed=runtime,
        runtime_scenario=dict(status='MEASURED_PILOT_COSTS_ONLY',
            measured_scope='Observed physical fitting, evaluation, proposal, copied-cache, and pilot assessment costs as captured per dataset.',
            missing_later_stage_costs=['response checks','frozen refits','timing sessions','final prediction/reporting','oracle/verification stages'],
            full_main_runtime_projection=None),
        precision=dict(status='UNRESOLVED',reason='Finite final-sample precision/allocation evidence is absent; pilot cells are nested/crossed and are not independent repeat units.'),
        interpretation='Pilot contrasts describe the sampled development partitions, optimizer IDs, model schedules, and checkpoints. They do not select a winner or establish main-study readiness.',
        final_outcomes_used=False,main_assessment_used=False)
    return report


def summarize_pilot(destination, protocol):
    report=reconstruct_pilot(destination,protocol)
    atomic_json(Path(destination)/'planning_report.json',report)
    return report

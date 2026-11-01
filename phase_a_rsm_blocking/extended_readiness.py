"""Fail-closed verification before any real final labels are deserialized."""
from pathlib import Path
import hashlib
import json

import numpy as np

from extended_common import atomic_json,digest
from extended_final import freeze_selections,verify_gate,load_verified,load_prepared_model,model_identity
from extended_holdout import assert_development_unopened
from extended_timing import verify_timing


def verify_responses(destination,protocol,frozen):
    destination=Path(destination)
    response=json.loads((destination/'response_analysis.json').read_text())
    if response['protocol_sha256']!=digest(protocol) or response['freeze_sha256']!=digest(frozen):
        raise ValueError('Response checks belong to another campaign')
    expected=protocol['splits']*protocol['seeds']*len(protocol['datasets'])
    if len(response['records'])!=expected:
        raise ValueError('Missing response-check cases')
    for case in response['records']:
        directory=destination/'response_checks'/case['dataset']/f'split_{case["split_id"]:02d}'/f'seed_{case["seed_id"]:02d}'
        identity,rows=load_verified(directory)
        if (identity['contract_sha256']!=digest(dict(protocol=protocol,freeze_sha256=digest(frozen)))
                or identity['run_key']!=[case['dataset'],case['split_id'],case['seed_id'],'response_checks']):
            raise ValueError('Response check identity differs')
        if any(case[k]!=v for k,v in rows['summary'].items()):
            raise ValueError('Response analysis differs from raw case summary')
        for region in ['global','local']:
            targets=[r for r in case['targets'] if r['region']==region]
            if len(targets)!=protocol['response_checks'][region+'_points']:
                raise ValueError('Response panel size differs')
            actual=[]
            for i,target in enumerate(targets):
                values=[]
                for repeat in range(protocol['response_checks']['replicates']):
                    row=rows[f'{region}_{i:04d}_repeat_{repeat:02d}']
                    if row['coded']!=target['coded']:
                        raise ValueError('Response target has the wrong coordinates')
                    values.append(row['val_loss'])
                if target['response_values']!=values or not np.isclose(np.mean(values),target['mean'],rtol=1e-12):
                    raise ValueError('Response target mean differs from raw observations')
                actual.append(float(np.mean(values)))
            for row in case['assessments']:
                if row.get('region')!=region or row['status']!='OBSERVED':
                    continue
                mean=np.asarray(row['predictions']);sd=np.asarray(row['standard_deviations'])
                residual=np.asarray(actual)-mean
                reconstructed=float(np.linalg.norm(residual)/np.sqrt(len(actual)))
                if not np.isclose(reconstructed,row['rmse'],rtol=1e-12,atol=1e-12):
                    raise ValueError('Response prediction RMSE does not reconstruct')
                if row['observed_mean']!=actual or (sd<0).any():
                    raise ValueError('Response prediction uses different check targets')
                coverage=float(np.mean(np.abs(residual)<=row['interval_critical_value']*sd))
                if coverage!=row['coverage95']:
                    raise ValueError('Response interval coverage does not reconstruct')
    return response


def verify_readiness(destination,protocol,arrays):
    destination=Path(destination)
    if protocol['mode']!='full':
        raise ValueError('Scientific readiness applies only to a frozen full campaign')
    frozen=freeze_selections(destination,protocol);verify_gate(destination,protocol,frozen)
    for bundle in arrays.values():
        assert_development_unopened(bundle)
    plan=json.loads((destination/'planning_report.json').read_text())
    if (plan!=protocol['planning_report'] or plan['status']!='READY_FOR_MAIN'
            or (protocol['splits'],protocol['seeds'])!=(plan['recommendation']['splits'],plan['recommendation']['seeds'])
            or plan['final_outcomes_used']):
        raise ValueError('The main campaign differs from its frozen development-only repeat plan')
    verify_responses(destination,protocol,frozen)
    simulation=json.loads((destination/'simulation_validation.json').read_text())
    if (simulation['protocol_sha256']!=digest(protocol) or simulation['final_outcomes_accessed']
            or len(simulation['oracle_checks'])!=5*protocol['simulation_controls']['repeats']
            or len(simulation['records'])!=20*protocol['simulation_controls']['repeats']
            or any(r['max_absolute_discrepancy']>1e-10 for r in simulation['oracle_checks'])):
        raise ValueError('Known-structure validation is incomplete or failed')
    for case in simulation['records']:
        _,raw=load_verified(destination/'simulation_controls'/case['case']/f'repeat_{case["repeat"]:02d}'/case['method'])
        if raw['summary']!=case or sum(k.startswith('evaluation_') for k in raw)!=protocol['configuration_evaluations']:
            raise ValueError('Simulation summary differs from raw controls')
    manifest=json.loads((destination/'model_manifest.json').read_text())
    expected={digest(model_identity(r)) for r in frozen['selections'] if r['coded'] is not None}
    if (set(manifest['models'])!=expected or manifest['protocol_sha256']!=digest(protocol)
            or manifest['freeze_sha256']!=digest(frozen) or manifest['final_outcomes_accessed']):
        raise ValueError('Prepared model coverage or provenance differs')
    devices=set()
    for key,fit in manifest['models'].items():
        load_prepared_model(destination,protocol,frozen,key)
        devices.add(fit['training_device'])
        if protocol['device']=='cuda' and fit['identity']['method']!='Baseline_Linear' and not fit['training_device'].startswith('cuda'):
            raise ValueError('Requested GPU training silently fell back to CPU')
    timing=verify_timing(destination,protocol)
    if timing['scope']!='SEPARATED_BATCH_SESSIONS':
        raise ValueError('Scientific timing sessions were not executed')
    environment=dict(status='VERIFIED_PREFINAL',protocol_sha256=digest(protocol),
        declared_dependencies=protocol['dependencies'],platform=protocol['platform'],accelerator=protocol['accelerator'],
        observed_training_devices=sorted(devices),final_outcomes_accessed=False,
        limitations=['Pipeline access controls are not an OS sandbox against deliberate raw-file access.',
                     'Working repeated-partition inference does not imply independent datasets.'])
    atomic_json(destination/'environment_verification.json',environment)
    files=['response_analysis.json','planning_report.json','model_manifest.json','timing_summary.json',
           'simulation_validation.json','environment_verification.json']
    # Bind every raw response/control envelope as well as their checked summaries.
    files += [p.relative_to(destination).as_posix() for base in ['response_checks','simulation_controls']
              for p in (destination/base).rglob('*.json')]
    result=dict(status='READY_FOR_FINAL_RELEASE',protocol_sha256=digest(protocol),freeze_sha256=digest(frozen),
        verified_artifacts={name:hashlib.sha256((destination/name).read_bytes()).hexdigest() for name in files})
    atomic_json(destination/'readiness.json',result)
    return result

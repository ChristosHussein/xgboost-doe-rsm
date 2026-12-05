"""Batch timing of frozen models in separated measurement sessions."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from extended.common import RunEvidence,atomic_json,digest,exclusive_run
from extended.final import verify_gate,load_verified,load_prepared_model,model_identity
from extended.holdout import load_development,assert_development_unopened
from extended.models import profile_booster,pinned_cpu
from extended.session import checkpoint_boundary,remaining_seconds,SessionBudgetReached


def _now():
    return datetime.now(timezone.utc).isoformat()


def _linear_profile(model,panel,*,warmups,calls):
    ids=np.linspace(0,len(panel)-1,min(32,len(panel),calls),dtype=int)
    panel=np.asarray(panel)[ids]
    with pinned_cpu() as core:
        for i in range(warmups):
            model.predict(panel[i%len(panel):i%len(panel)+1])
        raw=[]
        for i in range(calls):
            start=time.perf_counter_ns()
            model.predict(panel[i%len(panel):i%len(panel)+1])
            raw.append((time.perf_counter_ns()-start)/1000)
    return dict(median_us=float(np.median(raw)),raw_us=raw,warmups=warmups,timed_calls=calls,
        panel_rows=len(panel),panel_indices=ids.tolist(),panel_sha256=hashlib.sha256(panel.tobytes()).hexdigest(),
        pinned_cpu_core=core,operation='native linear predict on one prepared numeric row; preprocessing excluded')


def profile_batch(destination,protocol,arrays,*,session,resume):
    destination=Path(destination)
    frozen=json.loads((destination/'frozen_selections.json').read_text())
    verify_gate(destination,protocol,frozen)
    manifest=json.loads((destination/'model_manifest.json').read_text())
    if manifest['protocol_sha256']!=digest(protocol) or manifest['freeze_sha256']!=digest(frozen):
        raise ValueError('Timing uses a different frozen model manifest')
    keys={digest(model_identity(r)) for r in frozen['selections'] if r['coded'] is not None
          and not r['policy'].startswith('incumbent_')}
    directory=destination/'timing'/f'session_{session:02d}'
    identity=dict(protocol=protocol,freeze_sha256=digest(frozen),model_manifest_sha256=digest(manifest))
    measurements=[]
    with exclusive_run(directory):
        run=RunEvidence(directory,identity,['timing',session],resume=resume)
        if (directory/'summary.json').exists():
            _,saved=load_verified(directory)
            if len(saved)!=len(keys)+1:
                raise ValueError('Timing session has an incomplete ledger')
            return saved['summary']
        for index,key in enumerate(sorted(keys)):
            checkpoint_boundary()
            name=f'measurement_{index:06d}'
            if (directory/(name+'.json')).exists():
                row=run.read(name)
                if row['model_key']!=key:
                    raise ValueError('Timing model order changed on resume')
            else:
                fit=manifest['models'][key]
                bundle=arrays[fit['identity']['dataset']]
                assert_development_unopened(bundle)
                model=load_prepared_model(destination,protocol,frozen,key)
                task=protocol['datasets'][fit['identity']['dataset']]
                raw_panel=np.asarray(task['latency_panel']) if 'latency_panel' in task else bundle.x
                panel=model[:-1].transform(raw_panel)
                started=_now()
                with threadpool_limits(limits=1):
                    if fit['identity']['method'] in {'Baseline_Linear','Baseline_Ridge'}:
                        timing=_linear_profile(model[-1],panel,warmups=protocol['timing']['warmups'],calls=protocol['timing']['calls'])
                    else:
                        timing=profile_booster(model[-1].get_booster(),panel,
                            warmup=protocol['timing']['warmups'],calls=protocol['timing']['calls'])
                row=dict(model_key=key,session=session,process_id=os.getpid(),model_sha256=fit['model_sha256'],
                    source_panel_sha256=digest(raw_panel.tolist()),
                    started_at_utc=started,ended_at_utc=_now(),**timing)
                run.write(name,row)
            measurements.append(row)
        summary=dict(session=session,ended_at_utc=_now(),measurements=measurements,
                     final_outcomes_accessed=False)
        run.write('summary',summary)
    return summary


def verify_timing(destination,protocol):
    destination=Path(destination)
    manifest=json.loads((destination/'model_manifest.json').read_text())
    models={};sources={};previous_end=None
    frozen=json.loads((destination/'frozen_selections.json').read_text())
    expected_keys={digest(model_identity(r)) for r in frozen['selections'] if r['coded'] is not None
                   and not r['policy'].startswith('incumbent_')}
    for session in range(protocol['timing']['sessions']):
        directory=destination/'timing'/f'session_{session:02d}'
        identity,records=load_verified(directory)
        if (identity['contract_sha256']!=digest(dict(protocol=protocol,
                freeze_sha256=manifest['freeze_sha256'],model_manifest_sha256=digest(manifest)))
                or identity['run_key']!=['timing',session]):
            raise ValueError('Timing session identity differs from the frozen models')
        rows=[records[k] for k in sorted(records) if k.startswith('measurement_')]
        if len(rows)!=len(expected_keys) or {r['model_key'] for r in rows}!=expected_keys:
            raise ValueError('Timing session does not cover every frozen selection')
        if records['summary']['measurements']!=rows:
            raise ValueError('Timing summary differs from raw session observations')
        start=min(datetime.fromisoformat(r['started_at_utc']) for r in rows)
        if previous_end is not None and (start-previous_end).total_seconds()<protocol['timing']['min_gap_seconds']:
            raise ValueError('Timing sessions are not separated by the declared gap')
        previous_end=datetime.fromisoformat(records['summary']['ended_at_utc'])
        pids={r['process_id'] for r in rows}
        if protocol['mode']=='full' and len(pids)!=1:
            raise ValueError('A scientific timing session must run in its own process')
        # PID reuse after a process exits is legal; timestamps/gaps identify sessions.
        for row in rows:
            raw=np.asarray(row['raw_us'],float)
            if (len(raw)!=protocol['timing']['calls'] or not np.isfinite(raw).all() or np.any(raw<=0)
                    or float(np.median(raw))!=row['median_us']
                    or row['model_sha256']!=manifest['models'][row['model_key']]['model_sha256']):
                raise ValueError('Raw latency or model binding does not reconstruct')
            compact={k:v for k,v in row.items() if k!='raw_us'}
            models.setdefault(row['model_key'],[]).append(compact)
        for path in directory.glob('*.json'):
            sources[path.relative_to(destination).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    if any(len(v)!=protocol['timing']['sessions'] for v in models.values()):
        raise ValueError('Incomplete per-model measurement sessions')
    result=dict(protocol_sha256=digest(protocol),models=models,sessions=protocol['timing']['sessions'],
        scope='SYNTHETIC_EXECUTION_ONLY' if protocol['mode']=='smoke' else 'SEPARATED_BATCH_SESSIONS',
        source_sha256=sources,min_gap_seconds=protocol['timing']['min_gap_seconds'])
    atomic_json(destination/'timing_summary.json',result)
    return result


def run_timing_sessions(destination,protocol,arrays,*,resume):
    destination=Path(destination)
    worker=Path(__file__).resolve().parents[1]/'scripts/profile_extended_models.py'
    for session in range(protocol['timing']['sessions']):
        path=destination/'timing'/f'session_{session:02d}'/'summary.json'
        if path.exists():
            continue
        if session:
            previous=json.loads((destination/'timing'/f'session_{session-1:02d}'/'summary.json').read_text())['payload']
            while True:
                checkpoint_boundary()
                elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(previous['ended_at_utc'])).total_seconds()
                remaining=protocol['timing']['min_gap_seconds']-elapsed
                if remaining<=0:
                    break
                time.sleep(min(30,remaining))
        checkpoint_boundary()
        if protocol['mode']=='smoke':
            profile_batch(destination,protocol,arrays,session=session,resume=resume)
        else:
            command=[sys.executable,str(worker),'--output-dir',str(destination.resolve()),'--session',str(session)]
            if resume:
                command.append('--resume')
            remaining=remaining_seconds()
            if remaining is not None:
                command.extend(['--run-hours',str(max(remaining,1e-6)/3600)])
            completed=subprocess.run(command,check=False,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            if completed.returncode==75:
                raise SessionBudgetReached('Timing worker paused at a saved measurement')
            completed.check_returncode()
    return verify_timing(destination,protocol)

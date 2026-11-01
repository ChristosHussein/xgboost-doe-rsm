"""Durable local supervisor for the approved development-to-main campaign.

Run from a frozen source copy. It exits on any failed gate; it never resets an
access registry, changes a protocol to get past a failure, or shuts down the PC.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'phase_a_rsm_blocking'))
from extended_common import atomic_json,exclusive_run
from extended_planning import build_plan

DATASETS=['airfoil','spambase','bank_marketing','california_housing','concrete','kin8nm','power_plant']


def supervise(root,cache,registry):
    root=Path(root).resolve();cache=Path(cache).resolve();registry=Path(registry).resolve()
    runner=ROOT/'phase_a_rsm_blocking/scripts/run_extended_regression_study.py'
    status_path=root/'status.json'
    stage_log=[]
    if status_path.exists():
        stage_log=json.loads(status_path.read_text()).get('completed_stages',[])

    def status(state,stage,**extra):
        atomic_json(status_path,dict(state=state,stage=stage,supervisor_pid=os.getpid(),
            updated_at_utc=datetime.now(timezone.utc).isoformat(),source_root=str(ROOT),
            completed_stages=stage_log,**extra))

    def run(name,destination,options,stage,*,datasets=None):
        if name in stage_log:
            return
        command=[sys.executable,str(runner),'--device','cuda','--cache',str(cache),
            '--access-registry',str(registry),'--output-dir',str(destination),
            '--datasets',*(datasets or DATASETS),'--run-hours','10',*options,'--stage',stage]
        if (destination/'measurement_contract.json').exists():
            command.append('--resume')
        if stage=='final':
            command.append('--release-final')
        with (root/'campaign.log').open('a',encoding='utf-8',buffering=1) as log:
            while True:
                status('RUNNING',name,command=command)
                log.write('\n'+datetime.now(timezone.utc).isoformat()+' '+name+'\n');log.flush()
                child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                status('RUNNING',name,command=command,worker_pid=child.pid)
                code=child.wait()
                if code==75:
                    # A normal bounded-session checkpoint: continue with the
                    # identical scientific contract in another execution session.
                    if '--resume' not in command:
                        command.append('--resume')
                    continue
                if code:
                    status('FAILED_SAFE_STOP',name,exit_code=code,log=str(root/'campaign.log'))
                    raise RuntimeError(f'{name} stopped with exit code {code}; inspect campaign.log')
                break
        if name not in stage_log:
            stage_log.append(name)
        status('RUNNING',name)

    with exclusive_run(root):
        try:
            manifest=ROOT/'worker_source_manifest.json'
            if manifest.exists():
                for name,expected in json.loads(manifest.read_text()).items():
                    if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=expected:
                        raise ValueError('Frozen worker source changed: '+name)
            engineering=root/'engineering_pilot'
            engineering_options=['--mode','pilot','--n-splits','1','--n-seeds','1',
                                 '--budget','150','--max-rows','512','--time-fractions']
            for stage in ['all','assessment']:
                run('engineering_pilot_'+stage,engineering,engineering_options,stage,
                    datasets=['airfoil','spambase','bank_marketing'])
            pilot=root/'statistical_pilot'
            pilot_options=['--mode','pilot','--n-splits','3','--n-seeds','3','--methods',
                           'Planned_CCD','Sequential_CCD_GP','--time-fractions']
            for stage in ['search','assessment','responses']:
                run('statistical_pilot_'+stage,pilot,pilot_options,stage)
            # Prespecified development-only sensitivities. These do not select
            # a more favourable main allocation: the main design stays 28+28.
            sensitivities=[]
            for label,extra in [('initial20',['--initial-evaluations','20']),
                                ('offcentre8',['--offcentre-repeats','8'])]:
                destination=root/label
                options=['--mode','pilot','--n-splits','2','--n-seeds','2','--methods',
                         'Planned_CCD','Sequential_CCD_GP',*extra,'--time-fractions']
                for stage in ['search','assessment','responses']:
                    run(label+'_'+stage,destination,options,stage)
                sensitivities.append(str(destination))
            status('PLANNING','repeat_and_cost_plan')
            plan_path=root/'planning_report.json'
            if not plan_path.exists():
                plan=build_plan(pilot,plan_path)
                plan['allocation_sensitivity_directories']=sensitivities
                atomic_json(plan_path,plan)
            else:
                plan=json.loads(plan_path.read_text())
            # Save the concrete readable main design BEFORE its first fit.
            description=root/'Experiment description.md'
            content=describe(plan)
            if description.exists() and description.read_text(encoding='utf-8')!=content:
                raise ValueError('Refusing to replace a different frozen experiment description')
            if not description.exists():
                description.write_text(content,encoding='utf-8')
            main=root/'main_study'
            options=['--mode','full','--planning-report',str(plan_path)]
            for stage in ['search','timed','responses','simulations','refit','timing','readiness','final','analyse']:
                run('main_'+stage,main,options,stage)
            status('COMPLETED','independently_reconstructed_analysis',planning_report=str(plan_path),
                   experiment_description=str(description),results=str(main))
        except BaseException as error:
            previous=json.loads(status_path.read_text()) if status_path.exists() else {}
            status('FAILED_SAFE_STOP',previous.get('stage','startup'),error=repr(error),log=str(root/'campaign.log'))
            raise


def describe(plan):
    counts=plan['recommendation'];forecast=plan['runtime_forecast']
    return f'''# Prospective design, adaptation and response-model study

Research question: when do adaptive additions to a common experimental design
improve model selection or response prediction enough to justify their cost?
CCD, GP modelling and sequential design are established methods. The contribution
is their controlled comparison, not a claim to have invented their combination.

Datasets: Airfoil Self-Noise, Spambase, Bank Marketing, California Housing,
Concrete, kin8nm and Combined Cycle Power Plant. The first three supply new-to-this-
pipeline final holdouts; the earlier regression suite is a replication cohort
with declared prior development use. Historical IMDb results remain historical.
Bank excludes post-contact duration and uses chronological partitions; Airfoil
holds out experimental condition groups. Other tasks use random/stratified splits.

The primary planned/adaptive pair shares 28 full-rank FCCD observations and adds
28 preplanned maximin-LHS or GP expected-improvement observations, respectively.
Maximin LHS, Random Search, single-objective TPE, MO-TPE and constrained TPE are
additional arms. All use common observed-point accuracy and compromise selection.
Each search has 56 configurations with five nuisance folds: 280 logical fits.
Shared physical fits and each arm's charged budget are recorded separately.

The main allocation is {counts['splits']} development partitions, each with
{counts['seeds']} paired search/model seeds. Folds and seeds are not independent
datasets. A full-input three-by-three pilot estimates variance of paired
differences, with twofold variance stress and a finite repeat-allocation ceiling.
Planning goals met in all scored scenarios: {counts['planning_goals_met']}.
This is conditional planning, not an achieved-power or equivalence claim.

Capacity is calibrated inside development data over 100, 300 and 600 trees and
then shared across methods within a partition. Learning rate is 0.05–0.30,
depth 3–9, subsample 0.5–1 and regularization 0.1–10. Untuned XGBoost,
capacity-matched untuned XGBoost and a linear model are reference arms.

Equal-wall-clock searches are separate runs. Every method receives 100% of the
planned arm's mean search time within its partition; the matched pair also
receives 25%, 50% and 75% diagnostics. A completed evaluation after its deadline
is recorded as cost but is ineligible for selection. Final assessment covers
the frozen policy selections; development histories provide convergence curves.

Both quadratic and GP response models fit every arm's observations. Independent
post-freeze checks use 32 global and 16 near-selection coordinates, each with
two independent model-seed replications of five-fold CV. These are development
response checks, not final test data. Five known-structure simulation families
check matched SHAP/interaction targets and functional-ANOVA effects separately.
Two development-only sensitivity studies use 20 initial points or eight
prespecified off-centre repeats, without changing the primary 28+28 allocation.

Primary outcome: selected-model RMSE (regression) or macro-F1 loss
(classification). Primary contrast: planned versus adaptive accuracy selection
at fixed fits and at 100% wall-clock, across the three new tasks. Secondary
outcomes include replication-task results, other arms, compromise policies,
response prediction RMSE and working interval coverage, calibration, cost,
constraints and attribution recovery. Practical margins are 1% of the frozen
development default RMSE (0.5% secondary) and 0.005 absolute macro F1.
Latency's practical reference is 5%, response RMSE's is 10%; both are secondary
precision diagnostics. Nonsignificance never establishes equivalence.

Inference averages seeds within partitions before paired comparisons and
conditional split-cluster intervals; overlap between partitions remains a
limitation. Primary difference and equivalence families control multiplicity
separately. Cross-task summaries distinguish new and replication cohorts.

All final evaluation models are fitted and saved before release. Representative
development inputs are timed on CPU with one thread, 100 warmed calls and 500
measured calls in three separate processes, at least ten minutes apart. CUDA
accelerates training. The latency cap is a calibration reference, not an external
service requirement. Final labels open only after frozen evidence, source,
simulation, response, model and timing checks pass. No training follows release.
The persistent source-access registry prevents treating a later campaign as
fresh confirmation on the same source. No software can prevent deliberate manual
raw-file access; this pipeline fails closed on its supported access paths.

Measured-pilot runtime scenarios, including an explicit overhead multiplier:
{forecast['overhead_scenario_hours'][0]:.1f}–{forecast['overhead_scenario_hours'][1]:.1f} hours.
These are engineering scenarios, not promised completion bounds. Detailed inputs
and calculations are in planning_report.json. The supervisor runs continuously,
checkpoints completed evaluations and restarts a bounded session automatically.
It does not shut down the PC. After a PC restart, resume using Resume campaign.ps1.

Traceability: measurement_contract.json, source_snapshot.zip, immutable per-fit
envelopes, frozen_selections.json, response_analysis.json, model_manifest.json,
timing_summary.json, readiness.json, final_results.json and analysis.json.
No new empirical findings are claimed until collection and independent checks finish.
'''


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--access-registry',type=Path,required=True)
    args=parser.parse_args()
    if os.name=='nt':
        if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
            raise OSError('Could not keep the unattended campaign awake')
    try:
        supervise(args.output_dir,args.cache,args.access_registry)
    finally:
        if os.name=='nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

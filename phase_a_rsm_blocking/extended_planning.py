"""Development-only assessment and conditional repeat/cost planning.

The assessment partitions belong to development.npz. None of these functions
load final.npz. Pilot estimates are uncertain scenarios, not achieved power.
"""
from pathlib import Path
import hashlib
import json
import time

import numpy as np
from scipy import stats
from scipy.integrate import quad
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import f1_score,log_loss

from extended_common import atomic_json,digest,seed_for,exclusive_run,RunEvidence
from extended_final import freeze_selections,verify_gate,load_verified,model_identity
from extended_models import fit_model,preprocessor,predict_probabilities
from extended_holdout import assert_development_unopened
from extended_session import checkpoint_boundary
from extended_statistics import variance_components


def assess_development(destination,protocol,arrays,partition_fn,*,resume):
    destination=Path(destination)
    frozen=freeze_selections(destination,protocol)
    verify_gate(destination,protocol,frozen)
    records=[];seen={}
    for selected in frozen['selections']:
        if selected['coded'] is None:
            records.append(dict(selected,status='NO_ELIGIBLE_SELECTION'));continue
        checkpoint_boundary()
        bundle=arrays[selected['dataset']]
        identity=model_identity(selected);key=digest(identity)
        if key not in seen:
            directory=destination/'development_assessment'/key
            with exclusive_run(directory):
                run=RunEvidence(directory,dict(protocol=protocol,freeze_sha256=digest(frozen)),identity,resume=resume)
                if (directory/'outcome.json').exists():
                    outcome=run.read('outcome')
                else:
                    assert_development_unopened(bundle)
                    task=protocol['datasets'][selected['dataset']]
                    parts=partition_fn(bundle.x,bundle.y,selected['dataset'],selected['split_id'],protocol['master_seed'],task=task)
                    train=parts['development'];check=parts['test']
                    if set(bundle.row_ids[train]) & set(bundle.row_ids[check]):
                        raise ValueError('Development assessment rows overlap their training rows')
                    seed=seed_for(protocol['master_seed'],selected['dataset'],selected['split_id'],selected['seed_id'],21)
                    started=time.perf_counter()
                    classification=task.get('task')=='classification'
                    if selected['method']=='Baseline_Linear':
                        model=make_pipeline(preprocessor(bundle.x[train],task),StandardScaler(),
                            LogisticRegression(max_iter=2000,random_state=seed) if classification else Ridge(alpha=1.))
                        model.fit(bundle.x[train],bundle.y[train])
                    else:
                        model=fit_model(bundle.x[train],bundle.y[train],selected['coded'],trees=selected['trees'],seed=seed,
                                        device=protocol['device'],task=task)
                        model[-1].get_booster().set_param({'device':'cpu'})
                    prediction=model.predict(bundle.x[check]);y=bundle.y[check]
                    probabilities=predict_probabilities(model,bundle.x[check]) if classification else None
                    loss=1-float(f1_score(y,prediction,average='macro',labels=[0,1],zero_division=0)) if classification else float(np.sqrt(np.mean((y-prediction)**2)))
                    outcome=dict(status='OBSERVED',assessment_loss=loss,labels=y.tolist(),predictions=prediction.tolist(),
                        probabilities=probabilities.tolist() if probabilities is not None else None,
                        training_row_ids=bundle.row_ids[train].tolist(),assessment_row_ids=bundle.row_ids[check].tolist(),
                        fit_predict_seconds=time.perf_counter()-started,final_outcomes_used=False)
                    run.write('outcome',outcome)
                # Separate arithmetic reconstructs the high-impact planning outcome.
                labels=np.asarray(outcome['labels']);pred=np.asarray(outcome['predictions'])
                if protocol['datasets'][selected['dataset']].get('task')=='classification':
                    f=[]
                    for label in [0,1]:
                        tp=np.sum((labels==label)&(pred==label));fp=np.sum((labels!=label)&(pred==label));fn=np.sum((labels==label)&(pred!=label))
                        f.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
                    value=1-float(np.mean(f))
                else:
                    value=float(np.linalg.norm(labels-pred)/np.sqrt(len(labels)))
                if not np.isclose(value,outcome['assessment_loss'],rtol=1e-12,atol=1e-12):
                    raise ValueError('Pilot loss does not reconstruct from predictions')
                if set(outcome['training_row_ids']) & set(outcome['assessment_row_ids']):
                    raise ValueError('Pilot assessment has training leakage')
                seen[key]={k:v for k,v in outcome.items() if k not in ['labels','predictions','probabilities','training_row_ids','assessment_row_ids']}
        records.append(dict(selected,outcome_key=key,**seen[key]))
    sources={p.relative_to(destination).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (destination/'development_assessment').rglob('*.json')}
    result=dict(protocol_sha256=digest(protocol),freeze_sha256=digest(frozen),records=records,
        source_sha256=sources,final_outcomes_used=False,
        target='internal development assessment; not the sealed final holdout')
    atomic_json(destination/'development_assessment.json',result)
    return result


def two_sided_power(critical,df,noncentrality):
    """P(|T|>critical), with an independently formulated numerical fallback.

    T=(Z+noncentrality)/sqrt(V/df), Z normal and V chi-square. Integrate
    conditional normal tails over the chi-square quantile to avoid density
    singularities. A failed probability calculation never becomes power=1.
    """
    if not np.isfinite([critical,df,noncentrality]).all() or critical<=0 or df<=0:
        raise ValueError('Finite critical value/noncentrality and positive degrees of freedom required')
    value=float(stats.nct.sf(critical,df,noncentrality)+stats.nct.cdf(-critical,df,noncentrality))
    if np.isfinite(value) and 0<=value<=1:
        return dict(power=value,method='scipy_noncentral_t',numerical_error=None)
    def integrand(u):
        cutoff=critical*np.sqrt(stats.chi2.ppf(u,df)/df)
        return float(stats.norm.sf(cutoff-noncentrality)+stats.norm.cdf(-cutoff-noncentrality))
    value,error=quad(integrand,0.,1.,epsabs=1e-10,epsrel=1e-10,limit=200)
    if not np.isfinite([value,error]).all() or not 0<=value<=1 or error>1e-8:
        raise ValueError('Noncentral-t power could not be calculated accurately')
    return dict(power=float(value),method='normal_chi_square_quadrature',numerical_error=float(error))


def repeat_scenarios(differences,margin,*,tests):
    components=variance_components(differences)
    rows=[]
    for splits in [6,8,10,12]:
        for seeds in [3,5]:
            # Small pilots under-estimate variance easily: inflate variance twofold.
            variance=2*(components['split_variance']+components['search_model_variance']/seeds)
            se=float(np.sqrt(variance/splits));df=splits-1
            alpha=.05/tests
            critical=stats.t.ppf(1-alpha/2,df)
            if se>0:
                nc=margin/se
                calculation=two_sided_power(float(critical),df,float(nc))
                power=calculation['power']
                half=float(stats.t.ppf(.975,df)*se)
            else:
                power=None;half=None;nc=None
                calculation=dict(method='undefined_zero_estimated_variance',numerical_error=None)
            rows.append(dict(splits=splits,seeds=seeds,power_at_margin=power,halfwidth95=half,
                margin=float(margin),variance_multiplier=2.,alpha_bonferroni=alpha,
                planning_standard_error=se,noncentrality=nc,power_method=calculation['method'],
                power_numerical_error=calculation['numerical_error'],
                planning_goals_met=bool(power is not None and power>=.8 and half<=margin)))
    return rows


def choose_repeats(all_scenarios):
    candidates=[]
    for index,row in enumerate(all_scenarios[0]):
        scenarios=[rows[index] for rows in all_scenarios]
        candidates.append(dict(splits=row['splits'],seeds=row['seeds'],
            planning_goals_met=all(r['planning_goals_met'] for r in scenarios)))
    adequate=[r for r in candidates if r['planning_goals_met']]
    if adequate:
        return min(adequate,key=lambda r:(r['splits']*r['seeds'],-r['splits']))
    # Prespecified finite upper allocation; declare unmet goals rather than
    # claiming that a practical compute limit establishes equivalence.
    return dict(splits=12,seeds=5,planning_goals_met=False)


def build_plan(pilot,output):
    pilot=Path(pilot)
    protocol=json.loads((pilot/'measurement_contract.json').read_text())['protocol']
    if protocol['mode']!='pilot' or min(protocol['splits'],protocol['seeds'])<3:
        raise ValueError('Repeat planning requires at least three pilot splits and seeds')
    if any('pilot_rows' in task for task in protocol['datasets'].values()):
        raise ValueError('A subset engineering pilot cannot determine full-input repeat counts')
    frozen=json.loads((pilot/'frozen_selections.json').read_text());verify_gate(pilot,protocol,frozen)
    assessment=json.loads((pilot/'development_assessment.json').read_text())
    if assessment['protocol_sha256']!=digest(protocol) or assessment['final_outcomes_used']:
        raise ValueError('Wrong or exposed pilot assessment')
    for name,expected in assessment['source_sha256'].items():
        if hashlib.sha256((pilot/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Pilot assessment evidence changed')
    scenarios=[];datasets={};costs={}
    shape=(protocol['splits'],protocol['seeds'])
    for dataset,task in protocol['datasets'].items():
        matrices={}
        for method in protocol['primary_comparison']:
            matrix=np.full(shape,np.nan)
            for row in assessment['records']:
                if row['dataset']==dataset and row['method']==method and row['policy']=='accuracy':
                    matrix[row['split_id'],row['seed_id']]=row['assessment_loss']
            if not np.isfinite(matrix).all():
                raise ValueError('Incomplete paired pilot assessments')
            matrices[method]=matrix
        scales=[];seconds=[];physical=0
        for split in range(protocol['splits']):
            _,cal=load_verified(pilot/dataset/f'split_{split:02d}'/'calibration')
            scales.append(cal['summary']['baseline_development_loss'])
            for inner in range(protocol['seeds']):
                parent=pilot/dataset/f'split_{split:02d}'/f'seed_{inner:02d}'
                for method in [*protocol['methods'],'shared_design']:
                    _,run=load_verified(parent/method)
                    for name,row in run.items():
                        if name.startswith('evaluation_') and row['actual_model_fits']:
                            physical+=row['actual_model_fits']
                            seconds.append(row['elapsed_seconds']/row['actual_model_fits'])
        scale=np.ones(shape[0]) if task.get('task')=='classification' else np.asarray(scales)
        difference=(matrices['Planned_CCD']-matrices['Sequential_CCD_GP'])/scale[:,None]
        margin=.005 if task.get('task')=='classification' else .01
        primary=task.get('evaluation_role')=='new_pipeline_holdout'
        rows=repeat_scenarios(difference,margin,tests=6)
        if primary:
            scenarios.append(rows)
        datasets[dataset]=dict(paired_differences=difference.tolist(),variance=variance_components(difference),
            scenarios=rows,scale='absolute macro-F1 loss' if task.get('task')=='classification' else 'development calibration baseline RMSE',
            completed_physical_search_fits=physical,primary_planning_task=primary)
        costs[dataset]=dict(median_seconds_per_fit=float(np.median(seconds)),p90_seconds_per_fit=float(np.quantile(seconds,.9)))
    if len(scenarios)!=3:
        raise ValueError('The frozen primary planning cohort requires all three new tasks')
    recommendation=choose_repeats(scenarios)
    # Prospective main scope: 7 fixed-fit arms, 7 full-time arms; shorter
    # matched-pair budgets total 3 reference searches per case. Response panels
    # add 48*2*5 fits. Calibration, confirmations/refits are separate.
    # Seven fixed-fit variants + thirteen timed variants (seven at full time,
    # six shorter matched-pair runs). Two policies each and three baselines.
    per_case_fits=(7*56-28)*5 + 10*56*5 + 48*2*5 + 2*20*5 + 43
    cases=recommendation['splits']*recommendation['seeds']
    low=sum(c['median_seconds_per_fit']*cases*per_case_fits for c in costs.values())/3600
    high=sum(c['p90_seconds_per_fit']*cases*per_case_fits for c in costs.values())/3600
    result=dict(status='READY_FOR_MAIN',recommendation=recommendation,datasets=datasets,
        pilot_directory=str(pilot.resolve()),pilot_protocol_sha256=digest(protocol),
        pilot_assessment_sha256=hashlib.sha256((pilot/'development_assessment.json').read_bytes()).hexdigest(),
        conditional_planning=True,final_outcomes_used=False,
        assumptions=['Gaussian random effects, paired differences, split-cluster working inference; partitions overlap.',
            'Variance inflated twofold; pilot variance estimates from three splits remain very uncertain.',
            'Timed-arm planning uses fixed-fit paired variability as a proxy; actual time-budgeted variability may differ.',
            '80% detection power at the practical margin and CI halfwidth targets are planning goals, not equivalence guarantees.',
            'Candidate allocation is bounded at twelve splits and five seeds; unmet goals must be reported.',
            'Response-model and latency comparisons are secondary precision diagnostics; not powered by the score calculation.'],
        runtime_forecast=dict(scope='seven tasks, seven fixed-fit arms; all seven timed at 100%, shorter budgets for the matched pair',
            fit_equivalent_per_case=per_case_fits,measured_pilot_cost=costs,
            scenario_hours=[low,high],overhead_scenario_hours=[low*1.25,high*2],
            caveat='Engineering scenarios, not bounds: unseen configurations, GP/TPE overhead, IO, effects and retries may exceed these; timing sessions add at least twenty minutes.',
            storage_scenario_gib=[5,50],storage_basis='planning allowance, not a measured artifact-volume result'),
        main_design=dict(datasets=list(protocol['datasets']),evaluations=56,folds=5,initial=28,trees=[100,300,600],
                         timed_fractions=[.25,.5,.75,1.],primary_pair=['Planned_CCD','Sequential_CCD_GP']),
        evidence=dict(assessment='development_assessment.json',searches='*/split_*/seed_*/*/evaluation_*.json'))
    atomic_json(output,result)
    return result

"""Known-structure controls and matched surrogate attribution targets."""
from pathlib import Path
import importlib.util
import sys

import numpy as np
from scipy.stats import sobol_indices,uniform,randint
from itertools import combinations
import time

from extended.common import RunEvidence,atomic_json,digest,exclusive_run,seed_for
from extended.models import initial_design,space_filling,canonical,gp_proposal,replication_schedule
from extended.responses import response_model
from extended.session import checkpoint_boundary


CASES=['additive','interaction','nonlinear','threshold','heteroscedastic']
_coalitions=None


def _terms(name,x):
    x=np.asarray(x,float)
    if name=='threshold':
        return np.column_stack([.2*(x[:,0]>0),.1*x[:,1]**2,.1*x[:,2],np.zeros(len(x))])
    if name=='nonlinear':
        return np.column_stack([np.zeros(len(x)),x[:,1]**2,np.zeros(len(x)),.2*x[:,3]])
    if name not in CASES:
        raise ValueError('Unknown simulation control')
    return np.column_stack([x[:,0],x[:,1]**2,np.zeros(len(x)),.5*x[:,3]])


def oracle(name,x):
    x=np.asarray(x,float)
    result=2+_terms(name,x).sum(axis=1)
    if name in {'interaction','heteroscedastic'}:
        result+=3*x[:,0]*x[:,2]
    elif name=='nonlinear':
        result+=np.sin(np.pi*x[:,0])*x[:,2]
    return result


def oracle_shap(name,background,query):
    """Closed-form Shapley values, independently of coalition enumeration."""
    b,q=np.asarray(background,float),np.asarray(query,float)
    phi=_terms(name,q)-_terms(name,b).mean(axis=0)
    interactions=np.zeros((len(q),4,4))
    if name in {'interaction','heteroscedastic','nonlinear'}:
        weight=1. if name=='nonlinear' else 3.
        bg=np.sin(np.pi*b[:,0]) if name=='nonlinear' else b[:,0]
        g=np.sin(np.pi*q[:,0]) if name=='nonlinear' else q[:,0]
        mg,mh=bg.mean(),b[:,2].mean()
        joint=(bg*b[:,2]).mean()
        phi[:,0]+=.5*weight*((g-mg)*(q[:,2]+mh)+mg*mh-joint)
        phi[:,2]+=.5*weight*((q[:,2]-mh)*(g+mg)+mg*mh-joint)
        interactions[:,0,2]=.5*weight*(g*q[:,2]-g*mh-mg*q[:,2]+joint)
        interactions[:,2,0]=interactions[:,0,2]
    for i in range(4):
        interactions[:,i,i]=phi[:,i]-interactions[:,i,:].sum(axis=1)
    return phi,interactions


def oracle_indices(name):
    """Analytic functional-ANOVA indices under the declared independent law."""
    depth=np.arange(-3,4,dtype=float)/3
    square_variance=float(np.mean(depth**4)-np.mean(depth**2)**2)
    if name=='threshold':
        first=np.asarray([.2**2/4,.1**2*square_variance,.1**2/3,0.])
    elif name=='nonlinear':
        first=np.asarray([0.,square_variance,0.,.2**2/3])
    else:
        first=np.asarray([1/3,square_variance,0.,.5**2/3])
    pairs=np.zeros((4,4))
    if name in {'interaction','heteroscedastic'}:
        pairs[0,2]=pairs[2,0]=3**2/9
    elif name=='nonlinear':
        pairs[0,2]=pairs[2,0]=1/6
    variance=float(first.sum()+pairs.sum()/2)
    return dict(first_order=(first/variance).tolist(),total_order=((first+pairs.sum(axis=1))/variance).tolist(),
                pair_variance=pairs.tolist(),latent_variance=variance)


def coalition_attributions(predict,background,query):
    """Reuse the existing exact four-factor implementation, without its package imports."""
    global _coalitions
    if _coalitions is None:
        path=Path(__file__).resolve().parents[2]/'phase_b_sequential_xai/xgb_doe_xai/xai.py'
        spec=importlib.util.spec_from_file_location('_prospective_coalitions',path)
        module=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=module
        spec.loader.exec_module(module)
        _coalitions=module.compute_surrogate_shap_attributions
    class Predictor:
        def predict(self,x):
            return predict(x)
    return _coalitions(Predictor(),background,query,['learning_rate','depth','subsample','regularization'])


def sensitivity_indices(predict,*,seed,n=4096):
    def function(u):
        x=np.asarray(u).T.copy()
        x[:,1]=(x[:,1]-6)/3
        return np.asarray(predict(x))
    result=sobol_indices(func=function,n=n,
        dists=[uniform(-1,2),randint(3,10),uniform(-1,2),uniform(-1,2)],rng=np.random.default_rng(seed))
    first=np.asarray(result.first_order).ravel();total=np.asarray(result.total_order).ravel()
    if not np.isfinite(first).all() or not np.isfinite(total).all():
        return dict(status='UNDEFINED_VARIANCE',first_order=None,total_order=None)
    return dict(status='ESTIMATED',first_order=first.tolist(),total_order=total.tolist(),
                input_law='independent uniform coded continuous factors; uniform integer depth',samples=n,
                estimator='scipy.stats.sobol_indices saltelli_2010; finite-sample estimates not clipped')


def quadratic_indices(beta):
    depth=np.arange(-3,4)/3
    second=np.asarray([1/3,np.mean(depth**2),1/3,1/3])
    fourth=np.asarray([1/5,np.mean(depth**4),1/5,1/5])
    first=beta[1:5]**2*second+beta[5:9]**2*(fourth-second**2)
    pairs=np.zeros((4,4))
    for coefficient,(i,j) in zip(beta[9:],combinations(range(4),2)):
        pairs[i,j]=pairs[j,i]=coefficient**2*second[i]*second[j]
    variance=float(first.sum()+pairs.sum()/2)
    if variance<=1e-24:
        return dict(status='UNDEFINED_VARIANCE',first_order=None,total_order=None)
    return dict(status='EXACT_FOR_FITTED_QUADRATIC',first_order=(first/variance).tolist(),
                total_order=((first+pairs.sum(axis=1))/variance).tolist(),pair_variance=pairs.tolist())


def explain_response(fitted,background,query,*,seed,samples=4096):
    started=time.perf_counter()
    shap=coalition_attributions(fitted.mean,background,query)
    indices=quadratic_indices(fitted.fit) if fitted.kind=='quadratic' else sensitivity_indices(fitted.mean,seed=seed,n=samples)
    return dict(functional_anova=indices,shap_values=shap.raw_shap_values.tolist(),
        shap_interactions=shap.raw_interaction_values.tolist(),
        mean_abs_shap=list(shap.mean_abs_shap.values()),mean_abs_pair_interactions=shap.interaction_matrix_shap.tolist(),
        attribution_target='fitted mean response; matched empirical interventional SHAP game across both surrogate families',
        seconds=time.perf_counter()-started)


def collect_simulations(destination,protocol,*,resume):
    """Prespecified known functions; no real-data outcomes or final access."""
    destination=Path(destination)
    settings=protocol['simulation_controls']
    summary=[];oracle_checks=[]
    for case in CASES:
        for repeat in range(settings['repeats']):
            seed=seed_for(protocol['master_seed'],case,repeat,stream=16)
            background=space_filling(32,seed=seed)
            query=space_filling(32,seed=seed+1)
            truth_phi,truth_interactions=oracle_shap(case,background,query)
            exact=coalition_attributions(lambda x:oracle(case,x),background,query)
            discrepancy=max(float(np.max(np.abs(exact.raw_shap_values-truth_phi))),
                            float(np.max(np.abs(exact.raw_interaction_values-truth_interactions))))
            if discrepancy>1e-10:
                raise ValueError('Known-structure oracle and coalition implementation disagree')
            oracle_checks.append(dict(case=case,repeat=repeat,max_absolute_discrepancy=discrepancy))
            total=protocol['configuration_evaluations'];initial=protocol['initial_evaluations']
            rng=np.random.default_rng(seed)
            core=initial_design(initial)*rng.choice([-1.,1.],4)
            core=core[rng.permutation(len(core))]
            repeats=replication_schedule(total,protocol['offcentre_repeats'],seed=seed,initial=initial)
            added=space_filling(total-initial-len(repeats),seed=seed+2,exclude=core)
            lhs=space_filling(total,seed=seed+3)
            random=rng.uniform(-1,1,(total,4));random[:,1]=(rng.integers(3,10,total)-6)/3
            for method in ['Planned_CCD','Sequential_CCD_GP','Maximin_LHS','Random_Search']:
                directory=destination/'simulation_controls'/case/f'repeat_{repeat:02d}'/method
                with exclusive_run(directory):
                    run=RunEvidence(directory,protocol,[case,repeat,method],resume=resume)
                    if (directory/'summary.json').exists():
                        if len(run.evaluations())!=total:
                            raise ValueError('Simulation summary has an incomplete ledger')
                        summary.append(run.read('summary'))
                        continue
                    records=run.evaluations();history=[];novel=0
                    for index in range(total):
                        checkpoint_boundary()
                        if method in {'Planned_CCD','Sequential_CCD_GP'}:
                            if index<initial:
                                point=core[index]
                            elif index in repeats:
                                point=np.asarray(repeats[index])
                            elif method=='Planned_CCD':
                                point=added[novel];novel+=1
                            else:
                                point=gp_proposal(history,seed=seed+index)
                        else:
                            point=lhs[index] if method=='Maximin_LHS' else canonical(random[index])
                        name=f'evaluation_{index:06d}'
                        if index<len(records):
                            row=records[index]
                            if row['coded']!=point.tolist():
                                raise ValueError('Simulation proposal changed on resume')
                        else:
                            noise_seed=seed_for(protocol['master_seed'],case,repeat,index,17)
                            sigma=.03*(1+2*abs(point[0])) if case=='heteroscedastic' else .02
                            truth=float(oracle(case,point.reshape(1,4))[0])
                            row=dict(coded=point.tolist(),latent=truth,noise_sigma=sigma,noise_seed=noise_seed,
                                val_loss=truth+float(np.random.default_rng(noise_seed).normal(0,sigma)))
                            run.write(name,row)
                        history.append(row)
                    rows=[]
                    for family in ['quadratic','gp']:
                        checkpoint_boundary()
                        fitted=response_model([r['coded'] for r in history],[r['val_loss'] for r in history],family,seed=seed)
                        explanation=explain_response(fitted,background,query,seed=seed+4,samples=settings['sensitivity_samples'])
                        phi=np.asarray(explanation['shap_values']);inter=np.asarray(explanation['shap_interactions'])
                        predicted,sd=fitted.predict(query,replicates=float('inf'))
                        target=oracle(case,query)
                        true_indices=oracle_indices(case)
                        estimated=explanation['functional_anova']['total_order']
                        rows.append(dict(surrogate=family,latent_prediction_rmse=float(np.sqrt(np.mean((predicted-target)**2))),
                            shap_value_rmse=float(np.sqrt(np.mean((phi-truth_phi)**2))),
                            shap_interaction_rmse=float(np.sqrt(np.mean((inter-truth_interactions)**2))),
                            total_effect_rmse=float(np.sqrt(np.mean((np.asarray(estimated)-true_indices['total_order'])**2))) if estimated is not None else None,
                            oracle_indices=true_indices,explanations=explanation,fit_warnings=fitted.warnings))
                    payload=dict(case=case,repeat=repeat,method=method,background=background.tolist(),
                        query=query.tolist(),latent_query=oracle(case,query).tolist(),oracle_shap=truth_phi.tolist(),
                        oracle_interactions=truth_interactions.tolist(),assessments=rows,
                        target='known noise-free simulated function; not a real dataset score')
                    run.write('summary',payload);summary.append(payload)
    result=dict(status='KNOWN_STRUCTURE_CONTROLS',protocol_sha256=digest(protocol),
                oracle_checks=oracle_checks,records=summary,final_outcomes_accessed=False)
    atomic_json(destination/'simulation_validation.json',result)
    return result

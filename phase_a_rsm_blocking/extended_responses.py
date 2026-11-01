"""Common post-freeze hyperparameter checks, separate from final test data."""
from dataclasses import dataclass
from pathlib import Path
import json
import time
import warnings

import numpy as np
from scipy.stats import norm,t
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,Matern,WhiteKernel

from extended_common import RunEvidence,atomic_json,digest,exclusive_run,seed_for,timed_cases
from extended_models import canonical,quadratic,space_filling
from extended_final import freeze_selections,verify_gate,load_verified
from extended_session import checkpoint_boundary


@dataclass
class ResponseModel:
    kind: str
    fit: object
    variance: float
    inverse: object
    df: int
    warnings: list

    def mean(self,x):
        return quadratic(x)@self.fit if self.kind=='quadratic' else self.fit.predict(np.atleast_2d(x))

    def predict(self,x,*,replicates=1):
        if replicates<1:
            raise ValueError('Positive response replication count required')
        if self.kind=='quadratic':
            design=quadratic(x)
            variance=self.variance*(np.einsum('ij,jk,ik->i',design,self.inverse,design)+1/replicates)
            return design@self.fit,np.sqrt(np.maximum(variance,0))
        mean,sd=self.fit.predict(np.atleast_2d(x),return_std=True)
        noise=self.variance
        return mean,np.sqrt(np.maximum(sd**2-noise,0)+noise/replicates)


def response_model(x,y,kind,*,seed):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.shape!=(len(y),4) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Finite matched design and response records required')
    if kind=='quadratic':
        design=quadratic(x);rank=np.linalg.matrix_rank(design)
        if rank!=design.shape[1] or len(y)<=rank:
            raise ValueError('Quadratic rank or residual degrees of freedom insufficient')
        beta=np.linalg.lstsq(design,y,rcond=None)[0]
        variance=float(np.sum((y-design@beta)**2)/(len(y)-rank))
        return ResponseModel(kind,beta,variance,np.linalg.pinv(design.T@design),len(y)-rank,[])
    if kind!='gp':
        raise ValueError('Unknown response model')
    gp=GaussianProcessRegressor(kernel=ConstantKernel(1)*Matern(np.ones(4),nu=2.5)+WhiteKernel(1e-5),
        normalize_y=True,random_state=seed,n_restarts_optimizer=0)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        gp.fit(x,y)
    noise=float(gp.kernel_.k2.noise_level)*(float(y.std()) or 1.)**2
    return ResponseModel(kind,gp,noise,None,0,[str(w.message) for w in captured])


def panel_coordinates(centres,*,seed,global_count,local_count):
    centres=np.asarray(centres,float).reshape(-1,4)
    if not len(centres) or global_count<1 or local_count<len(centres):
        raise ValueError('Local panel must cover the declared centre mixture')
    global_points=space_filling(global_count,seed=seed)
    rng=np.random.default_rng(seed+1)
    local=[]
    order=rng.permutation(len(centres))
    for index in range(local_count):
        centre=centres[order[index%len(order)]]
        point=rng.uniform(np.maximum(-1,centre-.25),np.minimum(1,centre+.25))
        depth=int(round(6+3*centre[1]))
        point[1]=(rng.integers(max(3,depth-1),min(9,depth+1)+1)-6)/3
        local.append(canonical(point))
    return {'global':global_points,'local':np.asarray(local)}


def collect_response_checks(destination,protocol,arrays,partition_fn,evaluator,*,resume):
    destination=Path(destination)
    frozen=freeze_selections(destination,protocol)
    verify_gate(destination,protocol,frozen)
    settings=protocol['response_checks']
    summary=[]
    for dataset,bundle in arrays.items():
        for split in range(protocol['splits']):
            task=protocol['datasets'][dataset]
            parts=partition_fn(bundle.x,bundle.y,dataset,split,protocol['master_seed'],task=task)
            _,cap=load_verified(destination/dataset/f'split_{split:02d}'/'calibration')
            for inner in range(protocol['seeds']):
                directory=destination/'response_checks'/dataset/f'split_{split:02d}'/f'seed_{inner:02d}'
                selected=[r['coded'] for r in frozen['selections'] if r['dataset']==dataset and r['split_id']==split
                    and r['seed_id']==inner and r.get('time_fraction') is None and r['policy'] in {'accuracy','compromise'}
                    and r['coded'] is not None and r['method'] in protocol['methods']]
                panels=panel_coordinates(selected,seed=seed_for(protocol['master_seed'],dataset,split,inner,11),
                    global_count=settings['global_points'],local_count=settings['local_points'])
                identity=dict(protocol=protocol,freeze_sha256=digest(frozen))
                with exclusive_run(directory):
                    run=RunEvidence(directory,identity,[dataset,split,inner,'response_checks'],resume=resume)
                    if (directory/'summary.json').exists():
                        _,saved=load_verified(directory)
                        expected=settings['replicates']*(settings['global_points']+settings['local_points'])
                        if len(saved)!=expected+1:
                            raise ValueError('Response summary has an incomplete observation ledger')
                        summary.append(dict(dataset=dataset,split_id=split,seed_id=inner,**saved['summary']))
                        continue
                    targets=[]
                    for region,points in panels.items():
                        for i,point in enumerate(points):
                            values=[]
                            for repeat in range(settings['replicates']):
                                checkpoint_boundary()
                                name=f'{region}_{i:04d}_repeat_{repeat:02d}'
                                if (directory/(name+'.json')).exists():
                                    observed=run.read(name)
                                else:
                                    observed=evaluator(bundle.x[parts['development']],bundle.y[parts['development']],
                                        point,protocol,seed_for(protocol['master_seed'],dataset,split,inner,
                                            1000+len(targets)*settings['replicates']+repeat),parts['seed'],
                                        cap['summary']['trees'],dataset=dataset)
                                    run.write(name,observed)
                                if observed['coded']!=point.tolist():
                                    raise ValueError('Response check coordinates changed on resume')
                                values.append(observed['val_loss'])
                            targets.append(dict(region=region,coded=point.tolist(),response_values=values,
                                mean=float(np.mean(values)),variance=float(np.var(values,ddof=1)) if len(values)>1 else None))
                    assessments=[]
                    attribution_background=space_filling(32,seed=seed_for(protocol['master_seed'],dataset,split,inner,18))
                    attribution_query=panels['global'][:min(16,len(panels['global']))]
                    methods=[*protocol['methods'],*[m+f'__time_{round(100*f):03d}' for m,f in timed_cases(protocol)]]
                    for method in methods:
                        _,records=load_verified(destination/dataset/f'split_{split:02d}'/f'seed_{inner:02d}'/method)
                        rows=[records[k] for k in sorted(records) if k.startswith('evaluation_') and
                              records[k].get('eligible_within_time_budget',True)]
                        for family in ['quadratic','gp']:
                            checkpoint_boundary()
                            started=time.perf_counter()
                            try:
                                fitted=response_model([r['coded'] for r in rows],[r['val_loss'] for r in rows],family,
                                    seed=seed_for(protocol['master_seed'],dataset,split,inner,12))
                            except ValueError as error:
                                assessments.append(dict(method=method,surrogate=family,status='NOT_IDENTIFIABLE',reason=str(error)))
                                continue
                            fit_seconds=time.perf_counter()-started
                            from extended_explanations import explain_response
                            explanation=explain_response(fitted,attribution_background,attribution_query,
                                seed=seed_for(protocol['master_seed'],dataset,split,inner,19),
                                samples=256 if protocol['mode']=='smoke' else 4096)
                            for region in panels:
                                observed=[r for r in targets if r['region']==region]
                                mean,sd=fitted.predict([r['coded'] for r in observed],replicates=settings['replicates'])
                                actual=np.asarray([r['mean'] for r in observed])
                                critical=float(t.ppf(.975,fitted.df)) if fitted.df else float(norm.ppf(.975))
                                assessments.append(dict(method=method,surrogate=family,region=region,status='OBSERVED',
                                    predictions=mean.tolist(),standard_deviations=sd.tolist(),observed_mean=actual.tolist(),
                                    rmse=float(np.sqrt(np.mean((actual-mean)**2))),
                                    coverage95=float(np.mean(np.abs(actual-mean)<=critical*sd)),
                                    interval_critical_value=critical,
                                    interval_target='mean of the declared independent development-CV model-seed replications',
                                    working_interval=True,fit_seconds=fit_seconds,fit_warnings=fitted.warnings,
                                    training_evaluations=len(rows),explanations=explanation if region=='global' else None))
                    payload=dict(target='development-CV loss at unused hyperparameter coordinates, not final test performance',
                        local_distribution='equal mixture of frozen fixed-fit policy selections, truncated coded boxes and adjacent depths',
                        attribution_background=attribution_background.tolist(),attribution_query=attribution_query.tolist(),
                        targets=targets,assessments=assessments)
                    run.write('summary',payload)
                    summary.append(dict(dataset=dataset,split_id=split,seed_id=inner,**payload))
    verify_gate(destination,protocol,frozen)
    result=dict(protocol_sha256=digest(protocol),freeze_sha256=digest(frozen),records=summary,
                status='SMOKE_ONLY' if protocol['mode']=='smoke' else 'DEVELOPMENT_RESPONSE_ASSESSMENT')
    atomic_json(destination/'response_analysis.json',result)
    return result

"""Development-only regression search building blocks for the new campaign."""
from itertools import product
from contextlib import contextmanager
import os
import json
import time
import warnings
import hashlib

import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import norm, qmc
from scipy.spatial.distance import pdist, cdist
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit,GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, log_loss
from threadpoolctl import threadpool_limits
import xgboost as xgb
from extended.tasks import group_ids


@contextmanager
def pinned_cpu():
    """Pin only the measuring thread; restore affinity before further training."""
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetCurrentThread.restype = ctypes.c_void_p
        kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        kernel.SetThreadAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        kernel.SetThreadAffinityMask.restype = ctypes.c_size_t
        mask, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(mask), ctypes.byref(system)):
            raise OSError('Cannot obtain CPU affinity')
        chosen = mask.value & -mask.value
        thread = kernel.GetCurrentThread()
        previous = kernel.SetThreadAffinityMask(thread, chosen)
        if not previous:
            raise OSError('Cannot pin timing thread')
        try:
            yield chosen.bit_length()-1
        finally:
            if not kernel.SetThreadAffinityMask(thread, previous):
                raise OSError('Cannot restore CPU affinity')
    else:
        previous = os.sched_getaffinity(0)
        chosen = min(previous)
        os.sched_setaffinity(0, {chosen})
        try:
            yield chosen
        finally:
            os.sched_setaffinity(0, previous)


def decode(x):
    x = np.asarray(x, float)
    if x.shape != (4,) or np.any(np.abs(x) > 1+1e-12):
        raise ValueError('Expected four coded coordinates inside the declared domain')
    return dict(learning_rate=float(.175+.125*x[0]), max_depth=int(round(6+3*x[1])),
                subsample=float(.75+.25*x[2]), reg_lambda=float(10**x[3]))


def canonical(x):
    x = np.asarray(x, float).copy()
    x[1] = (round(6+3*x[1])-6)/3
    return np.round(x, 12)


def fccd():
    corners = list(product([-1., 1.], repeat=4))
    axial = [tuple(sign if k == j else 0. for k in range(4)) for j in range(4) for sign in [-1., 1.]]
    return np.asarray(corners+axial+[(0.,)*4]*4)


def sequential_core():
    """Identical full-rank initial information in the matched DOE arms."""
    return fccd()


def initial_design(count=28):
    if count==28:
        return fccd()
    if count==20:
        full=fccd()
        # Five antipodal factorial pairs, another corner, all axes and a centre.
        points=np.vstack([full[[0,15,1,14,2,13,4,11,6,9,3]],full[16:24],np.zeros((1,4))])
        if np.linalg.matrix_rank(quadratic(points))!=15:
            raise ValueError('Reduced initial design lost quadratic rank')
        return points
    raise ValueError('Supported common initial designs have 20 or 28 evaluations')


def replication_schedule(total,count,*,seed,initial=28):
    if count==0:
        return {}
    if not 0<count<=8 or total-initial<=count:
        raise ValueError('Off-centre repeats must leave novel augmentation budget')
    rng=np.random.default_rng(seed)
    points=fccd()[16:24][rng.permutation(8)[:count]]
    slots=np.linspace(initial,total-1,count,dtype=int)
    return {int(i):p.tolist() for i,p in zip(slots,points)}


def space_filling(count, *, seed, exclude=()):
    """Choose the best of seeded LHS candidates by minimum coded distance.

    Optimize geometry after projecting integer depth, never using outcomes.
    """
    if count < 1:
        raise ValueError('A positive point count is required')
    rng = np.random.default_rng(seed)
    previous = np.asarray(exclude,float).reshape(-1,4)
    best = None
    for _ in range(12):
        uniform=qmc.LatinHypercube(d=4,rng=rng).random(count)
        points=2*uniform-1
        points[:,1]=(np.minimum(6,np.floor(7*uniform[:,1]))+3-6)/3
        points=np.asarray([canonical(p) for p in points])
        within=float(pdist(points).min()) if count>1 else float('inf')
        outside=float(cdist(points,previous).min()) if len(previous) else float('inf')
        score=min(within,outside)
        if score>1e-6 and (best is None or score>best[0]):
            best=score,points
    if best is None:
        raise ValueError('Could not construct distinct space-filling coordinates')
    return best[1]


def initial_lhs(count=28, *, seed):
    """Full-rank mixed-integer space-filling initial design matched in size to CCD."""
    if count < 15:
        raise ValueError('Full-rank four-factor quadratic LHS initialization requires at least 15 points')
    for attempt in range(32):
        step_seed = int(np.random.SeedSequence([int(seed), attempt]).generate_state(1)[0])
        points = space_filling(count, seed=step_seed)
        if np.linalg.matrix_rank(quadratic(points)) == 15:
            return points
    raise ValueError('Could not construct a full-rank quadratic LHS initial design')


def nested_space_filling_step(history, *, seed):
    """Outcome-independent one-step nested space-filling continuation."""
    exclude = np.asarray([r['coded'] for r in history], float) if history else ()
    return canonical(space_filling(1, seed=seed, exclude=exclude)[0])


def choose_observed(records, method, capacity):
    eligible=[r for r in records if r.get('eligible_within_time_budget',True)]
    if method=='Constrained_TPE':
        eligible=[r for r in eligible if r['latency_us']<=capacity['latency_cap_us']]
    if not eligible:
        return dict(accuracy=None,compromise=None)
    def score(r):
        return max(0.,capacity['reference_loss']-r['val_loss'])*max(0.,capacity['reference_latency']-r['latency_us'])
    return dict(accuracy=min(eligible,key=lambda r:r['val_loss'])['coded'],
                compromise=max(eligible,key=score)['coded'])


def quadratic(x):
    x = np.atleast_2d(x)
    return np.column_stack([np.ones(len(x)), x, x*x,
                            *[x[:, i]*x[:, j] for i in range(4) for j in range(i+1, 4)]])


def rmse(y, prediction):
    return float(np.sqrt(np.mean((np.asarray(y)-prediction)**2)))


def predict_probabilities(model,x):
    p=model.predict_proba(x).astype(float)
    return p/p.sum(axis=1,keepdims=True)


def profile_booster(booster, row, *, warmup, calls):
    with pinned_cpu() as core,threadpool_limits(limits=1):
        result = _profile_booster(booster, row, warmup=warmup, calls=calls)
    return dict(result, pinned_cpu_core=core)


def _profile_booster(booster, row, *, warmup, calls):
    """CPU, one thread, fresh DMatrix per prediction; raw timings retained."""
    booster.set_param({'device': 'cpu', 'nthread': 1})
    row = np.atleast_2d(np.asarray(row, dtype=np.float32))
    indices=np.linspace(0,len(row)-1,min(32,len(row),calls),dtype=int)
    panel=row[indices]
    for i in range(warmup):
        booster.predict(xgb.DMatrix(panel[i%len(panel):i%len(panel)+1], nthread=1))
    raw = []
    for i in range(calls):
        start = time.perf_counter_ns()
        booster.predict(xgb.DMatrix(panel[i%len(panel):i%len(panel)+1], nthread=1))
        raw.append((time.perf_counter_ns()-start)/1000)
    return dict(median_us=float(np.median(raw)), raw_us=raw, warmups=warmup,
                timed_calls=calls,panel_rows=len(panel),panel_indices=indices.tolist(),
                panel_sha256=hashlib.sha256(panel.tobytes()).hexdigest(),
                operation='fresh single-row DMatrix plus Booster.predict, CPU nthread=1; deterministic label-free panel')


def _numeric(x):
    return np.asarray(x,dtype=np.float32)


def preprocessor(x,task):
    categorical=task.get('categorical_features',[])
    numeric=[i for i in range(x.shape[1]) if i not in categorical]
    return ColumnTransformer([('numeric',FunctionTransformer(_numeric),numeric),
        ('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),categorical)])


def fit_model(x, y, coordinate, *, trees, seed, device, threads=4,task=None):
    task=task or dict(task='regression',categorical_features=[])
    transform=preprocessor(x,task)
    classification=task['task']=='classification'
    estimator=(xgb.XGBClassifier if classification else xgb.XGBRegressor)(**decode(coordinate), n_estimators=trees,
        tree_method='hist', device=device, n_jobs=threads, random_state=seed,
        objective='binary:logistic' if classification else 'reg:squarederror')
    model=make_pipeline(transform,estimator)
    model.fit(x, y)
    actual_device = json.loads(model[-1].get_booster().save_config())['learner']['generic_param']['device']
    if device == 'cuda' and not actual_device.startswith('cuda'):
        raise RuntimeError('CUDA training requested but model reports a CPU device')
    return model


def development_evaluation(x, y, coordinate, *, folds, split_seed, model_seed,
                           trees, device, warmup, calls,task=None,timing_panel=None,fold_seeds=None,threads=4):
    """Only development arrays are accepted; no test outcome or test callback."""
    started = time.perf_counter()
    records = []
    task=task or dict(task='regression',categorical_features=[])
    classification=task['task']=='classification'
    if fold_seeds is not None:
        from numbers import Integral
        if (isinstance(fold_seeds, (str, bytes)) or len(fold_seeds) != folds
                or any(isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0
                       or seed > 2**32-1 for seed in fold_seeds)):
            raise ValueError('fold_seeds must contain one uint32 integer per fold')
        fold_seeds = [int(seed) for seed in fold_seeds]
    groups=group_ids(x,task)
    splitter=(GroupKFold(n_splits=folds,shuffle=True,random_state=split_seed) if groups is not None else
        TimeSeriesSplit(n_splits=folds) if task.get('split_policy')=='chronological_final' else
        (StratifiedKFold if classification else KFold)(folds,shuffle=True,random_state=split_seed))
    fold_indices=splitter.split(x,y,groups) if groups is not None else splitter.split(x,y)
    for fold, (train, valid) in enumerate(fold_indices):
        seed = (fold_seeds[fold] if fold_seeds is not None else
                int(np.random.SeedSequence([model_seed, fold]).generate_state(1)[0]))
        model = fit_model(x[train], y[train], coordinate, trees=trees, seed=seed,
                          device=device,threads=threads,task=task)
        training_device = json.loads(model[-1].get_booster().save_config())['learner']['generic_param']['device']
        model[-1].get_booster().set_param({'device':'cpu'})
        prediction = model.predict(x[valid])
        metrics=(dict(macro_f1=float(f1_score(y[valid],prediction,average='macro',labels=[0,1],zero_division=0)),
                      log_loss=float(log_loss(y[valid],predict_probabilities(model,x[valid]),labels=[0,1])))
                 if classification else dict(rmse=rmse(y[valid],prediction)))
        loss=1-metrics['macro_f1'] if classification else metrics['rmse']
        panel=model[:-1].transform(x if timing_panel is None else timing_panel)
        timing = profile_booster(model[-1].get_booster(), panel, warmup=warmup, calls=calls)
        if timing_panel is not None:
            timing['source_panel_sha256']=hashlib.sha256(json.dumps(np.asarray(timing_panel).tolist(),sort_keys=True,separators=(',',':')).encode()).hexdigest()
        records.append(dict(fold_id=fold, model_seed=seed, training_device=training_device, val_loss=loss,
                            latency=timing, train_rows=len(train), validation_rows=len(valid),**metrics))
    return dict(coded=canonical(coordinate).tolist(), natural=decode(coordinate), folds=records,
        response='one_minus_macro_f1' if classification else 'rmse',
        val_loss=float(np.mean([r['val_loss'] for r in records])),
        latency_us=float(np.mean([r['latency']['median_us'] for r in records])),
        actual_model_fits=folds, tree_depth_work=int(folds*trees*2**decode(coordinate)['max_depth']),
        elapsed_seconds=time.perf_counter()-started)


def _gp_candidate_pool(unique, *, seed, pool_size=2048):
    rng = np.random.default_rng(seed)
    pool=rng.uniform(-1,1,(pool_size,4))
    pool[:,1]=(rng.integers(3,10,pool_size)-6)/3
    candidates = np.asarray([canonical(p) for p in pool])
    distance = np.linalg.norm(candidates[:, None]-unique, axis=2).min(axis=1)
    return candidates[distance > 1e-6]


def make_gp_regressor(seed, gp_variant='legacy'):
    """Construct the Matern-5/2 + WhiteKernel GP regressor for the 2x2 stabilization variants."""
    legacy_kernel = ConstantKernel(1)*Matern(np.ones(4), nu=2.5)+WhiteKernel(1e-5)
    stabilized_kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(np.ones(4), length_scale_bounds=(0.1, 1e3), nu=2.5)
        + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-8, 10.0))
    )
    if gp_variant == 'legacy':
        return GaussianProcessRegressor(
            kernel=legacy_kernel, normalize_y=True, random_state=seed, n_restarts_optimizer=0,
        )
    if gp_variant == 'bounds_only':
        return GaussianProcessRegressor(
            kernel=stabilized_kernel, normalize_y=True, random_state=seed, n_restarts_optimizer=0,
        )
    if gp_variant == 'restarts_only':
        return GaussianProcessRegressor(
            kernel=legacy_kernel, normalize_y=True, random_state=seed, n_restarts_optimizer=2,
        )
    if gp_variant == 'stabilized':
        # Domain-bounded length scales on [-1, 1]^4, interior noise initialization,
        # and multi-start L-BFGS to prevent delta-spike collapse under clustered noisy evaluations.
        return GaussianProcessRegressor(
            kernel=stabilized_kernel, normalize_y=True, random_state=seed, n_restarts_optimizer=2,
        )
    raise ValueError(f'Unknown gp_variant: {gp_variant}')


def gp_proposal(records, *, seed, pool_size=2048, gp_variant='legacy'):
    x = np.asarray([r['coded'] for r in records])
    y = np.asarray([r['val_loss'] for r in records])
    unique = np.unique(x, axis=0)
    gp = make_gp_regressor(seed, gp_variant=gp_variant)
    gp.fit(x,y)  # Retain centre/off-centre replication for noise estimation.
    candidates = _gp_candidate_pool(unique, seed=seed, pool_size=pool_size)
    mean, sd = gp.predict(candidates, return_std=True)
    noise=float(gp.kernel_.k2.noise_level)*(float(y.std()) or 1.)**2
    sd=np.sqrt(np.maximum(sd**2-noise,0))
    improvement = float(gp.predict(unique).min())-mean
    z = np.divide(improvement, sd, out=np.zeros_like(sd), where=sd > 0)
    ei = np.where(sd>0,improvement*norm.cdf(z)+sd*norm.pdf(z),np.maximum(improvement,0))
    return candidates[int(np.argmax(ei))]


def random_pool_proposal(records, *, seed, pool_size=2048):
    """Same-candidate-pool random-choice control isolating EI acquisition from pool generation."""
    unique = np.unique(np.asarray([r['coded'] for r in records], float), axis=0)
    candidates = _gp_candidate_pool(unique, seed=seed, pool_size=pool_size)
    if not len(candidates):
        raise ValueError('No distinct candidate remained in the shared proposal pool')
    choice_seed = int(np.random.SeedSequence([int(seed), 1]).generate_state(1)[0])
    idx = int(np.random.default_rng(choice_seed).integers(0, len(candidates)))
    return candidates[idx]


def surface_candidates(records, *, seed, reference_loss, reference_latency):
    x = np.asarray([r['coded'] for r in records])
    design = quadratic(x)
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError('Final response surface must identify all quadratic terms')
    beta_loss = np.linalg.lstsq(design, [r['val_loss'] for r in records], rcond=None)[0]
    beta_latency = np.linalg.lstsq(design, [r['latency_us'] for r in records], rcond=None)[0]
    def objective(point, compromise):
        features = quadratic(canonical(point))[0]
        loss = features@beta_loss
        if not compromise:
            return float(loss)
        latency = features@beta_latency
        return -float(max(0., 1-loss/reference_loss)*max(0., 1-latency/reference_latency))
    result = {}
    for policy in ['accuracy', 'compromise']:
        candidates = []
        for depth in range(3, 10):
            def expand(v):
                return np.asarray([v[0], (depth-6)/3, v[1], v[2]])
            optimized = differential_evolution(lambda v: objective(expand(v), policy == 'compromise'),
                [(-1, 1)]*3, seed=seed+depth, maxiter=40, popsize=6, polish=True)
            candidates.append((optimized.fun, canonical(expand(optimized.x))))
        result[policy] = min(candidates, key=lambda r:r[0])[1].tolist()
    return result

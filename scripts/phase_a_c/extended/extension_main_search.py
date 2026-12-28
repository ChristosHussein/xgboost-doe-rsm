"""Tier-1 development stages (search, timed, responses, baselines) for the main research extension."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import warnings

import numpy as np
import optuna

from extended.common import RunEvidence, atomic_json, digest, exclusive_run
from extended.extension_downstream import (
    run_crossed_response_checks,
    run_reference_baselines,
    run_timed_search_case,
)
from extended.extension_main import (
    ALL_METHODS,
    PRIMARY_METHODS,
    _build_optuna_study,
    _case_dir,
    _case_list_for_dataset,
    _initial_points_for,
    _method_init_family,
    _now,
    _optuna_ask_canonical,
    _sha_file,
    validate_main_protocol,
)
from extended.extension_search import (
    _array_hash,
    _capacity_calibration,
    _evaluate,
    _fold_seeds,
    _partition,
)
from extended.holdout import DevelopmentData, assert_development_unopened
from extended.models import (
    canonical,
    fccd,
    gp_proposal,
    nested_space_filling_step,
    random_pool_proposal,
)
from extended.seed_design import enumerate_cases, model_fit_seed, optimizer_seed, partition_seed
from extended.session import checkpoint_boundary


def run_search_stage(
    bundles: dict[str, DevelopmentData],
    protocol: dict,
    destination: Path,
    *,
    resume: bool = False,
) -> dict:
    """Stage 2: capacity calibration + crossed primary/secondary searches + freeze."""
    validate_main_protocol(protocol)
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)

    gp_kwargs = dict(protocol.get('gp_proposal_kwargs', {}))
    if 'gp_variant' in protocol:
        gp_kwargs['gp_variant'] = protocol['gp_variant']
    checkpoints = [int(c) for c in protocol['checkpoints']]
    initial = int(protocol['initial_evaluations'])
    max_evals = checkpoints[-1]

    frozen_records = []
    source_files: dict[str, str] = {}
    dataset_summaries = {}

    for dataset in protocol['datasets']:
        bundle = bundles[dataset]
        metadata = bundle.metadata['identity']['metadata']
        x, y = np.asarray(bundle.x), np.asarray(bundle.y)
        contract = dict(
            schema='main-dataset-contract-v1',
            protocol_sha256=digest(protocol),
            dataset_id=dataset,
            search_manifest_sha256=bundle.manifest_sha256,
            x_sha256=_array_hash(x),
            y_sha256=_array_hash(y),
            row_ids_sha256=_array_hash(bundle.row_ids),
        )
        ds_root = destination / dataset
        ds_root.mkdir(parents=True, exist_ok=True)
        cpath = ds_root / 'dataset_contract.json'
        if cpath.exists():
            if not resume:
                raise FileExistsError(f'Existing search directory for {dataset} requires resume=True')
            if json.loads(cpath.read_text(encoding='utf-8')) != contract:
                raise ValueError(f'Dataset contract changed on resume for {dataset}')
        else:
            atomic_json(cpath, contract)

        cases_all = _case_list_for_dataset(dataset, protocol)
        part_capacities = {}
        part_info = {}
        ds_eval_rows = []
        cal_records = []

        for pid in protocol['partition_ids']:
            pkey = partition_seed(protocol['master_seed'], dataset, pid)
            search_idx, assess_idx = _partition(x, y, metadata, pkey, pid, protocol)
            part_info[str(pid)] = dict(
                partition_id=pid,
                search_rows=len(search_idx),
                internal_assess_rows=len(assess_idx),
                search_row_ids_sha256=_array_hash(bundle.row_ids[search_idx]),
                internal_assess_row_ids_sha256=_array_hash(bundle.row_ids[assess_idx]),
            )
            local = dict(protocol, _cv_seed=pkey)
            cal, capacity = _capacity_calibration(
                ds_root, x, y, metadata, protocol, dataset, pid, search_idx, contract, resume,
            )
            cal_records.extend(cal)
            part_capacities[str(pid)] = int(capacity)
            local['trees'] = int(capacity)
            xx, yy = x[search_idx], y[search_idx]

            # Record calibration hashes
            for p in (ds_root / 'capacity_calibration' / str(pid)).rglob('*.json'):
                source_files[p.relative_to(destination).as_posix()] = _sha_file(p)

            for case in [c for c in cases_all if c['partition_id'] == pid]:
                cdir = _case_dir(ds_root, case)
                case_contract = dict(contract, case=case, capacity=int(capacity))
                case_id = hashlib.sha256(case['case_identity'].encode()).hexdigest()[:20]
                method = case['method_id']
                init_pts = _initial_points_for(
                    method, initial, int(case['initialization_seed']), int(case['optimizer_seed']),
                )
                study = _build_optuna_study(method, int(case['optimizer_seed']))

                with exclusive_run(cdir):
                    evidence = RunEvidence(cdir, case_contract, case_id, resume=resume)
                    saved = evidence.evaluations()
                    if len(saved) > max_evals:
                        raise ValueError('Unexpected extra evaluations in main case ledger')
                    history = []
                    occurrences: Counter = Counter()
                    case_rows = []
                    for i in range(max_evals):
                        checkpoint_boundary()
                        prop_start = time.perf_counter()
                        trial = None
                        step_seed = int(np.random.SeedSequence([int(case['optimizer_seed']), i]).generate_state(1)[0])
                        if study is not None:
                            trial, point = _optuna_ask_canonical(study)
                        elif init_pts is not None and i < initial:
                            point = canonical(init_pts[i])
                        elif method in ('Planned_CCD', 'Planned_LHS', 'Native_LHS'):
                            point = nested_space_filling_step(history, seed=step_seed)
                        elif method == 'Random_Pool_CCD':
                            point = random_pool_proposal(
                                history, seed=step_seed,
                                pool_size=int(gp_kwargs.get('pool_size', 2048)),
                            )
                        else:
                            with warnings.catch_warnings():
                                warnings.simplefilter('ignore')
                                point = gp_proposal(history, seed=step_seed, **gp_kwargs)
                        prop_elapsed = time.perf_counter() - prop_start

                        occ = occurrences[tuple(point.tolist())]
                        occurrences[tuple(point.tolist())] += 1
                        seeds = _fold_seeds(protocol, dataset, pid, point, case['model_schedule_id'], occ)

                        if i < len(saved):
                            row = saved[i]
                            if (row['coded'] != point.tolist() or row['fold_seeds'] != seeds
                                    or row['occurrence_id'] != occ):
                                raise ValueError(f'Main search replay mismatch at {case_id} eval {i}')
                        else:
                            can_share = (
                                i < initial and case['initialization_id'] in ('ccd', 'lhs')
                            )
                            copied = False
                            cache_read_s = 0.0
                            if can_share:
                                shared_key = dict(
                                    contract=contract, partition_id=pid,
                                    initialization_id=case['initialization_id'],
                                    model_schedule_id=case['model_schedule_id'],
                                    coded=point.tolist(), occurrence_id=occ,
                                    fold_seeds=seeds, capacity=int(capacity),
                                )
                                sid = digest(shared_key)
                                sdir = ds_root / 'shared_initial' / sid
                                c_start = time.perf_counter()
                                with exclusive_run(sdir):
                                    s_ev = RunEvidence(sdir, shared_key, sid, resume=sdir.exists())
                                    try:
                                        result = s_ev.read('evaluation')
                                        copied = True
                                        cache_read_s = time.perf_counter() - c_start
                                    except FileNotFoundError:
                                        result = _evaluate(xx, yy, point, seeds, local, metadata)
                                        result.update(shared_key=shared_key)
                                        s_ev.write('evaluation', result)
                            else:
                                result = _evaluate(xx, yy, point, seeds, local, metadata)

                            row = dict(
                                case_id=case_id,
                                case_identity=case['case_identity'],
                                evaluation_index=i,
                                coded=point.tolist(),
                                occurrence_id=occ,
                                fold_seeds=seeds,
                                val_loss=float(result['val_loss']),
                                latency_us=float(result['latency_us']),
                                actual_model_fits=int(result['actual_model_fits']),
                                logical_model_fits=int(result['actual_model_fits']),
                                physical_model_fits=0 if copied else int(result['actual_model_fits']),
                                logical_elapsed_seconds=float(result['elapsed_seconds']),
                                physical_elapsed_seconds=0.0 if copied else float(result['elapsed_seconds']),
                                cache_read_elapsed_seconds=float(cache_read_s),
                                proposal_elapsed_seconds=float(prop_elapsed),
                                copied_cache=copied,
                            )
                            evidence.write(f'evaluation_{i:06d}', row)
                        if study is not None and trial is not None:
                            study.tell(trial, row['val_loss'])
                        history.append(dict(coded=row['coded'], val_loss=row['val_loss']))
                        case_rows.append(row)
                        ds_eval_rows.append(row)

                    for p in cdir.glob('*.json'):
                        source_files[p.relative_to(destination).as_posix()] = _sha_file(p)

                for cp in checkpoints:
                    best_i = min(range(cp), key=lambda k: (case_rows[k]['val_loss'], k))
                    frozen_records.append(dict(
                        dataset=dataset,
                        partition_id=pid,
                        initialization_id=case['initialization_id'],
                        optimizer_id=case['optimizer_id'],
                        model_schedule_id=case['model_schedule_id'],
                        method_id=method,
                        tier=case['tier'],
                        budget_kind='fixed_fits',
                        checkpoint=cp,
                        trees=int(capacity),
                        case_id=case_id,
                        case_identity=case['case_identity'],
                        selected_evaluation_index=best_i,
                        coded=case_rows[best_i]['coded'],
                        selected_val_loss=case_rows[best_i]['val_loss'],
                    ))

        dataset_summaries[dataset] = dict(
            dataset=dataset,
            partitions=part_info,
            partition_capacities=part_capacities,
            logical_model_fits=sum(r['logical_model_fits'] for r in ds_eval_rows),
            physical_model_fits=sum(r['physical_model_fits'] for r in ds_eval_rows)
            + sum(r['actual_model_fits'] for r in cal_records),
            physical_evaluation_seconds=float(sum(r['physical_elapsed_seconds'] for r in ds_eval_rows)),
            logical_evaluation_seconds=float(sum(r['logical_elapsed_seconds'] for r in ds_eval_rows)),
            proposal_seconds=float(sum(r['proposal_elapsed_seconds'] for r in ds_eval_rows)),
            calibration_seconds=float(sum(r['elapsed_seconds'] for r in cal_records)),
        )

    freeze_payload = dict(
        schema='main-search-freeze-v1',
        protocol_sha256=digest(protocol),
        selections=frozen_records,
        dataset_summaries=dataset_summaries,
        source_files=source_files,
        final_outcomes_accessed=False,
        main_assessment_accessed=False,
    )
    freeze_path = destination / 'search_freeze.json'
    if freeze_path.exists():
        saved_freeze = json.loads(freeze_path.read_text(encoding='utf-8'))
        if saved_freeze != freeze_payload:
            raise ValueError('Search freeze changed after completion')
    else:
        atomic_json(freeze_path, freeze_payload)
    return freeze_payload


def run_timed_stage(
    bundles: dict[str, DevelopmentData],
    protocol: dict,
    destination: Path,
    *,
    resume: bool = False,
) -> dict:
    """Stage 3: equal-wall-clock timed searches for primary pair on timed block."""
    destination = Path(destination).resolve()
    search_freeze = json.loads((destination / 'search_freeze.json').read_text(encoding='utf-8'))
    if search_freeze['protocol_sha256'] != digest(protocol):
        raise ValueError('search_freeze protocol mismatch before timed stage')

    timed_cfg = protocol.get('timed_search', {})
    if not timed_cfg.get('enabled', True):
        payload = dict(schema='main-timed-freeze-v1', enabled=False,
                       protocol_sha256=digest(protocol), selections=[], records=[])
        atomic_json(destination / 'timed_freeze.json', payload)
        return payload

    timed_parts = timed_cfg.get('partition_ids', protocol['partition_ids'])
    timed_opts = timed_cfg.get('optimizer_ids', protocol['optimizer_ids'][:2])
    timed_mods = timed_cfg.get('model_schedule_ids', protocol['model_schedule_ids'][:1])
    per_ds_limit = timed_cfg.get('time_limit_seconds_by_dataset', {})
    default_limit = float(timed_cfg.get('default_time_limit_seconds', 30.0))
    gp_pool_size = int(protocol.get('gp_proposal_kwargs', {}).get('pool_size', 2048))

    timed_records = []
    timed_selections = []
    source_files = {}

    for dataset in protocol['datasets']:
        bundle = bundles[dataset]
        metadata = bundle.metadata['identity']['metadata']
        x, y = np.asarray(bundle.x), np.asarray(bundle.y)
        ds_root = destination / dataset
        ds_summary = search_freeze['dataset_summaries'][dataset]
        limit_s = float(per_ds_limit.get(dataset, default_limit))
        cases = enumerate_cases(
            [dataset], timed_parts, list(PRIMARY_METHODS), timed_opts, timed_mods,
            master_seed=protocol['master_seed'], initialization_ids=['ccd'],
        )
        for pid in timed_parts:
            pkey = partition_seed(protocol['master_seed'], dataset, pid)
            search_idx, _ = _partition(x, y, metadata, pkey, pid, protocol)
            xx, yy = x[search_idx], y[search_idx]
            capacity = int(ds_summary['partition_capacities'][str(pid)])
            local = dict(protocol, _cv_seed=pkey, trees=capacity)
            init_pts = np.asarray([canonical(p) for p in fccd()], dtype=float)
            contract = dict(
                schema='main-timed-contract-v1',
                protocol_sha256=digest(protocol),
                search_freeze_sha256=_sha_file(destination / 'search_freeze.json'),
                dataset=dataset, partition_id=pid, capacity=capacity,
            )
            for case in [c for c in cases if c['partition_id'] == pid]:
                cdir = (
                    ds_root / 'timed_search' / str(pid) / str(case['optimizer_id'])
                    / str(case['model_schedule_id']) / case['method_id']
                )

                def _eval_fn(pt, occ, _idx, _xx=xx, _yy=yy, _case=case, _pid=pid, _local=local, _meta=metadata):
                    seeds = _fold_seeds(protocol, dataset, _pid, pt, _case['model_schedule_id'], occ)
                    return _evaluate(_xx, _yy, pt, seeds, _local, _meta)

                summary = run_timed_search_case(
                    cdir, case, contract,
                    time_limit_seconds=limit_s,
                    evaluate_fn=_eval_fn,
                    initial_points=init_pts,
                    max_evaluations_cap=int(timed_cfg.get('max_evaluations_cap', 256)),
                    gp_pool_size=gp_pool_size,
                    gp_variant=protocol.get('gp_variant', 'legacy'),
                    resume=resume,
                )
                for p in cdir.glob('*.json'):
                    source_files[p.relative_to(destination).as_posix()] = _sha_file(p)
                timed_records.append({
                    **summary,
                    'dataset': dataset,
                    'partition_id': pid,
                    'optimizer_id': case['optimizer_id'],
                    'model_schedule_id': case['model_schedule_id'],
                    'method_id': case['method_id'],
                })
                sel = summary.get('selected')
                timed_selections.append(dict(
                    dataset=dataset,
                    partition_id=pid,
                    initialization_id='ccd',
                    optimizer_id=case['optimizer_id'],
                    model_schedule_id=case['model_schedule_id'],
                    method_id=case['method_id'] + '__timed',
                    base_method_id=case['method_id'],
                    tier='timed',
                    budget_kind='wall_clock',
                    time_limit_seconds=limit_s,
                    checkpoint=None,
                    trees=capacity,
                    case_identity=case['case_identity'],
                    coded=sel['coded'] if sel is not None else None,
                    selected_val_loss=sel['val_loss'] if sel is not None else None,
                ))

    payload = dict(
        schema='main-timed-freeze-v1',
        enabled=True,
        protocol_sha256=digest(protocol),
        search_freeze_sha256=_sha_file(destination / 'search_freeze.json'),
        selections=timed_selections,
        records=timed_records,
        source_files=source_files,
        final_outcomes_accessed=False,
    )
    tpath = destination / 'timed_freeze.json'
    if tpath.exists() and json.loads(tpath.read_text(encoding='utf-8')) != payload:
        raise ValueError('Timed freeze changed after completion')
    atomic_json(tpath, payload)
    return payload


def run_responses_stage(
    bundles: dict[str, DevelopmentData],
    protocol: dict,
    destination: Path,
    *,
    resume: bool = False,
) -> dict:
    """Stage 4: post-freeze global + local crossed response checks on response block."""
    destination = Path(destination).resolve()
    search_freeze = json.loads((destination / 'search_freeze.json').read_text(encoding='utf-8'))
    rcfg = protocol.get('response_checks', {})
    r_parts = rcfg.get('partition_ids', protocol['partition_ids'])
    r_opts = rcfg.get('optimizer_ids', protocol['optimizer_ids'][:2])
    r_mods = rcfg.get('model_schedule_ids', protocol['model_schedule_ids'][:1])
    max_cp = int(protocol['checkpoints'][-1])

    all_summaries = []
    for dataset in protocol['datasets']:
        bundle = bundles[dataset]
        metadata = bundle.metadata['identity']['metadata']
        x, y = np.asarray(bundle.x), np.asarray(bundle.y)
        ds_root = destination / dataset
        ds_summary = search_freeze['dataset_summaries'][dataset]

        for pid in r_parts:
            pkey = partition_seed(protocol['master_seed'], dataset, pid)
            search_idx, _ = _partition(x, y, metadata, pkey, pid, protocol)
            xx, yy = x[search_idx], y[search_idx]
            capacity = int(ds_summary['partition_capacities'][str(pid)])
            local = dict(protocol, _cv_seed=pkey, trees=capacity)

            # Gather frozen final-checkpoint cases in the response block
            frozen_cases = []
            for sel in search_freeze['selections']:
                if (sel['dataset'] == dataset and sel['partition_id'] == pid
                        and sel['checkpoint'] == max_cp
                        and sel['optimizer_id'] in r_opts
                        and sel['model_schedule_id'] in r_mods):
                    cdir = (
                        ds_root / 'fixed_search' / str(pid) / sel['initialization_id']
                        / str(sel['optimizer_id']) / str(sel['model_schedule_id']) / sel['method_id']
                    )
                    evals = [
                        json.loads((cdir / f'evaluation_{i:06d}.json').read_text(encoding='utf-8'))['payload']
                        for i in range(max_cp)
                    ]
                    frozen_cases.append(dict(
                        case_id=sel['case_id'],
                        method_id=sel['method_id'],
                        selected_coded=sel['coded'],
                        evaluations=[dict(coded=e['coded'], val_loss=e['val_loss']) for e in evals],
                    ))

            def _panel_eval(pt, rep, _xx=xx, _yy=yy, _pid=pid, _local=local, _meta=metadata):
                # Independent confirmation model-seed schedule offset by +1000 + rep
                seeds = _fold_seeds(protocol, dataset, _pid, pt, 1000 + rep, rep)
                return _evaluate(_xx, _yy, pt, seeds, _local, _meta)

            contract = dict(
                schema='main-responses-contract-v1',
                protocol_sha256=digest(protocol),
                search_freeze_sha256=_sha_file(destination / 'search_freeze.json'),
                capacity=capacity,
            )
            res = run_crossed_response_checks(
                ds_root / 'response_checks' / str(pid),
                dataset_id=dataset,
                partition_id=pid,
                frozen_cases=frozen_cases,
                contract=contract,
                evaluate_panel_fn=_panel_eval,
                master_seed=int(protocol['master_seed']),
                global_points=int(rcfg.get('global_points', 32)),
                local_points=int(rcfg.get('local_points', 16)),
                replicates=int(rcfg.get('replicates', 3)),
                attribution_samples=int(rcfg.get('attribution_samples', 2048)),
                gp_variant=protocol.get('gp_variant', 'legacy'),
                resume=resume,
            )
            all_summaries.append(res)

    payload = dict(
        schema='main-responses-summary-v1',
        protocol_sha256=digest(protocol),
        search_freeze_sha256=_sha_file(destination / 'search_freeze.json'),
        panels=all_summaries,
        total_panel_seconds=float(sum(p['panel_evaluation_seconds'] for p in all_summaries)),
        total_panel_fits=int(sum(p['panel_model_fits'] for p in all_summaries)),
        final_outcomes_accessed=False,
    )
    atomic_json(destination / 'response_analysis.json', payload)
    return payload


def run_baselines_stage(
    bundles: dict[str, DevelopmentData],
    protocol: dict,
    destination: Path,
    *,
    resume: bool = False,
) -> dict:
    """Stage 5: untuned reference baselines on every partition (internal dev assessment)."""
    destination = Path(destination).resolve()
    search_freeze = json.loads((destination / 'search_freeze.json').read_text(encoding='utf-8'))
    records = {}
    total_s = 0.0
    for dataset in protocol['datasets']:
        bundle = bundles[dataset]
        metadata = bundle.metadata['identity']['metadata']
        x, y = np.asarray(bundle.x), np.asarray(bundle.y)
        ds_summary = search_freeze['dataset_summaries'][dataset]
        records[dataset] = {}
        for pid in protocol['partition_ids']:
            pkey = partition_seed(protocol['master_seed'], dataset, pid)
            s_idx, a_idx = _partition(x, y, metadata, pkey, pid, protocol)
            capacity = int(ds_summary['partition_capacities'][str(pid)])
            res = run_reference_baselines(
                destination / dataset / 'baselines' / str(pid),
                x[s_idx], y[s_idx], x[a_idx], y[a_idx],
                metadata=metadata,
                calibrated_trees=capacity,
                seed=model_fit_seed(protocol['master_seed'], dataset, pid, canonical([0, 0, 0, 0]), 0, 0, 0),
                device=protocol['device'],
                threads=int(protocol['fit_threads']),
                contract=dict(protocol_sha256=digest(protocol), dataset=dataset, partition_id=pid),
                eval_label='DEVELOPMENT_INTERNAL_PARTITION',
                resume=resume,
            )
            records[dataset][str(pid)] = res
            total_s += float(res['total_elapsed_seconds'])

    payload = dict(
        schema='main-baselines-summary-v1',
        protocol_sha256=digest(protocol),
        datasets=records,
        total_elapsed_seconds=total_s,
        final_outcomes_accessed=False,
    )
    atomic_json(destination / 'baselines_summary.json', payload)
    return payload


"""Stage worker for the 10-stage crossed research extension main engine."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'phase_a_rsm_blocking'
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from extended.campaign_freeze import (
    REQUIREMENTS_FILES,
    build_source_manifest,
    collect_extension_source_files,
    freeze_campaign_source,
    package_versions,
    sha_file as _sha_file,
)
from extended.common import atomic_json, digest, exclusive_run
from extended.extension_main import (
    MAIN_PROTOCOL_VERSION,
    run_baselines_stage,
    run_final_and_analyze_stage,
    run_main_assess_stage,
    run_readiness_stage,
    run_refit_stage,
    run_responses_stage,
    run_search_stage,
    run_timed_stage,
    run_timing_stage,
    validate_main_protocol,
)
from extended.fresh_data import load_search_pool, prepare_task
from extended.holdout import assert_development_unopened, load_development
from extended.session import (
    GlobalBudgetStopRequested,
    OperatorPauseRequested,
    SessionBudgetReached,
    checkpoint_boundary,
    configure,
    finish_session,
)

EXIT_ROLLOVER, EXIT_PAUSE, EXIT_BUDGET = 75, 76, 77
STAGES = [
    'prepare',
    'search',
    'timed',
    'responses',
    'baselines',
    'main_assess',
    'refit',
    'timing',
    'readiness',
    'final_and_analyze',
]
PROBE_ALLOWED_STAGES = {'prepare', 'search', 'timed', 'responses', 'baselines', 'refit', 'timing'}


def source_files() -> list[str]:
    return collect_extension_source_files(ROOT, [
        'phase_a_rsm_blocking/scripts/run_research_extension_main.py',
        'phase_a_rsm_blocking/scripts/supervise_research_extension.py',
        'phase_a_rsm_blocking/scripts/supervise_research_extension_main.py',
    ])


def source_manifest() -> dict:
    return build_source_manifest(ROOT, source_files())


def freeze_source(output: Path, proto: dict, *, resume: bool) -> dict:
    return freeze_campaign_source(
        ROOT,
        output,
        proto,
        source_manifest(),
        resume=resume,
        packages=package_versions(),
        mismatch_message='Existing main campaign requires --resume with identical frozen source, protocol, and environment',
        empty_dir_message='New campaign requires an empty output directory',
    )


def _load_search_bundles(proto: dict, cache: Path, registry: Path) -> dict:
    return {name: load_search_pool(name, cache, registry) for name in proto['datasets']}


def _load_outer_dev_bundles(proto: dict, cache: Path, registry: Path) -> dict:
    """Load sealed/<ds>/development.npz (outer 80% dev pool) without opening final.npz.

    In ``probe`` mode, returns the inner search pool ONLY so probes never even
    touch ``sealed/<ds>/development.npz`` or ``main_assessment`` rows!
    """
    if proto['mode'] == 'probe':
        return _load_search_bundles(proto, cache, registry)
    out = {}
    for name in proto['datasets']:
        load_search_pool(name, cache, registry)  # verifies full provenance + unopened registry
        bundle = load_development(cache / 'sealed' / name)
        assert_development_unopened(bundle)
        out[name] = bundle
    return out


def _run_prepare(proto: dict, args) -> dict:
    prepared = {}
    for name in proto['datasets']:
        checkpoint_boundary()
        manifest = prepare_task(name, args.cache, args.access_registry, download=args.download)
        prepared[name] = dict(source_manifest_sha256=digest(manifest), dataset_manifest=manifest)
    receipt = dict(
        protocol_sha256=digest(proto),
        prepared=prepared,
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    rpath = args.output_dir / 'prepare_receipt.json'
    if rpath.exists():
        old = json.loads(rpath.read_text(encoding='utf-8'))
        if old.get('protocol_sha256') != receipt['protocol_sha256'] or old.get('prepared') != receipt['prepared']:
            raise ValueError('Prepared source identity changed on resume')
        return old
    atomic_json(rpath, receipt)
    return receipt


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=STAGES, required=True)
    parser.add_argument('--protocol-file', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=ROOT / 'data/regression_suite')
    parser.add_argument('--access-registry', type=Path, default=ROOT / 'data/prospective_final_access.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--pause-file', type=Path)
    parser.add_argument('--budget-stop-file', type=Path)
    parser.add_argument('--run-hours', type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    proto = json.loads(args.protocol_file.read_text(encoding='utf-8'))
    validate_main_protocol(proto)
    if proto['mode'] == 'probe' and args.stage not in PROBE_ALLOWED_STAGES:
        raise ValueError(f'Stage {args.stage} is forbidden in development probe mode')
    if args.stage != 'prepare' and args.download:
        parser.error('--download is only valid with --stage prepare')

    args.output_dir = args.output_dir.resolve()
    try:
        with exclusive_run(args.output_dir):
            freeze_source(args.output_dir, proto, resume=args.resume)
            session = configure(
                args.run_hours, args.output_dir,
                pause_file=args.pause_file, budget_stop_file=args.budget_stop_file,
            )
            session.activate()
            checkpoint_boundary()

            if args.stage == 'prepare':
                res = _run_prepare(proto, args)
            elif args.stage == 'search':
                res = run_search_stage(_load_search_bundles(proto, args.cache, args.access_registry), proto, args.output_dir, resume=args.resume)
            elif args.stage == 'timed':
                res = run_timed_stage(_load_search_bundles(proto, args.cache, args.access_registry), proto, args.output_dir, resume=args.resume)
            elif args.stage == 'responses':
                res = run_responses_stage(_load_search_bundles(proto, args.cache, args.access_registry), proto, args.output_dir, resume=args.resume)
            elif args.stage == 'baselines':
                res = run_baselines_stage(_load_search_bundles(proto, args.cache, args.access_registry), proto, args.output_dir, resume=args.resume)
            elif args.stage == 'main_assess':
                res = run_main_assess_stage(_load_search_bundles(proto, args.cache, args.access_registry), proto, args.output_dir, resume=args.resume)
            elif args.stage == 'refit':
                res = run_refit_stage(_load_outer_dev_bundles(proto, args.cache, args.access_registry), proto, args.output_dir, resume=args.resume)
            elif args.stage == 'timing':
                res = run_timing_stage(_load_outer_dev_bundles(proto, args.cache, args.access_registry), proto, args.output_dir, resume=args.resume)
            elif args.stage == 'readiness':
                res = run_readiness_stage(proto, args.output_dir)
            else:
                res = run_final_and_analyze_stage(_load_outer_dev_bundles(proto, args.cache, args.access_registry), proto, args.output_dir, resume=args.resume)

            checkpoint_boundary()
            finish_session('COMPLETED')

        print(json.dumps(dict(
            stage=args.stage,
            mode=proto['mode'],
            protocol_sha256=digest(proto),
            status=res.get('status', 'STAGE_COMPLETE'),
            output_dir=str(args.output_dir),
        ), indent=2))
        return 0
    except SessionBudgetReached:
        finish_session('PAUSED')
        return EXIT_ROLLOVER
    except OperatorPauseRequested:
        finish_session('PAUSED')
        return EXIT_PAUSE
    except GlobalBudgetStopRequested:
        finish_session('PAUSED')
        return EXIT_BUDGET


if __name__ == '__main__':
    raise SystemExit(main())

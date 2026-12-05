"""Shared source-freezing and environment-provenance helpers for research extension runners."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import zipfile

from extended.common import atomic_json

REQUIREMENTS_FILES = ('requirements.txt',)
DEFAULT_TRACKED_PACKAGES = (
    'numpy', 'scipy', 'scikit-learn', 'xgboost', 'optuna', 'pandas', 'joblib', 'threadpoolctl',
)


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_versions(distributions: tuple[str, ...] = DEFAULT_TRACKED_PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for dist in distributions:
        try:
            versions[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[dist] = None
    return versions


def collect_extension_source_files(root: Path, extra_scripts: list[str]) -> list[str]:
    package = root / 'phase_a_rsm_blocking'
    files = set(REQUIREMENTS_FILES)
    files.update(p.relative_to(root).as_posix() for p in (package / 'extended').rglob('*.py'))
    if (package / 'src').exists():
        files.update(p.relative_to(root).as_posix() for p in (package / 'src').rglob('*.py'))
    xai_path = root / 'phase_b_sequential_xai/xgb_doe_xai/xai.py'
    if xai_path.is_file():
        files.add(xai_path.relative_to(root).as_posix())
    files.update(extra_scripts)
    return sorted(files)


def build_source_manifest(root: Path, rel_paths: list[str]) -> dict[str, str]:
    manifest: dict[str, str] = {}
    for rel in rel_paths:
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f'Frozen source is missing: {rel}')
        manifest[rel] = sha_file(path)
    return manifest


def freeze_campaign_source(
    root: Path,
    output: Path,
    selected_protocol: dict,
    sources: dict[str, str],
    *,
    resume: bool,
    packages: dict[str, str | None],
    mismatch_message: str,
    empty_dir_message: str,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'source_freeze.json'
    current = dict(
        protocol=selected_protocol,
        sources=sources,
        environment=dict(
            python=sys.version,
            implementation=platform.python_implementation(),
            platform=platform.platform(),
            packages=packages,
        ),
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    if path.exists():
        saved = json.loads(path.read_text(encoding='utf-8'))
        if not resume or {k: saved[k] for k in ('protocol', 'sources', 'environment')} != {
            k: current[k] for k in ('protocol', 'sources', 'environment')
        }:
            raise ValueError(mismatch_message)
        archive = output / 'source_snapshot.zip'
        if not archive.is_file() or sha_file(archive) != saved.get('source_archive_sha256'):
            raise ValueError('Frozen source snapshot archive is missing or changed')
        return saved
    if any(p.name != '.lock' for p in output.iterdir()):
        raise ValueError(empty_dir_message)
    archive = output / 'source_snapshot.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in sources:
            zf.write(root / rel, arcname=rel)
    current['source_archive_sha256'] = sha_file(archive)
    atomic_json(path, current)
    return current

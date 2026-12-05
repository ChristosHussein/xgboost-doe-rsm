"""Restore the published observations without overwriting local experiments."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def _restore_bundle(root, archive_rel, manifest_rel):
    archive = root / archive_rel
    manifest = json.loads((root / manifest_rel).read_text(encoding='utf-8'))
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest['archive_sha256']:
        raise ValueError(f'Published evidence archive checksum differs: {archive_rel}')
    with zipfile.ZipFile(archive) as bundle:
        if set(bundle.namelist()) != set(manifest['files']):
            raise ValueError(f'Published evidence inventory differs: {archive_rel}')
        for name, expected in manifest['files'].items():
            target = (root / name).resolve()
            if not target.is_relative_to(root.resolve()):
                raise ValueError('Evidence member escapes the repository')
            data = bundle.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError('Evidence checksum differs: ' + name)
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                    raise ValueError('Existing observations differ; use a fresh clone: ' + name)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    return manifest


def restore(root=ROOT):
    phase_b = _restore_bundle(root, 'evidence/phase_b.zip', 'evidence/manifest.json')
    extension = _restore_bundle(root, 'evidence/research_extension.zip', 'evidence/research_extension_manifest.json')
    return {'files': {**phase_b['files'], **extension['files']}, 'bundles': {'phase_b': phase_b, 'research_extension': extension}}


if __name__ == '__main__':
    restored = restore()
    print(f"Published evidence verified: {len(restored['files'])} files")

# Published Experimental Results (Phases A–C)

All published experimental records are categorized by study phase and accompanied by SHA-256 checksum manifests.

| Phase | Directory | Scope | Format |
|---|---|---|---|
| **Phase A** | [`phase_a/`](phase_a/README.md) | California Housing blocked CCD, quadratic RSM, confirmation, and repeated multi-objective benchmarks | Raw CSV/JSON observations + `manifest.json` |
| **Phase B** | [`phase_b/`](phase_b/README.md) | IMDb sentiment static/sequential CCD vs. MO-TPE, ANOVA–SHAP diagnostics, calibration, and word study | Lossless `phase_b.zip` (109 files; `evaluations.jsonl` is 225.7 MB uncompressed) + directly readable `summary/` + `manifest.json` |
| **Phase C** | [`phase_c/`](phase_c/README.md) | Controlled analytical oracles, 2×2 GP stabilization ablation, 5,000-trial statistical calibration, archived post-hoc diagnostics, and sealed 4-dataset tabular campaign | 26 unpacked JSON files organized by component + `manifest.json` |

## Verifying Checksums

Every phase directory contains a `manifest.json` with SHA-256 digests so any file (or the lossless `phase_b.zip` archive and its members) can be verified independently:

```bash
python -c "
import hashlib, json, pathlib, zipfile
for phase in ('phase_a', 'phase_c'):
    d = pathlib.Path('results') / phase
    m = json.loads((d / 'manifest.json').read_text(encoding='utf-8'))
    for rel, h in m['files'].items():
        assert hashlib.sha256((d / rel).read_bytes()).hexdigest() == h, (phase, rel)
    print(f'{phase}: verified {len(m[\"files\"])} files')
d = pathlib.Path('results/phase_b')
m = json.loads((d / 'manifest.json').read_text(encoding='utf-8'))
assert hashlib.sha256((d / 'phase_b.zip').read_bytes()).hexdigest() == m['archive_sha256']
with zipfile.ZipFile(d / 'phase_b.zip') as zf:
    for member, h in m['archive_files'].items():
        assert hashlib.sha256(zf.read(member)).hexdigest() == h, member
for rel, h in m['summary_files'].items():
    assert hashlib.sha256((d / rel).read_bytes()).hexdigest() == h, rel
print(f'phase_b: verified archive ({len(m[\"archive_files\"])} files) + {len(m[\"summary_files\"])} summaries')
"
```

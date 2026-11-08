"""Check downloaded data and checkpoints against the measured experiment."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / 'results/input_manifest.json').read_text())
for name, expected in manifest['files'].items():
    path = root / name
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(2**20), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected['sha256']:
        raise ValueError(f'Checksum mismatch: {name}')
print(f"Verified {len(manifest['files'])} input files")

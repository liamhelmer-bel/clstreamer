#!/usr/bin/env python3
"""Download public benchmark inputs; preserve original labels, never synthesize targets."""
from pathlib import Path
from urllib.request import urlretrieve
import hashlib
import json

root = Path(__file__).resolve().parents[1]
(root / 'data').mkdir(exist_ok=True)
sources = {
    'bgl_2k.csv': 'https://raw.githubusercontent.com/logpai/loghub/master/BGL/BGL_2k.log_structured.csv',
    'clinc_full.json': 'https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json',
    'csic_attack.txt': 'https://raw.githubusercontent.com/msudol/Web-Application-Attack-Datasets/master/OriginalDataSets/csic_2010/anomalousTrafficTest.txt',
    'csic_normal.txt': 'https://raw.githubusercontent.com/msudol/Web-Application-Attack-Datasets/master/OriginalDataSets/csic_2010/normalTrafficTest.txt',
}
manifest_path = root / 'results/input_manifest.json'
expected = json.loads(manifest_path.read_text())['files'] if manifest_path.exists() else {}
for filename, url in sources.items():
    path = root / 'data' / filename
    if not path.exists():
        print('Downloading', filename, flush=True)
        urlretrieve(url, path)
    key = str(path.relative_to(root))
    if key in expected:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected[key]['sha256']:
            raise ValueError(f'{key}: checksum differs from the measured experiment inputs')
    print(filename, path.stat().st_size, flush=True)

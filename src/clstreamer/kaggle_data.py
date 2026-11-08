"""Audit the supplied archive and create deterministic chronological samples."""
import hashlib
import json
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ['benign', 'suspicious', 'malicious']
FIELDS = ['protocol', 'action', 'log_type', 'bytes_transferred', 'user_agent', 'request_path']
CATEGORIES = [c for c in FIELDS if c != 'bytes_transferred']
RUN = Path('results/kaggle-20261108')
DATA = Path('data/kaggle-20261108')


@lru_cache(maxsize=1000)
def reserved(path):
    return int(hashlib.sha256(path.encode()).hexdigest(), 16) % 5 == 0


def serialize(frame, view='full'):
    if view == 'path':
        return ('request_path=' + frame.request_path).tolist()
    return frame[FIELDS].astype(str).apply(
        lambda row: ' '.join(f'{key}={value}' for key, value in row.items()), axis=1).tolist()


def smallest(current, incoming, count):
    return pd.concat([current, incoming]).nsmallest(count, '_priority')


def sample_chunk(frame, pools):
    held = frame.request_path.map(reserved)
    early = frame.timestamp < '2024-09-01'
    validation = (frame.timestamp >= '2024-09-01') & (frame.timestamp < '2024-11-01')
    late = frame.timestamp >= '2024-11-01'
    for label in range(3):
        key = f'train{label}'
        pools[key] = smallest(pools[key], frame[early & ~held & (frame.label == label)], 1000)
    for name, mask, count in [('val', validation & ~held, 3400),
                              ('test', late & ~held, 6800), ('unseen', late & held, 3400)]:
        pools[name] = smallest(pools[name], frame[mask], count)


def prepare(archive='archive.zip'):
    RUN.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    pools = {key: pd.DataFrame() for key in ['train0', 'train1', 'train2', 'val', 'test', 'unseen']}
    counts, path_labels, missing, n = {}, Counter(), Counter(), 0
    with zipfile.ZipFile(archive) as z:
        member = 'cybersecurity_threat_detection_logs.csv'
        content_hash = hashlib.sha256()
        with z.open(member) as f:
            for chunk in iter(lambda: f.read(2**20), b''):
                content_hash.update(chunk)
        with z.open(member) as f:
            for frame in pd.read_csv(f, chunksize=100000):
                frame['row_id'] = np.arange(n, n + len(frame))
                n += len(frame)
                missing.update({c: int(frame[c].isna().sum()) for c in frame})
                for c in ['threat_label', *CATEGORIES]:
                    counts.setdefault(c, Counter()).update(frame[c])
                for key, value in frame.groupby(['request_path', 'threat_label']).size().items():
                    path_labels[key] += int(value)
                frame['label'] = frame.threat_label.map(dict(zip(LABELS, range(3))))
                if frame.label.isna().any():
                    raise ValueError('Unexpected label')
                frame['_priority'] = rng.random(len(frame))
                sample_chunk(frame, pools)
    parts = {'train': pd.concat([pools[f'train{k}'] for k in range(3)]),
             **{k: pools[k] for k in ['val', 'test', 'unseen']}}
    manifest, seen = {}, set()
    for name, frame in parts.items():
        frame = frame.sort_values('_priority').reset_index(drop=True)
        frame['text'] = serialize(frame)
        frame = frame.drop_duplicates('text')
        frame = frame[~frame.text.isin(seen)]
        frame = frame.groupby('label', sort=False).head(800) if name == 'train' else frame.head(
            6000 if name == 'test' else 3000)
        expected = 2400 if name == 'train' else (6000 if name == 'test' else 3000)
        if len(frame) != expected:
            raise ValueError(f'Insufficient unique rows: {name}')
        seen.update(frame.text)
        # IP identifiers are deliberately never retained in the experiment splits.
        frame = frame[['row_id', 'timestamp', 'label', 'text', *FIELDS]]
        parts[name] = frame
        file = DATA / f'{name}.jsonl'
        frame.to_json(file, orient='records', lines=True)
        manifest[name] = {'rows': len(frame), 'class_counts': frame.label.value_counts().sort_index().to_dict(),
                          'row_ids': frame.row_id.tolist(), 'timestamp_min': frame.timestamp.min(),
                          'timestamp_max': frame.timestamp.max(), 'unique_paths': frame.request_path.nunique(),
                          'sha256': hashlib.sha256(file.read_bytes()).hexdigest()}
    validate_parts(parts)
    audit = {'rows': n, 'missing': dict(missing), 'counts': {k: dict(v) for k, v in counts.items()},
             'archive_sha256': hashlib.file_digest(open(archive, 'rb'), 'sha256').hexdigest(),
             'csv_sha256': content_hash.hexdigest(), 'member': member,
             'member_bytes': z.getinfo(member).file_size,
             'path_labels': [{'path': p, 'label': l, 'count': v} for (p, l), v in sorted(path_labels.items())],
             'conflicting_paths': sum(sum((p, l) in path_labels for l in LABELS) > 1
                                      for p in counts['request_path']),
             'splits': manifest}
    (RUN / 'data_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps({k: {f: v for f, v in m.items() if f != 'row_ids'} for k, m in manifest.items()}, indent=2))


def validate_parts(parts):
    seen_ids, seen_texts = set(), set()
    for name, frame in parts.items():
        ids, texts = set(frame.row_id), set(frame.text)
        if seen_ids & ids or seen_texts & texts:
            raise ValueError(f'Overlapping rows or serialized inputs: {name}')
        seen_ids.update(ids)
        seen_texts.update(texts)
    known = set(parts['train'].request_path) | set(parts['val'].request_path)
    if known & set(parts['unseen'].request_path):
        raise ValueError('Unseen paths overlap training/validation')
    if parts['train'].timestamp.max() >= parts['val'].timestamp.min():
        raise ValueError('Training chronology violated')
    if parts['val'].timestamp.max() >= parts['test'].timestamp.min():
        raise ValueError('Test chronology violated')


def load_parts():
    return {k: pd.read_json(DATA / f'{k}.jsonl', lines=True, convert_dates=False)
            for k in ['train', 'val', 'test', 'unseen']}


if __name__ == '__main__':
    prepare()

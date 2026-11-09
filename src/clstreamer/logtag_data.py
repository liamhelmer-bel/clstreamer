"""Pinned real-log sample preparation; annotations are separate from model inputs."""
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

RUN = Path('results/logtag-20261108')
RAW = Path('data/logtag')
SOURCES = ['Apache', 'OpenSSH', 'Linux', 'HDFS', 'Zookeeper', 'Spark']
HELD_OUT = ['Apache', 'Zookeeper']
TAGS = ['authentication', 'network', 'storage', 'process', 'configuration',
        'resource', 'failure', 'success', 'start', 'stop']


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def download():
    """Use the already-recorded immutable upstream commit and verify every byte."""
    manifest = json.loads((RUN / 'downloads.json').read_text())
    RAW.mkdir(parents=True, exist_ok=True)
    for item in manifest['files']:
        path = Path(item['path'])
        if not path.exists():
            path.write_bytes(urllib.request.urlopen(item['url'], timeout=120).read())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], path


def load_all():
    annotations = pd.read_json(RUN / 'annotations.jsonl', lines=True)
    tables = []
    for source in SOURCES:
        frame = pd.read_csv(RAW / f'{source}_2k.log_structured.csv', keep_default_na=False)
        frame['source'] = source
        frame['row_id'] = source + ':' + frame.LineId.astype(str)
        frame['text'] = frame.Content.astype(str)
        frame['group'] = frame.EventTemplate.map(digest)
        tables.append(frame[['source', 'row_id', 'text', 'group', 'EventId', 'EventTemplate']])
    full = pd.concat(tables, ignore_index=True)
    frame = full.merge(annotations[['source', 'EventId', 'tags', 'template']],
                       on=['source', 'EventId'], validate='many_to_one')
    assert len(frame) == 12000
    assert (frame.EventTemplate == frame.template).all()
    return frame


def prepare():
    download()
    full = load_all()
    membership = {}
    for source in SOURCES:
        groups = sorted(full.loc[full.source == source, 'group'].unique())
        if source in HELD_OUT:
            membership.update({(source, g): 'source_test' for g in groups})
        else:
            # Hash order gives a deterministic template split, without looking at labels.
            a, b = int(.6 * len(groups)), int(.8 * len(groups))
            membership.update({(source, g): ('train' if i < a else 'val' if i < b else 'template_test')
                               for i, g in enumerate(groups)})
    full['split'] = [membership[s, g] for s, g in zip(full.source, full.group)]
    # Sample distinct messages per template, with no exact-content crossing a split.
    selected, seen = [], set()
    for split in ['train', 'val', 'template_test', 'source_test']:
        frame = full[full.split == split].sort_values('row_id')
        frame = frame.drop_duplicates('text')
        frame = frame[~frame.text.isin(seen)]
        frame = frame.groupby(['source', 'group'], sort=False).head(4 if split == 'train' else 8)
        selected.append(frame)
        seen.update(frame.text)
    data = pd.concat(selected, ignore_index=True)
    ids = data[['row_id', 'source', 'EventId', 'group', 'split']].copy()
    ids['text_sha256'] = data.text.map(digest)
    ids.to_csv(RUN / 'rows.csv', index=False)
    data.to_json(RAW / 'selected.jsonl', orient='records', lines=True)
    for left in ['train', 'val', 'template_test', 'source_test']:
        for right in ['train', 'val', 'template_test', 'source_test']:
            if left != right:
                assert not set(data[data.split == left].group) & set(data[data.split == right].group)
    audit = {'raw_rows': len(full), 'unique_messages': full.text.nunique(),
             'templates': full.groupby('source').group.nunique().to_dict(),
             'tag_order': TAGS, 'full_row_prevalence': {t: float(full.tags.map(lambda ts: t in ts).mean()) for t in TAGS},
             'splits': {s: {'rows': len(f), 'templates': f.group.nunique(),
                            'sources': sorted(f.source.unique()),
                            'tag_counts': dict(zip(TAGS, targets(f).sum(0).tolist()))}
                        for s, f in data.groupby('split')},
             'annotations_sha256': hashlib.sha256((RUN / 'annotations.jsonl').read_bytes()).hexdigest(),
             'rows_sha256': hashlib.sha256((RUN / 'rows.csv').read_bytes()).hexdigest(),
             'label_source': 'Coding assistant (LLM) authors template labels before fitting; no independent human reviewer. '
                             'Template labels propagated to rows; parameter-sensitive semantics may be missed.',
             'feature_policy': 'Content only. No source, component, level, timestamps, event IDs, or templates in model input.'}
    (RUN / 'audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


def load_parts(path=RAW / 'selected.jsonl'):
    frame = pd.read_json(path, lines=True)
    return {s: frame[frame.split == s].reset_index(drop=True)
            for s in ['train', 'val', 'template_test', 'source_test']}


def targets(frame):
    return np.array([[int(t in tags) for t in TAGS] for tags in frame.tags], dtype=np.int64)


if __name__ == '__main__':
    prepare()

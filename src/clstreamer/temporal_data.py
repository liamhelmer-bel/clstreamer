"""Audit full HDFS; sample complete entity traces using chronological boundaries."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from zipfile import ZipFile

import pandas as pd

RUN = Path('results/temporal-20261109')
RAW = Path('data/temporal')
BLOCK = re.compile(r'blk_-?\d+')
IP = re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def normalize(text):
    text = BLOCK.sub('<BLOCK>', text)
    text = IP.sub('<IP>', text)
    return re.sub(r'\b\d+\b', '<N>', text)


def lines():
    with ZipFile(RAW / 'HDFS_v1.zip') as archive:
        with archive.open('HDFS.log') as handle:
            for row_id, raw in enumerate(handle, 1):
                yield row_id, raw.decode('utf-8').rstrip('\n')


def audit():
    RUN.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    bounds, inversions, last, multi, missing = {}, 0, '', 0, 0
    for row, line in lines():
        timestamp = line[:6] + line[7:13]
        inversions += timestamp < last
        last = timestamp
        ids = set(BLOCK.findall(line))
        multi += len(ids) > 1
        missing += not ids
        for block in ids:
            if block not in bounds:
                bounds[block] = [timestamp, timestamp, 0]
            state = bounds[block]
            state[0], state[1], state[2] = min(state[0], timestamp), max(state[1], timestamp), state[2] + 1
        if row % 2000000 == 0:
            print('audited', row, 'rows', flush=True)
    frame = pd.DataFrame([(b, *s) for b, s in bounds.items()], columns=['entity', 'first', 'last', 'events'])
    with ZipFile(RAW / 'HDFS_v1.zip') as archive:
        labels = pd.read_csv(archive.open('preprocessed/anomaly_label.csv'))
    frame = frame.merge(labels, left_on='entity', right_on='BlockId', validate='one_to_one')
    frame['label'] = (frame.Label == 'Anomaly').astype(int)
    frame.to_csv(RAW / 'bounds.csv', index=False)
    result = {'raw_rows': row, 'entities': len(frame), 'positive_entities': int(frame.label.sum()),
              'prevalence': float(frame.label.mean()), 'timestamp_inversions_in_file': int(inversions),
              'multi_entity_rows': int(multi), 'rows_without_block': int(missing),
              'archive_sha256': sha(RAW / 'HDFS_v1.zip'), 'bounds_sha256': sha(RAW / 'bounds.csv'),
              'audit_wall_s': time.perf_counter() - start,
              'source': 'https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1',
              'target': 'Published block-trace normal/anomaly labels derived using handcrafted rules; not event-time incident onset.'}
    (RUN / 'audit.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


def select():
    frame = pd.read_csv(RAW / 'bounds.csv', dtype={'first': str, 'last': str})
    # Boundaries depend only on entity start timestamps, never labels.
    cuts = frame['first'].sort_values().iloc[[int(len(frame) * q) for q in [.6, .75, .9]]].tolist()
    selected, details = [], {}
    for split, low, high, budget in [('train', '', cuts[0], 1500), ('val', cuts[0], cuts[1], 700),
                                     ('test', cuts[1], cuts[2], 1400), ('reserve', cuts[2], '999999999999', 600)]:
        pool = frame[(frame['first'] >= low) & (frame['last'] < high)].copy()
        pool['rank'] = pool.entity.map(lambda x: hashlib.sha256(('temporal42:' + x).encode()).hexdigest())
        chosen = pool.sort_values('rank').head(budget).copy()
        chosen['split'] = split
        selected.append(chosen)
        details[split] = {'eligible': len(pool), 'selected': len(chosen), 'positives': int(chosen.label.sum()),
                          'start': low, 'end_exclusive': high, 'prevalence': float(chosen.label.mean())}
    chosen = pd.concat(selected, ignore_index=True)
    chosen.to_csv(RUN / 'entities.csv', index=False)
    target = set(chosen.entity)
    events = []
    for row, line in lines():
        ids = set(BLOCK.findall(line)) & target
        if not ids:
            continue
        parts = line.split(' ', 5)
        stamp = datetime.strptime(parts[0] + parts[1], '%y%m%d%H%M%S').replace(tzinfo=timezone.utc).timestamp()
        content = parts[5]
        hosts = sorted(set(IP.findall(content)))
        events.append({'row_id': row, 'timestamp': stamp, 'text': normalize(content),
                       'blocks': sorted(ids), 'hosts': hosts})
    events.sort(key=lambda r: (r['timestamp'], r['row_id']))
    with (RAW / 'events.jsonl').open('w') as handle:
        for event in events:
            handle.write(json.dumps(event) + '\n')
    result = {'splits': details, 'cuts': cuts, 'sampled_events': len(events),
              'entities_sha256': sha(RUN / 'entities.csv'), 'events_sha256': sha(RAW / 'events.jsonl'),
              'scope': 'Complete sampled block traces from full raw archive; host/global histories see sampled traces only. Crossing-boundary entities purged. Natural prevalence, deterministic label-independent hash budgets.'}
    (RUN / 'split_audit.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['audit', 'select'])
    args = parser.parse_args()
    audit() if args.stage == 'audit' else select()

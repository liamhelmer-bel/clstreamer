"""Causal entity snapshots; label joins occur only after replay."""
from collections import Counter, deque
import hashlib
import json
import time

import numpy as np
import pandas as pd

from .temporal import EntityState, Event, evidence
from .temporal_data import RAW, RUN, sha


def event_token(text):
    return 'e' + hashlib.sha256(text.encode()).hexdigest()[:16]


def serialize(events, current, mode='history'):
    past = list(events)
    if mode == 'shuffle':
        rng = np.random.default_rng(current.row_id)
        rng.shuffle(past)
    rows = []
    for event in past:
        rows.append(f'[{int(event.timestamp - current.timestamp)}s] {event.text}')
    rows.append('[now] ' + current.text)
    return '\n'.join(rows)


def build():
    entities = pd.read_csv(RUN / 'entities.csv').set_index('entity')
    totals = entities.events.to_dict()
    state = EntityState()
    global_past = deque(maxlen=64)
    counts, snapshots = {}, []
    start = time.perf_counter()
    raw_events = []
    with (RAW / 'events.jsonl').open() as handle:
        for line in handle:
            raw = json.loads(line)
            raw_events.append(raw)
            # IDs route state but are excluded from model inputs.
            keys = tuple([('block', b) for b in raw['blocks']] + [('host', h.split(':')[0]) for h in raw['hosts']])
            current = Event(raw['row_id'], raw['timestamp'], raw['text'], keys)
            prior = state.observe(current)
            for block in raw['blocks']:
                token = event_token(current.text)
                counter = counts.setdefault(block, Counter())
                repeated = counter[token]
                counter[token] += 1
                seen = sum(counter.values())
                stages = []
                if seen == 10:
                    stages.append('prefix10')
                if seen == totals[block]:
                    stages.append('complete')
                if not stages:
                    continue
                history = evidence({('block', block): prior['block', block]}, 'block', 12)
                wrong = [event for event in global_past if ('block', block) not in event.keys][-12:]
                age, gap = prior['block', block]['age'], prior['block', block]['gap']
                common = {'entity': block, 'row_id': current.row_id, 'timestamp': current.timestamp,
                          'seen': seen, 'age': age, 'gap': gap, 'repeat_current': repeated,
                          'unique_events': len(counter), 'line': current.text,
                          'history': serialize(history, current), 'shuffle': serialize(history, current, 'shuffle'),
                          'wrong': serialize(wrong, current),
                          'sequence': ' '.join(event_token(e.text) for e in history + [current]),
                          'bag': ' '.join(t for t, n in sorted(counter.items()) for _ in range(n)),
                          'evidence_ids': [e.row_id for e in history] + [current.row_id],
                          'wrong_ids': [e.row_id for e in wrong] + [current.row_id]}
                for stage in stages:
                    snapshots.append(dict(common, stage=stage))
            global_past.append(current)
    elapsed = time.perf_counter() - start
    frame = pd.DataFrame(snapshots)
    frame = frame.merge(entities[['label', 'split']], left_on='entity', right_index=True, validate='many_to_one')
    frame.to_json(RAW / 'snapshots.jsonl', orient='records', lines=True)
    # Row provenance stays in Git; large normalized text/activation data stays outside it.
    manifest = frame[['entity', 'split', 'stage', 'label', 'row_id', 'timestamp', 'seen', 'evidence_ids', 'wrong_ids']]
    manifest.to_json(RUN / 'snapshots.jsonl', orient='records', lines=True)
    result = {'snapshots': len(frame), 'events': len(raw_events), 'wall_s': elapsed,
              'state_contexts_end': len(state.contexts), 'state_evictions': state.evictions,
              'snapshots_sha256': sha(RAW / 'snapshots.jsonl'), 'manifest_sha256': sha(RUN / 'snapshots.jsonl'),
              'invocations_per_event': len(frame) / len(raw_events),
              'stages': frame.groupby(['split', 'stage']).label.agg(['count', 'sum', 'mean']).reset_index().to_dict('records'),
              'scope': 'Snapshot construction including Python JSON parsing and bounded routing; not model inference. Prefix10 exists only for traces with >=10 events; complete closes at known trace end (retrospective). Reserve text saved but not fitted or scored.'}
    (RUN / 'snapshot_audit.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    build()

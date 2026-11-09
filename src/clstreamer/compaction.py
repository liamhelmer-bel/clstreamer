"""Deterministic, self-contained event compaction with external provenance.

PII protection is deliberately deferred: metadata can contain raw identifiers.
Neither aliasing nor the rule fingerprint below is a privacy mechanism.
"""
from collections import Counter
import hashlib
import json
import math

from .temporal import Event
from .temporal_snapshots import serialize

SCHEMA = 'clstreamer.compaction.v1'
MODES = ('plain', 'repeat', 'phrase')


def codebook_digest(patterns):
    return hashlib.sha256(json.dumps(patterns, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def learn_phrases(windows, minimum=5, limit=32):
    """Mine exact event 2/3-grams from supplied training windows, without labels."""
    counts = Counter()
    for window in windows:
        texts = [event.text for event in window]
        for size in (2, 3):
            counts.update(tuple(texts[i:i+size]) for i in range(len(texts)-size+1))
    eligible = [p for p, count in counts.items() if count >= minimum]
    ranked = sorted(eligible, key=lambda p: (-counts[p]*sum(map(len, p)), p))
    return [list(p) for p in ranked[:limit]]


def _segments(texts, patterns):
    ordered = sorted(enumerate(patterns), key=lambda p: (-len(p[1]), p[0]))
    result, at = [], 0
    while at < len(texts):
        match = next(((i, p) for i, p in ordered if texts[at:at+len(p)] == list(p)), None)
        size = len(match[1]) if match else 1
        result.append({'texts': texts[at:at+size], 'pattern': match[0] if match else None})
        at += size
    # A one-use phrase definition adds indirection without reuse.
    counts = Counter(s['pattern'] for s in result if s['pattern'] is not None)
    expanded = []
    for segment in result:
        if segment['pattern'] is not None and counts[segment['pattern']] == 1:
            expanded.extend({'texts': [t], 'pattern': None} for t in segment['texts'])
        else:
            expanded.append(segment)
    grouped = []
    for segment in expanded:
        if grouped and grouped[-1]['texts'] == segment['texts']:
            grouped[-1]['repeat'] += 1
        else:
            grouped.append(dict(segment, repeat=1))
    return grouped


def _compact_text(texts, offsets, segments):
    counts = Counter(texts)
    aliases = {t: f'E{i+1}' for i, t in enumerate(dict.fromkeys(t for t in texts if counts[t] > 1))}
    term = lambda t: aliases.get(t, json.dumps(t, ensure_ascii=False))
    definitions = [f'{name}: {json.dumps(text, ensure_ascii=False)}' for text, name in aliases.items()]
    phrases = {}
    for segment in segments:
        if segment['pattern'] is not None:
            name = f'P{segment["pattern"]+1}'
            phrases[name] = ' > '.join(term(t) for t in segment['texts'])
    definitions.extend(f'{name}: {body}' for name, body in phrases.items())
    rows, at = [], 0
    for segment in segments:
        size = len(segment['texts'])*segment['repeat']
        times = ','.join(format(t, '.17g') for t in offsets[at:at+size])
        body = f'P{segment["pattern"]+1}' if segment['pattern'] is not None else term(segment['texts'][0])
        suffix = f' x{segment["repeat"]}' if segment['repeat'] > 1 else ''
        rows.append(f'[{times}s] {body}{suffix}')
        at += size
    return '\n'.join(definitions+['sequence (last event is current):']+rows)


def compact_events(events, mode='repeat', patterns=(), context=None):
    """Keep exact normalized messages/times/keys; only ``text`` enters the model."""
    if mode not in MODES:
        raise ValueError(f'Unknown compaction mode: {mode}')
    events = list(events)
    if not events or len({e.row_id for e in events}) != len(events):
        raise ValueError('A nonempty context requires unique source row IDs')
    times = [e.timestamp for e in events]
    if not all(math.isfinite(t) for t in times) or times != sorted(times):
        raise ValueError('Finite, chronological timestamps required')
    if any(len(p) not in (2, 3) or not all(isinstance(t, str) for t in p) for p in patterns):
        raise ValueError('Codebook entries must contain two or three event texts')
    texts = [e.text for e in events]
    offsets = [t-times[-1] for t in times]
    segments = _segments(texts, patterns if mode == 'phrase' else ())
    plain = serialize(events[:-1], events[-1])
    candidate = plain if mode == 'plain' else _compact_text(texts, offsets, segments)
    fallback = mode != 'plain' and len(candidate) >= len(plain)
    dictionary = list(dict.fromkeys(texts))
    indices = {text: i for i, text in enumerate(dictionary)}
    program = [{'events': [indices[t] for t in s['texts']], 'repeat': s['repeat']} for s in segments]
    rule = {'schema': SCHEMA, 'mode': mode, 'codebook': codebook_digest(patterns if mode == 'phrase' else ())}
    return {'schema': SCHEMA, 'rule': rule, 'text': plain if fallback else candidate,
            'fallback': fallback, 'dictionary': dictionary, 'program': program,
            'metadata': {'base_timestamp': times[-1], 'context': context,
                         'rows': [{'row_id': e.row_id, 'timestamp': e.timestamp,
                                   'offset_seconds': offset, 'keys': e.keys}
                                  for e, offset in zip(events, offsets)]}}


def expand_packet(packet):
    """Recover normalized events and provenance from a compiled packet."""
    if packet['schema'] != SCHEMA:
        raise ValueError('Unsupported representation schema')
    dictionary = packet['dictionary']
    texts = [dictionary[i] for segment in packet['program']
             for _ in range(segment['repeat']) for i in segment['events']]
    rows = packet['metadata']['rows']
    if len(texts) != len(rows):
        raise ValueError('Program and provenance length disagree')
    return [Event(row['row_id'], row['timestamp'], text, tuple(map(tuple, row['keys'])))
            for text, row in zip(texts, rows)]


def model_packet(events, mode, patterns, tokenizer, max_tokens=384, context=None):
    """Never leave compact-code definitions outside the model's token budget."""
    events = list(events)
    packet = compact_events(events, mode, patterns, context)
    packet['token_fallback'] = False
    if mode != 'plain' and not packet['fallback']:
        size = len(tokenizer(packet['text'], truncation=False)['input_ids'])
        if size > max_tokens:
            packet['text'] = serialize(events[:-1], events[-1])
            packet['token_fallback'] = True
    return packet

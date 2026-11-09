"""JSONL demo: shared detector weights, separate bounded histories per entity key."""
import argparse
import json
import sys

import joblib

from .temporal import EntityState, Event, replay
from .temporal_data import normalize
from .temporal_snapshots import event_token, serialize


def parse_event(row):
    keys = []
    for namespace, values in row['keys'].items():
        for value in values if isinstance(values, list) else [values]:
            keys.append((str(namespace), str(value)))
    return Event(int(row['row_id']), float(row['timestamp']), normalize(row['text']), tuple(keys))


def context_input(history, current, key, field, compile_context):
    if compile_context:
        packet = compile_context(history+[current], key)
        return history, packet['text'], packet
    if field == 'sequence':
        return history, ' '.join(event_token(e.text) for e in history+[current]), None
    if field == 'line':
        return [], current.text, None
    return history, serialize(history, current), None


def decisions(events, state, predict, threshold, field='sequence', namespace=None, compile_context=None):
    for current in events:
        prior = state.observe(current)
        for key, context in prior.items():
            if namespace and key[0] != namespace:
                continue
            history, text, packet = context_input(context['events'][-12:], current, key, field, compile_context)
            probability = float(predict([text])[0])
            result = {'row_id': current.row_id, 'timestamp': current.timestamp, 'context': key,
                      'seen': context['seen']+1, 'gap_seconds': context['gap'],
                      'evidence_ids': [e.row_id for e in history]+[current.row_id],
                      'probability': probability, 'anomaly': probability >= threshold}
            if packet is not None:
                result['representation'] = packet
            yield result


def compaction_config(spec, args, parser):
    """Validate representation/version before allocating a model."""
    field = spec['field'] or ''
    mode = field.split('_', 1)[1] if field.startswith(('decoder_', 'minilm_')) else None
    if field not in {'history', 'line', 'sequence'} and mode not in {'plain', 'repeat', 'phrase'}:
        parser.error('Streaming demo supports sequence, history or line heads')
    if not mode:
        return None, []
    if spec['transform'] is not None:
        parser.error('Compaction stream demo requires a frozen neural head')
    if mode != 'phrase':
        return mode, []
    if not args.codebook:
        parser.error('Phrase heads require --codebook')
    from .compaction import codebook_digest
    with open(args.codebook) as handle:
        book = json.load(handle)
    if codebook_digest(book['patterns']) != book['sha256']:
        parser.error('Codebook content fingerprint mismatch')
    if spec.get('codebook_sha256') != book['sha256']:
        parser.error('Codebook does not match the fitted head')
    return mode, book['patterns']


def stream_predictor(spec, args, parser):
    if spec['transform'] is not None:
        return lambda texts: spec['head'].predict_proba(spec['transform'].transform(texts))[:, 1], None
    from .features import TransformerFeatures
    args.model = args.model or ('models/minilm-l6' if spec.get('model_family') == 'minilm' else 'models/smollm2-135m')
    args.pooling = args.pooling or spec.get('pooling', 'mean')
    if 'depth' in spec:
        args.depth = spec['depth'] if args.depth is None else args.depth
        if args.depth != spec['depth'] or args.pooling != spec['pooling']:
            parser.error('Depth/pooling must match the fitted compaction head')
    if 'smollm' in args.model.lower() and args.depth is None:
        parser.error('A decoder head requires its registered --depth and --pooling')
    encoder = TransformerFeatures(args.model, 'decoder' if args.depth else 'encoder', args.device, 4, 384)
    encoder.tokenizer.truncation_side = 'left'
    if args.depth:
        encoder.truncate(args.depth)
        encoder.all_layers = []
    return lambda texts: spec['head'].predict_proba(encoder.single(texts, args.depth or 0, args.pooling))[:, 1], encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--model')
    parser.add_argument('--depth', type=int)
    parser.add_argument('--pooling', choices=['last', 'mean'])
    parser.add_argument('--namespace')
    parser.add_argument('--lateness', type=float, default=0)
    parser.add_argument('--max-contexts', type=int, default=20000)
    parser.add_argument('--ttl', type=float, default=172800)
    parser.add_argument('--codebook', help='Versioned phrase codebook JSON for compaction heads')
    args = parser.parse_args()
    spec = joblib.load(args.artifact)
    mode, patterns = compaction_config(spec, args, parser)
    predict, encoder = stream_predictor(spec, args, parser)
    compile_context = None
    if mode:
        from .compaction import model_packet
        compile_context = lambda events, key: model_packet(events, mode, patterns, encoder.tokenizer, 384, key)
    events = (parse_event(json.loads(line)) for line in sys.stdin if line.strip())
    state = EntityState(max_contexts=args.max_contexts, ttl=args.ttl)
    for result in decisions(replay(events, args.lateness), state, predict, spec['threshold'], spec['field'], args.namespace, compile_context):
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()

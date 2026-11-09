"""JSONL demo: shared detector weights, separate bounded histories per entity key."""
import argparse
import json
import sys

import joblib

from .temporal import EntityState, Event, replay
from .temporal_data import normalize
from .temporal_snapshots import event_token, serialize


def parse_event(row):
    keys=[]
    for namespace, values in row['keys'].items():
        for value in values if isinstance(values,list) else [values]:
            keys.append((str(namespace),str(value)))
    return Event(int(row['row_id']),float(row['timestamp']),normalize(row['text']),tuple(keys))


def decisions(events, state, predict, threshold, field='sequence', namespace=None):
    for current in events:
        prior=state.observe(current)
        for key, context in prior.items():
            if namespace and key[0]!=namespace:
                continue
            history=context['events'][-12:]
            if field=='sequence':
                text=' '.join(event_token(e.text) for e in history+[current])
            elif field=='line':
                history=[]
                text=current.text
            else:
                text=serialize(history,current)
            probability=float(predict([text])[0])
            yield {'row_id':current.row_id,'timestamp':current.timestamp,'context':key,
                   'seen':context['seen']+1,'gap_seconds':context['gap'],
                   'evidence_ids':[e.row_id for e in history]+[current.row_id],
                   'probability':probability,'anomaly':probability>=threshold}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact',required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--model',default='models/smollm2-135m')
    parser.add_argument('--depth',type=int)
    parser.add_argument('--pooling',choices=['last','mean'],default='mean')
    parser.add_argument('--namespace')
    parser.add_argument('--lateness',type=float,default=0)
    parser.add_argument('--max-contexts',type=int,default=20000)
    parser.add_argument('--ttl',type=float,default=172800)
    args=parser.parse_args()
    spec=joblib.load(args.artifact)
    field=spec['field']
    if field not in {'history','line','sequence'}:
        parser.error('Streaming demo supports sequence, history or line heads')
    if spec['transform'] is not None:
        predict=lambda texts:spec['head'].predict_proba(spec['transform'].transform(texts))[:,1]
    else:
        from .features import TransformerFeatures
        if 'smollm' in args.model.lower() and args.depth is None:
            parser.error('A decoder head requires its registered --depth and --pooling')
        kind='decoder' if args.depth else 'encoder'
        encoder=TransformerFeatures(args.model,kind,args.device,4,384)
        encoder.tokenizer.truncation_side='left'
        if args.depth:
            encoder.truncate(args.depth)
            encoder.all_layers=[]
        predict=lambda texts:spec['head'].predict_proba(encoder.single(texts,args.depth or 0,args.pooling))[:,1]
    events=(parse_event(json.loads(line)) for line in sys.stdin if line.strip())
    state=EntityState(max_contexts=args.max_contexts,ttl=args.ttl)
    for result in decisions(replay(events,args.lateness),state,predict,spec['threshold'],field,args.namespace):
        print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()

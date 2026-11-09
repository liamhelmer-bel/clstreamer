"""Fresh-process warm service measurements; state/replay measured separately."""
import gc
import json
import pickle
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import psutil

from .evaluation import environment, runtime
from .temporal import EntityState, Event, evidence
from .temporal_benchmark import COUNTERS, load_rows, markov_scores
from .temporal_data import RAW, RUN
from .temporal_snapshots import event_token, serialize


def service(method, device):
    rows = load_rows()
    records = rows[rows.split.eq('test') & rows.stage.eq('complete')].head(128).to_dict('records')
    spec = joblib.load(RUN/'artifacts'/f'{method}.joblib') if method != 'gru' else None
    sync, size = lambda: None, 0
    if method.startswith(('decoder','minilm','refine_decoder')):
        from .features import TransformerFeatures
        decoder = 'decoder' in method
        if decoder:
            if method in ['decoder_line','decoder_shuffle','decoder_wrong','refine_decoder_counters']:
                selected = json.loads((RUN/'decoder_selection.json').read_text())['selected']
                depth, pooling = selected['depth'], selected['pooling']
            else:
                depth, pooling = int(method.split('_d')[1].split('_')[0]), method.split('_')[-1]
        else:
            depth, pooling = 0, 'mean'
        encoder = TransformerFeatures('models/smollm2-135m' if decoder else 'models/minilm-l6',
                                      'decoder' if decoder else 'encoder', device, 4, 384)
        encoder.tokenizer.truncation_side = 'left'
        if decoder:
            encoder.truncate(depth)
            encoder.all_layers = []
            gc.collect()
        sync = encoder.sync
        size = encoder.parameter_bytes()
        def predict(items):
            field = 'history' if method == 'refine_decoder_counters' else spec['field']
            features = encoder.single([r[field] for r in items], depth, pooling, batch_size=16)
            if method == 'refine_decoder_counters':
                from scipy.sparse import csr_matrix, hstack
                counters = np.log1p(np.array([[r[c] for c in COUNTERS] for r in items]))
                features = hstack([csr_matrix(features),csr_matrix(spec['transform']['scaler'].transform(counters))]).tocsr()
            return spec['head'].predict_proba(features)[:,1]
    elif method == 'gru':
        import torch
        from .temporal_gru import EventGRU, probabilities
        torch.set_num_threads(4)
        epoch = json.loads((RUN/'measurements/gru.json').read_text())['config']['epoch']
        checkpoint = torch.load(RUN/'artifacts'/f'gru_epoch{epoch}.pt', map_location='cpu',weights_only=True)
        model = EventGRU(len(checkpoint['vocabulary'])+2)
        model.load_state_dict(checkpoint['state'])
        model.eval()
        size = sum(p.numel()*p.element_size() for p in model.parameters())
        predict = lambda items: probabilities(model,[r['sequence'] for r in items],checkpoint['vocabulary'])
    elif method == 'refine_cheap_hybrid':
        from scipy.sparse import csr_matrix, hstack
        def predict(items):
            transform = spec['transform']
            parts = [vector.transform([r[field] for r in items]) for field,vector in transform['vectors'].items()]
            counters = np.log1p(np.array([[r[c] for c in COUNTERS] for r in items]))
            parts.append(csr_matrix(transform['scaler'].transform(counters)))
            return spec['head'].predict_proba(hstack(parts).tocsr())[:,1]
    elif spec['kind'] == 'counters':
        predict = lambda items: spec['head'].predict_proba(np.array([[r[c] for c in COUNTERS] for r in items]))[:,1]
    elif spec['kind'] == 'markov':
        from scipy.special import expit
        predict = lambda items: expit(markov_scores([r['sequence'] for r in items], spec['transitions'], spec['totals'], spec['vocabulary']))
    else:
        predict = lambda items: spec['head'].predict_proba(spec['transform'].transform([r[spec['field']] for r in items]))[:,1]
    p = predict(records)
    expected = pd.read_csv(RUN/'predictions'/f'{method}.csv')
    expected = expected[expected.split.eq('test') & expected.stage.eq('complete')].head(128).probability.to_numpy()
    discrepancy = float(np.max(np.abs(p-expected)))
    threshold = json.loads((RUN/'measurements'/f'{method}.json').read_text())['threshold']
    if discrepancy > .02:
        raise ValueError(f'Live and harvested probabilities disagree: {discrepancy}')
    result = runtime(predict, records, sync, repeats=3, batch_size=16)
    result.update(method=method,device=device,environment=environment(4,device),model_bytes=size,
                  serialized_head_bytes=len(pickle.dumps(spec)),live_max_probability_error=discrepancy,
                  live_decision_agreement_fraction=float(np.mean((p>=threshold)==(expected>=threshold))),
                  scope='Warm service from prepared snapshot dict, includes field selection/vectorization or tokenization/pooling/head. Excludes stream parsing/state/serialization, checkpoint loading, training and arrival queuing.')
    (RUN/'profiles').mkdir(exist_ok=True)
    (RUN/'profiles'/f'{method}_{device}.json').write_text(json.dumps(result,indent=2))
    print(method, device, result['records_per_second'], flush=True)


def state_profile():
    raw = (RAW/'events.jsonl').read_text().splitlines()
    ends = pd.read_csv(RUN/'entities.csv').set_index('entity').events.to_dict()
    process = psutil.Process()
    trials = []
    for _ in range(3):
        gc.collect()
        wall, cpu = time.perf_counter(), time.process_time()
        state, counts, decisions, peak_rss = EntityState(), {}, 0, process.memory_info().rss
        for i, line in enumerate(raw):
            row = json.loads(line)
            keys = tuple([('block',b) for b in row['blocks']] + [('host',h.split(':')[0]) for h in row['hosts']])
            current = Event(row['row_id'], row['timestamp'], row['text'], keys)
            prior = state.observe(current)
            for block in row['blocks']:
                count = counts.setdefault(block,Counter())
                count[event_token(current.text)] += 1
                seen = sum(count.values())
                if seen == 10 or seen == ends[block]:
                    history = evidence({('block',block):prior['block',block]},'block',12)
                    serialize(history,current)
                    decisions += int(seen == 10)+int(seen == ends[block])
            if i % 256 == 0:
                peak_rss = max(peak_rss,process.memory_info().rss)
        trials.append({'wall_s':time.perf_counter()-wall,'cpu_s':time.process_time()-cpu,
                       'events':len(raw),'decisions':decisions,'peak_rss_mib':peak_rss/2**20,
                       'state_serialized_bytes':len(pickle.dumps((state,counts))),
                       'contexts_end':len(state.contexts),'evictions':state.evictions})
    (RUN/'state_performance.json').write_text(json.dumps({'trials':trials,
        'scope':'In-memory raw JSON parsing, IP/block routing, bounded histories, counts and history serialization. Dataset collector retains all sampled per-block counts. Model inference and disk read excluded; sampled-block host histories. Decisions use oracle completed-trace boundaries.'},indent=2))
    print(json.dumps(trials),flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('method')
    parser.add_argument('--device',default='cpu')
    args = parser.parse_args()
    if args.method == 'state':
        state_profile()
    else:
        service(args.method,args.device)

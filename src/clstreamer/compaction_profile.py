"""Fresh-process profiles including compaction, provenance JSON and inference."""
import gc
import json
import pickle
import hashlib

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from .compaction import compact_events, model_packet
from .compaction_study import RUN, study_frame, window_events
from .evaluation import environment, runtime
from .temporal_benchmark import COUNTERS, markov_scores
from .temporal_snapshots import event_token


def profile_service(name, device='cpu'):
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(4)
    frame = study_frame()
    records = frame[frame.split.eq('confirm') & frame.stage.eq('complete')].head(128).to_dict('records')
    del frame
    gc.collect()
    patterns = json.loads((RUN/'codebook.json').read_text())['patterns']
    codec_only = name.startswith('codec_')
    sources = json.loads((RUN/'feature_sources.json').read_text())
    source = sources.get(name)
    spec = None if codec_only else joblib.load(RUN/'artifacts'/f'{name}.joblib')
    field = name.removeprefix('codec_') if codec_only else spec.get('field', 'counters')
    compact = field.startswith(('decoder_', 'minilm_'))
    mode = field.split('_', 1)[1] if compact else 'plain'
    family = 'minilm' if field.startswith('minilm_') else 'decoder'
    path = 'models/minilm-l6' if family == 'minilm' else 'models/smollm2-135m'
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True) if compact else None
    sync, weights = lambda: None, 0
    if source:
        from .features import TransformerFeatures
        encoder = TransformerFeatures(path, 'encoder' if family == 'minilm' else 'decoder', device, 4, 384)
        encoder.tokenizer.truncation_side = 'left'
        if family == 'decoder':
            encoder.truncate(source['depth'])
            encoder.all_layers = []
            gc.collect()
        tokenizer, sync, weights = encoder.tokenizer, encoder.sync, encoder.parameter_bytes()

    def prepare(items):
        texts = []
        for record in items:
            events = window_events(record['events'])
            if compact:
                packet = model_packet(events, mode, patterns, tokenizer, context=('block', record['entity']))
                text = packet['text']
            else:
                packet = compact_events(events[-1:] if field == 'line' else events, 'plain', context=('block', record['entity']))
                if field == 'sequence':
                    text = ' '.join(event_token(e.text) for e in events)
                else:
                    text = record.get(field, '')
            # Trigger provenance serialization is part of service cost, for every method.
            json.dumps(packet)
            texts.append(text)
        return texts

    def predict(items):
        texts = prepare(items)
        if codec_only:
            return np.array([len(t) for t in texts])
        if source:
            x = encoder.single(texts, source['depth'], source['pooling'], batch_size=16)
            return spec['head'].predict_proba(x)[:, 1]
        if spec['kind'] == 'counters':
            return spec['head'].predict_proba(np.array([[r[c] for c in COUNTERS] for r in items]))[:, 1]
        if spec['kind'] == 'markov':
            return expit(markov_scores([r['sequence'] for r in items], spec['transitions'], spec['totals'], spec['vocabulary']))
        return spec['head'].predict_proba(spec['transform'].transform(texts))[:, 1]

    live = predict(records)
    check = {}
    if tokenizer is not None:
        lengths = [len(ids) for ids in tokenizer(prepare(records), truncation=False)['input_ids']]
        effective = [min(n, 384) for n in lengths]
        padded = [max(effective[i:i+16]) for i in range(0, len(effective), 16)]
        check['profile_tokens'] = {'full_mean': float(np.mean(lengths)),
                                   'effective_mean': float(np.mean(effective)),
                                   'batch16_padded_mean': float(np.mean(padded))}
    if not codec_only:
        expected = pd.read_csv(RUN/'predictions'/f'{name}.csv')
        expected = expected[expected.split.eq('confirm') & expected.stage.eq('complete')].head(128).probability.to_numpy()
        threshold = spec['threshold']
        discrepancy = float(np.max(np.abs(live-expected)))
        agreement = float(np.mean((live >= threshold) == (expected >= threshold)))
        assert discrepancy < .002 and agreement == 1, (name, discrepancy, agreement)
        check.update(live_max_probability_error=discrepancy, live_decision_agreement_fraction=agreement)
    result = runtime(predict, records, sync, repeats=3, batch_size=16)
    result.update(method=name, device=device, environment=environment(4, device), model_bytes=weights,
                  workload_sha256=hashlib.sha256(json.dumps([(r['entity'], r['row_id'], r['stage']) for r in records]).encode()).hexdigest(),
                  workload_manifest='snapshots.jsonl: first128 confirm/complete rows in manifest order',
                  serialized_head_bytes=len(pickle.dumps(spec)), **check,
                  codebook_bytes=(RUN/'codebook.json').stat().st_size,
                  scope='Prepared normalized event windows to packet construction and JSON serialization, token-budget preflight, vectorization/tokenization/pooling/head. Fixed128 confirmation complete windows, batch16,FP32,4threads. Excludes log parsing, entity replay, full-prefix counter accumulation, loading, training, queues and output transport. Full-prefix count fields precomputed. CPU time is not energy.')
    (RUN/'profiles').mkdir(exist_ok=True)
    (RUN/'profiles'/f'{name}_{device}.json').write_text(json.dumps(result, indent=2))
    print(name, device, result['records_per_second'], flush=True)


def profile_manifest():
    selection = json.loads((RUN/'decoder_selection.json').read_text())
    names = ['word_line', 'char_line', 'event_counts', 'event_sequence', 'counters']
    names += [f'word_{mode}' for mode in selection]
    names += [f'minilm_{mode}_d0_mean' for mode in selection]
    names += [f'decoder_{mode}_d6_last' for mode in selection]
    names += [f'decoder_{mode}_d6_mean' for mode in selection]
    names += [choice['selected']['name'] for choice in selection.values()]
    names += ['decoder_plain_d30_last']
    names += [f'codec_decoder_{mode}' for mode in selection]
    profiles = [{'method': name, 'device': 'cpu'} for name in dict.fromkeys(names)]
    profiles += [{'method': choice['selected']['name'], 'device': 'cuda'} for choice in selection.values()]
    (RUN/'profile_manifest.json').write_text(json.dumps(profiles, indent=2))
    for p in profiles:
        print(p['method'], p['device'])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('method')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.method == 'manifest':
        profile_manifest()
    else:
        profile_service(args.method, args.device)

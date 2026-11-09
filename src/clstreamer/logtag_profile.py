"""Fresh-process end-to-end serving profiles and cold online-cache replay."""
import argparse
import gc
import json
import pickle
import re
import time

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from .evaluation import environment, runtime
from .features import TransformerFeatures
from .logtag_benchmark import probabilities, rule_prob
from .logtag_data import RUN, load_all, load_parts
from .logtag_refine import prototype_prob


def cache_key(text, mode):
    if mode == 'exact':
        return text
    if mode != 'numeric':
        raise ValueError(mode)
    text = re.sub(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', '<IP>', text)
    text = re.sub(r'\b0x[0-9a-fA-F]+\b', '<HEX>', text)
    return re.sub(r'\d+', '<N>', text)


class CachedPredictor:
    """Cache first prediction per key; preserve input order and batch unseen keys."""
    def __init__(self, predict, mode):
        self.predict = predict
        self.mode = mode
        self.cache = {}
        self.misses = 0

    def __call__(self, texts):
        keys = [cache_key(str(t), self.mode) for t in texts]
        unseen = {}
        for key, text in zip(keys, texts):
            if key not in self.cache and key not in unseen:
                unseen[key] = text
        if unseen:
            values = self.predict(list(unseen.values()))
            self.cache.update(zip(unseen, values))
            self.misses += len(unseen)
        return np.stack([self.cache[k] for k in keys])


def build_predictor(value, device):
    kind = value['kind']
    if kind == 'rules':
        return lambda texts: rule_prob([str(t) for t in texts]), None
    if kind in ['text', 'tree']:
        model = value['model']
        def predict(texts):
            x = model['vectorizer'].transform([str(t) for t in texts])
            return probabilities(model['head'], x)
        return predict, None
    encoder = TransformerFeatures(value['path'], 'encoder' if kind == 'prototype' else kind, device, 4, 128)
    if kind == 'decoder':
        encoder.truncate(value['depth'])
        encoder.all_layers = []  # Release blocks beyond selected depth, including their RAM.
    def predict(texts):
        x = encoder.single([str(t) for t in texts], value['depth'], value['pooling'])
        return prototype_prob(x, value['prototypes']) if kind == 'prototype' else probabilities(value['head'], x)
    return predict, encoder


def stream_frame():
    full = load_all()
    return full.sample(n=512, random_state=104).sort_index().reset_index(drop=True)


def cache_profile(predict, encoder, value, mode, method):
    frame = stream_frame()
    texts = frame.text.tolist()
    sync = encoder.sync if encoder else lambda: None
    elapsed, cpu, counts, outputs, latency = [], [], [], [], []
    # Warm only the underlying model; every replay cache starts empty.
    predict(texts[:8])
    sync()
    for _ in range(3):
        cached = CachedPredictor(predict, mode) if mode != 'none' else predict
        sync()
        wall, proc = time.perf_counter(), time.process_time()
        chunks = []
        for i in range(0, len(texts), 32):
            start = time.perf_counter()
            chunks.append(cached(texts[i:i + 32]))
            sync()
            latency.append(time.perf_counter() - start)
        elapsed.append(time.perf_counter() - wall)
        cpu.append(time.process_time() - proc)
        counts.append(cached.misses if mode != 'none' else len(texts))
        outputs.append(np.concatenate(chunks))
    ref = RUN / 'stream_predictions' / f'{method}_none_{"cuda" if encoder else "cpu"}.npz'
    comparison = {}
    if mode != 'none' and ref.exists():
        expected = np.load(ref)['probabilities']
        comparison = {'uncached_reference': str(ref),
                      'tag_decision_agreement': float(np.mean((expected >= value['threshold']) == (outputs[0] >= value['threshold']))),
                      'whole_record_agreement': float(np.mean(np.all((expected >= value['threshold']) == (outputs[0] >= value['threshold']), axis=1))),
                      'max_abs_probability_difference': float(np.max(np.abs(expected - outputs[0])))}
    (RUN / 'stream_predictions').mkdir(exist_ok=True)
    np.savez_compressed(RUN / 'stream_predictions' / f'{method}_{mode}_{encoder.device if encoder else "cpu"}.npz',
                        probabilities=outputs[0], row_ids=frame.row_id.to_numpy(dtype=str))
    return {'cache_mode': mode, 'stream_rows': len(texts), 'repeats': 3, 'batch_size': 32,
            'trial_wall_s': elapsed, 'trial_cpu_s': cpu, 'inferred_rows_per_trial': counts,
            'hit_fraction': float(1 - counts[0] / len(texts)),
            'records_per_second': float(np.median(len(texts) / np.array(elapsed))),
            'cpu_ms_per_record': float(np.median(cpu) * 1000 / len(texts)),
            'batch_p95_ms': float(np.quantile(latency, .95) * 1000), **comparison}


def audit_cache():
    frame = load_all()
    results = {}
    for mode in ['exact', 'numeric']:
        groups = {}
        for row in frame.itertuples():
            groups.setdefault(cache_key(row.text, mode), set()).add(tuple(sorted(row.tags)))
        bad = {k: v for k, v in groups.items() if len(v) > 1}
        results[mode] = {'keys': len(groups), 'potential_full_replay_hit_fraction': 1 - len(groups) / len(frame),
                         'keys_with_conflicting_annotation_sets': len(bad),
                         'rows_in_conflicting_keys': int(sum(cache_key(t, mode) in bad for t in frame.text)),
                         'limitation': 'Consistency against LLM-authored template annotations only; does not prove arbitrary parameter masking safe.'}
    (RUN / 'cache_audit.json').write_text(json.dumps(results, indent=2))
    stream_frame()[['row_id', 'source']].to_csv(RUN / 'stream_rows.csv', index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', default='rules')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--cache', choices=['none', 'exact', 'numeric'])
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    if args.audit:
        audit_cache()
        return
    torch.set_num_threads(4)
    value = pickle.loads((RUN / 'artifacts' / f'{args.method}.pkl').read_bytes())
    with threadpool_limits(limits=4):
        start = time.perf_counter()
        predict, encoder = build_predictor(value, args.device)
        load_s = time.perf_counter() - start
        if args.cache:
            perf = cache_profile(predict, encoder, value, args.cache, args.method)
        else:
            parts = load_parts()
            sample = parts['source_test'].sample(frac=1, random_state=104)
            probs = predict(sample.text.tolist()[:128])
            reference = np.load(RUN / 'measurements' / f'{args.method}.npz')['source_test'][sample.index.to_numpy()[:128]]
            perf = runtime(predict, sample.text.tolist(), sync=encoder.sync if encoder else lambda: None, repeats=5)
            perf['spot_tag_agreement'] = float(np.mean((probs >= value['threshold']) == (reference >= value['threshold'])))
            perf['spot_max_abs_error'] = float(np.max(np.abs(probs - reference)))
        gc.collect()
        perf.update(method=args.method, device=args.device, arithmetic='fp32' if encoder else 'native',
                    load_wall_s=load_s, environment=environment(4, args.device),
                    warm_rss_mib=psutil.Process().memory_info().rss / 2**20,
                    model_mib=(encoder.parameter_bytes() + len(pickle.dumps(value))) / 2**20 if encoder else len(pickle.dumps(value)) / 2**20)
    directory = RUN / ('stream_profiles' if args.cache else 'profiles')
    directory.mkdir(exist_ok=True)
    path = directory / f'{args.method}_{args.device}{"_" + args.cache if args.cache else ""}.json'
    path.write_text(json.dumps(perf, indent=2))
    print(json.dumps({k: v for k, v in perf.items() if k != 'environment'}), flush=True)


if __name__ == '__main__':
    main()

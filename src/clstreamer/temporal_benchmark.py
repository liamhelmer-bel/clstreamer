"""Registered HDFS history experiment. Never fit/select using test or reserve."""
import gc
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score)

from .temporal_data import RAW, RUN

THRESHOLDS = [.1, .25, .5, .75, .9]
COUNTERS = ['seen', 'age', 'gap', 'repeat_current', 'unique_events']


def load_rows(include_reserve=False):
    frame = pd.read_json(RAW / 'snapshots.jsonl', lines=True)
    if not include_reserve:
        frame = frame[frame.split != 'reserve']
    return frame.reset_index(drop=True)


def metrics(y, probability, threshold):
    y, probability = np.asarray(y), np.asarray(probability)
    pred = probability >= threshold
    return {'n': len(y), 'positives': int(y.sum()), 'prevalence': float(y.mean()),
            'accuracy': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, labels=[0, 1], average='macro', zero_division=0)),
            'average_precision': float(average_precision_score(y, probability)),
            'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)),
            'negative_recall': float(recall_score(y, pred, pos_label=0, zero_division=0)),
            'false_positives': int(((y == 0) & pred).sum()),
            'false_negatives': int(((y == 1) & ~pred).sum())}


def masks(frame):
    return (frame.split.eq('train').to_numpy(),
            (frame.split.eq('val') & frame.stage.eq('complete')).to_numpy())


def fit_weights(frame):
    # Both snapshots contribute, but no entity gains extra total weight.
    return (1 / frame.groupby('entity').entity.transform('size')).to_numpy()


def finish(name, frame, probability, threshold, config, fit_s):
    out = RUN / 'measurements'
    out.mkdir(exist_ok=True)
    result = {'method': name, 'threshold': threshold, 'config': config, 'fit_wall_s': fit_s,
              'metrics': {f'{split}/{stage}': metrics(part.label, probability[part.index], threshold)
                          for (split, stage), part in frame.groupby(['split', 'stage'])}}
    (out / f'{name}.json').write_text(json.dumps(result, indent=2))
    pred = frame[['entity', 'row_id', 'split', 'stage', 'label']].copy()
    pred['probability'], pred['prediction'] = probability, (probability >= threshold).astype(int)
    pred.to_csv(RUN / 'predictions' / f'{name}.csv', index=False)
    print(name, json.dumps(result['metrics'].get('test/complete', {})), flush=True)
    return result


def choose_threshold(frame, probability, grid=THRESHOLDS):
    _, val = masks(frame)
    candidates = [(metrics(frame.label[val], probability[val], t)['macro_f1'], t) for t in grid]
    best = max(candidates, key=lambda v: v[0])
    return best[1], best[0]


def linear(name, frame, features, transform=None, field=None, labels=None):
    train, val = masks(frame)
    y = frame.label.to_numpy() if labels is None else labels
    choices, best = [], None
    start = time.perf_counter()
    for c in [.1, 1, 10]:
        head = LogisticRegression(C=c, class_weight='balanced', max_iter=2000, random_state=42)
        head.fit(features[train], y[train], sample_weight=fit_weights(frame[train]))
        p = head.predict_proba(features)[:, 1]
        np.savez_compressed(RUN / 'candidates' / f'{name}_C{c}.npz', probability=p)
        for threshold in THRESHOLDS:
            f1 = metrics(frame.label[val], p[val], threshold)['macro_f1']
            choices.append({'C': c, 'threshold': threshold, 'validation_macro_f1': f1})
            if best is None or f1 > best['val_f1']:
                best = {'head': head, 'p': p, 'threshold': threshold, 'val_f1': f1, 'C': c}
    (RUN / 'candidates' / f'{name}.json').write_text(json.dumps(choices, indent=2))
    spec = {'head': best['head'], 'transform': transform, 'field': field,
            'threshold': best['threshold'], 'kind': 'linear'}
    joblib.dump(spec, RUN / 'artifacts' / f'{name}.joblib')
    finish(name, frame, best['p'], best['threshold'], {'C': best['C'], 'field': field}, time.perf_counter()-start)
    return best


def classical(frame):
    train, val = masks(frame)
    start = time.perf_counter()
    p = np.full(len(frame), frame.label[train].mean())
    finish('majority', frame, p, .5, {}, time.perf_counter()-start)
    for name, field, transform in [
        ('word_line', 'line', TfidfVectorizer(ngram_range=(1, 2), max_features=40000, sublinear_tf=True, dtype=np.float32)),
        ('char_line', 'line', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=40000, sublinear_tf=True, dtype=np.float32)),
        ('event_counts', 'bag', CountVectorizer()),
        ('event_sequence', 'sequence', CountVectorizer(ngram_range=(1, 3)))]:
        transform.fit(frame.loc[train, field])
        features = transform.transform(frame[field])
        linear(name, frame, features, transform, field)
        if name == 'event_counts':
            labels = frame.label.to_numpy().copy()
            labels[train] = np.random.default_rng(42).permutation(labels[train])
            linear('shuffled_label_counts', frame, features, transform, field, labels)
    x = frame[COUNTERS].to_numpy()
    best, trials = None, []
    for depth in [6, None]:
        start = time.perf_counter()
        head = ExtraTreesClassifier(n_estimators=100, max_depth=depth, class_weight='balanced',
                                    n_jobs=4, random_state=42)
        head.fit(x[train], frame.label[train], sample_weight=fit_weights(frame[train]))
        p = head.predict_proba(x)[:, 1]
        np.savez_compressed(RUN / 'candidates' / f'counters_depth{depth}.npz', probability=p)
        threshold, f1 = choose_threshold(frame, p)
        trials.append({'depth': depth, 'threshold': threshold, 'validation_macro_f1': f1})
        if best is None or f1 > best['score']:
            best = {'head': head, 'p': p, 'score': f1, 'threshold': threshold, 'depth': depth,
                    'fit_s': time.perf_counter()-start}
    (RUN / 'candidates' / 'counters.json').write_text(json.dumps(trials, indent=2))
    joblib.dump({'kind': 'counters', 'head': best['head'], 'threshold': best['threshold']}, RUN/'artifacts/counters.joblib')
    finish('counters', frame, best['p'], best['threshold'], {'depth': best['depth']}, best['fit_s'])
    markov(frame)


def markov_scores(sequences, transitions, totals, vocabulary):
    from collections import Counter
    values = []
    for sequence in sequences:
        tokens = ['<START>'] + sequence.split()
        terms = [-np.log((transitions.get((a, b), 0)+1)/(totals.get(a, 0)+vocabulary))
                 for a, b in zip(tokens, tokens[1:])]
        values.append(np.mean(terms))
    return np.asarray(values)


def markov(frame):
    from collections import Counter
    train, _ = masks(frame)
    start = time.perf_counter()
    transitions, totals, vocabulary = Counter(), Counter(), set()
    for sequence in frame.loc[train & frame.label.eq(0), 'sequence']:
        tokens = ['<START>'] + sequence.split()
        vocabulary.update(tokens)
        for a, b in zip(tokens, tokens[1:]):
            transitions[a, b] += 1
            totals[a] += 1
    value = markov_scores(frame.sequence, transitions, totals, len(vocabulary)+1)
    # Monotone probability-like score, not a calibrated anomaly probability.
    p = expit(value)
    grid = np.unique(np.quantile(p[frame.split.eq('val')], [.01,.05,.1,.25,.5,.75,.9,.95,.99])).tolist()
    threshold, _ = choose_threshold(frame, p, grid)
    spec = {'kind': 'markov', 'transitions': transitions, 'totals': totals,
            'vocabulary': len(vocabulary)+1, 'threshold': threshold}
    joblib.dump(spec, RUN/'artifacts/markov.joblib')
    np.savez_compressed(RUN/'candidates/markov.npz', probability=p)
    finish('markov', frame, p, threshold, {'threshold_grid': grid}, time.perf_counter()-start)


def neural(frame):
    from .features import FeatureCache, TransformerFeatures
    cache = FeatureCache(RUN / 'cache' / 'left384')
    decoder_choices = []
    for model, path, kind in [('minilm','models/minilm-l6','encoder'), ('decoder','models/smollm2-135m','decoder')]:
        encoder = TransformerFeatures(path, kind, 'cuda', 4, 384)
        encoder.tokenizer.truncation_side = 'left'
        for field in ['history', 'line']:
            if model == 'decoder' and field == 'line':
                continue
            depths, poolings = ([6,18,30], ['last','mean']) if kind == 'decoder' else ([0], ['mean'])
            start = time.perf_counter()
            values = cache.extract(encoder, f'{model}_{field}', frame[field].tolist(), depths, poolings)
            harvest_s = time.perf_counter()-start
            lengths = [len(x) for x in encoder.tokenizer(frame[field].tolist(), truncation=False)['input_ids']]
            (RUN / f'{model}_{field}_harvest.json').write_text(json.dumps({'wall_s': harvest_s,
                'tokens_max': max(lengths), 'tokens_median': float(np.median(lengths)),
                'truncated_fraction': float(np.mean(np.asarray(lengths)>384)), 'max_tokens':384,
                'scope':'Frozen feature harvesting incl checkpoint cache fingerprint; not warm inference.'}, indent=2))
            for (depth, pooling), features in values.items():
                name = f'{model}_{field}_d{depth}_{pooling}'
                best = linear(name, frame, features, field=field)
                if model == 'decoder':
                    decoder_choices.append({'name':name,'depth':depth,'pooling':pooling,'val_f1':best['val_f1']})
            del values
        if model == 'decoder':
            high = max(v['val_f1'] for v in decoder_choices)
            selected = sorted([v for v in decoder_choices if v['val_f1'] >= high-.01],
                              key=lambda v:(v['depth'],-v['val_f1'],v['pooling']))[0]
            (RUN / 'decoder_selection.json').write_text(json.dumps({'candidates':decoder_choices,'selected':selected},indent=2))
            encoder.truncate(selected['depth'])
            for field in ['line','shuffle','wrong']:
                start = time.perf_counter()
                features = cache.extract(encoder, f'decoder_{field}_selected', frame[field].tolist(),
                                         [selected['depth']], [selected['pooling']])
                elapsed = time.perf_counter()-start
                linear(f'decoder_{field}', frame, features[selected['depth'],selected['pooling']], field=field)
                (RUN/f'decoder_{field}_harvest.json').write_text(json.dumps({'wall_s':elapsed}))
        del encoder
        gc.collect()
        import torch
        torch.cuda.empty_cache()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['classical','neural','gru'])
    args = parser.parse_args()
    for directory in ['measurements','predictions','candidates','artifacts']:
        (RUN / directory).mkdir(exist_ok=True)
    frame = load_rows()
    if args.stage == 'classical':
        classical(frame)
    elif args.stage == 'neural':
        neural(frame)
    else:
        from .temporal_gru import train_gru
        train_gru(frame)


if __name__ == '__main__':
    main()

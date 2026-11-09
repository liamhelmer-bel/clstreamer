"""Fixed-budget cyber-log baselines and frozen-layer experiment, with raw evidence."""
import argparse
import gc
import json
import pickle
import time

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from .benchmark import DEPTHS, fit_linear, make_sparse, selection
from .evaluation import environment, scores
from .features import FeatureCache, TransformerFeatures
from .kaggle_data import CATEGORIES, LABELS, RUN, load_parts, serialize
from .probes import LowRankProbe


def save_record(name, probabilities, parts, metadata):
    rows = []
    for split, prob in probabilities.items():
        y = parts[split].label.to_numpy()
        rows.append({'method': name, 'split': split, **scores(y, prob),
                     'classes': classification_report(y, prob.argmax(1), target_names=LABELS,
                                                       output_dict=True, zero_division=0),
                     'confusion': confusion_matrix(y, prob.argmax(1), labels=[0, 1, 2]).tolist(), **metadata})
    (RUN / 'measurements').mkdir(exist_ok=True)
    (RUN / 'measurements' / f'{name}.json').write_text(json.dumps(rows, indent=2))
    np.savez_compressed(RUN / 'measurements' / f'{name}_predictions.npz',
                        **{f'{s}_prob': p for s, p in probabilities.items()})
    print(json.dumps([{k: r[k] for k in ['method', 'split', 'accuracy', 'macro_f1']} for r in rows]), flush=True)


def save_artifact(name, artifact, output=RUN):
    directory = output / 'artifacts'
    directory.mkdir(exist_ok=True)
    (directory / f'{name}.pkl').write_bytes(pickle.dumps(artifact))


def transform_structured(with_path=True):
    categories = CATEGORIES if with_path else [c for c in CATEGORIES if c != 'request_path']
    return ColumnTransformer([('categories', OneHotEncoder(handle_unknown='ignore', sparse_output=False,
                                                         dtype=np.float32), categories),
                              ('numeric', StandardScaler(), ['bytes_transferred'])])


def choose_structured(parts, models, with_path=True):
    transform = transform_structured(with_path)
    x = transform.fit_transform(parts['train'])
    xv = transform.transform(parts['val'])
    candidates = []
    for model in models:
        model.fit(x, parts['train'].label)
        candidates.append((f1_score(parts['val'].label, model.predict(xv), average='macro'), model))
    score, model = max(candidates, key=lambda item: item[0])
    return Pipeline([('transform', transform), ('head', model)]), float(score)


def path_prob(frame, mapping):
    labels = frame.request_path.map(mapping).fillna(0).to_numpy(dtype=int)
    return np.eye(3)[labels]


def baselines(parts):
    train, val = parts['train'], parts['val']
    evaluations = {k: v for k, v in parts.items() if k in ['test', 'unseen']}
    dummy = DummyClassifier(strategy='most_frequent').fit(np.zeros((len(train), 1)), train.label)
    save_record('majority', {k: dummy.predict_proba(np.zeros((len(v), 1))) for k, v in evaluations.items()},
                parts, {'note': 'Balanced training ties choose benign; natural dataset majority is also benign.'})
    mapping = train.groupby('request_path').label.agg(lambda s: int(s.mode().iloc[0])).to_dict()
    save_artifact('path_lookup', {'kind': 'lookup', 'mapping': mapping})
    save_record('path_lookup', {k: path_prob(v, mapping) for k, v in evaluations.items()}, parts,
                {'coverage': {k: float(v.request_path.isin(mapping).mean()) for k, v in evaluations.items()},
                 'fit_note': 'Only training labels; unseen paths default to benign.'})
    for analyzer in ['word', 'char']:
        start = time.perf_counter()
        vectorizer = make_sparse(analyzer)
        x = vectorizer.fit_transform(train.text)
        xv = vectorizer.transform(val.text)
        head, vf1 = fit_linear(x, train.label, xv, val.label)
        pipeline = Pipeline([('tfidf', vectorizer), ('head', head)])
        save_artifact(f'tfidf_{analyzer}', {'kind': 'text', 'model': pipeline, 'view': 'full'})
        save_record(f'tfidf_{analyzer}', {k: pipeline.predict_proba(v.text) for k, v in evaluations.items()},
                    parts, {'val_f1': vf1, 'C': float(head.C), 'fit_and_predict_wall_s': time.perf_counter() - start})
        if analyzer == 'char':
            shuffled = np.random.default_rng(42).permutation(train.label)
            control, control_f1 = fit_linear(x, shuffled, xv, val.label)
            save_record('shuffled_labels_control',
                        {k: control.predict_proba(vectorizer.transform(v.text)) for k, v in evaluations.items()},
                        parts, {'val_f1': control_f1})
    grids = {'decision_tree': [DecisionTreeClassifier(max_depth=d, random_state=42) for d in [3, 6, None]],
             'extra_trees': [ExtraTreesClassifier(n_estimators=100, max_depth=d, random_state=42, n_jobs=4)
                             for d in [10, None]],
             'hist_gradient_boosting': [HistGradientBoostingClassifier(max_depth=d, max_iter=100, random_state=42)
                                        for d in [3, 6]],
             'no_path_control': [DecisionTreeClassifier(max_depth=d, random_state=42) for d in [3, 6, None]]}
    for name, models in grids.items():
        start = time.perf_counter()
        pipeline, vf1 = choose_structured(parts, models, name != 'no_path_control')
        save_artifact(name, {'kind': 'structured', 'model': pipeline})
        save_record(name, {k: pipeline.predict_proba(v) for k, v in evaluations.items()}, parts,
                    {'val_f1': vf1, 'fit_and_predict_wall_s': time.perf_counter() - start,
                     'max_depth': pipeline['head'].max_depth})
    start = time.perf_counter()
    transform = transform_structured()
    x, xv = transform.fit_transform(train), transform.transform(val)
    head, vf1 = fit_linear(x, train.label, xv, val.label)
    pipeline = Pipeline([('transform', transform), ('head', head)])
    save_artifact('onehot_linear', {'kind': 'structured', 'model': pipeline})
    save_record('onehot_linear', {k: pipeline.predict_proba(v) for k, v in evaluations.items()}, parts,
                {'val_f1': vf1, 'C': float(head.C), 'fit_and_predict_wall_s': time.perf_counter() - start})


def lexical_refinements(parts):
    for analyzer in ['word', 'char']:
        for view, budget in [('full', 360), ('path', 2400)]:
            train = parts['train'] if budget == 2400 else parts['train'].groupby('label').head(120)
            start = time.perf_counter()
            vectorizer = make_sparse(analyzer)
            x = vectorizer.fit_transform(serialize(train, view))
            xv = vectorizer.transform(serialize(parts['val'], view))
            head, vf1 = fit_linear(x, train.label, xv, parts['val'].label)
            pipeline = Pipeline([('tfidf', vectorizer), ('head', head)])
            name = f'tfidf_{analyzer}_' + ('path' if view == 'path' else '360labels')
            save_artifact(name, {'kind': 'text', 'model': pipeline, 'view': view})
            save_record(name, {k: pipeline.predict_proba(serialize(parts[k], view)) for k in ['test', 'unseen']},
                        parts, {'val_f1': vf1, 'C': float(head.C), 'training_rows': budget,
                                'fit_and_predict_wall_s': time.perf_counter() - start, 'view': view})
    train = parts['train'].copy()
    train['request_path'] = train.request_path.str.partition('?')[2]
    mapping = train.groupby('request_path').label.agg(lambda s: int(s.mode().iloc[0])).to_dict()
    probabilities = {}
    for split in ['test', 'unseen']:
        frame = parts[split].copy()
        frame['request_path'] = frame.request_path.str.partition('?')[2]
        probabilities[split] = path_prob(frame, mapping)
    save_artifact('query_lookup', {'kind': 'query_lookup', 'mapping': mapping})
    save_record('query_lookup', probabilities, parts,
                {'note': 'Exploratory audit-inspired feature engineering; labels learned from training only.',
                 'training_suffix_count': len(mapping)})


def partition_features(values, parts):
    bounds = np.cumsum([0] + [len(v) for v in parts.values()])
    return {name: values[bounds[i]:bounds[i + 1]] for i, name in enumerate(parts)}


def probe_candidate(values, parts):
    features = partition_features(values, parts)
    start = time.perf_counter()
    head, vf1 = fit_linear(features['train'], parts['train'].label, features['val'], parts['val'].label)
    return {'head': head, 'val_f1': vf1, 'head_fit_wall_s': time.perf_counter() - start,
            'features': features}


def record_neural(name, candidate, parts, spec):
    probabilities = {k: candidate['head'].predict_proba(candidate['features'][k]) for k in ['test', 'unseen']}
    metadata = {k: v for k, v in candidate.items() if k not in ['head', 'features']}
    metadata.update(spec)
    save_record(name, probabilities, parts, metadata)
    save_artifact(name, {'kind': 'neural', 'head': candidate['head'], **spec})


def low_budget(parts, device):
    indices = parts['train'].groupby('label').head(120).index.to_numpy()
    texts = sum((serialize(frame) for frame in parts.values()), [])
    cache = FeatureCache(RUN / 'cache')
    sweeps = []
    for kind, path in [('encoder', 'models/minilm-l6'), ('decoder', 'models/smollm2-135m')]:
        encoder = TransformerFeatures(path, kind, device, threads=4, max_length=128)
        depths, pools = ([0], ['mean']) if kind == 'encoder' else (DEPTHS, ['last', 'mean'])
        values = cache.extract(encoder, f'kaggle_{kind}_full', texts, depths, pools)
        candidates = []
        for (depth, pooling), features in values.items():
            features = partition_features(features, parts)
            head, vf1 = fit_linear(features['train'][indices], parts['train'].label.iloc[indices],
                                   features['val'], parts['val'].label)
            candidates.append({'features': features, 'head': head, 'val_f1': vf1,
                               'depth': depth, 'pooling': pooling})
            sweeps.append({'kind': kind, 'depth': depth, 'pooling': pooling, 'val_f1': vf1, 'C': float(head.C)})
        chosen = candidates[0] if kind == 'encoder' else selection(candidates)
        name = 'minilm_360_reselected' if kind == 'encoder' else 'decoder_360_reselected'
        record_neural(name, chosen, parts, {'path': path, 'view': 'full', 'training_rows': 360,
                      'depth': chosen['depth'], 'pooling': chosen['pooling'], 'C': float(chosen['head'].C),
                      'note': 'Independent360-label head/depth/pooling selection on unchanged validation; exploratory reused test.'})
        del encoder, values, candidates
        gc.collect()
    (RUN / 'layer_sweep_360.json').write_text(json.dumps(sweeps, indent=2))


def neural(parts, view, device):
    texts = sum((serialize(frame, view) for frame in parts.values()), [])
    cache = FeatureCache(RUN / 'cache')
    suffix = '' if view == 'full' else '_path'
    sweeps = []
    for kind, path in [('encoder', 'models/minilm-l6'), ('decoder', 'models/smollm2-135m')]:
        start = time.perf_counter()
        encoder = TransformerFeatures(path, kind, device, threads=4, max_length=128)
        depths, poolings = ([0], ['mean']) if kind == 'encoder' else (DEPTHS, ['last', 'mean'])
        token_counts = [len(x) for x in encoder.tokenizer(texts, truncation=False)['input_ids']]
        extracted = cache.extract(encoder, f'kaggle_{kind}_{view}', texts, depths, poolings)
        harvest_s = time.perf_counter() - start
        candidates = []
        for (depth, pooling), values in extracted.items():
            candidate = probe_candidate(values, parts)
            candidate.update(depth=depth, pooling=pooling)
            candidates.append(candidate)
            sweeps.append({k: v for k, v in candidate.items() if k not in ['head', 'features']} |
                          {'kind': kind, 'C': float(candidate['head'].C)})
        if kind == 'encoder':
            choices = [(f'minilm{suffix}', candidates[0])]
        else:
            initial = selection([c for c in candidates if c['pooling'] == 'last'])
            choices = [(f'decoder_full_last{suffix}', next(c for c in candidates if c['depth'] == 30 and c['pooling'] == 'last')),
                       (f'decoder_initial{suffix}', initial), (f'decoder_refined{suffix}', selection(candidates))]
            low_start = time.perf_counter()
            low = LowRankProbe(seed=42).fit(initial['features']['train'], parts['train'].label)
            record_neural(f'decoder_lowrank4{suffix}', {**initial, 'head': low,
                          'head_fit_wall_s': time.perf_counter() - low_start}, parts,
                          {'path': path, 'view': view, 'depth': initial['depth'], 'pooling': 'last',
                           'val_f1': float(f1_score(parts['val'].label, low.predict_proba(initial['features']['val']).argmax(1), average='macro'))})
        for name, chosen in choices:
            record_neural(name, chosen, parts, {'path': path, 'view': view, 'depth': chosen['depth'],
                          'pooling': chosen['pooling'], 'max_length': 128, 'harvest_wall_s_or_cache': harvest_s,
                          'input_truncation_fraction': float(np.mean(np.asarray(token_counts) > 128)),
                          'C': float(chosen['head'].C)})
            if view == 'full' and name in ['minilm', 'decoder_refined']:
                small_indices = parts['train'].groupby('label', sort=True).head(120).index.to_numpy()
                start = time.perf_counter()
                head, vf1 = fit_linear(chosen['features']['train'][small_indices], parts['train'].label.iloc[small_indices],
                                       chosen['features']['val'], parts['val'].label)
                record_neural(f'{name}_360labels', {**chosen, 'head': head, 'val_f1': vf1,
                              'head_fit_wall_s': time.perf_counter() - start}, parts,
                              {'path': path, 'view': view, 'depth': chosen['depth'], 'pooling': chosen['pooling'],
                               'note': 'Depth/pooling reused from 2400-label validation selection; exploratory subset, not independent low-shot selection.'})
        del encoder, extracted, candidates, choices
        gc.collect()
    (RUN / f'layer_sweep_{view}.json').write_text(json.dumps(sweeps, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['baselines', 'neural', 'path', 'lexical_refinements', 'low_budget'])
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    parts = load_parts()
    actual_device = 'cpu' if args.stage in ['baselines', 'lexical_refinements'] else args.device
    (RUN / f'environment_{args.stage}.json').write_text(json.dumps(environment(4, actual_device), indent=2))
    with threadpool_limits(limits=4):
        if args.stage == 'baselines':
            baselines(parts)
        elif args.stage == 'lexical_refinements':
            lexical_refinements(parts)
        elif args.stage == 'low_budget':
            low_budget(parts, args.device)
        else:
            neural(parts, 'path' if args.stage == 'path' else 'full', args.device)


if __name__ == '__main__':
    main()

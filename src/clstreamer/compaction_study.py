"""Registered compaction pilot; confirmation scoring is a separate locked stage."""
import gc
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer

from . import temporal_benchmark as baseline
from .compaction import MODES, codebook_digest, expand_packet, learn_phrases, model_packet
from .features import FeatureCache, TransformerFeatures
from .temporal import Event
from .temporal_data import sha

RUN = Path('results/compaction-20261109')
RAW = Path('data/compaction-20261109')


def window_events(records):
    return [Event(int(r['row_id']), float(r['timestamp']), r['text'],
                  tuple([('block', b) for b in r['blocks']])) for r in records]


def study_frame():
    return pd.read_json(RAW/'rendered_snapshots.jsonl', lines=True)


def render_study():
    from transformers import AutoTokenizer
    frame = pd.read_json(RAW/'base_snapshots.jsonl', lines=True)
    windows = [window_events(r) for r in frame.events]
    patterns = learn_phrases([w for w, train in zip(windows, frame.split.eq('train')) if train])
    book = {'schema': 'clstreamer.codebook.v1', 'patterns': patterns,
            'sha256': codebook_digest(patterns), 'training_rows': int(frame.split.eq('train').sum()),
            'source_manifest_sha256': sha(RUN/'snapshots.jsonl'),
            'scope': 'Patterns mined without labels from training windows only.'}
    (RUN/'codebook.json').write_text(json.dumps(book, indent=2))
    audit = []
    start = time.perf_counter()
    for family, path in [('decoder', 'models/smollm2-135m'), ('minilm', 'models/minilm-l6')]:
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        for mode in MODES:
            packets = [model_packet(w, mode, patterns, tokenizer) for w in windows]
            assert all(expand_packet(p) == w for p, w in zip(packets, windows))
            field = f'{family}_{mode}'
            frame[field] = [p['text'] for p in packets]
            lengths = np.array([len(i) for i in tokenizer(frame[field].tolist(), truncation=False)['input_ids']])
            for split, part in frame.groupby('split'):
                ix = part.index.to_numpy()
                audit.append({'family': family, 'mode': mode, 'split': split, 'n': len(ix),
                              'tokens_mean': float(lengths[ix].mean()),
                              'tokens_median': float(np.median(lengths[ix])),
                              'tokens_p95': float(np.quantile(lengths[ix], .95)),
                              'tokens_max': int(lengths[ix].max()),
                              'truncated_fraction': float((lengths[ix] > 384).mean()),
                              'character_fallback_fraction': float(np.mean([packets[i]['fallback'] for i in ix])),
                              'token_fallback_fraction': float(np.mean([packets[i]['token_fallback'] for i in ix]))})
            if family == 'decoder':
                examples = [{'entity': frame.entity[i], 'stage': frame.stage[i], 'packet': packets[i]}
                            for i in frame[frame.split.eq('train')].index[:5]]
                (RUN/f'examples_{mode}.json').write_text(json.dumps(examples, indent=2))
    frame.to_json(RAW/'rendered_snapshots.jsonl', orient='records', lines=True)
    (RUN/'token_audit.json').write_text(json.dumps({'rows': audit, 'render_wall_s': time.perf_counter()-start,
        'scope': 'Full effective prompt including definitions, before model left truncation. Exact same source events in every format. Character and token fallbacks can restore plain text; no metadata is included in tokens.'}, indent=2))
    paths = [RUN/'protocol.json', RUN/'protocol_addendum.json', RUN/'codebook.json', RAW/'rendered_snapshots.jsonl']
    paths += list(Path('src/clstreamer').glob('compaction*.py'))
    (RUN/'fit_registration.json').write_text(json.dumps({'sha256': {str(p): sha(p) for p in paths},
        'phase': 'before classifier fitting or feature harvesting'}, indent=2))


def fit_classical():
    frame = study_frame().query("split != 'confirm'").reset_index(drop=True)
    baseline.classical(frame)
    train, _ = baseline.masks(frame)
    for mode in MODES:
        field = f'decoder_{mode}'
        vector = TfidfVectorizer(ngram_range=(1, 2), max_features=40000, sublinear_tf=True, dtype=np.float32)
        vector.fit(frame.loc[train, field])
        baseline.linear(f'word_{mode}', frame, vector.transform(frame[field]), vector, field)


def fit_neural():
    frame = study_frame()
    old = frame.split.ne('confirm').to_numpy()
    fitted = frame[old].reset_index(drop=True)
    sources, selections = {}, {}
    cache = FeatureCache(RUN/'cache/harvest')
    for family, path, kind in [('minilm', 'models/minilm-l6', 'encoder'),
                               ('decoder', 'models/smollm2-135m', 'decoder')]:
        encoder = TransformerFeatures(path, kind, 'cuda', 4, 384)
        encoder.tokenizer.truncation_side = 'left'
        depths, poolings = ([6, 18, 30], ['last', 'mean']) if kind == 'decoder' else ([0], ['mean'])
        for mode in MODES:
            field = f'{family}_{mode}'
            wall = time.perf_counter()
            values = cache.extract(encoder, field, frame[field].tolist(), depths, poolings)
            feature_path = RUN/'cache'/f'{field}.npz'
            np.savez_compressed(feature_path, **{f'd{d}_{p}': v for (d, p), v in values.items()})
            candidates = []
            for (depth, pooling), features in values.items():
                name = f'{field}_d{depth}_{pooling}'
                best = baseline.linear(name, fitted, features[old], field=field)
                artifact = RUN/'artifacts'/f'{name}.joblib'
                spec = joblib.load(artifact)
                spec.update(codebook_sha256=json.loads((RUN/'codebook.json').read_text())['sha256'],
                            depth=depth, pooling=pooling, model_family=family, max_length=384)
                joblib.dump(spec, artifact)
                candidates.append({'name': name, 'depth': depth, 'pooling': pooling, 'val_f1': best['val_f1']})
                sources[name] = {'path': str(feature_path), 'key': f'd{depth}_{pooling}',
                                 'family': family, 'mode': mode, 'depth': depth, 'pooling': pooling}
            if kind == 'decoder':
                high = max(c['val_f1'] for c in candidates)
                selected = sorted([c for c in candidates if c['val_f1'] >= high-.01],
                                  key=lambda c: (c['depth'], -c['val_f1'], c['pooling']))[0]
                selections[mode] = {'candidates': candidates, 'selected': selected}
            (RUN/f'harvest_{field}.json').write_text(json.dumps({'wall_s': time.perf_counter()-wall,
                'scope': 'Feature extraction plus head grids, including confirmation features without labels/predictions; not serving time.'}))
            (RUN/'feature_sources.json').write_text(json.dumps(sources, indent=2))
            print('finished', field, flush=True)
            del values
        del encoder
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    (RUN/'decoder_selection.json').write_text(json.dumps(selections, indent=2))
    paths = sorted((RUN/'artifacts').glob('*.joblib')) + [RUN/'decoder_selection.json', RUN/'codebook.json']
    (RUN/'selection_lock.json').write_text(json.dumps({'sha256': {str(p): sha(p) for p in paths},
        'phase': 'all configurations locked, before any confirmation prediction'}, indent=2))


def score_confirmation():
    lock = json.loads((RUN/'selection_lock.json').read_text())
    assert all(sha(path) == fingerprint for path, fingerprint in lock['sha256'].items())
    frame = study_frame()
    fresh = frame.split.eq('confirm').to_numpy()
    confirmation = frame[fresh].reset_index(drop=True)
    sources = json.loads((RUN/'feature_sources.json').read_text())
    paths = sorted((RUN/'measurements').glob('*.json'))
    for path in paths:
        name = path.stem
        record = json.loads(path.read_text())
        if name == 'majority':
            probability = np.full(len(confirmation), frame.loc[frame.split.eq('train'), 'label'].mean())
        else:
            spec = joblib.load(RUN/'artifacts'/f'{name}.joblib')
            if name in sources:
                source = sources[name]
                with np.load(source['path']) as saved:
                    features = saved[source['key']][fresh]
                probability = spec['head'].predict_proba(features)[:, 1]
            elif spec['kind'] == 'counters':
                probability = spec['head'].predict_proba(confirmation[baseline.COUNTERS].to_numpy())[:, 1]
            elif spec['kind'] == 'markov':
                probability = expit(baseline.markov_scores(confirmation.sequence, spec['transitions'], spec['totals'], spec['vocabulary']))
            else:
                features = spec['transform'].transform(confirmation[spec['field']])
                probability = spec['head'].predict_proba(features)[:, 1]
        old_prediction = pd.read_csv(RUN/'predictions'/f'{name}.csv')
        assert len(old_prediction) == (~fresh).sum()
        complete = np.r_[old_prediction.probability.to_numpy(), probability]
        baseline.finish(name, frame, complete, record['threshold'], record['config'], record['fit_wall_s'])
    (RUN/'confirmation_receipt.json').write_text(json.dumps({'methods': [p.stem for p in paths],
        'selection_lock_sha256': sha(RUN/'selection_lock.json'),
        'scope': 'Single locked scoring pass after all configurations chosen; no confirmation-driven refinement.'}, indent=2))


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['render', 'classical', 'neural', 'confirm'])
    args = parser.parse_args()
    for directory in ['measurements', 'predictions', 'candidates', 'artifacts', 'cache']:
        (RUN/directory).mkdir(exist_ok=True)
    baseline.RUN = RUN
    {'render': render_study, 'classical': fit_classical,
     'neural': fit_neural, 'confirm': score_confirmation}[args.stage]()


if __name__ == '__main__':
    main()

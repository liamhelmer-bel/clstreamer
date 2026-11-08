"""Rare-event operating points chosen exclusively from BGL validation data."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from threadpoolctl import threadpool_limits

from .benchmark import fit_linear
from .features import TransformerFeatures


def operating_point(y, probability, threshold):
    y = np.asarray(y)
    pred = probability > threshold
    return {'threshold': float(threshold), 'accuracy': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, average='macro')),
            'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)),
            'false_positive_rate': float(pred[y == 0].mean()),
            'tp': int(np.sum(pred & (y == 1))), 'fp': int(np.sum(pred & (y == 0)))}


def main():
    run = Path('results/run1')
    frames = {k: pd.read_json(run / 'splits' / f'bgl_{k}.jsonl', lines=True)
              for k in ['train', 'val', 'test']}
    with (run / 'artifacts/bgl/decoder_head.pkl').open('rb') as source:
        config = pickle.load(source)
    rows = []
    with threadpool_limits(limits=4):
        for method in ['tfidf_word', 'tfidf_char', 'minilm_linear', 'minilm_int8_refit',
                       'decoder_pooling_refined', 'decoder_int8_refit']:
            encoder = None
            if method.startswith('tfidf'):
                with (run / 'artifacts/bgl' / f'{method}.pkl').open('rb') as source:
                    predict = pickle.load(source).predict_proba
            else:
                decoder = method.startswith('decoder')
                encoder = TransformerFeatures('models/smollm2-135m' if decoder else 'models/minilm-l6',
                                              'decoder' if decoder else 'encoder')
                depth, pooling = (config['depth'], config['pooling']) if decoder else (0, 'mean')
                if decoder:
                    encoder.truncate(depth)
                    encoder.all_layers = []
                if method.endswith('int8_refit'):
                    encoder.quantize()
                features = {k: encoder.single(f.text.tolist(), depth, pooling) for k, f in frames.items()}
                head, _ = fit_linear(features['train'], frames['train'].label,
                                     features['val'], frames['val'].label)
                predict = lambda texts: head.predict_proba(encoder.single(texts, depth, pooling))
            pv = predict(frames['val'].text.tolist())[:, 1]
            pt = predict(frames['test'].text.tolist())[:, 1]
            candidates = np.unique(np.r_[0., pv, 1.])
            optimal = max(candidates, key=lambda t: (f1_score(frames['val'].label, pv > t,
                                                            average='macro'), t))
            budget = float(np.quantile(pv[frames['val'].label.to_numpy() == 0], .99, method='higher'))
            for policy, threshold in [('default', .5), ('validation_max_macro_f1', optimal),
                                      ('validation_fpr_1pct', budget)]:
                rows.append({'method': method, 'policy': policy,
                             'validation': operating_point(frames['val'].label, pv, threshold),
                             'test': operating_point(frames['test'].label, pt, threshold)})
            del encoder, predict
    Path('results/bgl_calibration.json').write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    main()

"""Compare existing confidence/OOD detectors on the identical CLINC OOS set."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .benchmark import fit_linear
from .features import TransformerFeatures
from .probes import ResidualOOD


def detection_metrics(name, validation, identity, outside):
    threshold = float(np.quantile(validation, .95))
    return {'method': name, 'ood_auroc': float(roc_auc_score(
        np.r_[np.zeros(len(identity)), np.ones(len(outside))], np.r_[identity, outside])),
        'id_acceptance': float(np.mean(identity <= threshold)),
        'ood_recall': float(np.mean(outside > threshold))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='results/run1')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    run = Path(args.run)
    frames = {k: pd.read_json(run / 'splits' / f'clinc_{k}.jsonl', lines=True)
              for k in ['train', 'val', 'test', 'ood_test']}
    rows = []
    with threadpool_limits(limits=4):
        for method in ['tfidf_word', 'tfidf_char']:
            with (run / 'artifacts/clinc' / f'{method}.pkl').open('rb') as source:
                pipeline = pickle.load(source)
            confidence = {k: 1 - pipeline.predict_proba(f.text).max(1) for k, f in frames.items()}
            rows.append(detection_metrics(method + '_confidence', confidence['val'],
                                          confidence['test'], confidence['ood_test']))
        encoder = TransformerFeatures('models/minilm-l6', 'encoder', args.device)
        features = {k: encoder.single(f.text.tolist(), 0, 'mean') for k, f in frames.items()}
        head, _ = fit_linear(features['train'], frames['train'].label,
                             features['val'], frames['val'].label)
        confidence = {k: 1 - head.predict_proba(h).max(1) for k, h in features.items()}
        rows.append(detection_metrics('minilm_confidence', confidence['val'], confidence['test'],
                                      confidence['ood_test']))
        for rank in [4, .95]:
            detector = ResidualOOD(rank).fit(features['train'])
            values = {k: detector.score(h) for k, h in features.items()}
            rows.append(detection_metrics(f'minilm_residual_{rank}', values['val'], values['test'],
                                          values['ood_test']))
    output = run.parent / 'ood_baselines.json'
    output.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    main()

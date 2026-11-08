"""Paired bootstrap of initial predictions; BGL resamples whole templates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def main():
    root = Path(__file__).resolve().parents[1] / 'results/run1'
    results = json.loads((root / 'results.json').read_text())
    rows = []
    rng = np.random.default_rng(321)
    for dataset, result in results['datasets'].items():
        with np.load(root / f'{dataset}_predictions.npz') as saved:
            y = saved['y']
            predictions = {k: saved[k].argmax(1) for k in saved.files if k != 'y'}
        split = pd.read_json(root / 'splits' / f'{dataset}_test.jsonl', lines=True)
        if dataset == 'bgl':
            groups = [np.asarray(ids) for ids in split.groupby('group').indices.values()]
        else:
            groups = [np.array([i]) for i in range(len(y))]
        lexical = max([r for r in result['rows'] if r['method'].startswith('tfidf')],
                      key=lambda r: r['val_f1'])['method']
        left = predictions['decoder_pooling_refined']
        labels = np.unique(y)
        for method in [lexical, 'minilm_linear']:
            right = predictions[method]
            differences = []
            for _ in range(1000):
                ids = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
                differences.append(f1_score(y[ids], left[ids], labels=labels, average='macro', zero_division=0)
                                   - f1_score(y[ids], right[ids], labels=labels, average='macro', zero_division=0))
            rows.append({'dataset': dataset, 'left': 'decoder_pooling_refined', 'right': method,
                         'difference_macro_f1': float(f1_score(y, left, average='macro')
                                                       - f1_score(y, right, average='macro')),
                         'paired_bootstrap_95ci': np.quantile(differences, [.025, .975]).tolist(),
                         'resampling_units': 'templates' if dataset == 'bgl' else 'records',
                         'n_units': len(groups), 'resamples': 1000})
    (root.parent / 'paired_statistics.json').write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()

"""Independently reconcile saved split fingerprints, scores and timing receipts."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from clstreamer.evaluation import scores
from clstreamer.kaggle_data import DATA, RUN, load_parts, reserved, serialize, validate_parts


def manifest(audit):
    original = json.loads(Path('results/input_manifest.json').read_text())
    files = {'archive.zip': {'sha256': audit['archive_sha256']},
             **{k: v for k, v in original['files'].items() if k.startswith('models/')}}
    for name, expected in files.items():
        with open(name, 'rb') as source:
            assert hashlib.file_digest(source, 'sha256').hexdigest() == expected['sha256'], name
    code = [*Path('src/clstreamer').glob('kaggle_*.py'), *Path('scripts').glob('*kaggle*'),
            Path('src/clstreamer/features.py'), Path('src/clstreamer/evaluation.py'),
            Path('src/clstreamer/benchmark.py'), Path('src/clstreamer/probes.py'),
            Path('requirements.lock'), Path('requirements-rocm.lock')]
    receipt = {'recorded_utc': datetime.now(timezone.utc).isoformat(),
               'source': 'User-supplied original archive; Kaggle URL is attribution, not independent provenance verification.',
               'dataset_url': original['sources']['kaggle_attempt']['url'],
               'checkpoints': {k: original['sources'][k] for k in ['smollm2', 'minilm']},
               'verified_input_files': files, 'csv_sha256': audit['csv_sha256'],
               'code_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code)}}
    (RUN / 'manifest.json').write_text(json.dumps(receipt, indent=2) + '\n')


def main():
    parts = load_parts()
    validate_parts(parts)
    audit = json.loads((RUN / 'data_audit.json').read_text())
    manifest(audit)
    suffix_labels = {}
    for entry in audit['path_labels']:
        suffix_labels.setdefault(entry['path'].partition('?')[2], set()).add(entry['label'])
    assert len(suffix_labels) == 12 and all(len(labels) == 1 for labels in suffix_labels.values())
    assert sum(entry['count'] for entry in audit['path_labels']) == audit['rows'] == 6000000
    for name, frame in parts.items():
        expected = audit['splits'][name]
        assert hashlib.sha256((DATA / f'{name}.jsonl').read_bytes()).hexdigest() == expected['sha256']
        assert frame.row_id.tolist() == expected['row_ids']
        assert len(frame) == expected['rows'] == frame.text.nunique() == frame.row_id.nunique()
        assert frame.text.tolist() == serialize(frame)
        assert frame.label.value_counts().sort_index().tolist() == list(expected['class_counts'].values())
        assert frame.request_path.map(reserved).eq(name == 'unseen').all()
    assert parts['train'].label.value_counts().tolist() == [800, 800, 800]
    measurements = sorted((RUN / 'measurements').glob('*.json'))
    for path in measurements:
        predictions = np.load(path.with_name(path.stem + '_predictions.npz'))
        for row in json.loads(path.read_text()):
            prob = predictions[f"{row['split']}_prob"]
            y = parts[row['split']].label.to_numpy()
            assert prob.shape == (len(y), 3) and np.isfinite(prob).all()
            assert (prob >= 0).all() and np.allclose(prob.sum(1), 1, atol=1e-5)
            assert confusion_matrix(y, prob.argmax(1), labels=[0, 1, 2]).tolist() == row['confusion']
            for metric, value in scores(y, prob).items():
                assert np.isclose(value, row[metric], atol=1e-7), (path, metric)
    profiles = sorted((RUN / 'profiles').glob('*.json'))
    assert len(profiles) == 20, 'Incomplete registered profiles'
    for path in profiles:
        row = json.loads(path.read_text())
        assert row['repeats'] == 5 and row['unique_timed_records'] == 128
        assert len(row['trial_wall_s']) == len(row['trial_cpu_s']) == 5
        assert min(row['trial_wall_s']) >= .2 and row['records_per_second'] > 0
        if 'spot_argmax_agreement' in row:
            assert row['spot_argmax_agreement'] == 1, path
        if row['variant'] != 'fp32':
            pred = np.load(RUN / 'profile_predictions' / f'{path.stem}.npz')
            assert np.array_equal(pred['row_ids'], parts['test'].sample(frac=1, random_state=104).row_id)
            assert np.allclose(pred['probabilities'].sum(1), 1, atol=1e-5)
            for metric, value in scores(pred['labels'], pred['probabilities']).items():
                assert np.isclose(value, row[metric], atol=1e-7), (path, metric)
            assert np.array_equal(pred['unseen_row_ids'], parts['unseen'].row_id)
            for metric, value in scores(pred['unseen_labels'], pred['unseen_probabilities']).items():
                assert np.isclose(value, row[f'unseen_{metric}'], atol=1e-7), (path, metric)
    receipt = {'recorded_utc': datetime.now(timezone.utc).isoformat(),
               'status': 'passed', 'split_fingerprints_and_invariants': len(parts),
               'prediction_files_reconciled': len(measurements), 'profiles_checked': len(profiles),
               'checks': 'Exact sampled JSONL hashes/row IDs/class counts; no source-row/text overlap; chronology; reserved-path separation; serialized inputs; normalized finite probabilities; independent score recomputation; raw timing trials; FP32 CPU spot agreement; int8/BF16 full-test score recomputation.',
               'limits': 'Software/evidence integrity checks, not independent ground truth or unseen-family validation.'}
    (RUN / 'evidence_verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()

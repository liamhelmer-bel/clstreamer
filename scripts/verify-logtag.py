"""Reconcile saved predictions and protocol fingerprints without fitted artifacts."""
import hashlib
import json
from pathlib import Path

import numpy as np

from clstreamer.logtag_data import RUN, TAGS, load_parts, targets
from clstreamer.logtag_human import FAMILIES, load_human_parts


def f1_numpy(y, pred, weights=None):
    w = np.ones((len(y), 1)) if weights is None else np.asarray(weights)[:, None]
    tp = (w * (y & pred)).sum(0)
    fp = (w * (~y & pred)).sum(0)
    fn = (w * (y & ~pred)).sum(0)
    den = 2 * tp + fp + fn
    return np.divide(2 * tp, den, out=np.zeros_like(tp, dtype=float), where=den != 0)


def verify_suite(out, parts, names):
    measurements = []
    for path in sorted((out / 'measurements').glob('*.json')):
        data = json.loads(path.read_text())
        saved = np.load(path.with_suffix('.npz'))
        for split, frame in parts.items():
            y = (targets(frame) if names == TAGS else np.stack(frame.target)).astype(bool)
            p = saved[split]
            assert p.shape == y.shape and np.isfinite(p).all()
            assert np.min(p) >= -1e-6 and np.max(p) <= 1 + 1e-6
            pred = p >= data['threshold']
            score = data['scores'][split]
            assert np.isclose(score['macro_f1'], f1_numpy(y, pred).mean())
            weights = 1 / frame.groupby('group').group.transform('size').to_numpy()
            assert np.isclose(score['template_macro_f1'], f1_numpy(y, pred, weights).mean())
            assert np.isclose(score['exact_match'], np.all(y == pred, axis=1).mean())
            for i, tag in enumerate(names):
                tp, fp, fn = (y[:, i] & pred[:, i]).sum(), (~y[:, i] & pred[:, i]).sum(), (y[:, i] & ~pred[:, i]).sum()
                row = score['per_tag'][tag]
                assert row['positive_rows'] == int(y[:, i].sum())
                assert np.isclose(row['precision'], tp / (tp + fp) if tp + fp else 0)
                assert np.isclose(row['recall'], tp / (tp + fn) if tp + fn else 0)
        measurements.append(path.stem)
    grid_files = list((out / 'measurements').glob('grid*.npz'))
    for path in grid_files:
        saved = np.load(path)
        for split, frame in parts.items():
            assert saved[split].shape == (len(frame), len(names))
            assert np.isfinite(saved[split]).all()
    # Recompute all registered validation C/threshold results from retained candidate probabilities.
    val = parts['val']
    y = (targets(val) if names == TAGS else np.stack(val.target)).astype(bool)
    w = 1 / val.groupby('group').group.transform('size').to_numpy()
    candidate_count = 0
    for stem, candidates in [
        ('word', [(c, f'grid_word_C{c}') for c in [.1, 1, 10, 100]]),
        ('char', [(c, f'grid_char_C{c}') for c in [.1, 1, 10, 100]]),
        ('tree', [(c, f'grid_tree_{c}') for c in [6, None]]),
        ('shuffled', [(c, f'grid_shuffled_C{c}') for c in [.1, 1, 10, 100]])]:
        scored = []
        for c, filename in candidates:
            p = np.load(out / 'measurements' / f'{filename}.npz')['val']
            for threshold in [.2, .35, .5, .65]:
                scored.append((float(f1_numpy(y, p >= threshold, w).mean()), c, threshold))
        winner = max(scored, key=lambda row: row[0])
        method = {'word': 'tfidf_word', 'char': 'tfidf_char', 'tree': 'word_extra_trees', 'shuffled': 'shuffled_control'}[stem]
        selected = json.loads((out / 'measurements' / f'{method}.json').read_text())
        assert np.isclose(winner[0], selected['val_f1'])
        assert winner[1:] == (selected['C_or_depth'], selected['threshold'])
    for kind in ['encoder', 'decoder']:
        sweep = json.loads((out / f'{kind}_sweep.json').read_text())
        for row in sweep:
            c = row['C_or_depth']
            p = np.load(out / 'measurements' / f'grid_{kind}_{row["depth"]}_{row["pooling"]}_C{c}.npz')['val']
            assert np.isclose(f1_numpy(y, p >= row['threshold'], w).mean(), row['val_f1'])
            candidate_count += 1
        if kind == 'decoder':
            maximum = max(c['val_f1'] for c in sweep)
            expected_depth = min(c['depth'] for c in sweep if c['val_f1'] >= maximum - .01)
            chosen = json.loads((out / 'measurements/decoder_selected.json').read_text())
            assert chosen['depth'] == expected_depth
    for left, a in parts.items():
        for right, b in parts.items():
            if left != right:
                assert not set(a.row_id) & set(b.row_id)
                assert not set(a.text) & set(b.text)
                assert not set(a.group) & set(b.group)
    return {'methods': measurements, 'candidate_npz_files': len(grid_files), 'neural_validation_candidates': candidate_count}


def paired_statistics(parts, out, pairs, names):
    results = []
    rng = np.random.default_rng(42)
    for split in ['template_test', 'source_test']:
        frame = parts[split]
        y = (targets(frame) if names == TAGS else np.stack(frame.target)).astype(bool)
        groups, inverse, count = np.unique(frame.group, return_inverse=True, return_counts=True)
        for left, right in pairs:
            def prediction(name):
                metadata = json.loads((out / 'measurements' / f'{name}.json').read_text())
                return np.load(out / 'measurements' / f'{name}.npz')[split] >= metadata['threshold']
            a, b = prediction(left), prediction(right)
            delta = []
            for _ in range(500):
                draws = np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))
                weights = draws[inverse] / count[inverse]
                delta.append(float((f1_numpy(y, a, weights) - f1_numpy(y, b, weights)).mean()))
            observed = float((f1_numpy(y, a, 1 / count[inverse]) - f1_numpy(y, b, 1 / count[inverse])).mean())
            results.append({'split': split, 'left': left, 'right': right, 'template_macro_f1_delta': observed,
                            'conditional_cluster_ci95': np.quantile(delta, [.025, .975]).tolist(),
                            'groups': len(groups), 'replicates': 500,
                            'limitation': 'Conditional on this inventory and annotation conventions; not independent label validation or source-population uncertainty.'})
    return results


def main():
    protocol = json.loads((RUN / 'protocol.json').read_text())
    for path, expected in protocol['fingerprints'].items():
        assert hashlib.sha256((RUN / path).read_bytes()).hexdigest() == expected
    for model, files in protocol['models'].items():
        for name, expected in files.items():
            assert hashlib.sha256((Path('models') / model / name).read_bytes()).hexdigest() == expected
    manifest = json.loads((RUN / 'downloads.json').read_text())
    for item in manifest['files']:
        assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest() == item['sha256']
    for item in json.loads((RUN / 'semparser_downloads.json').read_text())['files']:
        assert hashlib.sha256((Path('data/logtag') / f'{item["source"]}_gt.csv').read_bytes()).hexdigest() == item['sha256']
    results = {'protocol_fingerprints_verified': True, 'checkpoint_hashes_verified': True,
               'operational': verify_suite(RUN, load_parts(), TAGS),
               'human': verify_suite(RUN / 'human', load_human_parts(), list(FAMILIES))}
    profiles = list((RUN / 'profiles').glob('*.json')) + list((RUN / 'stream_profiles').glob('*.json'))
    for path in profiles:
        row = json.loads(path.read_text())
        if 'cache_mode' in row:
            counts = np.repeat(row['stream_rows'], len(row['trial_wall_s']))
        else:
            counts = row['timed_records_per_repeat']
        assert np.isclose(np.median(np.array(counts) / row['trial_wall_s']), row['records_per_second'])
        assert np.isclose(np.median(np.array(row['trial_cpu_s']) / counts) * 1000, row['cpu_ms_per_record'])
    results['profiles_reconciled'] = len(profiles)
    cache_checks = []
    for path in sorted((RUN / 'stream_profiles').glob('*_cpu_*.json')):
        row = json.loads(path.read_text())
        method, mode = row['method'], row['cache_mode']
        if mode == 'none':
            continue
        baseline = np.load(RUN / 'stream_predictions' / f'{method}_none_cpu.npz')
        candidate = np.load(RUN / 'stream_predictions' / f'{method}_{mode}_cpu.npz')
        assert baseline.files == candidate.files
        threshold = json.loads((RUN / 'measurements' / f'{method}.json').read_text())['threshold']
        # Prediction archives use one probability array and retain source-row IDs.
        key = 'probabilities'
        assert np.array_equal(baseline['row_ids'], candidate['row_ids'])
        a, b = baseline[key] >= threshold, candidate[key] >= threshold
        agreement = float(np.all(a == b, axis=1).mean())
        if mode == 'exact':
            assert agreement == 1.0
        cache_checks.append({'method': method, 'mode': mode, 'cpu_whole_record_agreement': agreement})
    results['cache_vs_cpu_uncached'] = cache_checks
    (RUN / 'evidence_verification.json').write_text(json.dumps(results, indent=2))
    pairs = [('decoder_selected', 'tfidf_char'), ('decoder_selected', 'minilm'), ('minilm', 'tfidf_char'), ('rules', 'minilm'), ('minilm_descriptions', 'minilm')]
    stats = {'operational': paired_statistics(load_parts(), RUN, pairs, TAGS),
             'human': paired_statistics(load_human_parts(), RUN / 'human',
                        [('decoder_selected', 'tfidf_char'), ('dictionary_rules', 'decoder_selected')], list(FAMILIES))}
    (RUN / 'paired_statistics.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()

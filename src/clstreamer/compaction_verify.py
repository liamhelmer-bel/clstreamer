"""Independent evidence reconciliation; never fits or changes a selected model."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .compaction_study import RAW, RUN, study_frame
from .temporal_data import sha


def binary_scores(y, p, threshold):
    y, pred = np.asarray(y, dtype=bool), np.asarray(p) >= threshold
    tp, tn = int((y & pred).sum()), int((~y & ~pred).sum())
    fp, fn = int((~y & pred).sum()), int((y & ~pred).sum())
    div = lambda a, b: a/b if b else 0.
    return dict(n=len(y), positives=int(y.sum()), prevalence=float(y.mean()),
                accuracy=div(tp+tn, len(y)), macro_f1=(div(2*tp, 2*tp+fp+fn)+div(2*tn, 2*tn+fp+fn))/2,
                average_precision=float(average_precision_score(y, p)), precision=div(tp, tp+fp),
                recall=div(tp, tp+fn), negative_recall=div(tn, tn+fp), false_positives=fp, false_negatives=fn)


def check_data(frame):
    previous = pd.read_csv('results/temporal-20261109/entities.csv', dtype={'first': str, 'last': str})
    entities = pd.read_csv(RUN/'entities.csv', dtype={'first': str, 'last': str})
    fresh = entities[entities.split.eq('confirm')]
    assert len(fresh) == 2000 and not set(fresh.entity) & set(previous.entity)
    old_source = {json.loads(s)['row_id'] for s in open('data/temporal/events.jsonl')}
    fresh_source = {json.loads(s)['row_id'] for s in (RAW/'fresh_events.jsonl').open()}
    assert not fresh_source & old_source
    assert entities.groupby('entity').split.nunique().max() == 1
    bounds = pd.read_csv('data/temporal/bounds.csv', dtype={'first': str, 'last': str})
    window = json.loads(open('results/temporal-20261109/split_audit.json').read())['splits']['reserve']
    pool = bounds[(bounds['first'] >= window['start']) & (bounds['last'] < window['end_exclusive']) & ~bounds.entity.isin(previous.entity)]
    ranked = sorted(pool.entity, key=lambda x: hashlib.sha256(('compaction42:'+x).encode()).hexdigest())[:2000]
    assert set(ranked) == set(fresh.entity)
    original = pd.read_json('results/temporal-20261109/snapshots.jsonl', lines=True)
    old = frame[frame.split.ne('confirm')]
    original = original[original.split.ne('reserve')]
    for column in ['entity', 'row_id', 'seen', 'stage', 'split', 'label', 'evidence_ids']:
        assert old[column].tolist() == original[column].tolist(), column
    phrase_counts = Counter()
    for events in frame.loc[frame.split.eq('train'), 'events']:
        texts = [e['text'] for e in events]
        for size in (2, 3):
            phrase_counts.update(tuple(texts[i:i+size]) for i in range(len(texts)-size+1))
    patterns = sorted((p for p, n in phrase_counts.items() if n >= 5), key=lambda p: (-phrase_counts[p]*sum(map(len, p)), p))[:32]
    book = json.loads((RUN/'codebook.json').read_text())
    assert [list(p) for p in patterns] == book['patterns']
    assert hashlib.sha256(json.dumps(book['patterns'], ensure_ascii=False, separators=(',', ':')).encode()).hexdigest() == book['sha256']
    assert frame.decoder_plain.tolist() == frame.history.tolist()
    canonical = []
    for r in frame.to_dict('records'):
        events = r['events']
        assert [e['row_id'] for e in events] == r['evidence_ids']
        assert len(events) == min(r['seen'], 13)
        assert [e['timestamp'] for e in events] == sorted(e['timestamp'] for e in events)
        assert events[-1]['row_id'] == r['row_id']
        assert all(r['entity'] in e['blocks'] for e in events)
        canonical.append({'entity': r['entity'], 'row_id': r['row_id'], 'split': r['split'], 'stage': r['stage'],
                          'timestamp_seconds': events[-1]['timestamp'], 'evidence_ids': r['evidence_ids']})
    # Retain the registered input unchanged; explicitly repair its mixed timestamp
    # serialization in a derived manifest. Model features use event timestamps.
    pd.DataFrame(canonical).to_json(RUN/'canonical_windows.jsonl', orient='records', lines=True)
    audit_inputs(frame)
    return {'fresh_disjoint_entities': len(fresh), 'eligible_fresh_entities': len(pool),
            'fresh_source_rows': len(fresh_source), 'overlap_previous_source_rows': 0,
            'causal_windows_checked': len(frame), 'train_only_codebook_reproduced': True,
            'timestamp_correction': 'Registered snapshots timestamp mixes pandas milliseconds for reused historical rows with seconds for new rows. Derived canonical_windows.jsonl uses explicit timestamp_seconds from source events. Classifiers/rendering use events, not this manifest timestamp; no model feature changed.'}


def audit_inputs(frame):
    """Record input reuse and actual phrase usage without altering configurations."""
    duplicates = []
    train = frame[frame.split.eq('train')]
    fresh_complete = frame[frame.split.eq('confirm') & frame.stage.eq('complete')]
    for field in ('line', 'bag', 'sequence', 'decoder_plain', 'decoder_repeat', 'decoder_phrase', 'minilm_plain', 'minilm_repeat', 'minilm_phrase'):
        duplicates.append({'field': field, 'train_rows': len(train), 'train_unique_inputs': train[field].nunique(),
                           'fresh_complete_rows': len(fresh_complete), 'fresh_complete_unique_inputs': fresh_complete[field].nunique(),
                           'fresh_complete_inputs_seen_in_train': int(fresh_complete[field].isin(train[field]).sum()),
                           'all_splits_inputs_with_conflicting_labels': int((frame.groupby(field).label.nunique() > 1).sum())})
    (RUN/'input_duplicate_audit.json').write_text(json.dumps({'rows': duplicates,
        'scope': 'Normalized inputs can repeat across independent source rows/entities. Chronological entity split, not unseen-template split. No fitting/configuration change follows this audit.'}, indent=2))
    import re
    usage = []
    for split, part in frame.groupby('split'):
        for family in ('decoder', 'minilm'):
            phrase, repeat = part[f'{family}_phrase'], part[f'{family}_repeat']
            definitions = Counter(p for text in phrase for p in re.findall(r'^P[0-9]+:', text, re.MULTILINE))
            usage.append({'split': split, 'family': family, 'snapshots': len(part),
                          'phrase_text_equals_repeat': int(phrase.eq(repeat).sum()),
                          'snapshots_with_phrase_definitions': int(phrase.str.contains(r'^P[0-9]+:', regex=True, flags=re.MULTILINE).sum()),
                          'definition_occurrences': dict(definitions)})
    (RUN/'codebook_usage.json').write_text(json.dumps(usage, indent=2))


def check_predictions(frame):
    old = frame.split.ne('confirm').to_numpy()
    val = (frame.split.eq('val') & frame.stage.eq('complete')).to_numpy()[old]
    measurements, predictions = {}, {}
    candidate_count = 0
    for path in sorted((RUN/'measurements').glob('*.json')):
        name = path.stem
        m = json.loads(path.read_text())
        p = pd.read_csv(RUN/'predictions'/f'{name}.csv')
        for column in ['entity', 'row_id', 'split', 'stage', 'label']:
            assert p[column].tolist() == frame[column].tolist(), (name, column)
        assert np.array_equal(p.prediction, p.probability >= m['threshold'])
        for (split, stage), part in p.groupby(['split', 'stage']):
            computed = binary_scores(part.label, part.probability, m['threshold'])
            for key, value in computed.items():
                assert np.isclose(value, m['metrics'][f'{split}/{stage}'][key], atol=1e-10), (name, split, stage, key)
        choices_path = RUN/'candidates'/f'{name}.json'
        if choices_path.exists() and name != 'counters':
            choices = json.loads(choices_path.read_text())
            assert len(choices) == 15
            for c in [.1, 1, 10]:
                candidate = np.load(RUN/'candidates'/f'{name}_C{c}.npz')['probability']
                assert len(candidate) == old.sum()
                for choice in [v for v in choices if v['C'] == c]:
                    actual = binary_scores(frame.label.to_numpy()[old][val], candidate[val], choice['threshold'])['macro_f1']
                    assert np.isclose(actual, choice['validation_macro_f1'])
                candidate_count += 1
            best = max(choices, key=lambda choice: choice['validation_macro_f1'])
            assert m['config']['C'] == best['C'] and m['threshold'] == best['threshold']
            selected = np.load(RUN/'candidates'/f'{name}_C{best["C"]}.npz')['probability']
            assert np.allclose(selected, p.probability.to_numpy()[old], atol=1e-14)
        measurements[name], predictions[name] = m, p
    selection = json.loads((RUN/'decoder_selection.json').read_text())
    for mode, entry in selection.items():
        for candidate in entry['candidates']:
            assert np.isclose(candidate['val_f1'], measurements[candidate['name']]['metrics']['val/complete']['macro_f1'])
        high = max(c['val_f1'] for c in entry['candidates'])
        chosen = sorted((c for c in entry['candidates'] if c['val_f1'] >= high-.01), key=lambda c: (c['depth'], -c['val_f1'], c['pooling']))[0]
        assert entry['selected'] == chosen
    return measurements, predictions, candidate_count


def paired_statistics(predictions):
    comparisons = [(f'decoder_{mode}_d6_last', 'decoder_plain_d6_last') for mode in ('repeat', 'phrase')]
    comparisons += [(f'decoder_{mode}_d6_mean', 'decoder_plain_d6_mean') for mode in ('repeat', 'phrase')]
    comparisons += [(f'minilm_{mode}_d0_mean', 'minilm_plain_d0_mean') for mode in ('repeat', 'phrase')]
    comparisons += [('decoder_repeat_d6_last', 'event_sequence'), ('decoder_phrase_d6_last', 'event_sequence')]
    results = []
    for candidate, reference in comparisons:
        a, b = predictions[candidate], predictions[reference]
        ix = (a.split.eq('confirm') & a.stage.eq('complete')).to_numpy()
        y, pa, pb = a.label.to_numpy()[ix], a.prediction.to_numpy()[ix], b.prediction.to_numpy()[ix]
        rng = np.random.default_rng(42)
        differences = []
        for _ in range(1000):
            sample = rng.integers(0, len(y), len(y))
            # Macro F1 only; avoid expensive AP during bootstrap.
            f1 = lambda pred: sum(2*np.sum((y[sample] == k) & (pred[sample] == k))/max(1, np.sum(y[sample] == k)+np.sum(pred[sample] == k)) for k in (0, 1))/2
            differences.append(f1(pa)-f1(pb))
        observed = binary_scores(y, pa, .5)['macro_f1']-binary_scores(y, pb, .5)['macro_f1']
        bounds = np.quantile(differences, [.025, .975]).tolist()
        results.append({'candidate': candidate, 'reference': reference, 'delta_macro_f1': observed,
                        'paired_bootstrap_95pct': bounds, 'within_1point_lower_bound': bounds[0] >= -.01,
                        'changed_decisions': int((pa != pb).sum())})
    (RUN/'paired_statistics.json').write_text(json.dumps({'resamples': 1000, 'seed': 42,
        'unit': 'fresh complete entity, fixed fitted models; same installation, not external validity', 'comparisons': results}, indent=2))


def verify():
    from pathlib import Path
    pinned_models = json.loads(Path('results/temporal-20261109/protocol.json').read_text())['models']
    for model, files in pinned_models.items():
        for filename, digest in files.items():
            assert sha(Path('models')/model/filename) == digest
    for file in ('data_registration.json', 'fit_registration.json', 'selection_lock.json'):
        for path, digest in json.loads((RUN/file).read_text())['sha256'].items():
            assert sha(path) == digest, (file, path)
    receipt = json.loads((RUN/'confirmation_receipt.json').read_text())
    assert receipt['selection_lock_sha256'] == sha(RUN/'selection_lock.json')
    frame = study_frame()
    data = check_data(frame)
    measurements, predictions, candidates = check_predictions(frame)
    assert set(measurements) == set(receipt['methods'])
    paired_statistics(predictions)
    profiles = []
    for item in json.loads((RUN/'profile_manifest.json').read_text()):
        path = RUN/'profiles'/f'{item["method"]}_{item["device"]}.json'
        profile = json.loads(path.read_text())
        assert profile['method'] == item['method'] and profile['device'] == item['device']
        if not item['method'].startswith('codec_'):
            assert profile['live_decision_agreement_fraction'] == 1
        profiles.append(profile)
    assert len({p['workload_sha256'] for p in profiles}) == 1
    sources = list((RUN/'measurements').glob('*.json'))+list((RUN/'predictions').glob('*.csv'))
    sources += list((RUN/'profiles').glob('*.json'))+list(Path('src/clstreamer').glob('compaction*.py'))
    output = {'recorded_utc': datetime.now(timezone.utc).isoformat(), 'data': data,
              'methods_reconciled': len(measurements), 'linear_candidate_probability_arrays_checked': candidates,
              'profiles_reconciled': len(profiles), 'registration_hashes_unchanged': True,
              'sha256': {str(p): sha(p) for p in sources},
              'scope': 'Evidence/invariant reconciliation, not independent model-quality evidence. Tree/Markov metrics checked; their internal grids not independently refitted.'}
    (RUN/'evidence_verification.json').write_text(json.dumps(output, indent=2))
    print(json.dumps({k: v for k, v in output.items() if k != 'sha256'}, indent=2))


if __name__ == '__main__':
    verify()

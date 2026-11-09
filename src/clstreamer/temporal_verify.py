"""Reconcile evidence from committed probabilities and source-row manifests."""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .temporal_data import RAW, RUN, sha


def binary_f1(y, pred):
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp, fp, fn, tn = (y & pred).sum(), (~y & pred).sum(), (y & ~pred).sum(), (~y & ~pred).sum()
    return .5*(2*tp/max(2*tp+fp+fn,1)+2*tn/max(2*tn+fp+fn,1))


def average_precision(y, probability):
    order = np.argsort(-np.asarray(probability),kind='stable')
    p,y = np.asarray(probability)[order],np.asarray(y)[order]
    ends = np.r_[np.flatnonzero(np.diff(p)),len(p)-1]
    positives = np.cumsum(y)[ends]
    recall = positives/y.sum()
    return np.sum(np.diff(np.r_[0,recall])*positives/(ends+1))


def verify():
    protocol = json.loads((RUN/'protocol.json').read_text())
    for path, fingerprint in protocol['fingerprints'].items():
        assert sha(RUN/path) == fingerprint, path
    audit = json.loads((RUN/'audit.json').read_text())
    assert sha(RAW/'HDFS_v1.zip') == audit['archive_sha256']
    for model, files in protocol['models'].items():
        from pathlib import Path
        for path, fingerprint in files.items():
            assert sha(Path('models')/model/path) == fingerprint
    manifest = pd.read_json(RUN/'snapshots.jsonl',lines=True)
    initial_manifest = manifest[manifest.split.ne('reserve')].reset_index(drop=True)
    results = []
    for path in sorted((RUN/'measurements').glob('*.json')):
        record = json.loads(path.read_text())
        pred = pd.read_csv(RUN/'predictions'/f'{path.stem}.csv')
        expected = manifest if record.get('refinement') else initial_manifest
        assert pred[['entity','row_id','split','stage','label']].equals(expected[['entity','row_id','split','stage','label']])
        np.testing.assert_array_equal(pred.prediction, pred.probability >= record['threshold'])
        for (split,stage), part in pred.groupby(['split','stage']):
            saved = record['metrics'][f'{split}/{stage}']
            assert abs(binary_f1(part.label,part.prediction)-saved['macro_f1']) < 1e-12
            assert abs((part.label==part.prediction).mean()-saved['accuracy']) < 1e-12
            assert saved['positives'] == part.label.sum()
            assert abs(average_precision(part.label,part.probability)-saved['average_precision']) < 1e-10
            false_positive = ((part.label==0)&(part.prediction==1)).sum()
            false_negative = ((part.label==1)&(part.prediction==0)).sum()
            assert false_positive == saved['false_positives']
            assert false_negative == saved['false_negatives']
        grid_path = RUN/'candidates'/f'{path.stem}.json'
        if grid_path.exists():
            grid = json.loads(grid_path.read_text())
            if grid and 'C' in grid[0]:
                val = pred.split.eq('val') & pred.stage.eq('complete')
                for candidate in grid:
                    p = np.load(RUN/'candidates'/f"{path.stem}_C{candidate['C']}.npz")['probability']
                    f1 = binary_f1(pred.label[val],p[val]>=candidate['threshold'])
                    assert abs(f1-candidate['validation_macro_f1']) < 1e-12
                selected = max(grid,key=lambda c:c['validation_macro_f1'])
                assert selected['C'] == record['config']['C']
                assert selected['threshold'] == record['threshold']
                saved = np.load(RUN/'candidates'/f"{path.stem}_C{selected['C']}.npz")['probability']
                # pandas writes float32 probabilities to decimal with fewer
                # digits than the binary NPZ. Check native precision and exact
                # decisions rather than demanding float64 decimal agreement.
                np.testing.assert_allclose(saved, pred.probability, rtol=0,
                                           atol=2*np.finfo(saved.dtype).eps)
                np.testing.assert_array_equal(saved>=record['threshold'],pred.prediction)
        results.append(path.stem)
    selection = json.loads((RUN/'decoder_selection.json').read_text())
    best = max(c['val_f1'] for c in selection['candidates'])
    chosen = sorted([c for c in selection['candidates'] if c['val_f1']>=best-.01],
                    key=lambda c:(c['depth'],-c['val_f1'],c['pooling']))[0]
    assert chosen == selection['selected']
    baseline = pd.read_csv(RUN/'predictions/event_sequence.csv').query("split == 'test' and stage == 'complete'")
    rng = np.random.default_rng(42)
    samples = rng.integers(0,len(baseline),(1000,len(baseline)))
    intervals = {}
    for name in results:
        pred = pd.read_csv(RUN/'predictions'/f'{name}.csv').query("split == 'test' and stage == 'complete'")
        y,a,b = pred.label.to_numpy(),pred.prediction.to_numpy(),baseline.prediction.to_numpy()
        difference = [binary_f1(y[i],a[i])-binary_f1(y[i],b[i]) for i in samples]
        intervals[name] = {'macro_f1_difference_vs_event_sequence':binary_f1(y,a)-binary_f1(y,b),
                           'paired_entity_bootstrap_95':np.quantile(difference,[.025,.975]).tolist()}
    (RUN/'paired_statistics.json').write_text(json.dumps({'repeats':1000,'seed':42,'results':intervals,
        'scope':'Completed test traces, one row/entity. Conditional uncertainty on this sampled time window; neither a new dataset nor a guarantee on future installations.'},indent=2))
    reserve_base = pd.read_csv(RUN/'predictions/reserve_event_sequence.csv').query("split == 'reserve' and stage == 'complete'")
    samples = rng.integers(0,len(reserve_base),(1000,len(reserve_base)))
    reserve_intervals = {}
    for name in results:
        pred = pd.read_csv(RUN/'predictions'/f'{name}.csv').query("split == 'reserve' and stage == 'complete'")
        if pred.empty:
            continue
        y,a,b = pred.label.to_numpy(),pred.prediction.to_numpy(),reserve_base.prediction.to_numpy()
        differences = [binary_f1(y[i],a[i])-binary_f1(y[i],b[i]) for i in samples]
        reserve_intervals[name] = {'difference_vs_locked_event_sequence':binary_f1(y,a)-binary_f1(y,b),
                                  'paired_entity_bootstrap_95':np.quantile(differences,[.025,.975]).tolist()}
    (RUN/'reserve_statistics.json').write_text(json.dumps(reserve_intervals,indent=2))
    profiles = [json.loads(path.read_text()) for path in (RUN/'profiles').glob('*.json')]
    assert len(profiles) == 17
    assert all(p['live_decision_agreement_fraction']==1 for p in profiles)
    assert all(len(p['trial_wall_s'])==len(p['trial_cpu_s'])==3 for p in profiles)
    result = {'recorded_utc':datetime.now(timezone.utc).isoformat(),'methods_reconciled':results,
              'fingerprints_checked':len(protocol['fingerprints']),
              'candidate_archives':len(list((RUN/'candidates').glob('*.npz'))),
              'profiles_checked':len(profiles),
              'checks':'Original registration fingerprints and checkpoint/archive content; prediction provenance and decisions, independent NumPy macroF1/accuracy/average-precision and confusion counts, candidate C/threshold scores, decoder selection and paired bootstrap. All17 live profiles exactly reproduce saved decisions on128snapshots.'}
    (RUN/'evidence_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    verify()

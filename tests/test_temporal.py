from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clstreamer.temporal import EntityState, Event, evidence, replay
from clstreamer.temporal_data import normalize
from clstreamer.temporal_snapshots import serialize
from clstreamer.temporal_benchmark import choose_threshold, fit_weights


def event(row, timestamp, *keys):
    return Event(row, timestamp, f'event{row}', tuple(keys))


def test_context_reads_prior_only_and_routes_overlapping_namespaces():
    state = EntityState(max_events=2)
    a = event(1, 0, ('ip', 'a'), ('app', 'x'))
    b = event(2, 1, ('ip', 'b'), ('app', 'x'))
    c = event(3, 2, ('ip', 'a'), ('app', 'x'))
    assert all(not x['events'] for x in state.observe(a).values())
    prior = state.observe(b)
    assert evidence(prior, 'ip') == []
    assert evidence(prior, 'app') == [a]
    prior = state.observe(c)
    assert evidence(prior, 'ip') == [a]
    assert evidence(prior, 'app') == [a, b]
    assert prior['ip', 'a']['seen'] == 1
    assert prior['ip', 'a']['gap'] == 2
    assert c not in evidence(prior, 'app')


def test_capacity_ttl_and_counters_survive_bounded_history():
    state = EntityState(max_contexts=2, max_events=1, ttl=5)
    for i in range(3):
        prior = state.observe(event(i, i, ('ip', 'a')))
    assert prior['ip', 'a']['seen'] == 2
    assert len(prior['ip', 'a']['events']) == 1
    state.observe(event(4, 3, ('ip', 'b')))
    state.observe(event(5, 4, ('ip', 'c')))
    assert ('ip', 'a') not in state.contexts
    assert len(state.contexts) == 2
    prior = state.observe(event(6, 10, ('ip', 'b')))
    assert prior['ip', 'b']['seen'] == 0
    assert state.evictions == 3


def test_out_of_order_arrivals_require_watermark_buffer_and_stable_ties():
    arrivals = [event(1, 2), event(2, 1), event(3, 2)]
    assert [e.row_id for e in replay(arrivals, lateness=2)] == [2, 1, 3]
    with pytest.raises(ValueError):
        list(replay(arrivals))
    state = EntityState()
    state.observe(event(1, 2))
    with pytest.raises(ValueError):
        state.observe(event(2, 1))
    with pytest.raises(ValueError):
        list(replay([], lateness=-1))
    with pytest.raises(ValueError):
        EntityState(max_events=0)


def test_shuffle_preserves_current_and_multiset_without_future_evidence():
    history = [event(i, i) for i in range(1, 10)]
    current = event(11, 11)
    natural = serialize(history, current).splitlines()
    shuffled = serialize(history, current, 'shuffle').splitlines()
    assert natural[-1] == shuffled[-1] == '[now] event11'
    assert Counter(natural) == Counter(shuffled)
    assert natural != shuffled
    assert all('[-' in x for x in shuffled[:-1])


def test_numeric_identity_masking_and_training_weights():
    assert normalize('blk_-123 src 10.1.2.3:99 wrote 456 bytes') == '<BLOCK> src <IP> wrote <N> bytes'
    frame = pd.DataFrame({'entity':['a','a','b']})
    weight = fit_weights(frame)
    assert weight.tolist() == [.5,.5,1]


def test_selection_ignores_test_labels():
    frame = pd.DataFrame({'label':[0,1,0,1], 'split':['val','val','test','test'], 'stage':['complete']*4})
    probability = np.array([.2,.6,.3,.4])
    threshold = choose_threshold(frame, probability)
    frame.loc[frame.split.eq('test'), 'label'] = [1,0]
    assert choose_threshold(frame, probability) == threshold


def test_committed_manifest_is_chronological_group_disjoint_and_causal():
    run = Path('results/temporal-20261109')
    frame = pd.read_csv(run/'entities.csv', dtype={'first':str,'last':str})
    assert frame.entity.is_unique
    windows = json.loads((run/'split_audit.json').read_text())['splits']
    for split, part in frame.groupby('split'):
        assert part['first'].min() >= windows[split]['start']
        assert part['last'].max() < windows[split]['end_exclusive']
    manifest = pd.read_json(run/'snapshots.jsonl',lines=True)
    lookup = manifest.set_index(['entity','stage'])
    assert not lookup.index.duplicated().any()
    for row in manifest.itertuples():
        assert row.evidence_ids[-1] == row.row_id
        assert all(e < row.row_id for e in row.evidence_ids[:-1])
        assert all(e < row.row_id for e in row.wrong_ids[:-1])
        assert len(row.evidence_ids) <= 13
    row_groups = manifest.groupby('row_id').split.nunique()
    assert row_groups.max() == 1
    assert set(manifest.loc[manifest.stage.eq('prefix10'),'seen']) == {10}


def test_stream_uses_shared_predictor_for_separate_keys():
    from clstreamer.temporal_stream import decisions, parse_event
    seen=[]
    def predict(texts):
        seen.extend(texts)
        return [.8]
    events=[parse_event({'row_id':1,'timestamp':0,'text':'first','keys':{'ip':'a','app':'x'}}),
            parse_event({'row_id':2,'timestamp':1,'text':'second','keys':{'ip':'b','app':'x'}})]
    result=list(decisions(events,EntityState(),predict,.5,field='history'))
    assert len(result)==4
    assert result[2]['evidence_ids']==[2]
    assert result[3]['evidence_ids']==[1,2]
    assert seen[2]=='[now] second'
    assert seen[3]=='[-1s] first\n[now] second'
    assert all(r['anomaly'] for r in result)
    line_result=list(decisions(events,EntityState(),predict,.5,field='line'))
    assert all(r['evidence_ids']==[r['row_id']] for r in line_result)

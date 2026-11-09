import json
from dataclasses import replace

import pytest

from clstreamer.compaction import (MODES, codebook_digest, compact_events,
                                  expand_packet, learn_phrases, model_packet)
from clstreamer.temporal import EntityState, Event
from clstreamer.temporal_stream import decisions


def events(texts):
    return [Event(i,100+i*.25,text,(('user','alice'),('ip','10.0.0.1'))) for i,text in enumerate(texts,1)]


@pytest.mark.parametrize('mode',MODES)
def test_roundtrip_and_determinism_preserve_exact_evidence(mode):
    sequence=events(['authentication failed for account <ID>']*4+['success']+['x','y']*3)
    patterns=[['x','y']]
    packet=compact_events(sequence,mode,patterns,('user','alice'))
    serialized=json.dumps(packet,sort_keys=True)
    assert expand_packet(json.loads(serialized))==sequence
    assert json.dumps(compact_events(sequence,mode,patterns,('user','alice')),sort_keys=True)==serialized
    assert packet['metadata']['base_timestamp']==sequence[-1].timestamp
    assert packet['metadata']['rows'][0]['offset_seconds']==-2.5
    if mode=='plain':
        assert '[-2.5s]' in packet['text']
    assert 'alice' not in packet['text'] and '10.0.0.1' not in packet['text']
    assert packet['metadata']['context']==('user','alice')


def test_phrase_codebook_is_train_only_label_free_and_content_keyed():
    training=[events(['long first message','long second message']*4)]*5
    learned=learn_phrases(training)
    assert learned==learn_phrases(training)
    assert all('unseen-secret' not in phrase for phrase in learned)
    assert codebook_digest(learned)!=codebook_digest(learned+[['new','event']])
    heldout=events(['unseen-secret','rare with value <N>'])
    assert expand_packet(compact_events(heldout,'phrase',learned))==heldout


def test_repetitions_and_phrase_program_expand_without_reordering():
    sequence=events(['a sufficiently long repeated event message']*12)
    packet=compact_events(sequence,'repeat')
    assert not packet['fallback']
    assert packet['program']==[{'events':[0],'repeat':12}]
    assert len(packet['text'])<len(compact_events(sequence,'plain')['text'])
    sequence=events(['first long repeated message','second long repeated message']*6)
    packet=compact_events(sequence,'phrase',[['first long repeated message','second long repeated message']])
    assert packet['program']==[{'events':[0,1],'repeat':6}]
    assert 'P1:' in packet['text']
    assert expand_packet(packet)==sequence


def test_token_budget_never_truncates_compact_definitions():
    sequence=events(['long repeated event message']*12)
    tokenizer=lambda text,**kwargs:{'input_ids':list(range(len(text)))}
    packet=model_packet(sequence,'repeat',[],tokenizer,max_tokens=1)
    assert packet['token_fallback']
    assert packet['text']==compact_events(sequence,'plain')['text']
    assert expand_packet(packet)==sequence


def test_invalid_source_order_and_corrupt_program_rejected():
    sequence=events(['a','b'])
    with pytest.raises(ValueError):compact_events(sequence[::-1])
    with pytest.raises(ValueError):compact_events(sequence+[sequence[0]])
    with pytest.raises(ValueError):compact_events([replace(sequence[0],timestamp=float('nan'))])
    with pytest.raises(ValueError):compact_events(sequence,'invalid')
    with pytest.raises(ValueError):compact_events(sequence,'phrase',[['one']])
    packet=compact_events(sequence)
    packet['program'].pop()
    with pytest.raises(ValueError):expand_packet(packet)


def test_stream_trigger_contains_compiled_context_and_metadata():
    source=events(['same long repeated message']*3)
    received=[]
    def classify(texts):
        received.extend(texts)
        return [.9]
    compile_context=lambda history,key:compact_events(history,'repeat',context=key)
    output=list(decisions(source,EntityState(),classify,.5,namespace='user',compile_context=compile_context))
    assert len(output)==3
    assert output[-1]['evidence_ids']==[1,2,3]
    assert output[-1]['anomaly']
    assert output[-1]['representation']['metadata']['context']==('user','alice')
    assert expand_packet(output[-1]['representation'])==source
    assert received[-1]==output[-1]['representation']['text']


def test_stream_rejects_codebook_drift_before_model_loading(tmp_path):
    import argparse
    from clstreamer.temporal_stream import compaction_config
    book = {'patterns': [['first', 'second']], 'sha256': codebook_digest([['first', 'second']])}
    path = tmp_path/'book.json'
    path.write_text(json.dumps(book))
    spec = {'field': 'decoder_phrase', 'transform': None, 'codebook_sha256': book['sha256']}
    args = argparse.Namespace(codebook=str(path))
    assert compaction_config(spec, args, argparse.ArgumentParser()) == ('phrase', book['patterns'])
    spec['codebook_sha256'] = 'different fitted grammar'
    with pytest.raises(SystemExit):
        compaction_config(spec, args, argparse.ArgumentParser())
    spec['codebook_sha256'] = book['sha256']
    book['patterns'] = [['tampered', 'rule']]
    path.write_text(json.dumps(book))
    with pytest.raises(SystemExit):
        compaction_config(spec, args, argparse.ArgumentParser())


def test_stream_rejects_arithmetic_configuration_drift():
    import argparse
    from clstreamer.temporal_stream import stream_predictor
    spec = {'transform': None, 'model_family': 'decoder', 'depth': 6, 'pooling': 'last'}
    args = argparse.Namespace(model=None, pooling='mean', depth=6)
    with pytest.raises(SystemExit):
        stream_predictor(spec, args, argparse.ArgumentParser())

"""Real JSONL stream integration check against archived event-ten predictions."""
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

from clstreamer.compaction_study import RUN, study_frame

frame = study_frame()
row = frame[frame.split.eq('test') & frame.stage.eq('prefix10')].iloc[0]
source = ''.join(json.dumps({'row_id': e['row_id'], 'timestamp': e['timestamp'], 'text': e['text'],
                           'keys': {'block': row.entity}})+'\n' for e in row.events)
receipt = []
for mode in ('plain', 'repeat', 'phrase'):
    method = f'minilm_{mode}_d0_mean'
    command = ['.venv/bin/python', '-m', 'clstreamer.temporal_stream', '--artifact',
               str(RUN/'artifacts'/f'{method}.joblib'), '--namespace', 'block']
    if mode == 'phrase':
        command += ['--codebook', str(RUN/'codebook.json')]
    result = subprocess.run(command, input=source, text=True, capture_output=True, check=True)
    output = [json.loads(s) for s in result.stdout.splitlines()]
    assert len(output) == 10
    last = output[-1]
    expected = pd.read_csv(RUN/'predictions'/f'{method}.csv')
    expected = expected[expected.entity.eq(row.entity) & expected.stage.eq('prefix10')].iloc[0]
    assert last['representation']['text'] == row[f'minilm_{mode}']
    assert last['evidence_ids'] == row.evidence_ids
    assert abs(last['probability']-expected.probability) < .002
    assert int(last['anomaly']) == expected.prediction
    receipt.append({'method': method, 'command': command, 'events': len(output), 'final_row_id': int(row.row_id),
                    'entity': row.entity, 'input_sha256': hashlib.sha256(source.encode()).hexdigest(),
                    'compiled_text_matches': True, 'provenance_matches': True,
                    'probability_error': abs(last['probability']-expected.probability),
                    'decision_matches': True, 'stderr': result.stderr})
(RUN/'streaming_verification.json').write_text(json.dumps(receipt, indent=2))
print('Three real stream modes reproduce archived event-ten inputs and decisions.')

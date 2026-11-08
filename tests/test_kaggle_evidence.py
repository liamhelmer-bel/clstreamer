"""Leakage and evidence integrity invariants for the supplied-log experiment."""
from copy import deepcopy
from pathlib import Path
import tomllib

import pandas as pd
import pytest

from clstreamer.kaggle_data import FIELDS, reserved, serialize, validate_parts
from ontology.validate import validate


def test_serialization_excludes_label_and_identifiers():
    record = {field: 'safe' for field in FIELDS}
    record.update(threat_label='SECRET_LABEL', source_ip='SECRET_IP', timestamp='SECRET_TIME')
    text = serialize(pd.DataFrame([record]))[0]
    assert 'SECRET' not in text
    assert text.endswith('request_path=safe')
    assert serialize(pd.DataFrame([record]), 'path') == ['request_path=safe']


def test_path_reservation_is_stable_and_nontrivial():
    count = sum(reserved(f'/route/{i}') for i in range(1000))
    assert 130 < count < 270


def test_split_validation_rejects_leakage():
    parts = {name: pd.DataFrame([{'row_id': i, 'text': f'input{i}',
                                  'request_path': f'/path{i}', 'timestamp': date}])
             for i, (name, date) in enumerate([('train', '2024-01-01'), ('val', '2024-09-01'),
                                               ('test', '2024-11-01'), ('unseen', '2024-12-01')])}
    validate_parts(parts)
    broken = deepcopy(parts)
    broken['test']['text'] = 'input0'
    with pytest.raises(ValueError, match='Overlapping'):
        validate_parts(broken)
    broken = deepcopy(parts)
    broken['unseen']['request_path'] = '/path0'
    with pytest.raises(ValueError, match='Unseen paths'):
        validate_parts(broken)
    broken = deepcopy(parts)
    broken['val']['timestamp'] = '2023-12-01'
    with pytest.raises(ValueError, match='chronology'):
        validate_parts(broken)


def test_ontology_references_and_paths():
    root = Path(__file__).resolve().parents[1]
    graph = tomllib.loads((root / 'ontology/knowledge.toml').read_text())
    validate(graph, root)
    broken = deepcopy(graph)
    broken['edges'][0]['object'] = 'missing-evidence'
    with pytest.raises(ValueError, match='Unresolved'):
        validate(broken, root)
    broken = deepcopy(graph)
    broken['nodes'][0]['sources'] = ['../polytrader/AGENTS.md']
    with pytest.raises(ValueError, match='external'):
        validate(broken, root)

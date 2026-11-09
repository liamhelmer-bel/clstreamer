import numpy as np
import pandas as pd
import pytest
import torch

from clstreamer.benchmark import selection
from clstreamer.data import grouped_split, http_records, remove_conflicts
from clstreamer.probes import ResidualOOD


def test_groups_cannot_cross_partitions():
    frame = pd.DataFrame([{"text": str(i), "label": i % 2, "group": f"g{i}"}
                          for i in range(100) for _ in range(3)])
    parts = grouped_split(frame, 42)
    assert sum(len(x) for x in parts.values()) == len(frame)
    assert set(parts['train'].group).isdisjoint(parts['test'].group)
    assert set(parts['val'].group).isdisjoint(parts['test'].group)


def test_http_body_is_retained_and_headers_excluded(tmp_path):
    path = tmp_path / 'http.txt'
    path.write_text('POST http://localhost/login HTTP/1.1\nCookie: secret\n\nu=a&pw=1%27\n\n'
                    'GET http://localhost/home HTTP/1.1\nHost: localhost\n\n')
    records = http_records(path, 1)
    assert len(records) == 2
    assert records[0]['text'] == 'POST http://localhost/login u=a&pw=1%27'
    assert 'Cookie' not in records[0]['text']
    assert records[1]['text'] == 'GET http://localhost/home'


def test_conflicting_labels_removed_before_split():
    frame = pd.DataFrame([{'text': 'a', 'label': 0, 'group': 'same'},
                          {'text': 'a', 'label': 1, 'group': 'same'},
                          {'text': 'b', 'label': 0, 'group': 'other'}])
    clean, count = remove_conflicts(frame)
    assert count == 1
    assert clean.text.tolist() == ['b']


def test_subspace_residual_respects_center_and_orthogonality():
    x = np.array([[10, -2, 5], [10, -1, 5], [10, 1, 5], [10, 2, 5]], dtype=float)
    detector = ResidualOOD(1).fit(x)
    assert np.max(detector.score(x)) < 1e-10
    assert detector.score(np.array([[11, 0, 5]]))[0] == pytest.approx(1.)


def test_selection_does_not_always_choose_highest_f1():
    candidates = [{'depth': 6, 'pooling': 'last', 'val_f1': .925},
                  {'depth': 12, 'pooling': 'mean', 'val_f1': .93},
                  {'depth': 30, 'pooling': 'last', 'val_f1': .90}]
    assert selection(candidates)['depth'] == 6


def test_cache_does_not_reuse_features_after_weight_replacement(tmp_path):
    from types import SimpleNamespace
    from clstreamer.features import FeatureCache
    weights = tmp_path / 'weights'
    weights.mkdir()
    checkpoint = weights / 'model.safetensors'
    checkpoint.write_bytes(b'first checkpoint')
    model = torch.nn.Linear(1, 1)
    model.config = SimpleNamespace(to_dict=lambda: {})
    calls = []

    def encode(*args):
        calls.append(True)
        return {(1, 'mean'): np.ones((1, 1))}

    encoder = SimpleNamespace(path=str(weights), model=model, max_length=128,
                              tokenizer=SimpleNamespace(truncation_side='right', padding_side='right'),
                              device='cpu', quantized=False, encode=encode)
    cache = FeatureCache(tmp_path / 'cache')
    cache.extract(encoder, 'sample', ['same text'], [1], ['mean'])
    cache.extract(encoder, 'sample', ['same text'], [1], ['mean'])
    assert len(calls) == 1
    checkpoint.write_bytes(b'other checkpoint')
    cache.extract(encoder, 'sample', ['same text'], [1], ['mean'])
    assert len(calls) == 2
    encoder.tokenizer.truncation_side = 'left'
    cache.extract(encoder, 'sample', ['same text'], [1], ['mean'])
    assert len(calls) == 3


@pytest.mark.parametrize('pooling', ['last', 'mean'])
def test_truncated_model_matches_harvested_features(pooling, tmp_path):
    from pathlib import Path
    from clstreamer.features import FeatureCache, TransformerFeatures
    if not Path('models/smollm2-135m/model.safetensors').exists():
        pytest.skip('Local pretrained checkpoint unavailable')
    encoder = TransformerFeatures('models/smollm2-135m', 'decoder', threads=2)
    texts = ['short log message', 'a longer message about a failed database connection']
    harvested = FeatureCache(tmp_path).extract(encoder, 'fixture', texts, [6], [pooling])[6, pooling]
    encoder.truncate(6)
    live = encoder.single(texts, 6, pooling)
    np.testing.assert_allclose(harvested, live, rtol=1e-5, atol=1e-6)
    # Right-padding must not turn last-token pooling into padding-token pooling.
    separate = np.concatenate([encoder.single([text], 6, pooling) for text in texts])
    np.testing.assert_allclose(live, separate, rtol=1e-4, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU unavailable in this environment')
@pytest.mark.parametrize('kind,path,depth', [('decoder', 'models/smollm2-135m', 6),
                                          ('encoder', 'models/minilm-l6', 0)])
def test_gpu_features_match_cpu(kind, path, depth):
    from pathlib import Path
    from clstreamer.features import TransformerFeatures
    if not Path(path + '/model.safetensors').exists():
        pytest.skip('Local pretrained checkpoint unavailable')
    encoder = TransformerFeatures(path, kind, threads=2)
    if kind == 'decoder':
        encoder.truncate(depth)
        encoder.all_layers = []
    texts = ['database connection failed', 'what is my account balance today',
             'POST http://localhost/login ' + 'user=admin%27&password=secret ' * 40]
    expected = encoder.single(texts, depth, 'mean')
    encoder.model.to('cuda')
    encoder.device = 'cuda'
    actual = encoder.single(texts, depth, 'mean')
    np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=1e-3)

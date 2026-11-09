"""Invariants that protect template isolation, multi-label metrics, and online cache order."""
import numpy as np
import pandas as pd

from clstreamer.logtag_benchmark import multilabel_scores, probabilities
from clstreamer.logtag_data import RUN, TAGS, targets
from clstreamer.logtag_profile import CachedPredictor, cache_key


def test_template_and_message_isolation():
    for path in [RUN / 'rows.csv', RUN / 'human/rows.csv']:
        data = pd.read_csv(path)
        parts = dict(tuple(data.groupby('split')))
        for left, a in parts.items():
            assert a.row_id.is_unique
            for right, b in parts.items():
                if left != right:
                    assert not set(a.group) & set(b.group)
                    assert not set(a.text_sha256) & set(b.text_sha256)
                    assert not set(a.row_id) & set(b.row_id)
        assert not set(parts['train'].source) & set(parts['source_test'].source)


def test_multilabel_metrics_use_template_weights():
    frame = pd.DataFrame({'tags': [[TAGS[0]], [TAGS[0]], [TAGS[1]]], 'group': ['a', 'a', 'b']})
    p = targets(frame).astype(float)
    p[2] = 0
    result = multilabel_scores(frame, p, .5)
    assert result['macro_f1'] == .1
    assert result['template_macro_f1'] == .1
    assert result['exact_match'] == 2 / 3
    assert result['per_tag'][TAGS[1]]['recall'] == 0


def test_cache_deduplicates_misses_and_preserves_order():
    calls = []
    def predict(texts):
        calls.append(texts)
        return np.array([[len(t)] for t in texts], dtype=float)
    cached = CachedPredictor(predict, 'exact')
    assert cached(['aa', 'b', 'aa']).ravel().tolist() == [2, 1, 2]
    assert cached(['b', 'ccc']).ravel().tolist() == [1, 3]
    assert calls == [['aa', 'b'], ['ccc']]
    assert cached.misses == 3


def test_masking_is_an_approximation_not_exact_caching():
    a, b = 'request 10 failed', 'request 11 failed'
    assert cache_key(a, 'numeric') == cache_key(b, 'numeric')
    assert cache_key(a, 'exact') != cache_key(b, 'exact')
    assert cache_key('status 200', 'numeric') == cache_key('status 500', 'numeric')
    # Numeric masking can erase outcome-bearing values; annotation consistency is insufficient.


def test_tree_probability_columns_handle_constant_tags():
    class Head:
        classes_ = [np.array([0]), np.array([1]), np.array([0, 1])]
        def predict_proba(self, x):
            return [np.ones((2, 1)), np.ones((2, 1)), np.array([[.3, .7], [.8, .2]])]
    p = probabilities(Head(), np.zeros((2, 1)))
    np.testing.assert_allclose(p, [[0, 1, .7], [0, 1, .2]])

"""Exploratory tag-description transfer; reused holdouts are not confirmation."""
import json
import time

import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from .features import FeatureCache, TransformerFeatures
from .logtag_benchmark import artifact, record, template_weights
from .logtag_data import RUN, TAGS, load_parts, targets

DESCRIPTIONS = {
    'authentication': ['A user logs in or signs out of an authenticated session.',
                       'Password verification, access permissions, or authentication of a user account.'],
    'network': ['A network connection, socket, client session, or communication channel.',
                'Sending or receiving messages between hosts over a network.'],
    'storage': ['Reading, writing, deleting, or replicating files and data blocks.',
                'A filesystem directory, disk, snapshot, or stored data.'],
    'process': ['A process, worker thread, service, or daemon runs or changes state.',
                'Executing a computational task, coordinating workers, or electing a leader.'],
    'configuration': ['Setting configuration options, environment values, or software parameters.',
                      'A feature is enabled or disabled, or a deprecated setting needs changing.'],
    'resource': ['Memory capacity, allocation, cache sizes, or available resources.',
                 'Hardware initialization and information about processors and devices.'],
    'failure': ['An operation failed, encountered an exception, or could not complete.',
                'An error, rejection, timeout, invalid request, or unavailable connection.'],
    'success': ['An operation successfully completed, succeeded, or returned OK.',
                'A request was accepted, work finished, or data was successfully received.'],
    'start': ['A service, worker, or subsystem is starting or being initialized.',
              'Opening a session, establishing a connection, or beginning an operation.'],
    'stop': ['A service, worker, or process is stopping or shutting down.',
             'Closing a connection, ending a session, terminating, or disconnecting.'],
}


def prototype_prob(features, prototypes):
    # Maximum over two descriptions per tag, then map cosine [-1,1] to [0,1].
    cosine = (features @ prototypes.T).reshape(len(features), len(TAGS), 2).max(2)
    return (cosine + 1) / 2


def main():
    parts = load_parts()
    texts = [t for f in parts.values() for t in f.text]
    encoder = TransformerFeatures('models/minilm-l6', 'encoder', 'cuda', 4, 128)
    features = FeatureCache(RUN / 'cache').extract(encoder, 'encoder', texts, [0], ['mean'])[0, 'mean']
    start = time.perf_counter()
    descriptions = [d for t in TAGS for d in DESCRIPTIONS[t]]
    prototypes = encoder.single(descriptions, 0, 'mean')
    offsets = np.cumsum([0] + [len(f) for f in parts.values()])
    probabilities = {s: prototype_prob(features[offsets[i]:offsets[i + 1]], prototypes)
                     for i, s in enumerate(parts)}
    val_y = targets(parts['val'])
    weights = template_weights(parts['val'])
    # Cosines of short log messages are typically positive; tune on validation only.
    grid = np.arange(.5, .851, .025)
    candidates = [{'threshold': float(t), 'val_f1': float(f1_score(val_y, probabilities['val'] >= t,
                    average='macro', sample_weight=weights, zero_division=0))} for t in grid]
    chosen = max(candidates, key=lambda r: r['val_f1'])
    record('minilm_descriptions', parts, probabilities,
           {**chosen, 'candidates': candidates, 'fit_wall_s': time.perf_counter() - start,
            'note': 'Exploratory description prototype classification, authored after initial results; reused holdouts.'})
    artifact('minilm_descriptions', {'kind': 'prototype', 'path': 'models/minilm-l6', 'depth': 0,
                                    'pooling': 'mean', 'prototypes': prototypes, **chosen})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()

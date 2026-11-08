"""Exploratory HTTP refinements prompted by measured input truncation.

Keep the initial split fixed; choose regularization on validation only. These
post-analysis experiments require a new external holdout before deployment.
"""
import argparse
import gc
import json
import time
from pathlib import Path
from urllib.parse import unquote_plus

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .benchmark import fit_linear, make_sparse
from .evaluation import runtime, scores
from .features import TransformerFeatures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='results/run1')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', default='results/http_refinements.json')
    args = parser.parse_args()
    run = Path(args.run)
    frames = {k: pd.read_json(run / 'splits' / f'csic_{k}.jsonl', lines=True)
              for k in ['train', 'val', 'test']}
    frames['test'] = frames['test'].sample(frac=1, random_state=104)
    initial = json.loads((run / 'results.json').read_text())['datasets']['csic']['rows']
    spec = next(r for r in initial if r['method'] == 'decoder_pooling_refined')
    experiments = [(f'tfidf_{a}', 0, True) for a in ['word', 'char']]
    experiments += [(m, limit, decode) for m in ['decoder', 'minilm']
                    for limit, decode in [(128, True), (256, False), (256, True)]]
    rows = []
    with threadpool_limits(limits=4):
        for method, limit, decode in experiments:
            texts = {k: [unquote_plus(t) if decode else t for t in f.text]
                     for k, f in frames.items()}
            encoder = None
            t0 = time.perf_counter()
            if method.startswith('tfidf'):
                vectorizer = make_sparse(method.removeprefix('tfidf_'))
                x = vectorizer.fit_transform(texts['train'])
                xv = vectorizer.transform(texts['val'])
                head, val_f1 = fit_linear(x, frames['train'].label, xv, frames['val'].label)
                predict = Pipeline([('tfidf', vectorizer), ('head', head)]).predict_proba
                truncated = 0.
            else:
                decoder = method == 'decoder'
                encoder = TransformerFeatures('models/smollm2-135m' if decoder else 'models/minilm-l6',
                                              'decoder' if decoder else 'encoder', args.device,
                                              max_length=limit)
                depth, pooling = (spec['depth'], spec['pooling']) if decoder else (0, 'mean')
                if decoder:
                    encoder.truncate(depth)
                    encoder.all_layers = []
                x = encoder.single(texts['train'], depth, pooling)
                xv = encoder.single(texts['val'], depth, pooling)
                head, val_f1 = fit_linear(x, frames['train'].label, xv, frames['val'].label)
                predict = lambda batch: head.predict_proba(encoder.single(batch, depth, pooling))
                lengths = [len(encoder.tokenizer.encode(t)) for t in texts['test']]
                truncated = float(np.mean(np.asarray(lengths) > limit))
            row = {'method': method, 'max_length': limit, 'url_decode': decode,
                   'device': args.device if encoder else 'cpu', 'val_f1': val_f1,
                   'load_extract_fit_wall_s': time.perf_counter() - t0,
                   'test_truncation_fraction': truncated,
                   **scores(frames['test'].label, predict(texts['test'])),
                   **runtime(predict, texts['test'], sync=encoder.sync if encoder else lambda: None,
                             repeats=5)}
            rows.append(row)
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(rows, indent=2))
            print(json.dumps(row), flush=True)
            del predict, encoder, x, xv, head
            gc.collect()


if __name__ == '__main__':
    main()

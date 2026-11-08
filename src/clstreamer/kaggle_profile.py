"""Fresh-process comparable CPU/GPU inference profiles from raw structured records."""
import argparse
import gc
import json
import pickle
import time

import numpy as np
import pandas as pd
import psutil
import torch
from threadpoolctl import threadpool_limits

from .benchmark import fit_linear
from .evaluation import environment, runtime, scores
from .features import TransformerFeatures
from .kaggle_benchmark import path_prob
from .kaggle_data import FIELDS, RUN, load_parts, serialize


def build_predictor(artifact, parts, args):
    kind = artifact['kind']
    if kind == 'query_lookup':
        def predict_query(rows):
            frame = pd.DataFrame(rows)
            frame['request_path'] = frame.request_path.str.partition('?')[2]
            return path_prob(frame, artifact['mapping'])
        return predict_query, None
    if kind == 'lookup':
        return lambda rows: path_prob(pd.DataFrame(rows), artifact['mapping']), None
    if kind == 'structured':
        return lambda rows: artifact['model'].predict_proba(pd.DataFrame(rows)), None
    if kind == 'text':
        return lambda rows: artifact['model'].predict_proba(serialize(pd.DataFrame(rows), artifact['view'])), None
    encoder = TransformerFeatures(artifact['path'], 'decoder' if args.method.startswith('decoder') else 'encoder',
                                  args.device, args.threads, artifact.get('max_length', 128))
    if args.method.startswith('decoder'):
        encoder.truncate(artifact['depth'])
        encoder.all_layers = []
    if args.int8:
        encoder.quantize()
    if args.bf16:
        encoder.model.to(torch.bfloat16)
    depth, pooling = artifact['depth'], artifact['pooling']
    head = artifact['head']
    if args.int8 or args.bf16:
        # Changed arithmetic requires a matching head, never reuse an FP32 head silently.
        x, xv = [encoder.single(serialize(parts[k], artifact['view']), depth, pooling) for k in ['train', 'val']]
        head, _ = fit_linear(x, parts['train'].label, xv, parts['val'].label)

    def predict(rows):
        texts = serialize(pd.DataFrame(rows), artifact['view'])
        return head.predict_proba(encoder.single(texts, depth, pooling))

    return predict, encoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--int8', action='store_true')
    parser.add_argument('--bf16', action='store_true')
    args = parser.parse_args()
    if args.int8 and (args.device != 'cpu' or args.bf16):
        parser.error('int8 requires CPU FP32 base')
    torch.set_num_threads(args.threads)
    parts = load_parts()
    test = parts['test'].sample(frac=1, random_state=104)
    artifact = pickle.loads((RUN / 'artifacts' / f'{args.method}.pkl').read_bytes())
    baseline_rss = psutil.Process().memory_info().rss / 2**20
    start = time.perf_counter()
    with threadpool_limits(limits=args.threads):
        predict, encoder = build_predictor(artifact, parts, args)
        load_fit_s = time.perf_counter() - start
        records = test[FIELDS].to_dict('records')
        cached_accuracy = encoder is not None and not (args.int8 or args.bf16)
        probabilities = predict(records[:128] if cached_accuracy else records)
        spot = {}
        if cached_accuracy:
            cached = np.load(RUN / 'measurements' / f'{args.method}_predictions.npz')['test_prob']
            expected = cached[test.index.to_numpy()[:128]]
            spot = {'accuracy_source': 'Full 6000-row harvest predictions; fresh inference agreement checked on fixed128.',
                    'spot_argmax_agreement': float(np.mean(expected.argmax(1) == probabilities.argmax(1))),
                    'spot_max_abs_probability_error': float(np.max(np.abs(expected - probabilities)))}
            metrics = scores(parts['test'].label.to_numpy(), cached)
        else:
            metrics = scores(test.label.to_numpy(), probabilities)
        unseen_prob = None
        if args.int8 or args.bf16:
            unseen_prob = predict(parts['unseen'][FIELDS].to_dict('records'))
            metrics.update({f'unseen_{k}': v for k, v in scores(parts['unseen'].label, unseen_prob).items()})
        gc.collect()
        if encoder and args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        perf = runtime(predict, records, sync=encoder.sync if encoder else lambda: None, repeats=5)
        model_mib = encoder.parameter_bytes() / 2**20 if encoder else len(pickle.dumps(artifact)) / 2**20
    variant = 'int8' if args.int8 else ('bf16' if args.bf16 else 'fp32')
    row = {**vars(args), 'variant': variant, 'arithmetic': variant if encoder else 'native', 'environment': environment(args.threads, args.device),
           'baseline_rss_mib': baseline_rss, 'load_fit_wall_s': load_fit_s,
           'model_mib': model_mib, **metrics, **spot, **perf}
    if args.int8 or args.bf16:
        directory = RUN / 'profile_predictions'
        directory.mkdir(exist_ok=True)
        np.savez_compressed(directory / f'{args.method}_{args.device}_{variant}.npz',
                            probabilities=probabilities, labels=test.label.to_numpy(),
                            row_ids=test.row_id.to_numpy(), unseen_probabilities=unseen_prob,
                            unseen_labels=parts['unseen'].label.to_numpy(),
                            unseen_row_ids=parts['unseen'].row_id.to_numpy())
    row['incremental_peak_rss_mib'] = row['process_peak_rss_mib'] - baseline_rss
    if encoder and args.device == 'cuda':
        row['gpu_peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
    directory = RUN / 'profiles'
    directory.mkdir(exist_ok=True)
    (directory / f'{args.method}_{args.device}_{variant}.json').write_text(json.dumps(row, indent=2))
    print(json.dumps({k: v for k, v in row.items() if k != 'environment'}), flush=True)


if __name__ == '__main__':
    main()

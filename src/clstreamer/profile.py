"""Profile one saved configuration in a fresh process to avoid cumulative memory measurements."""
import argparse
import gc
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .benchmark import fit_linear
from .evaluation import environment, runtime, scores
from .features import TransformerFeatures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='results/run1')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--method', choices=['tfidf_word', 'tfidf_char', 'minilm_linear', 'minilm_int8_refit',
                        'minilm_supervised_finetune', 'decoder_pooling_refined', 'decoder_int8_refit',
                        'decoder_full_last'], required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--dtype', choices=['float32', 'bfloat16'], default='float32')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run = Path(args.run)
    result = json.loads((run / 'results.json').read_text())
    rows = result['datasets'][args.dataset]['rows']
    method = 'decoder_pooling_refined' if args.method == 'decoder_int8_refit' else args.method
    if args.method in ['minilm_int8_refit', 'minilm_supervised_finetune']:
        method = 'minilm_linear'
    spec = next(row for row in rows if row['method'] == method)
    parts = {key: pd.read_json(run / 'splits' / f'{args.dataset}_{key}.jsonl', lines=True)
             for key in ['train', 'val', 'test']}
    # A fixed random sample avoids selecting only the first class in source-ordered files.
    test = parts['test'].sample(frac=1, random_state=104)
    baseline_rss = psutil.Process().memory_info().rss / 2**20
    load0 = time.perf_counter()
    encoder = None
    with threadpool_limits(limits=args.threads):
        if args.method.startswith('tfidf'):
            with (run / 'artifacts' / args.dataset / f'{args.method}.pkl').open('rb') as f:
                pipeline = pickle.load(f)
            predict = pipeline.predict_proba
            model_mib = len(pickle.dumps(pipeline)) / 2**20
            head_fit_s = 0.
        else:
            decoder = args.method.startswith('decoder')
            path = 'models/smollm2-135m' if decoder else 'models/minilm-l6'
            encoder = TransformerFeatures(path, 'decoder' if decoder else 'encoder', args.device, args.threads)
            if decoder:
                encoder.truncate(spec['depth'])
                encoder.all_layers = []  # release all discarded blocks before measuring residency
            if args.dtype == 'bfloat16':
                encoder.model.to(torch.bfloat16)
            if args.method.endswith('_int8_refit'):
                encoder.quantize()
            depth, pooling = (spec['depth'], spec['pooling']) if decoder else (0, 'mean')
            if args.method == 'minilm_supervised_finetune':
                checkpoint = torch.load(run / 'artifacts' / args.dataset / 'minilm_finetuned.pt',
                                        map_location=args.device, weights_only=True)
                encoder.model.load_state_dict(checkpoint['encoder'])
                weight = checkpoint['head']['weight'].float().cpu().numpy()
                bias = checkpoint['head']['bias'].float().cpu().numpy()
                predict = lambda texts: softmax(encoder.single(texts, depth, pooling) @ weight.T + bias, axis=1)
                head_fit_s = 0.
                del checkpoint
            elif args.method == 'decoder_pooling_refined' and args.dtype == 'float32':
                with (run / 'artifacts' / args.dataset / 'decoder_head.pkl').open('rb') as f:
                    head = pickle.load(f)['head']
                head_fit_s = 0.
            else:
                x = encoder.single(parts['train'].text.tolist(), depth, pooling)
                xv = encoder.single(parts['val'].text.tolist(), depth, pooling)
                t0 = time.perf_counter()
                head, _ = fit_linear(x, parts['train'].label, xv, parts['val'].label)
                head_fit_s = time.perf_counter() - t0
                del x, xv
            if args.method != 'minilm_supervised_finetune':
                predict = lambda texts: head.predict_proba(encoder.single(texts, depth, pooling))
            model_mib = encoder.parameter_bytes() / 2**20
        load_and_fit_s = time.perf_counter() - load0
        gc.collect()
        load_fit_gpu_peak = None
        if encoder and args.device.startswith('cuda'):
            load_fit_gpu_peak = torch.cuda.max_memory_allocated() / 2**20
            torch.cuda.reset_peak_memory_stats()
        probabilities = predict(test.text.tolist())
        metrics = scores(test.label.to_numpy(), probabilities)
        perf = runtime(predict, test.text.tolist(), sync=encoder.sync if encoder else lambda: None,
                       repeats=args.repeats)
    record = {'dataset': args.dataset, 'method': args.method, 'device': args.device,
              'dtype': args.dtype, 'threads': args.threads, 'model_mib': model_mib,
              'baseline_rss_mib': baseline_rss, 'load_and_fit_wall_s': load_and_fit_s,
              'head_fit_wall_s': head_fit_s, 'environment': environment(args.threads, args.device),
              **metrics, **perf}
    if args.method.startswith('tfidf'):
        record['head_C'] = float(pipeline['head'].C)
    elif args.method != 'minilm_supervised_finetune':
        record['head_C'] = float(head.C)
    record['incremental_peak_rss_mib'] = record['process_peak_rss_mib'] - baseline_rss
    if encoder and args.device.startswith('cuda'):
        record['gpu_peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
        record['gpu_load_fit_peak_allocated_mib'] = load_fit_gpu_peak
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
    print(json.dumps({k: v for k, v in record.items() if k != 'environment'}), flush=True)


if __name__ == '__main__':
    main()

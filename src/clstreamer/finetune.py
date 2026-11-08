"""Supervised MiniLM baseline: initialize from its linear probe, select epochs on validation."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from .benchmark import fit_linear
from .evaluation import environment, runtime, scores
from .features import TransformerFeatures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='results/run1')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    parts = {k: pd.read_json(Path(args.run) / 'splits' / f'{args.dataset}_{k}.jsonl', lines=True)
             for k in ['train', 'val', 'test']}
    encoder = TransformerFeatures('models/minilm-l6', 'encoder', args.device, args.threads)
    head = torch.nn.Linear(encoder.model.config.hidden_size, parts['train'].label.nunique()).to(args.device)
    optimizer = torch.optim.AdamW([{'params': encoder.model.parameters(), 'lr': 2e-5},
                                  {'params': head.parameters(), 'lr': 1e-3}], weight_decay=.01)
    tokenized = encoder.tokenizer(parts['train'].text.tolist(), padding=True, truncation=True,
                                  max_length=128, return_tensors='pt')
    labels = torch.tensor(parts['train'].label.to_numpy(), dtype=torch.long, device=args.device)
    rng = np.random.default_rng(42)
    history, best_score, best = [], -1., None

    def predict(texts):
        h = encoder.single(texts, 0, 'mean')
        with torch.inference_mode():
            return head(torch.tensor(h, device=args.device)).softmax(-1).cpu().numpy()

    encoder.sync()
    t0, c0 = time.perf_counter(), time.process_time()
    with threadpool_limits(limits=args.threads):
        # A probe initialization gives fine-tuning a strong starting point;
        # epoch zero remains eligible if small-data updates hurt validation.
        x = encoder.single(parts['train'].text.tolist(), 0, 'mean')
        xv = encoder.single(parts['val'].text.tolist(), 0, 'mean')
        linear, initial_f1 = fit_linear(x, parts['train'].label, xv, parts['val'].label)
        weight, bias = linear.coef_, linear.intercept_
        if len(weight) == 1:
            weight = np.concatenate([np.zeros_like(weight), weight])
            bias = np.r_[0., bias]
        with torch.no_grad():
            head.weight.copy_(torch.tensor(weight, device=args.device, dtype=torch.float32))
            head.bias.copy_(torch.tensor(bias, device=args.device, dtype=torch.float32))
        best_score = initial_f1
        best = (copy.deepcopy(encoder.model.state_dict()), copy.deepcopy(head.state_dict()))
        history.append({'epoch': 0, 'train_loss': None, 'val_macro_f1': initial_f1})
        del x, xv, linear
        for epoch in range(args.epochs):
            encoder.model.train()
            head.train()
            order = rng.permutation(len(labels))
            losses = []
            for start in range(0, len(order), 16):
                ids = order[start:start + 16]
                batch = {key: value[ids].to(args.device) for key, value in tokenized.items()}
                optimizer.zero_grad(set_to_none=True)
                hidden = encoder.model(**batch).last_hidden_state
                mask = batch['attention_mask'].unsqueeze(-1)
                pooled = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)
                loss = torch.nn.functional.cross_entropy(head(pooled), labels[ids])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(encoder.model.parameters()) + list(head.parameters()), 1.)
                optimizer.step()
                losses.append(loss.item())
            encoder.model.eval()
            head.eval()
            val = predict(parts['val'].text.tolist())
            score = f1_score(parts['val'].label, val.argmax(1), average='macro')
            history.append({'epoch': epoch + 1, 'train_loss': float(np.mean(losses)), 'val_macro_f1': float(score)})
            if score > best_score:
                best_score = score
                best = (copy.deepcopy(encoder.model.state_dict()), copy.deepcopy(head.state_dict()))
            print(json.dumps({'dataset': args.dataset, **history[-1]}), flush=True)
        encoder.sync()
        fit_wall, fit_cpu = time.perf_counter() - t0, time.process_time() - c0
        encoder.model.load_state_dict(best[0])
        head.load_state_dict(best[1])
        del best, optimizer
        test = parts['test'].sample(frac=1, random_state=104)
        probabilities = predict(test.text.tolist())
        result = {'dataset': args.dataset, 'method': 'minilm_supervised_finetune',
                  'device': args.device, 'threads': args.threads, 'history': history,
                  'fit_wall_s': fit_wall, 'fit_cpu_s': fit_cpu, 'val_f1': float(best_score),
                  'initialization': 'linear_probe',
                  'selected_epoch': max(history, key=lambda r: r['val_macro_f1'])['epoch'],
                  **scores(test.label.to_numpy(), probabilities),
                  **runtime(predict, test.text.tolist(), sync=encoder.sync, repeats=5),
                  'environment': environment(args.threads, args.device)}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    torch.save({'encoder': encoder.model.state_dict(), 'head': head.state_dict()},
               Path(args.run) / 'artifacts' / args.dataset / 'minilm_finetuned.pt')
    print(json.dumps({k: v for k, v in result.items() if k not in ['environment', 'history']}), flush=True)


if __name__ == '__main__':
    main()

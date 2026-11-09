"""Multi-label pilots with identical splits, validation selection, and retained candidates."""
import argparse
import gc
import json
import re
import time

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .benchmark import make_sparse, selection
from .evaluation import environment
from .features import FeatureCache, TransformerFeatures
from .kaggle_benchmark import save_artifact
from .logtag_data import RUN, TAGS, load_parts, targets

C_GRID = [.1, 1, 10, 100]
THRESHOLDS = [.2, .35, .5, .65]
DEPTHS = [6, 12, 18, 24, 30]
RULES = {
    'authentication': r'auth|password|\buser\b|\buid\b|\beuid\b|\blogin\b|\bpam\b|\bacls?\b|permissions',
    'network': r'connect|socket|\bport\b|\bpeer\b|\bclient\b|\bftp\b|\bssh\b|\bsnmp\b|netlink|netfilter|protocol family|remoting|loopback|network|transfer|\bsrc\b|\bdest\b',
    'storage': r'\bblock\b|blk_|\bfile\b|directory|snapshot|\bdisk\b|\bhdfs\b|\brdd_|broadcast|stored|dquot|invalidset',
    'process': r'\btask\b|\bthread\b|\bworker|\bdaemon\b|\bexecutor\b|\bprocess|\bstage\b|startup|shutdown|syslog|klogd|quorum|election|following|leading|looking|\bservice\b',
    'configuration': r'\bset to\b|config|deprecated|\bacls?\b|permissions|disabled|enabled|command line|parameters|environment|\bversion\b|permissive',
    'resource': r'memory|\bcpu\b|\bram\b|\bpages\b|\bcache\b|\bzone\b|bios|\bpci\b|\bacpi\b|\bfpu\b|\bdma\b|\busb|\bcapacity\b|highmem|lowmem|\bprocessor\b|\bclock\b|\bdevice\b',
    'failure': r'fail|error|exception|forbidden|invalid user|user unknown|couldn.t|cannot|can.t|not connected|broken|reset by peer|timed? out|time out|timeout.*exceeded|too many|abnormally|no .*entries',
    'success': r'success|succeeded|\bok\b|\baccepted\b|\bestablished\b|\bserved\b|\breceived block\b|\bfinished\b|\bcommitted\b|\bcreated\b|\bsaved\b',
    'start': r'start|initializ|\binit\b|connecting|establish new|renew session|session opened|accepted socket|established session|bringing up|created|register blockmanager',
    'stop': r'closed|disconnect|terminat|shutdown|shutting down|goodbye|leaving thread|interrupting|exited|removing device|expiring session|dropping the connection',
}


def rule_prob(texts):
    return np.array([[float(bool(re.search(RULES[t], x, re.I))) for t in TAGS] for x in texts])


def template_weights(frame):
    return 1 / frame.groupby('group').group.transform('size').to_numpy()


def multilabel_scores(frame, probability, threshold, tag_names=TAGS):
    y = targets(frame) if tag_names == TAGS else np.stack(frame.target)
    pred = probability >= threshold
    weights = template_weights(frame)
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, zero_division=0)
    return {'exact_match': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
            'micro_f1': float(f1_score(y, pred, average='micro', zero_division=0)),
            'template_macro_f1': float(f1_score(y, pred, average='macro', sample_weight=weights, zero_division=0)),
            'per_tag': {t: {'precision': float(p), 'recall': float(r), 'f1': float(f),
                            'positive_rows': int(s), 'prevalence': float(s / len(y))}
                        for t, p, r, f, s in zip(tag_names, precision, recall, f1, support)},
            'rows': len(y), 'templates': int(frame.group.nunique())}


def choose_head(x, y, xv, val, tag_names=TAGS, model_kind='linear'):
    candidates = []
    yv = targets(val) if tag_names == TAGS else np.stack(val.target)
    weights = template_weights(val)
    for c in C_GRID if model_kind == 'linear' else [6, None]:
        if model_kind == 'linear':
            head = OneVsRestClassifier(LogisticRegression(C=c, max_iter=1000, solver='lbfgs'))
        else:
            head = ExtraTreesClassifier(n_estimators=100, max_depth=c, random_state=42, n_jobs=4)
        head.fit(x, y)
        prob = probabilities(head, xv)
        for threshold in THRESHOLDS:
            score = f1_score(yv, prob >= threshold, average='macro', sample_weight=weights, zero_division=0)
            candidates.append({'C_or_depth': c, 'threshold': threshold, 'val_f1': float(score), 'head': head})
    best = max(candidates, key=lambda r: r['val_f1'])
    return best, candidates


def probabilities(head, x):
    result = head.predict_proba(x)
    if isinstance(result, list):
        return np.stack([p[:, list(c).index(1)] if 1 in c else np.zeros(len(p))
                         for p, c in zip(result, head.classes_)], axis=1)
    return result


def record(name, parts, probs, metadata, out=RUN, tag_names=TAGS):
    directory = out / 'measurements'
    directory.mkdir(exist_ok=True)
    rows = {s: multilabel_scores(parts[s], prob, metadata['threshold'], tag_names)
            for s, prob in probs.items()}
    (directory / f'{name}.json').write_text(json.dumps({'method': name, **metadata, 'scores': rows}, indent=2))
    np.savez_compressed(directory / f'{name}.npz',
                        **{s: p for s, p in probs.items()})
    print(name, json.dumps({s: {k: r[k] for k in ['macro_f1', 'template_macro_f1', 'exact_match']}
                                  for s, r in rows.items()}), flush=True)


def artifact(name, value, out=RUN):
    save_artifact(name, value, out)


def baseline_runs(parts, out=RUN, tag_names=TAGS):
    train, val = parts['train'], parts['val']
    y = targets(train) if tag_names == TAGS else np.stack(train.target)
    prior = y.mean(0)
    # The per-label majority decision is fixed at .5, with no validation tuning.
    record('majority', parts, {s: np.tile(prior, (len(f), 1)) for s, f in parts.items()},
           {'threshold': .5}, out, tag_names)
    if tag_names == TAGS:
        record('rules', parts, {s: rule_prob(f.text) for s, f in parts.items()},
               {'threshold': .5, 'note': 'Author-written, inventory-informed rules frozen before model fitting; not blind induction.'}, out)
        artifact('rules', {'kind': 'rules', 'threshold': .5}, out)
    else:
        from .logtag_human import human_rule_prob
        record('dictionary_rules', parts, {s: np.asarray(human_rule_prob(f.text)) for s, f in parts.items()},
               {'threshold': .5, 'note': 'Fixed concept-family dictionary applied to raw content, without human spans.'}, out, tag_names)
    for analyzer in ['word', 'char']:
        start = time.perf_counter()
        vectorizer = make_sparse(analyzer)
        x = vectorizer.fit_transform(train.text)
        xv = vectorizer.transform(val.text)
        chosen, grid = choose_head(x, y, xv, val, tag_names)
        pipeline = Pipeline([('vectorizer', vectorizer), ('head', chosen['head'])])
        artifact(f'tfidf_{analyzer}', {'kind': 'text', 'model': pipeline, 'threshold': chosen['threshold']}, out)
        record(f'tfidf_{analyzer}', parts, {s: pipeline.predict_proba(f.text) for s, f in parts.items()},
               {k: v for k, v in chosen.items() if k != 'head'} | {'fit_wall_s': time.perf_counter() - start,
                'candidates': [{k: v for k, v in c.items() if k != 'head'} for c in grid]}, out, tag_names)
        # Preserve probabilities for every C, not just the validation winner.
        for i, c in enumerate(C_GRID):
            candidate = grid[i * len(THRESHOLDS)]
            np.savez_compressed(out / 'measurements' / f'grid_{analyzer}_C{c}.npz',
                **{s: probabilities(candidate['head'], vectorizer.transform(f.text)) for s, f in parts.items()})
        if analyzer == 'char':
            shuffled = y[np.random.default_rng(42).permutation(len(y))]
            control, control_grid = choose_head(x, shuffled, xv, val, tag_names)
            record('shuffled_control', parts,
                   {s: probabilities(control['head'], vectorizer.transform(f.text)) for s, f in parts.items()},
                   {k: v for k, v in control.items() if k != 'head'}, out, tag_names)
            for candidate in control_grid[::len(THRESHOLDS)]:
                np.savez_compressed(out / 'measurements' / f'grid_shuffled_C{candidate["C_or_depth"]}.npz',
                    **{s: probabilities(candidate['head'], vectorizer.transform(f.text)) for s, f in parts.items()})
            (out / 'shuffled_sweep.json').write_text(json.dumps(
                [{k: v for k, v in c.items() if k != 'head'} for c in control_grid], indent=2))
        if analyzer == 'word':
            chosen_tree, trees = choose_head(x, y, xv, val, tag_names, 'tree')
            model = Pipeline([('vectorizer', vectorizer), ('head', chosen_tree['head'])])
            artifact('word_extra_trees', {'kind': 'tree', 'model': model, 'threshold': chosen_tree['threshold']}, out)
            record('word_extra_trees', parts,
                   {s: probabilities(chosen_tree['head'], vectorizer.transform(f.text)) for s, f in parts.items()},
                   {k: v for k, v in chosen_tree.items() if k != 'head'}, out, tag_names)
            for c in trees[::len(THRESHOLDS)]:
                np.savez_compressed(out / 'measurements' / f'grid_tree_{c["C_or_depth"]}.npz',
                    **{s: probabilities(c['head'], vectorizer.transform(f.text)) for s, f in parts.items()})


def neural_runs(parts, device, out=RUN, tag_names=TAGS):
    all_texts = [t for f in parts.values() for t in f.text]
    offsets = np.cumsum([0] + [len(f) for f in parts.values()])
    y = targets(parts['train']) if tag_names == TAGS else np.stack(parts['train'].target)
    for kind, path, depths, poolings in [('encoder', 'models/minilm-l6', [0], ['mean']),
                                        ('decoder', 'models/smollm2-135m', DEPTHS, ['last', 'mean'])]:
        start = time.perf_counter()
        encoder = TransformerFeatures(path, kind, device, 4, 128)
        lengths = encoder.tokenizer(all_texts, truncation=False, add_special_tokens=True)['input_ids']
        token_audit = {'max_tokens': max(map(len, lengths)),
                       'truncated_rows': sum(len(x) > 128 for x in lengths), 'rows': len(lengths)}
        cache = FeatureCache(out / 'cache')
        values = cache.extract(encoder, kind, all_texts, depths, poolings)
        encoder.sync()
        harvest_s = time.perf_counter() - start
        candidates, sweep = [], []
        start = time.perf_counter()
        for (depth, pooling), x in values.items():
            chosen, grid = choose_head(x[:offsets[1]], y, x[offsets[1]:offsets[2]], parts['val'], tag_names)
            candidate = {**chosen, 'depth': depth, 'pooling': pooling}
            candidates.append(candidate)
            sweep.extend([{k: v for k, v in g.items() if k != 'head'} | {'depth': depth, 'pooling': pooling} for g in grid])
            for i, c in enumerate(C_GRID):
                h = grid[i * len(THRESHOLDS)]['head']
                np.savez_compressed(out / 'measurements' / f'grid_{kind}_{depth}_{pooling}_C{c}.npz',
                    **{s: probabilities(h, x[offsets[j]:offsets[j + 1]]) for j, s in enumerate(parts)})
        search_s = time.perf_counter() - start
        (out / f'{kind}_sweep.json').write_text(json.dumps(sweep, indent=2))
        if kind == 'encoder':
            methods = [('minilm', candidates[0])]
        else:
            methods = [('decoder_full', next(c for c in candidates if c['depth'] == 30 and c['pooling'] == 'last')),
                       ('decoder_selected', selection(candidates))]
        for name, chosen in methods:
            depth, pooling = chosen['depth'], chosen['pooling']
            x = values[depth, pooling]
            metadata = {k: v for k, v in chosen.items() if k != 'head'}
            metadata.update(harvest_load_or_cache_wall_s=harvest_s, head_search_wall_s=search_s, token_audit=token_audit)
            record(name, parts, {s: probabilities(chosen['head'], x[offsets[j]:offsets[j + 1]])
                                  for j, s in enumerate(parts)}, metadata, out, tag_names)
            artifact(name, {'kind': kind, 'path': path, **chosen, 'max_length': 128}, out)
        del encoder, values, candidates
        gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['baselines', 'neural'])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--suite', choices=['operational', 'human'], default='operational')
    args = parser.parse_args()
    parts, out, names = load_parts(), RUN, TAGS
    if args.suite == 'human':
        from .logtag_human import load_human_parts, FAMILIES
        parts, out, names = load_human_parts(), RUN / 'human', list(FAMILIES)
    with threadpool_limits(limits=4):
        if args.stage == 'baselines':
            baseline_runs(parts, out, names)
        else:
            neural_runs(parts, args.device, out, names)
    (out / f'environment_{args.stage}.json').write_text(json.dumps(environment(4, args.device), indent=2))


if __name__ == '__main__':
    main()

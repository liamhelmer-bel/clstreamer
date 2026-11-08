"""Generate the supplied-log report and paired statistics from saved evidence."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from clstreamer.kaggle_data import RUN, load_parts


def macro_f1(confusion):
    diagonal = np.diagonal(confusion, axis1=-2, axis2=-1)
    denominator = confusion.sum(axis=-1) + confusion.sum(axis=-2)
    return np.divide(2 * diagonal, denominator, out=np.zeros_like(diagonal, dtype=float),
                     where=denominator != 0).mean(axis=-1)


def paired_interval(y, a, b, groups):
    _, group = np.unique(groups, return_inverse=True)
    size = int(group.max()) + 1
    ca, cb = np.zeros((size, 3, 3)), np.zeros((size, 3, 3))
    np.add.at(ca, (group, y, a.argmax(1)), 1)
    np.add.at(cb, (group, y, b.argmax(1)), 1)
    rng, deltas = np.random.default_rng(42), []
    for _ in range(5):
        weights = rng.multinomial(size, np.full(size, 1 / size), size=200)
        da = macro_f1((weights @ ca.reshape(size, 9)).reshape(-1, 3, 3))
        db = macro_f1((weights @ cb.reshape(size, 9)).reshape(-1, 3, 3))
        deltas.extend(da - db)
    return np.quantile(deltas, [.025, .975]).tolist()


def paired_statistics(parts):
    rows = []
    for opponent in ['tfidf_char', 'minilm', 'decoder_full_last']:
        a = np.load(RUN / 'measurements/decoder_refined_predictions.npz')
        b = np.load(RUN / f'measurements/{opponent}_predictions.npz')
        for split in ['test', 'unseen']:
            y = parts[split].label.to_numpy()
            pa, pb = a[f'{split}_prob'], b[f'{split}_prob']
            rows.append({'comparison': f'decoder_refined minus {opponent}', 'split': split,
                         'paired_row_delta_f1_ci95': paired_interval(y, pa, pb, np.arange(len(y))),
                         'paired_path_cluster_delta_f1_ci95': paired_interval(y, pa, pb, parts[split].request_path),
                         'note': '1000 replicates, seed 42; conditional on this synthetic pattern inventory, not unseen attack-family uncertainty.'})
    (RUN / 'paired_statistics.json').write_text(json.dumps(rows, indent=2))
    return rows


def performance_plot(profiles, metrics):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    methods = ['query_lookup', 'tfidf_char', 'minilm', 'decoder_full_last', 'decoder_refined', 'decoder_initial_path']
    colors = plt.get_cmap('tab10').colors
    for ax, split in zip(axes, ['test', 'unseen']):
        for color, method in zip(colors, methods):
            profile = profiles[(profiles.method == method) & (profiles.device == 'cpu') & (profiles.variant == 'fp32')]
            if profile.empty:
                continue
            row = metrics[(metrics.method == method) & (metrics.split == split)].iloc[0]
            x, y = float(profile.iloc[0].records_per_second), float(row.macro_f1)
            ax.scatter(x, y, color=color, s=65, label=method)
        ax.set(xscale='log', xlabel='CPU records / second, raw input through prediction',
               ylabel='Macro F1', ylim=(0, 1.04), title='Chronological test' if split == 'test' else 'Reserved-path stress test')
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=8, loc='lower left')
    fig.suptitle('Cyber logs: accuracy and inference cost measure different advantages')
    fig.tight_layout()
    fig.savefig(RUN / 'comparison.png', dpi=180)
    plt.close(fig)


def main():
    parts = load_parts()
    records = sum([json.loads(p.read_text()) for p in sorted((RUN / 'measurements').glob('*.json'))], [])
    metrics = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in records])
    metrics.to_csv(RUN / 'comparison.csv', index=False)
    raw_profiles = [json.loads(p.read_text()) for p in sorted((RUN / 'profiles').glob('*.json'))]
    profiles = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in raw_profiles])
    profiles.to_csv(RUN / 'performance.csv', index=False)
    stats = paired_statistics(parts)
    performance_plot(profiles, metrics)
    selected = next(r for r in records if r['method'] == 'decoder_refined' and r['split'] == 'test')
    methods = ['majority', 'path_lookup', 'tfidf_word', 'tfidf_char', 'onehot_linear', 'decision_tree',
               'extra_trees', 'hist_gradient_boosting', 'minilm', 'decoder_full_last', 'decoder_initial',
               'decoder_refined', 'decoder_lowrank4', 'no_path_control', 'shuffled_labels_control', 'query_lookup']
    lines = ['# Supplied cybersecurity logs: decoder versus existing techniques', '',
        'The new data gives the decoder a **specific generalization advantage over generic lexical and encoder baselines**, '
        'but it does **not** establish an advantage over a simple task-specific rule. '
        'The validation-selected 24-block decoder gets 100% macro F1 on reserved request paths, versus 84.30% for character TF–IDF '
        'and 61.78% for frozen MiniLM. On familiar paths, character TF–IDF is better: 99.80% versus 98.41% macro F1. '
        'A query-suffix lookup learned entirely from the same training labels gets 100% on both sets.', '',
        'This follows the [original three-task comparison](../REPORT.md), which already benchmarked TF–IDF, '
        'MiniLM and supervised MiniLM fine-tuning and found no general decoder advantage. '
        'These are measured local experiments, not published benchmark scores.', '',
        '## What was tested', '',
        'The archive contains **6,000,000 rows**, 874,358,689 uncompressed bytes, covering Jan 1–Dec 30, 2024. '
        'Labels: 5,517,611 benign (91.96%), 360,883 suspicious (6.01%), 121,506 malicious (2.03%). '
        'No missing fields. It has only **228 paths, 12 query suffixes, five user agents and seven protocols**. '
        'Every path has a single label across the whole archive. More strongly, every query suffix has a single label: '
        'empty is benign; `admin`, `backup.sql`, `login`, `phpmyadmin` and the traversal suffix are suspicious; '
        '`/etc/passwd`, `DROP TABLE`, `UNION SELECT`, `hydra`, `nmap`, `sqlmap` are malicious. '
        'These observations strongly suggest synthetic label rules; real attack ground truth was not independently verified.', '',
        'Training uses 800 examples per class (2,400 total) from Jan–Aug, validation 3,000 natural-prevalence rows '
        'from Sep–Oct, chronological test 6,000 rows from Nov–Dec. A deterministic SHA256(path) modulo-five reservation '
        'excludes a subset of paths from training and validation; a separate 3,000-row Nov–Dec stress sample uses these paths. '
        'Chronological test has 5,488/400/112 benign/suspicious/malicious rows; reserved test has 2,841/62/97. '
        'The different class mixes make cross-split F1 changes unsuitable as direct robustness estimates; compare methods within a split.', '',
        'Input fields: protocol, action, log type, transferred bytes, user agent and path. Label, timestamp and IP addresses '
        'are excluded. `action` may be post-decision in real use. Compact variants use path only. Exact serialized duplicates '
        'are removed within and across splits before fitting. The initial preparation correctly rejected overlaps and was fixed '
        'before any fit; see the [correction receipt](evidence_corrections.json). '
        'The stress split has 39 unique reserved paths, but shares query tokens with training. **It is not a new attack-family test.**', '',
        'All ordinary models use the same training rows. TF–IDF is word 1–2 or character 3–5 grams with 40k maximum features; '
        'onehot linear/tree models use the same structured fields. Trees select among depths 3/6/unlimited, ExtraTrees uses '
        '100 trees and depth 10/unlimited, histogram gradient boosting uses 100 iterations and depth 3/6. '
        'MiniLM and SmolLM2-135M are frozen FP32 with max length 128; neither full-field tokenizer truncates any sampled input. '
        'C in {0.1,1,10,100}, decoder depth 6/12/18/24/30 and last/mean pooling use validation macro F1 only. '
        f"The selected decoder is depth {selected['depth']}, {selected['pooling']} pooling, C={selected['C']:g}, "
        f"validation F1 {selected['val_f1']:.6f}. The shallowest depth within one point of the best is selected. "
        'The complete [registered protocol](protocol.json) and [audit/split IDs/hashes](data_audit.json) are retained.', '',
        '## Accuracy against established methods', '',
        '| Method | Chronological accuracy | Chronological macro F1 | Reserved-path accuracy | Reserved-path macro F1 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for method in methods:
        rows = metrics[metrics.method == method].set_index('split')
        a, b = rows.loc['test'], rows.loc['unseen']
        lines.append(f'| {method} | {a.accuracy:.2%} | {a.macro_f1:.2%} | {b.accuracy:.2%} | {b.macro_f1:.2%} |')
    lines += ['', 'The query lookup is an **exploratory, audit-inspired feature engineering baseline**, registered '
        'separately before fitting. It maps the substring after `?` to its training-majority label; unknown suffixes default '
        'to benign. All 12 suffixes occur in training. The mapping uses training labels and does not hardcode threat words. '
        'The full-data audit confirmed its sufficiency before the test, so treat it as evidence that the dataset is simple, '
        'not a blind discovery of a real detection rule. Exact full-path lookup cannot generalize to reserved paths.', '',
        'The shuffled-label control and no-path tree are retained, including their poor results. '
        'Majority accuracy exceeds 91%, showing why accuracy alone is misleading. '
        'All per-class precision/recall/F1, confusion matrices and log loss are in '
        '[measurements/](measurements/); per-row predictions and split row IDs permit independent checks.', '',
        '## Speed, CPU and memory', '',
        'Fresh process per method, four CPU threads, raw-record input, inference batch 32, fixed shuffled 128-row workload, '
        'five trials of at least 0.2 s each and 32 singleton latency samples. Includes DataFrame/field serialization, '
        'tokenization, pooling and classification; excludes loading and training. Non-neural models get raw fields directly. '
        'The host also runs unrelated workloads; raw timings and load averages are retained. '
        'Conventional pipelines use their native fitted numeric types. CPU% is relative to one core; CPU milliseconds are summed process CPU time, not energy.', '',
        '| Method / arithmetic | Device | Records/s | CPU ms/record | CPU % | Single p50 / p95 ms | Model MiB | Warm peak RSS MiB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for _, r in profiles.iterrows():
        lines.append(f'| {r.method} / {r.arithmetic} | {r.device} | {r.records_per_second:,.1f} | '
                     f'{r.cpu_ms_per_record:.3f} | {r.cpu_percent_one_core:.1f} | {r.single_p50_ms:.3f} / '
                     f'{r.single_p95_ms:.3f} | {r.model_mib:.3f} | {r.process_peak_rss_mib:,.1f} |')
    lines += ['', '![F1 against CPU throughput](comparison.png)', '',
        'RSS is sampled during warm inference, not a lifetime/loading peak. Baseline RSS is after data loading and artifact unpickling; '
        'the Python/scientific/PyTorch harness is included even for lexical methods. Profiles retain baseline and incremental RSS, '
        'which are not minimum standalone deployment requirements. Model MiB is neural parameter storage or conventional serialized artifact size, '
        'not total working memory. No power or energy measurement was made. FP32 neural quality uses full 6,000-row harvest predictions '
        'with fresh 128-row agreement and probability errors retained. Int8/BF16 use matching refitted heads and fresh full 6,000-row chronological plus 3,000-row reserved-path accuracy.', '',
        'Feature harvesting plus model loading took about 26.4 s for MiniLM and 226.9 s for the full-field decoder on ROCm FP32. '
        'These costs are separate from the subsecond ordinary-head fits and warm throughput; cache hits are not cold-training timings. '
        'Conventional `fit_and_predict_wall_s` includes fitting and both evaluation predictions; it is not a pure training timer.', '',
        '## Refinements and smaller training budgets', '',
        '| Variant | Chronological macro F1 | Reserved-path macro F1 |', '| --- | ---: | ---: |']
    for method in ['tfidf_word_360labels', 'tfidf_char_360labels', 'minilm_360labels', 'decoder_refined_360labels',
                   'minilm_360_reselected', 'decoder_360_reselected', 'tfidf_word_path', 'tfidf_char_path',
                   'minilm_path', 'decoder_full_last_path', 'decoder_initial_path', 'decoder_refined_path', 'decoder_lowrank4_path']:
        rows = metrics[metrics.method == method].set_index('split')
        if len(rows):
            lines.append(f"| {method} | {rows.loc['test'].macro_f1:.2%} | {rows.loc['unseen'].macro_f1:.2%} |")
    lines += ['', 'Mean-pooling search selected the same 24-block last-token decoder as the initial search: no gain. '
        'The full 30-block decoder is perfect on familiar paths but worse on reserved paths. '
        'The rank-four head is reported separately and does not automatically improve generalization.', '',
        'With path-only input, the last-token search selected 18 blocks and achieved 100% macro F1 on both sets. '
        'Allowing mean pooling selected 6 blocks within the validation tolerance, but reserved-path F1 fell to 68.76%. '
        'The path-only 30-block and rank-four controls also scored 100% on both sets. These results support a compact-input '
        'cost reduction with 18 blocks; they do not validate the more aggressive 6-block selection. '
        'The 18-block profile was added to measure that registered variant after its accuracy result was observed.', '',
        'The first 360-label decoder head reused the depth selected with 2,400 labels; it is explicitly marked '
        'as a dependent subset experiment. `decoder_360_reselected` independently repeats the original depth/pooling/C '
        'selection using only the nested 120/class training subset and unchanged validation labels. '
        'Validation still has 3,000 labels; these are not 360-total-label studies. Compact inputs and subset studies '
        'reuse previously inspected holdouts and are exploratory. Path-only lexical inputs can fail sharply on held-out '
        'benign paths, despite perfect familiar-path scores: input simplification does not guarantee robustness.', '',
        '| Quantized/refitted variant | Chronological macro F1 | Reserved-path macro F1 |', '| --- | ---: | ---: |']
    for _, r in profiles[profiles.variant != 'fp32'].iterrows():
        lines.append(f'| {r.method} / {r.device} / {r.variant} | {r.macro_f1:.2%} | {r.unseen_macro_f1:.2%} |')
    lines += ['', 'For the selected decoder, CPU int8 increases throughput from about 17 to 46 records/s but '
        'reduces reserved-path macro F1 from 100% to 69.56%, despite head refitting. Parameter storage falls from 432 to 189 MiB, '
        'while warm process RSS rises from about 990 to 1383 MiB in this harness. Quantization does not deliver a useful '
        'accuracy-preserving improvement here, and model-state size is distinct from process memory.', '',
        'ROCm GPU BF16 with a refitted decoder head is a useful operational refinement: 357 records/s, '
        '99.55% chronological macro F1 and 100% reserved-path macro F1. MiniLM BF16 runs 1342 records/s '
        'with 94.80%/61.98% macro F1. The CPU-FP32 to GPU-BF16 speed comparison changes both device and arithmetic. '
        'GPU allocated memory and host RSS are separate counters on this unified-memory host; do not add them.', '',
        '## Uncertainty and the actual advantage', '',
        'The [paired bootstrap receipt](paired_statistics.json) compares the selected decoder against character TF–IDF, '
        'MiniLM and the full decoder. It records both row bootstrap and request-path cluster bootstrap intervals '
        '(1,000 replicates, seed 42). Neither estimates uncertainty over unseen attack families or validates real-world labels.', '',
        '| Selected decoder minus baseline | Split | Paired row 95% interval, F1 points | Paired path-cluster 95% interval, F1 points |',
        '| --- | --- | ---: | ---: |']
    for r in stats:
        a, b = r['paired_row_delta_f1_ci95'], r['paired_path_cluster_delta_f1_ci95']
        lines.append(f"| {r['comparison']} | {r['split']} | {100*a[0]:+.2f} to {100*a[1]:+.2f} | {100*b[0]:+.2f} to {100*b[1]:+.2f} |")
    lines += ['', 'There is now evidence for a decoder benefit **over generic baselines on this reserved-path construction**, '
        'and useful accuracy with a small fitted head. That benefit costs a larger model and more inference work. '
        'There is no advantage over the simple training-derived query lookup on this dataset. '
        'The bounded 12-suffix label grammar, one split/seed and reused exploratory holdouts are the dominant limitations. '
        'The failed 6-block selection also suggests path-disjoint validation for depth selection, tested on a fresh holdout. '
        'The next useful validation would reserve entire query/attack families on independently labeled data, '
        'with a fresh test set and predeclared selection; this experiment has not established that result.', '',
        '## Reproduction and evidence', '',
        'Keep the original `archive.zip` at the repo root and the original pinned local models under `models/`. '
        'Run `bash scripts/run-kaggle.sh` from this repository using its existing CPU and ROCm environments. '
        'The script reproduces this registered run and rewrites its generated files; preserve a copy of an existing '
        'run before rerunning. Changed research protocols must use a new dated experiment, not overwrite this record.', '',
        'Raw archive, sampled input rows, activation caches and trained artifacts are ignored; exact row IDs, content hashes, '
        'predictions, tables and measurements are versioned. See [the ontology](../../ontology/knowledge.toml), '
        '[verification receipt](verification.json), [input/code manifest](manifest.json), [refinement protocol](refinement_protocol.json) '
        'and [evidence corrections](evidence_corrections.json). The ontology records prior negative experiments as well as this study.', '']
    (RUN / 'REPORT.md').write_text('\n'.join(lines))
    print(f'Report generated: {len(records)} predictive rows, {len(profiles)} profiles, {len(stats)} paired comparisons')


if __name__ == '__main__':
    main()

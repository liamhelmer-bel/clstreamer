"""Render the log-tagging study from retained measurements."""
import csv
import json

import numpy as np

from clstreamer.logtag_benchmark import multilabel_scores
from clstreamer.logtag_data import RUN, TAGS, load_parts
from clstreamer.logtag_human import FAMILIES, load_human_parts


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def main():
    text = ['# Realtime semantic log tagging: pilot results',
            'The prototype assigns multiple tags to every message without generating text. '
            'This harder task still provides **no decoder advantage over established techniques**. '
            'MiniLM transfers better than character TF–IDF to held-out applications on the operational proxy task, '
            'while the inventory-informed rules score highest. Exact-message caching reduces inference work; '
            'numeric masking changes predictions and cannot be treated as accuracy preserving.',
            '## Data and evaluation',
            'Operational suite: 12,000 Loghub messages from Apache, OpenSSH, Linux, HDFS, Zookeeper and Spark; '
            '6,297 distinct messages and 251 templates. Tags: authentication, network, storage, process, '
            'configuration, resource, failure, success, start and stop. **These template tags were authored by '
            'the coding assistant, with no independent human review.** They establish a reproducible pilot, '
            'not validated real-world semantic accuracy. Rules and label conventions were informed by the '
            'same template inventory; rules are consequently a strong, informed control rather than a blind benchmark.',
            'Independent check: published SemParser human concept annotations projected through a fixed, '
            'author-defined mapping to identity, network, storage, execution, resource and timing. '
            'Only ground-truth files were used. All 12,000 token sequences align with Loghub raw messages. '
            'This tests entity-role tagging, **not independent validation of the operational tags**. '
            'The two collections overlap; their union contains 16,000 source-row IDs.',
            'Sources: [Loghub](https://github.com/logpai/loghub), '
            '[SemParser](https://github.com/YintongHuo/SemParser). '
            'Immutable revisions, URLs and SHA256 hashes are in [downloads.json](downloads.json) and '
            '[semparser_downloads.json](semparser_downloads.json). Respect upstream academic/research terms '
            'and citation requests when redistributing or extending these datasets.',
            '[The protocol](protocol.json) was saved before fitting. Input is original message Content only. '
            'No source, component, severity, timestamp or gold template reaches the predictor. '
            'Hash-ordered templates split training applications 60/20/20; entire applications form source_test. '
            'Exact text, template hashes and row IDs are disjoint across splits. Training uses at most four '
            'distinct messages per template; other splits use eight. All feature fitting is training-only; '
            'C, threshold, depth and pooling are validation-selected. One split/seed, no chronological claim. '
            'Near-duplicate templates and unknown pretraining exposure remain possible.',
            'Macro F1 below gives each template equal total weight and includes every registered tag, '
            'including absent classes with zero F1. Exact-set accuracy requires every tag on a row to match. '
            'Micro F1, unweighted macro F1 and per-tag precision/recall/prevalence are retained in measurement JSONs.']
    comparison, source_rows = [], []
    for suite, out, parts, names, rule in [
        ('Operational proxy', RUN, load_parts(), TAGS, 'rules'),
        ('Published human concepts', RUN / 'human', load_human_parts(), list(FAMILIES), 'dictionary_rules')]:
        text += ['## ' + suite, table(['Split', 'Rows', 'Templates', 'Sources'],
                    [[s, len(f), f.group.nunique(), ', '.join(sorted(f.source.unique()))] for s, f in parts.items()])]
        methods = ['majority', rule, 'tfidf_word', 'tfidf_char', 'word_extra_trees', 'minilm',
                   'decoder_full', 'decoder_selected', 'shuffled_control']
        if out == RUN:
            methods.append('minilm_descriptions')
        rows = []
        for method in methods:
            data = json.loads((out / 'measurements' / f'{method}.json').read_text())
            a, b = [data['scores'][s] for s in ['template_test', 'source_test']]
            rows.append([method, f'{a["template_macro_f1"]:.3f}', f'{b["template_macro_f1"]:.3f}',
                         f'{a["exact_match"]:.1%}', f'{b["exact_match"]:.1%}'])
            saved = np.load(out / 'measurements' / f'{method}.npz')
            for split, frame in parts.items():
                comparison.append({'suite': suite, 'method': method, 'split': split,
                                   **{k: v for k, v in data['scores'][split].items() if k != 'per_tag'}})
                for source in sorted(frame.source.unique()):
                    mask = (frame.source == source).to_numpy()
                    score = multilabel_scores(frame[mask], saved[split][mask], data['threshold'], names)
                    source_rows.append({'suite': suite, 'method': method, 'split': split, 'source': source,
                                        **{k: v for k, v in score.items() if k != 'per_tag'}})
        text.append(table(['Method', 'Unseen-template F1', 'Held-out-source F1', 'Template exact sets', 'Source exact sets'], rows))
        recalls = [json.loads((out / 'measurements' / f'{m}.json').read_text())['scores']['source_test']['per_tag']
                   for m in [rule, 'minilm', 'decoder_selected']]
        text.append('Held-out-source class support and recall:\n\n' + table(
            ['Tag', 'Positive rows', 'Prevalence', 'Rule recall', 'MiniLM recall', 'Decoder recall'],
            [[tag, recalls[0][tag]['positive_rows'], f'{recalls[0][tag]["prevalence"]:.1%}',
              *[f'{r[tag]["recall"]:.1%}' for r in recalls]] for tag in names]))
    text += ['The operational decoder selected 24 blocks and last-token pooling; the full control uses '
             '30 blocks. The human-concept suite selected all 30 blocks with mean pooling, so it produced '
             'no truncation benefit. Every depth (6/12/18/24/30), both poolings, all four C values and '
             'thresholds are retained, including shuffled-label controls. Neither neural model was fine-tuned.',
             '**Support limitations:** operational source_test has no authentication positives, making its '
             'fixed-ten-tag F1 ceiling 0.9. Human validation has no identity, network or resource positives; '
             'timing has only two training positives and no unseen-template test positives. The registered split was retained '
             'rather than silently repaired after seeing results. This makes threshold/head selection weak '
             'for those labels. A future stratified template split and independent annotation are needed '
             'before drawing broad conclusions about semantic model capability.',
             '## Cost of uncached inference',
             'Fresh processes, four CPU threads, batch 32, FP32 neural inference, 128-message workload, '
             'five repeated trials and 32 singleton latency observations. Includes input preparation, '
             'tokenization, pooling and classification; excludes load, feature harvesting and head training. '
             'CPU: Ryzen AI Max+ 395; GPU: Radeon 8060S/gfx1151 using ROCm 7.2.4. Separate CPU/ROCm '
             'environments and exact versions are retained per profile. This shared host had unrelated load '
             'and is not a controlled energy test. CPU utilization above 100% uses multiple cores. '
             'RSS includes the Python profiling process; model bytes are a different measure. Unified GPU/host '
             'memory must not be added as independent physical allocations. Latencies exclude arrival queues.']
    profiles = [json.loads(p.read_text()) for p in sorted((RUN / 'profiles').glob('*.json'))]
    text.append(table(['Method/device', 'Records/s', 'CPU ms/record', 'CPU %', 'Single p95 ms', 'Batch p95 ms', 'Warm RSS MiB', 'Model MiB'],
        [[r['method'] + '/' + r['device'], f'{r["records_per_second"]:,.1f}', f'{r["cpu_ms_per_record"]:.3f}',
          f'{r["cpu_percent_one_core"]:.0f}', f'{r["single_p95_ms"]:.2f}', f'{r["batch_p95_ms"]:.2f}',
          f'{r["warm_rss_mib"]:.1f}', f'{r["model_mib"]:.1f}'] for r in profiles]))
    text += ['Raw repeated wall/CPU timings, loading costs, environment, spot prediction agreement and peak '
             'RSS are in [profiles/](profiles/). Feature-harvesting/cache costs and head-search wall time '
             'are recorded separately in [measurements/](measurements/); warm-cache harvesting is not a '
             'claim about cold training speed. Inputs longer than 128 tokens are truncated; token audits '
             'record the affected rows and maximum original length for each model.']
    streams = [json.loads(p.read_text()) for p in sorted((RUN / 'stream_profiles').glob('*.json'))]
    text += ['## Refinements after the first run',
             'These are exploratory and reuse the evaluated holdouts. '
             '[The refinement protocol](refinement_protocol.json) records their scope.',
             '**Tag descriptions:** two descriptions per tag replace the trained MiniLM head with cosine '
             'prototypes and a validation-selected global threshold. Held-out-source F1 rose from 0.271 '
             'to 0.396, but unseen-template F1 fell from 0.728 to 0.458 and source exact-set accuracy fell '
             'from 17.6% to 0.6%. This is a transfer tradeoff, not an overall or confirmed improvement.',
             '**Streaming cache:** replay 512 original messages in source order, batches of 32, three '
             'repeats with a fresh empty cache each time. This is a cost/output-preservation workload with '
             'training overlap, not a new accuracy test. Exact keys use the complete message; numeric keys '
             'mask IP addresses, hex literals and digit sequences without gold templates. Caches are '
             'unbounded for this finite replay; production needs eviction and model/taxonomy versioning.',
             table(['Method/device', 'Cache', 'Hit rate', 'Records/s', 'CPU ms/record', 'Identical tag sets'],
               [[r['method'] + '/' + r['device'], r['cache_mode'], f'{r["hit_fraction"]:.1%}',
                 f'{r["records_per_second"]:,.1f}', f'{r["cpu_ms_per_record"]:.3f}',
                 f'{r["whole_record_agreement"]:.1%}' if 'whole_record_agreement' in r else 'reference'] for r in streams]),
             'Agreement above compares against saved uncached outputs, using GPU FP32 neural references '
             '(CPU uncached outputs are also retained). It measures output preservation, not correctness. '
             'Full-inventory numeric masking collapses 12,000 messages to 516 keys with no conflicts in '
             'the provisional annotations, yet model predictions can still differ within a key. '
             'For example, masking HTTP 200 and 500 can erase the outcome itself. Exact caching is the '
             'appropriate option where output preservation is required. No cache gain is guaranteed '
             'for a stream of unique messages.',
             '## Evidence, uncertainty and reproduction',
             '[Paired template-cluster bootstrap intervals](paired_statistics.json) use 500 replicates '
             'and condition on this small template inventory and its annotation conventions. They do '
             'not measure annotation validity, independent-source uncertainty or production performance. '
             'Per-source results are in [per_source.csv](per_source.csv); prevalence and counts are in '
             '[audit.json](audit.json) and [human/audit.json](human/audit.json). '
             '[Verification](verification.json) records tests and evidence checks. '
             'All candidates, predictions, row IDs and failures are preserved; raw downloads, model '
             'weights and fitted artifacts remain outside Git.',
             'Run `bash scripts/run-logtag.sh` from the repository with the existing pinned checkpoints '
             'and both environments installed. This reproduces the registered run, not a new holdout. '
             'See [README](../../README.md) for environment setup. The reusable predictor/cache lives in '
             '`clstreamer.logtag_profile`; this remains a research prototype, without an arrival-queue '
             'service, bounded deployment cache or externally reviewed operational taxonomy.']
    (RUN / 'REPORT.md').write_text('\n\n'.join(text) + '\n')
    for name, rows in [('comparison', comparison), ('per_source', source_rows), ('performance', profiles)]:
        with (RUN / f'{name}.csv').open('w') as handle:
            keys = list(rows[0]) if name != 'performance' else [k for k in rows[0] if not isinstance(rows[0][k], (dict, list))]
            writer = csv.DictWriter(handle, keys, extrasaction='ignore', lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()

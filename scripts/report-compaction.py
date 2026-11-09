"""Render the registered compaction study from archived numeric evidence."""
import json
from pathlib import Path

import pandas as pd

RUN = Path('results/compaction-20261109')
load = lambda path: json.loads((RUN/path).read_text())
records = {p.stem: json.loads(p.read_text()) for p in (RUN/'measurements').glob('*.json')}
selection = load('decoder_selection.json')
rows = []
for name, record in sorted(records.items()):
    for split_stage, metrics in record['metrics'].items():
        rows.append({'method': name, 'split_stage': split_stage, **metrics})
pd.DataFrame(rows).to_csv(RUN/'quality.csv', index=False)
profiles = [json.loads(p.read_text()) for p in (RUN/'profiles').glob('*.json')]
pd.DataFrame([{k: v for k, v in p.items() if not isinstance(v, (dict, list))} for p in profiles]).to_csv(RUN/'performance.csv', index=False)
profile = {(p['method'], p['device']): p for p in profiles}
best_baseline = max(['word_line', 'char_line', 'word_plain', 'word_repeat', 'word_phrase', 'event_counts', 'event_sequence', 'counters', 'markov']+
                    [f'minilm_{m}_d0_mean' for m in selection], key=lambda n: records[n]['metrics']['confirm/complete']['macro_f1'])
plain_f1 = records['decoder_plain_d6_last']['metrics']['confirm/complete']['macro_f1']
repeat_f1 = records['decoder_repeat_d6_last']['metrics']['confirm/complete']['macro_f1']
headline = f'On the fresh cohort, fixed six-block decoder macro F1 changes from **{plain_f1:.4f}** (plain) to **{repeat_f1:.4f}** (repetition). The strongest established comparator here is **{best_baseline}**, macro F1 **{records[best_baseline]["metrics"]["confirm/complete"]["macro_f1"]:.4f}**. Cost and paired uncertainty determine whether compaction is a useful tradeoff; this is not evidence of general decoder superiority.'
selected_names = list(dict.fromkeys(['majority', 'word_line', 'char_line', 'event_counts', 'event_sequence', 'counters', 'markov', 'shuffled_label_counts',
    'word_plain', 'word_repeat', 'word_phrase']+[f'minilm_{m}_d0_mean' for m in selection]+
    [f'decoder_{m}_d6_last' for m in selection]+[f'decoder_{m}_d6_mean' for m in selection]+[s['selected']['name'] for s in selection.values()]+[f'decoder_{m}_d30_last' for m in selection]))
lines = ['# Deterministic context compaction: HDFS pilot', '',
    'This study implements external metadata, relative times, repeated-event interning and train-only event phrases. All classifier backbones remain frozen. Read the numeric comparisons below before treating token savings as a quality or CPU advantage.', '',
    headline, '',
    '## Representation and privacy', '',
    'Each history-text encoder receives only normalized text for the same last twelve prior events plus current event. Event ngrams use that same event window; event-count and structured-counter baselines additionally use the full observed prefix, as registered. Compact prompts define every event/phrase alias they use. Source row IDs, absolute timestamps, routing keys and an exact expansion program stay in the packet attached to the decision. Order, repetitions and relative offsets are retained. Unknown events remain literal. Character-length and tokenizer-budget fallbacks restore plain history rather than leaving undefined aliases after truncation.', '',
    '**PII protection is a future requirement and is not implemented.** Before crossing a trusted boundary, identifying fields need a one-way privacy-preserving function, preferably a scoped keyed scheme such as HMAC with an explicit key/retention policy. Raw metadata currently contains identifiers; aliases and normalization are not anonymization. See [the implementation design](../../docs/COMPACTION.md).', '',
    '## Protocol and evidence limits', '',
    '[The protocol](protocol.json), [prefit addendum](protocol_addendum.json), data registration, fit registration and selection lock preserve the order of decisions. Original train/validation/exploratory-test entities are unchanged: 1,500/700/1,400 completed traces. A further 2,000 complete traces were chosen by label-independent hash from 56,916 eligible traces, excluding all 4,200 previously used entities including the prior reserve. The fresh cohort has 28 anomalies (1.4%) and 33,498 source events. It is new source evidence from an already inspected installation/time regime, not an independent external dataset.', '',
    'The historical test is exploratory. Fresh confirmation was scored once, after all heads, thresholds, depth/pooling choices and the phrase codebook were locked. C in {0.1,1,10}, thresholds in {0.1,0.25,0.5,0.75,0.9}; decoder depths 6/18/30 with last/mean pooling. Complete validation macro F1 selects heads; the shallowest decoder within one point of best validation F1 is selected per format. Both event-ten and complete training snapshots contribute with total weight one per entity. Codebook mining and vectorizer fitting use training only.', '',
    'The [normalized-input duplicate audit](input_duplicate_audit.json) distinguishes source independence from pattern novelty: 1,988 of 2,000 fresh current messages have training matches, and some message types occur under both labels. Complete time-stamped rendered histories have no exact training matches. This is not an unseen-template benchmark; shared event vocabularies and partial patterns are expected.', '',
    'The 32 registered method configurations include losing decoder depths/poolings. Every linear C candidate retains historical probabilities and validation threshold scores; fresh confirmation probabilities are retained for each locked named configuration, not for every losing C. Complete-trace decisions use oracle trace closure and do not establish online early detection or incident onset. Original normalization masks identifying and numeric values and can remove useful semantics.', '',
    '## Matched classification comparisons', '',
    '| Method | Historical test macro F1 | Fresh accuracy | Fresh macro F1 | Anomaly recall | Normal recall | AP | FP / FN |',
    '|---|---:|---:|---:|---:|---:|---:|---:|']
for name in selected_names:
    m, old = records[name]['metrics']['confirm/complete'], records[name]['metrics']['test/complete']
    lines.append(f'| {name} | {old["macro_f1"]:.4f} | {m["accuracy"]:.4f} | {m["macro_f1"]:.4f} | {m["recall"]:.4f} | {m["negative_recall"]:.4f} | {m["average_precision"]:.4f} | {m["false_positives"]} / {m["false_negatives"]} |')
lines += ['', 'Validation-selected decoders: '+', '.join(f'{mode}: `{choice["selected"]["name"]}`' for mode, choice in selection.items())+'. Fixed `d6_last` comparisons isolate the representation from depth selection; full `d30_last` controls are retained. [All metrics](quality.csv) include every stage and losing configuration.', '',
    '## Paired uncertainty on fresh completed traces', '',
    'Paired entity bootstrap, 1,000 resamples, seed 42, fixed fitted models. Intervals reflect this cohort, not another installation or the full training/selection uncertainty; they are not adjusted for multiple comparisons. The preregistered practical no-loss criterion requires a lower macro-F1 difference bound of at least −0.01 **and** reduced CPU time at fixed six-block/last pooling. Six-block mean-pooling intervals are secondary diagnostics added after inspecting the historical pooling interaction; they do not replace the registered primary comparison.', '',
    '| Candidate minus reference | F1 difference | 95% interval | Changed decisions |', '|---|---:|---:|---:|']
for comparison in load('paired_statistics.json')['comparisons']:
    a, b = comparison['paired_bootstrap_95pct']
    lines.append(f'| {comparison["candidate"]} − {comparison["reference"]} | {comparison["delta_macro_f1"]:+.4f} | [{a:+.4f}, {b:+.4f}] | {comparison["changed_decisions"]} |')
lines += ['', '## Full prompt size, including definitions', '', '| Tokenizer | Format | Fresh mean tokens | p95 | Maximum | Truncated fraction | Character / token fallback |', '|---|---|---:|---:|---:|---:|---:|']
for row in load('token_audit.json')['rows']:
    if row['split'] != 'confirm':
        continue
    lines.append(f'| {row["family"]} | {row["mode"]} | {row["tokens_mean"]:.1f} | {row["tokens_p95"]:.1f} | {row["tokens_max"]} | {row["truncated_fraction"]:.3%} | {row["character_fallback_fraction"]:.3%} / {row["token_fallback_fraction"]:.3%} |')
lines += ['', 'This token audit covers both fresh stages (3,980 snapshots), including self-contained definitions and any fallback. All formats use identical source events. Token savings do not demonstrate a benefit from expanded history; that experiment was not registered here.', '',
    'The [actual phrase-use audit](codebook_usage.json) finds that 3,874 of 3,980 fresh prompts (97.3%) are identical to repetition-only prompts. Only 106 use phrase definitions, covering five of the 32 mined phrases. Thus most compression comes from event interning/repetition, with little opportunity for this phrase dictionary to add value. A future codebook could rank marginal tokenizer savings after repetition encoding, including its definition cost; that is a new candidate, not an improvement measured here.', '',
    '## Warm service performance', '',
    'Fresh interpreter per method/device; same first 128 fresh completed snapshots, four CPU threads, FP32, batches of 16, three raw timing trials and 32 singleton latency samples. Each measured call includes constructing the provenance packet, JSON serialization, compact-budget preflight where applicable, vectorization/tokenization, pooling and head. Neural heads are checked against archived probabilities and must exactly reproduce hard decisions. GPU timings synchronize.', '',
    'The workload begins with prepared normalized windows. Raw parsing, entity-state replay, full-prefix counter accumulation, loading/training, queues and transport are excluded. Bag/counter fields are precomputed; this is not a complete streaming throughput measurement. All methods pay packet/JSON cost here, so speeds must not be compared directly to older reports with another service boundary. Codec-only rows include tokenizer-budget preflight and packet serialization, with no classifier.', '',
    '| Method | Device | Snapshots/s | CPU ms/snapshot | CPU % (one core=100) | Single p50 / p95 ms | Peak RSS MiB | Model + head MiB |', '|---|---|---:|---:|---:|---:|---:|---:|']
for p in sorted(profiles, key=lambda p: (p['device'], p['method'])):
    lines.append(f'| {p["method"]} | {p["device"]} | {p["records_per_second"]:.2f} | {p["cpu_ms_per_record"]:.3f} | {p["cpu_percent_one_core"]:.1f} | {p["single_p50_ms"]:.3f} / {p["single_p95_ms"]:.3f} | {p["process_peak_rss_mib"]:.1f} | {(p["model_bytes"]+p["serialized_head_bytes"])/2**20:.2f} |')
lines += ['', 'CPU utilization can exceed 100% because several cores run. CPU time is not measured energy. This shared AMD Ryzen AI Max+395/Radeon 8060S host had other activity; separate CPU PyTorch 2.6 and ROCm PyTorch 2.10/ROCm 7.2 environments are recorded per profile. Peak RSS includes interpreter, libraries and loaded state, not only weights. Feature-harvest logs include head fitting and must not be read as serving cost. [Raw repeated profiles](profiles) and [performance table](performance.csv) retain the measurements.', '',
    '![Fresh cohort quality versus prepared-window CPU service cost](quality_cost.svg)', '',
    '## Early-prefix diagnostic', '',
    'Only 1,980 fresh traces reach event ten, with eight anomalies: 20 of 28 anomalous traces end earlier. Prefix results are therefore conditional and cannot be equated to complete-trace recall. Validation contains only two prefix positives; no prefix-specific tuning was performed.', '',
    '| Method | Event-ten macro F1 | Anomaly recall | FP / FN |', '|---|---:|---:|---:|']
for name in ['event_sequence', 'event_counts']+[v['selected']['name'] for v in selection.values()]:
    m = records[name]['metrics']['confirm/prefix10']
    lines.append(f'| {name} | {m["macro_f1"]:.4f} | {m["recall"]:.4f} | {m["false_positives"]} / {m["false_negatives"]} |')
lines += ['', '## Interpretation and next experiments', '']
p, r, e = (profile[(name, 'cpu')] for name in ('decoder_plain_d6_last', 'decoder_repeat_d6_last', 'event_sequence'))
lines += [f'The profiled 128-window workload has decoder mean full lengths {p["profile_tokens"]["full_mean"]:.1f} plain versus {r["profile_tokens"]["full_mean"]:.1f} repetition; batch-16 padded lengths average {p["profile_tokens"]["batch16_padded_mean"]:.1f} versus {r["profile_tokens"]["batch16_padded_mean"]:.1f}. This workload differs from the all-3,980-snapshot token audit. Padding and attention cost help explain why CPU savings need not match the average token reduction. Even after compaction, the fixed six-block decoder uses about {r["cpu_ms_per_record"]/e["cpu_ms_per_record"]:,.0f} times the event-ngram CPU time under this prepared-window boundary.', '']
for mode in ('repeat', 'phrase'):
    a, b = profile[(f'decoder_{mode}_d6_last', 'cpu')], profile[('decoder_plain_d6_last', 'cpu')]
    comparison = next(c for c in load('paired_statistics.json')['comparisons'] if c['candidate'] == f'decoder_{mode}_d6_last' and c['reference'] == 'decoder_plain_d6_last')
    reduced = a['cpu_ms_per_record'] < b['cpu_ms_per_record']
    supported = comparison['within_1point_lower_bound'] and reduced
    lines.append(f'- {mode}: fixed-depth CPU time changes by {(a["cpu_ms_per_record"]/b["cpu_ms_per_record"]-1)*100:+.1f}%; throughput changes by {(a["records_per_second"]/b["records_per_second"]-1)*100:+.1f}%. The registered no-loss-plus-CPU criterion is **{"met on this cohort" if supported else "not established"}**.')
lines += ['', 'Pooling changes the comparison: the validation-selected heads below may use different pooling, so these are system choices rather than a pure representation ablation. Mean-pooling comparisons were registered as secondary after seeing the historical interaction. Better results from them do not establish temporal reasoning by the decoder.', '',
          '| Validation-selected format | Head | Fresh macro F1 | CPU ms/snapshot |', '|---|---|---:|---:|']
for mode, choice in selection.items():
    name = choice['selected']['name']
    lines.append(f'| {mode} | {name} | {records[name]["metrics"]["confirm/complete"]["macro_f1"]:.4f} | {profile[(name, "cpu")]["cpu_ms_per_record"]:.3f} |')
a, b = records['decoder_repeat_d6_mean']['metrics'], records['decoder_plain_d6_mean']['metrics']
lines += ['', f'The large historical mean-pooling gain shrinks on fresh evidence: repetition minus plain macro F1 is {a["test/complete"]["macro_f1"]-b["test/complete"]["macro_f1"]:+.4f} on the historical test versus {a["confirm/complete"]["macro_f1"]-b["confirm/complete"]["macro_f1"]:+.4f} on confirmation. This illustrates why exploratory improvements need a separate cohort before promotion.', '']
lines += ['', 'Repetition interning and phrase learning are separate controls: phrase codebooks should earn their added machinery through token, cost or quality improvements. A frozen model is not trained to understand a private opaque vocabulary; every definition must remain in its input. Compare against conventional event counts/ngrams and MiniLM before attributing any benefit to decoder reasoning.', '',
    'The next predictive study can spend saved tokens on longer causal histories and add explicit order/time-gap ablations, using a fresh cohort and independently meaningful labels. An offline orchestrator may propose parsers, field policies and codebooks from sampled rare/uncertain/disagreement cases. It must evaluate versions before promotion. This prototype implements deterministic runtime compilation and mechanical training-only phrase mining, not autonomous LLM optimization or online weight updates.', '',
    '## Verification and reproduction', '',
    'See [the evidence reconciliation](evidence_verification.json), [verification receipt](verification.json), exact row manifests, locked artifacts hashes, candidate archives and [commands](commands.md). CPU and ROCm invariant tests support implementation behavior, not predictive validity. A mixed seconds/milliseconds serialization in the registered audit timestamp column was found during reconciliation; [canonical_windows.jsonl](canonical_windows.jsonl) explicitly derives seconds from source events. Rendering/models already use those source event timestamps, so this audit correction changes no input or prediction. Registered evidence is preserved.', '']
(RUN/'REPORT.md').write_text('\n'.join(lines))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(10, 5.5), layout='constrained')
labels = {'word_line': 'Word current line', 'event_counts': 'Event counts', 'event_sequence': 'Event ngrams',
          'minilm_plain_d0_mean': 'MiniLM plain', 'minilm_repeat_d0_mean': 'MiniLM repeat',
          'decoder_plain_d6_last': 'Decoder 6 plain', 'decoder_repeat_d6_last': 'Decoder 6 repeat',
          'decoder_phrase_d6_last': 'Decoder 6 phrase',
          'decoder_repeat_d6_mean': 'Decoder 6 repeat, mean (secondary)'}
for i, (name, label) in enumerate(labels.items()):
    p = profile[(name, 'cpu')]
    y = records[name]['metrics']['confirm/complete']['macro_f1']
    ax.scatter(p['cpu_ms_per_record'], y, label=label, marker=('o', 's', '^')[i % 3], s=45)
ax.set(xscale='log', xlabel='CPU milliseconds per prepared snapshot (log scale; lower is cheaper)',
       ylabel='Fresh completed-trace macro F1', title='Matched quality and service cost: 2,000 fresh HDFS traces')
ax.set_ylim(.45, 1.025)
ax.grid(alpha=.2)
ax.legend(loc='upper center', bbox_to_anchor=(.5, -.18), ncol=3, fontsize=8)
fig.savefig(RUN/'quality_cost.svg')
svg = RUN/'quality_cost.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
fig.savefig(RUN/'quality_cost.png', dpi=120)
plt.close(fig)

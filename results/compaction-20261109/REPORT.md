# Deterministic context compaction: HDFS pilot

This study implements external metadata, relative times, repeated-event interning and train-only event phrases. All classifier backbones remain frozen. Read the numeric comparisons below before treating token savings as a quality or CPU advantage.

On the fresh cohort, fixed six-block decoder macro F1 changes from **0.9157** (plain) to **0.9070** (repetition). The strongest established comparator here is **event_sequence**, macro F1 **0.9570**. Cost and paired uncertainty determine whether compaction is a useful tradeoff; this is not evidence of general decoder superiority.

## Representation and privacy

Each history-text encoder receives only normalized text for the same last twelve prior events plus current event. Event ngrams use that same event window; event-count and structured-counter baselines additionally use the full observed prefix, as registered. Compact prompts define every event/phrase alias they use. Source row IDs, absolute timestamps, routing keys and an exact expansion program stay in the packet attached to the decision. Order, repetitions and relative offsets are retained. Unknown events remain literal. Character-length and tokenizer-budget fallbacks restore plain history rather than leaving undefined aliases after truncation.

**PII protection is a future requirement and is not implemented.** Before crossing a trusted boundary, identifying fields need a one-way privacy-preserving function, preferably a scoped keyed scheme such as HMAC with an explicit key/retention policy. Raw metadata currently contains identifiers; aliases and normalization are not anonymization. See [the implementation design](../../docs/COMPACTION.md).

## Protocol and evidence limits

[The protocol](protocol.json), [prefit addendum](protocol_addendum.json), data registration, fit registration and selection lock preserve the order of decisions. Original train/validation/exploratory-test entities are unchanged: 1,500/700/1,400 completed traces. A further 2,000 complete traces were chosen by label-independent hash from 56,916 eligible traces, excluding all 4,200 previously used entities including the prior reserve. The fresh cohort has 28 anomalies (1.4%) and 33,498 source events. It is new source evidence from an already inspected installation/time regime, not an independent external dataset.

The historical test is exploratory. Fresh confirmation was scored once, after all heads, thresholds, depth/pooling choices and the phrase codebook were locked. C in {0.1,1,10}, thresholds in {0.1,0.25,0.5,0.75,0.9}; decoder depths 6/18/30 with last/mean pooling. Complete validation macro F1 selects heads; the shallowest decoder within one point of best validation F1 is selected per format. Both event-ten and complete training snapshots contribute with total weight one per entity. Codebook mining and vectorizer fitting use training only.

The [normalized-input duplicate audit](input_duplicate_audit.json) distinguishes source independence from pattern novelty: 1,988 of 2,000 fresh current messages have training matches, and some message types occur under both labels. Complete time-stamped rendered histories have no exact training matches. This is not an unseen-template benchmark; shared event vocabularies and partial patterns are expected.

The 32 registered method configurations include losing decoder depths/poolings. Every linear C candidate retains historical probabilities and validation threshold scores; fresh confirmation probabilities are retained for each locked named configuration, not for every losing C. Complete-trace decisions use oracle trace closure and do not establish online early detection or incident onset. Original normalization masks identifying and numeric values and can remove useful semantics.

## Matched classification comparisons

| Method | Historical test macro F1 | Fresh accuracy | Fresh macro F1 | Anomaly recall | Normal recall | AP | FP / FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| majority | 0.4937 | 0.9860 | 0.4965 | 0.0000 | 1.0000 | 0.0140 | 0 / 28 |
| word_line | 0.8944 | 0.9960 | 0.9157 | 0.7143 | 1.0000 | 0.7258 | 0 / 8 |
| char_line | 0.8944 | 0.9960 | 0.9157 | 0.7143 | 1.0000 | 0.7203 | 0 / 8 |
| event_counts | 0.9246 | 0.9975 | 0.9503 | 0.8214 | 1.0000 | 0.9374 | 0 / 5 |
| event_sequence | 0.9783 | 0.9975 | 0.9570 | 0.9643 | 0.9980 | 0.9423 | 4 / 1 |
| counters | 0.8041 | 0.9960 | 0.9249 | 0.8214 | 0.9985 | 0.9765 | 3 / 5 |
| markov | 0.8362 | 0.9810 | 0.7930 | 1.0000 | 0.9807 | 0.9563 | 38 / 0 |
| shuffled_label_counts | 0.4931 | 0.9855 | 0.4963 | 0.0000 | 0.9995 | 0.0095 | 1 / 28 |
| word_plain | 0.9690 | 0.9970 | 0.9392 | 0.7857 | 1.0000 | 0.9087 | 0 / 6 |
| word_repeat | 0.9690 | 0.9965 | 0.9305 | 0.7857 | 0.9995 | 0.9286 | 1 / 6 |
| word_phrase | 0.9690 | 0.9965 | 0.9305 | 0.7857 | 0.9995 | 0.9313 | 1 / 6 |
| minilm_plain_d0_mean | 0.8724 | 0.9960 | 0.9190 | 0.7500 | 0.9995 | 0.8154 | 1 / 7 |
| minilm_repeat_d0_mean | 0.9246 | 0.9965 | 0.9305 | 0.7857 | 0.9995 | 0.7912 | 1 / 6 |
| minilm_phrase_d0_mean | 0.9246 | 0.9965 | 0.9305 | 0.7857 | 0.9995 | 0.7912 | 1 / 6 |
| decoder_plain_d6_last | 0.8944 | 0.9960 | 0.9157 | 0.7143 | 1.0000 | 0.7305 | 0 / 8 |
| decoder_repeat_d6_last | 0.8609 | 0.9955 | 0.9070 | 0.7143 | 0.9995 | 0.8406 | 1 / 8 |
| decoder_phrase_d6_last | 0.8609 | 0.9955 | 0.9070 | 0.7143 | 0.9995 | 0.8271 | 1 / 8 |
| decoder_plain_d6_mean | 0.7668 | 0.9960 | 0.9157 | 0.7143 | 1.0000 | 0.7423 | 0 / 8 |
| decoder_repeat_d6_mean | 0.9548 | 0.9955 | 0.9170 | 0.8214 | 0.9980 | 0.9265 | 4 / 5 |
| decoder_phrase_d6_mean | 0.9548 | 0.9945 | 0.9021 | 0.8214 | 0.9970 | 0.9172 | 6 / 5 |
| decoder_plain_d30_last | 0.8609 | 0.9960 | 0.9157 | 0.7143 | 1.0000 | 0.7328 | 0 / 8 |
| decoder_repeat_d30_last | 0.7668 | 0.9955 | 0.9106 | 0.7500 | 0.9990 | 0.7609 | 2 / 7 |
| decoder_phrase_d30_last | 0.7668 | 0.9960 | 0.9190 | 0.7500 | 0.9995 | 0.7634 | 1 / 7 |

Validation-selected decoders: plain: `decoder_plain_d6_last`, repeat: `decoder_repeat_d6_mean`, phrase: `decoder_phrase_d6_mean`. Fixed `d6_last` comparisons isolate the representation from depth selection; full `d30_last` controls are retained. [All metrics](quality.csv) include every stage and losing configuration.

## Paired uncertainty on fresh completed traces

Paired entity bootstrap, 1,000 resamples, seed 42, fixed fitted models. Intervals reflect this cohort, not another installation or the full training/selection uncertainty; they are not adjusted for multiple comparisons. The preregistered practical no-loss criterion requires a lower macro-F1 difference bound of at least −0.01 **and** reduced CPU time at fixed six-block/last pooling. Six-block mean-pooling intervals are secondary diagnostics added after inspecting the historical pooling interaction; they do not replace the registered primary comparison.

| Candidate minus reference | F1 difference | 95% interval | Changed decisions |
|---|---:|---:|---:|
| decoder_repeat_d6_last − decoder_plain_d6_last | -0.0086 | [-0.0303, +0.0000] | 1 |
| decoder_phrase_d6_last − decoder_plain_d6_last | -0.0086 | [-0.0303, +0.0000] | 1 |
| decoder_repeat_d6_mean − decoder_plain_d6_mean | +0.0014 | [-0.0510, +0.0571] | 7 |
| decoder_phrase_d6_mean − decoder_plain_d6_mean | -0.0135 | [-0.0703, +0.0451] | 9 |
| minilm_repeat_d0_mean − minilm_plain_d0_mean | +0.0115 | [+0.0000, +0.0395] | 1 |
| minilm_phrase_d0_mean − minilm_plain_d0_mean | +0.0115 | [+0.0000, +0.0395] | 1 |
| decoder_repeat_d6_last − event_sequence | -0.0500 | [-0.1182, +0.0076] | 10 |
| decoder_phrase_d6_last − event_sequence | -0.0500 | [-0.1182, +0.0076] | 10 |

## Full prompt size, including definitions

| Tokenizer | Format | Fresh mean tokens | p95 | Maximum | Truncated fraction | Character / token fallback |
|---|---|---:|---:|---:|---:|---:|
| decoder | plain | 338.9 | 408.0 | 484 | 32.236% | 0.000% / 0.000% |
| decoder | repeat | 255.9 | 312.0 | 484 | 0.025% | 0.503% / 0.025% |
| decoder | phrase | 255.8 | 311.0 | 484 | 0.025% | 0.503% / 0.025% |
| minilm | plain | 299.5 | 368.0 | 442 | 0.151% | 0.000% / 0.000% |
| minilm | repeat | 238.9 | 301.0 | 442 | 0.025% | 0.503% / 0.025% |
| minilm | phrase | 238.8 | 301.0 | 442 | 0.025% | 0.503% / 0.025% |

This token audit covers both fresh stages (3,980 snapshots), including self-contained definitions and any fallback. All formats use identical source events. Token savings do not demonstrate a benefit from expanded history; that experiment was not registered here.

The [actual phrase-use audit](codebook_usage.json) finds that 3,874 of 3,980 fresh prompts (97.3%) are identical to repetition-only prompts. Only 106 use phrase definitions, covering five of the 32 mined phrases. Thus most compression comes from event interning/repetition, with little opportunity for this phrase dictionary to add value. A future codebook could rank marginal tokenizer savings after repetition encoding, including its definition cost; that is a new candidate, not an improvement measured here.

## Warm service performance

Fresh interpreter per method/device; same first 128 fresh completed snapshots, four CPU threads, FP32, batches of 16, three raw timing trials and 32 singleton latency samples. Each measured call includes constructing the provenance packet, JSON serialization, compact-budget preflight where applicable, vectorization/tokenization, pooling and head. Neural heads are checked against archived probabilities and must exactly reproduce hard decisions. GPU timings synchronize.

The workload begins with prepared normalized windows. Raw parsing, entity-state replay, full-prefix counter accumulation, loading/training, queues and transport are excluded. Bag/counter fields are precomputed; this is not a complete streaming throughput measurement. All methods pay packet/JSON cost here, so speeds must not be compared directly to older reports with another service boundary. Codec-only rows include tokenizer-budget preflight and packet serialization, with no classifier.

| Method | Device | Snapshots/s | CPU ms/snapshot | CPU % (one core=100) | Single p50 / p95 ms | Peak RSS MiB | Model + head MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| char_line | cpu | 14732.13 | 0.068 | 100.4 | 0.241 / 0.266 | 577.0 | 0.07 |
| codec_decoder_phrase | cpu | 3586.88 | 0.282 | 101.2 | 0.285 / 0.302 | 590.1 | 0.00 |
| codec_decoder_plain | cpu | 23182.96 | 0.043 | 100.1 | 0.038 / 0.040 | 592.1 | 0.00 |
| codec_decoder_repeat | cpu | 4106.69 | 0.249 | 101.4 | 0.244 / 0.261 | 587.0 | 0.00 |
| counters | cpu | 1329.17 | 0.586 | 77.6 | 11.582 / 12.021 | 577.5 | 3.64 |
| decoder_phrase_d6_last | cpu | 24.75 | 140.467 | 347.1 | 42.550 / 47.719 | 849.4 | 189.05 |
| decoder_phrase_d6_mean | cpu | 25.11 | 138.588 | 347.5 | 41.334 / 45.247 | 852.8 | 189.05 |
| decoder_plain_d30_last | cpu | 2.73 | 1271.204 | 346.8 | 340.395 / 355.198 | 1322.7 | 513.23 |
| decoder_plain_d6_last | cpu | 13.86 | 249.832 | 346.4 | 62.129 / 66.850 | 1073.5 | 189.05 |
| decoder_plain_d6_mean | cpu | 13.86 | 249.429 | 347.0 | 62.664 / 66.551 | 1071.8 | 189.05 |
| decoder_repeat_d6_last | cpu | 25.54 | 135.940 | 347.1 | 42.791 / 45.848 | 851.6 | 189.05 |
| decoder_repeat_d6_mean | cpu | 23.67 | 145.032 | 343.3 | 42.957 / 49.366 | 901.2 | 189.05 |
| event_counts | cpu | 22364.85 | 0.045 | 100.3 | 0.118 / 0.139 | 574.9 | 0.04 |
| event_sequence | cpu | 18321.64 | 0.055 | 100.2 | 0.127 / 0.136 | 574.2 | 0.59 |
| minilm_phrase_d0_mean | cpu | 48.64 | 75.492 | 366.4 | 21.133 / 24.646 | 706.7 | 86.68 |
| minilm_plain_d0_mean | cpu | 34.35 | 106.093 | 364.6 | 26.718 / 27.554 | 753.5 | 86.68 |
| minilm_repeat_d0_mean | cpu | 48.76 | 74.770 | 365.7 | 20.159 / 22.584 | 706.2 | 86.68 |
| word_line | cpu | 29864.14 | 0.034 | 100.7 | 0.196 / 0.205 | 576.2 | 0.02 |
| word_phrase | cpu | 2999.14 | 0.335 | 100.6 | 0.602 / 0.860 | 590.1 | 1.19 |
| word_plain | cpu | 9075.13 | 0.111 | 100.5 | 0.284 / 0.327 | 591.6 | 1.04 |
| word_repeat | cpu | 3297.59 | 0.306 | 101.2 | 0.579 / 0.607 | 589.3 | 1.20 |
| decoder_phrase_d6_mean | cuda | 85.28 | 13.574 | 114.6 | 20.425 / 27.523 | 1459.0 | 189.05 |
| decoder_plain_d6_last | cuda | 58.46 | 19.457 | 112.9 | 23.938 / 25.007 | 1459.8 | 189.05 |
| decoder_repeat_d6_mean | cuda | 116.19 | 9.756 | 116.1 | 20.207 / 20.607 | 1463.9 | 189.05 |

CPU utilization can exceed 100% because several cores run. CPU time is not measured energy. This shared AMD Ryzen AI Max+395/Radeon 8060S host had other activity; separate CPU PyTorch 2.6 and ROCm PyTorch 2.10/ROCm 7.2 environments are recorded per profile. Peak RSS includes interpreter, libraries and loaded state, not only weights. Feature-harvest logs include head fitting and must not be read as serving cost. [Raw repeated profiles](profiles) and [performance table](performance.csv) retain the measurements.

![Fresh cohort quality versus prepared-window CPU service cost](quality_cost.svg)

## Early-prefix diagnostic

Only 1,980 fresh traces reach event ten, with eight anomalies: 20 of 28 anomalous traces end earlier. Prefix results are therefore conditional and cannot be equated to complete-trace recall. Validation contains only two prefix positives; no prefix-specific tuning was performed.

| Method | Event-ten macro F1 | Anomaly recall | FP / FN |
|---|---:|---:|---:|
| event_sequence | 0.6809 | 0.2500 | 1 / 6 |
| event_counts | 0.6657 | 0.2500 | 2 / 6 |
| decoder_plain_d6_last | 0.4990 | 0.0000 | 0 / 8 |
| decoder_repeat_d6_mean | 0.4985 | 0.0000 | 4 / 8 |
| decoder_phrase_d6_mean | 0.4980 | 0.0000 | 8 / 8 |

## Interpretation and next experiments

The profiled 128-window workload has decoder mean full lengths 378.4 plain versus 259.9 repetition; batch-16 padded lengths average 383.1 versus 267.9. This workload differs from the all-3,980-snapshot token audit. Padding and attention cost help explain why CPU savings need not match the average token reduction. Even after compaction, the fixed six-block decoder uses about 2,476 times the event-ngram CPU time under this prepared-window boundary.

- repeat: fixed-depth CPU time changes by -45.6%; throughput changes by +84.3%. The registered no-loss-plus-CPU criterion is **not established**.
- phrase: fixed-depth CPU time changes by -43.8%; throughput changes by +78.6%. The registered no-loss-plus-CPU criterion is **not established**.

Pooling changes the comparison: the validation-selected heads below may use different pooling, so these are system choices rather than a pure representation ablation. Mean-pooling comparisons were registered as secondary after seeing the historical interaction. Better results from them do not establish temporal reasoning by the decoder.

| Validation-selected format | Head | Fresh macro F1 | CPU ms/snapshot |
|---|---|---:|---:|
| plain | decoder_plain_d6_last | 0.9157 | 249.832 |
| repeat | decoder_repeat_d6_mean | 0.9170 | 145.032 |
| phrase | decoder_phrase_d6_mean | 0.9021 | 138.588 |

The large historical mean-pooling gain shrinks on fresh evidence: repetition minus plain macro F1 is +0.1879 on the historical test versus +0.0014 on confirmation. This illustrates why exploratory improvements need a separate cohort before promotion.


Repetition interning and phrase learning are separate controls: phrase codebooks should earn their added machinery through token, cost or quality improvements. A frozen model is not trained to understand a private opaque vocabulary; every definition must remain in its input. Compare against conventional event counts/ngrams and MiniLM before attributing any benefit to decoder reasoning.

The next predictive study can spend saved tokens on longer causal histories and add explicit order/time-gap ablations, using a fresh cohort and independently meaningful labels. An offline orchestrator may propose parsers, field policies and codebooks from sampled rare/uncertain/disagreement cases. It must evaluate versions before promotion. This prototype implements deterministic runtime compilation and mechanical training-only phrase mining, not autonomous LLM optimization or online weight updates.

## Verification and reproduction

See [the evidence reconciliation](evidence_verification.json), [verification receipt](verification.json), exact row manifests, locked artifacts hashes, candidate archives and [commands](commands.md). CPU and ROCm invariant tests support implementation behavior, not predictive validity. A mixed seconds/milliseconds serialization in the registered audit timestamp column was found during reconciliation; [canonical_windows.jsonl](canonical_windows.jsonl) explicitly derives seconds from source events. Rendering/models already use those source event timestamps, so this audit correction changes no input or prediction. Registered evidence is preserved.

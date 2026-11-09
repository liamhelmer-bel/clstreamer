# Entity-aware temporal log classification — HDFS pilot

History helps on this sample, but the strongest result comes from conventional
recent-event features. There is **no measured decoder advantage** over established
methods. Event n-grams reach **0.978 macro F1** on completed test traces; the
validation-selected six-block decoder reaches **0.894**, matching its independent
line control. An orderless bag of recent events reaches 0.977 in an exploratory
comparison. None of the refinements improves the later reserved window.

This is operational anomaly classification, not a security incident benchmark.
The strong completed-trace scores do **not** demonstrate early anomaly detection.

## What was built

[The harness and streaming demo](../../docs/TEMPORAL.md) keep bounded state per
entity key while sharing detector weights. Events can activate multiple namespaces
(IP, application, path, block, etc.). The detector receives prior evidence plus
the current message; outputs carry exact input row IDs. IDs route state and are
excluded from the model's text. The current implementation supports independent
per-key decisions; specialist routing, learned summaries and alert merging are
not implemented or measured.

The HDFS predictive experiment activates **block** histories. Host contexts are
populated, but no measured host/application/path detection claim follows from
that. Tests establish routing and causality, not predictive validity for every
possible namespace.

## Dataset and protocol

The official [Loghub HDFS documentation](https://github.com/logpai/loghub/blob/master/HDFS/README.md)
and [Zenodo archive](https://zenodo.org/records/8196385) supply 11,175,629 raw
events and labels for 575,061 blocks. The audit finds no backward timestamps,
missing block IDs, multi-block rows or unmatched labels. There are 16,838 anomalous
blocks (2.93%). These are published, handcrafted-rule-derived **trace** labels,
without an event-time anomaly onset. Raw archives stay outside Git; SHA256 and
exact selected entity/source-row IDs accompany this report.

We audited the full archive, then benchmarked **4,200 sampled complete traces**
(73,774 events), rather than fitting on all 575,061 blocks. Chronological windows
use label-independent entity-start quantiles at 60/75/90%; traces crossing a window
boundary are purged. Deterministic label-independent hash budgets select:

| Split | Complete traces | Anomalous | Prevalence |
| --- | ---: | ---: | ---: |
| Train | 1,500 | 59 | 3.93% |
| Validation | 700 | 42 | 6.00% |
| Test | 1,400 | 35 | 2.50% |
| Later reserve | 600 | 7 | 1.17% |

The marked prevalence shift is retained. Feature fitting uses training only;
configuration, depth and thresholds use completed validation traces only. Both
complete and event10 training snapshots contribute with total weight1 per entity.
The full [registered protocol](protocol.json), [split audit](split_audit.json),
[entity manifest](entities.csv) and [snapshot input row IDs](snapshots.jsonl) retain
the details. An [implementation disclosure](implementation_note.json) records a
failed shell command and class-weight/Markov details omitted from registration;
the original protocol was retained rather than amended after fitting.

Content masks block IDs, IPv4 endpoints and numbers. No gold EventId/template,
component, severity or label is an input. Event tokens are hashes of normalized
messages, with train-only vectorizer/GRU vocabularies. Common messages deliberately
repeat across time: 99.68% of test current-message patterns appeared in training.
This is **not** an unseen-template or unseen-installation test. Potential model
pretraining exposure is unknown.

Raw history includes the last12 prior block messages plus current, with relative
time offsets; decoder depths6/18/30 and last/mean pooling are evaluated. Both
neural families use FP32 and a 384-token left-truncation cap. Decoder history is
truncated in23.59% of snapshots; MiniLM in0.21%. Current messages have at most65
and56 tokens respectively, so the current message is retained. Counters use the
full observed prefix; sequence/GRU inputs use the recent13-event window. Corpus
preparation and audit details are separate from warm model serving.

## Completed-trace results

Test has1,400 traces and35 positives. Macro F1 gives both classes equal weight;
accuracy alone is misleading at2.5% prevalence. Negative recall is specificity.

| Method | accuracy | macro f1 | precision | recall | negative recall | false positives | false negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| majority | 0.9750 | 0.4937 | 0.0000 | 0.0000 | 1.0000 | 0 | 35 |
| word_line | 0.9914 | 0.8944 | 1.0000 | 0.6571 | 1.0000 | 0 | 12 |
| char_line | 0.9914 | 0.8944 | 1.0000 | 0.6571 | 1.0000 | 0 | 12 |
| counters | 0.9857 | 0.8041 | 0.9412 | 0.4571 | 0.9993 | 1 | 19 |
| event_counts | 0.9929 | 0.9246 | 0.8788 | 0.8286 | 0.9971 | 4 | 6 |
| event_sequence | 0.9979 | 0.9783 | 0.9444 | 0.9714 | 0.9985 | 2 | 1 |
| markov | 0.9807 | 0.8362 | 0.5800 | 0.8286 | 0.9846 | 21 | 6 |
| gru | 0.9921 | 0.9266 | 0.7857 | 0.9429 | 0.9934 | 9 | 2 |
| minilm_line_d0_mean | 0.9843 | 0.7668 | 1.0000 | 0.3714 | 1.0000 | 0 | 22 |
| minilm_history_d0_mean | 0.9900 | 0.8724 | 1.0000 | 0.6000 | 1.0000 | 0 | 14 |
| decoder_history_d30_last | 0.9893 | 0.8609 | 1.0000 | 0.5714 | 1.0000 | 0 | 15 |
| decoder_history_d6_last | 0.9914 | 0.8944 | 1.0000 | 0.6571 | 1.0000 | 0 | 12 |
| shuffled_label_counts | 0.9729 | 0.4931 | 0.0000 | 0.0000 | 0.9978 | 3 | 35 |

The decoder is useful as a classifier, and truncation improves its full-depth
control, but neither result is an advantage over the existing sequence method.
Frozen MiniLM gains from history (0.767 to0.872), while current-line TF–IDF already
matches the selected decoder's0.894. All decoder depths/poolings and head grids,
including losing candidates, are retained in `candidates/`, `measurements/` and
`predictions/`. The shuffled-label negative control detects no true positives.

The supervised32-dimensional GRU is a compact sequence baseline, not a claim to
reproduce the full DeepLog method. The Markov baseline fits normal training
transitions with additive smoothing; its sigmoid-transformed likelihood score is
not a calibrated probability.

### Context controls

Each ablation refits its head on the corresponding train contexts at the locked
selected decoder depth/pooling. The current message remains fixed.

| Method | macro f1 | average precision | recall |
| --- | ---: | ---: | ---: |
| decoder_line | 0.8944 | 0.6661 | 0.6571 |
| decoder_history_d6_last | 0.8944 | 0.7399 | 0.6571 |
| decoder_shuffle | 0.8944 | 0.6794 | 0.6571 |
| decoder_wrong | 0.8542 | 0.6663 | 0.5714 |

Matched history, no history and shuffled history make identical completed-test
decisions at their validation-selected thresholds. Their probability rankings
can differ. Wrong-entity history is strictly causal prior activity from other
blocks, but its available length can differ from matched history. Shuffling
preserves original relative time annotations, so it removes presentation order,
not all recoverable chronological information. These controls do not establish
sequence reasoning by the decoder.

## Prefix10 is a much weaker result

The prefix test has1,387 traces with22 positives. Thirteen of the35 anomalous test
traces finish before10 events and are excluded from this view. Completed-trace
closure is retrospective: the harness knows the final event from the archived
trace and has not demonstrated an online idle/session-closing policy.

| Method | macro f1 | average precision | recall | false positives |
| --- | ---: | ---: | ---: | ---: |
| event_counts | 0.5699 | 0.1543 | 0.0909 | 3 |
| event_sequence | 0.5797 | 0.1828 | 0.0909 | 0 |
| markov | 0.5705 | 0.1624 | 0.1818 | 25 |
| gru | 0.4858 | 0.0666 | 0.1364 | 146 |
| minilm_history_d0_mean | 0.4960 | 0.0746 | 0.0000 | 0 |
| decoder_history_d6_last | 0.4960 | 0.0527 | 0.0000 | 0 |

The selected decoder detects0/22 event10 positives. Event n-grams detect2/22;
the Markov score detects4/22. The validation prefix cohort has only2 positives,
and the registered selection rule optimizes completed traces. Therefore this
experiment does not establish an effective early detector. No trace labels
identify attack onset, so incident detection delay and security false alerts/day
cannot honestly be computed from this sample. Repeated alarms and production
arrival-to-decision latency also need an independently defined stream policy.

## Refinement and fresh later window

After inspecting the first test, we froze a separate
[refinement protocol](refinement_protocol.json) before any reserve model scoring.
It adds (a) full counts + recent event n-grams + timing/repetition counters,
(b) an orderless bag of the **same recent events**, and (c) counters appended to
the selected decoder embedding. All preprocessing remains train-only and all
head/threshold choices remain validation-only. The earlier test is reused
exploratory evidence; the later reserve is scored once with locked choices.

| Method | accuracy | macro f1 | precision | recall | false positives | false negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reserve_event_sequence | 0.9983 | 0.9611 | 1.0000 | 0.8571 | 0 | 1 |
| reserve_event_counts | 0.9967 | 0.9158 | 1.0000 | 0.7143 | 0 | 2 |
| reserve_decoder_history_d6_last | 0.9967 | 0.9158 | 1.0000 | 0.7143 | 0 | 2 |
| refine_recent_bag | 0.9967 | 0.9158 | 1.0000 | 0.7143 | 0 | 2 |
| refine_cheap_hybrid | 0.9967 | 0.9158 | 1.0000 | 0.7143 | 0 | 2 |
| refine_decoder_counters | 0.9967 | 0.9158 | 1.0000 | 0.7143 | 0 | 2 |

On the reused test, recent orderless counts reach0.977 F1, the combined cheap
features0.870, and decoder-plus-counters0.746. The recent-bag control nearly
matches n-grams, so much of the gain can come from recency/event composition
without order. Combining features overfits the validation window rather than
improving the original test. On reserve, the original event-sequence baseline
still leads (6/7 anomalies caught), while every refinement and the original
selected decoder catches5/7. All have zero false positives there. Seven anomalies
are too few to establish a broad superiority claim or stable production rates;
the [paired conditional intervals](reserve_statistics.json) retain uncertainty.
The later reserve has just two event10 positives; the locked n-gram model catches both. That tiny cohort does not resolve the poor initial early-detection result. No further reserve-driven tuning was performed.

## Speed, CPU and memory

Ryzen AI Max+395 / Radeon8060S, four CPU threads, FP32 neural models, batch16.
Each method/device runs in a fresh process after fitting, using128 prepared test
completed-trace snapshots, three raw timing trials, and32 singleton latency
samples. Neural timing includes tokenization, pooling and head; sparse timing
includes vectorization and head. GPU calls synchronize. Load, training, disk IO,
state construction and arrival queues are excluded from this **service** table.
CPU% above100 means multiple cores; CPU time is not energy. This is a shared host,
not an isolated or power-metered machine. Model size combines serialized neural
weights and serialized head/vectorizer; it is not a deployment binary size.

| Method | Device | Snapshots/s | CPU ms/snapshot | CPU % | Single p95 ms | Peak RSS MiB | Model + head MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| char_line | cpu | 19555.89 | 0.0513 | 100.5 | 0.252 | 270.8 | 0.071 |
| counters | cpu | 1407.47 | 0.4768 | 68.5 | 11.563 | 272.1 | 3.639 |
| decoder_history_d30_last | cpu | 2.86 | 1204.4323 | 344.5 | 319.323 | 1317.0 | 513.235 |
| decoder_history_d6_last | cpu | 16.68 | 204.0514 | 340.8 | 64.014 | 1056.1 | 189.051 |
| decoder_line | cpu | 190.05 | 20.8827 | 396.3 | 10.434 | 974.8 | 189.051 |
| event_counts | cpu | 118244.96 | 0.0086 | 102.1 | 0.077 | 270.4 | 0.044 |
| event_sequence | cpu | 76419.34 | 0.0132 | 100.9 | 0.081 | 269.6 | 0.592 |
| gru | cpu | 59073.01 | 0.0674 | 399.9 | 0.155 | 359.5 | 0.202 |
| markov | cpu | 174388.63 | 0.0058 | 98.6 | 0.010 | 270.4 | 0.166 |
| minilm_history_d0_mean | cpu | 31.43 | 114.0985 | 357.4 | 31.209 | 774.4 | 86.683 |
| minilm_line_d0_mean | cpu | 366.29 | 10.9419 | 395.2 | 5.448 | 574.3 | 86.683 |
| refine_cheap_hybrid | cpu | 36759.28 | 0.0274 | 100.9 | 0.240 | 269.7 | 0.636 |
| refine_decoder_counters | cpu | 16.62 | 204.8900 | 340.3 | 66.524 | 1055.6 | 189.054 |
| word_line | cpu | 58083.92 | 0.0177 | 101.9 | 0.180 | 270.9 | 0.016 |
| decoder_history_d6_last | cuda | 76.94 | 13.1834 | 101.4 | 36.683 | 1600.1 | 189.052 |
| minilm_history_d0_mean | cuda | 98.32 | 10.2973 | 101.3 | 26.526 | 1312.8 | 86.685 |
| refine_decoder_counters | cuda | 73.03 | 13.8680 | 101.2 | 34.425 | 1609.8 | 189.055 |

Separately, complete sampled replay (JSON parsing, routing, histories, counts and
context serialization) processes about **133,643 events/s** at
**0.0075 CPU ms/event**, median of three trials. It retains4,402 contexts;
serialized state including the finite dataset collector is approximately11.3MiB.
Serialized size is not heap size; process RSS includes interpreter and input
buffers. [Raw state trials](state_performance.json) record both measures. The
collector retains all sampled block counters, whereas the reusable history store
has a20,000-key limit,32events/key and48-hour idle TTL.

The replay creates8,321 stage decisions/73,774 events (11.28%, including coincident
event10/end decisions). This rate uses oracle trace-end metadata. Model service
throughput cannot be advertised as all-event end-to-end throughput, and adding
separate medians does not constitute a measured integrated pipeline. One model
per key is unnecessary, but invoking a transformer on every activated key remains
expensive. [All machine-readable costs](performance.csv), hardware/software
receipts, raw trials and live-vs-harvested output checks are retained. Feature
harvesting is separately timed; reported head-grid fit times exclude vectorizer
fitting, so they are not comparable total training budgets.

## Evidence and remaining scope

[NumPy reconciliation](evidence_verification.json) checks source/protocol hashes,
row provenance, saved decisions and validation selection. [Paired entity bootstrap
intervals](paired_statistics.json) condition on this time window and fixed fitted
models; they do not account for new installations or every source of training
variation. [Verification](verification.json) records CPU/ROCm invariant tests,
source hashes and static-review limitations. [Commands](commands.txt) preserve
execution order. Raw archives, checkpoint files, trained artifacts and activation
caches are ignored; metrics, source IDs, all candidate probabilities, predictions,
protocols and failures are committed.

[LANL authentication data](https://csr.lanl.gov/data/cyber1/) would test cross-entity
security sequences with red-team provenance. Its required email/usage download
form awaits an authorized email; no LANL data was downloaded and no LANL result
is implied. This is tracked as Bead `clstreamer-bx5`. HDFS supplies a working causal
harness and a negative result for the decoder advantage, not an answer about all
forms of temporal security reasoning.

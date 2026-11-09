# Prototype evaluation

**Latest:** [Deterministic context compaction](compaction-20261109/REPORT.md)
compares plain history, repetition encoding and train-only event phrases on
matched source windows, with a fresh entity cohort and preprocessing-inclusive
CPU/GPU profiles. PII pseudonymization is documented as required future work.

**Previous:** [Entity-aware temporal replay](temporal-20261109/REPORT.md) tests
causal block histories on chronological HDFS trace samples against line, count,
sequence, GRU and transformer controls. Recent-event features lead; no decoder
advantage or effective early detector is established.

**Previous:** [Semantic multi-label log tagging](logtag-20261108/REPORT.md) tests
unseen templates and applications, published human concept annotations, and
exact versus approximate streaming caches. It finds no decoder advantage.

**Follow-up:** [The supplied six-million-row cyber-log study](kaggle-20261108/REPORT.md)
adds structured classifiers, reserved-path testing and fresh CPU/GPU profiles.
The original measurements below remain the evidence for these three tasks.

The design produces useful classifiers, but these experiments do **not** show a
general advantage over established methods. Its strongest result is a six-block,
mean-pooled decoder on BGL logs. A much smaller frozen MiniLM matches that result
and runs faster. Character TF–IDF wins the initial HTTP comparison; MiniLM wins
the intent comparison. The low-rank head does not improve the decoder.

The working prototype, streaming predictor, experiment commands, and dependency
locks are described in [README](../README.md). [All measured tables](TABLES.md),
[machine-readable profiles](comparison.csv), [initial results](run1/results.json),
and [input provenance](input_manifest.json) accompany this report. These are local
research measurements, not published benchmark scores or deployment validation.

## Main comparison

Four CPU threads, batch 32, float32 neural models, original 128-token inputs.
F1 is macro-averaged; throughput includes tokenization and classification.

| Task | Method | Accuracy | Macro F1 | Records/s | CPU ms/record |
| --- | --- | ---: | ---: | ---: | ---: |
| BGL logs | Word TF–IDF | 99.17% | 78.36% | 119,432 | 0.009 |
| BGL logs | Frozen MiniLM | 99.86% | 97.33% | 1,511 | 1.755 |
| BGL logs | Selected decoder, 6 blocks, mean | 99.86% | 97.33% | 803 | 3.296 |
| HTTP requests | Character TF–IDF | 79.20% | 78.95% | 8,588 | 0.118 |
| HTTP requests | Frozen MiniLM | 66.80% | 64.31% | 96 | 29.705 |
| HTTP requests | Selected decoder, 30 blocks, last | 73.50% | 72.24% | 9.7 | 293.544 |
| 12 intents | Character TF–IDF | 95.83% | 95.82% | 28,385 | 0.036 |
| 12 intents | Frozen MiniLM | 98.06% | 98.05% | 589 | 4.762 |
| 12 intents | Selected decoder, 30 blocks, last | 90.28% | 90.21% | 49 | 54.192 |

![Accuracy versus throughput](accuracy_throughput.png)

These task-dependent results matter: the small decoder is neither a universal
semantic advantage over lexical features nor a cheaper substitute for a sentence
encoder. On HTTP, the initial character model is roughly 887 times faster and
uses roughly 2,490 times less CPU per record than the selected decoder. On intents,
MiniLM improves macro F1 by 7.85 points while running roughly 12 times faster.

## What the implementation tests

SmolLM2-135M is frozen; hooks harvest raw residual block outputs at depths
6/12/18/24/30. Last-real-token and masked-mean pooling are L2 normalized. A
validation-selected logistic regression head supplies the ordinary linear-probe
baseline. The shallowest depth within one validation F1 point of the best
candidate is physically retained. The rank-four variant initializes from a
contrastive direction and within-class principal components, trains for 100 AdamW
steps, and merges the factors into a linear head.

The same text and labels go to word/character TF–IDF logistic regression,
all-MiniLM-L6-v2 with a frozen linear head, and supervised MiniLM fine-tuning.
Regularization uses C in {0.1, 1, 10, 100}. Fine-tuning updates the whole encoder
for eight epochs, initialized from the probe; validation can retain epoch zero.
Training uses at most 400 records, or 30 records per intent.

This tests the classification, truncation, local-head-training, and uncertainty
components. It does not test an LLM labeling service, edits inside transformer
weights, drift-triggered retraining, orthogonal update preservation, or production
hot swapping. Avoid interpreting a successful probe as evidence for those parts.

## Refinements after the first run

**Pool and select depth jointly.** BGL improves from full-depth last-token F1
72.83% to six-block mean-pooling F1 97.33%. Isolated CPU throughput rises from
164 to 803 records/s, about 4.9 times. Serialized float32 model state drops from
513 to 189 MiB; token embeddings remain even after block removal. MiniLM is
87 MiB, faster, and equally accurate at the original threshold. HTTP and intents
both select all 30 blocks. The proposed 40–70% depth heuristic does not describe
any of these selections: the choices are 20%, 100%, and 100%.
On BGL, six-block mean pooling ties several deeper candidates at validation F1
65.45%; the shallow-depth tie rule picks it. Validation does not predict the
large observed test gain, another reason to replicate beyond this small split.

![Validation layer sweep](layer_sweep.png)

**Quantize and refit together.** Reusing a float32 head after dynamic int8
quantization is unreliable. Refitting on quantized activations recovers BGL
decoder F1 from 66.39% to 97.33%, with about 2,720 records/s on CPU. It does not
recover everything on the other tasks: decoder F1 is approximately 64.97% on
HTTP and 79.77% on intents, below float32. Int8 MiniLM retains about 98.1% intent
F1 at about 2,162 records/s. Quantization is also available to the competing
encoder; it is not an exclusive advantage of this design.

**Use the GPU for batches.** BF16 substantially improves throughput on the Radeon
8060S. For example, BGL MiniLM reaches about 5,037 records/s and the decoder about
3,489; intent MiniLM reaches about 4,726 and the decoder about 979. GPU single-record
latency is often worse than CPU for short records. These runs do not establish
sub-millisecond batch latency. See the tables for single-record and batch timings,
CPU cost, and GPU tensor memory. BF16 heads are refitted; small accuracy changes
are measured rather than assumed absent.

**Tune threads for the workload.** On intents, moving from one to eight CPU
threads increases MiniLM throughput from 244 to 978 records/s, but CPU work rises
from 4.14 to 5.51 ms/record. The decoder rises from 22 to 87 records/s while CPU
work rises from 46.35 to 63.03 ms/record. Lower wall time and lower CPU consumption
are distinct objectives.

**Try ordinary supervised fine-tuning.** Validation retains the unmodified MiniLM
probe (epoch zero) for BGL and intents. On HTTP it selects epoch eight, improving
test F1 from about 64% to 73.30% in a 38-second fit. This still trails the initial
character TF–IDF model. Results cover this small training budget and schedule,
not an exhaustive search over fine-tuning methods.

**Do not assume a cascade controls cost under shift.** A lexical-confidence
cascade improves HTTP F1 to 79.52% in the initial experiment, a small exploratory
gain over 78.95%. On BGL, nominal validation routing budgets of 10%, 25%, and 50%
all route 99.86% of held-out records to the decoder. Template shift invalidates
the expected compute savings. Intent cascades remain below MiniLM accuracy.

**Retain more HTTP input before adding complexity.** About 39% of the original
HTTP test requests exceed 128 tokens. At 256 tokens, fewer than 1% exceed the
limit. Decoder F1 increases to 77.73% without URL decoding and 77.80% with it,
still below character TF–IDF's 78.95%. GPU float32 throughput falls from about
41 records/s at 128 tokens to 25 at 256 raw tokens. Longer input improves MiniLM
to 66.72% F1, but does not close its lexical gap. URL decoding alone reduces
word/character TF–IDF F1 to 70.85%/74.33%; apply normalization only when validation
supports it. A single decode operation is also not an exhaustive obfuscation
normalizer. These are exploratory fixed-split comparisons, not a new tuned
winner selected on an untouched test set.

**Compare uncertainty against simple confidence.** On 300 original CLINC OOS
examples, the decoder's rank-four residual gives AUROC 0.768; keeping enough
principal components for 95% training variance improves it to 0.880 (108
components). Its confidence baseline reaches 0.855. MiniLM confidence reaches
0.980 and character TF–IDF confidence 0.969. At thresholds chosen to accept 95%
of in-scope validation examples, MiniLM confidence detects 84.33% of OOS test
examples with 96.11% in-scope test acceptance; the decoder's 95%-variance residual
detects 36.67% with 96.94% acceptance. MiniLM's own 95%-variance residual reaches
AUROC 0.977 and OOS recall 86.33%, so residual geometry can be useful, but it is
not specific to causal models. Different test acceptance rates mean recall at
these thresholds is not an exactly matched-FPR comparison; AUROC supplies an
additional threshold-independent view. This is out-of-scope detection, not a
chronological concept-drift experiment.

**Calibrate, then test transfer under shift.** BGL word TF–IDF has held-out
average precision 1.0, but its validation-chosen threshold triggers 711 false
positives among 712 test normals. The decoder's validation-F1 threshold triggers
693, despite its good default-cutoff result. A validation 1% FPR budget does not
transfer either (708 decoder false positives). This reflects different unseen
normal templates, not threshold selection using test labels. Character TF–IDF's
validation threshold transfers much better: 10/10 anomalies, two false positives,
F1 95.38%; calibrated MiniLM gives 9/10 and one false positive, F1 94.93%.
Int8 MiniLM with the validation 1% FPR policy also reaches 10/10 with two false
positives. Calibration narrows the lexical gap, but it is not a cure for
distribution shift. None of these few-event results certifies a production
false-alarm budget. See [all operating points](bgl_calibration.json), including
the failures, rather than selecting a threshold retrospectively from test data.

## Data and validity

The supplied Kaggle dataset could not be downloaded through its public API
(HTTP 404 during this run). Three public alternatives permit distinct tests:

| Data | Train / validation / test | Separation | What it establishes |
| --- | --- | --- | --- |
| [BGL 2k](https://github.com/logpai/loghub/tree/master/BGL) | 400 / 170 / 722 | Event-template groups disjoint; duplicate text removed | Small template-shift log experiment |
| [CSIC 2010 mirror](https://github.com/msudol/Web-Application-Attack-Datasets/tree/master/OriginalDataSets/csic_2010) | 400 / 400 / 1,000 | Exact decoded, normalized requests disjoint | Synthetic HTTP anomaly classification |
| [CLINC](https://github.com/clinc/oos-eval) | 360 / 240 / 360 | Official partitions, 12 fixed intents, exact duplicates removed | Few-label intent classification |

BGL has only 25 training, 10 validation, and 10 test anomalies; the test set has
712 normal records. Majority prediction already has 98.61% accuracy. Neural
recall of 90% therefore means nine of ten anomalies, with substantial sampling
uncertainty. Zero false positives on 712 normals cannot establish a 0.01% FPR:
its one-sided 95% binomial upper bound is about 0.42%, even before accounting for
dependence between related records. The validation set has only five templates
and the test set only five; all 712 test normals share **one** template. BGL
confidence intervals resample whole templates, not individual lines. Even that
bootstrap is unstable with five units: the decoder-minus-word F1 interval is
0.00 to +50.28 points, and decoder/MiniLM test predictions are identical.

CSIC uses the mirror's original normal-test and anomalous-test files pooled and
repartitioned; it is **not** the canonical CSIC split. Near duplicates, endpoint
patterns, and attack families can cross partitions. Old synthetic anomalies are
not evidence of effectiveness against current attacks. HTTP input includes
method, URL, and body but strips headers/cookies; no source-file or explicit
template IDs enter the classifier. CLINC is a fixed subset, not the full
150-intent benchmark. Original out-of-scope data are separate from classifier
training and threshold calibration.

All runs use one data/training seed. The first results informed refinements and
the same test sets were reused, so improvements are exploratory and need a fresh
external holdout. Paired bootstrap intervals in [paired_statistics.json](paired_statistics.json)
describe prediction-sampling uncertainty, not training-seed variability or a
correction for trying multiple refinements. HTTP intervals resample records and
may be optimistic when attack-family dependence remains.

## Measurement protocol and reproducibility

Host: Ryzen AI MAX+395, 16 physical/32 logical CPU cores, Radeon 8060S (gfx1151),
approximately 124 GiB unified RAM. The ROCm environment follows the instructions
in `/home/models`; existing model services were left running. CPU uses PyTorch
2.6.0, GPU uses AMD's PyTorch 2.10.0/ROCm 7.2.4 wheels; both use Transformers
4.57.6. Cross-device results compare complete hardware/software stacks. They do
not isolate a hardware effect with an identical PyTorch build. Checkpoints are
pinned to revisions and input/model SHA-256 hashes are verified.

Each main profile runs in a fresh process. Accuracy uses the whole held-out set.
Timing uses the same seeded shuffle and 128 representative test records, batch
32, five warm trials, each repeated to last at least 0.2 seconds for fast methods.
GPU timings synchronize. Throughput includes tokenization, padding, pooling,
host copies, and the head, but excludes model loading, fitting, data preparation,
and disk I/O. A repeated 128-record sample is a warm workload, not a multi-million
record sustained-stream benchmark. Single-record p50/p95 uses only 32 samples;
tails are noisy. Raw trials and environment/load snapshots are saved in each
profile JSON. CPU models use four threads with passive OpenMP waiting; a 1/4/8
thread sweep is also retained. Measurements are serialized, but this is a shared
machine rather than a dedicated benchmark host.

CPU ms/record is process CPU time divided by records; 100% CPU means one core.
RSS is sampled every 5 ms during inference. Incremental RSS subtracts a baseline
after common Python imports, before loading the model; it includes resident
allocator memory from fitting/loading and is not just weight size. Serialized
model MiB is reported separately, including packed int8 state. GPU peak is
PyTorch allocated tensor memory during inference; loading/fitting peaks are
saved separately. It excludes driver/context allocations, and unified CPU/GPU
figures must not be added as independent physical-memory consumption.

The original broad sweep's source-ordered, shorter timing sample is retained
for provenance, but the fresh-process profiles are the primary absolute speed
comparison. Initial CLINC result serialization encountered a NumPy-integer JSON
error after predictions were saved. [The recovery note](recovery_note.json)
documents reconstruction from those saved predictions/features without changing
their timings or test predictions; the serialization bug is fixed in source.

Final verification: CPU tests pass (8 passed, 2 GPU skips); ROCm tests pass
(10 passed), including decoder and MiniLM CPU/GPU feature agreement on padded
and truncated inputs. Harvested and physically truncated decoder activations
agree. The streaming CLI emits `balance` and `weather` for the two README smoke
examples. Input hashes, Python compilation, and shell syntax checks pass. The
static quality check reports 27 findings on entirely new symbols (including
callback/pytest reachability false positives and long research workflows), no
preexisting-symbol regressions. Its diff-based test gate sees no tracked code
changes because this is a new uncommitted implementation; it is not evidence of
test coverage. The actual tests and completed experiment suite are the runtime
verification.

## Implications for the design

The practical core is frozen-feature classification with validation-selected
pooling and depth. It is useful, easy to retrain from cached activations, and
avoids autoregressive generation. These advantages also apply to established
encoder/probe methods; this experiment does not measure a generative-LLM labeling
baseline or prove a novel weight-programming advantage.

The factorized head computes a linear map `h @ (U @ V) + b`. For binary tasks,
rank four adds no expressive power over logistic regression. For 12 classes it
restricts rank and, in this run, reduces intent F1 to 84.47%. BGL collapses to
majority prediction. The multiclass initialization uses the first two classes
for its contrastive direction, and only one rank/optimizer schedule is tested.
These results reject this particular implementation as an improvement; they do
not rule out every possible low-rank training schedule. Contrastive initialization
and a short nonconvex optimizer are not reliable substitutes for a well-fitted
linear baseline here.

The original uncertainty code normalizes basis columns independently, which
does not make them orthogonal after replacing a column with a contrastive
direction. This prototype uses centered, orthogonal PCA projections. Even a
correct residual is a geometric distance, not established epistemic uncertainty.
Likewise, projecting updates away from a *dominant* activation subspace provides
only approximate preservation outside that subspace; it is not a guarantee of
unchanged old labels, especially for internal nonlinear weight edits.

Further work should be justified by a real stream where ordinary encoders and
lexical baselines fail: use chronological or attack-family-disjoint splits,
multiple label budgets/seeds, explicit false-alarm budgets, and an untouched
holdout. Measure drift/update behavior separately before building an automated
annotation-and-hot-swap service. For the tasks tested here, select between
lexical features and MiniLM first; retain the truncated decoder as an optional
candidate rather than the default architecture.

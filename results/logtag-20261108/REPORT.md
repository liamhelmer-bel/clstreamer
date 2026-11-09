# Realtime semantic log tagging: pilot results

The prototype assigns multiple tags to every message without generating text. This harder task still provides **no decoder advantage over established techniques**. MiniLM transfers better than character TF–IDF to held-out applications on the operational proxy task, while the inventory-informed rules score highest. Exact-message caching reduces inference work; numeric masking changes predictions and cannot be treated as accuracy preserving.

## Data and evaluation

Operational suite: 12,000 Loghub messages from Apache, OpenSSH, Linux, HDFS, Zookeeper and Spark; 6,297 distinct messages and 251 templates. Tags: authentication, network, storage, process, configuration, resource, failure, success, start and stop. **These template tags were authored by the coding assistant, with no independent human review.** They establish a reproducible pilot, not validated real-world semantic accuracy. Rules and label conventions were informed by the same template inventory; rules are consequently a strong, informed control rather than a blind benchmark.

Independent check: published SemParser human concept annotations projected through a fixed, author-defined mapping to identity, network, storage, execution, resource and timing. Only ground-truth files were used. All 12,000 token sequences align with Loghub raw messages. This tests entity-role tagging, **not independent validation of the operational tags**. The two collections overlap; their union contains 16,000 source-row IDs.

Sources: [Loghub](https://github.com/logpai/loghub), [SemParser](https://github.com/YintongHuo/SemParser). Immutable revisions, URLs and SHA256 hashes are in [downloads.json](downloads.json) and [semparser_downloads.json](semparser_downloads.json). Respect upstream academic/research terms and citation requests when redistributing or extending these datasets.

[The protocol](protocol.json) was saved before fitting. Input is original message Content only. No source, component, severity, timestamp or gold template reaches the predictor. Hash-ordered templates split training applications 60/20/20; entire applications form source_test. Exact text, template hashes and row IDs are disjoint across splits. Training uses at most four distinct messages per template; other splits use eight. All feature fitting is training-only; C, threshold, depth and pooling are validation-selected. One split/seed, no chronological claim. Near-duplicate templates and unknown pretraining exposure remain possible.

Macro F1 below gives each template equal total weight and includes every registered tag, including absent classes with zero F1. Exact-set accuracy requires every tag on a row to match. Micro F1, unweighted macro F1 and per-tag precision/recall/prevalence are retained in measurement JSONs.

## Operational proxy

| Split | Rows | Templates | Sources |
| --- | --- | --- | --- |
| train | 198 | 115 | HDFS, Linux, OpenSSH, Spark |
| val | 104 | 39 | HDFS, Linux, OpenSSH, Spark |
| template_test | 89 | 41 | HDFS, Linux, OpenSSH, Spark |
| source_test | 170 | 56 | Apache, Zookeeper |

| Method | Unseen-template F1 | Held-out-source F1 | Template exact sets | Source exact sets |
| --- | --- | --- | --- | --- |
| majority | 0.000 | 0.000 | 0.0% | 0.6% |
| rules | 0.840 | 0.680 | 49.4% | 52.9% |
| tfidf_word | 0.693 | 0.190 | 30.3% | 0.6% |
| tfidf_char | 0.773 | 0.178 | 41.6% | 14.7% |
| word_extra_trees | 0.685 | 0.140 | 33.7% | 12.4% |
| minilm | 0.728 | 0.271 | 37.1% | 17.6% |
| decoder_full | 0.659 | 0.195 | 32.6% | 10.0% |
| decoder_selected | 0.641 | 0.229 | 22.5% | 1.8% |
| shuffled_control | 0.174 | 0.117 | 0.0% | 0.0% |
| minilm_descriptions | 0.458 | 0.396 | 9.0% | 0.6% |

Held-out-source class support and recall:

| Tag | Positive rows | Prevalence | Rule recall | MiniLM recall | Decoder recall |
| --- | --- | --- | --- | --- | --- |
| authentication | 0 | 0.0% | 0.0% | 0.0% | 0.0% |
| network | 98 | 57.6% | 66.3% | 68.4% | 58.2% |
| storage | 14 | 8.2% | 85.7% | 0.0% | 28.6% |
| process | 48 | 28.2% | 56.2% | 39.6% | 18.8% |
| configuration | 13 | 7.6% | 100.0% | 0.0% | 30.8% |
| resource | 8 | 4.7% | 0.0% | 0.0% | 37.5% |
| failure | 44 | 25.9% | 97.7% | 40.9% | 40.9% |
| success | 17 | 10.0% | 100.0% | 0.0% | 0.0% |
| start | 39 | 22.9% | 79.5% | 46.2% | 2.6% |
| stop | 42 | 24.7% | 97.6% | 31.0% | 0.0% |

## Published human concepts

| Split | Rows | Templates | Sources |
| --- | --- | --- | --- |
| train | 275 | 167 | HDFS, Hadoop, Linux, Spark |
| val | 129 | 57 | HDFS, Hadoop, Linux, Spark |
| template_test | 134 | 58 | HDFS, Hadoop, Linux, Spark |
| source_test | 373 | 93 | OpenStack, Zookeeper |

| Method | Unseen-template F1 | Held-out-source F1 | Template exact sets | Source exact sets |
| --- | --- | --- | --- | --- |
| majority | 0.000 | 0.000 | 39.6% | 19.0% |
| dictionary_rules | 0.724 | 0.734 | 82.8% | 74.3% |
| tfidf_word | 0.469 | 0.164 | 50.0% | 16.6% |
| tfidf_char | 0.461 | 0.115 | 52.2% | 24.7% |
| word_extra_trees | 0.508 | 0.186 | 53.0% | 13.7% |
| minilm | 0.506 | 0.219 | 52.2% | 15.8% |
| decoder_full | 0.439 | 0.207 | 53.7% | 18.0% |
| decoder_selected | 0.503 | 0.378 | 55.2% | 20.1% |
| shuffled_control | 0.000 | 0.000 | 32.8% | 18.0% |

Held-out-source class support and recall:

| Tag | Positive rows | Prevalence | Rule recall | MiniLM recall | Decoder recall |
| --- | --- | --- | --- | --- | --- |
| identity | 1 | 0.3% | 100.0% | 0.0% | 100.0% |
| network | 73 | 19.6% | 100.0% | 72.6% | 46.6% |
| storage | 50 | 13.4% | 100.0% | 0.0% | 2.0% |
| execution | 197 | 52.8% | 100.0% | 0.0% | 0.0% |
| resource | 37 | 9.9% | 100.0% | 97.3% | 10.8% |
| timing | 44 | 11.8% | 100.0% | 0.0% | 4.5% |

The operational decoder selected 24 blocks and last-token pooling; the full control uses 30 blocks. The human-concept suite selected all 30 blocks with mean pooling, so it produced no truncation benefit. Every depth (6/12/18/24/30), both poolings, all four C values and thresholds are retained, including shuffled-label controls. Neither neural model was fine-tuned.

**Support limitations:** operational source_test has no authentication positives, making its fixed-ten-tag F1 ceiling 0.9. Human validation has no identity, network or resource positives; timing has only two training positives and no unseen-template test positives. The registered split was retained rather than silently repaired after seeing results. This makes threshold/head selection weak for those labels. A future stratified template split and independent annotation are needed before drawing broad conclusions about semantic model capability.

## Cost of uncached inference

Fresh processes, four CPU threads, batch 32, FP32 neural inference, 128-message workload, five repeated trials and 32 singleton latency observations. Includes input preparation, tokenization, pooling and classification; excludes load, feature harvesting and head training. CPU: Ryzen AI Max+ 395; GPU: Radeon 8060S/gfx1151 using ROCm 7.2.4. Separate CPU/ROCm environments and exact versions are retained per profile. This shared host had unrelated load and is not a controlled energy test. CPU utilization above 100% uses multiple cores. RSS includes the Python profiling process; model bytes are a different measure. Unified GPU/host memory must not be added as independent physical allocations. Latencies exclude arrival queues.

| Method/device | Records/s | CPU ms/record | CPU % | Single p95 ms | Batch p95 ms | Warm RSS MiB | Model MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| decoder_full/cpu | 13.4 | 201.381 | 270 | 99.75 | 3180.15 | 983.1 | 513.3 |
| decoder_selected/cpu | 18.0 | 153.363 | 276 | 74.12 | 2504.62 | 948.3 | 432.2 |
| decoder_selected/cuda | 72.5 | 21.951 | 138 | 127.50 | 549.97 | 1587.5 | 432.2 |
| minilm/cpu | 156.3 | 18.163 | 277 | 10.70 | 291.39 | 561.7 | 86.7 |
| minilm/cuda | 556.1 | 1.825 | 102 | 25.17 | 74.80 | 1279.3 | 86.7 |
| minilm_descriptions/cpu | 153.5 | 18.354 | 283 | 10.59 | 297.74 | 583.6 | 86.7 |
| rules/cpu | 20,608.4 | 0.049 | 100 | 0.09 | 1.73 | 398.8 | 0.0 |
| tfidf_char/cpu | 10,440.0 | 0.097 | 101 | 1.11 | 4.20 | 405.4 | 1.4 |
| tfidf_word/cpu | 32,922.9 | 0.031 | 103 | 0.71 | 1.47 | 400.7 | 0.2 |
| word_extra_trees/cpu | 1,793.9 | 0.363 | 72 | 14.31 | 30.57 | 409.6 | 4.5 |

Raw repeated wall/CPU timings, loading costs, environment, spot prediction agreement and peak RSS are in [profiles/](profiles/). Feature-harvesting/cache costs and head-search wall time are recorded separately in [measurements/](measurements/); warm-cache harvesting is not a claim about cold training speed. Inputs longer than 128 tokens are truncated; token audits record the affected rows and maximum original length for each model.

## Refinements after the first run

These are exploratory and reuse the evaluated holdouts. [The refinement protocol](refinement_protocol.json) records their scope.

**Tag descriptions:** two descriptions per tag replace the trained MiniLM head with cosine prototypes and a validation-selected global threshold. Held-out-source F1 rose from 0.271 to 0.396, but unseen-template F1 fell from 0.728 to 0.458 and source exact-set accuracy fell from 17.6% to 0.6%. This is a transfer tradeoff, not an overall or confirmed improvement.

**Streaming cache:** replay 512 original messages in source order, batches of 32, three repeats with a fresh empty cache each time. This is a cost/output-preservation workload with training overlap, not a new accuracy test. Exact keys use the complete message; numeric keys mask IP addresses, hex literals and digit sequences without gold templates. Caches are unbounded for this finite replay; production needs eviction and model/taxonomy versioning.

| Method/device | Cache | Hit rate | Records/s | CPU ms/record | Identical tag sets |
| --- | --- | --- | --- | --- | --- |
| decoder_selected/cpu | exact | 29.9% | 32.1 | 84.273 | 100.0% |
| decoder_selected/cpu | none | 0.0% | 24.9 | 112.314 | reference |
| decoder_selected/cpu | numeric | 74.6% | 87.5 | 30.458 | 80.7% |
| decoder_selected/cuda | none | 0.0% | 126.8 | 10.853 | reference |
| minilm/cpu | exact | 29.9% | 283.6 | 9.286 | 100.0% |
| minilm/cpu | none | 0.0% | 215.8 | 12.415 | reference |
| minilm/cpu | numeric | 74.6% | 716.7 | 3.452 | 91.4% |
| minilm/cuda | none | 0.0% | 730.9 | 1.373 | reference |
| rules/cpu | exact | 29.9% | 28,333.9 | 0.035 | 100.0% |
| rules/cpu | none | 0.0% | 19,943.3 | 0.050 | reference |
| rules/cpu | numeric | 74.6% | 55,570.3 | 0.018 | 100.0% |
| tfidf_char/cpu | exact | 29.9% | 13,229.9 | 0.076 | 100.0% |
| tfidf_char/cpu | none | 0.0% | 11,158.0 | 0.089 | reference |
| tfidf_char/cpu | numeric | 74.6% | 17,958.1 | 0.056 | 97.9% |

Agreement above compares against saved uncached outputs, using GPU FP32 neural references (CPU uncached outputs are also retained). It measures output preservation, not correctness. Full-inventory numeric masking collapses 12,000 messages to 516 keys with no conflicts in the provisional annotations, yet model predictions can still differ within a key. For example, masking HTTP 200 and 500 can erase the outcome itself. Exact caching is the appropriate option where output preservation is required. No cache gain is guaranteed for a stream of unique messages.

## Evidence, uncertainty and reproduction

[Paired template-cluster bootstrap intervals](paired_statistics.json) use 500 replicates and condition on this small template inventory and its annotation conventions. They do not measure annotation validity, independent-source uncertainty or production performance. Per-source results are in [per_source.csv](per_source.csv); prevalence and counts are in [audit.json](audit.json) and [human/audit.json](human/audit.json). [Verification](verification.json) records tests and evidence checks. All candidates, predictions, row IDs and failures are preserved; raw downloads, model weights and fitted artifacts remain outside Git.

Run `bash scripts/run-logtag.sh` from the repository with the existing pinned checkpoints and both environments installed. This reproduces the registered run, not a new holdout. See [README](../../README.md) for environment setup. The reusable predictor/cache lives in `clstreamer.logtag_profile`; this remains a research prototype, without an arrival-queue service, bounded deployment cache or externally reviewed operational taxonomy.

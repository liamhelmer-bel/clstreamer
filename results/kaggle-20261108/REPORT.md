# Supplied cybersecurity logs: decoder versus existing techniques

The new data gives the decoder a **specific generalization advantage over generic lexical and encoder baselines**, but it does **not** establish an advantage over a simple task-specific rule. The validation-selected 24-block decoder gets 100% macro F1 on reserved request paths, versus 84.30% for character TF–IDF and 61.78% for frozen MiniLM. On familiar paths, character TF–IDF is better: 99.80% versus 98.41% macro F1. A query-suffix lookup learned entirely from the same training labels gets 100% on both sets.

This follows the [original three-task comparison](../REPORT.md), which already benchmarked TF–IDF, MiniLM and supervised MiniLM fine-tuning and found no general decoder advantage. These are measured local experiments, not published benchmark scores.

## What was tested

The archive contains **6,000,000 rows**, 874,358,689 uncompressed bytes, covering Jan 1–Dec 30, 2024. Labels: 5,517,611 benign (91.96%), 360,883 suspicious (6.01%), 121,506 malicious (2.03%). No missing fields. It has only **228 paths, 12 query suffixes, five user agents and seven protocols**. Every path has a single label across the whole archive. More strongly, every query suffix has a single label: empty is benign; `admin`, `backup.sql`, `login`, `phpmyadmin` and the traversal suffix are suspicious; `/etc/passwd`, `DROP TABLE`, `UNION SELECT`, `hydra`, `nmap`, `sqlmap` are malicious. These observations strongly suggest synthetic label rules; real attack ground truth was not independently verified.

Training uses 800 examples per class (2,400 total) from Jan–Aug, validation 3,000 natural-prevalence rows from Sep–Oct, chronological test 6,000 rows from Nov–Dec. A deterministic SHA256(path) modulo-five reservation excludes a subset of paths from training and validation; a separate 3,000-row Nov–Dec stress sample uses these paths. Chronological test has 5,488/400/112 benign/suspicious/malicious rows; reserved test has 2,841/62/97. The different class mixes make cross-split F1 changes unsuitable as direct robustness estimates; compare methods within a split.

Input fields: protocol, action, log type, transferred bytes, user agent and path. Label, timestamp and IP addresses are excluded. `action` may be post-decision in real use. Compact variants use path only. Exact serialized duplicates are removed within and across splits before fitting. The initial preparation correctly rejected overlaps and was fixed before any fit; see the [correction receipt](evidence_corrections.json). The stress split has 39 unique reserved paths, but shares query tokens with training. **It is not a new attack-family test.**

All ordinary models use the same training rows. TF–IDF is word 1–2 or character 3–5 grams with 40k maximum features; onehot linear/tree models use the same structured fields. Trees select among depths 3/6/unlimited, ExtraTrees uses 100 trees and depth 10/unlimited, histogram gradient boosting uses 100 iterations and depth 3/6. MiniLM and SmolLM2-135M are frozen FP32 with max length 128; neither full-field tokenizer truncates any sampled input. C in {0.1,1,10,100}, decoder depth 6/12/18/24/30 and last/mean pooling use validation macro F1 only. The selected decoder is depth 24, last pooling, C=100, validation F1 0.997272. The shallowest depth within one point of the best is selected. The complete [registered protocol](protocol.json) and [audit/split IDs/hashes](data_audit.json) are retained.

## Accuracy against established methods

| Method | Chronological accuracy | Chronological macro F1 | Reserved-path accuracy | Reserved-path macro F1 |
| --- | ---: | ---: | ---: | ---: |
| majority | 91.47% | 31.85% | 94.70% | 32.43% |
| path_lookup | 99.83% | 99.44% | 94.70% | 32.43% |
| tfidf_word | 97.75% | 85.80% | 33.90% | 38.24% |
| tfidf_char | 99.97% | 99.80% | 96.97% | 84.30% |
| onehot_linear | 99.88% | 98.69% | 1.87% | 2.64% |
| decision_tree | 99.88% | 98.69% | 1.70% | 2.72% |
| extra_trees | 99.70% | 96.73% | 2.60% | 3.65% |
| hist_gradient_boosting | 91.68% | 68.37% | 2.27% | 3.13% |
| minilm | 99.40% | 95.49% | 64.20% | 61.78% |
| decoder_full_last | 100.00% | 100.00% | 97.37% | 86.56% |
| decoder_initial | 99.82% | 98.41% | 100.00% | 100.00% |
| decoder_refined | 99.82% | 98.41% | 100.00% | 100.00% |
| decoder_lowrank4 | 99.57% | 96.45% | 97.97% | 88.65% |
| no_path_control | 78.27% | 43.49% | 81.40% | 40.82% |
| shuffled_labels_control | 29.60% | 18.74% | 23.97% | 16.33% |
| query_lookup | 100.00% | 100.00% | 100.00% | 100.00% |

The query lookup is an **exploratory, audit-inspired feature engineering baseline**, registered separately before fitting. It maps the substring after `?` to its training-majority label; unknown suffixes default to benign. All 12 suffixes occur in training. The mapping uses training labels and does not hardcode threat words. The full-data audit confirmed its sufficiency before the test, so treat it as evidence that the dataset is simple, not a blind discovery of a real detection rule. Exact full-path lookup cannot generalize to reserved paths.

The shuffled-label control and no-path tree are retained, including their poor results. Majority accuracy exceeds 91%, showing why accuracy alone is misleading. All per-class precision/recall/F1, confusion matrices and log loss are in [measurements/](measurements/); per-row predictions and split row IDs permit independent checks.

## Speed, CPU and memory

Fresh process per method, four CPU threads, raw-record input, inference batch 32, fixed shuffled 128-row workload, five trials of at least 0.2 s each and 32 singleton latency samples. Includes DataFrame/field serialization, tokenization, pooling and classification; excludes loading and training. Non-neural models get raw fields directly. The host also runs unrelated workloads; raw timings and load averages are retained. Conventional pipelines use their native fitted numeric types. CPU% is relative to one core; CPU milliseconds are summed process CPU time, not energy.

| Method / arithmetic | Device | Records/s | CPU ms/record | CPU % | Single p50 / p95 ms | Model MiB | Warm peak RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decision_tree / native | cpu | 19,137.1 | 0.053 | 100.9 | 1.618 / 1.712 | 0.022 | 428.0 |
| decoder_full_last / fp32 | cpu | 12.8 | 223.393 | 286.9 | 78.910 / 109.991 | 513.232 | 1,076.4 |
| decoder_initial / fp32 | cpu | 17.2 | 169.819 | 291.7 | 64.034 / 83.335 | 432.186 | 1,026.8 |
| decoder_initial_path / fp32 | cpu | 149.5 | 18.253 | 271.4 | 18.474 / 21.098 | 351.140 | 953.4 |
| decoder_refined / fp32 | cpu | 17.1 | 170.623 | 292.1 | 67.436 / 90.724 | 432.186 | 989.7 |
| decoder_refined / int8 | cpu | 45.7 | 57.910 | 265.7 | 25.149 / 37.997 | 189.306 | 1,382.6 |
| decoder_refined / bf16 | cuda | 357.4 | 3.232 | 117.9 | 24.932 / 30.585 | 216.135 | 1,569.4 |
| decoder_refined_path / fp32 | cpu | 450.7 | 5.928 | 266.8 | 7.089 / 8.990 | 189.048 | 909.2 |
| extra_trees / native | cpu | 2,284.8 | 0.346 | 81.6 | 13.791 / 14.769 | 7.505 | 445.3 |
| hist_gradient_boosting / native | cpu | 6,270.6 | 0.223 | 138.4 | 4.715 / 5.598 | 0.223 | 427.9 |
| minilm / fp32 | cpu | 136.8 | 20.567 | 281.1 | 10.073 / 14.940 | 86.681 | 584.9 |
| minilm / int8 | cpu | 389.6 | 6.960 | 270.1 | 6.016 / 8.575 | 55.911 | 632.7 |
| minilm / bf16 | cuda | 1,342.3 | 0.745 | 101.1 | 7.925 / 13.092 | 43.361 | 1,294.5 |
| minilm_path / fp32 | cpu | 641.0 | 4.111 | 260.2 | 4.737 / 5.933 | 86.681 | 504.4 |
| onehot_linear / native | cpu | 18,181.6 | 0.056 | 101.2 | 1.714 / 2.331 | 0.010 | 436.5 |
| path_lookup / native | cpu | 150,010.7 | 0.007 | 101.3 | 0.197 / 0.203 | 0.004 | 419.4 |
| query_lookup / native | cpu | 91,075.5 | 0.011 | 101.2 | 0.319 / 0.328 | 0.000 | 421.0 |
| tfidf_char / native | cpu | 7,480.8 | 0.135 | 101.1 | 1.014 / 1.070 | 0.651 | 447.2 |
| tfidf_char_path / native | cpu | 39,370.4 | 0.026 | 100.6 | 0.425 / 0.460 | 0.053 | 422.4 |
| tfidf_word / native | cpu | 20,773.5 | 0.049 | 101.1 | 0.929 / 0.964 | 0.368 | 422.7 |

![F1 against CPU throughput](comparison.png)

RSS is sampled during warm inference, not a lifetime/loading peak. Baseline RSS is after data loading and artifact unpickling; the Python/scientific/PyTorch harness is included even for lexical methods. Profiles retain baseline and incremental RSS, which are not minimum standalone deployment requirements. Model MiB is neural parameter storage or conventional serialized artifact size, not total working memory. No power or energy measurement was made. FP32 neural quality uses full 6,000-row harvest predictions with fresh 128-row agreement and probability errors retained. Int8/BF16 use matching refitted heads and fresh full 6,000-row chronological plus 3,000-row reserved-path accuracy.

Feature harvesting plus model loading took about 26.4 s for MiniLM and 226.9 s for the full-field decoder on ROCm FP32. These costs are separate from the subsecond ordinary-head fits and warm throughput; cache hits are not cold-training timings. Conventional `fit_and_predict_wall_s` includes fitting and both evaluation predictions; it is not a pure training timer.

## Refinements and smaller training budgets

| Variant | Chronological macro F1 | Reserved-path macro F1 |
| --- | ---: | ---: |
| tfidf_word_360labels | 72.04% | 8.91% |
| tfidf_char_360labels | 85.08% | 44.99% |
| minilm_360labels | 87.14% | 60.64% |
| decoder_refined_360labels | 99.03% | 96.55% |
| minilm_360_reselected | 87.14% | 60.64% |
| decoder_360_reselected | 99.03% | 96.55% |
| tfidf_word_path | 86.56% | 30.20% |
| tfidf_char_path | 100.00% | 10.02% |
| minilm_path | 100.00% | 64.67% |
| decoder_full_last_path | 100.00% | 100.00% |
| decoder_initial_path | 100.00% | 100.00% |
| decoder_refined_path | 99.81% | 68.76% |
| decoder_lowrank4_path | 100.00% | 100.00% |

Mean-pooling search selected the same 24-block last-token decoder as the initial search: no gain. The full 30-block decoder is perfect on familiar paths but worse on reserved paths. The rank-four head is reported separately and does not automatically improve generalization.

With path-only input, the last-token search selected 18 blocks and achieved 100% macro F1 on both sets. Allowing mean pooling selected 6 blocks within the validation tolerance, but reserved-path F1 fell to 68.76%. The path-only 30-block and rank-four controls also scored 100% on both sets. These results support a compact-input cost reduction with 18 blocks; they do not validate the more aggressive 6-block selection. The 18-block profile was added to measure that registered variant after its accuracy result was observed.

The first 360-label decoder head reused the depth selected with 2,400 labels; it is explicitly marked as a dependent subset experiment. `decoder_360_reselected` independently repeats the original depth/pooling/C selection using only the nested 120/class training subset and unchanged validation labels. Validation still has 3,000 labels; these are not 360-total-label studies. Compact inputs and subset studies reuse previously inspected holdouts and are exploratory. Path-only lexical inputs can fail sharply on held-out benign paths, despite perfect familiar-path scores: input simplification does not guarantee robustness.

| Quantized/refitted variant | Chronological macro F1 | Reserved-path macro F1 |
| --- | ---: | ---: |
| decoder_refined / cpu / int8 | 93.03% | 69.56% |
| decoder_refined / cuda / bf16 | 99.55% | 100.00% |
| minilm / cpu / int8 | 90.17% | 53.65% |
| minilm / cuda / bf16 | 94.80% | 61.98% |

For the selected decoder, CPU int8 increases throughput from about 17 to 46 records/s but reduces reserved-path macro F1 from 100% to 69.56%, despite head refitting. Parameter storage falls from 432 to 189 MiB, while warm process RSS rises from about 990 to 1383 MiB in this harness. Quantization does not deliver a useful accuracy-preserving improvement here, and model-state size is distinct from process memory.

ROCm GPU BF16 with a refitted decoder head is a useful operational refinement: 357 records/s, 99.55% chronological macro F1 and 100% reserved-path macro F1. MiniLM BF16 runs 1342 records/s with 94.80%/61.98% macro F1. The CPU-FP32 to GPU-BF16 speed comparison changes both device and arithmetic. GPU allocated memory and host RSS are separate counters on this unified-memory host; do not add them.

## Uncertainty and the actual advantage

The [paired bootstrap receipt](paired_statistics.json) compares the selected decoder against character TF–IDF, MiniLM and the full decoder. It records both row bootstrap and request-path cluster bootstrap intervals (1,000 replicates, seed 42). Neither estimates uncertainty over unseen attack families or validates real-world labels.

| Selected decoder minus baseline | Split | Paired row 95% interval, F1 points | Paired path-cluster 95% interval, F1 points |
| --- | --- | ---: | ---: |
| decoder_refined minus tfidf_char | test | -2.42 to -0.43 | -4.75 to +0.13 |
| decoder_refined minus tfidf_char | unseen | +12.61 to +18.98 | +0.73 to +33.04 |
| decoder_refined minus minilm | test | +1.43 to +4.61 | +0.00 to +7.18 |
| decoder_refined minus minilm | unseen | +37.18 to +39.25 | +2.68 to +59.94 |
| decoder_refined minus decoder_full_last | test | -2.58 to -0.72 | -5.31 to +0.00 |
| decoder_refined minus decoder_full_last | unseen | +10.78 to +16.26 | +0.00 to +24.98 |

There is now evidence for a decoder benefit **over generic baselines on this reserved-path construction**, and useful accuracy with a small fitted head. That benefit costs a larger model and more inference work. There is no advantage over the simple training-derived query lookup on this dataset. The bounded 12-suffix label grammar, one split/seed and reused exploratory holdouts are the dominant limitations. The failed 6-block selection also suggests path-disjoint validation for depth selection, tested on a fresh holdout. The next useful validation would reserve entire query/attack families on independently labeled data, with a fresh test set and predeclared selection; this experiment has not established that result.

## Reproduction and evidence

Keep the original `archive.zip` at the repo root and the original pinned local models under `models/`. Run `bash scripts/run-kaggle.sh` from this repository using its existing CPU and ROCm environments. The script reproduces this registered run and rewrites its generated files; preserve a copy of an existing run before rerunning. Changed research protocols must use a new dated experiment, not overwrite this record.

Raw archive, sampled input rows, activation caches and trained artifacts are ignored; exact row IDs, content hashes, predictions, tables and measurements are versioned. See [the ontology](../../ontology/knowledge.toml), [verification receipt](verification.json), [input/code manifest](manifest.json), [refinement protocol](refinement_protocol.json) and [evidence corrections](evidence_corrections.json). The ontology records prior negative experiments as well as this study.

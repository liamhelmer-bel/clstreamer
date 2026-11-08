# Project research context

Read [the ontology guide](ontology/GUIDE.md) and
[the typed evidence graph](ontology/knowledge.toml) before changing data preparation,
experiments, model selection or conclusions. This follows the research-evidence
pattern in `../polytrader`; the graph records datasets, protocols, methods,
measurements, unsuccessful experiments, constraints and provenance over time.
Run `.venv/bin/python -m ontology.validate` after updating it.

Use Beads for tasks, dependencies and work status. The ontology is the evidence
catalog, not a task queue. Record every completed experiment, failed attempt,
material correction and verification result with a dated node and source paths.
Retain old nodes and evidence; use `supersedes` edges for corrected conclusions.
Never turn a planned experiment, a running process or a successful test into a
claim of measured model quality. Dated machine observations require fresh checks.

Before fitting, save a versioned protocol containing the data fingerprint, target,
available features, exclusions, split/groups, training budget, candidate grid,
validation rule, controls, metrics and stopping rule. Inspect for label leakage,
duplicates and target proxies. Training, feature fitting and preprocessing must
use training data only. Select thresholds and configurations on validation only.
Preserve all candidates and predictions, including negative controls and failures.
Refinements after inspecting results are exploratory; reserve a fresh holdout
before claiming a confirmed improvement. Report class prevalence and per-class
recall alongside accuracy and macro F1.

Every decoder experiment must compare established baselines on the same examples:
majority, word/character TF–IDF plus logistic regression, frozen MiniLM, and suitable
structured/rule/tree methods when the input is tabular. Include a full-depth
decoder control and validation-selected truncation. Distinguish improvement over
the full decoder from an advantage over existing techniques. The original three
tasks established no general decoder advantage; see `results/REPORT.md`.

For performance, include input preparation, tokenization, pooling and the head.
Record hardware/software, threads, precision, batch size, workload, raw repeated
timings, CPU time, latency, process RSS and model size. Profile methods in separate
processes; separate feature harvesting, training and warm inference. Check GPU
synchronization and refit heads when changing arithmetic. CPU utilization above
100% means multiple cores; CPU time is not energy consumption. Check `/home/models`
for this host's ROCm guidance and retain the separate CPU and ROCm environments.

Keep raw archives, downloaded datasets/checkpoints, activation caches and trained
artifacts outside Git. Commit protocols, audit summaries, exact source row IDs,
hashes, predictions, metrics, reports, commands and verification receipts. Do not
overwrite an earlier experiment's evidence with a new run. Reproduction of the
same run may reuse a content-keyed cache; changed protocols need a new run directory.
Refresh the ontology and report together whenever evidence changes a conclusion.

Use Semble search to locate code/documentation, then read the returned location.
Use Beads for durable task tracking. This existing repository uses its original
embedded Beads database; project configuration overrides global new-project
server defaults. Do not reinitialize or migrate it just to change defaults.

Run relevant invariant tests, ontology validation and code checks before committing.
For these experiments, `.venv/bin/python -m pytest -q` exercises CPU invariants;
`.venv-rocm/bin/python -m pytest -q` also exercises model-dependent invariants.
Record exact outcomes and limitations in each experiment's verification receipt.
Commit and push finished work under the active team-maintainer policy.

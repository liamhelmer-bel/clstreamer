# clstreamer evidence ontology

`knowledge.toml` is a typed graph modeled on Polytrader's `ontology/knowledge.toml`
and validator. It catalogs research evidence across sessions; Beads tracks work.
It is not a model configuration or an automatic claim that a method works.

Read `results/REPORT.md` for the original three-task study and
`results/kaggle-20261108/REPORT.md` for the supplied cyber-log study. The graph links
both to protocols, source hashes, split IDs, measurements and verification.
The [semantic tagging pilot](../results/logtag-20261108/REPORT.md) adds operational
proxy tags, a separate published human-concept task and streaming cache audits.
Keep their label provenance distinct: entity-role evidence does not independently
validate assistant-authored operational outcomes.
The [temporal history pilot](../results/temporal-20261109/REPORT.md) adds causal
entity replay and chronological HDFS trace comparisons. Completed-trace labels
do not supply incident onset or validate early detection; keep those conclusions
separate from software routing invariants and model-service timings.
The [compaction study](../results/compaction-20261109/REPORT.md) compares matched
event coverage and self-contained code definitions, with external provenance.
Its fresh entities come from the same previously inspected installation/time
regime. Keep token savings, fixed-depth quality changes and model-depth selection
distinct. PII pseudonymization is a deferred requirement, not an implemented
privacy guarantee.

Each node has a stable `id`, declared `type`, `label`, ISO `recorded_utc`, an
`evidence` class, a factual `detail` and repository-relative `sources`. Edges have
`subject`, `predicate`, `object`; endpoints must exist. Sources must be committed
evidence or code/documentation paths, not an assumed cache on another machine.
Use details to name ignored local data/artifact locations and their audit hashes.
External HTTPS citations may accompany local evidence. Do not copy credentials.

Classes separate Dataset, Method, Experiment, Result, Finding, Constraint,
Pipeline, Environment and Verification. Evidence classes separate design proposals,
registered protocols, measured comparisons, exploratory refinements, data audits,
operational observations, failures and automated checks. A software test supports
implementation invariants, not predictive validity or production readiness.

For every new dataset, add an audit node with content hashes, schema, size,
prevalence, duplicates, target semantics and feature-availability limits. For every
experiment, save its protocol before fitting, then add results and verification
nodes. Record all registered variants and failed attempts, not just winners.
Link results using `derived_from`, `evaluates`, `compares_with`, `uses`,
`constrained_by` and `verified_by`. Link corrections with `supersedes`; preserve
the old evidence and say exactly what changed. Append later studies in new run
directories and dated graph nodes. Keep the root report's navigation current.

Validate after edits:

```bash
.venv/bin/python -m ontology.validate
```

The validator checks schema vocabulary, node uniqueness, timestamps, references,
source paths and graph endpoints. It cannot establish truth of prose, historical
feature availability, statistical independence or deployment safety. Inspect the
linked numeric evidence before repeating a conclusion. Row bootstrap intervals
on synthetic templates do not prove generalization to new attack families.

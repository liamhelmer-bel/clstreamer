# Entity-aware temporal harness

The detector weights are shared. Histories belong to entity keys, such as an IP,
application, user, path or HDFS block. A message can activate several keys and
produce several decisions, each with its own evidence IDs. This implements the
same-model/different-context option; it does not create a model per entity.
Transformer histories are reconstructed and encoded again for each decision.
The state contains prior events and counters, without transformer KV-cache reuse,
online weight updates or persistent hidden-state learning.

```mermaid
flowchart LR
  A[Timestamped events] --> B[Bounded lateness replay]
  B --> C[Extract entity keys]
  C --> D[Bounded state per namespace and key]
  D --> E[Prior evidence plus current message]
  E --> F[Shared sequence or transformer classifier]
  F --> G[Probability and supporting row IDs]
```

`src/clstreamer/temporal.py` provides `Event`, `EntityState`, `replay` and
`evidence`. `observe` returns snapshots containing strictly prior messages, then
retains the current event for subsequent observations. No label enters this API.
It rejects backward timestamps; `replay` can buffer bounded-late arrivals first.
The default store retains 32 events per key, at most 20,000 keys, with a 48-hour
idle expiry and LRU eviction. Evicted keys restart their counters. This is a
single-consumer prototype, without persistent/distributed state or concurrent
updates. Events sharing a timestamp retain arrival order.

The HDFS benchmark uses complete sampled block histories, relative time offsets,
and the last 12 prior messages plus the current message. Host state is populated,
but the predictive comparison uses **block** contexts; sampled host activity is
incomplete. IDs route state and are masked out of classifier inputs. The dataset
collector also retains full per-block event counts for the finite benchmark;
that collector is separate from the bounded reusable history store.

## Streaming demo

After running the experiment, feed JSONL messages with `row_id`, numeric UTC
`timestamp`, message `text`, and a mapping of key namespaces to strings or lists:

```json
{"row_id":1,"timestamp":1000,"text":"example message","keys":{"ip":"10.0.0.1","application":"api","path":"/login"}}
{"row_id":2,"timestamp":1002,"text":"another message","keys":{"ip":"10.0.0.1","application":"api"}}
```

```bash
.venv/bin/python -m clstreamer.temporal_stream \
  --artifact results/temporal-20261109/artifacts/event_sequence.joblib \
  --lateness 2 < events.jsonl
```

Each output names the active context, prior count, interarrival gap, probability,
decision and exact supporting row IDs. `--namespace ip` limits decisions to IP
contexts while continuing to update the other keys. `--max-contexts` and `--ttl`
control state capacity. Use trusted artifacts: the loader uses Python pickle.
A frozen decoder head can use the same interface:

```bash
# Read depth and pooling from results/temporal-20261109/decoder_selection.json.
.venv/bin/python -m clstreamer.temporal_stream \
  --artifact results/temporal-20261109/artifacts/SELECTED_NAME.joblib \
  --model models/smollm2-135m --depth SELECTED_DEPTH --pooling SELECTED_POOLING \
  --device cuda < events.jsonl
```

The saved heads predict **HDFS block-trace anomaly**. The generic example above
illustrates routing, not a validated detector for web traffic. Classifying every
prefix, or changing from block keys to IP/application keys, changes the inference
distribution and requires a new labeled evaluation. The benchmark evaluates
prefix10 and completed traces; the latter uses retrospective trace closure.

The current implementation emits one decision per activated key. It does not yet
merge overlapping alarms, dispatch specialist models, learn durable entity
summaries or discover relationships between arbitrary labels. Those are separate
research questions. A cheap sequence detector can already use this state. Whether
a transformer adds value must be established against that detector on the same
causal evidence; history itself is not an LLM-specific capability.

See [the measured study](../results/temporal-20261109/REPORT.md) for comparisons,
negative controls, refinement, provenance and limits. LANL authentication data
would test a different kind of entity association, but access remains pending the
required email/usage form. No LANL measurements are included.

## Deterministic context compilation

[The compaction layer](COMPACTION.md) adds self-contained repeated-event/phrase
encodings and external metadata to this same routed history path. Classifier
outputs carry the representation and supporting row IDs. [The matched study](../results/compaction-20261109/REPORT.md)
compares quality, prompt size and total prepared-window service cost with plain
history and established baselines. Raw metadata is not anonymized; the required
future PII privacy function is documented and intentionally deferred.

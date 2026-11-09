# Deterministic event compaction

The compiler turns an already routed, normalized, causal event window into a
self-contained model text and an external provenance packet. Classifier weights
remain shared across entity contexts. Only the text goes into the classifier;
decisions carry the packet so their metadata and original source rows can be
resolved downstream. This is a frozen-feature classification experiment, not an
instruction-following LLM reading tool output.

The three registered formats are plain relative-time history; repeated-event
interning with consecutive repetitions; and that representation plus a frozen
training-only 2/3-event phrase dictionary. Each prompt includes every code
explanation it uses. Counts, event order and exact time offsets remain explicit.
Unknown messages stay literal. A compact candidate falls back to plain history
if it is longer in characters, or if its definitions would exceed the model's
384-token input budget. This keeps left truncation from producing dangling codes.
Plain history itself may still be truncated, as in the original benchmark.

For example, four occurrences of one repeated message can become:

```text
E1: "authentication failed for account <ID>"
sequence (last event is current):
[-3,-2,-1,0s] E1 x4
```

The base timestamp, account routing key and four source row IDs travel in the
external packet. Each offset still identifies an individual event. This example
shows the representation, not a claimed detector rule or a privacy transform.

Packets contain schema, compiler mode, codebook fingerprint, normalized-message
dictionary, expansion program, base timestamp, context key, per-event timestamps,
keys and source row IDs. `expand_packet` reconstructs every normalized event.
This is lossless relative to the supplied normalized window, **not** relative to
raw logs before the existing identifier/number masks. Metadata preserves routing
identity; the classifier does not gain semantics that normalization discarded.
The small expansion program does not replace the protected raw-log store.
This representation reduces model input; the complete provenance packet can be
larger than the original text. It is not a wire/storage compression claim.
External metadata alone cannot help the classifier use calendar time, identity
reputation or cross-session behavior. Tasks needing those signals must expose
appropriate derived features or retrieve a bounded context deliberately; moving
them outside the text is not semantically neutral for every task.

The complete and event-ten HDFS comparisons use the same last thirteen source
events for every format. They do not test whether longer histories improve
quality. A shorter character string does not guarantee fewer tokenizer tokens;
all required definitions and the fallback preflight are included in the audit
and performance measurements.

## Privacy requirement — implementation deferred

PII fields will need a one-way hash or another privacy-preserving function before
use outside a trusted boundary. Prefer an explicitly scoped, keyed pseudonym
scheme such as HMAC over unsalted hashing of enumerable values like IP addresses
or usernames. The design must preserve equality where entity routing and joins
require it, while defining scope, key rotation, retention and access to any
reidentification mapping. **No such PII protection is implemented at this stage,**
as requested. Current sidecars can contain raw identifiers. Event IDs, aliases,
normalization placeholders and codebook fingerprints are not anonymization.

## Improvement loop

The streaming path applies versioned code and a fixed codebook deterministically.
An orchestrating LLM can inspect sampled original events and propose parser
rules, field policies, phrase dictionaries or training-label corrections in an
offline workflow. Its proposals are candidates, not automatically accepted
runtime behavior. This prototype mines exact phrases mechanically and does not
implement an autonomous LLM optimizer or online model-weight updates.

Sample ordinary traffic, rare patterns, uncertain outputs and model disagreements;
keep source IDs and selection probabilities. Use independent labels for quality
claims. Fit grammar/vocabularies and heads on training only, select on validation,
and reserve a fresh evaluation cohort for each result-driven refinement. Replay
old and new pipeline versions on identical causal evidence; compare minority
recall, false positives, token coverage, total preprocessing/inference cost and
memory. Preserve losing candidates and failures. Promote and roll back compiler,
codebook, tokenizer and fitted head together; never silently change a live head's
input representation or train it on its own unchecked predictions.

## Streaming demo

After reproducing the study, a fitted phrase head uses the existing JSONL stream
interface (see [the temporal harness](TEMPORAL.md) for input fields):

```bash
.venv/bin/python -m clstreamer.temporal_stream \
  --artifact results/compaction-20261109/artifacts/decoder_phrase_d6_last.joblib \
  --codebook results/compaction-20261109/codebook.json \
  --model models/smollm2-135m --depth 6 --pooling last \
  --namespace block < events.jsonl
```

This fixed-depth example is a comparison control; consult the study's selection
file for the validation-selected head. Models and fitted artifacts stay outside
Git. Use trusted artifacts because joblib loads pickle. Every compact-head output
includes its representation packet with supporting row IDs; no production alert
fusion, distributed state or cross-domain detector validity is implied.

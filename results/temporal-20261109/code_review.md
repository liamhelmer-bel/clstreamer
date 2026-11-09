# Scoped implementation and evidence review

Reviewed 2026-11-09. This is a source and invariant review by the implementing
agent, not an independent LLM review.

## Correctness boundaries

- Entity state is keyed by namespace and identifier, bounded by context count,
  history length and TTL. Current events are appended after prior evidence is
  captured. Stable bounded-lateness replay rejects events behind its watermark.
- IDs route state but are masked out of experiment text. Gold labels join after
  replay. Train-only vocabularies and group weights precede validation selection;
  complete traces crossing chronological windows are purged.
- Frozen decoder controls share selected depth/pooling, with separately refitted
  heads. Every decoder depth candidate, negative control and reserve prediction
  is retained. The verifier independently reconciles scores and provenance.
- The streaming CLI shares model weights across contexts. It is a single-process
  research prototype: no distributed state, crash recovery, learned summaries,
  cross-context alert fusion or KV-cache reuse. HDFS only validates block labels.
- Warm service timings include text preparation, tokenization, pooling and head;
  they exclude stream-state construction, queues and loading. State throughput is
  measured separately. These are not integrated end-to-end pipeline timings.

## Static quality findings

`ripwire src/clstreamer --quality-delta` exits **2**, not a clean gate. Raw initial
and final XML are retained. The three gating findings were triaged:

1. A complexity increase attributed to `kaggle_benchmark.neural` is a symbol-name
   collision with the new temporal module's `neural`; the older source file is
   unchanged in this diff.
2. A short entity-weight formula duplicates the mathematical weighting pattern
   in the previous log-tagging benchmark (26 tokens).
3. The clone-of-existing-helper finding describes that same formula. Keeping the
   small local formula avoids coupling this experiment to the earlier study's
   module; its per-entity total-weight invariant is tested.

These findings are explicitly accepted, not reported as a passing static gate.
Additional new-symbol complexity warnings identify the research dispatch and
verification routines. CLI entry points, callbacks and PyTorch `forward` also
produce static reachability warnings. They execute in the benchmark/tests.

## Preserved unsuccessful verification attempts

The first reconciliation ran before refinement records were complete and failed
provenance checks. A subsequent comparison was too strict about CSV float64 versus
archived float32 probabilities (about 3e-8); comparison now uses two native dtype
epsilons and separately requires exact hard-decision equality. No prediction was
changed. An intermediate full test run failed only because ontology source links
pointed to receipts still being written. Those logs are retained; final results
are recorded in `verification.json` after all source receipts exist.

Only trailing display whitespace in three failed-check logs was normalized for Git; error messages and outcomes are retained. An ontology vocabulary typo (`automated_check` versus the existing `automated_checks`) was corrected before final validation.

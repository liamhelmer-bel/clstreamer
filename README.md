# clstreamer prototype

This implements the testable core of [DESIGN.md](DESIGN.md): freeze a small
causal transformer, harvest block outputs, select its depth on validation data,
and fit a small classification head. Inference classifies text without generation.
It also compares TF–IDF logistic regression, a frozen sentence encoder, and a
supervised fine-tuned sentence encoder. It does not edit transformer weights or
implement an LLM annotation service.

See [the deterministic compaction study](results/compaction-20261109/REPORT.md)
for relative-time histories, repeated-event and phrase encodings, external
metadata, matched classifier comparisons and preprocessing-inclusive profiles.
[The compiler design](docs/COMPACTION.md) records the deferred requirement for
privacy-preserving PII pseudonyms; this prototype does not implement them.

See [the temporal entity-history pilot](results/temporal-20261109/REPORT.md) for
causal per-entity replay, full-HDFS auditing, chronological
trace sampling, sequence/counter baselines, decoder controls and a later holdout.
Recent-event features outperform the decoder; early detection remains weak.
[The streaming harness](docs/TEMPORAL.md) shares model weights across entity contexts.

[The semantic log-tagging pilot](results/logtag-20261108/REPORT.md) tests
multiple tags, unseen templates/applications, published human
concept labels, CPU/GPU costs and cache tradeoffs. Operational tags in this pilot
are assistant-authored and await independent human review.
[The supplied cyber-log comparison](results/kaggle-20261108/REPORT.md) benchmarks
the original binary task. [The original three-task report](results/REPORT.md)
compares the same approach with TF–IDF, MiniLM and supervised fine-tuning.
Research history and evidence are indexed in [the ontology](ontology/GUIDE.md);
[AGENTS.md](AGENTS.md) defines the recording and evaluation rules.
Raw measurements, split audits, input hashes, and per-trial timings are retained
under `results/`; downloaded data, models, feature caches, and trained artifacts
are excluded from Git.

## Reproduce

The log-tagging study has a separate pinned protocol and replay command:
`bash scripts/run-logtag.sh`. It needs both environments and the existing
checkpoints described below; source data downloads are pinned and hash checked.
The command reproduces the saved run; new protocols require a new run directory.

Run from this directory. Python 3.12, `uv`, and the Hugging Face `hf` CLI are needed.
The two checkpoints contain approximately 360 MB of weights, plus tokenizers.

```bash
bash scripts/setup.sh
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
  .venv/bin/python -m clstreamer.benchmark --output results/run1
```

The CPU setup uses PyTorch 2.6 CPU wheels. For this host's AMD Radeon 8060S,
use the separate ROCm environment described in `/home/models`:

```bash
bash scripts/setup-rocm.sh
bash scripts/run-profiles.sh
.venv/bin/python scripts/report.py
.venv/bin/python -m pytest -q
```

Run the profile script after the initial benchmark finishes. It runs experiments
serially, including fresh-process CPU/GPU profiles, int8 head refitting, GPU
fine-tuning, and HTTP input refinements. GPU inference uses `--device cuda` through
PyTorch's ROCm backend. `requirements.lock` records the CPU environment; the GPU
environment uses AMD's separate PyTorch/Triton wheels. Input hashes are recorded
in `results/input_manifest.json`.

To classify newline-delimited text with the saved float32 probe:

```bash
printf '%s\n' 'what is my account balance' 'will it rain tomorrow' | \
  .venv/bin/python -m clstreamer.predict \
  --artifact results/run1/artifacts/clinc/decoder_head.pkl
```

Each output is JSON containing a label and class probabilities. Use one record
per line; the default predictor batches incoming lines. Artifacts use Python
pickle and must come from a trusted local run.

## Experimental choices

- SmolLM2-135M: raw outputs at blocks 6/12/18/24/30; masked mean or last real
  token; L2 normalization; logistic regression. Choose the shallowest block within
  one validation macro-F1 point of the best candidate. Physically remove later
  blocks for inference. No next-token logits or generation are computed.
- MiniLM: `sentence-transformers/all-MiniLM-L6-v2`, masked mean, L2 normalization,
  with either a linear probe or supervised fine-tuning initialized from that
  probe; validation selects among epoch zero and eight training epochs. Both models initially
  use 128 tokens, four CPU threads, and inference batches of 32.
- Fit logistic regression with C in {0.1, 1, 10, 100}; choose on validation
  macro-F1. The rank-four head follows the proposed factorization with 100 local
  optimization steps and is merged to a linear matrix at inference.
- All methods receive identical task labels and text splits. Training budgets
  are at most 400 examples, with 30 examples per intent for CLINC. BGL's naturally
  rare anomalies leave only 25 training positives; no synthetic positives added.
- Refinements are exploratory because the same held-out test sets are reused.
  Regularization, layer, pooling, epoch, and fusion choices use validation data.

Dataset preparation removes exact duplicates and checks group separation. BGL
uses disjoint event templates. CSIC groups exact requests after URL decoding and
normalization; related attack families can still cross splits. CLINC uses its
official partitions, a fixed twelve-intent subset, and separate original OOS
examples. No IP addresses, event-template IDs, dataset labels, or source-file
names are fed as explicit classifier features. HTTP request paths, parameters,
and bodies remain as task input; constant headers are stripped.

## Code

`data.py` prepares and audits splits; `features.py` handles pooling and physical
truncation; `benchmark.py` runs the first comparison and layer/pooling/cascade
ablations; `profile.py` measures configurations in separate processes;
`finetune.py` trains MiniLM; `refine_http.py` tests decoding and longer contexts;
`predict.py` provides the streaming command. Tests cover split isolation,
parsing, orthogonal residuals, and equivalence between harvested and truncated
activations, including padded batches.

## Supplied cybersecurity archive

Place the user's original `archive.zip` at the repository root, with the existing
CPU/ROCm environments and pinned models installed, then run:

```bash
bash scripts/run-kaggle.sh
```

This audits all six million rows, creates chronological samples and a reserved-path
stress split, compares matched classifiers, tests refinements, and profiles CPU
and ROCm inference in fresh processes. The dated [protocol](results/kaggle-20261108/protocol.json),
[report](results/kaggle-20261108/REPORT.md), predictions, audit and verification
receipts are versioned. Raw data and trained artifacts are ignored. A changed
protocol needs a new run directory; rerunning this command rewrites generated
outputs for the registered run. Preserve existing evidence before reproducing it.

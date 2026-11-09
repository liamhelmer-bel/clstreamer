# Compaction reproduction

Run from the repository root with the existing pinned HDFS archive, source
bounds/events and both local checkpoints. See the original temporal protocol and
`/home/models/HF-ROCM-PYENV-SETUP.md`. Downloaded inputs, rendered text, activation
caches and fitted heads are ignored by Git. Protocols and input fingerprints are
registered before fitting; changing the protocol requires a new run directory.
The following stages reproduce this registered run, rather than a new study.

```bash
.venv/bin/python scripts/prepare-compaction.py
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-rocm/bin/python -m clstreamer.compaction_study render
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv/bin/python -m clstreamer.compaction_study classical
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-rocm/bin/python -m clstreamer.compaction_study neural
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-rocm/bin/python -m clstreamer.compaction_study confirm
bash scripts/profile-compaction.sh
.venv/bin/python -m clstreamer.compaction_verify
.venv/bin/python scripts/report-compaction.py
.venv/bin/python -m pytest -q
.venv-rocm/bin/python -m pytest -q
.venv/bin/python -m ontology.validate
git diff --check
```

`prepare-compaction.py` initially ran as an identical temporary script. The first
prefit render registration is retained as `render_registration_initial.json`;
final `fit_registration.json` hashes the actual modules/inputs used by fitting.
The addendum prevents compact alias definitions being lost to token truncation.
Neither prefit rendering attempt scored a model. All actual stage outputs/logs
are retained. `harvest_*.json` includes both feature extraction and the head grid,
so it is not a pure extraction-cost benchmark.

The confirmation stage checks `selection_lock.json` before scoring. It appends
fresh probabilities to the historical predictions without refitting or choosing
thresholds. Each profile runs in its own interpreter, sequentially. Do not run
GPU tests or other experiment stages concurrently with profiles.

For live JSONL use, see `docs/COMPACTION.md` and the recorded streaming smoke
verification. Only the final normalized text enters the classifier; output
packets carry provenance. PII pseudonymization is required later and is not
implemented in this stage.

Additional retained engineering/audit checks:

```bash
.venv/bin/python scripts/smoke-compaction.py
ripwire src/clstreamer --quality-delta
ripwire src/clstreamer --pr-context --max-tokens=4000
.venv/bin/python -m compileall -q src/clstreamer tests scripts
```

The static quality delta has an explicitly reviewed CLI-dispatch duplication
finding; see `code_review.md`. The scoped call graph does not include tests
outside `src/clstreamer`. That limitation is distinct from executed pytest and
real stream/profile checks.

After the historical repetition result exposed a pooling interaction, additional
**secondary diagnostics** report paired six-block mean-pooling comparisons and
profile those already registered/fitted heads. They add no training candidate,
threshold or representation change. The registered primary no-loss criterion
remains six-block **last** pooling. Confirmation was still unscored when these
reporting/profile additions were made; do not promote the secondary analysis to
a preregistered primary finding.

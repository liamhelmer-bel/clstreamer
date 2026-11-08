# Review of the new experiment code

Measured against `c7c9b638ba2d6daf954d2d1c5e548f1fdc1d9fd7` plus this working tree.

The experiment adds three isolated modules; it does not modify the existing
feature extraction, linear fitting, selection, metrics or original data modules.
The supplied archive is sampled before fitting; train-only preprocessing and
validation-only model selection reuse the original helpers. Fresh subprocesses
separate runtime profiles. Saved predictions permit score reconciliation.

Ripwire output is retained in `quality-src.txt`, `quality-scripts.txt`,
`quality-ontology.txt` and `review-src.txt`. Its delta misattributes new same-name
functions to existing ones: it reports `prepare` at unchanged `clstreamer/data.py`
and `main` at unchanged `paired_stats.py`. `git diff HEAD --
src/clstreamer/data.py scripts/paired_stats.py` is empty. These are not observed
regressions to those functions. The ontology has no earlier tracked tree for a
delta baseline. The new experiment functions have moderately high orchestration
complexity; report construction is mostly prose/table assembly. These are kept
as research scripts, rather than changing function names to suppress the tool.

The reported dead-code findings are indirect call sites: `reserved` is passed to
`Series.map`, and `predict_query` is returned as the inference callable. Both are
executed by the data audit and lookup profiles. The scoped graph omits tests
outside `src`; CPU/ROCm invariant suites and the explicit evidence verification
are the checks used for this change. Static graph analysis is not a substitute
for running the models or checking predictions.

Review corrections retained in `evidence_corrections.json`: duplicate input
rejection, incorrectly inherited rank4 timer, conventional fit-plus-predict timer
label, stage environment overwrite, dependent low-label selection and warm-RSS
measurement scope. These corrections do not change the reported predictive scores.

The final scoped deltas (`quality-*-final.txt`) exit zero against the intermediate
`c916a45` sync commit, which included the then-staged new files. This is an
incremental check of subsequent edits, not an independent claim that the entire
new experiment has zero structural debt. The original full-change outputs and
manual assessment above remain part of the review evidence.

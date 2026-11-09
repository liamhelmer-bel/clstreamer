# Review and implementation limits

The review covered preparation/split logic, Content-only input boundaries,
training-only feature fitting, validation-only selection, probability ordering,
constant-label tree outputs, physically truncated decoder loading, cache miss
batching and preserved input order. Independent NumPy reconciliation checks the
saved results rather than reusing the scorer. Both existing invariant suites pass.
Tests read committed row/hash manifests so split invariants need no raw downloads.

The only existing experiment API change is an optional `output=RUN` argument to
`kaggle_benchmark.save_artifact`; its previous destination remains the default.
New artifact writers reuse it. No original experimental results were replaced.

Scoped Ripwire quality review initially found duplicated artifact serialization
and part loading plus an unused replay helper; these were removed. The final
source check exits zero with zero gating findings. Remaining new-symbol findings
are preparation complexity (21), the six-argument head search, and false dead-code
reports for a pandas callback and Python `CachedPredictor` protocol methods.
Preparation remains a single bounded, auditable operation; this is accepted pilot
maintenance debt. A name-based `record` match to another module reports a minor
parameter finding. These findings are retained, not suppressed.

The static test-gate exits 4 and lists affected symbols as untested. Its scope is
`src/clstreamer`, excluding `tests`, and new untracked files are incompletely
represented in its changed-file map. It is not an executed-test failure or an
independent review. Actual CPU/ROCm suites, complete benchmark executions and
saved-prediction reconciliation provide the recorded checks. Static graphs cannot
establish correctness of dynamic dispatch, semantic labels or scientific claims.

This was a single coding-agent review, not an independent reviewer approval.
Operational labels and rules share inventory knowledge. Human-concept mapping is
also inventory-informed. No production arrival queue, bounded cache, drift
detection, annotation adjudication or internal-weight training is implemented.

Operational failures/corrections: GPU access initially failed after device ACLs
reset; the previously authorized user ACL was restored and ROCm availability
checked before running models. The report renderer initially called the scoring
helper with an obsolete argument shape; corrected before report generation.
An initial renderer also used the wrong shuffled-control filename; corrected.
Negative-control candidate archives were initially omitted; a deterministic
backfill reproduced the saved winner exactly before retaining all four C values
on both suites. No original selected predictions or registered protocol changed.

Sparse human validation support was discovered after fitting began and retained
as a limitation, not repaired using test outcomes. Description/caching experiments
are exploratory with reused holdouts. Model quality remains unconfirmed outside
these small samples and annotation conventions.

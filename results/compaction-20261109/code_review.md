# Compaction review notes

Review base: `80593784045c5cb1dd0214c6700a28010ada06d9`, working changes.
Raw structural evidence is retained in `quality_delta.xml` and
`change_context.xml`; these are measurements of an uncommitted tree, not an
independent reviewer or proof of correctness.

The added streaming branches initially increased the existing `decisions` and
CLI complexity. Representation selection, codebook checking and predictor
construction now have separate boundaries. The optional compiler callback
preserves the old sequence/history/line behavior. Tests cover exact fractional
time and row/key round trips, compact token fallback, source-order errors,
trigger provenance, codebook/head drift, and arithmetic configuration drift.
Real subprocess stream checks reproduce archived text and decisions.

The final scoped quality delta still exits 2. Its gating finding is a 118-token
clone across simple `main` CLI dispatchers (the study and existing temporal
benchmark): directory initialization and argparse dispatch intentionally remain
in the registered study runner rather than changing the old experiment runner
or invalidating its prefit source fingerprint. This is a small accepted
reproduction-script duplication, not a clean quality gate.

New-symbol findings remain visible: the profile function coordinates model
loading, codec preparation, prediction verification and timing; the evidence
checker enumerates predictions/candidate grids; neural fitting nests a fixed
family/format/depth grid. These are bounded experiment orchestration, not the
streaming hot path. Four functions reported as dead are reached through the
stage-dispatch dictionary, which the static call graph does not resolve. The
extra optional callback parameter is a compatible interface extension. No
exception masking or third-party dependency was added. Further orchestration
refactoring should occur in a new versioned experiment, not during a registered
fit.

The scoped graph omits tests outside `src/clstreamer`, so zero test edges there
are not evidence of missing executed coverage. Full CPU/ROCm test receipts and
real live-profile prediction agreement supply separate checks. Generic
serialization preserves integer HDFS strings while fixing fractional timestamps.
Source-row and entity overlap checks, training-only phrase reproduction,
registration/selection hashes, validation selection and metric reconciliation
are explicit rather than inferred from test success.

PII pseudonymization is deliberately deferred by the user's instruction; raw
metadata remains identifying. Exact trace closure is retrospective; the
prototype does not validate early incident detection or autonomous improvement.

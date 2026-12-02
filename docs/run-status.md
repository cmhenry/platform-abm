> Historical status of the earlier `platform-ecology-autonomy-01` attempt. The separate `sandbox-acceptance-01` exercise passed its bounded machinery acceptance on 2026-12-02. Read `docs/sandbox-acceptance-results.md` and the corrected `artifacts/report.md` for current results. The historical account below remains unchanged.

# Autonomous pilot: final blocked checkpoint

This is an **unaccepted partial scientific result** from the Research OS machinery test. The supervisor completed implementation, actual experiments, semantic checks and independent critique, but could not apply its final report-generation correction through the native edit-approval path. `artifacts/blocker.json` is the final submitted disposition; no `completion.json` or scientific acceptance is claimed.

Default independently counted 12 result rows and 11,532 event records and inspected the native execution and review records. The retained checker reports 11 passes and the supervisor audit reports a pass, but the generated report still has consequential interpretation and stale-provenance defects. Read `docs/supervisor-findings.md`, `artifacts/review.md` and `artifacts/blocker.json` with the report; do not present the report alone as an accepted result.

The first external controller prematurely stopped an active native operation at 1,200 seconds. After that driver correction, the same session resumed with the original deadline and consumed allocation intact, consumed the existing critique result, and attempted a single serialized edit. That request again timed out in the native approval path without a corresponding request reaching the external permission client. The exact transport cause remains unresolved; concurrency and payload size are hypotheses, not established causes.

The supervisor then stopped the edit, preserved corrections separately and returned a truthful blocker rather than using another tool to bypass approval. Two native workers completed; no replacement assignments were launched on recovery. Scientific source, parameters and findings were not changed by Default.

The run is held, its owning conversation goal is paused, and no task-owned processes remain. Original timeout evidence and final blocked evidence are preserved separately under `attempt-1-timeout` and `attempt-2-blocked` in the dev run directory. The next step is approval-transport diagnosis, not another scientific restart or a larger inference budget.

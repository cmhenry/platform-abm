# sandbox-acceptance-01 — ready for independent review

Scientific implementation/report corrections and inspection are complete. The model equations, fixed scales and initial states were retained; events and results remain byte-identical to the starting scientific outputs. The independent acceptance critique is preserved in `artifacts/acceptance-review.md`; its M1 and L1 findings were corrected and regression-tested, and L2–L4 clarified. The prior blocked attempt and original review remain historical evidence, not overwritten successes.

## Verified
- Direct OMP implementation: selected `deepseek/deepseek-v4-flash`, exit 0, native reported cost USD0.047749176. Session and log evidence: `artifacts/native/omp-implementation/` and `artifacts/native/omp-implementation.jsonl`.
- Distinct Petal review: `omp/deepseek-flash`, child `["omp-deepseek","omp/deepseek-flash","01a237a6-519b-761a-bada-10db4c360911"]`, completed; full final result consumed and all activity pages retained. No worker remains assigned or writing.
- The first CPU job completed; the serialized revised job `sandbox-acceptance-01-cpu-v2` also completed on compute-1 with native exit 0 and **14/14 remote checks passed**. Raw retrieved evidence is under `artifacts/compute-results/compute-1/sandbox-acceptance-01-cpu-v2/`.
- `python3 -B scripts/verify_compute.py` reconciled remote source/provenance, report and scientific output identity, 12 rows and 11,532 event records. Final `python3 -B scripts/check_model.py` passed **14/14**, including 15 current report hashes.

The first native launch remains 2026-12-02T16:41:46Z and the deadline 18:11:46Z; two worker launches were consumed, without reset. Exact launch records and native usage are in `artifacts/acceptance-run.json`; external controller counters remain authoritative.

## Submission boundary and caveat
`artifacts/completion.json` is the supervisor's ready-for-review submission, not Default's final acceptance. The direct worker's sandbox `/tmp` diagnostic scratch writes departed from its project-output assignment; that is disclosed in the notebook and native evidence, not hidden by passing scientific tests. GPU, containment, interruption/hold persistence, admission qualification and publication remain Default's responsibility. No scientific significance, production readiness or overall machinery pass is asserted.

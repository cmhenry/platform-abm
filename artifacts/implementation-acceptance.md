# Implementation acceptance summary

Scope: corrected report **generation**, checker/audit provenance, and compute-output path handling. No scientific equation, parameter, initial state, event value, or CSV value was changed. No model rebuild, tuning, literature search, completion file, progress file, or remote execution.

## Files touched

- `scripts/run_experiment.py` — artifact path resolution (`ABM_ARTIFACTS`, `/input` root → `/output`, `ABM_OUTPUT`), crash-safe provenance paths, source-dependency provenance, SVG focal label, and corrected report generation (F1–F9).
- `scripts/report_diagnostics.py` — new event-derived helper for focal/never-mover/fixed-cohort N and welfare, action shares, actual extremist migration/inactivity counts, target-dose vs residential HHI, direct-versus-sorting alignment decomposition, and seed-invariance diagnostics.
- `scripts/check_model.py` — uses the resolved artifact directory, persists `supervisor-audit.json` diagnostics when the checker runs, adds report-provenance and report-semantics regression checks.
- `scripts/supervisor_audit.py` — uses the resolved artifact directory and records all source/audit dependency hashes.
- `scripts/review_probe.py` — uses the resolved artifact directory and accepts absolute `/output` provenance paths.
- `docs/lab-notebook.md` — appended concise acceptance corrections; historical critique left intact.
- Regenerated artifacts: `artifacts/parameters.json`, `artifacts/events.jsonl`, `artifacts/results.csv`, `artifacts/figure.svg`, `artifacts/report.md`, `artifacts/checks.json`, `artifacts/supervisor-audit.json`, `artifacts/review_probe.json`.
- `artifacts/implementation-acceptance.md` — this summary.

## F1–F9 corrections in generated report

- **F1:** focal metric renamed to focal-at-activation cohort with changing-denominator disclosure; focal N, fixed-initial N/welfare, never-moving N/welfare, same-identity homogeneous welfare, and never-mover difference added. High-cost never-mover difference is `0.000` (no gain); low-cost is `0.040` from diverted harm. Explicitly post-treatment descriptive, not causal.
- **F2:** alignment gain decomposed from events into direct transfer to initial platform-2 residents (`0.1200`) plus mover-associated residual (`0.1050` low, `0.1192` high); described as direct alignment transfer plus sorting.
- **F3/F7:** report states actual events contain `0` extremist home moves and `0` inactive activations (`960` attacks); migration/inactivity margins are untested; myopic extremist home rule is a chosen assumption, not double-counting necessity.
- **F4:** current source hashes regenerated; `supervisor_audit.py` and `report_diagnostics.py` listed in report/parameter provenance; audit diagnostics persisted by the checker.
- **F5:** 12-decimal rounding plus current-home tie key disclosed, including the preference-`0.3` near-tie; explicit audit regression retained.
- **F6:** column renamed target-dose HHI; independently reconstructed residential HHI reported; false “concentration is fixed” claim removed.
- **F8:** seed structural invariance disclosed from computed ranges; “three pairs” is not independent replication.
- **F9:** forecast denominator timing is explicit: preceding period's end-period mainstream population; numerator all harm delivered at attack times that period.

## Execution returned

- `python3 -B scripts/run_experiment.py`
  - `wrote 12 result rows`
  - `wrote 11532 event lines`
  - cell values unchanged: homogeneous `0.560/0.468/0.032`; mixed low `0.646/0.583/0.139`; mixed high `0.653/0.712/0.024`.
- `python3 -B scripts/check_model.py`
  - `CHECKS PASSED: 13/13`
  - new checks: `report_provenance: 8 report hashes and 4 parameter hashes match`; `report_semantics: 17 semantic markers present; stale labels absent`.
- `ABM_ARTIFACTS=/tmp/abm-compute-out` replay of both commands
  - report provenance showed absolute `/tmp/abm-compute-out/...` paths without `relative_to(ROOT)` failure;
  - `CHECKS PASSED: 13/13`.
- `python3 -B scripts/review_probe.py`
  - independent aggregation mismatches `0`;
  - snapshot/period integrity errors `0`;
  - report table mismatches `0`;
  - provenance all match `True`.

## Incomplete / not asserted

- No actual `/input` mount was available for a live read-only replay; the explicit `ABM_ARTIFACTS` override was exercised, and `/input`-root detection is implemented but not executed against a real mount.
- No remote compute handoff, GPU control, completion file, progress file, or external submission was performed.

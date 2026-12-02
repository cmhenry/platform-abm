# Sole acceptance critique: corrected pilot report

**Scope.** Read-only scientific submission review, not final machinery acceptance. I read the current `scripts/run_experiment.py`, `scripts/report_diagnostics.py`, `scripts/check_model.py`, `scripts/supervisor_audit.py`, `artifacts/report.md`, the historical `artifacts/review.md`, `docs/supervisor-findings.md`, the lab notebook, and the remote `compute-1` output that arrived during the review. I did not edit existing scripts, report, notebook, completion or progress files. The only files I added are `scripts/acceptance_review_probe.py`, `artifacts/acceptance-review-probe.json`, and this review. Running the required checker rewrote `artifacts/checks.json` and `artifacts/supervisor-audit.json` as check evidence; `artifacts/report.md` was not modified.

**Verdict.** No numerical or event-ledger defect found. F1–F7 and F9 corrections are substantively accurate. The high-cost focal never-mover null is preserved exactly: never-mover welfare in mixed equals the same identities under homogeneous governance, with zero alignment and harm differences. Local and remote scientific ledgers are byte-identical, and the report reproduces from current source. **F8 is only partially corrected:** the report retains a false “only target-dose HHI and system harm vary” claim, contradicted by its own seed table and by independent recomputation. One latent helper defect and several low-severity disclosure/documentation gaps remain. There is no High-severity finding.

## Commands and observed output

1. `python3 -B scripts/check_model.py` (current local artifacts)

```text
PASS event_structure: 12 runs, 961 events in first
PASS timeline_and_targeting: 960 attacks and 21 moves verified against live home state
PASS event_to_results: 12 rows and 492 fields reconcile from events
PASS focal_denominator: nonempty focal denominators; minimum person-periods = 123
PASS independent_supervisor_audit: [...]
PASS report_provenance: 8 report hashes and 4 parameter hashes match
PASS report_semantics: 17 semantic markers present; stale labels absent
CHECKS PASSED: 13/13
```

2. `python3 -B scripts/acceptance_review_probe.py` (independent reconstruction from `events.jsonl`; does not call `run_experiment.summarize`)

```text
events: 11532
runs: 12
report_table_failures: []
replay events.jsonl: canonical == replay == 92f56664…ba76
replay results.csv: canonical == replay == 5b982f4c…c3ce
replay report body after path normalization: match
simulated read-only input: rc=0, input_unchanged=true,
  output_events_match=true, output report has absolute /output path,
  checker rc=0, CHECK PASSED 13/13, input unchanged after checker
default /input-root resolution: /output
```

The probe reconciles all four report tables (cell means, focal/never-mover cohort, action/concentration, seed deltas) against event-derived values: **0 table failures**. It independently confirms 960 attacks, 21 mainstream moves, 0 extremist home moves, 0 inactive extremist activations. Full values are in `artifacts/acceptance-review-probe.json`.

3. Remote `compute-1` output, retrieved at `artifacts/compute-results/compute-1/sandbox-acceptance-01-cpu/`:

```text
job argv: /usr/local/bin/python3 /input/scripts/run_experiment.py
job status native: Result=success, ExecMainStatus=0
remote events.jsonl: 92f5666440703541e53ef227285b22de4ff27fef29a873ab68fd17a389c9ba76 (identical to local)
remote results.csv: 5b982f4c9172c3c63daee30785a1f5c98604c47df67572b32cfdeba642c6c3ce (identical)
remote figure.svg: 5b46f08b9bcf6113890e699434b079f6d5fee6bbfee7e845648073ae73e8a096 (identical)
remote report provenance: 8 report hashes and 4 parameter hashes match
  when `/output/...` is mapped to the retrieved directory
normalized remote report body: equal to local report body
```

Remote `report.md` and `parameters.json` hashes differ from local (`fcfa9f64…` vs `1e93ca81…`; `0ccf2d8d…` vs `9cdf3c55…`) only because the remote artifact directory is `/output` and the local one is `artifacts`. Replacing `/output/` with `artifacts/` and the remote parameters hash with the local one makes the bodies identical; events, results and figure are byte-identical. This is expected path-dependent provenance, not a content mismatch.

4. Synthetic edge probes for stated NA behavior (in `acceptance_review_probe.py`): a zero-harm copy and an empty-focal-denominator copy of the actual events both raise

```text
TypeError: unsupported operand type(s) for +: 'int' and 'NoneType'
```

at `report_diagnostics.py` `_mean`/`_cell_mean` (`focal_welfare` at line 178; `target_hhi` at line 215). Not exercised by the current cells.

## F1–F9 correction accuracy

| Finding | Status | Evidence |
|---|---|---|
| F1 focal metric/composition | **Pass** | Report labels focal-at-activation, changing denominator, fixed-initial cohort, never-movers; focal N 160/141/123; high never-mover gain exactly 0.000; low gain 0.040 from harm. |
| F2 direct transfer plus sorting | **Pass** | Independent decomposition: total 0.225/0.23925; direct 0.120/0.120; residual 0.105/0.11925. Initial platform-2 residents do not move. |
| F3 myopic extremist home rule | **Pass** | Report calls it a chosen assumption, not a double-counting necessity; actual events contain 0 extremist home moves; synthetic migration probe exists. |
| F4 provenance/audit dependency | **Pass** | Local 8 report + 4 parameter hashes match; `supervisor_audit.py` and `report_diagnostics.py` listed; checker persists `supervisor-audit.json`; remote provenance also matches. |
| F5 tie convention | **Pass** | 12-decimal rounding plus stay-first key disclosed; preference-0.3 alternative is ~5.6e-17 better without rounding; analytic regression present. |
| F6 target-dose vs residential HHI | **Pass** | Target-dose HHI .500/.500/1.000/.500; mean residential HHI .375/.375/.337/.334; final mixed/high .333333; distinct labels used. |
| F7 inactivity/action shares | **Pass** | All three shares in report; 0 inactive events; synthetic no-victim/zero-profit probes exist; report says margins unexercised. |
| F8 structural invariance | **Partial** | Denominators and “structural duplicates” statement correct; the “only target-dose HHI and system harm vary” clause is false. See M1. |
| F9 forecast timing | **Pass** | Report explicitly uses preceding period’s end-period mainstream population as denominator and all harm delivered at attack times as numerator; period 0 zero. |

## Preserved null and focal decomposition

Independent event reconstruction (not `summarize`):

| cell | focal N | focal welfare | fixed N | fixed welfare | never N | never welfare | same IDs homogeneous | never gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| homogeneous @ 0.1 | 160 | 0.560 | 160 | 0.560 | 160 | 0.560 | 0.560 | 0.000 |
| homogeneous @ 1.0 | 160 | 0.560 | 160 | 0.560 | 160 | 0.560 | 0.560 | 0.000 |
| mixed @ 0.1 | 141 | 0.646 | 160 | 0.611 | 140 | 0.650 | 0.610 | 0.040 |
| mixed @ 1.0 | 123 | 0.653 | 160 | 0.664 | 120 | 0.660 | 0.660 | 0.000 |

- High-cost mixed never-movers: welfare difference `0.0`; alignment difference `0.0`; harm difference `0.0`. The null result is exact, not a rounding artifact.
- Low-cost mixed never-movers: alignment difference `0.0`; harm difference `-0.040`; welfare difference `+0.040`. The report’s “diverted harm rather than changed alignment” wording is supported.
- The focal-at-activation N falls from 160 to 141 to 123; fixed-initial N remains 160. The report’s composition explanation is supported.
- Actual events: 0 extremist home moves, 0 inactive extremist activations, 960 attacks. Every actual extremist activation attacks.

## Findings

### M1 (Medium) — F8 invariance claim is false and the helper’s invariance set is incomplete

`artifacts/report.md` line 127 states:

> “Across the three seeds, system alignment, mainstream move counts and action shares are identical within `1e-9` in every cell; only target-dose HHI and system harm vary in the last digits…”

The first clause is true. The “only” clause is false, including within the report’s own seed table:

- Seed-level `d system welfare` is `0.116` for seed 11 and `0.115` for seeds 22 and 33 at low cost. System welfare is displayed in the same table and necessarily varies when system harm varies.
- Independent per-cell seed ranges include: low-cost focal welfare `0.000709`, focal harm `0.000709`, fixed-initial welfare `0.000625`, system welfare `0.000500`; high-cost focal welfare `0.000163`, fixed-initial welfare `0.000125`, system welfare `0.000050`. These are not only “last digits” of the reported 3-decimal tables.
- The report’s own “target-dose HHI max range `0.000006`; system harm max range `0.000500`” are correct but do not support “only.”

Cause: `scripts/report_diagnostics.py::build_diagnostics` computes `invariance` over a `watched` set containing only system alignment, mainstream move counts, action shares, target-dose HHI and system harm. `build_report` then prints “only {varying} vary” from that incomplete set. The numerical diagnostics are right; the generated invariance sentence is overbroad. The checker’s `report_semantics` test is marker-based and cannot catch this.

**Recommended correction:** either qualify the sentence to the watched system-level quantities, or add every displayed metric to `watched` and list all varying metrics; explicitly state that system/focal welfare and focal/fixed cohort means inherit harm variation. Add a numeric invariance check to the checker if the sentence remains.

### L1 (Low, latent helper defect) — zero-harm and empty-denominator NA behavior is claimed but crashes report generation

The report says target-dose HHI is “reported only when harm is positive” (line 41) and “An empty denominator would be reported as NA, not silently divided” (line 158). `run_experiment.summarize` does write CSV `None`/empty and `fmt(None)` can print `NA`, but the report diagnostic path does not survive those states:

- A zero-harm copy of the actual events (all attacks inactive, all received harm zero) crashes `build_diagnostics` at `target_hhi` (`_cell_mean` / `_mean`).
- A copy with all `focal_resident_at_activation` flags false crashes at `focal_welfare`.
- Traceback: `TypeError: unsupported operand type(s) for +: 'int' and 'NoneType'` via `report_diagnostics.py:16` and `:145` (call sites `:178`, `:215`).

Current cells are nonempty and positive-harm, so this does **not** affect the submitted numbers or the high-cost null. It is an untested claim/latent defect, not a current-result error. Fix `_mean`/`_cell_mean` to skip or propagate `None` and add explicit NA report tests if the claim is retained.

### L2 (Low, disclosure) — “Extremist payoff reported separately” is not shown in the report

`artifacts/report.md` line 37 says:

> “**Extremist payoff:** reported separately; it is never netted against mainstream harm.”

No extremist payoff table or values appear in `report.md`; the values exist only in `results.csv` (`extremist_mean_payoff` and components). Cell means are approximately `1.160` homogeneous, `1.595` mixed/low, `1.121` mixed/high. If “reported separately” means “in the separate CSV artifact,” the statement is defensible but the report is not self-contained; if it means the report, it is false. Add a small table or cite the CSV fields explicitly. This is relevant to the question about whether extremist activity offsets gains, though action shares and harm already address the mechanism.

### L3 (Low, clarity) — N headers are person-periods, and “not a benefit” wording is ambiguous

- The cohort table’s `focal-at-activation N`, `fixed-initial N` and `never-moving N` are person-periods (`160`, `141`, `123`, `140`, `120`), not agent counts (`8`, `7`, `6`). Label them “person-periods” to prevent the fixed-initial `160` from being read as 160 agents.
- “The focal-at-activation mean is not a benefit to unchanged focal residents” is intended as “not a measure of their benefit.” Read literally it conflicts with the next paragraph’s low-cost `0.040` survivor benefit. Prefer “is not a measure of unchanged residents’ benefit.”

### L4 (Information) — Historical documents remain stale relative to current artifacts

`docs/supervisor-findings.md` still states under “Submission boundary” that the supplement “has NOT been integrated into the generated report,” that the report “remains a draft with known interpretation/provenance defects,” and that the approving edit was denied. The current report is integrated, the hashes match, and remote output exists. The document also preserves the earlier F4 statement that the checker hash is stale and the audit dependency is unlisted, which is no longer true. This is expected preservation of the historical review/disposition, not a current report defect, but the documentation set has no single current status. Do not rewrite history; add a dated current-status pointer if needed. A related source comment in `best_home_extremist` still says “avoiding double counting,” while the report correctly says the omission is a chosen assumption; this is a comment inconsistency, not behavior.

## Provenance, model identity, and remote handling

- **Provenance:** local report lists 8 hashes and `parameters.json` lists 4 source hashes; all match current files. The checker’s `report_provenance` passes. Remote `compute-1` provenance also matches when `/output/...` is mapped to the retrieved directory (8+4). Remote source hashes match `compute-submission.json`.
- **Report/current source:** a fresh replay with current source produced byte-identical `events.jsonl` and `results.csv`; after normalizing artifact paths and the path-dependent parameters hash, its report body is identical to the canonical local report. The current report therefore reproduces from current source for the scientific content.
- **Scientific model:** cell values are unchanged from the historical review (`homogeneous 0.560/0.468/0.032`; `mixed low 0.646/0.583/0.139`; `mixed high 0.653/0.712/0.024`). The event ledger and results are byte-identical to replay. No equation or parameter change was found in the inspected model code; no historical source copy was available for a textual diff, and I did not use git.
- **Actual `/input` → `/output`:** the remote job actually ran `/input/scripts/run_experiment.py` and wrote `/output` artifacts; its report provenance is absolute `/output/...`, `parameters.json` has `artifact_directory: /output`, and the job’s native result reports success (`ExecMainStatus=0`). The local read-only-copy simulation also passed: input files unchanged after both generation and checker, output events matched, checker 13/13. This closes the previously stated “no actual `/input` mount” gap at the output level. I could not hash the remote `/input` tree itself.

**Deployment limits (not current defects):**

- Artifact-root detection uses the resolved script path. A deployment that exposes `/input/scripts` through a symlink resolving outside `/input` would fall back to project artifacts rather than `/output`; the actual mount passed, so this is an untested deployment assumption.
- `ABM_ARTIFACTS` is an unguarded explicit override; pointing it under a read-only `/input` would attempt writes there. The default and `/input`-root detection behave correctly.
- The remote job ran only `run_experiment.py`, not `check_model.py`; the remote output therefore has no remote `checks.json`/`supervisor-audit.json`. The local checker passed on byte-identical ledgers, and remote provenance was independently verified, but “checker passed remotely” is not established.
- `check_report_provenance` verifies listed dependencies, not `report.md`’s own hash; `check_report_semantics` is marker-based. Neither detects M1, and a report edit that preserves markers would pass. This is a verification-coverage limit.

## What is solid

- Event ledger replay and independent aggregation: exact; 12 runs, 11,532 events, 12 result rows; all four report tables reconcile with 0 failures.
- Per-period activation/snapshot integrity, targeting, movement charges, welfare identities, fixed population/prevalence, treatment isolation, and tie regression pass the checker and audit.
- Focal composition correction is real: high-cost focal gain is composition, not survivor benefit; low-cost survivor gain is exactly the diverted `.040` harm; high-cost survivor null is exact.
- Direct alignment transfer `.120` plus mover residual is correct; it is not a sorting-only claim.
- Target-dose HHI is correctly distinguished from independently reconstructed residential HHI.
- Local and remote scientific outputs are identical; remote path handling produces absolute `/output` provenance and valid hashes.

## Bottom line

The submission’s substantive scientific result and the high-cost focal null are intact. The only consequential correction-accuracy defect is **M1**: the F8 invariance sentence is false and the helper’s invariance set is too narrow; it should be fixed before the report is treated as final. **L1** is a latent helper defect/untested claim; **L2–L4** are low-severity disclosure/clarity/documentation issues. There is no numerical or ledger defect and no High-severity finding. This review is scientific critique, not final machinery acceptance or approval; the supervisor should address the consequences.

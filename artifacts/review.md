# Independent review: bounded platform-ecology pilot

**Reviewer scope.** Read-only critique of the actual model and artifacts. No implementation, report, notebook, progress or completion file was edited. The only files I wrote are `scripts/review_probe.py`, `artifacts/review_probe.json` and this review. I ran the two permitted commands:

- `python3 -B scripts/review_probe.py` — independent re-aggregation from `events.jsonl` (not `R.summarize`), snapshot/period integrity, focal decomposition, tie probe, target/residential concentration, report-table and provenance checks.
- `python3 -B scripts/check_model.py` — current suite reports **11/11 PASS**, including the newly added `independent_supervisor_audit`; this rewrote `artifacts/checks.json`.

**Verdict.** No numerical or event-ledger defect found. The reported CSV/table values reconcile with the events; snapshot-per-period ordering is exact; the tie fix currently behaves as documented. The consequential issues are semantic: the headline “focal welfare” is a pre-activation cohort metric whose gain is largely composition, the “sorting” attribution omits a large direct transfer, and the extremist home-choice channel is inert in the experiment. There is also a stale/unlisted checker provenance entry.

## What the probe observed

- 12 runs, 11,532 events, 12 result rows. Independent recomputation matched every CSV field (0 mismatches).
- 0 snapshot/period errors across 12 runs: each period has 24 activations in the documented order followed by 24 unique snapshots; snapshot home equals activation `home_after`; the focal flag equals `home_before == 0`; harm and movement ledgers match.
- 0 cell-mean or seed-delta table mismatches against `results.csv`; all report-listed artifact hashes match.
- 0 extremist home moves in all 12 runs. 960/960 extremist activations were attacks; inactive share is 0.0 in every cell.
- Tie probe: preference `0.3`, home 0, mixed portfolio, zero forecast gives raw home `0.35` versus alternative `0.35000000000000003` (alternative would win by ~5.6e-17). The implementation selects home 0 because of `round(score, 12)` plus the current-home tie key.
- Target-dose HHI: `.500 / 1.000 / .500`; final all-agent residential HHI: `.375 / .337 / .333`.

## Consequential findings

### F1 (High) — “Focal welfare” overstates focal benefit; the high-cost gain is 100% composition

The metric is defined correctly in `artifacts/report.md` §Metrics, but the cell table and seed-delta table present it as focal community welfare. Mechanically, `scripts/run_experiment.py::summarize` selects snapshots by `focal_resident_at_activation` (set from `home_before` at the agent’s own activation) while `alignment`, `movement_cost`, `harm_received` and `welfare` are end-of-period/post-move values. The denominator therefore loses agents who leave focal, and the numerator can contain their destination outcomes.

Probe decomposition (per-run means over three seeds):

| cell | focal N | focal welfare | never-mover N | never-mover welfare | same cohort, homogeneous | leavers |
|---|---:|---:|---:|---:|---:|---|
| homogeneous, either cost | 160 | .560 | 160 | .560 | .560 | 0 |
| mixed, cost 0.1 | 141 | .6460 | 140 | .650 | .610 | 1: agent 11 (pref .5), period 0 |
| mixed, cost 1.0 | 123 | .6528 | 120 | .660 | .660 | 2: agents 11 (p0), 10 (pref .3, p1) |

- **High cost:** the six never-moving focal residents have alignment `.70` and harm `.04` in both homogeneous and mixed, hence welfare `.66` vs `.66`. They are exactly as well off. The reported `+0.093` focal delta comes entirely from removing the two lowest-alignment agents (preferences `.3` and `.5`) from the denominator. Calling this a focal benefit is wrong.
- **Low cost:** the seven never-movers gain only the harm reduction `.04` (focal harm `.04 → 0`); their alignment is unchanged at `.65`. Of the reported `+0.086`, roughly `.040` is a real survivor benefit and `.046` is composition/leaver accounting. The harm reduction is real but redistributional: total target dose on platform 2 is `167.2` over three seeds versus `38.4` on platforms 0+1 in homogeneous.
- `focal_initial_cohort_*` in `results.csv` does not repair this: it tracks leavers’ private gains and is not a platform welfare measure.

References: `scripts/run_experiment.py::summarize` (`focal_snaps = ... if s["focal_resident_at_activation"]`), snapshot construction in `run_one`; `artifacts/report.md` §Metrics first bullet, §Cell means, §Seed-level comparisons; `docs/lab-notebook.md` §Open issues acknowledges composition only for high-vs-low, not for mixed-vs-homogeneous.

**Recommendation:** rename the column to “focal-at-activation cohort,” add focal N, never-mover/end-period-resident and fixed-cohort columns, and state explicitly: “At high cost no surviving focal resident’s alignment or harm changes; the focal-cohort increase is composition. At low cost survivors gain 0.04 from diverted harm.” Do not use this metric to answer whether focal residents are better off.

### F2 (Medium) — The “sorting” mechanism omits a large direct transfer to existing platform-2 residents

`artifacts/report.md` §Mechanism says the mixed portfolio “improves alignment for positive-preference mainstream agents that sort there.” About half of the system alignment gain is not sorting: the four agents initially on platform 2 receive a direct governance-alignment transfer of `2.4/20 = 0.120` in both mixed cells without moving. Movers contribute `0.105` (low cost) and `0.11925` (high cost). Thus low `+0.225` is `0.120` direct + `0.105` sorting; high `+0.23925` is `0.120` direct + `0.11925` sorting. The report’s language is descriptive and explicitly disclaims causality (“no causal or significance claim is made”), so this is an attribution problem, not a causal overclaim.

**Recommendation:** decompose system alignment into direct treatment transfer to initial platform-2 residents versus movers, and describe the result as “direct alignment transfer plus sorting,” not “sorting gains.”

### F3 (Medium) — Extremist home choice is structurally inert; the return-omission rationale is not a logical necessity

`EXTREMIST_IDS` all have preference `-1` and initial homes `0,0,1,1`; every platform except mixed platform 2 is governance `-1`, and mixed platform 2 is `+1`, which is misaligned for preference `-1`. Therefore `best_home_extremist` never finds a profitable move: **0 extremist home moves in 12 runs**. The separate home/target design is implemented, but only the target/action half is exercised. The new `supervisor_audit.py` “extremist migration probe” moves a synthetic extremist from home 2 to 0; it does not show migration in the experiment.

`artifacts/report.md` §Design says “Raid returns are not used again in the home decision, so movement costs are not duplicated,” and `docs/lab-notebook.md` §Corrections says the same return would otherwise “influence two decisions.” That is a modeling preference, not a requirement of separate home/target decisions or of avoiding double counting. One can include an anticipated raid return in a home utility and still choose home once, charge movement once, and attack once. The contract forbids duplicate home decisions and double-charged movement; those are satisfied independently.

**Recommendation:** state that the extremist migration channel is inactive in every cell, so the sequential omission is untested; rephrase it as a behavioral assumption (myopic home choice), not a logical consequence of the contract.

### F4 (Medium) — Provenance is stale and the current checker dependency is unlisted

`artifacts/report.md` §Provenance lists `scripts/check_model.py` as `fa6ea3c2…`; the actual current file hashes to `f40f8e8e…`. All other report-listed hashes (`parameters.json`, `events.jsonl`, `results.csv`, `figure.svg`, `run_experiment.py`) match, and `checks.json`’s artifact hashes match current artifacts, so the experimental outputs are not in question. The mismatch means the report was not regenerated after the checker changed.

The current `check_model.py` imports `scripts/supervisor_audit.py` in `main`, but `artifacts/report.md` §Integrity checks and §Provenance do not mention that file. Running the checker now yields 11/11 with a substantive audit: exact replay, per-period ordering, tie regression, independent home/action/forecast replay, independent aggregation, and SVG labels. That audit closes the earlier tie/independent-aggregation gaps, but it is not reflected in the report’s provenance.

Also, `audit()` returns `residential_concentration` and `mean_paired_contrasts`, but `check_model.py` records only `audit()['checks']`; those diagnostics are discarded. No `artifacts/supervisor-audit.json` exists.

**Recommendation:** regenerate the report or verify script hashes inside `check_model.py`; list `supervisor_audit.py` in provenance and the Integrity section; persist the audit’s residential-HHI and paired-contrast results (or at least a hash) instead of discarding them.

### F5 (Low–Medium) — The tie fix is correct but the report under-discloses a knife-edge

The probe confirms the fix: without rounding, the preference-`0.3` agent’s alternative wins by 5.6e-17; with rounding and the current-home key it stays. `docs/lab-notebook.md` §Corrections records that the pre-fix run changed mixed-low focal welfare from about `.690` to `.646`, so the headline focal result depends on this convention. The current audit now asserts the exact tie, which is good, but `artifacts/report.md` does not mention the tie rule or its sensitivity; the report’s checks description predates the audit.

**Recommendation:** disclose the tie convention and its effect in the report, and keep the explicit tie regression test.

### F6 (Low) — “HHI” is target-dose concentration, not residential concentration

The report defines HHI as squared target shares of delivered dose, which the code implements (`summarize`). But the table header is just “HHI,” and the mechanism sentence “concentrates it on platform 2” can be read as residential concentration. Observed target-dose HHI is `.500 / 1.000 / .500`; final all-agent residential HHI is `.375 / .337 / .333`. Target shares reflect where four extremists choose to attack, not platform size or residential sorting.

**Recommendation:** rename the column “target-dose HHI,” and either surface the audit’s residential HHI or state that residential concentration is not reported. Avoid interpreting target HHI as a platform-count/concentration effect.

### F7 (Low) — Inactivity is never selected, so no inactivity margin is observed

960/960 extremist activations are attacks; inactive share is `0.0` in every cell. With `LOCAL_ACTION_COST = 0.0`, local payoff is strictly positive whenever a local mainstream victim exists, and in these runs every activation has a positive-payoff target. The formal inactive alternative exists and `check_action_alternatives`/the new zero-profit probe test synthetic cases, but the experiment provides no evidence about deterrence or inactivity. `docs/lab-notebook.md` says inactivity “still arises when no mainstream victim exists”; that case does not occur here. The report table also omits local and inactive shares (they exist in `results.csv`).

**Recommendation:** state that inactivity is unexercised in these cells; add inactive/local/cross columns if action shares are claimed as a result.

### F8 (Low) — Seeds are structural duplicates; table omits the decisive denominators

Across seeds, move counts (3 low, 4 high), action shares, target HHI, alignment, and HHI are identical; only harm totals differ in the last digits (`55.6/55.8/55.8` low; `9.66/9.68/9.68` high) because activation order changes the mover’s exposure. The report says seeds vary only through activation order (true), but “three paired seeds” can read as independent replication. Also, the report table omits focal N (`160 → 141 → 123`), fixed-cohort values, and local/inactive shares — the quantities needed to see the F1 composition effect.

**Recommendation:** state the structural invariance explicitly and add focal N plus the never-mover/end-period/fixed-cohort measures to the main table.

### F9 (Low) — Forecast denominator timing is not documented precisely

`run_one` sets `prev_pop` to end-of-period mainstream residents and `prev_harm` to total dose delivered at attack times during the period; `forecast_for` divides the latter by the former. When population changes within a period, this is not the average exposure of a resident who was present at attack time. The report says “prior-period mainstream residents there” without specifying end-of-period. This is consistent with the stated myopic forecast, but the timing should be explicit.

## Scientific-contract compliance

Passes on the explicit contract items: focal platform 0 fixed; preferences, initial homes, population, prevalence and activation order paired across the four cells; mainstream and extremist payoffs reported separately; no netting; exact home/target/action/exposure events; no significance or calibration claims; bundled governance/permeability disclosed; no tuning or parameter sweep. The report explicitly labels the exercise a theoretical diagnostic and disclaims causality.

Gaps against the spirit of the contract: concentration is reported only as target-dose HHI; the fixed initial cohort is in `results.csv` but not in the report table; the inactivity alternative is never exercised; the extremist home channel is never exercised; and the report’s verification/provenance section no longer matches the current checker.

## What is solid

- The event ledger is excellent: exact replay, per-period ordering, unique snapshots, victim sets equal current mainstream residents at the target, dose consistency, movement charged once, and welfare identities all hold.
- Independent aggregation matches every CSV field; report tables match the CSV; artifact hashes match.
- The tie fix is correct and now regression-tested.
- The design is honestly framed as a tracer; the bundling, myopia and non-calibration limitations are stated.

## Recommended priority

1. Fix the focal metric presentation and claims (F1); this is the only finding that changes the substantive answer about focal communities.
2. Reframe the sorting and extremist-home narratives (F2, F3).
3. Regenerate/verify provenance and list `supervisor_audit.py`; persist the audit diagnostics (F4).
4. Add the low-severity disclosures and table columns (F5–F9).

**Review limitations.** I treated `events.jsonl` and `results.csv` as ground truth and did not rerun `run_experiment.py`. The independent aggregation is in `scripts/review_probe.py`; it imports `run_experiment` only for the pure tie probe. The never-mover decomposition is derived from activation move events plus snapshot fields; the exact values are in `artifacts/review_probe.json`. This review is not acceptance authority.

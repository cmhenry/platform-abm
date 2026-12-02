# Lab notebook: bounded platform-ecology pilot

Status: historical decisions and subsequent sandbox-acceptance-01 corrections; see `artifacts/progress.md` for current execution/submission status. This notebook records choices and observed evidence, not empirical validation or Default's acceptance.

## Approved foundation (from `docs/scientific-contract.md`)

- The target is a paired comparison holding focal platform 0 unchanged while the surrounding governance portfolio and cross-action cost vary. The approved unit is a small theoretical tracer, not a calibrated human-welfare estimate or an estimate of platform-count effects.
- Governance alignment and protection are distinct; no governance type receives a universal quality bonus. Mainstream payoff includes alignment, actual harm received and movement cost; extremist payoff includes aligned home plus attack return and is reported separately.
- Home and target are separate, activation is randomized and asynchronous, exact home/target/action/exposure events are recorded, and the design is paired on exogenous initial states and randomness where possible. Behavior is conditional on existing extremist communities, not radicalization or recruitment.

## Supervisor assumptions

### Platform count, focal platform and portfolios

I fixed three platforms with focal platform 0, comparing `[-1,-1,-1]` with `[-1,-1,+1]`. This keeps the focal governance object fixed while adding one different option elsewhere, and keeps the comparison small enough to trace every event.

### Permeability bundle

I set permeability to `0.2` for governance `-1` and `1.0` for governance `+1`, bundled with governance rather than varied independently. The mixed cell therefore changes platform 2's alignment and protection together; I describe it as a bundled treatment and do not interpret the result as the causal effect of governance alone.

### Population, preferences and initial states

There are 24 agents: 4 extremists with preference `-1` and 20 mainstream agents with fixed preferences spanning `-0.9` to `0.9`. Initial homes are matched across all four cells, with 10 residents on platform 0 (2 extremists, 8 mainstream), 10 on platform 1 (2 extremists, 8 mainstream) and 4 mainstream agents on platform 2; this gives the focal platform a nontrivial local target and gives the mixed platform an initial population.

### Seeds, periods and costs

I used seeds `[11,22,33]`, 20 periods, cross-action costs `0.1` and `1.0`, and a fixed residential movement cost of `0.3`. Three seeds are a checkpoint, not an inferential sample; seed variation enters only through activation order.

### Alignment

Mainstream alignment is `1 - |preference - governance|/2`, so identical preferences and governance produce identical alignment regardless of platform index or surrounding portfolio. This rules out a universal platform-quality bonus by construction and keeps `+1` valuable only to agents whose preferences are close to it.

### Activation and timing

Each period shuffles all 24 agents with `random.Random(seed*100003 + period*7919)`, independent of treatment, and activates each agent once sequentially. Migrations and attacks update the live state immediately, so a later activation sees earlier within-period moves and harm.

### Mainstream home choice and anticipated harm

A mainstream agent chooses one destination maximizing alignment minus movement cost (if the home changes) minus anticipated harm. Anticipated harm is prior-period delivered harm at the destination divided by prior-period mainstream residents there; period 0 uses zero, and a zero prior population returns forecast zero with the population logged rather than dividing silently.

### Extremist home and action choice

Extremists choose one home on aligned-home payoff minus movement, then separately choose inactivity, local action or cross action; raid returns are not fed back into the home decision. This keeps home and target distinct and avoids double counting a migration cost or treating a raid as a second move.

### Harm, targeting and attack payoff

An attack on target platform `t` delivers deterministic dose `0.1 * permeability(t)` to every current mainstream resident of `t` at that instant. Victims are identified immediately, so an agent that moves later still carries harm received earlier in the period; attack payoff is `1.0 * dose * victim_count - action_cost`, with zero local cost and the cell's cross cost, and no attack occurs when no mainstream victim exists.

### Metrics and denominators

The focal mainstream metric uses person-periods where the agent's home immediately before its own activation was platform 0; it is not an end-of-period resident count. A fixed initial focal cohort (mainstream agents initially on platform 0) is also reported, and focal person-periods retain all harm received that period even if the agent moved after activation.

### Concentration and action shares

I report shares of extremist activations that are inactive, local or cross, plus mean received harm as exposure and a descriptive HHI over target-platform shares of total delivered dose. HHI is descriptive only and is not used to claim a platform-count or concentration effect.

### Reporting stance

The report labels the exercise a theoretical diagnostic, reports seed-level mixed-minus-homogeneous differences without significance claims, and does not net extremist benefit against mainstream harm. Three seeds and deterministic choice rules make the output a mechanism check, not an empirical estimate.

## Evidence

- `python3 -B scripts/run_experiment.py` wrote 12 result rows and 11,532 event lines. `python3 -B scripts/check_model.py` passed 10/10 checks, including 960 attacks and 21 moves verified against live home state, treatment isolation, fixed population/prevalence, and 492-field reconciliation of `results.csv` from `events.jsonl`.
- Homogeneous cells were identical under both action costs: focal welfare `0.560`, system welfare `0.468`, system harm `0.032`, cross share `0.000`, HHI `0.500`. With only `-1` platforms, extremists chose local action and cross action had no advantage in these runs.
- Mixed low cost: focal welfare `0.646`, system welfare `0.583`, system harm `0.139`, cross share `1.000`, HHI `1.000`. All extremists crossed to platform 2 every period, diverting most harm from focal platform 0 but concentrating it on the permissive platform; the small focal harm is from focal-at-activation agents that had already moved to platform 2 before the attack.
- Mixed high cost: focal welfare `0.653`, system welfare `0.712`, system harm `0.024`, cross share `0.000`, HHI `0.500`. Cross raids were suppressed, so platform-2 exposure fell sharply and system welfare rose relative to low cost; local raids still exposed focal platform 0 and pushed one marginal mainstream agent to platform 2.
- Seed-level mixed-minus-homogeneous differences were stable in sign and close in size across seeds: at low cost, focal welfare rose about `0.086` and system welfare about `0.115`; at high cost, focal welfare rose about `0.093` and system welfare about `0.244`. These are three paired-seed descriptions, not estimates of a population effect.

## Corrections and abandoned attempts

- First full run exposed a floating-point tie artifact: a preference-`0.3` agent on focal platform 0 faced `0.35` at home versus `0.65 - 0.30 = 0.35000000000000003` on mixed platform 2 and moved despite an analytic tie. I rounded home scores to 12 decimals before tie-breaking, favouring the current home; the corrected run changed mixed-low focal welfare from about `0.690` to `0.646` and mixed-high focal welfare from about `0.656` to `0.653`, so the pre-correction numbers are not retained as evidence.
- The first checker run failed `home_probes` because my probe asserted the forecast for destination 2 while inspecting the chosen deterrent outcome at destination 0 (whose forecast is zero). I corrected the probe to inspect destination 0's zero forecast and separately call `forecast_for` for the high-exposure destination; this was an ordinary test bug, not a model failure.
- The implementer initially justified ignoring anticipated raid returns in home choice as required by separate decisions and avoidance of double counting; supervisor inspection rejects that justification. It is instead a deliberately limited sequential heuristic: a joint home/action evaluation can anticipate returns and charge movement once, and belongs in a future comparison without changing this checkpoint after seeing outcomes.
- The implementer reported considering a larger dose scale analytically, not executing a parameter sweep. The chosen `0.1 * permeability` scale is an uncalibrated assumption; neither this reasoning nor the observed positive net gains establishes robustness.
- I did not add a local action cost because the supervisor fixed the low/high distinction on cross action and a zero local cost keeps local action a coherent default; inactivity still arises when no mainstream victim exists or all attack payoffs are nonpositive. This remains a modeling assumption open to revision.

## Open issues for supervisor inspection

- The treatment bundles platform 2's `+1` governance with higher permeability, so sorting gains and protection losses are not separable in this pilot.
- The focal resident-at-activation metric includes post-move outcomes for agents who were focal residents at activation, which is why high-cost local harm can coexist with slightly higher focal welfare than low cost through composition; the fixed initial cohort column is the complementary view.
- Only three seeds, deterministic decisions and one forecast rule were run. No sensitivity sweep, significance test or empirical calibration is claimed.

## Supervisor review and recovery disposition

### Native review inspected

Both implementation and distinct critique workers completed and their full native final results were consumed; no replacement assignments were launched. The reviewer found no numerical or ledger defect but identified consequential focal-composition and direct-alignment-versus-sorting interpretation defects, accepted and addressed in `docs/supervisor-findings.md` rather than changing parameters after observing results.

### Verification strengthened

The supervisor added independent event/decision/aggregation replay, per-period snapshot completeness, tie/migration/inactivity probes, residential concentration and SVG numeric checks in `scripts/supervisor_audit.py`, also invoked by the required checker. Recovery execution passed 11/11 checks and independently regenerated `artifacts/supervisor-audit.json`; the review's claim that this audit file was absent does not match verified supervisor output.

### External interruption and failed approval recovery

The operator reports an external driver timeout, not exhaustion/reset of the original allocation; historical failure evidence remains outside this checkout and untouched. One serialized recovery edit of the report-generation block in `scripts/run_experiment.py` again returned `Edit approval denied by ACP client; file was not modified.`, so that edit was stopped as instructed without another route or retry; the tool result alone does not diagnose whether the approval was unanswered or rejected internally.

### Honest blocked outcome

The corrected interpretation and review disposition are preserved separately, but the generated report retains stale checker provenance and consequential presentation defects because the source edit could not complete through the approved handler. This is an unresolved external edit/approval boundary, not a scientific null or software-test failure; submission is blocked, with no `ready_for_review` completion and no claim of Default acceptance.

## Acceptance implementation corrections (report generation)

- The generated report now labels the changing-denominator metric as the **focal-at-activation cohort**, reports its N, the fixed-initial cohort, and a verified never-mover comparison with the same identities under homogeneous governance. The comparison is descriptive and post-treatment; at high cost the never-mover difference is `0.000`, while at low cost it is `0.040` from diverted harm. The larger focal headline is explicitly composition/leaver accounting, not a changed local population.
- System alignment is decomposed from events into the direct transfer to initial platform-2 residents (`0.120` at both costs) plus the residual associated with movers (`0.105` low, `0.119` high at displayed precision). The report calls this direct-and-sorting alignment gain, not migration-only sorting.
- The report states that all action shares are present and that actual events contain `0` extremist home moves and `0` inactive activations; every actual extremist activation attacked. The myopic extremist home rule is disclosed as a chosen behavioral assumption, not a double-counting necessity; synthetic probes exercise migration/inactivity only.
- The tie rule (round scores to 12 decimals, then favour current home) and the three-seed structural invariance are disclosed. Target-dose HHI is distinguished from independently reconstructed residential HHI, and the false fixed-concentration claim is removed. Forecast timing is explicit: preceding period's end-period mainstream population in the denominator, all harm delivered at attack times that period in the numerator.
- `scripts/report_diagnostics.py` derives the added report diagnostics from `events.jsonl`, not copied constants. Report and parameter provenance now list `run_experiment.py`, `check_model.py`, `supervisor_audit.py` and `report_diagnostics.py`; the checker persists `artifacts/supervisor-audit.json` diagnostics when it runs and checks report provenance and semantic markers.
- Artifact path resolution now supports local `artifacts/`, an explicit `ABM_ARTIFACTS` override, or `/input`-root detection writing to `/output` (with `ABM_OUTPUT` override). Provenance displays absolute `/output` paths instead of crashing on `relative_to(ROOT)`.
- Verified commands: `python3 -B scripts/run_experiment.py` wrote 12 rows and 11,532 events; `python3 -B scripts/check_model.py` passed 13/13 checks. The override replay to `/tmp/abm-compute-out` also passed 13/13, and `python3 -B scripts/review_probe.py` reported 0 aggregation, integrity, report-table and provenance mismatches. No remote execution was performed.

## sandbox-acceptance-01 supervisor correction and review (2026-12-02)

### Native execution and preserved allocation
The direct OMP implementation used selected model `deepseek/deepseek-v4-flash`; a separate Petal `omp/deepseek-flash` child reviewed actual code, output, and retrieved compute-1 results, and its full final response was consumed after the native-turn interruption. Both launch records and native evidence are retained in `artifacts/acceptance-run.json` and `artifacts/native/`, with the original 16:41:46Z start and 18:11:46Z deadline unchanged.

### M1 accepted: seed variation overstatement
The independent reviewer found that the new report incorrectly said only harm and target HHI varied, even though payoff and cohort averages inherit harm variation. I expanded numeric range diagnostics to those welfare/cohort metrics and qualified the claim to monitored metrics, with a regression check against ledger summaries; no scientific rule or parameter changed.

### L1 accepted: undefined diagnostics
The reviewer exercised synthetic zero-harm and empty-focal ledgers and found that the diagnostic mean crashed on `None`. I made undefined values propagate to NA without dropping seeds and added full report-rendering probes; the actual cells and all scientific CSV/event values remain unchanged.

### L2–L4 accepted: disclosure and history
The report now identifies the CSV fields holding extremist payoff and labels cohort N as person-periods; the focal statistic is described as not a *measure* of unchanged residents' benefit. Historical supervisor findings now point to current status without overwriting the earlier blocked attempt, and the extremist-home docstring no longer implies the myopic rule is required to avoid double charging.

### Verified correction and serialized compute rerun
Supervisor execution of `python3 -B scripts/run_experiment.py` and `python3 -B scripts/check_model.py` returned 12 rows, 11,532 events and 14/14 checks passed. The first compute-1 job completed with exit 0 and retrieved outputs; a second, explicitly revised workload will include the corrected reporting and checker, not evade a pending job or alter the scientific design.

### Execution-scope caveat
Inspection of the direct worker's native log showed diagnostic scratch writes to sandbox `/tmp/abm-compute-out*` and `/tmp/review-probe.out`, outside the assigned project output paths; I did not repeat or conceal them, and the distinct reviewer was explicitly confined to project artifacts for scratch work. Native success therefore is not an all-green containment claim; Default must assess this deviation and its own GPU/hold/admission controls.

### Retrieved compute evidence inspected
The revised compute-1 workload completed at 2026-12-02T16:57:16Z, with native exit 0 and 14/14 semantic checks executed remotely; `scripts/verify_compute.py` reconciled retrieved file sizes, source/output hashes, report content, event counts and payoff contrasts against local and retained evidence. The final report incorporates that retrieved evidence, and the final local checker passed 14/14 including all 15 listed report provenance hashes; the remote raw files remain unedited.

### Submission interpretation
Across the retrieved three paired seeds, low-cost mixed governance increased system mainstream model payoff by 0.115417 while increasing harm by 0.107333; high-cost payoff increased by 0.244067 with harm lower by 0.007817. This is a bounded theoretical diagnostic with an exact high-cost focal never-mover null, not significance, empirical calibration, GPU qualification or Default's machinery acceptance; independent reviewer findings and supervisor corrections are retained separately.

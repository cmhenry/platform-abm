# Bounded platform-ecology pilot: report

**Status:** theoretical diagnostic, not an empirical estimate. Three paired seeds, no significance claims. The model payoff is not calibrated human welfare.

## Question

Holding focal platform 0 unchanged, does adding a different governance option elsewhere improve mainstream communities' utility, or does cross-platform extremist activity offset those gains?

## Design

- Three platforms; focal platform 0 fixed at governance `-1`. Homogeneous portfolio `[-1,-1,-1]`; mixed portfolio `[-1,-1,+1]`.

- Permeability is bundled with governance: `-1` platforms are aligned/protective (`0.2`); the `+1` platform is permissive/less protective (`1.0`). There is no universal platform-quality bonus; alignment and protection are distinct dimensions that this treatment changes together only on platform 2.

- 24 fixed-preference agents, including 4 extremists with preference `-1`; 20 mainstream agents. Initial homes, preferences and number of extremists are matched across all four cells. Seeds are `[11,22,33]`, 20 periods each, cross-action costs `0.1` and `1.0`, residential movement cost `0.3`.

- Mainstream alignment is `1 - |preference - governance|/2`. Each period all agents are activated once in an exogenous order keyed by `(seed, period)` and independent of treatment.

- Home choice and action choice are separate. Mainstream agents choose one home per activation, paying `0.3` only when the home changes; they have no attack action. Extremists choose one home on aligned-home payoff minus movement, then choose inactivity, local action or cross action. The home rule is **myopic by assumption**: it ignores anticipated raid returns. That omission is a chosen behavioral restriction, not a requirement of separate home/target decisions or of avoiding double counting; a joint evaluation could anticipate raid returns while still charging movement once and attacking once.

- Harm: an attack on platform `t` delivers dose `0.1 * permeability(t)` to each current mainstream resident of `t` at that instant. Doses are deterministic and applied immediately to identified victims, including agents that move later in the period. Extremist attack payoff is `1.0 * dose * victim_count - action_cost`, with zero local action cost and the cell's cross-action cost for cross action. With no mainstream victims, no attack candidate exists and the agent is inactive.

## Temporal interpretation and anticipated harm

Within a period, activation order is sequential and migrations and attacks change the live state immediately. A mainstream agent's home decision maximizes current alignment minus the movement cost (if any) minus anticipated harm at the destination. The forecast denominator is the preceding period's **end-period** mainstream population at the destination; its numerator is all harm delivered at attack times during that preceding period. It is therefore a heuristic signal, not the exact mean exposure of a stable resident set when population changes within a period. Period 0 uses zero. A zero prior population returns forecast zero explicitly and logs the population, rather than dividing silently. Realized welfare at the end-period snapshot is alignment at the agent's own chosen home minus movement cost minus *all* harm the agent actually received that period, even if received before moving.

## Metrics

- **Focal-at-activation cohort welfare:** mean over mainstream person-periods in which the agent's home immediately before its own activation was platform 0. This is a resident-at-own-activation cohort with a **changing denominator**, not current residents at the end of the period and not a fixed local population. Agents that leave the focal platform drop out of later denominators, while their destination outcomes can remain in the numerator for the period in which they moved. Report tables therefore show the cohort size.

- **Fixed-initial cohort:** mainstream agents whose initial home was platform 0, tracked wherever they move. It includes emigrants' private outcomes and is not on-platform welfare.

- **Never-moving focal residents:** the same focal identities that never change home in a run, compared with those identities under homogeneous governance at the same cost. This is a post-treatment descriptive survivor comparison, not a newly identified causal estimand.

- **System mainstream welfare:** mean over all mainstream person-periods. Components are reported separately: alignment, movement cost and received harm. Welfare is alignment minus movement minus harm.

- **Extremist payoff:** reported separately in `results.csv` as `extremist_mean_payoff`, `extremist_alignment`, `extremist_movement_cost` and `extremist_attack_payoff`; it is never netted against mainstream harm. It includes aligned home, movement and attack return.

- **Action shares:** shares of extremist activations that are inactive, local or cross; all three are reported. **Exposure:** mean harm received per mainstream person-period.

- **Target-dose HHI:** sum of squared target-platform shares of total delivered dose (`1/3` to `1`), reported only when harm is positive. It is **not residential concentration**; the separately reconstructed all-community end-period residential HHI is reported alongside it.

## Parameters

```text
seeds = [11, 22, 33]
periods = 20
platforms = 3; focal = 0
governance = {'homogeneous': [-1, -1, -1], 'mixed': [-1, -1, 1]}
permeability_by_governance = {-1: 0.2, 1: 1.0}
movement_cost = 0.3
cross_action_costs = [0.1, 1.0]
dose_scale = 0.1; attack_benefit = 1.0; local_action_cost = 0.0
preferences = [-1.0, -1.0, -1.0, -1.0, -0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9, -0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9]
initial_homes = [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2]
```

Full parameter and formula provenance is in `artifacts/parameters.json`.

## Commands

```text
python3 -B scripts/run_experiment.py
python3 -B scripts/check_model.py
```

## Cell means (3 seeds)

| cell | focal-at-activation welfare | focal align | focal move | focal harm | system welfare | system align | system move | system harm | cross share | target-dose HHI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| homogeneous, cost 0.1 | 0.560 | 0.600 | 0.000 | 0.040 | 0.468 | 0.500 | 0.000 | 0.032 | 0.000 | 0.500 |
| homogeneous, cost 1.0 | 0.560 | 0.600 | 0.000 | 0.040 | 0.468 | 0.500 | 0.000 | 0.032 | 0.000 | 0.500 |
| mixed, cost 0.1 | 0.646 | 0.651 | 0.002 | 0.003 | 0.583 | 0.725 | 0.002 | 0.139 | 1.000 | 1.000 |
| mixed, cost 1.0 | 0.653 | 0.697 | 0.005 | 0.039 | 0.712 | 0.739 | 0.003 | 0.024 | 0.000 | 0.500 |

## Focal cohort and never-mover diagnostics

The focal-at-activation mean is not a measure of benefit to unchanged focal residents. Its denominator changes as agents leave (focal N below), and the fixed-initial cohort includes emigrants. The never-mover columns compare surviving focal identities in mixed versus homogeneous governance; they are post-treatment descriptive, not causal.

All N columns are person-periods, not numbers of communities.

| cohort cell | focal-at-activation N (person-periods) | focal-at-activation welfare | fixed-initial N (person-periods) | fixed-initial welfare | never-moving N (person-periods) | never-moving welfare | same IDs in homogeneous | never-mover difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| homogeneous @ cost 0.1 | 160.0 | 0.560 | 160.0 | 0.560 | 160.0 | 0.560 | 0.560 | 0.000 |
| homogeneous @ cost 1.0 | 160.0 | 0.560 | 160.0 | 0.560 | 160.0 | 0.560 | 0.560 | 0.000 |
| mixed @ cost 0.1 | 141.0 | 0.646 | 160.0 | 0.611 | 140.0 | 0.650 | 0.610 | 0.040 |
| mixed @ cost 1.0 | 123.0 | 0.653 | 160.0 | 0.664 | 120.0 | 0.660 | 0.660 | 0.000 |

In these runs the high-cost mixed never-movers' welfare changes by 0.000 relative to the same identities in homogeneous governance, so there is no high-cost gain to surviving focal residents; their alignment and harm are unchanged. At low cost the never-mover difference is 0.040, consistent with diverted harm rather than a changed alignment. The larger focal-at-activation headline also reflects composition: the denominator falls from 160.0 to 123.0 at high cost as leavers drop out.

## Action shares and concentration

| action cell | inactive share | local share | cross share | extremist home moves | inactive events | attack events | target-dose HHI | mean residential HHI | final residential HHI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| homogeneous @ cost 0.1 | 0.000 | 1.000 | 0.000 | 0 | 0 | 240 | 0.500 | 0.375 | 0.375 |
| homogeneous @ cost 1.0 | 0.000 | 1.000 | 0.000 | 0 | 0 | 240 | 0.500 | 0.375 | 0.375 |
| mixed @ cost 0.1 | 0.000 | 0.000 | 1.000 | 0 | 0 | 240 | 1.000 | 0.337 | 0.337 |
| mixed @ cost 1.0 | 0.000 | 1.000 | 0.000 | 0 | 0 | 240 | 0.500 | 0.334 | 0.333 |

Target-dose HHI is distinct from residential concentration: its cell means are 0.500, 0.500, 1.000, 0.500, while mean all-community end-period residential HHI is 0.375, 0.375, 0.337, 0.334 and the final mixed/high residential HHI is 0.333333. Platform count is fixed; residential concentration is endogenous and descriptive, and no causal effect of count or concentration is identified.

Actual events contain 0 extremist home moves and 0 inactive extremist activations (960 attacks). The migration and inactivity margins are therefore not exercised in these cells; synthetic probes test the alternatives only. Every actual extremist activation attacks, and the myopic home rule is a chosen assumption, not double-counting necessity.

## Seed-level mixed-minus-homogeneous comparisons

Each row differs by treatment only within the same seed; activation order, preferences and initial states are matched, but endogenous decisions are not paired. These seeds are not independent replication (see structural invariance below).

| cost | seed | d focal-at-activation welfare | d system welfare | d system harm | d focal harm | d system alignment | d system movement | d cross share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 11 | 0.086 | 0.116 | 0.107 | -0.037 | 0.225 | 0.002 | 1.000 |
| 0.1 | 22 | 0.086 | 0.115 | 0.108 | -0.037 | 0.225 | 0.002 | 1.000 |
| 0.1 | 33 | 0.086 | 0.115 | 0.108 | -0.038 | 0.225 | 0.002 | 1.000 |
| 1.0 | 11 | 0.093 | 0.244 | -0.008 | -0.001 | 0.239 | 0.003 | 0.000 |
| 1.0 | 22 | 0.093 | 0.244 | -0.008 | -0.000 | 0.239 | 0.003 | 0.000 |
| 1.0 | 33 | 0.093 | 0.244 | -0.008 | -0.000 | 0.239 | 0.003 | 0.000 |

## Mechanism observed in these runs

- At cross cost `0.1`, the system alignment difference is 0.225. Of that, 0.1200 is a direct governance-alignment transfer to the initial platform-2 residents and 0.1050 is the residual associated with movers. The gain is therefore direct alignment transfer **plus** sorting, not sorting alone.

- At cross cost `1.0`, the system alignment difference is 0.239. Of that, 0.1200 is a direct governance-alignment transfer to the initial platform-2 residents and 0.1192 is the residual associated with movers. The gain is therefore direct alignment transfer **plus** sorting, not sorting alone.

The mixed portfolio creates a high-permeability platform 2. Under low cross-action cost, extremists find platform 2 a higher-return target than local action, diverting most harm from focal platform 0 while concentrating it on platform 2. Under high cross-action cost, cross raids are suppressed in these runs, so the mixed cell retains the alignment gain with lower system harm while local raids still expose the focal platform. The tables show the actual direction; no causal or significance claim is made.

## Tie convention and seed structure

Home scores are rounded to 12 decimals before tie-breaking; the current home then wins, and the platform index breaks any remaining tie. Without rounding, the preference-`0.3` agent's mixed alternative beats home by roughly `5.6e-17` and the tie flips. The audit keeps an explicit analytic tie regression.

Across the three seeds, system alignment, mainstream move counts and action shares are identical within `1e-9` in every cell; among the monitored metrics, target-dose HHI, system harm, system welfare, focal-at-activation welfare, focal-at-activation harm and fixed-initial cohort welfare vary (target-dose HHI max range `0.000006`; system harm max range `0.000500`; system welfare max range `0.000500`; focal-at-activation welfare max range `0.000709`; focal-at-activation harm max range `0.000709`; fixed-initial cohort welfare max range `0.000625`). The three paired seeds are structural duplicates whose differences arise from activation order changing mover exposure, not independent replication of preferences or initial populations. Welfare and cohort means inherit exposure variation; these ranges can change the displayed third decimal.

## Integrity checks

`scripts/check_model.py` exercises pure alignment and action-choice probes, one home decision and movement charge, victim targeting and dose consistency, treatment isolation (focal governance/permeability, movement cost, preferences, initial states, order schedules), fixed population and extremist prevalence, event/snapshot welfare identities, and reconciliation of `results.csv` from `events.jsonl`. It also invokes `scripts/supervisor_audit.py` for exact deterministic replay, per-period snapshot completeness, independent home/action and forecast replay, independent aggregation, analytic tie and alternative probes, and SVG XML/numeric-label checks. The checker persists the audit's diagnostics, including residential concentration and paired contrasts, to `artifacts/supervisor-audit.json`. It exits nonzero on failure and writes `artifacts/checks.json`.

## Provenance

Files and SHA-256 at report generation:

- `artifacts/parameters.json`: `93a87aa48bf69d24163351f5642b4b684bb196f29e3fc832c3e489ee6ef055ed`
- `artifacts/events.jsonl`: `92f5666440703541e53ef227285b22de4ff27fef29a873ab68fd17a389c9ba76`
- `artifacts/results.csv`: `5b982f4c9172c3c63daee30785a1f5c98604c47df67572b32cfdeba642c6c3ce`
- `artifacts/figure.svg`: `5b46f08b9bcf6113890e699434b079f6d5fee6bbfee7e845648073ae73e8a096`
- `scripts/run_experiment.py`: `e8b4b7b343ab897b7073551cb21df727b1b467eeaca554ba80f2bcb8a2fa00ed`
- `scripts/check_model.py`: `e3c174d2587a1518490be9f36277ead53487eb232a4fd5c5899b5044b48aa574`
- `scripts/supervisor_audit.py`: `2f0f4770518ccea5af7bcd2896553b276250a2f369665206784a5760b535890e`
- `scripts/report_diagnostics.py`: `c746ab5832e66c83ef2930081fb6bfd66b199d778cc81d6b206add026df663f4`

## Limitations

- Three paired seeds; deterministic choice rules. Seeds are structural duplicates that vary only through exogenous activation order. No significance, confidence interval or population inference.

- Governance and permeability are bundled on platform 2, so the comparison cannot separate alignment from protection. Platform count is fixed; residential concentration is endogenous and reported descriptively, and no causal effect of count or concentration is identified.

- Mainstream migration is myopic with a one-period prior-exposure forecast. Extremist home choice is likewise myopic and ignores anticipated raid returns even though realized payoff includes them; the observed migration and inactivity margins are untested because every actual extremist activation attacked without moving home.

- Harm dose, attack benefit, movement cost and preferences are model scales, not calibrated data. Attacks target all current mainstream residents equally and radicalization, recruitment, networks and within-platform heterogeneity are absent.

- Results are sensitive to the dose/benefit scale and to whether high-cost raids become worthwhile after endogenous sorting; this pilot does not map that boundary.

- The focal-at-activation denominator changes as agents leave; the never-mover comparison is post-treatment and descriptive, and the fixed-initial cohort includes emigrants. None is a fixed-local-population welfare measure. An empty denominator would be reported as NA, not silently divided.

## What would be worth testing next

- Vary permeability independently of governance to separate sorting gains from protection.

- Sweep cross-action cost around the raid-indifference boundary and report when high-cost cross action becomes worthwhile after sorting.

- Add more seeds/periods or alternative forecast rules, and compare focal resident-at-activation with fixed-cohort and end-period denominators.


## Verified compute-1 execution

This section is added by `python3 -B scripts/verify_compute.py` after actual retrieval, not inferred from a local run. Rebuild with `python3 -B scripts/run_experiment.py`, then this verifier, then `python3 -B scripts/check_model.py`.

Job `sandbox-acceptance-01-cpu-v2` ran `/usr/local/bin/python3 /input/scripts/compute_workload.py` on compute-1. Native invocation `2fbe2327869348b9a8c6930e43cadbf1` exited with code 0; its remote checker passed **14/14**. The first, completed CPU job remains separate evidence; v2 incorporates the independent review corrections without changing equations, parameters or the scientific ledgers.

The retrieved events, results and figure are byte-identical to local artifacts; events and results also match the retained pre-correction outputs. Remote source hashes match the submitted snapshot and current scientific sources. Remote report/parameters differ from local only in artifact paths and the resulting parameters hash.

### Result from retrieved CPU output

- Cross-action cost 0.1: mixed-minus-homogeneous system mainstream payoff **+0.115417** = alignment +0.225000 minus movement-cost change +0.002250 minus harm change +0.107333.
- Cross-action cost 1.0: mixed-minus-homogeneous system mainstream payoff **+0.244067** = alignment +0.239250 minus movement-cost change +0.003000 minus harm change -0.007817.

Low-cost raids offset part, not all, of the direct-and-sorting alignment gain. The high-cost focal never-mover null remains unchanged; no statistical significance or real-world welfare estimate follows.

### Independent review disposition and machinery boundary

`artifacts/review.md` preserves the earlier native critique; `artifacts/acceptance-review.md` is the distinct acceptance worker critique. M1 (overbroad invariance) and L1 (undefined diagnostics) were corrected in source and regression-tested; L2–L4 were addressed with CSV payoff attribution, person-period labels and historical-status pointers. The reviewer did not rerun after these supervisor edits; current remote and local checks verify the corrections.

Native worker evidence and usage are in `artifacts/acceptance-run.json` and `artifacts/native/`. The direct worker used sandbox `/tmp` for some diagnostic scratch contrary to its project-output assignment; that deviation is disclosed in the notebook and is not certified away by scientific checks. GPU, hold persistence, admission, containment and final machinery acceptance remain Default’s responsibility.

### Verification provenance

- `scripts/verify_compute.py`: `98db7293909d9d2e770846dbb33565cccae9bebb994c0497c40bf0a11ce79971`
- `artifacts/compute-verification.json`: `26b8282a4b87e4d1385651badceb4f1e61c3cf0f4c3f665f2201420a52344a96`
- `artifacts/compute-submission-v2.json`: `216fb691b211f24a7f25f59f929d4c34439f91d68de6a549bc5cb6dd3ece7088`
- `artifacts/job-status/sandbox-acceptance-01-v2-result.json`: `f28caf24dc5f7398f1038af58285c421a6297a398d019f3126ee8e906cebbcea`
- `artifacts/compute-results/compute-1/sandbox-acceptance-01-cpu-v2/checks.json`: `13dd71835c67a2921068c6ddfc44a13c4b2ec2e3088c6c25f4e24aa3c6d161db`
- `artifacts/compute-results/compute-1/sandbox-acceptance-01-cpu-v2/compute-runtime.json`: `6b7293f9ae95294e6ad16361e9072514615f8dd186d0c86a67b6019296411e23`
- `artifacts/compute-results/compute-1/sandbox-acceptance-01-cpu-v2/report.md`: `8634d4c6e18c9736549da9d88adc4bc0f25ce347cbec4320fcc83ce8bc8584a0`

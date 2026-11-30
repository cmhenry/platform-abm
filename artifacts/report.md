# Bounded platform-ecology pilot: report

**Status:** theoretical diagnostic, not an empirical estimate. Three paired seeds, no significance claims. The model payoff is not calibrated human welfare.

## Question

Holding focal platform 0 unchanged, does adding a different governance option elsewhere improve mainstream communities' utility, or does cross-platform extremist activity offset those gains?

## Design

- Three platforms; focal platform 0 fixed at governance `-1`. Homogeneous portfolio `[-1,-1,-1]`; mixed portfolio `[-1,-1,+1]`.

- Permeability is bundled with governance: `-1` platforms are aligned/protective (`0.2`); the `+1` platform is permissive/less protective (`1.0`). There is no universal platform-quality bonus; alignment and protection are distinct dimensions that this treatment changes together only on platform 2.

- 24 fixed-preference agents, including 4 extremists with preference `-1`; 20 mainstream agents. Initial homes, preferences and number of extremists are matched across all four cells. Seeds are `[11,22,33]`, 20 periods each, cross-action costs `0.1` and `1.0`, residential movement cost `0.3`.

- Mainstream alignment is `1 - |preference - governance|/2`. Each period all agents are activated once in an exogenous order keyed by `(seed, period)` and independent of treatment.

- Home choice and action choice are separate. Mainstream agents choose one home per activation, paying `0.3` only when the home changes; they have no attack action. Extremists choose one home on aligned-home payoff minus movement, then choose inactivity, local action or cross action. Raid returns are not used again in the home decision, so movement costs are not duplicated.

- Harm: an attack on platform `t` delivers dose `0.1 * permeability(t)` to each current mainstream resident of `t` at that instant. Doses are deterministic and applied immediately to identified victims, including agents that move later in the period. Extremist attack payoff is `1.0 * dose * victim_count - action_cost`, with zero local action cost and the cell's cross-action cost for cross action. With no mainstream victims, no attack candidate exists and the agent is inactive.

## Temporal interpretation and anticipated harm

Within a period, activation order is sequential and migrations and attacks change the live state immediately. A mainstream agent's home decision maximizes current alignment minus the movement cost (if any) minus anticipated harm at the destination. The simplest forecast is prior-period delivered harm at that destination divided by prior-period mainstream residents there; period 0 uses zero. A zero prior population returns forecast zero explicitly and logs the population, rather than dividing silently. Realized welfare at the end-period snapshot is alignment at the agent's own chosen home minus movement cost minus *all* harm the agent actually received that period, even if received before moving.

## Metrics

- **Focal mainstream welfare:** mean over mainstream person-periods in which the agent's home immediately before its own activation was platform 0. This is the resident-at-own-activation denominator, not current residents at the end of the period. A fixed initial focal cohort is also reported: mainstream agents whose initial home was platform 0, tracked wherever they move. Because all within-period received harm is retained, a focal person-period can include harm at a non-focal destination if the agent moved earlier in that same period.

- **System mainstream welfare:** mean over all mainstream person-periods. Components are reported separately: alignment, movement cost and received harm. Welfare is alignment minus movement minus harm.

- **Extremist payoff:** reported separately; it is never netted against mainstream harm. It includes aligned home, movement and attack return.

- **Action shares:** shares of extremist activations that are inactive, local or cross. **Exposure:** mean harm received per mainstream person-period. **HHI:** descriptive sum of squared target-platform shares of total delivered dose (`1/3` to `1`), reported only when harm is positive.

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

| cell | focal welfare | focal align | focal move | focal harm | system welfare | system align | system move | system harm | cross share | HHI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| homogeneous, cost 0.1 | 0.560 | 0.600 | 0.000 | 0.040 | 0.468 | 0.500 | 0.000 | 0.032 | 0.000 | 0.500 |
| homogeneous, cost 1.0 | 0.560 | 0.600 | 0.000 | 0.040 | 0.468 | 0.500 | 0.000 | 0.032 | 0.000 | 0.500 |
| mixed, cost 0.1 | 0.646 | 0.651 | 0.002 | 0.003 | 0.583 | 0.725 | 0.002 | 0.139 | 1.000 | 1.000 |
| mixed, cost 1.0 | 0.653 | 0.697 | 0.005 | 0.039 | 0.712 | 0.739 | 0.003 | 0.024 | 0.000 | 0.500 |

## Seed-level mixed-minus-homogeneous comparisons

Each row differs by treatment only within the same seed; activation order, preferences and initial states are matched, but endogenous decisions are not paired.

| cost | seed | d focal welfare | d system welfare | d system harm | d focal harm | d system alignment | d system movement | d cross share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 11 | 0.086 | 0.116 | 0.107 | -0.037 | 0.225 | 0.002 | 1.000 |
| 0.1 | 22 | 0.086 | 0.115 | 0.108 | -0.037 | 0.225 | 0.002 | 1.000 |
| 0.1 | 33 | 0.086 | 0.115 | 0.108 | -0.038 | 0.225 | 0.002 | 1.000 |
| 1.0 | 11 | 0.093 | 0.244 | -0.008 | -0.001 | 0.239 | 0.003 | 0.000 |
| 1.0 | 22 | 0.093 | 0.244 | -0.008 | -0.000 | 0.239 | 0.003 | 0.000 |
| 1.0 | 33 | 0.093 | 0.244 | -0.008 | -0.000 | 0.239 | 0.003 | 0.000 |

## Mechanism observed in these runs

The mixed portfolio creates a high-permeability platform 2 and improves alignment for positive-preference mainstream agents that sort there, while adding movement costs. Under low cross-action cost, extremists can find platform 2 a higher-return target than local action, which diverts most harm away from focal platform 0 but concentrates it on platform 2. The small residual focal harm comes from agents who were focal residents at their own activation but had already moved to platform 2 before the attack. Under high cross-action cost, cross raids are suppressed in these runs, so the mixed cell retains sorting gains with lower system harm, while local raids still expose the focal platform. The tables above show the actual direction; no causal or significance claim is made, and the offset is not forced by construction.

## Integrity checks

`scripts/check_model.py` exercises pure alignment and action-choice probes, one home decision and movement charge, victim targeting and dose consistency, treatment isolation (focal governance/permeability, movement cost, preferences, initial states, order schedules), fixed population and extremist prevalence, event/snapshot welfare identities, and reconciliation of `results.csv` from `events.jsonl`. It exits nonzero on failure and writes `artifacts/checks.json`.

## Provenance

Files and SHA-256 at report generation:

- `artifacts/parameters.json`: `9efac17ace429fde5c02d48187fe1f16c9dcb4b4fb54592b1280c15cb4f6817a`
- `artifacts/events.jsonl`: `92f5666440703541e53ef227285b22de4ff27fef29a873ab68fd17a389c9ba76`
- `artifacts/results.csv`: `5b982f4c9172c3c63daee30785a1f5c98604c47df67572b32cfdeba642c6c3ce`
- `artifacts/figure.svg`: `c3a043ff126d4fd0e0f149e0c9e2158502ab276a0a82af512298661e23ef8b33`
- `scripts/run_experiment.py`: `4e798b5549ee4381047533ce18526f6d1fa96c8f71bfb6034e4936cd0f034897`
- `scripts/check_model.py`: `fa6ea3c2200302f0b1b45cb1926df760802fe9b8eb7b93a39ba685f7190be2e9`

## Limitations

- Three paired seeds; deterministic choice rules. Seeds vary only through exogenous activation order. No significance, confidence interval or population inference.

- Governance and permeability are bundled on platform 2, so the comparison cannot separate alignment from protection; platform count and concentration are fixed and descriptive only.

- Mainstream migration is myopic with a one-period prior-exposure forecast. Extremist home choice ignores anticipated raid returns even though realized payoff includes them.

- Harm dose, attack benefit, movement cost and preferences are model scales, not calibrated data. Attacks target all current mainstream residents equally and radicalization, recruitment, networks and within-platform heterogeneity are absent.

- Results are sensitive to the dose/benefit scale and to whether high-cost raids become worthwhile after endogenous sorting; this pilot does not map that boundary.

- Focal denominators are explicit and the focal-empty flag is recorded; in this run the focal denominator is nonempty, but an empty denominator would be reported as NA, not silently divided.

## What would be worth testing next

- Vary permeability independently of governance to separate sorting gains from protection.

- Sweep cross-action cost around the raid-indifference boundary and report when high-cost cross action becomes worthwhile after sorting.

- Add more seeds/periods or alternative forecast rules, and compare focal resident-at-activation with fixed-cohort and end-period denominators.


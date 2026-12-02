> Historical disposition of the earlier interrupted attempt, preserved below. Current sandbox-acceptance-01 status (2026-12-02): the report-generation corrections are integrated; the new independent review and its disposition are in `artifacts/acceptance-review.md` and `docs/lab-notebook.md`. See `artifacts/progress.md` for current execution/submission status; historical statements about blocked edits below are not current status.

## Supervisor interpretation and inspection

The mixed portfolio improved system mainstream model payoff in all three paired seeds at both cross-action costs. At low cost the mean difference decomposes as +0.225000 alignment minus 0.002250 movement minus 0.107333 additional harm = +0.115417 payoff; raids offset part, not all, of the sorting gain. At high cost the corresponding difference is +0.244067, with slightly lower received harm than homogeneous governance. These are within-model contrasts for one bundled intervention, not real-world causal estimates.

The changing focal-resident composition is consequential: mean mixed-minus-homogeneous payoff is +0.085981 (low cost) and +0.092818 (high cost) for pre-activation focal residents, but +0.050833 and +0.104042 for the fixed initial focal cohort. Neither resident metric measures a fixed local population's governance benefit, and received harm in that metric may occur after moving off the focal platform.

### Mechanical effects and retained assumptions

All extremists begin at maximally aligned homes, and their home heuristic ignores anticipated action returns; consequently none migrate in this checkpoint. This is an assumption, NOT a requirement of separating home and target or avoiding double charging: joint home/action evaluation could anticipate attack returns while charging movement once. Zero local action cost makes attacking strictly preferable to inactivity whenever a positive-dose local victim exists; no inactivity is observed in the experiment although no-victim and zero-profit inactivity are tested. The sharp low/high action switch is therefore strongly conditional on these selected scales and populations, not a general emergence claim.

Alignment gains are mechanically available when another governance position is added, but realized net payoff also depends on sorting, movement and actual exposure; a positive net gain is not guaranteed by the payoff identity. Dose is proportional to every victim without a total effort budget, so population concentration can mechanically raise attack returns. No robustness or statistical significance is claimed.

The forecast denominator is the preceding period's END-period mainstream population, while its numerator includes all harm delivered there throughout that period; it is a heuristic signal rather than the exact mean exposure of a stable resident set. First-period forecasts are zero. The final choice scores are rounded to 12 decimals for deterministic stay-first home ties.

### Residential concentration and additional checks

Target-dose HHI in the main table is not residential concentration. The independently reconstructed all-community end-period residential HHI averages 0.375000 in homogeneous cells, 0.336806 in mixed/low, and 0.333507 in mixed/high; final mixed/high HHI is 0.333333. Concentration varies endogenously and is descriptive; only platform count is fixed, and no causal effect of count or concentration is identified.

`python3 -B scripts/supervisor_audit.py` writes `artifacts/supervisor-audit.json`: exact deterministic replay of all cells, independent home/target decision and forecast checks, per-period activation/snapshot completeness, independent mainstream aggregation, analytic tie regression, extremist migration and zero-profit inactivity probes, and XML/numeric-label validation of the actual SVG. The required `python3 -B scripts/check_model.py` also executes these additional checks; its earlier ten checks alone did not independently validate every aggregation or enforce snapshot completeness at every boundary. Rendering was inspected structurally and numerically, not in a graphical viewer.

The native review and supervisor disposition are recorded in `artifacts/review.md` and the lab notebook. Final acceptance belongs to Default, not the supervisor or reviewer.

### Disposition of completed native review (F1–F9)

**F1 accepted: the focal-at-activation mean must not be called a benefit to unchanged focal residents.** The review's never-moving focal communities have payoff 0.650 versus 0.610 for the same identities in homogeneous governance at low cost, but 0.660 versus 0.660 at high cost. Thus high-cost stayers gain nothing; the changing-denominator headline combines selection and departing-agent transition outcomes. Low-cost stayers gain 0.040 from diverted harm; fixed-initial-cohort gains include emigrants and are not on-platform welfare. These are descriptive post-treatment survivor comparisons, not a newly identified causal estimand.

| Portfolio/cost | Focal-at-activation person-periods | Focal-at-activation payoff | Never-moving focal person-periods | Never-mover payoff | Same identities in homogeneous | Inactive/local/cross shares |
|---|---:|---:|---:|---:|---:|---|
| Homogeneous/either | 160 | 0.560 | 160 | 0.560 | 0.560 | 0/1/0 |
| Mixed/low | 141 | 0.6460 | 140 | 0.650 | 0.610 | 0/0/1 |
| Mixed/high | 123 | 0.6528 | 120 | 0.660 | 0.660 | 0/1/0 |

**F2 accepted: direct alignment change plus sorting, not sorting alone.** The reviewer decomposes the system alignment gains into 0.120 from the four existing platform-2 residents, plus 0.105 (low cost) or 0.11925 (high cost) associated with movers. Accordingly, references above to a sorting gain mean the combined direct-and-sorting alignment gain, not a migration-only mechanism.

**F3 and F5–F9 accepted as limits/disclosure corrections.** The inactive and extremist-migration alternatives are exercised by synthetic probes only; every actual extremist activation attacks and none changes home. The tie rule and near-identical structural seed outcomes limit robustness, and target-dose HHI is distinct from residential HHI; forecast population timing is documented above.

**F4 accepted in part and verified:** the generated report's checker hash is stale, and its provenance omits the new audit dependency. The review's statement that `artifacts/supervisor-audit.json` does not exist is contradicted by supervisor execution: the file was written before the interruption and regenerated successfully during recovery; its current hashes identify the unchanged experiment and changed checker. The reviewer remains preserved as delivered rather than silently rewritten.

**Submission boundary:** this supplement has NOT been integrated into the generated report. The single serialized recovery edit to `scripts/run_experiment.py` returned `Edit approval denied by ACP client; file was not modified.`; following the operator instruction, that edit was stopped without another route or retry. The exact transport cause is unresolved, and the report remains a draft with known interpretation/provenance defects; no ready-for-review completion is asserted.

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

---
title: Strategy 1 — Platform Ecology Model Reset
date: 2026-09-29
status: active
project: platform-abm
---

# Strategy 1 — Platform Ecology Model Reset

> [!decision]
> Rebuilding is necessary. The legacy implementation and paper cannot be repaired into the intended inter-platform argument through additional figures, robustness runs, or prose revision. The repository's former model, manuscript, experiments, results, reviews, and documentation are preserved under `archive/legacy-v1/`.

**Companion proposal:** [[project-proposal-platform-ecology-2026-09-29|Platform Ecology Project Proposal]]

## Strategy 1

Retain the Tiebout idea for **home-platform sorting**, but split behavior into two linked choices:

1. **Home-platform choice:** where a community resides and receives governance and public goods.
2. **Action-target choice:** where an extremist community directs activity during a period.

This represents a central empirical feature that the legacy model missed: a community can be hosted on a permissive platform while targeting users on another platform. In the rebuilt model, a raid means `target != home`; it is not a label applied after observing a large relocation.

Represent the platform system as:

\[
S=(P,G,\pi,\kappa),
\]

where:

- \(P\) is the platform set;
- \(G\) is a directed mobility and attention graph;
- \(\pi\) is the portfolio of platform governance institutions;
- \(\kappa_{hq}\) is the friction for moving or acting from home platform \(h\) toward target platform \(q\).

A community's home-platform payoff can be written as:

\[
U_i(h)=A_i(B_h)-\lambda_i E_h-m_{i,h},
\]

where \(A_i(B_h)\) is governance-bundle alignment, \(E_h\) is extremist exposure, and \(m_{i,h}\) is movement cost.

An extremist's action payoff can be written as:

\[
V_e(h,q,a)=A_e(B_h)+\beta_e\phi(g_q)M_q-\kappa_{hq}-k_a,
\]

where \(\phi(g_q)\) is target permeability under governance \(g_q\), \(M_q\) is the accessible mainstream audience, and \(a\) is settle, raid, migrate, or inactive.

The reduced formal model should derive the conditions under which raiding dominates settlement or migration. The ABM should then allow platform composition, policy, exposure, and target availability to change endogenously.

## Recommended formal argument

> Platform governance is ecologically interdependent. A platform's governance determines local policy aggregation and exposure, but its effects depend on the surrounding portfolio of alternatives and the pathways linking them. Communities therefore sort in response to both local institutions and system architecture. Extremist communities additionally choose where to act, so the coexistence of aligned safe havens and reachable target-rich platforms can make cross-platform raiding more attractive than either settlement or permanent migration. Governance changes at one platform can protect local users while exporting exposure elsewhere.

This argument supports four propositions.

### P1 — Local governance effect

Holding the surrounding system fixed, lower-permeability or segmented governance reduces local mainstream exposure and changes who selects into that platform.

### P2 — Ecological contingency

Holding a focal platform's governance fixed, changing the governance portfolio or mobility graph of the other platforms changes the focal platform's composition, utility, and inbound and outbound flows.

The strongest formal demonstration of an inter-platform effect is that **the same platform behaves differently because its alternatives changed**.

### P3 — Strategy adaptation

When an ideologically aligned haven and a reachable, permeable, mainstream-rich target coexist, extremists are more likely to raid while retaining their home platform. Homogeneous systems or high cross-platform friction instead favor embedding, migration, or inactivity.

### P4 — Governance spillover

Making one platform less permeable lowers exposure there but may increase exposure elsewhere. The sign and concentration of the system-level effect depend on governance portfolio and graph connectivity.

## Minimal ABM design

### Platform governance

Begin with two transparent ideal types:

- **Open/majoritarian:** one common governance bundle and high interaction permeability.
- **Segmented/polycentric:** subgroup-level bundles or boundaries and lower cross-group exposure.

Do not include algorithmic recommendation in the core tracer. It can return later only if policy personalization and interaction segmentation are modeled as separate mechanisms.

### System structure

Fix total platform count and total population in the core design. Vary two orthogonal properties:

1. **Governance portfolio:** open-dominant versus segmented-dominant.
2. **Connectivity:** complete or high-interoperability versus modular or high-friction.

Add a matched focal-platform governance switch to separate the focal institution from its ecology. The complete core design has at most eight cells:

- focal governance: open versus segmented;
- surrounding portfolio: open-dominant versus segmented-dominant;
- graph: complete versus modular.

Keep extremist prevalence and basic payoff parameters fixed. Vary them only after the core contrasts produce interpretable results.

### Agents and actions

- Mainstream and extremist communities have fixed governance preferences.
- Every community chooses or retains a home platform.
- Extremist communities then choose one action: settle/embed, raid another target, migrate home, or remain inactive.
- The model records home, target, action, utility components, movement, and exposure directly.

### Update process

- Use randomized asynchronous activation or a probabilistic choice rule.
- Give each community at most one home-choice opportunity per period.
- Let extremists choose actions after home choices.
- Update platform governance on a slower, explicit schedule.
- Use paired seeds so counterfactuals share preferences, initial homes, policies, and graph realizations.

### Primary outcomes

**Sorting**

- preference–bundle alignment;
- residence by community type and governance;
- prevalence-adjusted assortativity;
- mainstream share with zero extremist exposure.

**Inter-platform dynamics**

- exact origin–destination events;
- community residence sequences;
- home→target action matrix;
- migration concentration and return probability;
- spillover exposure on untreated platforms after a focal governance change.

**Strategy**

- extremist action shares: settle, raid, migrate, inactive;
- target governance and graph distance conditional on home governance;
- duration of home–target separation;
- strategy transition matrix.

**Welfare and harm**

- local and system-wide mainstream exposure and utility;
- concentration of harm across platforms;
- local protection compared with exported or reduced harm.

Bursts are secondary temporal signatures. They do not define strategy, and any threshold must scale with the population at risk.

## Paper architecture

1. **Puzzle:** Why can the same governance intervention protect one platform yet reorganize extremist activity across the wider ecosystem?
2. **Theory:** Tiebout sorting with cross-jurisdictional externalities and separate home and target choices.
3. **Reduced formal model:** Derive the raid-versus-settle condition and a governance-spillover proposition.
4. **ABM:** Allow platform policies, populations, exposure, and target availability to co-evolve.
5. **Results:**
   - the same focal platform under different surrounding ecologies;
   - extremist action choices under different system structures;
   - local protection compared with system-wide displacement.
6. **Implication:** Platform governance cannot be evaluated platform by platform because its effects are redistributed through the ecology.

## What to preserve and what to quarantine

### Preserve

- the Tiebout intuition of mobile communities choosing governance bundles;
- binary preferences for the first tracer;
- paired seeding;
- exact relocation-event records;
- movement costs, placed on explicit graph edges;
- staggered or asynchronous updating;
- selected conceptual lessons from the legacy reviews and manuscript.

### Quarantine

- the legacy AgentPy implementation;
- K-means and cold-start recommender machinery;
- genetic coalition search;
- ACF, burst, enclave, escalation, and platform typologies;
- post-hoc inferred flow and displacement scripts;
- the 27-cell \(N_p\times\rho\times\alpha\) factorial;
- Experiment 2b;
- the legacy manuscript and figures;
- numerical claims generated from the legacy implementation.

These artifacts remain available under `archive/legacy-v1/`, but they do not constrain the rebuilt model.

## Immediate next action

1. Accept the claim–estimand table in the companion proposal.
2. Derive the reduced home/target payoff model.
3. Implement a disposable plain-Python tracer.
4. Run 2–5 paired seeds in the smallest design.
5. Continue only if the tracer shows:
   - the same focal platform changing when only its ecology changes;
   - system structure changing explicit extremist action shares;
   - local governance protection exporting or reducing harm system-wide.

Do not create a large factorial, generalized experiment framework, reporting pipeline, PR, or hardening program before the tracer succeeds.

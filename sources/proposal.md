---
title: Platform Ecology Project Proposal
date: 2026-09-29
status: active
project: platform-abm
type: project-proposal
---

# Platform Governance in Ecological Context: Sorting, Spillovers, and Extremist Strategy

> [!template]
> This note is the canonical project proposal and the reusable proposal format for this project. Revise the question, argument, hypotheses, estimands, design, and decision gates here before changing the model or paper.

**Strategy memo:** [[strategy-1-platform-ecology-model-reset-2026-09-29|Strategy 1 — Platform Ecology Model Reset]]

## Project summary

Research on platform governance usually evaluates moderation rules, recommendation systems, or community institutions one platform at a time. Yet communities choose among platforms, and activity on one platform can target users on another. A platform's governance may therefore protect its own residents while changing where other communities settle and where harmful activity appears elsewhere.

This project develops a Tiebout-inspired formal model and minimal agent-based simulation of a **platform ecology**. Communities choose a home platform. Extremist communities additionally choose where to act. The model tests how local governance, the surrounding governance portfolio, and inter-platform connectivity jointly shape residential sorting, exposure, and the choice to settle, raid, migrate, or remain inactive.

## Research question

**How do local platform governance and inter-platform system structure jointly shape community sorting, extremist action choices, and the distribution of harm across a platform ecology?**

A secondary question is whether governance interventions reduce system-wide harm or primarily displace it to other platforms.

## Core argument

Platform governance is ecologically interdependent. Local rules determine policy aggregation and exposure, but their effects depend on available alternatives and the pathways connecting platforms. Communities sort across this institutional ecology. Extremist communities also choose targets, so a system containing an aligned safe haven and a reachable, mainstream-rich target can make raiding more attractive than settlement or permanent migration. Governance changes at one platform can consequently create spillovers across the system.

The formal contribution is to extend Tiebout sorting from isolated jurisdictions with localized public goods to online jurisdictions with **cross-platform externalities** and separate residence and action choices.

## Expected contribution

- **Platform studies:** A relational account of platform governance in which institutional effects depend on the wider platform ecology.
- **Political science:** A comparative-institutions model of sorting, venue choice, policy spillovers, and polycentric governance.
- **Extremism research:** A distinction between where a community is hosted and where it acts, permitting explicit analysis of settlement, migration, and cross-platform raiding.
- **Formal modeling:** A reduced analytical condition for raid versus settle, followed by an ABM for endogenous composition and feedback.

## Hypotheses

### H1 — Local governance

Segmented or lower-permeability governance reduces local mainstream exposure relative to open governance, holding the surrounding ecology fixed.

### H2 — Ecological contingency

The effect of a focal platform's governance depends on the governance portfolio and connectivity of the other platforms. The same focal platform will attract different residents and experience different flows when only its surrounding ecology changes.

### H3 — Strategy adaptation

Extremist communities are more likely to raid when an aligned home platform and a reachable, permeable, mainstream-rich target coexist. High inter-platform friction or a homogeneous governance portfolio will instead favor embedding, migration, or inactivity.

### H4 — Governance spillovers

A governance intervention that lowers exposure on one platform can increase exposure elsewhere. Exported harm will be greater in highly connected systems with accessible alternative targets than in modular systems.

## Claim–estimand table

| Claim | Manipulated variable | Held fixed | Unit and estimand | Primary outcome | Falsifier |
|---|---|---|---|---|---|
| H1: segmented governance lowers local exposure | Focal governance: open vs segmented | Population, graph, surrounding portfolio, initial state, seed | Seed-level paired difference for the focal platform | Mainstream exposure and zero-exposure share | No meaningful local exposure difference, or segmented governance increases exposure consistently |
| H2: institutional effects depend on ecology | Surrounding portfolio and graph, with focal governance unchanged | Focal platform, population, preferences, initial policy, seed | Seed-level change in the same focal platform across ecologies | Composition, utility, inbound/outbound flows | Focal outcomes remain invariant when only the surrounding ecology changes |
| H3: ecology shapes extremist strategy | Portfolio × graph connectivity | Extremist preferences, payoff parameters, population, seed | Seed-level difference in extremist action shares | Raid, settle, migrate, and inactive shares; home→target matrix | Raid share and target choice do not change across ecologies |
| H4: local governance creates system spillovers | Governance switch at one focal platform | Other platform rules, graph, population, seed | Paired change on non-focal platforms and system total | Exposure exported, reduced, or concentrated elsewhere | Local protection has no measurable non-focal or system-level consequence |

The simulation seed is the independent replication. Platforms, communities, actions, and periods are nested observations.

## Formal model

Let the platform ecology be \(S=(P,G,\pi,\kappa)\): a platform set, a directed mobility/attention graph, a governance portfolio, and edge-specific frictions.

Each community \(i\) chooses home platform \(h\) using governance alignment, current exposure, and movement cost:

\[
U_i(h)=A_i(B_h)-\lambda_i E_h-m_{i,h}.
\]

Each extremist community \(e\) then chooses target \(q\) and action \(a\):

\[
V_e(h,q,a)=A_e(B_h)+\beta_e\phi(g_q)M_q-\kappa_{hq}-k_a.
\]

The reduced model will derive when `raid` (retain \(h\), target \(q\neq h\)) dominates settling, migration, or inactivity. The ABM will then allow residence, policy, exposure, and target availability to change over time.

## Minimal research design

The first tracer uses two platform ideal types:

- **Open/majoritarian:** one common governance bundle and high interaction permeability.
- **Segmented/polycentric:** subgroup-level boundaries and lower cross-group exposure.

The provisional core design crosses:

1. focal governance: open vs segmented;
2. surrounding portfolio: open-dominant vs segmented-dominant;
3. graph: complete/high-interoperability vs modular/high-friction.

This produces at most eight paired conditions. Platform count, total population, extremist prevalence, and baseline payoff parameters remain fixed. Communities activate asynchronously. Every run writes exact home, target, action, movement, and exposure records.

The first scientific checkpoint is only 2–5 paired seeds per condition. Production iterations are justified only if the tracer produces target-shaped differences.

## Outcomes

- **Sorting:** alignment, residence shares, prevalence-adjusted assortativity.
- **Exposure:** mainstream exposure, zero-exposure share, concentration of harm.
- **Strategy:** settle, raid, migrate, and inactive shares; target governance; home–target distance.
- **Dynamics:** exact origin–destination flows, residence paths, return probabilities, strategy transitions.
- **Spillovers:** exposure and welfare changes on non-focal platforms following a focal governance switch.

## Expected findings

The expected pattern is not that one governance form is universally superior. Segmentation should reduce local exposure, but its system-wide effect should depend on whether harmful activity is blocked, displaced to another target, or reorganized into cross-platform raiding. Highly connected mixed systems should make home–target separation more valuable. Modular systems should reduce that opportunity and increase settlement, migration, or inactivity.

These expectations are falsifiable. If the same focal platform is unaffected by its ecology, if explicit action shares do not change across architectures, or if local governance has no spillover, the core inter-platform argument fails.

## Paper architecture

1. **Introduction and puzzle:** Governance interventions can protect one platform while reorganizing activity across the ecosystem.
2. **Platform ecology theory:** Local institutions, outside options, cross-platform pathways, and externalities.
3. **Reduced formal model:** Home choice, target choice, raid condition, and spillover proposition.
4. **Agent-based extension:** Endogenous population, policy, exposure, and action feedback.
5. **Results:**
   - local governance under a fixed ecology;
   - the same focal platform under different ecologies;
   - strategy composition by system structure;
   - local protection versus system-wide displacement.
6. **Discussion:** Implications for platform governance, polycentric regulation, and the limits of platform-by-platform evaluation.
7. **Conclusion:** Platform governance outcomes are properties of an ecology, not isolated platforms.

## Scope and non-goals

This is a theoretical mechanism paper, not an empirically calibrated forecast of specific platforms. The first phase will not add algorithmic recommendation, strategic platform operators, preference change, coordination, empirical calibration, a large parameter sweep, or a reusable simulation framework. Legacy numerical results are not evidence for the new model.

## Decision gates and next deliverables

1. **Proposal gate:** Accept or revise the four claims and estimands in this note.
2. **Formal gate:** Derive a coherent raid-versus-settle condition.
3. **Tracer gate:** Run 2–5 paired seeds and inspect exact events.
4. **Continuation gate:** Continue only if the same focal platform changes across ecologies, strategy shares change, and spillovers are measurable.
5. **Paper gate:** Draft manuscript prose only after the tracer establishes the intended formal patterns.

Immediate deliverables are a reduced formal specification, a disposable tracer, one paired result table, and one home→target visualization. Engineering beyond those artifacts requires a measured scientific need.

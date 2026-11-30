---
phase: redesign
last_updated: 2026-09-29
priority: high
---

# Platform ABM

**Active proposal:** [[notes/project-proposal-platform-ecology-2026-09-29|Platform Ecology Project Proposal]]  
**Model-reset memo:** [[notes/strategy-1-platform-ecology-model-reset-2026-09-29|Strategy 1 — Platform Ecology Model Reset]]

## Status

**2026-09-29 — Strategy 1 approved: rebuild the model.** The earlier Path A salvage plan is superseded. The existing AgentPy model, manuscript, experiments, results, reviews, and repository documents have been moved to `archive/legacy-v1/` in the Git repository. They remain historical research artifacts, not the active model or evidence base.

The project now asks how local platform governance and inter-platform system structure jointly shape community sorting, cross-platform exposure, and extremist action choices.

## Current argument

> Platform governance is ecologically interdependent. A platform's governance shapes local policy aggregation and exposure, but its effects depend on the surrounding portfolio of alternatives and the pathways connecting them. Communities sort across this ecology. Extremist communities also choose where to act, so systems containing aligned safe havens and reachable target-rich platforms can make cross-platform raiding more attractive than settlement or permanent migration. A governance intervention can therefore protect one platform while redistributing exposure elsewhere.

## Current focus

1. Finalize the claim–estimand contract in the active project proposal.
2. Specify a reduced formal model with separate home-platform and target-platform choices.
3. Build one disposable plain-Python tracer.
4. Run 2–5 paired seeds in the smallest governance × ecology design.
5. Continue only if the tracer demonstrates local governance effects, ecological contingency, explicit strategy change, and measurable spillovers.

No large factorial, production pipeline, manuscript rewrite, or repository hardening is authorized before this tracer succeeds.

## Scientific contract

- **Question:** When do local governance and platform-system architecture change where communities reside, where extremist communities act, and whether extremists settle, migrate, raid, or become inactive?
- **Primary comparison:** Hold a focal platform fixed while changing its surrounding governance portfolio or inter-platform graph.
- **Target output:** A paired comparative-static table and exact home→target event records showing whether the same focal platform and the same extremist communities behave differently under different ecologies.
- **Integrity checks:** Semantic micro-tests, paired seeds, asynchronous activation, exact event persistence, and seed-level inference.
- **Non-goals:** Reusing legacy numerical claims, reproducing the old 27-cell factorial, rebuilding the old reporting framework, empirical calibration, or production software.

## Workspace

- **Git repository:** `/home/square/projects/platform-abm`
- **Legacy repository archive:** `/home/square/projects/platform-abm/archive/legacy-v1`
- **Human project surface:** `/home/square/obsidian-notes/projects/platform-abm`
- **Collaboration channel:** Slack `#platform-abm`
- **Related publication:** [Ideological fragmentation of the social media ecosystem](https://academic.oup.com/pnasnexus/article/4/9/pgaf262/8232781)

## Current decisions

### 2026-09-29

- Rebuilding is necessary; the Path A salvage strategy is discontinued.
- Retain Tiebout sorting for home-platform choice.
- Separate home-platform residence from action-target choice.
- Represent platform-system structure as a governance portfolio plus a directed mobility/attention graph.
- Give extremist communities explicit choices among settlement, raiding, migration, and inactivity.
- Compare local protection with system-wide displacement or reduction of harm.
- Treat all legacy results as exploratory unless revalidated under the new model.

## Superseded history

The following notes remain as dated records of earlier project directions:

- [[notes/path-a-salvage-plan-2026-09-07|Path A salvage revision plan]] — superseded by the 2026-09-29 rebuild decision.
- [[notes/paper-outline|Historical paper outline]] — superseded.
- [[notes/red-team-2026-05-12|Red-team review]] — historical diagnostic input.
- [[notes/mock-decision-ajps-2026-05-12|Mock AJPS decision]] — historical diagnostic input.
- [[notes/writing-prompts|Historical writing prompts]] — reference only.

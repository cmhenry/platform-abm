# Platform Ecology and Community Strategy

This repository is being rebuilt around a new formal argument:

> Platform governance is ecologically interdependent. Local governance shapes community sorting and exposure, while the surrounding governance portfolio and inter-platform connections shape where communities reside, where extremist communities act, and whether they settle, migrate, or raid across platforms.

The previous implementation, manuscript, experiment harness, results, reviews, and project documentation were quarantined on 2026-09-29 under [`archive/legacy-v1/`](archive/legacy-v1/). They are preserved as historical research artifacts and are not the active model.

## Current status

- No active simulation implementation exists at the repository root.
- The next scientific artifact is a minimal plain-Python tracer with separate home-platform and target-platform choices.
- The active research proposal and Strategy 1 memo are maintained in the Obsidian project folder at `/home/square/obsidian-notes/projects/platform-abm/`.
- No legacy result should be used as evidence for the rebuilt paper unless it is explicitly revalidated under the new formal model.

## Active design commitments

1. Separate a community's home platform from its action target.
2. Model platform-system structure as a governance portfolio plus a directed mobility/attention graph.
3. Give extremist communities explicit choices among settlement, cross-platform raiding, migration, and inactivity.
4. Estimate local governance effects separately from ecological spillovers.
5. Use asynchronous activation, paired seeds, exact event records, and seed-level inference.
6. Run a small target-shaped tracer before adding infrastructure, large parameter grids, or reporting pipelines.

## Legacy archive

See [`archive/legacy-v1/README.md`](archive/legacy-v1/README.md) for archive provenance, scope, and scientific-use restrictions.

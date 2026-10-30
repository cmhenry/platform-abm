# Platform ABM legacy archive (v1)

**Archived:** 2026-09-29

**Source revision:** `2058c4f0b1289c1cf5c126a99a30e62e4d135221`

**Source branch:** `docs/t_aff5285a-staggered-relocation-spec`

**Archive reason:** The project adopted a new formal model centered on platform ecology, separate home and target choices, and explicit extremist actions.

## Contents

This directory preserves the superseded project in place:

- `platform_abm/`: legacy AgentPy model;
- `experiments/`: legacy experiment and reporting harness;
- `tests/`: tests for the legacy implementation;
- `results/`: generated results, analyses, and figures;
- `draft/`: manuscript source, compiled artifacts, and revision documents;
- `docs/`: strategy, feedback, archived prompts, and robustness specifications;
- `reviews/`: simulated peer reviews and meta-review;
- `presentations/`: historical presentation material;
- legacy project configuration and root artifacts.

The former root README is preserved as `legacy-README.md`.

## Scientific-use restriction

Treat this archive as historical evidence of the project's development, not as the active model or a validated replication package. The audit that prompted the reset found that:

- inter-platform structure was represented primarily by platform count under a fixed equal governance mix;
- extremist strategy was not an endogenous action choice;
- home platform and action target were conflated;
- direct voting toggled policy bits instead of setting majority outcomes;
- coalition voters selected their least-aligned candidate;
- algorithmic policy assignment and destination evaluation did not match the manuscript;
- burst, enclave, displacement, convergence, and effect-size outputs did not fully measure their named constructs;
- most production results came from earlier code revisions.

Do not copy legacy code into the rebuilt model without a new scientific justification and a direct semantic test.

## Restoration

The complete pre-archive tree remains recoverable from Git revision `2058c4f0b1289c1cf5c126a99a30e62e4d135221`. The archive relocation itself does not alter file contents.

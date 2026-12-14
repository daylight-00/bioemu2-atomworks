# Design record

Start with the scope. Decision IDs D-001 through D-008 belong to this
adapter and stay stable across revisions.

| Document | Question it answers |
|---|---|
| [00 — Scope and decisions](00_SCOPE.md) | Which parts belong to AtomWorks, the adapter and BioEmu2? |
| [01 — The adapter](01_ADAPTER.md) | How are chains, missing residues, ligands, bonds and MSAs represented? What fails? |
| [02 — Parity](02_PARITY.md) | What is compared, how independent are the references, and what does exact agreement establish? |
| [03 — Model, pipeline and engine](03_MODEL.md) | Which API should I call, what does a frame mean, and what is recorded? |
| [04 — Environment](04_ENVIRONMENT.md) | Which install, checkout and checkpoint am I using? |
| [05 — Compatibility and limits](05_ROADMAP.md) | Which upstream behaviors affect conversion and inference? |

For a first run, use the [quickstart](../README.md#quickstart). For an
audit, follow the [fixture sources](../tests/data/README.md),
[reference environment](../reproducibility/README.md) and
[verification results](../reproducibility/RESULTS.md).

---
name: pocket-macrocycle-docking
tier: native-engine
entrypoint: scripts/run.py
risk_tier: read_only
verification_tier: verified
description: Build 3D thioether/lariat macrocyclic peptides (L/D chirality, N-methylation, physiological pH 7.4 ionization) and optimize clash-free pocket poses with ProLIF interaction scoring.
---

# Pocket Macrocycle 3D Builder & Clash-Clearing Pose Optimizer (`Tier 1: Native Engine`)

Backed by [`src/peppilot/design/pocket_docking.py`](../../../src/peppilot/design/pocket_docking.py) (900+ lines of RDKit `ETKDGv3`, physiological pH 7.4 microstate ionization, cavity-grid rotational search, and `ProLIF` interaction hill-climbing).

## Capabilities
- Compiles linear or BILN sequences (`L`/`D`-amino acids `dX`, backbone `N`-methylation `meX`, full-ring C-terminal Cys or internal-Cys lariat topologies `clac-...@thioether(1,k)`) into 3D explicit-hydrogen macrocycles;
- Performs multi-conformer cavity placement, clash clearing against receptor `.mae`/`.pdb`, and local `ProLIF` interaction refinement;
- Exports Maestro `.mae` and `.sdf` structures plus per-residue `recovered_interactions` and `missing_interactions`.

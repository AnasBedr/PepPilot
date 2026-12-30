---
name: macrocycle-chameleonicity
description: Dual-solvent 3D-PSA macrocycle chameleonicity engine (water vs CHCl3/hexane dielectric ensembles with optional GFN2-xTB ALPB) and CycPeptMPDB PAMPA correlation benchmark.
risk_tier: read_only
entrypoint: scripts/run.py
backend: local_cpu
domain: peptide_chemistry
source_origin: PepPilot Open Research Track #6
verification_tier: verified
---

# Macrocycle Chameleonicity & Dual-Solvent 3D-PSA Engine

Computes the chameleonic conformational switch of cyclic/bRo5 macrocycles between an open polar
water phase and a closed IMHB-shielded apolar (CHCl3 or hexane) phase.

Supports `--describe`, `--help`, and JSON via stdin or `--input path.json`.

## Actions
- `chameleonicity` (default): `{"smiles": "...", "num_conformers": 16, "energy_window_kcal": 5.0, "backend": "rdkit_mmff_dielectric|xtb_gfn2_alpb|auto", "apolar_solvent": "chcl3|hexane", "include_hexane": false}`
  - returns `3d_psa_open_A2`, `3d_psa_closed_A2`, `delta_3d_psa_A2`, `imhb_switch_count`,
    `imhb_switch_ratio`, radius of gyration in both phases, and a physics-only `physics_score`.
- `benchmark_pampa`: `{"csv_path": "...", "metric": "delta_3d_psa_A2", "max_records": 50, "num_conformers": 8}`
  - returns Spearman rho / Pearson r / R² against CycPeptMPDB or CPMP PAMPA log P_app subsets.

Notes: results are physics calculations, never experimental PAMPA/Caco-2 claims. Invalid
chemistry (bad SMILES, disconnected graph) fails closed with a non-zero exit / error payload.

---
name: tbmb-bicyclic-docking
tier: native-engine
entrypoint: scripts/run.py
risk_tier: read_only
verification_tier: verified
description: Parameterize TBMB/TATA/DBMB 3-arm bicyclic scaffolds (AMBER RESP force-field contracts), audit receptor chains/pockets, and prepare docking & OpenMM ff14SB relaxation workflows.
---

# TBMB Bicyclic Peptide Parameterization, Docking & OpenMM MD Engine (`Tier 1: Native Engine`)

Exposes PepPilot's flagship `515+ KB` bicyclic peptide docking, AMBER RESP force-field sealing, and segmented `OpenMM` NPT molecular dynamics stack:
- [`src/peppilot/engines/tbmb_bicyclic_docking.py`](../../../src/peppilot/engines/tbmb_bicyclic_docking.py) (`prepare_receptor`, `parameterize_tbmb_scaffold`, `detect_pockets`, `diffdock_screen`, `relax_complexes`, `vina_refine`)
- [`src/peppilot/engines/tbmb_parameter_source.py`](../../../src/peppilot/engines/tbmb_parameter_source.py) (multi-conformer RESP residue templates `MSU/NMU/CMU/TMB` & `TLEaP` explicit crosslink bond assembly)
- [`src/peppilot/engines/tbmb_md_production.py`](../../../src/peppilot/engines/tbmb_md_production.py) (3-replica 1 ns-segmented hash-checked NPT OpenMM molecular dynamics)

## Capabilities
- Validates 3-anchor (`Met` sulfonium `+3` or `Cys` thioether `0`) bicyclic sequences, checks anchor protection, verifies registered hash-pinned engine schemas, and generates ready-to-submit `peppilot.jobs` docking & relaxation profiles.

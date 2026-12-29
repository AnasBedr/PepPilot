---
name: crosslinked-peptide-structure
tier: native-engine
entrypoint: scripts/run.py
risk_tier: read_only
verification_tier: verified
description: Build atomistic covalent topologies and validated 3D conformer ensembles for disulfides, lactams, and 3-arm crosslinked bicyclic peptides (RDKit ETKDGv3 + Boltz-2 + GFN2-xTB).
---

# Crosslinked & Bicyclic Peptide 3D Structure Engine (`Tier 1: Native Engine`)

Exposes PepPilot's heavy atomistic crosslinked-peptide structure engines in [`src/peppilot/engines/crosslinked_peptide_structure.py`](../../../src/peppilot/engines/crosslinked_peptide_structure.py) and [`src/peppilot/engines/_crosslinked_impl/`](../../../src/peppilot/engines/_crosslinked_impl/) (`173+ KB` of `RDKit`, `Boltz-2`, and `GFN2-xTB ALPB` conformer ensemble code).

## Capabilities
- Compiles linear/cyclic/3-arm crosslinked (`TBMB`, `TATA`, `DBMB`, disulfide) BILN or HELM strings into authoritative RDKit atomistic graphs with physiological pH microstate charges (`+1` sulfonium / neutral thioether);
- Embeds 3D distance-geometry conformer ensembles (`RDKit ETKDGv3`), computes pairwise heavy-atom RMSD diversity, and runs `conformer_geometry/1.0` physical validation (`src/peppilot/validators/suite.py`);
- Connects directly to controlled `generate_boltz_conformer_ensemble` and `optimize_conformer_ensemble_with_xtb` (`GFN2-xTB` implicit water) stages via `peppilot.jobs.broker`.

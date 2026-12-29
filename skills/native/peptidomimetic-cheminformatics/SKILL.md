---
id: peptidomimetic-cheminformatics
name: peptidomimetic-cheminformatics
title: Peptidomimetic, Linker & Warhead Cheminformatics Suite
description: RDKit small-molecule & peptidomimetic property profiling (Ro5/Veber/bRo5/QED), Morgan/MACCS Tanimoto similarity, SMARTS warhead/pharmacophore search, 3D ETKDGv3 conformer generation, PAINS/ADMET screening, and protein-ligand interaction analysis.
risk_tier: readonly
backend: local_cpu
verification_tier: verified
domain: cheminformatics
tags: [rdkit, smiles, smarts, tanimoto, admet, pains, bro5, peptidomimetic, linker, warhead, interactions]
entrypoint: scripts/run.py
---

# Peptidomimetic, Linker & Warhead Cheminformatics Suite

Bridges the small-molecule boundary of peptide medicinal chemistry: non-natural monomer building blocks, covalent linkers/warheads, macrocyclic peptidomimetic SMILES screening, and protein-ligand contact profiling.

## Actions (`--input` JSON or `stdin`)
- `properties` / `similarity` / `substructure` / `conformer_3d` / `admet_screen` / `interactions`

---
id: pdb-binding-site-analyzer
name: pdb-binding-site-analyzer
title: Target PDB, UniProt & Binding-Site Geometry Analyzer
description: Fetch RCSB PDB structures and UniProt sequences, parse PDB chains/sequences, extract FASTA records, and identify ligand-adjacent or residue-centered binding pockets for peptide binder design.
risk_tier: readonly
backend: local_cpu
verification_tier: verified
domain: target_analysis
tags: [pdb, uniprot, fasta, chains, binding-site, pocket, target, receptor]
entrypoint: scripts/run.py
---

# Target PDB, UniProt & Binding-Site Geometry Analyzer

Upstream target-preparation skill feeding receptor chains and hotspot residue lists directly into PepPilot's BoltzGen, Rosetta GenKIC, and 3D pocket macrocycle docking pipelines.

## Actions (`--input` JSON or `stdin`)
- `fetch_pdb` / `fetch_uniprot` / `extract_fasta`
- `parse_chains` / `identify_binding_sites` / `find_nearby_residues`

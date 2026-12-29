---
name: cyclicpeptide-graph-analyzer
description: Reverse structure-to-sequence decomposer for arbitrary cyclic, N-methylated, or branched peptide SMILES into monomer blocks, CIP stereocenters, and macrocycle ring topology (integrating DFW Lab cyclicpeptide & RDKit).
risk_tier: read_only
entrypoint: scripts/run.py
backend: local_cpu
domain: peptide_chemistry
source_origin: DFW Lab dfwlab/cyclicpeptide (MIT) x PepPilot
verification_tier: verified
---

# Cyclic Peptide Reverse Structure-to-Sequence Graph Analyzer (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin or `--input path.json`: `{"smiles": "..."}`.

---
name: rosetta-bindcraft-protocols
description: Generates production-ready RosettaScripts PeptideCyclizeMover/FastRelax GenKIC XML protocols and BindCraft cyclic/stapled peptide-binder target JSON configurations.
risk_tier: read_only
entrypoint: scripts/run.py
backend: local_cpu
domain: structure_design
source_origin: MacromNex rosetta_kic_mcp & bindcraft_mcp / martinpacesa/BindCraft (MIT)
verification_tier: verified
---

# Rosetta GenKIC Cyclic Closure & BindCraft Peptide Protocol Builder (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin or `--input path.json`: `{"mode": "rosetta_kic", "cyclic_closure": true}` or `{"mode": "bindcraft_peptide", "hotspot_residues": [31, 35, 72]}`.

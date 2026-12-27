---
name: pepinvent-chuckles-bridge
description: Searches the 322-monomer Boehringer-Ingelheim pyPept catalog and compiles BILN peptides with masked residue slots (?) into AstraZeneca PepINVENT CHUCKLES strings and sampling/RL configurations.
risk_tier: read_only
entrypoint: scripts/run.py
backend: local_cpu
domain: generative_chemistry
source_origin: AstraZeneca MolecularAI/PepINVENT (Apache-2.0) & Boehringer-Ingelheim pyPept (MIT)
verification_tier: verified
---

# pyPept 322-Monomer Search & PepINVENT CHUCKLES Inpainting Bridge (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin or `--input path.json`: `{"action": "chuckles", "notation": "cyclo(G-dA-meL-V-P-F)", "mask_positions": [2, 4]}` or `{"action": "search_monomers", "query": "me"}`.

---
name: biln-helm-compiler
description: Deterministic BILN & HELM v2 macromolecular line-notation compiler for linear, cyclic, disulfide, lactam, and TBMB/TATA/DBMB bicyclic peptides with D-AA, N-methyl, and NNAA monomers into RDKit-verified chemical_spec and developability metrics.
risk_tier: read_only
entrypoint: scripts/run.py
backend: local_cpu
domain: peptide_chemistry
source_origin: PepPilot Native (inspired by Boehringer-Ingelheim pyPept BILN & Pistoia HELM v2)
verification_tier: verified
---

# BILN & HELM Macromolecular Compiler (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin or `--input path.json`: `{"notation": "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)", "pH": 7.4, "developability": true}`.

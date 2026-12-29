---
name: public-peptide-db-retriever
description: Federated retrieval and epistemic unit/assay harmonization across 12 public peptide databases (CycPeptMPDB 8,466 macrocycles, DBAASP v3 AMP/hemolysis, ChEMBL Peptide REST, PepBDB, Propedia, BioLiP2, BDB, THPdb2).
risk_tier: read_only
entrypoint: scripts/run.py
backend: local_cpu
domain: peptide_databases
source_origin: PepPilot 脳 OpenPepAtlas / PeptEvo 12-DB Semantic Registry
verification_tier: verified
---

# Public Peptide Databases Federated Retriever (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin: `{"database": "cycpeptmpdb", "assay": "PAMPA", "min_log_pe": -5.5, "require_n_methyl": true, "limit": 5}`.

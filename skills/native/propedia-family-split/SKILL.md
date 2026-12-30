---
name: propedia-family-split
description: Build a provenance-pinned evaluation split for Propedia using source identifiers, observed sequence-family edges, and structural accession groups, with a leakage audit and Parquet output.
tier: native-engine
entrypoint: scripts/run.py
risk_tier: sandbox_compute
backend: local_cpu
domain: dataset_validation
verification_tier: verified
---

# Propedia family split audit

This skill performs metadata-only provenance and leakage analysis. It does not predict activity or design peptides.

Requirements for execution: `pip install 'peppilot[propedia]'` and MMseqs2 on PATH.
`--describe` requires neither those packages nor MMseqs2.

Obtain the original CC-BY-4.0 release files from [Propedia 2026 supplementary repository](https://github.com/LBS-UFMG/propedia26-sm/tree/89145f31aa752cc18a867b4d7357719bc7f9d751):
- `data/propedia26_v15.csv`
- `data/clusters_v15/sequence.tsv`

The skill verifies SHA-256 of both files. Example stdin:

```json
{"metadata":"/data/propedia26_v15.csv","clusters":"/data/sequence.tsv","output_dir":"propedia-split","threads":4,"timeout_seconds":1200}
```

Output must be a new directory. It contains `split.parquet` (one row per source ID, split, group ID, accession, published cluster, and quarantine reason) and `audit.json` (release provenance, settings, counts, group sizes, exact declared overlap checks and row-wise baseline leakage). Join by `source_id` to the unmodified pinned CSV. No sequences or bioactivity annotations are redistributed.

The procedure combines PDB accession, exact sequences, published sequence and seq100 groups, exhaustive normalized peptide edit distance ≤ 0.20, and detected MMseqs2 receptor alignments (≥40% identity, ≥80% bidirectional coverage, E ≤ 0.001), then assigns connected components together. Unresolved sequences go to quarantine. The nominal 80/10/10 split is not guaranteed when components are large. High similarity is not the same as experimentally demonstrated function or ancestry; MMseqs2 is a heuristic, not an exhaustive certificate. The audit reports only zero overlap for the declared evidence, not all possible biological leakage.

For the full-source validation and reproducibility instructions, see the repository's `examples/propedia_family_split/README.md`.

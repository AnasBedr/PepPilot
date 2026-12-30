---
name: pareto-lead-optimization
description: Multi-objective cyclic and bicyclic peptide lead optimization combining anchor-protected monomer modifications (N-methylation, D-enantiomers, NNAAs) with censoring-aware Heteroscedastic Tobit-EI GP surrogate batch selection.
risk_tier: read_only
entrypoint: scripts/run.py
backend: local_cpu
domain: peptide_design
source_origin: PepPilot Native (inspired by PepThink-R1, PepINVENT & Pepti-Agent)
verification_tier: verified
---

# Monomer-level Pareto lead optimization

Run `python scripts/run.py --describe` from this skill directory to inspect
modes. Pass a JSON object on stdin or with `--input request.json`. The skill
enumerates by default and requests a GP batch when `objectives` is nonempty.

## Enumerate one change per product

For a linear peptide or a simple head-to-tail ring, use `single_edit`.
Positions count residues from 1 in the supplied notation. Keep the requested
positions fixed. A product may have multiple symmetry-equivalent sites.

~~~json
{
  "parent_notation": "cyclo(F-L-G-A-L-F)",
  "scan_mode": "single_edit",
  "edit_types": ["canonical"],
  "canonical_subset": "AF",
  "fixed_positions": [2, 3]
}
~~~

Omitting `edit_types` enables `canonical`, `d_inversion`, `n_methyl` and `nnaa`.
Restrict registered noncanonical targets with `nnaa_subset`, for example
`["Aib", "Nle"]`. Use only the filters relevant to the chosen edits.
Additional crosslinks and multiple chains are outside this mode.

## Rank with comparable measurements

Use `feature_mode` instead of `scan_mode`. Choose `residue_pairs` for adjacent
residue counts or `morgan3` for chiral graph neighborhoods. Explicit
`edit_types` with `legacy` uses the same pool and six original GP features.

~~~json
{
  "parent_notation": "ac-A-G-L-F-nh2",
  "feature_mode": "residue_pairs",
  "edit_types": ["d_inversion", "nnaa"],
  "nnaa_subset": ["Nle", "Aib"],
  "fixed_positions": [3],
  "max_candidates": 3,
  "objectives": [{"metric": "test_score", "direction": "maximize"}],
  "history_records": []
}
~~~

This empty-history example returns `no_observations` and no proposals. For
real runs supply QC-passing rows with `notation` and a `metrics` mapping for
the requested endpoints. Use matching assays, units and topology. Never
invent measurements. Inspect `status`, `objective_support`, `warnings`,
`feature_collisions` and `score_ties`. Keep non-`ok` results unranked.
Report any tie, limited support or truncation. Avoid claims of experimental
improvement from model output alone.

Single-edit `max_candidates` defaults to 120 for enumeration and 240 for
ranking. Match this limit across comparisons. This script defaults to
`batch_size=6`. The original `legacy` behavior remains available by omitting
the mode and edit filters. For standard head-to-tail rings, `cyclic_nme`
and its `cyclic_pairs_nme` and `morgan3_nme` rankers remain available for
backbone N-methylation only.

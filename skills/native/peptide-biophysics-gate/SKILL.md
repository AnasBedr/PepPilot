---
name: peptide-biophysics-gate
description: Zero-dependency local CPU developability and biophysical gate for antimicrobial and therapeutic peptides (net charge, Eisenberg alpha-helical hydrophobic moment, Boman index, trypsin/chymotrypsin protease cleavage sites, aggregation stretch, and hemolytic risk filtering).
risk_tier: read_only
entrypoint: scripts/screen_peptides.py
backend: local_cpu
domain: peptide_design
verification_tier: verified
---

# Peptide Biophysics & Developability Gate Skill (Local CPU)

Fast, deterministic, zero-cost local biophysical screening for peptides (especially antimicrobial peptides / AMPs) before spending wet-lab wells or cloud credits.

## Input Contract (JSON via stdin or `--input path.json`)

```json
{
  "candidates": [
    {"id": "pep_1", "sequence": "KWKLFKKIGAVLKVL"},
    {"id": "pep_2", "sequence": "WWWWWWWWWWWW"}
  ],
  "max_trypsin_sites": 6,
  "max_hemolysis_risk": 0.65
}
```

## CLI Usage

When invoking via `run_skill`, prefer passing the JSON object in `stdin_json` with `cli_args: []` (no temporary file needed):

```bash
python skills/peptide-biophysics-gate/scripts/screen_peptides.py --input candidates.json
```

Returns JSON with `backend: "local_cpu"`, per-peptide biophysical metrics, `status` (`pass` / `warn` / `reject`), `developability_score`, and `passed_ids` / `rejected_ids`.

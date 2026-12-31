---
name: peptide-lcms-qc
description: Local RDKit verified formula, exact mass, charge-aware nominal isotope envelopes and LC-MS peak evidence matching for existing peptides, with explicit ambiguity and separate MS2 fragment annotations.
tier: native-engine
entrypoint: scripts/run.py
risk_tier: sandbox_compute
backend: local_cpu
domain: analytical_qc
verification_tier: verified
---

# Peptide LC-MS/MS analytical QC

Use for comparing an **existing** peptide assignment with positive-ion centroid
data. The skill does not propose peptides, protocols, or experimental conditions.
It reports mass agreement, not structural confirmation or reaction conversion.

Execution requires `pip install 'peppilot[lcms]'` (RDKit). The `--describe`
entry point does not import scientific dependencies. Example:

```json
{"notation":"GP","spectrum_type":"ms2","precursor_mz":173.0926,"peaks":[{"mz":116.0708,"intensity":100}],"ppm_tolerance":10}
```

Input is JSON on stdin or via `--input`; alternatively pass `peak_csv` for a
local centroid file with exactly `mz,intensity`. Specify `spectrum_type`
explicitly. MS2 fragment annotation is limited to uncapped unmodified linear
canonical peptides. MS2 product ions never contribute to intact analyte
evidence. Mass estimates from permanent sulfonium ions preserve intrinsic charge.
Alternative formulas and isotopic overlaps are candidate matches only.
The matched-signal fraction is descriptive, never a quantitative conversion.

See [the validation documentation](../../../examples/lcms_qc/README.md)
for assumptions, reference spectra and reproducible commands.

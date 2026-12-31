# Charge-aware LC-MS/MS peptide evidence audit

Open Research Track #12 ([issue #15](https://github.com/YuyangSunshine/PepPilot/issues/15)).
A local CPU skill for analytical quality control of existing peptide assignments.
It uses the verified BILN/HELM graph, not a sequence-only mass shortcut, and
reports candidate assignments with evidence boundaries. It is not an experimental
synthesis tool, structural identification, purity measurement, or conversion model.

## Method

* Normalize exchangeable protonation by correcting the graph hydrogen count
  from pH-dependent net charge to intrinsic positive charge; retain permanent
  charge and subtract the electron mass. Proton addition uses 1.007276466621 Da.
  Neutral masses and reference-ion masses are explicitly distinguished.
* Generate the positive proton-addition charge series and nominal isotope-bin
  centroids through probability/mass-moment convolution of natural abundances
  from RDKit. Truncated isotope envelopes preserve absolute probability.
* Match finite, positive centroid m/z values within the specified ppm tolerance.
  Report every candidate rather than assigning arbitrary nearest-hit identities.
  Formula alternatives include residue loss, selected existing bond-opening
  formulas, oxidation, dehydration and adduct hypotheses; these are not
  experimentally proven structures or an exhaustive side-product library.
* Separate MS1 intact-ion compatibility from MS2 precursor metadata and observed
  product ions. Annotate canonical uncapped linear singly charged b/y ions only.
  Cyclic and modified fragmentation is deliberately unsupported. A single mass
  match cannot distinguish isomers or establish chemical identity.
* Return a descriptive target-ion signal fraction among unique positive
  MS1 matches only, never purity or reaction conversion. Ionization response,
  chromatography and calibrated integration are necessary for quantitative inference.

## Reproduce

From the repository root:

```bash
pip install -e '.[lcms]'
python -m pytest -q tests/peptide/test_lcms_qc.py tests/test_skills_contract.py
python skills/native/peptide-lcms-qc/scripts/run.py --describe
printf '%s\n' '{"notation":"GP","spectrum_type":"ms2","precursor_mz":173.0926,"max_charge":1,"peaks":[{"mz":116.0708,"intensity":100}]}' | python skills/native/peptide-lcms-qc/scripts/run.py
```

### MoNA empirical reference audit

Use the public [MoNA Dipeptide_pos library](https://mona.fiehnlab.ucdavis.edu/spectra/browse?query=tags.text%3A%27Dipeptide_pos%27).
Download the source locally; neither the source spectra nor contributor metadata
are redistributed here. The snapshot hash is pinned in [mona-summary.json](mona-summary.json).
If the remote collection changes, report the new hash and counts rather than
claiming exact reproduction of this snapshot.

```bash
curl -fsSL "https://mona.fiehnlab.ucdavis.edu/rest/spectra/search?query=tags.text%3A'Dipeptide_pos'&size=1000&page=0" -o dipeptides.json
python examples/lcms_qc/validate_mona.py dipeptides.json --out mona-audit.json
```

Results (RDKit 2026.9.3; fixed 10 ppm window, no selection by agreement):

| Audit result | Count |
| --- | ---: |
| All source records | 521 |
| Canonical positive [M+H]+ MS2 records, distinct sequences | 295 |
| Excluded non-protonated/dehydrated precursor adducts | 226 |
| Independent FASTA graph mass/formula agreement | 295/295 |
| Compatible precursor metadata (not measured MS1 confirmation) | 295/295 |
| Source MOL structure parses and formula agrees | 252 |
| Source MOL structure cannot be sanitized | 43 |
| At least one observed b/y fragment match | 118/295 |
| Reversed sequence controls with more / fewer / equal fragment matches than true sequence | 24 / 82 / 175 |
| Residual precursor centroid within 10 ppm in product spectra | 0/295 |

The precursor metadata are highly consistent with computed masses (median
absolute error 0.000103 ppm); this does **not** demonstrate mass spectrometer
accuracy. The reverse controls are same-composition isomers, and the
ties/reversed wins demonstrate why sparse MS2 matches cannot confirm sequence.
The 43 failed MOL parses are reported separately, not counted as proof of
wrong chemistry. No selection was made based on observed fragment agreement.

### MassBank independent record audit

Eight fixed experimental MS2 records from [MassBank](https://github.com/MassBank/MassBank-data/tree/a35b0885ace0b48a497650695c31893d10a3b032),
including three records of the same cyclo(Pro-Leu) compound (not independent
structures), supply a second library check. The script downloads the exact
accessions at the pinned commit and records individual SHA-256 hashes.

```bash
python examples/lcms_qc/validate_massbank.py --cache ./massbank-local --out massbank-audit.json
```

[Results](massbank-audit.json) show formula/precursor metadata compatibility
for all eight records; observed product peaks are independently annotated
only for supported linear peptides. Three cyclic records report
`CH$EXACT_MASS=210.277`, matching average mass rather than the calculated
monoisotopic value 210.136827816 Da; the recorded protonated precursor is
compatible with 211.144104283 Da. The glycylleucine record has the same
average-versus-monoisotopic discrepancy. The explicit distinction prevents
false mismatch decisions driven by a metadata field label.

## Scope and validation limitations

Computational regression controls cover permanent charge, crosslinked molecular
formula balances, chlorine/bromine isotope distributions, pH invariance,
ambiguity, input integrity and CLI parity. These controls are **not** real
crosslinked-product spectra. The two real-spectra audits are MS2 reference
data, not quantitative LC-MS conversion experiments. The module currently
accepts centroid CSV/JSON, not vendor files or mzML; sodium/ammonium adducts,
negative ions, chromatographic integration and cyclic MS2 structural
interpretation remain outside this release.

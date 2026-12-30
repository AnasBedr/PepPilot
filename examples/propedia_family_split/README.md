# Propedia 2026 metadata split validation

A real-data, offline audit of the public Propedia 26 supplement, version v15,
pinned to `89145f31aa752cc18a867b4d7357719bc7f9d751`.
No new biological measurements, structure generation, or model predictions.
The original data are CC BY 4.0; cite the
[Propedia 26 supplement](https://github.com/LBS-UFMG/propedia26-sm/tree/89145f31aa752cc18a867b4d7357719bc7f9d751).
The upstream citation currently identifies the release as in development.

## Reproduce

Install the optional dependencies and install MMseqs2 separately.
Results below used MMseqs2 release 20-ae60e and four threads. A second end-to-end skill invocation at eight threads produced byte-identical Parquet and audit JSON.

```sh
pip install -e '.[propedia]'
mkdir -p propedia-input
base=https://raw.githubusercontent.com/LBS-UFMG/propedia26-sm/89145f31aa752cc18a867b4d7357719bc7f9d751/data
curl -fL "$base/propedia26_v15.csv" -o propedia-input/metadata.csv
curl -fL "$base/clusters_v15/sequence.tsv" -o propedia-input/sequence.tsv
printf '%s' '{"metadata":"propedia-input/metadata.csv","clusters":"propedia-input/sequence.tsv","output_dir":"propedia-result","threads":4}' |
  python skills/native/propedia-family-split/scripts/run.py
```

The source checksums are enforced by the implementation. For the retained
records, the PepPilot pipeline builds a connected component for every
explicit PDB accession, exact sequence, published seq100/sequence cluster,
exhaustively enumerated global peptide edit-distance edge, and detected
receptor alignment at the declared thresholds. The entire component gets
one split. The output contains only source identifiers and partition metadata,
not raw sequences or affinity estimates. Join back to the pinned source CSV
by `source_id` to recover original records.

## Observed validation (CPU, public dataset)

| Metric | Observed |
|---|---:|
| Source records | 73,392 |
| Canonical paired sequences before search | 43,323 |
| Noncanonical or empty sequence quarantine | 30,069 |
| Additional receptor self-hit failure quarantine | 1 |
| Training | 34,658 |
| Validation | 4,332 |
| Test | 4,332 |
| Components among retained records | 1,539 |
| Largest retained component | 26,198 |
| Exact peptide edit-distance edges | 9,915 |
| Distinct detected receptor alignment pairs | 727,076 |

The full source-level audit is in [audit.json](audit.json). The baseline is
a deterministic row-hash split at the same target fractions, not an ML score.

| Overlap category | Row hash baseline | Component split |
|---|---:|---:|
| PDB accession | 4,364 | 0 |
| Published seq100 group | 3,564 | 0 |
| Published sequence cluster | 356 | 0 |
| Exact peptide sequence | 3,564 | 0 |
| Exact receptor sequence | 3,447 | 0 |
| Near-peptide sequence pairs | 7,068 | 0 |
| Detected receptor alignment pairs | 360,171 | 0 |

Group counts count groups present in more than one split; edge counts count
unordered pairs for which at least one endpoint record occurs in a different
split from the other. The categories are not independent and must not be summed.
The supplementary sequence TSV contains 5,955 membership records; only 5,348
are retained. The CSV column alone is a sparse label, not a complete membership
index.

## Limitations

These numbers establish disjointness with respect to **declared detected
relations**, not universal biological nonhomology. MMseqs2 uses a heuristic
prefilter; a missing hit is not a certificate of unrelatedness. We exclude
noncanonical/ambiguous paired sequences from the split rather than silently
mapping them to standard residues. One receptor that failed the self-hit check
was also quarantined. The retained graph is induced on the retained records;
quarantined records are not used for training or evaluation. Related binding
motifs, structural similarity, study-specific biases and undetected remote
homology may remain. The largest component is 60.5% of the retained records;
this illustrates why naïve row splitting or independent peptide/receptor splits
cannot ensure disjointness in a paired-interaction dataset. No downstream
model performance or activity claim is made.

## Independent validation

`verify.py` independently joins the Parquet back to the original source,
checks supplementary cluster membership and each metadata grouping, scans a
separately generated directed receptor hit table, and recomputes every
cross-split peptide distance. It verified 1,467,673 directed alignment rows
and 17,996,664 cross-split unique-peptide pairs on the real release with
zero declared violations.

To generate its independent receptor alignment evidence, write the unique
canonical receptors from the source (only records with both sequences
canonical) under SHA-256 identifiers. The same search settings as the skill:

```sh
python - <<'PY'
import csv, hashlib
aa = set("ACDEFGHIKLMNPQRSTVWY")
with open("propedia-input/metadata.csv") as f:
    sequences = sorted({r["PROTEIN_SEQ"] for r in csv.DictReader(f, delimiter=";")
        if r["PEPTIDE_SEQ"] and r["PROTEIN_SEQ"]
        and set(r["PEPTIDE_SEQ"] + r["PROTEIN_SEQ"]) <= aa})
with open("propedia-input/receptors.fasta", "w") as f:
    for seq in sequences:
        f.write(">" + hashlib.sha256(seq.encode()).hexdigest() + "\n" + seq + "\n")
PY
mmseqs easy-search propedia-input/receptors.fasta propedia-input/receptors.fasta \
  propedia-input/receptor-edges.tsv propedia-input/mmseqs-tmp \
  --min-seq-id 0.4 -c 0.8 --cov-mode 0 -e 0.001 -s 5.7 --max-seqs 20000 \
  --threads 4 --split-memory-limit 4G --format-output query,target,fident,qcov,tcov,evalue
python examples/propedia_family_split/verify.py \
  --metadata propedia-input/metadata.csv --clusters propedia-input/sequence.tsv \
  --edge-table propedia-input/receptor-edges.tsv --result propedia-result
```

Keep the downloaded metadata and intermediate alignment table outside Git.

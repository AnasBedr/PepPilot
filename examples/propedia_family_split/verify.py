import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

ap = argparse.ArgumentParser(
    description="Independent check of emitted split against source and MMseqs2 alignments"
)
ap.add_argument("--metadata", type=Path, required=True)
ap.add_argument("--clusters", type=Path, required=True)
ap.add_argument("--edge-table", type=Path, required=True)
ap.add_argument("--result", type=Path, required=True)
args = ap.parse_args()
a = args.result
p = pq.read_table(a / "split.parquet").to_pylist()
assert len(p) == len({q["source_id"] for q in p})
d = {q["source_id"]: q for q in p}
audit = json.loads((a / "audit.json").read_text())
for path, key in [
    (args.metadata, "metadata_sha256"),
    (args.clusters, "clusters_sha256"),
    (a / "split.parquet", "parquet_sha256"),
]:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == audit[key]
with args.metadata.open() as f:
    r = list(csv.DictReader(f, delimiter=";"))
assert set(d) == {x["id"] for x in r}
assert all(
    x["pdb_id"] == row["PDB_ID"].upper()
    and x["seq100_representative"] == row["seq100_clusters"]
    for row in r
    for x in [d[row["id"]]]
)
keys = {
    k: defaultdict(set)
    for k in ["pdb", "seq100", "pcluster", "peptide", "receptor", "group"]
}
for row in r:
    x = d[row["id"]]
    if x["split"] == "quarantine":
        assert x["reason"] and x["group_id"] is None
        continue
    assert x["reason"] is None and x["group_id"]
    assert set(row["PEPTIDE_SEQ"] + row["PROTEIN_SEQ"]) <= set("ACDEFGHIKLMNPQRSTVWY")
    k = x["split"]
    for f, v in [
        ("pdb", x["pdb_id"]),
        ("seq100", x["seq100_representative"]),
        ("pcluster", x["sequence_cluster"]),
        ("peptide", row["PEPTIDE_SEQ"]),
        ("receptor", hashlib.sha256(row["PROTEIN_SEQ"].encode()).hexdigest()),
        ("group", x["group_id"]),
    ]:
        if v is not None:
            keys[f][v].add(k)
assert all(len(v) == 1 for group in keys.values() for v in group.values())
# Confirm full supplementary cluster membership from source, not just sparse labels.
with args.clusters.open() as f:
    for label, n, m in csv.reader(f, delimiter="\t"):
        ids = [i.strip() for i in m.split(",")]
        assert len(ids) == int(n)
        assert all(d[i]["sequence_cluster"] == label for i in ids)
        assert len({d[i]["split"] for i in ids if d[i]["split"] != "quarantine"}) <= 1
# Stream independent directed receptor hits. Every retained hit stays in one split.
n = 0
retained = 0
for line in args.edge_table.open():
    q, t, *_ = line.rstrip().split("\t")
    n += 1
    if q in keys["receptor"] and t in keys["receptor"]:
        retained += 1
        assert keys["receptor"][q] == keys["receptor"][t]
# Direct cross-split peptide check, independent of the component algorithm.
cross = 0
by = {
    s: sorted(k for k, v in keys["peptide"].items() if s in v)
    for s in ["train", "validation", "test"]
}
for i, si in enumerate(by):
    for sj in list(by)[i + 1 :]:
        x, y = by[si], by[sj]
        ly = np.array([len(k) for k in y])
        for start in range(0, len(x), 256):
            xx = x[start : start + 256]
            if not xx or not y:
                continue
            lx = np.array([len(k) for k in xx])
            dd = process.cdist(
                xx, y, scorer=Levenshtein.distance, dtype=np.int32, workers=1
            )
            assert not np.any(5 * dd <= np.maximum(lx[:, None], ly[None, :]))
            cross += len(xx) * len(y)
assert all(
    audit["counts"][k] == sum(x["split"] == k for x in p) for k in audit["counts"]
)
print(
    json.dumps(
        {
            "source_rows": len(p),
            "split_counts": dict(Counter(x["split"] for x in p)),
            "directed_receptor_rows_checked": n,
            "retained_directed_rows": retained,
            "cross_split_peptide_pairs_checked": cross,
            "violations": 0,
        },
        indent=2,
    )
)

"""Deterministic, provenance-preserving leakage audit of Propedia metadata.

No structure generation or activity prediction. Rows are joined by source ID.
The split guarantees separation only for the declared similarity evidence.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

SOURCE_COMMIT = "89145f31aa752cc18a867b4d7357719bc7f9d751"
SOURCE_URL = f"https://github.com/LBS-UFMG/propedia26-sm/tree/{SOURCE_COMMIT}"
METADATA_SHA256 = "c55fcb159691d4370f7894667ce69499a549d12c028dff05dec1511131794a86"
CLUSTERS_SHA256 = "71298a765f8e62a85ae98d15438d5f9015c64cbce905961f5587646682bf3be2"
AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
REQUIRED = (
    "id",
    "PDB_ID",
    "PEPTIDE_SEQ",
    "PROTEIN_SEQ",
    "sequence-cluster",
    "seq100_clusters",
)
SPLITS = ("train", "validation", "test")
WEIGHTS = (8, 1, 1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Record:
    id: str
    pdb: str
    peptide: str
    receptor: str
    seq100: str
    leader_cluster: str

    @property
    def eligible(self) -> bool:
        return bool(
            self.peptide
            and self.receptor
            and set(self.peptide) <= AA
            and set(self.receptor) <= AA
        )


def load_records(path: Path) -> dict[str, Record]:
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        fields = reader.fieldnames or []
        if not set(REQUIRED) <= set(fields) or len(fields) != len(set(fields)):
            raise ValueError("invalid Propedia CSV schema")
        for row in reader:
            if None in row or any(row[k] is None for k in REQUIRED):
                raise ValueError("malformed Propedia CSV row")
            rid, pdb = row["id"], row["PDB_ID"]
            if (
                not rid
                or rid != rid.strip()
                or any(c in rid for c in "\r\n\t")
                or rid in rows
            ):
                raise ValueError("empty, malformed or duplicate source ID")
            if not re.fullmatch(r"[0-9A-Za-z]{4}", pdb):
                raise ValueError(f"invalid PDB ID for {rid}")
            rows[rid] = Record(
                rid,
                pdb.upper(),
                row["PEPTIDE_SEQ"],
                row["PROTEIN_SEQ"],
                row["seq100_clusters"],
                row["sequence-cluster"],
            )
    if not rows or any(r.seq100 not in rows for r in rows.values()):
        raise ValueError("empty dataset or missing seq100 representative")
    return rows


def load_published_clusters(path: Path, rows: dict[str, Record]) -> dict[str, str]:
    """The supplementary TSV enumerates complete membership, not sparse leader labels."""
    member_map: dict[str, str] = {}
    clusters = set()
    with path.open(encoding="utf-8", newline="") as f:
        for fields in csv.reader(f, delimiter="\t"):
            if len(fields) != 3:
                raise ValueError("invalid sequence cluster TSV row")
            label, count, members = fields
            parts = [part.strip() for part in members.split(",")]
            if (
                not label
                or label in clusters
                or int(count) != len(parts)
                or len(set(parts)) != len(parts)
                or any(p not in rows for p in parts)
            ):
                raise ValueError("invalid or duplicate sequence cluster")
            clusters.add(label)
            for rid in parts:
                if rid in member_map:
                    raise ValueError("record belongs to multiple sequence clusters")
                member_map[rid] = label
    for rid, row in rows.items():
        if row.leader_cluster and member_map.get(rid) != row.leader_cluster:
            raise ValueError("sparse CSV cluster label disagrees with full TSV")
    return member_map


class UnionFind:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}
        self.size = dict.fromkeys(self.parent, 1)

    def find(self, k):
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if (self.size[a], a) < (self.size[b], b):
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def _union_keys(uf, entries):
    first = {}
    for rid, key in entries:
        if key in first:
            uf.union(rid, first[key])
        else:
            first[key] = rid
    return first


def peptide_pairs(sequences: list[str], *, block_size: int = 256):
    """Exact global normalized edit distance <= 0.20, including transitive edges."""
    import numpy as np
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    lengths = np.array(list(map(len, sequences)), dtype=np.int32)
    for start in range(0, len(sequences), block_size):
        sub = sequences[start : start + block_size]
        # int32 avoids overflow for arbitrary permitted source sequences.
        distance = process.cdist(
            sub, sequences, scorer=Levenshtein.distance, dtype=np.int32, workers=1
        )
        row, col = np.nonzero(
            5 * distance
            <= np.maximum(lengths[start : start + len(sub), None], lengths[None, :])
        )
        for i, j in zip(row.tolist(), col.tolist()):
            i += start
            if i < j:
                yield sequences[i], sequences[j]


def run_receptor_search(sequences: list[str], work: Path, threads: int, timeout: int):
    """Use all-vs-all heuristic MMseqs2 search, rather than representative-only clustering."""
    executable = shutil.which("mmseqs")
    if executable is None:
        raise RuntimeError("MMseqs2 must be installed on PATH")
    if len(sequences) > 20000:
        raise ValueError("release exceeds the declared MMseqs2 max-seqs bound")
    fasta = work / "receptors.fasta"
    with fasta.open("w", encoding="ascii") as f:
        for seq in sequences:
            f.write(f">{sha(seq)}\n{seq}\n")
    output = work / "edges.tsv"
    version = subprocess.run(
        [executable, "version"], capture_output=True, text=True, check=True, timeout=30
    ).stdout.strip()
    args = [
        executable,
        "easy-search",
        str(fasta),
        str(fasta),
        str(output),
        str(work / "mmseqs-tmp"),
        "--min-seq-id",
        "0.4",
        "-c",
        "0.8",
        "--cov-mode",
        "0",
        "-e",
        "0.001",
        "-s",
        "5.7",
        "--max-seqs",
        "20000",
        "--threads",
        str(threads),
        "--split-memory-limit",
        "4G",
        "--format-output",
        "query,target,fident,qcov,tcov,evalue",
    ]
    with (work / "mmseqs.log").open("w") as log:
        subprocess.run(
            args, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout
        )
    if not output.is_file():
        raise RuntimeError("MMseqs2 returned without an edge table")
    return output, version


def load_receptor_edges(path: Path, keys: set[str], *, allow_missing=False):
    """Validate hits and flag self-hit failures as unresolved, not proof of absence."""
    seen = set()
    edges = set()
    with path.open(encoding="ascii") as f:
        for line in f:
            q, t, identity, qc, tc, e = line.rstrip("\n").split("\t")
            if q not in keys or t not in keys:
                raise ValueError("unrecognized MMseqs2 sequence ID")
            v = tuple(map(float, (identity, qc, tc, e)))
            # MMseqs2 fident is fractional, and printed coverage may round.
            if not all(math.isfinite(x) for x in v) or not (
                0.4 <= v[0] <= 1
                and 0.8 <= v[1] <= 1
                and 0.8 <= v[2] <= 1
                and 0 <= v[3] <= 0.001
            ):
                raise ValueError("MMseqs2 row outside declared thresholds")
            if q == t:
                seen.add(q)
            else:
                edges.add(tuple(sorted((q, t))))
    missing = keys - seen
    if missing and not allow_missing:
        raise ValueError("MMseqs2 search lacks self-hits for some receptor IDs")
    if not seen:
        raise ValueError("no MMseqs2 self-hits")
    # A self-hit failure does not justify assigning that receptor to a split.
    if allow_missing:
        return sorted(edge for edge in edges if not missing.intersection(edge)), missing
    return sorted(edges)


def assign_components(groups: dict[str, list[str]]) -> dict[str, str]:
    """Deterministic largest-first packing; never break components to meet quotas."""
    total = sum(map(len, groups.values()))
    counts = [0, 0, 0]
    answer = {}
    for label, members in sorted(
        groups.items(), key=lambda pair: (-len(pair[1]), pair[0])
    ):
        n = len(members)
        # Choose assignment minimizing incremental squared count error; weight by target
        # to keep small holdouts from starvation, without claiming exact proportions.
        i = min(
            range(3),
            key=lambda j: (
                (
                    (10 * (counts[j] + n) - WEIGHTS[j] * total) ** 2
                    - (10 * counts[j] - WEIGHTS[j] * total) ** 2
                )
                / WEIGHTS[j],
                j,
            ),
        )
        counts[i] += n
        answer[label] = SPLITS[i]
    return answer


def build_partition(
    rows, published, receptor_edges, *, similarity_pairs=None, unresolved_receptors=()
):
    unresolved_receptors = set(unresolved_receptors)
    eligible = {
        rid: r
        for rid, r in rows.items()
        if r.eligible and sha(r.receptor) not in unresolved_receptors
    }
    if not eligible:
        raise ValueError("no canonical paired records")
    uf = UnionFind(eligible)
    key_tables = {
        "pdb": [(rid, r.pdb) for rid, r in eligible.items()],
        "seq100": [(rid, r.seq100) for rid, r in eligible.items()],
        "published_sequence_cluster": [
            (rid, published[rid]) for rid in eligible if rid in published
        ],
        "peptide_exact": [(rid, r.peptide) for rid, r in eligible.items()],
        "receptor_exact": [(rid, sha(r.receptor)) for rid, r in eligible.items()],
    }
    first = {k: _union_keys(uf, v) for k, v in key_tables.items()}
    pep = sorted(first["peptide_exact"])
    pp = list(peptide_pairs(pep) if similarity_pairs is None else similarity_pairs)
    for a, b in pp:
        uf.union(first["peptide_exact"][a], first["peptide_exact"][b])
    for a, b in receptor_edges:
        uf.union(first["receptor_exact"][a], first["receptor_exact"][b])
    raw = defaultdict(list)
    for rid in sorted(eligible):
        raw[uf.find(rid)].append(rid)
    # Stable group labels independent of union order and representative choice.
    groups = {sha("\n".join(members)): members for members in raw.values()}
    group_split = assign_components(groups)
    assignment = {
        rid: (gid, group_split[gid])
        for gid, members in groups.items()
        for rid in members
    }

    # This validates the actual emitted assignment, not just component bookkeeping.
    # Deterministic naive row split supplies an empirical leakage comparison.
    order = sorted(eligible, key=lambda rid: (sha("row-baseline/v1:" + rid), rid))
    n = len(order)
    naive = {
        rid: SPLITS[0 if i < 8 * n // 10 else 1 if i < 9 * n // 10 else 2]
        for i, rid in enumerate(order)
    }
    final = {rid: value[1] for rid, value in assignment.items()}

    def audit(split):
        results = {}
        for name, entries in key_tables.items():
            per_key = defaultdict(set)
            for rid, key in entries:
                per_key[key].add(split[rid])
            results[name] = sum(len(v) > 1 for v in per_key.values())
        for name, edges, key in (
            ("peptide_near_edges", pp, "peptide_exact"),
            ("receptor_detected_edges", receptor_edges, "receptor_exact"),
        ):
            per_key = defaultdict(set)
            for rid, k in key_tables[key]:
                per_key[k].add(split[rid])
            results[name] = sum(
                any(a != b for a in per_key[x] for b in per_key[y]) for x, y in edges
            )
        return results

    split_audit = audit(final)
    if any(split_audit.values()):
        raise RuntimeError("partition violates declared leakage constraints")
    records = []
    for rid, r in sorted(rows.items()):
        gid, split = assignment.get(rid, (None, "quarantine"))
        records.append(
            {
                "source_id": rid,
                "pdb_id": r.pdb,
                "sequence_cluster": published.get(rid),
                "seq100_representative": r.seq100,
                "group_id": gid,
                "split": split,
                "reason": None
                if rid in eligible
                else (
                    "unresolved_receptor_search"
                    if r.eligible
                    else "unresolved_noncanonical_or_empty_sequence"
                ),
            }
        )
    counts = Counter(r["split"] for r in records)
    result = {
        "records_total": len(rows),
        "eligible": n,
        "quarantined": len(rows) - n,
        "unresolved_receptor_ids": len(unresolved_receptors),
        "unresolved_receptor_records": sum(
            r.eligible and rid not in eligible for rid, r in rows.items()
        ),
        "counts": {k: counts[k] for k in (*SPLITS, "quarantine")},
        "fractions_of_eligible": {k: counts[k] / n for k in SPLITS},
        "nonempty_holdouts": bool(counts["validation"] and counts["test"]),
        "component_count": len(groups),
        "largest_component": max(map(len, groups.values())),
        "unique_peptides": len(pep),
        "unique_receptors": len(first["receptor_exact"]),
        "published_cluster_members_all_rows": len(published),
        "published_cluster_members_eligible": sum(rid in published for rid in eligible),
        "peptide_near_edges": len(pp),
        "receptor_detected_edges": len(receptor_edges),
        "declared_cross_split_violations": split_audit,
        "row_hash_baseline_cross_split_violations": audit(naive),
    }
    if not result["nonempty_holdouts"]:
        result["warning"] = (
            "No usable three-way split: connected components exhaust available holdouts."
        )
    elif any(abs(counts[k] / n - w / 10) > 0.05 for k, w in zip(SPLITS, WEIGHTS)):
        result["warning"] = (
            "Component sizes preclude near-target 80/10/10 proportions under this packing."
        )
    return records, result


def build_release(
    metadata: Path, clusters: Path, output: Path, *, threads=4, timeout=1200
):
    """Build in a temporary directory and publish a new result directory only on success."""
    if (
        type(threads) is not int
        or not 1 <= threads <= 8
        or type(timeout) is not int
        or not 30 <= timeout <= 3600
    ):
        raise ValueError("threads must be 1–8; timeout seconds 30–3600")
    if output.exists() or output.is_symlink():
        raise FileExistsError("output directory must not exist")
    if not output.parent.is_dir():
        raise ValueError("output parent directory must exist")
    if (
        sha256_file(metadata) != METADATA_SHA256
        or sha256_file(clusters) != CLUSTERS_SHA256
    ):
        raise ValueError("source hashes disagree with pinned Propedia release")
    import numpy
    import pyarrow as pa
    import pyarrow.parquet as pq
    import rapidfuzz

    rows = load_records(metadata)
    published = load_published_clusters(clusters, rows)
    receptors = sorted({r.receptor for r in rows.values() if r.eligible})
    with tempfile.TemporaryDirectory(prefix="propedia-build-", dir=output.parent) as d:
        work = Path(d)
        edge_path, version = run_receptor_search(receptors, work, threads, timeout)
        edges, unresolved = load_receptor_edges(
            edge_path, set(map(sha, receptors)), allow_missing=True
        )
        records, report = build_partition(
            rows, published, edges, unresolved_receptors=unresolved
        )
        report.update(
            {
                "schema_version": "propedia-family-split/1.0",
                "source": SOURCE_URL,
                "source_license": "CC-BY-4.0",
                "metadata_sha256": METADATA_SHA256,
                "clusters_sha256": CLUSTERS_SHA256,
                "mmseqs_version": version,
                "numpy_version": numpy.__version__,
                "rapidfuzz_version": rapidfuzz.__version__,
                "pyarrow_version": pa.__version__,
                "receptor_search": {
                    "min_identity": 0.4,
                    "min_bidirectional_coverage": 0.8,
                    "evalue": 0.001,
                    "sensitivity": 5.7,
                    "max_seqs": 20000,
                },
                "peptide_metric": "exact global Levenshtein distance / max(lengths) <= 0.20",
                "limitations": [
                    "MMseqs2 is heuristic; absence of a hit is not proof of nonhomology.",
                    "Quarantined records are not assigned to training or evaluation; grouping is on the retained records.",
                    "Search self-hit failures are quarantined, not classified as unrelated.",
                    "No guarantee against shared binding motifs, structure, or unobserved homology.",
                    "Source metadata stays external; join source_id to the pinned CSV id.",
                ],
            }
        )
        staging = work / "result"
        staging.mkdir()
        table = pa.Table.from_pylist(
            records,
            schema=pa.schema(
                [
                    (c, pa.string())
                    for c in (
                        "source_id",
                        "pdb_id",
                        "sequence_cluster",
                        "seq100_representative",
                        "group_id",
                        "split",
                        "reason",
                    )
                ]
            ),
        )
        pq.write_table(table, staging / "split.parquet", compression="zstd")
        report["parquet_sha256"] = sha256_file(staging / "split.parquet")
        (staging / "audit.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
        # Avoid silently replacing an existing result directory.
        output.mkdir()
        try:
            for p in staging.iterdir():
                p.rename(output / p.name)
        except BaseException:
            shutil.rmtree(output)
            raise
    return report

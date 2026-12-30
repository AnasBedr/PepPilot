import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from peppilot.datasets.propedia_split import (
    Record,
    build_partition,
    build_release,
    load_published_clusters,
    load_receptor_edges,
    load_records,
    peptide_pairs,
    sha,
)

ROOT = Path(__file__).resolve().parents[2]


def rec(rid, pdb, p, r, seq100=None, label=""):
    return Record(rid, pdb, p, r, seq100 or rid, label)


def sample():
    return {
        "a": rec("a", "1AAA", "AAAAA", "A" * 60, label="S1"),
        "b": rec("b", "2BBB", "AAAAC", "C" * 60),
        "c": rec("c", "2BBB", "CCCCC", "D" * 60),
        "d": rec("d", "3CCC", "DDDDD", "E" * 60),
        "e": rec("e", "4DDD", "EEEEE", "F" * 60),
        "f": rec("f", "5EEE", "FFFFF", "G" * 60),
        "g": rec("g", "6FFF", "GGGGG", "H" * 60),
        "h": rec("h", "7GGG", "HHHHH", "I" * 60),
        "q": rec("q", "8HHH", "AX", "L" * 60),
    }


def test_graph_transitive_and_reproducible():
    rows = sample()
    published = {"a": "S1", "d": "S1"}
    edges = [(sha("D" * 60), sha("F" * 60))]
    pairs = [("AAAAA", "AAAAC")]
    result, audit = build_partition(rows, published, edges, similarity_pairs=pairs)
    reverse, audit2 = build_partition(
        dict(reversed(list(rows.items()))),
        published,
        edges,
        similarity_pairs=list(reversed(pairs)),
    )
    assert result == reverse and audit == audit2
    by_id = {r["source_id"]: r for r in result}
    assert len({by_id[k]["group_id"] for k in "abcde"}) == 1
    assert by_id["q"]["split"] == "quarantine" and by_id["q"]["group_id"] is None
    assert audit["eligible"] == 8 and audit["quarantined"] == 1
    assert sum(audit["counts"].values()) == len(rows)
    assert all(v == 0 for v in audit["declared_cross_split_violations"].values())
    assert audit["largest_component"] == 5
    assert set(audit["counts"]) == {"train", "validation", "test", "quarantine"}


def test_published_cluster_membership_and_validation(tmp_path):
    rows = sample()
    f = tmp_path / "cluster.tsv"
    f.write_text("S1\t2\ta, d\n")
    assert load_published_clusters(f, rows) == {"a": "S1", "d": "S1"}
    for bad in (
        "S1\t3\ta, d\n",
        "S1\t2\ta, bogus\n",
        "S1\t2\ta,a\n",
        "S1\t2\ta,d\nS2\t1\td\n",
        "S2\t2\ta,d\n",
    ):
        f.write_text(bad)
        with pytest.raises(ValueError):
            load_published_clusters(f, rows)


def test_source_schema_and_representatives(tmp_path):
    path = tmp_path / "tiny.csv"
    head = [
        "id",
        "PDB_ID",
        "PEPTIDE_SEQ",
        "PROTEIN_SEQ",
        "sequence-cluster",
        "seq100_clusters",
    ]

    def write(rows):
        with path.open("w") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(head)
            writer.writerows(rows)

    a = ["a", "1AAA", "AAAA", "CCCC", "", "a"]
    write([a])
    assert load_records(path)["a"].eligible
    write([a, a])
    with pytest.raises(ValueError, match="duplicate"):
        load_records(path)
    write([a[:-1] + ["nope"]])
    with pytest.raises(ValueError, match="representative"):
        load_records(path)


def test_receptor_rows_fail_closed(tmp_path):
    f = tmp_path / "edges.tsv"
    a, b = sha("A"), sha("B")
    self_hits = f"{a}\t{a}\t1\t1\t1\t0\n{b}\t{b}\t1\t1\t1\t0\n"
    edge = f"{a}\t{b}\t0.4\t0.8\t1\t0.001\n"
    f.write_text(self_hits + edge + edge)
    assert load_receptor_edges(f, {a, b}) == [tuple(sorted((a, b)))]
    for bad in (
        "",
        self_hits + edge.replace("0.4", "0.39"),
        self_hits + edge.replace("0.8", "nan"),
        self_hits + edge.replace(b, "unknown"),
    ):
        f.write_text(bad)
        with pytest.raises(ValueError):
            load_receptor_edges(f, {a, b})


def test_peptide_edit_boundary():
    pytest.importorskip("rapidfuzz")
    pytest.importorskip("numpy")
    seq = ["AAAA", "AAAAA", "AAAAC", "AAACC", "CCCCC"]
    pairs = set(peptide_pairs(seq, block_size=2))
    # Insertion/deletion is included; an exact 1/5 boundary is accepted.
    assert ("AAAA", "AAAAA") in pairs and ("AAAAA", "AAAAC") in pairs
    assert ("AAAAA", "AAACC") not in pairs
    from rapidfuzz.distance.Levenshtein import distance

    reference = {
        (a, b)
        for i, a in enumerate(seq)
        for b in seq[i + 1 :]
        if 5 * distance(a, b) <= max(len(a), len(b))
    }
    assert pairs == reference


def test_giant_component_is_not_split():
    rows = {str(i): rec(str(i), "1AAA", "AAAA", "CCCC", "0") for i in range(10)}
    result, audit = build_partition(rows, {}, [], similarity_pairs=[])
    assert len({r["split"] for r in result}) == 1
    assert not audit["nonempty_holdouts"] and "warning" in audit


def test_source_hash_and_output_guards(tmp_path):
    f = tmp_path / "wrong.csv"
    f.write_text("wrong")
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        build_release(f, f, existing)
    with pytest.raises(ValueError, match="source hashes"):
        build_release(f, f, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_cli_describe_without_optional_packages():
    script = ROOT / "skills/native/propedia-family-split/scripts/run.py"
    proc = subprocess.run(
        [sys.executable, "-S", str(script), "--describe"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["skill"] == "propedia-family-split"


def test_missing_self_hit_is_quarantined(tmp_path):
    rows = sample()
    a, b = sha("A" * 60), sha("C" * 60)
    f = tmp_path / "missing.tsv"
    f.write_text(f"{a}\t{a}\t1\t1\t1\t0\n{a}\t{b}\t0.5\t1\t1\t0\n")
    edges, missing = load_receptor_edges(f, {a, b}, allow_missing=True)
    assert edges == [] and missing == {b}
    result, audit = build_partition(
        rows, {}, [], similarity_pairs=[], unresolved_receptors=missing
    )
    assert {r["source_id"]: r["reason"] for r in result}[
        "b"
    ] == "unresolved_receptor_search"
    assert audit["unresolved_receptor_records"] == 1 and audit["eligible"] == 7

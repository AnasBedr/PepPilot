import json
import time
from urllib.parse import parse_qs, urlsplit

import pytest

from peppilot.jobs import project_data as pd
from peppilot.jobs import target_research as tr
from peppilot.jobs import web_jobs as wj
from peppilot.jobs.contracts import sha256

CIF = """data_test
_entry.id 1ABC
_exptl.method 'X-RAY DIFFRACTION'
loop_
_atom_site.group_PDB
_atom_site.label_asym_id
_atom_site.type_symbol
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM A C 1 0 0 0
ATOM A N 1 1 0 0
HETATM B O . 2 0 0
#
"""


def test_discovery_preserves_species_and_checks_original(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "DATA", tmp_path)
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            {
                "results": [
                    {"primaryAccession": "P00001", "organism": {"scientificName": "species-a"}},
                    {"primaryAccession": "P00002", "organism": {"scientificName": "species-b"}},
                ]
            }
        )
    )
    urls = []
    monkeypatch.setattr(tr, "fetch", lambda url: urls.append(url) or source)
    result = tr.discover("target")
    assert len(result["targets"]) == 2
    requested = parse_qs(urlsplit(urls[-1]).query)
    assert requested["size"] == ["10"]
    assert requested["fields"] == [",".join(result["source_fields"])]
    assert tr.validate_discovery(result, {"query": "target"})
    result["targets"][0]["organism"]["scientificName"] = "invented"
    assert not tr.validate_discovery(result, {"query": "target"})


def test_structure_recomputed_and_input_mutation_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "DATA", tmp_path)
    source = tmp_path / "source.cif"
    source.write_text(CIF)
    monkeypatch.setattr(tr, "fetch", lambda url: source)
    result = tr.assess("1ABC")
    assert tr.validate_assessment(result, {"pdb_id": "1ABC"})
    result["metrics"]["atom_count"] = 100
    assert not tr.validate_assessment(result, {"pdb_id": "1ABC"})


def test_structure_identity_and_target_id_injection(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "DATA", tmp_path)
    source = tmp_path / "source.cif"
    source.write_text(CIF)
    monkeypatch.setattr(tr, "fetch", lambda url: source)
    with pytest.raises(ValueError, match="identity"):
        tr.assess("2ABC")
    with pytest.raises(ValueError, match="invalid_pdb"):
        tr.assess("../secret")


def test_job_idempotency_receipt_and_no_self_approval(tmp_path, monkeypatch):
    seed = tmp_path / "seed.txt"
    seed.write_text("synthetic")
    budget = dict(seconds=5, cpu_seconds=4, memory_bytes=256 * 1024**2, output_bytes=2 * 1024**2, cpus=1)
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "input_root": str(tmp_path),
                "inputs": {"seed": {"path": seed.name, "sha256": sha256(seed)}},
                "profiles": {
                    "fixture": {
                        "method": "engineering_canary",
                        "approved": True,
                        "review_id": "test",
                        "inputs": ["seed"],
                        "identity": {"chemical": "synthetic"},
                        "resource_caps": budget,
                    }
                },
            }
        )
    )
    monkeypatch.setenv("PEPPILOT_REGISTRY", str(registry))
    monkeypatch.setenv("PEPPILOT_JOB_ROOT", str(tmp_path / "jobs"))
    args = dict(operation="submit", profile_id="fixture", input_refs=["seed"], idempotency_key="repeat", resources=budget, job_id=None)
    a = wj.operate(args)
    b = wj.operate(args)
    assert a["job_id"] == b["job_id"]
    assert wj.validate_operation(a, args)
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline and wj.broker().status(b["job_id"])["status"] in {"queued", "running"}:
        time.sleep(0.05)
    collect = dict(operation="collect", profile_id=None, input_refs=[], idempotency_key=None, resources={}, job_id=b["job_id"])
    result = wj.operate(collect)
    assert wj.validate_operation(result, collect)
    assert not result["data"]["deliverable"]


def test_project_material_hash_and_large_reference(tmp_path, monkeypatch):
    monkeypatch.setenv("PEPPILOT_PROJECT_DATA", str(tmp_path))
    source = tmp_path / "large.bin"
    with source.open("wb") as f:
        f.truncate(33 * 1024**2)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"files": [{"local": "large.bin", "size": source.stat().st_size, "sha256": sha256(source)}]})
    )
    result = pd.read("large.bin")
    assert not result["files"]
    assert result["external_reference"]["sha256"] == sha256(source)

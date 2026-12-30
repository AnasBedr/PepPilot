"""Check Hyp against independent templates, including the opposite C4 isomer."""

import csv
import sys
from importlib.resources import files

import pytest

from peppilot.chemistry.notation import parse_notation


@pytest.mark.parametrize(
    ("notation", "left", "right"),
    [
        ("ac-G-Hyp-nh2", "CC(=O)NCC(=O)", "N"),
        ("cyclo(G-Hyp-A)", "N7CC(=O)", "N[C@@H](C)C7=O"),
    ],
)
def test_hyp_matches_bundled_stereoisomer(notation, left, right):
    chem = pytest.importorskip("rdkit.Chem")
    path = files("peppilot").joinpath("assets", "pypept_monomers.csv")
    with path.open(encoding="utf-8", newline="") as rows:
        templates = {r["Symbol"]: r["SMILES"] for r in csv.DictReader(rows)}

    def reference(code):
        smiles = templates[code].replace("[1*]", left).replace("[2*]", right)
        return chem.MolToSmiles(chem.MolFromSmiles(smiles), isomericSmiles=True)

    compiled = parse_notation(notation, verify_rdkit=True)
    assert compiled.isomeric_smiles == reference("Hyp")
    assert compiled.isomeric_smiles != reference("aHyp")
    assert (
        compiled.chemical_hash
        == parse_notation(notation, verify_rdkit=False).chemical_hash
    )


def test_hyp_identity_without_rdkit(monkeypatch):
    monkeypatch.setitem(sys.modules, "rdkit", None)
    compiled = parse_notation("ac-G-Hyp-nh2", pH=7.4, verify_rdkit=True)
    assert not compiled.rdkit_verified
    assert (
        compiled.chemical_spec["noncanonical_monomers"][0]["sidechain_stereochemistry"]
        == "4R"
    )
    # Pin the pre-correction cache key so old 4S results cannot be reused.
    assert (
        compiled.chemical_hash
        != "dd2317083ba121e21f06d91407ab19e70c662965b5fe51487b49de8d1371c8e0"
    )


@pytest.mark.parametrize(
    ("notation", "previous_hash"),
    [
        (
            "ac-G-P-nh2",
            "7175097fa326a54b09d22d4cd5a1a48b25be233fc429bbc54381876031adf815",
        ),
        (
            "cyclo(Nphe-Nleu-Sar-A-V-F)",
            "d337602e65f6d3eef2aeaa365498d89a42c9f72e2db0fce77f1e3dadc5dabacb",
        ),
    ],
)
def test_other_monomers_keep_existing_identity(notation, previous_hash):
    compiled = parse_notation(notation, pH=7.4, verify_rdkit=False)
    assert compiled.chemical_hash == previous_hash

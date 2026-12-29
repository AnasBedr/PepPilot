"""Regression tests for the 4 restored macromolecule-to-small-molecule peptide-bridge suites:
1. Protein folding, MSA, AMBER relaxation & EvoEF2 (`peppilot.protein` + `peppilot_protein_fold_energy`);
2. ESM-2 mutation/epistasis matrix, contacts, embeddings & developability endpoints (`peppilot_protein_properties`);
3. Target PDB/UniProt retrieval, chain parsing & binding-site geometry (`peppilot_pdb_binding_site`);
4. Peptidomimetic/linker/warhead RDKit cheminformatics, PAINS/ADMET & protein-ligand contacts (`peppilot_small_molecule_chem`).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from peppilot.mcp.server import PepPilotMCPServer

REPO_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_COMPLEX_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O
ATOM      5  N   ASP A   2       3.320   1.520   0.000  1.00 20.00           N
ATOM      6  CA  ASP A   2       3.950   2.830   0.000  1.00 20.00           C
ATOM      7  OD1 ASP A   2       5.200   3.100   0.500  1.00 20.00           O
ATOM      8  N   TRP A   3       8.500   8.500   8.500  1.00 20.00           N
ATOM      9  CA  TRP A   3       9.800   8.500   8.500  1.00 20.00           C
HETATM   10  N1  LIG L 101       5.500   3.200   2.900  1.00 10.00           N
HETATM   11  C1  LIG L 101       6.400   3.800   3.200  1.00 10.00           C
END
"""


def test_pdb_chain_parsing_fasta_and_binding_sites_via_mcp(tmp_path: Path):
    srv = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=tmp_path / "ws")

    chains = srv.call_tool("peppilot_pdb_binding_site", {"action": "parse_chains", "pdb_content": SAMPLE_COMPLEX_PDB})
    assert chains["status"] == "ok"
    assert chains["chains"]["A"]["sequence"] == "ADW"
    assert chains["chains"]["A"]["residue_count"] == 3

    sites = srv.call_tool("peppilot_pdb_binding_site", {"action": "identify_binding_sites", "pdb_content": SAMPLE_COMPLEX_PDB, "radius_angstrom": 5.0})
    assert sites["status"] == "ok"
    assert "LIG" in sites["ligands_detected"]
    assert "ASP2:A" in sites["binding_site_residues"]
    assert "TRP3:A" not in sites["binding_site_residues"]

    nearby = srv.call_tool("peppilot_pdb_binding_site", {"action": "find_nearby_residues", "pdb_content": SAMPLE_COMPLEX_PDB, "chain_id": "A", "center_residue_id": 1, "radius_angstrom": 4.5})
    assert "ASP2:A" in nearby["nearby_residues"]

    fasta = srv.call_tool("peppilot_pdb_binding_site", {"action": "extract_fasta", "fasta_content": ">pep1\nGMA RMK\nVM\n"})
    assert fasta["sequence"] == "GMARMKVM" and fasta["length"] == 8


def test_peptidomimetic_cheminformatics_and_pli_via_mcp(tmp_path: Path):
    srv = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=tmp_path / "ws")

    # 1. TBMB crosslinker building block properties
    tbmb_smiles = "BrCc1cc(CBr)cc(CBr)c1"
    props = srv.call_tool("peppilot_small_molecule_chem", {"action": "properties", "smiles": tbmb_smiles})
    assert props["status"] == "ok" and props["AromaticRings"] == 1 and props["Macrocycle_bRo5"] is True

    # 2. Similarity & SMARTS substructure search
    sim = srv.call_tool(
        "peppilot_small_molecule_chem",
        {"action": "similarity", "query_smiles": tbmb_smiles, "candidate_smiles": [tbmb_smiles, "CCO"], "threshold": 0.5},
    )
    assert sim["hit_count"] == 1 and sim["hits"][0]["tanimoto"] == 1.0

    sub = srv.call_tool(
        "peppilot_small_molecule_chem",
        {"action": "substructure", "smiles_list": [tbmb_smiles, "CCO"], "smarts_pattern": "c1ccccc1"},
    )
    assert sub["matched_count"] == 1

    # 3. 3D conformer generation & ADMET/PAINS filtering
    conf = srv.call_tool("peppilot_small_molecule_chem", {"action": "conformer_3d", "smiles": "CC(=O)N[C@@H](C)C(=O)N"})
    assert conf["status"] == "ok" and "V2000" in conf["coordinates_3d"]

    admet = srv.call_tool("peppilot_small_molecule_chem", {"action": "admet_screen", "smiles_list": ["CC(=O)N[C@@H](C)C(=O)N", "INVALID_SMI"], "filters": "ro5,pains"})
    assert admet["passed"] == 1 and admet["failed"] == 1

    # 4. Protein-ligand contact analysis
    pli = srv.call_tool("peppilot_small_molecule_chem", {"action": "interactions", "pdb_content": SAMPLE_COMPLEX_PDB, "cutoff_angstrom": 4.0})
    assert pli["status"] == "ok" and pli["total_contacts"] >= 1
    assert any("ASP2:A:OD1" in c["protein_residue"] and c["interaction_type"] == "H-bond/polar" for c in pli["contacts"])


def test_folding_and_developability_honest_unconfigured_guard(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("PEPPILOT_COLABFOLD_BIN", raising=False)
    monkeypatch.delenv("PEPPILOT_COLABFOLD_DATA", raising=False)
    monkeypatch.delenv("PEPPILOT_NETSOLP_API_BASE", raising=False)
    monkeypatch.delenv("PEPPILOT_DRYLABS_API_BASE", raising=False)

    srv = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=tmp_path / "ws")

    # Never fakes AlphaFold2 or NetSolP when unconfigured!
    af_out = srv.call_tool("peppilot_protein_fold_energy", {"action": "alphafold2", "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"})
    assert af_out["status"] == "unavailable"

    with pytest.raises(ValueError, match="PEPPILOT_NETSOLP_API_BASE"):
        srv.call_tool("peppilot_protein_properties", {"action": "netsolp", "sequence": "MKTAYIAKQRQISFVK"})

    # Verify all 4 new skills are mounted and executable via `peppilot_run_skill`
    for sid in ("protein-folding-and-energy", "protein-developability-predictors", "pdb-binding-site-analyzer", "peptidomimetic-cheminformatics"):
        res = srv.call_tool("peppilot_run_skill", {"skill_id": sid, "cli_args": ["--describe"]})
        assert res["ok"] is True and res["result"]["skill"] == sid

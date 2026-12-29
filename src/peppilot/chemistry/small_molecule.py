"""Small-Molecule, Linker, Warhead & Peptidomimetic Cheminformatics Suite (`peppilot.chemistry.small_molecule`).

Bridges the small-molecule side of peptide drug discovery (linkers, non-natural monomer warheads,
peptidomimetics, macrocycle SMILES screening, and protein-ligand contact profiling):
- `compute_molecular_properties`: RDKit MW, cLogP, HBD, HBA, TPSA, RotBonds, QED, Lipinski Ro5, Veber & macrocycle bRo5
- `compute_molecular_similarity`: Morgan / MACCS Tanimoto similarity (pairwise or batch threshold screening)
- `search_substructure`: SMARTS pharmacophore / warhead / PAINS-motif substructure matching
- `generate_3d_conformation`: RDKit ETKDGv3 + MMFF94s 3D conformer generation returning valid SDF/PDB
- `predict_admet_properties`: Batch Ro5 / Veber / bRo5 / PAINS filtering for peptidomimetic & linker libraries
- `analyze_protein_ligand_interactions`: Heavy-atom geometric contact profiling (H-bond, polar, salt-bridge, hydrophobic)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def _require_rdkit():
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, Descriptors, FilterCatalog, MACCSkeys, QED, rdMolDescriptors

    return Chem, DataStructs, AllChem, Descriptors, FilterCatalog, MACCSkeys, QED, rdMolDescriptors


def compute_molecular_properties(smiles: str) -> dict[str, Any]:
    """Compute physicochemical, Lipinski Ro5, Veber, QED, and macrocycle bRo5 descriptors via RDKit."""
    Chem, _, _, Descriptors, _, _, QED, rdMolDescriptors = _require_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")

    mw = round(float(Descriptors.MolWt(mol)), 2)
    logp = round(float(Descriptors.MolLogP(mol)), 2)
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    tpsa = round(float(Descriptors.TPSA(mol)), 1)
    rot_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    rings = int(rdMolDescriptors.CalcNumRings(mol))
    arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    qed = round(float(QED.qed(mol)), 4)

    ro5 = mw <= 500.0 and logp <= 5.0 and hbd <= 5 and hba <= 10
    veber = rot_bonds <= 10 and tpsa <= 140.0
    bro5 = mw <= 1000.0 and (-2.0 <= logp <= 10.0) and hbd <= 6 and hba <= 15 and tpsa <= 250.0 and rot_bonds <= 20
    return {
        "status": "ok",
        "smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
        "MW": mw,
        "LogP": logp,
        "HBD": hbd,
        "HBA": hba,
        "TPSA": tpsa,
        "RotatableBonds": rot_bonds,
        "Rings": rings,
        "AromaticRings": arom_rings,
        "QED": qed,
        "Lipinski_RO5": ro5,
        "Veber_Rule": veber,
        "Macrocycle_bRo5": bro5,
    }


def compute_molecular_similarity(
    query_smiles: str,
    candidate_smiles: str | list[str],
    *,
    fingerprint: str = "morgan",
    threshold: float = 0.0,
) -> dict[str, Any]:
    """Compute Morgan or MACCS Tanimoto similarity against one or a batch of candidate SMILES."""
    Chem, DataStructs, AllChem, _, _, MACCSkeys, _, _ = _require_rdkit()
    q_mol = Chem.MolFromSmiles(query_smiles)
    if q_mol is None:
        raise ValueError(f"Invalid query SMILES: {query_smiles!r}")

    def _fp(mol):
        if fingerprint.lower() == "maccs":
            return MACCSkeys.GenMACCSKeys(mol)
        return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)

    q_fp = _fp(q_mol)
    targets = [candidate_smiles] if isinstance(candidate_smiles, str) else list(candidate_smiles)
    hits: list[dict[str, Any]] = []
    for smi in targets:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        sim = round(float(DataStructs.TanimotoSimilarity(q_fp, _fp(mol))), 4)
        if sim >= float(threshold):
            hits.append({"smiles": smi, "tanimoto": sim})
    hits.sort(key=lambda x: x["tanimoto"], reverse=True)
    return {
        "status": "ok",
        "fingerprint": fingerprint.lower(),
        "query_smiles": query_smiles,
        "threshold": float(threshold),
        "hit_count": len(hits),
        "hits": hits,
    }


def search_substructure(smiles_list: str | list[str], smarts_pattern: str) -> dict[str, Any]:
    """Match a SMARTS pharmacophore, warhead, or crosslinker motif across one or more SMILES."""
    Chem, _, _, _, _, _, _, _ = _require_rdkit()
    pattern = Chem.MolFromSmarts(smarts_pattern)
    if pattern is None:
        raise ValueError(f"Invalid SMARTS pattern: {smarts_pattern!r}")
    items = [smiles_list] if isinstance(smiles_list, str) else list(smiles_list)
    matched: list[dict[str, Any]] = []
    for smi in items:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        sub = mol.GetSubstructMatches(pattern)
        if sub:
            matched.append({"smiles": smi, "match_count": len(sub), "first_atom_indices": list(sub[0])})
    return {
        "status": "ok",
        "smarts_pattern": smarts_pattern,
        "total_queried": len(items),
        "matched_count": len(matched),
        "matches": matched,
    }


def generate_3d_conformation(
    smiles: str,
    *,
    output_format: str = "sdf",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate an ETKDGv3 + MMFF94s minimized 3D conformer from SMILES (supports macrocycles via useMacrocycleTorsions)."""
    Chem, _, AllChem, _, _, _, _, _ = _require_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useMacrocycleTorsions = True
    params.useRandomCoords = True
    cid = AllChem.EmbedMolecule(mol_h, params)
    if cid < 0:
        raise ValueError("RDKit ETKDGv3 3D embedding failed.")
    try:
        AllChem.MMFFOptimizeMolecule(mol_h, mmffVariant="MMFF94s", maxIters=350)
    except Exception:
        AllChem.UFFOptimizeMolecule(mol_h, maxIters=350)

    fmt = output_format.lower()
    block = Chem.MolToPDBBlock(mol_h) if fmt == "pdb" else Chem.MolToMolBlock(mol_h)
    return {
        "status": "ok",
        "smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
        "format": fmt,
        "atom_count_with_h": mol_h.GetNumAtoms(),
        "coordinates_3d": block,
    }


def predict_admet_properties(
    smiles_list: list[str],
    *,
    filters: list[str] | str = "bro5,pains",
) -> dict[str, Any]:
    """Screen a library of small molecules, linkers, or macrocyclic peptidomimetics by Ro5/Veber/bRo5 and RDKit PAINS."""
    Chem, _, _, Descriptors, FilterCatalog, _, QED, rdMolDescriptors = _require_rdkit()
    filter_set = (
        {f.strip().lower() for f in filters.split(",") if f.strip()}
        if isinstance(filters, str)
        else {str(f).strip().lower() for f in filters}
    )
    fc_params = FilterCatalog.FilterCatalogParams()
    fc_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_catalog = FilterCatalog.FilterCatalog(fc_params)

    results: list[dict[str, Any]] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            results.append({"smiles": smi, "valid": False, "passes": False, "reason": "invalid_smiles"})
            continue
        mw = float(Descriptors.MolWt(mol))
        logp = float(Descriptors.MolLogP(mol))
        hbd = int(rdMolDescriptors.CalcNumHBD(mol))
        hba = int(rdMolDescriptors.CalcNumHBA(mol))
        tpsa = float(Descriptors.TPSA(mol))
        rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        pains_hit = pains_catalog.HasMatch(mol)

        ro5 = mw <= 500.0 and logp <= 5.0 and hbd <= 5 and hba <= 10
        veber = rot <= 10 and tpsa <= 140.0
        bro5 = mw <= 1000.0 and (-2.0 <= logp <= 10.0) and hbd <= 6 and hba <= 15 and tpsa <= 250.0 and rot <= 20

        passes = True
        reasons: list[str] = []
        if "ro5" in filter_set and not ro5:
            passes = False
            reasons.append("failed_lipinski_ro5")
        if "veber" in filter_set and not veber:
            passes = False
            reasons.append("failed_veber")
        if "bro5" in filter_set and not bro5:
            passes = False
            reasons.append("failed_macrocycle_bro5")
        if "pains" in filter_set and pains_hit:
            passes = False
            reasons.append("pains_alert")

        results.append(
            {
                "smiles": smi,
                "valid": True,
                "passes": passes,
                "reasons": reasons,
                "MW": round(mw, 1),
                "LogP": round(logp, 2),
                "HBD": hbd,
                "HBA": hba,
                "TPSA": round(tpsa, 1),
                "RotBonds": rot,
                "QED": round(float(QED.qed(mol)), 3),
                "PAINS_alert": bool(pains_hit),
            }
        )
    passed = [r for r in results if r["passes"]]
    return {
        "status": "ok",
        "filters": sorted(filter_set),
        "total": len(smiles_list),
        "passed": len(passed),
        "failed": len(smiles_list) - len(passed),
        "results": results,
    }


def analyze_protein_ligand_interactions(
    pdb_content: str,
    *,
    ligand_resname: str | None = None,
    cutoff_angstrom: float = 4.0,
) -> dict[str, Any]:
    """Profile non-covalent heavy-atom contacts (H-bonds, polar, hydrophobic) between a protein and bound ligand/peptide."""
    text = Path(pdb_content).read_text(encoding="utf-8", errors="ignore") if len(pdb_content) < 512 and Path(pdb_content).is_file() else pdb_content
    ligand_atoms: list[tuple[float, float, float, str, str]] = []
    protein_atoms: list[tuple[float, float, float, str, int, str, str]] = []

    for line in text.splitlines():
        if line.startswith("HETATM"):
            rname = line[17:20].strip().upper()
            if rname in {"HOH", "WAT", "DOD"}:
                continue
            if ligand_resname and rname != ligand_resname.upper():
                continue
            try:
                ligand_atoms.append(
                    (float(line[30:38]), float(line[38:46]), float(line[46:54]), line[12:16].strip(), rname)
                )
            except ValueError:
                continue
        elif line.startswith("ATOM  "):
            try:
                protein_atoms.append(
                    (
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                        line[17:20].strip().upper(),
                        int(line[22:26]),
                        line[21].strip() or "_",
                        line[12:16].strip(),
                    )
                )
            except ValueError:
                continue

    if not ligand_atoms:
        return {"status": "no_ligand_atoms", "total_contacts": 0, "contacts": []}

    cut = float(cutoff_angstrom)
    contacts: list[dict[str, Any]] = []
    for lx, ly, lz, latom, lres in ligand_atoms:
        for px, py, pz, pres, pnum, ch, patom in protein_atoms:
            dist = math.sqrt((px - lx) ** 2 + (py - ly) ** 2 + (pz - lz) ** 2)
            if dist <= cut:
                is_polar_l = latom[:1] in {"N", "O", "S"}
                is_polar_p = patom[:1] in {"N", "O", "S"}
                if is_polar_l and is_polar_p and dist <= 3.5:
                    ctype = "H-bond/polar"
                elif is_polar_l or is_polar_p:
                    ctype = "polar"
                else:
                    ctype = "hydrophobic"
                contacts.append(
                    {
                        "ligand_atom": f"{lres}:{latom}",
                        "protein_residue": f"{pres}{pnum}:{ch}:{patom}",
                        "distance_A": round(dist, 2),
                        "interaction_type": ctype,
                    }
                )
    contacts.sort(key=lambda c: c["distance_A"])
    return {
        "status": "ok",
        "cutoff_angstrom": cut,
        "total_contacts": len(contacts),
        "contacts": contacts[:30],
    }

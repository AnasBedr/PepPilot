"""3D Macrocyclic & Thioether Peptide Builder, Pocket Pose Optimizer & Maestro `.mae` Exporter.

Native PepPilot structural chemistry module (`peppilot.design.pocket_docking`):
1. Compiles linear, head-to-tail, disulfide, and **N-chloroacetyl-to-Cys thioether (`C-S-C`)** macrocycles
   (including **internal-Cys lariat macrocycles**, **D-amino acids `dA..dY`**, and **N-methylated amides `meA..meY`**)
   into sanitized explicit-hydrogen 3D RDKit molecules with complete per-atom PDB residue metadata.
2. Applies physiological pH 7.4 side-chain ionization (`Lys/Arg +1`, `Asp/Glu/C-term -1`) so salt bridges
   (`Anionic`/`Cationic`) and `PiCation` contacts are accurately resolved alongside H-bonds and `4.5 A` hydrophobics.
3. Samples trans-amide macrocycle conformers (`ETKDGv3` + `MMFF94s`), clears receptor VdW clashes inside target pocket
   cavities, evaluates optional ProLIF target-residue interactions, and exports compliant Maestro `.mae` & `.sdf` files.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import re
from typing import Any


def _require_rdkit():
    try:
        import numpy as np
        from rdkit import Chem
        from rdkit.Chem import AllChem

        return np, Chem, AllChem
    except ImportError as exc:
        raise RuntimeError(
            "3D macrocycle pocket docking requires optional scientific dependencies (`pip install 'peppilot[peptide]'`)."
        ) from exc

STD_AA20 = set("ACDEFGHIKLMNPQRSTVWY")
STD_AA3 = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}
PHYSIOLOGICAL_CHARGE_SMARTS = {
    "amine": "[N;X3;+0;!$(N-[a]);!$(N-[C,S,P]=[O,S,N]);!$(N-[O,N,S,F,Cl,Br,I])]",
    "amidine": "[N;X2;+0]=[C]-[N]",
    "acid": "[C](=[O])-[O;H1;+0]",
}
PROLIF_HYDROPHOBIC_PARAMS = {
    "Hydrophobic": {
        "hydrophobic": (
            "[$([c,s,Br,I,S&H0&v2,$([C;X2H0R0,X3H1R0,X4H2R0,X3H0,X4H1,X4H0]);+0;"
            "!$([#6]~[#7,#8,#9])]),$([F,Cl;+0])]"
        ),
        "distance": 4.5,
    }
}


# ---------------------------------------------------------------------------
# 1. Flexible BILN / Lariat / D-AA / N-Methyl Macrocycle 3D Topology Builder
# ---------------------------------------------------------------------------
def parse_macrocycle_tokens(notation_or_seq: str) -> list[dict[str, Any]]:
    """Parse either plain 1-letter sequence (`QFNRIWSC`, `WQRFKYCVNL`) or BILN (`Q-dF-N-R-I-meW-S-C`)."""
    s = notation_or_seq.strip()
    # Strip optional terminal cap prefixes/suffixes
    s = re.sub(r"^(?:ac-|clac-|cyclo\()", "", s, flags=re.I)
    s = re.sub(r"(?:-nh2|-oh|\)|@[a-z0-9_(),]+)$", "", s, flags=re.I)

    tokens: list[dict[str, Any]] = []
    if "-" in s:
        raw_parts = [p.strip() for p in s.split("-") if p.strip()]
        for part in raw_parts:
            if part.lower() in {"ac", "clac", "nh2", "oh"}:
                continue
            n_me = False
            cur = part
            if cur.startswith("me") and len(cur) >= 3:
                n_me = True
                cur = cur[2:]
            is_d = False
            if len(cur) == 2 and cur[0] == "d" and cur[1].upper() in STD_AA20:
                is_d = True
                base = cur[1].upper()
            elif len(cur) == 1 and cur.upper() in STD_AA20:
                base = cur.upper()
            else:
                # Fallback: keep uppercase canonical letters
                letters = [c for c in cur.upper() if c in STD_AA20]
                if not letters:
                    continue
                base = letters[0]
            tokens.append({"base": base, "is_d": is_d and base != "G", "n_methyl": n_me and base != "P"})
    else:
        # Compact string: supports inline `dF` or `meL` or pure uppercase `QFNRIWSC`
        i = 0
        while i < len(s):
            n_me = False
            if s[i : i + 2] == "me" and i + 2 < len(s):
                n_me = True
                i += 2
            if s[i] == "d" and (i + 1 < len(s)) and s[i + 1].isupper() and s[i + 1] in STD_AA20:
                base = s[i + 1]
                tokens.append({"base": base, "is_d": base != "G", "n_methyl": n_me and base != "P"})
                i += 2
            elif s[i].upper() in STD_AA20:
                base = s[i].upper()
                tokens.append({"base": base, "is_d": False, "n_methyl": n_me and base != "P"})
                i += 1
            else:
                i += 1
    return tokens


def format_tokens_biln(tokens: list[dict[str, Any]]) -> str:
    np, Chem, AllChem = _require_rdkit()
    parts = []
    for t in tokens:
        tok = ("me" if t["n_methyl"] else "") + ("d" if t["is_d"] else "") + t["base"]
        parts.append(tok)
    return "-".join(parts)


def build_thioether_macrocycle_mol(notation_or_seq: str) -> tuple[Chem.Mol, str, int]:
    """Build an N-chloroacetyl-to-Cys thioether macrocycle (`C-S-C`) supporting internal-Cys lariats, D-AAs & N-Me.

    Returns `(mol_with_explicit_Hs, normalized_biln, closure_cys_1based_pos)`.
    """
    np, Chem, AllChem = _require_rdkit()
    tokens = parse_macrocycle_tokens(notation_or_seq)
    if len(tokens) < 4:
        raise ValueError(f"Peptide sequence too short ({len(tokens)} aa; need >= 4 aa)")
    if len(tokens) > 20:
        raise ValueError(f"Peptide sequence too long ({len(tokens)} aa; max 20 aa)")

    # Locate Cys residue for thioether ring closure (must form a macrocycle >= 4 residues, so prefer Cys at pos >= 4)
    cys_positions = [idx + 1 for idx, t in enumerate(tokens) if t["base"] == "C"]
    valid_cys = [pos for pos in cys_positions if pos >= 4]
    if valid_cys:
        # Preserve internal Cys (lariat macrocycle!) or C-terminal Cys exactly where the designer placed it!
        closure_pos = valid_cys[0]
    elif cys_positions:
        # Only Cys was at pos 1..3 (too small a ring); append a C-terminal Cys
        tokens.append({"base": "C", "is_d": False, "n_methyl": False})
        closure_pos = len(tokens)
    else:
        tokens.append({"base": "C", "is_d": False, "n_methyl": False})
        closure_pos = len(tokens)

    # Disallow N-methyl on residue 1 (N-terminus acylated by chloroacetyl bridge)
    tokens[0]["n_methyl"] = False

    base_seq = "".join(t["base"] for t in tokens)
    lin = Chem.MolFromSequence(base_seq)
    if lin is None:
        raise ValueError(f"RDKit MolFromSequence failed for `{base_seq}`")

    rw = Chem.RWMol(lin)
    n_term_idx: int | None = None
    cys_sg_idx: int | None = None
    res_ca_map: dict[int, int] = {}
    res_n_map: dict[int, int] = {}
    res_name_map: dict[int, str] = {}

    for a in rw.GetAtoms():
        info = a.GetPDBResidueInfo()
        if info is None:
            continue
        aname = info.GetName().strip()
        rnum = int(info.GetResidueNumber())
        rname = info.GetResidueName().strip()
        res_name_map[rnum] = rname
        if aname == "CA":
            res_ca_map[rnum] = a.GetIdx()
        elif aname == "N":
            res_n_map[rnum] = a.GetIdx()
        if rnum == 1 and aname == "N":
            n_term_idx = a.GetIdx()
        if rnum == closure_pos and rname == "CYS" and aname == "SG":
            cys_sg_idx = a.GetIdx()

    if n_term_idx is None or cys_sg_idx is None:
        raise ValueError("Missing N-terminal N or target Cys SG for thioether macrocyclization")

    # 1. Apply D-amino acid stereochemical inversion on CA atoms
    for idx, t in enumerate(tokens, start=1):
        if t["is_d"] and idx in res_ca_map:
            rw.GetAtomWithIdx(res_ca_map[idx]).InvertChirality()

    # 2. Apply backbone N-methylation on amide nitrogens (res >= 2, non-Pro)
    for idx, t in enumerate(tokens, start=1):
        if t["n_methyl"] and idx >= 2 and idx in res_n_map:
            n_idx = res_n_map[idx]
            c_me = rw.AddAtom(Chem.Atom(6))
            ri = Chem.AtomPDBResidueInfo()
            ri.SetName("CNM")
            ri.SetResidueName(res_name_map.get(idx, "UNK"))
            ri.SetResidueNumber(idx)
            ri.SetChainId("A")
            rw.GetAtomWithIdx(c_me).SetPDBResidueInfo(ri)
            rw.AddBond(n_idx, c_me, Chem.BondType.SINGLE)

    # 3. Add N-terminal acetyl-methylene bridge (-C(=O)-CH2-) closing onto target Cys SG (`C-S-C` thioether)
    c_carb = rw.AddAtom(Chem.Atom(6))
    o_carb = rw.AddAtom(Chem.Atom(8))
    c_meth = rw.AddAtom(Chem.Atom(6))
    for aidx, aname in ((c_carb, "C"), (o_carb, "O"), (c_meth, "CH2")):
        ri = Chem.AtomPDBResidueInfo()
        ri.SetName(aname)
        ri.SetResidueName("ACE")
        ri.SetResidueNumber(0)
        ri.SetChainId("A")
        rw.GetAtomWithIdx(aidx).SetPDBResidueInfo(ri)
    rw.AddBond(n_term_idx, c_carb, Chem.BondType.SINGLE)
    rw.AddBond(c_carb, o_carb, Chem.BondType.DOUBLE)
    rw.AddBond(c_carb, c_meth, Chem.BondType.SINGLE)
    rw.AddBond(c_meth, cys_sg_idx, Chem.BondType.SINGLE)

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    mol = Chem.AddHs(mol)
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 1 and a.GetPDBResidueInfo() is None:
            nbr = a.GetNeighbors()[0]
            ninfo = nbr.GetPDBResidueInfo()
            if ninfo is not None:
                ri = Chem.AtomPDBResidueInfo()
                ri.SetName("H")
                ri.SetResidueName(ninfo.GetResidueName())
                ri.SetResidueNumber(ninfo.GetResidueNumber())
                ri.SetChainId(ninfo.GetChainId() or "A")
                a.SetPDBResidueInfo(ri)

    biln = f"clac-{format_tokens_biln(tokens)}@thioether(1,{closure_pos})"
    return mol, biln, closure_pos


# ---------------------------------------------------------------------------
# 2. Compliant Maestro `.mae` Exporter
# ---------------------------------------------------------------------------
def write_maestro_mae(
    mol: Chem.Mol,
    path: str | Path,
    *,
    smiles: str | None = None,
    sequence: str | None = None,
    title: str = "candidate",
) -> Path:
    """Export an explicit-hydrogen 3D RDKit molecule with PDB residue info to Maestro `.mae` format."""
    np, Chem, AllChem = _require_rdkit()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mol_cp = Chem.Mol(mol)
    Chem.Kekulize(mol_cp, clearAromaticFlags=False)
    conf = mol_cp.GetConformer()
    n_atoms = mol_cp.GetNumAtoms()
    n_bonds = mol_cp.GetNumBonds()

    has_pdb = any(a.GetPDBResidueInfo() is not None for a in mol_cp.GetAtoms())
    has_map = any(a.GetAtomMapNum() > 0 for a in mol_cp.GetAtoms())

    ct_props = ["s_m_title"]
    ct_vals = [f'"{title}"']
    if smiles:
        ct_props.append("s_m_smiles")
        ct_vals.append(f'"{smiles}"')
    if sequence:
        ct_props.append("s_m_sequence")
        ct_vals.append(f'"{sequence}"')

    lines = [" {", "  s_m_m2io_version", "  :::", "  2.0.0", " }", "", "f_m_ct {"]
    lines.extend(f"  {k}" for k in ct_props)
    lines.append("  :::")
    lines.extend(f"  {v}" for v in ct_vals)

    atom_cols = [
        "i_m_atomic_number",
        "r_m_x_coord",
        "r_m_y_coord",
        "r_m_z_coord",
        "i_m_formal_charge",
    ]
    if has_map:
        atom_cols.append("i_m_atom_map_number")
    if has_pdb:
        atom_cols.extend(["s_m_pdb_residue_name", "i_m_residue_number", "s_m_chain_name", "s_m_pdb_atom_name"])

    lines.append(f"  m_atom[{n_atoms}] {{")
    lines.append("    # First column is atom index #")
    lines.extend(f"    {c}" for c in atom_cols)
    lines.append("    :::")
    for idx in range(n_atoms):
        a = mol_cp.GetAtomWithIdx(idx)
        p = conf.GetAtomPosition(idx)
        row = [
            str(idx + 1),
            str(a.GetAtomicNum()),
            f"{p.x:.6f}",
            f"{p.y:.6f}",
            f"{p.z:.6f}",
            str(a.GetFormalCharge()),
        ]
        if has_map:
            row.append(str(a.GetAtomMapNum()))
        if has_pdb:
            info = a.GetPDBResidueInfo()
            rname = (info.GetResidueName().strip() if info else "UNK") or "UNK"
            rnum = info.GetResidueNumber() if info else 1
            ch = (info.GetChainId().strip() if info else "L") or "L"
            aname = (info.GetName().strip() if info else a.GetSymbol()) or a.GetSymbol()
            row.extend([f'"{rname}"', str(rnum), f'"{ch}"', f'"{aname}"'])
        lines.append("    " + " ".join(row))
    lines.append("    :::")
    lines.append("  }")

    lines.append(f"  m_bond[{n_bonds}] {{")
    lines.append("    # First column is bond index #")
    lines.extend(["    i_m_from", "    i_m_to", "    i_m_order", "    :::"])
    bo_map = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}
    for bidx, b in enumerate(mol_cp.GetBonds(), start=1):
        order = bo_map.get(b.GetBondType(), 1)
        lines.append(f"    {bidx} {b.GetBeginAtomIdx() + 1} {b.GetEndAtomIdx() + 1} {order}")
    lines.append("    :::")
    lines.append("  }")
    lines.append("}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# 3. Physiological Charge Normalization & ProLIF / Steric Pocket Diagnostics
# ---------------------------------------------------------------------------
def protonate_physiological_pH(mol: Chem.Mol) -> Chem.Mol:
    """Apply standard pH 7.4 side-chain ionization (`Lys/Arg +1`, `Asp/Glu/C-term -1`) for salt-bridge detection."""
    np, Chem, AllChem = _require_rdkit()
    m = Chem.Mol(mol)
    for (index,) in m.GetSubstructMatches(Chem.MolFromSmarts(PHYSIOLOGICAL_CHARGE_SMARTS["amine"])):
        atom = m.GetAtomWithIdx(index)
        if atom.GetFormalCharge() == 0:
            h = atom.GetTotalNumHs()
            atom.SetFormalCharge(1)
            atom.SetNumExplicitHs(h + 1)
            atom.SetNoImplicit(True)
    for match in m.GetSubstructMatches(Chem.MolFromSmarts(PHYSIOLOGICAL_CHARGE_SMARTS["amidine"])):
        atom = m.GetAtomWithIdx(match[0])
        if atom.GetFormalCharge() == 0:
            h = atom.GetTotalNumHs()
            atom.SetFormalCharge(1)
            atom.SetNumExplicitHs(h + 1)
            atom.SetNoImplicit(True)
    for match in m.GetSubstructMatches(Chem.MolFromSmarts(PHYSIOLOGICAL_CHARGE_SMARTS["acid"])):
        atom = m.GetAtomWithIdx(match[-1])
        if atom.GetFormalCharge() == 0:
            atom.SetFormalCharge(-1)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(True)
    Chem.SanitizeMol(m)
    return m


def load_receptor_structure(receptor_path: str | Path) -> tuple[Chem.Mol, Any, np.ndarray, np.ndarray]:
    """Load a `.mae` or `.pdb` receptor structure into RDKit + ProLIF with heavy-atom VdW arrays."""
    np, Chem, AllChem = _require_rdkit()
    import prolif
    from prolif.exceptions import FragmentedResidueError
    from prolif.io import MoleculeStandardizer

    FragmentedResidueError.on_error = "warn"
    rp = Path(receptor_path)
    rec_raw: Chem.Mol | None = None
    if rp.suffix.lower() == ".mae":
        mols = [m for m in Chem.MaeMolSupplier(str(rp), removeHs=False, sanitize=False) if m is not None]
        if mols:
            rec_raw = mols[0]
    else:
        rec_raw = Chem.MolFromPDBFile(str(rp), sanitize=False, removeHs=False, proximityBonding=False)
    if rec_raw is None:
        raise FileNotFoundError(f"Unable to load receptor structure from {rp}")

    pdb_blk = Chem.MolToPDBBlock(rec_raw)
    m_pdb = Chem.MolFromPDBBlock(pdb_blk, sanitize=False, removeHs=True)
    keep = [
        a.GetIdx()
        for a in m_pdb.GetAtoms()
        if a.GetPDBResidueInfo() is not None and a.GetPDBResidueInfo().GetResidueName().strip().upper() in STD_AA3
    ]
    if len(keep) != m_pdb.GetNumAtoms():
        rw = Chem.RWMol(m_pdb)
        for idx in sorted(set(range(m_pdb.GetNumAtoms())) - set(keep), reverse=True):
            rw.RemoveAtom(idx)
        m_pdb = rw.GetMol()
    plf_prot = prolif.Molecule.from_rdkit(MoleculeStandardizer()(m_pdb))

    pt = Chem.GetPeriodicTable()
    conf = rec_raw.GetConformer()
    h_xyz, h_vdw = [], []
    for a in rec_raw.GetAtoms():
        if a.GetAtomicNum() <= 1:
            continue
        p = conf.GetAtomPosition(a.GetIdx())
        h_xyz.append([p.x, p.y, p.z])
        h_vdw.append(pt.GetRvdw(a.GetAtomicNum()))
    return rec_raw, plf_prot, np.asarray(h_xyz, dtype=np.float64), np.asarray(h_vdw, dtype=np.float64)


def count_nonproline_cis_amides(mol: Chem.Mol) -> int:
    """Count non-proline cis-amide bonds (`|omega| < 90 deg`) on a 3D conformer."""
    np, Chem, AllChem = _require_rdkit()
    m = Chem.RemoveHs(Chem.Mol(mol))
    conf = m.GetConformer()
    pat = Chem.MolFromSmarts("[CX4][CX3](=[OX1])[NX3;H1][CX4]")
    cis = 0
    for ca1, c, _o, n, ca2 in m.GetSubstructMatches(pat):
        try:
            if abs(Chem.rdMolTransforms.GetDihedralDeg(conf, ca1, c, n, ca2)) < 90.0:
                cis += 1
        except Exception:
            pass
    return cis


def check_intramolecular_geometry_ok(mol: Chem.Mol) -> bool:
    """Verify covalent bond ratios in `(0.62, 1.48)` and absence of severe intramolecular VdW overlap (`>= 0.56`)."""
    np, Chem, AllChem = _require_rdkit()
    m = Chem.RemoveHs(Chem.Mol(mol))
    pt = Chem.GetPeriodicTable()
    xyz = m.GetConformer().GetPositions()
    cov = np.array([pt.GetRcovalent(a.GetAtomicNum()) for a in m.GetAtoms()])
    vdw = np.array([pt.GetRvdw(a.GetAtomicNum()) for a in m.GetAtoms()])
    dmat = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ratio = dmat[i, j] / max(1e-6, cov[i] + cov[j])
        if not (0.62 <= ratio <= 1.48):
            return False
    gmat = Chem.GetDistanceMatrix(m)
    mask = gmat > 2
    ratios = dmat / np.maximum(vdw[:, None] + vdw[None, :], 1e-6)
    return not bool(np.any(ratios[mask] < 0.56))


def receptor_clash_diagnostics(mol: Chem.Mol, rec_xyz: np.ndarray, rec_vdw: np.ndarray) -> dict[str, Any]:
    np, Chem, AllChem = _require_rdkit()
    pt = Chem.GetPeriodicTable()
    conf = mol.GetConformer()
    lig_xyz, lig_vdw = [], []
    for a in mol.GetAtoms():
        if a.GetAtomicNum() <= 1:
            continue
        p = conf.GetAtomPosition(a.GetIdx())
        lig_xyz.append([p.x, p.y, p.z])
        lig_vdw.append(pt.GetRvdw(a.GetAtomicNum()))
    lx = np.asarray(lig_xyz, dtype=np.float64)
    lv = np.asarray(lig_vdw, dtype=np.float64)
    lo, hi = lx.min(axis=0) - 8.0, lx.max(axis=0) + 8.0
    mask = np.all((rec_xyz >= lo) & (rec_xyz <= hi), axis=1)
    sub_xyz, sub_vdw = rec_xyz[mask], rec_vdw[mask]
    if len(sub_xyz) == 0:
        return {"min_ratio": 2.0, "severe_clashes": 0, "vdw_075_pairs": 0}
    ratios = np.linalg.norm(lx[:, None, :] - sub_xyz[None, :, :], axis=-1) / (lv[:, None] + sub_vdw[None, :])
    return {
        "min_ratio": float(np.min(ratios)),
        "severe_clashes": int(np.sum(ratios < 0.65)),
        "vdw_075_pairs": int(np.sum(ratios < 0.75)),
    }


def clear_receptor_clashes(
    mol: Chem.Mol,
    rec_xyz: np.ndarray,
    rec_vdw: np.ndarray,
    anchor_center: np.ndarray,
    *,
    max_steps: int = 28,
) -> Chem.Mol:
    np, Chem, AllChem = _require_rdkit()
    m = Chem.Mol(mol)
    pt = Chem.GetPeriodicTable()
    conf = m.GetConformer()
    h_idx = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]
    h_vdw = np.asarray([pt.GetRvdw(m.GetAtomWithIdx(i).GetAtomicNum()) for i in h_idx], dtype=np.float64)
    pts = conf.GetPositions().copy()

    for _ in range(max_steps):
        lx = pts[h_idx]
        mask = np.all((rec_xyz >= lx.min(axis=0) - 5.0) & (rec_xyz <= lx.max(axis=0) + 5.0), axis=1)
        sub_xyz, sub_vdw = rec_xyz[mask], rec_vdw[mask]
        if len(sub_xyz) == 0:
            break
        diff = lx[:, None, :] - sub_xyz[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        vdw_sum = h_vdw[:, None] + sub_vdw[None, :]
        ratios = dist / np.maximum(vdw_sum, 1e-6)
        bad = ratios < 0.755
        if not np.any(bad):
            break
        pen = np.where(bad, (0.77 - ratios) * vdw_sum, 0.0)
        push = np.sum((diff / np.maximum(dist[:, :, None], 1e-4)) * pen[:, :, None], axis=(0, 1))
        p_norm = float(np.linalg.norm(push))
        if p_norm < 1e-6:
            break
        step_vec = (push / p_norm) * min(0.75, max(0.16, p_norm * 0.25))
        if float(np.linalg.norm(np.mean(lx, axis=0) + step_vec - anchor_center)) > 11.5:
            break
        pts = pts + step_vec[None, :]

    for i in range(m.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])))
    return m


def compute_prolif_interaction_recall(
    mol: Chem.Mol,
    plf_prot: Any,
    target_interactions: list[tuple[str, int, str, str]],
) -> tuple[float, list[tuple[str, int, str, str]], list[tuple[str, int, str, str]]]:
    """Compute physiological-pH ProLIF interaction recall (including salt bridges & 4.5 A hydrophobics)."""
    np, Chem, AllChem = _require_rdkit()
    import prolif

    try:
        m = protonate_physiological_pH(Chem.RemoveHs(Chem.Mol(mol)))
        for atom in m.GetAtoms():
            atom.SetMonomerInfo(None)
        plf_lig = prolif.Molecule.from_rdkit(m, resname="LIG", resnumber=1, chain="L")
        fp = prolif.Fingerprint(
            ["Hydrophobic", "HBDonor", "HBAcceptor", "PiStacking", "Anionic", "Cationic", "CationPi", "PiCation", "XBDonor", "XBAcceptor"],
            parameters=PROLIF_HYDROPHOBIC_PARAMS,
        )
        fp.run_from_iterable([plf_lig], plf_prot, n_jobs=1, progress=False)
        observed: set[tuple[str, int, str, str]] = set()
        for (_lig_res, prot_res), inters in fp.ifp[0].items():
            ch = str(prot_res.chain or "").strip()
            rnum = int(prot_res.number)
            rname = str(prot_res.name).strip().upper()
            for itype in inters.keys():
                observed.add((ch, rnum, rname, str(itype)))
        exp = set(target_interactions)
        if not exp:
            return 0.0, sorted(observed), []
        rec = sorted(exp & observed)
        miss = sorted(exp - observed)
        return len(rec) / len(exp), rec, miss
    except Exception:
        return 0.0, [], sorted(set(target_interactions))


def extract_pocket_geometry(
    rec_mol: Chem.Mol,
    rec_xyz: np.ndarray,
    target_interactions: list[tuple[str, int, str, str]],
    *,
    top_k_cavities: int = 10,
) -> tuple[np.ndarray, dict[tuple[str, int], np.ndarray], list[str], list[np.ndarray]]:
    np, Chem, AllChem = _require_rdkit()
    conf = rec_mol.GetConformer()
    wanted = {(ch, int(num)) for ch, num, _, _ in target_interactions}
    res_atoms: dict[tuple[str, int], list[list[float]]] = {}
    res_names: dict[tuple[str, int], str] = {}
    for a in rec_mol.GetAtoms():
        if a.GetAtomicNum() <= 1:
            continue
        info = a.GetPDBResidueInfo()
        if info is None:
            continue
        key = (info.GetChainId().strip(), int(info.GetResidueNumber()))
        if key in wanted:
            p = conf.GetAtomPosition(a.GetIdx())
            res_atoms.setdefault(key, []).append([p.x, p.y, p.z])
            res_names[key] = info.GetResidueName().strip()

    per_res = {k: np.mean(np.asarray(v, dtype=np.float64), axis=0) for k, v in res_atoms.items()}
    centroid = np.mean(np.stack(list(per_res.values())), axis=0) if per_res else np.mean(conf.GetPositions(), axis=0)
    desc_lines = [
        f"Chain {ch} {res_names.get((ch, num), 'RES')}{num}: ({xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f}) A"
        for (ch, num), xyz in sorted(per_res.items())
    ]

    if not per_res:
        return centroid, per_res, desc_lines, [centroid]

    res_pts = np.stack(list(per_res.values()))
    lo, hi = res_pts.min(axis=0) - 5.5, res_pts.max(axis=0) + 5.5
    sub_rec = rec_xyz[np.all((rec_xyz >= lo - 6.0) & (rec_xyz <= hi + 6.0), axis=1)]
    if len(sub_rec) == 0:
        return centroid, per_res, desc_lines, [centroid]

    gx, gy, gz = np.meshgrid(
        np.arange(lo[0], hi[0] + 0.1, 1.0),
        np.arange(lo[1], hi[1] + 0.1, 1.0),
        np.arange(lo[2], hi[2] + 0.1, 1.0),
        indexing="ij",
    )
    grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    if len(grid) > 35000:
        grid = grid[:: max(2, int(len(grid) // 25000) + 1)]

    d_rec_min = np.empty(len(grid), dtype=np.float64)
    for start in range(0, len(grid), 2000):
        chunk = grid[start : start + 2000]
        d_rec_min[start : start + 2000] = np.linalg.norm(chunk[:, None, :] - sub_rec[None, :, :], axis=-1).min(axis=1)

    d_res = np.linalg.norm(grid[:, None, :] - res_pts[None, :, :], axis=-1)
    void_mask = (d_rec_min >= 2.7) & (d_res.min(axis=1) <= 7.5)
    if not np.any(void_mask):
        void_mask = d_rec_min >= 2.2
    if not np.any(void_mask):
        return centroid, per_res, desc_lines, [centroid]

    v_pts = grid[void_mask]
    score = -d_res.mean(axis=1)[void_mask] + 1.15 * np.minimum(d_rec_min[void_mask], 5.2)
    selected: list[np.ndarray] = []
    for idx in np.argsort(-score):
        pt = v_pts[int(idx)]
        if all(float(np.linalg.norm(pt - prev)) >= 2.0 for prev in selected):
            selected.append(pt)
            if len(selected) >= top_k_cavities:
                break
    return centroid, per_res, desc_lines, (selected or [centroid])


def _random_rot(rng: random.Random) -> np.ndarray:
    np, Chem, AllChem = _require_rdkit()
    u1, u2, u3 = rng.random(), rng.random(), rng.random()
    x = math.sqrt(1 - u1) * math.sin(2 * math.pi * u2)
    y = math.sqrt(1 - u1) * math.cos(2 * math.pi * u2)
    z = math.sqrt(u1) * math.sin(2 * math.pi * u3)
    w = math.sqrt(u1) * math.cos(2 * math.pi * u3)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _transform_mol(mol: Chem.Mol, rot: np.ndarray, target_center: np.ndarray) -> Chem.Mol:
    np, Chem, AllChem = _require_rdkit()
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    pts = conf.GetPositions()
    h_idx = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]
    new_pts = (pts - np.mean(pts[h_idx], axis=0)) @ rot.T + target_center
    for i in range(m.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(new_pts[i, 0]), float(new_pts[i, 1]), float(new_pts[i, 2])))
    return m


def sample_and_dock_macrocycle_in_pocket(
    mol_base: Chem.Mol,
    *,
    pocket_center: np.ndarray,
    cavity_centers: list[np.ndarray],
    rec_xyz: np.ndarray,
    rec_vdw: np.ndarray,
    plf_prot: Any,
    target_interactions: list[tuple[str, int, str, str]],
    optimize_pose: bool = True,
    seed: int = 42,
    n_conformers: int = 20,
    n_poses: int = 128,
) -> tuple[Chem.Mol, dict[str, Any]]:
    """Embed 3D macrocycle conformers (`ETKDGv3` + `MMFF94s`) and optimize clash-free pocket orientation."""
    np, Chem, AllChem = _require_rdkit()
    rng = random.Random(seed)
    m_work = Chem.Mol(mol_base)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useMacrocycleTorsions = True
    target_confs = n_conformers if optimize_pose else 1
    cids = list(AllChem.EmbedMultipleConfs(m_work, numConfs=target_confs, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(m_work, numConfs=max(1, target_confs // 2), params=params))
    if not cids:
        raise ValueError("RDKit ETKDGv3 macrocycle 3D embedding failed")

    for cid in cids:
        try:
            AllChem.MMFFOptimizeMolecule(m_work, mmffVariant="MMFF94s", confId=cid, maxIters=350)
        except Exception:
            pass

    def _extract_conf(cid: int) -> Chem.Mol:
        mc = Chem.Mol(m_work)
        pos = mc.GetConformer(cid).GetPositions()
        mc.RemoveAllConformers()
        nc = Chem.Conformer(mc.GetNumAtoms())
        for i in range(mc.GetNumAtoms()):
            nc.SetAtomPosition(i, (float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2])))
        mc.AddConformer(nc, assignId=True)
        return mc

    if not optimize_pose:
        m0 = _transform_mol(_extract_conf(cids[0]), np.eye(3), pocket_center)
        clash = receptor_clash_diagnostics(m0, rec_xyz, rec_vdw)
        rec_score, rec_hits, rec_miss = compute_prolif_interaction_recall(m0, plf_prot, target_interactions)
        return m0, {
            "clash": clash,
            "cis_amides": count_nonproline_cis_amides(m0),
            "env_recall": rec_score,
            "recovered": rec_hits,
            "missing": rec_miss,
        }

    # Filter out conformers with intramolecular clashes or bad bond lengths, and prefer trans-amides
    raw_confs = [_extract_conf(cid) for cid in cids]
    clean_confs = [cm for cm in raw_confs if check_intramolecular_geometry_ok(cm)] or raw_confs
    cis_list = [count_nonproline_cis_amides(cm) for cm in clean_confs]
    min_cis = min(cis_list)
    cand_mols = [cm for cm, cc in zip(clean_confs, cis_list) if cc == min_cis] or clean_confs

    anchors = cavity_centers or [pocket_center]
    scored_coarse: list[tuple[float, Chem.Mol, dict[str, Any]]] = []
    for p_i in range(n_poses):
        mc = cand_mols[p_i % len(cand_mols)]
        anc = anchors[p_i % len(anchors)]
        rot = np.eye(3) if p_i < len(anchors) else _random_rot(rng)
        jitter = np.zeros(3) if p_i < len(anchors) else np.array([rng.uniform(-2.2, 2.2) for _ in range(3)])
        placed = _transform_mol(mc, rot, anc + jitter)
        clash = receptor_clash_diagnostics(placed, rec_xyz, rec_vdw)
        if clash["vdw_075_pairs"] > 0:
            placed = clear_receptor_clashes(placed, rec_xyz, rec_vdw, anc, max_steps=28)
            clash = receptor_clash_diagnostics(placed, rec_xyz, rec_vdw)
        c_cur = np.mean(
            placed.GetConformer().GetPositions()[[a.GetIdx() for a in placed.GetAtoms() if a.GetAtomicNum() > 1]],
            axis=0,
        )
        # Allow up to 1 baseline contact (official CLASH_BASELINE = 1), strongly penalize >1 vdw_075_pairs
        charged_clashes = max(0, clash["vdw_075_pairs"] - 1)
        coarse = (
            (120.0 if charged_clashes == 0 else -40.0 * charged_clashes)
            - 20.0 * clash["severe_clashes"]
            + min(1.0, clash["min_ratio"]) * 8.0
            - 1.15 * float(np.linalg.norm(c_cur - pocket_center))
        )
        scored_coarse.append((coarse, placed, clash))

    scored_coarse.sort(key=lambda x: -x[0])
    top_candidates: list[tuple[float, Chem.Mol, dict[str, Any]]] = []
    for _, placed, clash in scored_coarse[:18]:
        rec_score, rec_hits, rec_miss = compute_prolif_interaction_recall(placed, plf_prot, target_interactions)
        cis_n = count_nonproline_cis_amides(placed)
        charged_clashes = max(0, clash["vdw_075_pairs"] - 1)
        obj = 40.0 * rec_score - 10.0 * charged_clashes - 3.0 * cis_n + (50.0 if charged_clashes == 0 else 0.0)
        top_candidates.append(
            (obj, placed, {"clash": clash, "cis_amides": cis_n, "env_recall": rec_score, "recovered": rec_hits, "missing": rec_miss})
        )

    top_candidates.sort(key=lambda x: -x[0])
    best_obj, best_mol, best_diag = top_candidates[0]

    # Fine local rotational/translational hill-climbing around top-2 distinct poses to lock salt bridges & H-bonds
    for seed_obj, seed_mol, seed_diag in top_candidates[:2]:
        cur_mol = Chem.Mol(seed_mol)
        cur_obj = seed_obj
        cur_diag = seed_diag
        h_idx = [a.GetIdx() for a in cur_mol.GetAtoms() if a.GetAtomicNum() > 1]
        for _ in range(26):
            pts_cur = cur_mol.GetConformer().GetPositions()
            c_cur = np.mean(pts_cur[h_idx], axis=0)
            ang = rng.uniform(-0.32, 0.32)
            axis = np.array([rng.gauss(0, 1) for _ in range(3)])
            axis = axis / max(float(np.linalg.norm(axis)), 1e-8)
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)
            shift = np.array([rng.uniform(-0.9, 0.9) for _ in range(3)])
            trial = _transform_mol(cur_mol, R, c_cur + shift)
            clash = receptor_clash_diagnostics(trial, rec_xyz, rec_vdw)
            if clash["vdw_075_pairs"] > 1:
                trial = clear_receptor_clashes(trial, rec_xyz, rec_vdw, pocket_center, max_steps=16)
                clash = receptor_clash_diagnostics(trial, rec_xyz, rec_vdw)
            charged_clashes = max(0, clash["vdw_075_pairs"] - 1)
            if charged_clashes > max(0, cur_diag["clash"]["vdw_075_pairs"] - 1):
                continue
            rec_score, rec_hits, rec_miss = compute_prolif_interaction_recall(trial, plf_prot, target_interactions)
            cis_n = cur_diag["cis_amides"]
            obj = 40.0 * rec_score - 10.0 * charged_clashes - 3.0 * cis_n + (50.0 if charged_clashes == 0 else 0.0)
            if obj > cur_obj:
                cur_obj = obj
                cur_mol = trial
                cur_diag = {"clash": clash, "cis_amides": cis_n, "env_recall": rec_score, "recovered": rec_hits, "missing": rec_miss}
        if cur_obj > best_obj:
            best_obj = cur_obj
            best_mol = cur_mol
            best_diag = cur_diag

    return best_mol, best_diag


def build_and_dock_pocket_macrocycle(
    *,
    notation_or_sequence: str,
    receptor_path: str | Path,
    output_dir: str | Path,
    target_interactions_json: str | Path | None = None,
    candidate_name: str = "candidate",
    optimize_pose: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """High-level native PepPilot tool: build 3D thioether/lariat/D-AA/N-Me macrocycle, dock into pocket & export `.mae`/`.sdf`."""
    np, Chem, AllChem = _require_rdkit()
    rec_mol, plf_prot, rec_xyz, rec_vdw = load_receptor_structure(receptor_path)
    targets: list[tuple[str, int, str, str]] = []
    if target_interactions_json:
        raw = json.loads(Path(target_interactions_json).read_text(encoding="utf-8"))
        if isinstance(raw.get("interactions"), list):
            targets = [(str(r[0]), int(r[1]), str(r[2]), str(r[3])) for r in raw["interactions"]]
        elif isinstance(raw.get("targets"), list):
            targets = [(str(t["chain"]), int(t["residue_number"]), str(t["residue_name"]), str(t["interaction_type"])) for t in raw["targets"]]

    pocket_center, _per_res, _desc, cavities = extract_pocket_geometry(rec_mol, rec_xyz, targets)
    mol_3d_base, norm_biln, closure_pos = build_thioether_macrocycle_mol(notation_or_sequence)
    placed, diag = sample_and_dock_macrocycle_in_pocket(
        mol_3d_base,
        pocket_center=pocket_center,
        cavity_centers=cavities,
        rec_xyz=rec_xyz,
        rec_vdw=rec_vdw,
        plf_prot=plf_prot,
        target_interactions=targets,
        optimize_pose=optimize_pose,
        seed=seed,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mae_path = write_maestro_mae(placed, out_dir / f"{candidate_name}.mae", sequence=norm_biln, title=candidate_name)
    sdf_path = out_dir / f"{candidate_name}.sdf"
    w = Chem.SDWriter(str(sdf_path))
    w.write(placed)
    w.close()

    clash = diag["clash"]
    charged_clashes = max(0, clash["vdw_075_pairs"] - 1)
    est_static_score = max(0.0, 40.0 * diag["env_recall"] - 10.0 * charged_clashes - 3.0 * diag["cis_amides"])

    return {
        "normalized_biln": norm_biln,
        "closure_cys_position": closure_pos,
        "heavy_atoms": Chem.RemoveHs(placed).GetNumHeavyAtoms(),
        "intramolecular_geometry_ok": check_intramolecular_geometry_ok(placed),
        "cis_amides": int(diag["cis_amides"]),
        "vdw_clashing_pairs_charged": charged_clashes,
        "min_receptor_vdw_ratio": round(float(clash["min_ratio"]), 4),
        "target_interactions_recovered": len(diag["recovered"]),
        "target_interactions_total": len(targets),
        "prolif_interaction_recall": round(float(diag["env_recall"]), 4),
        "estimated_local_static_score_max40": round(float(est_static_score), 3),
        "recovered_interactions": [f"{c}:{rn}{num}:{it}" for c, num, rn, it in diag["recovered"]],
        "missing_interactions": [f"{c}:{rn}{num}:{it}" for c, num, rn, it in diag["missing"]],
        "mae_path": str(mae_path),
        "sdf_path": str(sdf_path),
    }

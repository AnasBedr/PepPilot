"""Builder bridging PepPilot docked macrocycles to OpenMM complex XML triples.

Combines a receptor structure (``.mae`` or ``.pdb``) parameterized with AMBER
``ff14SB`` and a non-canonical cyclic/thioether/peptoid peptide (``.sdf``)
parameterized with OpenFF Sage (``openff-2.2.0.offxml`` + NAGL/AM1-BCC charges)
into a solvated periodic (``TIP3P`` + 150 mM NaCl) or vacuum OpenMM XML triple
(``system.xml``, ``topology.pdb``, ``state.xml``) ready for
``openmm_complex_md`` induced-fit relaxation, equilibration, and multi-replica MD.

Zero heavy optional dependencies (``openmm``, ``openmmforcefields``, ``pdbfixer``,
``openff``, ``rdkit``, ``numpy``) are imported at module import time so minimal
no-RDKit wheels remain completely unaffected.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Literal

from .errors import ToolError

DEFAULT_PROTEIN_FORCEFIELD = "amber14/protein.ff14SB.xml"
DEFAULT_WATER_FORCEFIELD = "amber14/tip3p.xml"
DEFAULT_LIGAND_FORCEFIELD = "openff-2.2.0.offxml"
DEFAULT_NAGL_MODEL = "openff-gnn-am1bcc-1.0.0.pt"
CHARGE_CONSERVATION_TOLERANCE_E = 1e-4

_STANDARD_PROTEIN_RESNAMES: frozenset[str] = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "CYX", "CYM", "ASH", "GLH", "LYN", "ACE", "NME",
})
_AMBER_PROTONATION_ALIAS: dict[str, str] = {
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "CYX": "CYS",
    "CYM": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",
}


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError, AttributeError):
        return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_complex_builder_stack() -> dict[str, bool]:
    """Probe availability of optional OpenMM complex-building dependencies."""
    return {
        "rdkit": _has_module("rdkit"),
        "numpy": _has_module("numpy"),
        "openmm": _has_module("openmm"),
        "openmmforcefields": _has_module("openmmforcefields"),
        "openff_toolkit": _has_module("openff.toolkit"),
        "openff_nagl": _has_module("openff.nagl"),
        "pdbfixer": _has_module("pdbfixer"),
    }


def _prepare_clean_receptor_pdb(receptor_path: Path, out_pdb: Path, *, ph: float = 7.4) -> dict[str, Any]:
    """Convert `.mae` or `.pdb` receptor to a protonated, ff14SB-ready PDB file."""
    from rdkit import Chem

    rp = receptor_path.expanduser().resolve()
    if not rp.is_file():
        raise ToolError(
            f"receptor_not_found: receptor file does not exist: {rp}",
            error_type="not_found",
            retriable=False,
            backend="OpenMM",
        )

    if rp.suffix.lower() == ".mae":
        mols = [m for m in Chem.MaeMolSupplier(str(rp), removeHs=False, sanitize=False) if m is not None]
        if not mols:
            raise ToolError(
                f"receptor_parse_failed: no molecule records in Maestro file {rp}",
                error_type="invalid_input",
                retriable=False,
                backend="OpenMM",
            )
        rec_raw = mols[0]
        raw_pdb_text = Chem.MolToPDBBlock(rec_raw)
    else:
        raw_pdb_text = rp.read_text(encoding="utf-8", errors="replace")

    # Filter to standard protein heavy atoms (removing waters, ions, non-protein heterogens & Hs)
    # so PDBFixer / Modeller builds clean ff14SB protonation and missing heavy atoms consistently.
    filtered_lines: list[str] = []
    seen_chains: list[str] = []
    for line in raw_pdb_text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("TER",)):
            filtered_lines.append("TER")
            continue
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if len(line) < 54:
            continue
        resname = line[17:20].strip().upper()
        if resname not in _STANDARD_PROTEIN_RESNAMES:
            continue
        element = line[76:78].strip().upper() if len(line) >= 77 else ""
        atom_name = line[12:16].strip().upper()
        stripped_name = atom_name.lstrip("0123456789")
        if element in {"H", "D"} or (not element and stripped_name.startswith(("H", "D"))):
            continue
        mapped_res = _AMBER_PROTONATION_ALIAS.get(resname, resname)
        chain_id = (line[21:22].strip() or "A")
        if chain_id not in seen_chains:
            seen_chains.append(chain_id)
        # Normalize HETATM -> ATOM, normalize residue alias, and ensure non-blank chain ID in col 22
        fixed_line = "ATOM  " + line[6:17] + f"{mapped_res:>3s}" + line[20:21] + chain_id + line[22:]
        filtered_lines.append(fixed_line)
    filtered_lines.append("END")

    if len(filtered_lines) <= 2:
        raise ToolError(
            f"receptor_empty: no standard protein heavy atoms extracted from {rp}",
            error_type="invalid_input",
            retriable=False,
            backend="OpenMM",
        )

    pre_pdb = out_pdb.parent / f".{out_pdb.stem}_heavy.pdb"
    pre_pdb.write_text("\n".join(filtered_lines) + "\n", encoding="utf-8")

    prep_method = "openmm_modeller"
    try:
        from openmm import app
        from pdbfixer import PDBFixer

        fixer = PDBFixer(filename=str(pre_pdb))
        # Preserve exact crystallographic/experimental chain boundaries without inventing disordered tails.
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.removeHeterogens(keepWater=False)
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(float(ph))
        with out_pdb.open("w", encoding="utf-8") as fh:
            app.PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)
        prep_method = "pdbfixer"
    except ImportError:
        from openmm import app

        pdb = app.PDBFile(str(pre_pdb))
        ff = app.ForceField(DEFAULT_PROTEIN_FORCEFIELD)
        modeller = app.Modeller(pdb.topology, pdb.positions)
        modeller.addHydrogens(ff, pH=float(ph))
        with out_pdb.open("w", encoding="utf-8") as fh:
            app.PDBFile.writeFile(modeller.topology, modeller.positions, fh, keepIds=True)
    finally:
        if pre_pdb.exists():
            pre_pdb.unlink()

    return {
        "receptor_pdb": str(out_pdb),
        "prep_method": prep_method,
        "receptor_chains": seen_chains or ["A"],
    }


def _assign_ligand_openff_charges(off_mol: Any, *, charge_method: str = "nagl") -> dict[str, Any]:
    """Assign NAGL (with AM1-BCC fallback) partial charges and verify formal charge conservation."""
    from openff.units import unit as off_unit

    expected_q = float(off_mol.total_charge.m_as(off_unit.elementary_charge))
    fallback_reason: str | None = None
    method_used = charge_method

    if charge_method == "nagl":
        try:
            from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper

            off_mol.assign_partial_charges(
                partial_charge_method=DEFAULT_NAGL_MODEL,
                toolkit_registry=NAGLToolkitWrapper(),
                normalize_partial_charges=True,
            )
            q_sum = math.fsum(float(q) for q in off_mol.partial_charges.m_as(off_unit.elementary_charge))
            if not math.isfinite(q_sum) or abs(q_sum - expected_q) > CHARGE_CONSERVATION_TOLERANCE_E:
                raise ValueError(f"NAGL charge sum {q_sum:.6f} != {expected_q:.6f}")
            return {
                "requested_method": charge_method,
                "method_used": "nagl",
                "expected_formal_charge_e": expected_q,
                "partial_charge_sum_e": q_sum,
                "fallback_reason": None,
            }
        except Exception as exc:  # noqa: BLE001
            off_mol.partial_charges = None
            fallback_reason = f"{type(exc).__name__}: {exc}"
            method_used = "am1bcc_fallback"

    try:
        confs = list(off_mol.conformers) if off_mol.conformers else None
        off_mol.assign_partial_charges(
            partial_charge_method="am1bcc",
            normalize_partial_charges=True,
            use_conformers=confs,
        )
        q_sum = math.fsum(float(q) for q in off_mol.partial_charges.m_as(off_unit.elementary_charge))
        if not math.isfinite(q_sum) or abs(q_sum - expected_q) > CHARGE_CONSERVATION_TOLERANCE_E:
            raise ValueError(f"AM1-BCC charge sum {q_sum:.6f} != {expected_q:.6f}")
    except Exception as exc:
        raise ToolError(
            f"openff_charge_assignment_failed: {type(exc).__name__}: {exc}",
            error_type="internal",
            retriable=False,
            backend="OpenFF",
        ) from exc

    return {
        "requested_method": charge_method,
        "method_used": method_used,
        "expected_formal_charge_e": expected_q,
        "partial_charge_sum_e": q_sum,
        "fallback_reason": fallback_reason,
    }


def build_peptide_receptor_openmm_system(
    receptor_path: str | Path,
    ligand_sdf_path: str | Path,
    *,
    output_dir: str | Path,
    ph: float = 7.4,
    solvent_mode: Literal["explicit", "vacuum"] = "explicit",
    padding_nm: float = 1.0,
    ionic_strength_molar: float = 0.15,
    protein_forcefield: str = DEFAULT_PROTEIN_FORCEFIELD,
    water_forcefield: str = DEFAULT_WATER_FORCEFIELD,
    ligand_forcefield: str = DEFAULT_LIGAND_FORCEFIELD,
    charge_method: Literal["nagl", "am1bcc"] = "nagl",
    ligand_chain_id: str = "Z",
    ligand_resname: str = "LIG",
    hydrogen_mass_amu: float | None = None,
) -> dict[str, Any]:
    """Assemble and serialize a receptor + non-canonical peptide OpenMM XML triple."""
    if solvent_mode not in {"explicit", "vacuum"}:
        raise ToolError(
            f"invalid_solvent_mode: expected 'explicit' or 'vacuum', got {solvent_mode!r}",
            error_type="invalid_input",
            retriable=False,
            backend="OpenMM",
        )

    stack = probe_complex_builder_stack()
    missing = [
        name
        for name, present in (
            ("rdkit", stack["rdkit"]),
            ("openmm", stack["openmm"]),
            ("openmmforcefields", stack["openmmforcefields"]),
            ("openff-toolkit", stack["openff_toolkit"]),
        )
        if not present
    ]
    if missing:
        raise ToolError(
            f"openmm_complex_builder_unavailable: missing optional dependencies: {', '.join(missing)}.",
            error_type="unavailable",
            retriable=False,
            backend="OpenMM",
        )

    rec_in = Path(receptor_path).expanduser().resolve()
    lig_in = Path(ligand_sdf_path).expanduser().resolve()
    if not rec_in.is_file():
        raise ToolError(
            f"receptor_not_found: {rec_in}",
            error_type="not_found",
            retriable=False,
            backend="OpenMM",
        )
    if not lig_in.is_file():
        raise ToolError(
            f"ligand_sdf_not_found: {lig_in}",
            error_type="not_found",
            retriable=False,
            backend="OpenMM",
        )

    import openmm
    from openmm import app, unit
    from openff.toolkit import Molecule
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator
    from rdkit import Chem

    suppl = Chem.SDMolSupplier(str(lig_in), removeHs=False, sanitize=True)
    mols = [m for m in suppl if m is not None]
    if not mols or mols[0].GetNumConformers() == 0:
        raise ToolError(
            f"invalid_ligand_sdf: {lig_in} must contain a sanitized 3D conformer.",
            error_type="invalid_input",
            retriable=False,
            backend="OpenMM",
        )
    lig_rdmol = mols[0]
    try:
        off_lig = Molecule.from_rdkit(lig_rdmol, allow_undefined_stereo=False)
    except Exception as exc:
        raise ToolError(
            f"invalid_ligand_stereochemistry: OpenFF rejected ligand SDF {lig_in}: {exc}",
            error_type="invalid_input",
            retriable=False,
            backend="OpenFF",
        ) from exc
    charge_prov = _assign_ligand_openff_charges(off_lig, charge_method=charge_method)

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_clean_pdb = out_dir / "receptor_prepared.pdb"
    rec_meta = _prepare_clean_receptor_pdb(rec_in, rec_clean_pdb, ph=ph)

    # Ensure ligand chain ID does not collide with receptor chain IDs
    rec_pdb = app.PDBFile(str(rec_clean_pdb))
    used_chains = {c.id for c in rec_pdb.topology.chains()}
    final_lig_chain = ligand_chain_id
    if final_lig_chain in used_chains:
        available_chain = next(
            (cand for cand in "ZYXWVUTSRQPONMLKJIHGFEDCBA0123456789zyxwvutsrqponmlkjihgfedcba" if cand not in used_chains),
            None,
        )
        if available_chain is None:
            raise ToolError(
                "receptor_chain_id_exhausted: all single-character PDB chain IDs are occupied by the receptor.",
                error_type="invalid_input",
                retriable=False,
                backend="OpenMM",
            )
        final_lig_chain = available_chain

    lig_top_off = off_lig.to_topology()
    lig_omm_top = lig_top_off.to_openmm()
    for ch in lig_omm_top.chains():
        ch.id = final_lig_chain
        for res in ch.residues():
            res.name = ligand_resname[:3].upper()
            res.id = "1"
    lig_omm_pos = off_lig.conformers[0].to_openmm()

    ff_files = [protein_forcefield]
    if solvent_mode == "explicit":
        ff_files.append(water_forcefield)
    forcefield = app.ForceField(*ff_files)
    smirnoff = SMIRNOFFTemplateGenerator(molecules=[off_lig], forcefield=ligand_forcefield)
    forcefield.registerTemplateGenerator(smirnoff.generator)

    modeller = app.Modeller(rec_pdb.topology, rec_pdb.positions)
    receptor_atom_count = modeller.topology.getNumAtoms()
    modeller.add(lig_omm_top, lig_omm_pos)
    solute_atom_count = modeller.topology.getNumAtoms()
    ligand_atom_indices = list(range(receptor_atom_count, solute_atom_count))

    if solvent_mode == "explicit":
        modeller.addSolvent(
            forcefield,
            model="tip3p",
            padding=float(padding_nm) * unit.nanometer,
            ionicStrength=float(ionic_strength_molar) * unit.molar,
        )

    create_kwargs: dict[str, Any] = {
        "nonbondedMethod": app.PME if solvent_mode == "explicit" else app.NoCutoff,
        "constraints": app.HBonds,
    }
    if solvent_mode == "explicit":
        create_kwargs["nonbondedCutoff"] = 1.0 * unit.nanometer
    if hydrogen_mass_amu is not None:
        create_kwargs["hydrogenMass"] = float(hydrogen_mass_amu) * unit.amu

    system = forcefield.createSystem(modeller.topology, **create_kwargs)

    sys_xml_path = out_dir / "system.xml"
    top_pdb_path = out_dir / "topology.pdb"
    state_xml_path = out_dir / "state.xml"

    sys_xml_path.write_text(openmm.XmlSerializer.serialize(system), encoding="utf-8")
    with top_pdb_path.open("w", encoding="utf-8") as fh:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, fh, keepIds=True)

    integrator = openmm.VerletIntegrator(0.001 * unit.picosecond)
    platform = openmm.Platform.getPlatformByName("Reference")
    context = openmm.Context(system, integrator, platform)
    try:
        context.setPositions(modeller.positions)
        if solvent_mode == "explicit":
            box_vecs = modeller.topology.getPeriodicBoxVectors()
            if box_vecs is not None:
                context.setPeriodicBoxVectors(*box_vecs)
        init_state = context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=False)
        init_energy_kj = float(init_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        state_xml_path.write_text(openmm.XmlSerializer.serialize(init_state), encoding="utf-8")
        raw_box = init_state.getPeriodicBoxVectors() if solvent_mode == "explicit" else None
    finally:
        del context, integrator

    box_nm = None
    if raw_box is not None:
        box_nm = [
            round(float(raw_box[0][0].value_in_unit(unit.nanometer)), 4),
            round(float(raw_box[1][1].value_in_unit(unit.nanometer)), 4),
            round(float(raw_box[2][2].value_in_unit(unit.nanometer)), 4),
        ]

    manifest = {
        "ok": True,
        "solvent_mode": solvent_mode,
        "protein_forcefield": protein_forcefield,
        "water_forcefield": water_forcefield if solvent_mode == "explicit" else None,
        "ligand_forcefield": ligand_forcefield,
        "receptor_prep_method": rec_meta["prep_method"],
        "receptor_chains": sorted(used_chains),
        "ligand_chain_id": final_lig_chain,
        "ligand_resname": ligand_resname[:3].upper(),
        "receptor_atom_count": receptor_atom_count,
        "ligand_atom_count": len(ligand_atom_indices),
        "ligand_atom_indices": ligand_atom_indices,
        "solute_atom_count": solute_atom_count,
        "total_atom_count": modeller.topology.getNumAtoms(),
        "box_nm": box_nm,
        "initial_potential_energy_kj_mol": round(init_energy_kj, 3) if math.isfinite(init_energy_kj) else None,
        "ligand_charge_provenance": charge_prov,
        "outputs": {
            "system_xml": str(sys_xml_path),
            "system_xml_sha256": _sha256_file(sys_xml_path),
            "topology_pdb": str(top_pdb_path),
            "topology_pdb_sha256": _sha256_file(top_pdb_path),
            "state_xml": str(state_xml_path),
            "state_xml_sha256": _sha256_file(state_xml_path),
            "receptor_prepared_pdb": str(rec_clean_pdb),
        },
    }
    manifest_path = out_dir / "complex_build_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def _kabsch_transform(mobile: Any, reference: Any) -> tuple[Any, Any, Any]:
    """Compute reflection-safe Kabsch rotation ``R`` and centroids mapping ``mobile -> reference``."""
    import numpy as np

    p = np.asarray(mobile, dtype=np.float64)
    q = np.asarray(reference, dtype=np.float64)
    p_mean = p.mean(axis=0)
    q_mean = q.mean(axis=0)
    p_c = p - p_mean
    q_c = q - q_mean
    u_mat, _, vt_mat = np.linalg.svd(p_c.T @ q_c)
    d_sign = 1.0 if np.linalg.det(vt_mat.T @ u_mat.T) >= 0.0 else -1.0
    rot = vt_mat.T @ np.diag([1.0, 1.0, d_sign]) @ u_mat.T
    return rot, p_mean, q_mean


def extract_ligand_pose_from_openmm_state(
    state_xml: str | Path,
    template_ligand_sdf: str | Path,
    ligand_atom_indices: list[int],
    *,
    output_sdf: str | Path,
    output_mae: str | Path | None = None,
    sequence_label: str = "",
    title: str = "openmm_relaxed_pose",
    reference_state_xml: str | Path | None = None,
    align_atom_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Transfer ligand atom coordinates from an OpenMM state.xml back onto the RDKit Mol (.sdf/.mae).

    When ``reference_state_xml`` and ``align_atom_indices`` (e.g., receptor backbone
    atoms) are supplied, performs reflection-safe Kabsch superposition of the state
    onto the original receptor coordinate frame before writing ligand coordinates.
    """
    try:
        import numpy as np
        import openmm
        from openmm import unit
        from rdkit import Chem
        from rdkit.Geometry import Point3D
    except ImportError as exc:
        raise ToolError(
            f"openmm_complex_builder_unavailable: missing optional dependency for pose extraction: {exc}",
            error_type="unavailable",
            retriable=False,
            backend="OpenMM",
        ) from exc

    st_path = Path(state_xml).expanduser().resolve()
    sdf_in = Path(template_ligand_sdf).expanduser().resolve()
    suppl = Chem.SDMolSupplier(str(sdf_in), removeHs=False, sanitize=True)
    mols = [m for m in suppl if m is not None]
    if not mols:
        raise ToolError(
            f"invalid_ligand_sdf: cannot load template ligand from {sdf_in}",
            error_type="invalid_input",
            retriable=False,
            backend="OpenMM",
        )
    mol = Chem.Mol(mols[0])
    if mol.GetNumAtoms() != len(ligand_atom_indices):
        raise ToolError(
            f"ligand_atom_count_mismatch: SDF has {mol.GetNumAtoms()} atoms vs {len(ligand_atom_indices)} indices",
            error_type="invalid_input",
            retriable=False,
            backend="OpenMM",
        )

    state = openmm.XmlSerializer.deserialize(st_path.read_text(encoding="utf-8"))
    pos_a = np.asarray(state.getPositions().value_in_unit(unit.angstrom), dtype=np.float64)
    lig_xyz = pos_a[ligand_atom_indices].copy()
    if not np.all(np.isfinite(lig_xyz)):
        raise ToolError(
            "non_finite_ligand_coordinate in OpenMM state",
            error_type="internal",
            retriable=False,
            backend="OpenMM",
        )

    align_rmsd_a: float | None = None
    if reference_state_xml is not None and align_atom_indices:
        ref_state = openmm.XmlSerializer.deserialize(
            Path(reference_state_xml).expanduser().resolve().read_text(encoding="utf-8")
        )
        ref_a = np.asarray(ref_state.getPositions().value_in_unit(unit.angstrom), dtype=np.float64)
        mob_aln = pos_a[align_atom_indices]
        ref_aln = ref_a[align_atom_indices]
        rot, p_mean, q_mean = _kabsch_transform(mob_aln, ref_aln)
        aligned_aln = (mob_aln - p_mean) @ rot.T + q_mean
        align_rmsd_a = float(math.sqrt(float(np.mean(np.sum((aligned_aln - ref_aln) ** 2, axis=1)))))
        lig_xyz = (lig_xyz - p_mean) @ rot.T + q_mean

    conf = mol.GetConformer(0)
    for lig_i in range(len(ligand_atom_indices)):
        x, y, z = float(lig_xyz[lig_i, 0]), float(lig_xyz[lig_i, 1]), float(lig_xyz[lig_i, 2])
        conf.SetAtomPosition(lig_i, Point3D(x, y, z))

    out_sdf_p = Path(output_sdf).expanduser().resolve()
    out_sdf_p.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out_sdf_p))
    try:
        writer.write(mol)
    finally:
        writer.close()

    out_mae_str: str | None = None
    if output_mae is not None:
        from ..design.pocket_docking import write_maestro_mae

        out_mae_p = write_maestro_mae(
            mol,
            Path(output_mae).expanduser().resolve(),
            sequence=sequence_label,
            title=title,
        )
        out_mae_str = str(out_mae_p)

    return {
        "ok": True,
        "output_sdf": str(out_sdf_p),
        "output_mae": out_mae_str,
        "atom_count": mol.GetNumAtoms(),
        "receptor_alignment_rmsd_angstrom": round(align_rmsd_a, 4) if align_rmsd_a is not None else None,
    }


__all__ = [
    "DEFAULT_LIGAND_FORCEFIELD",
    "DEFAULT_PROTEIN_FORCEFIELD",
    "DEFAULT_WATER_FORCEFIELD",
    "build_peptide_receptor_openmm_system",
    "extract_ligand_pose_from_openmm_state",
    "probe_complex_builder_stack",
]

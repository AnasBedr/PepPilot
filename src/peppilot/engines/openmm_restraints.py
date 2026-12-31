"""Adapted from matsunagalab/mdclaw (MIT License, Copyright (c) 2026 Yasuhiro Matsunaga, Matsunaga Lab, Saitama University).

Pure-Python PDB restraint selection, periodic harmonic positional and centroid
distance restraint builders, and integrator/protocol planning for PepPilot
peptide-receptor complex relaxation and molecular dynamics.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from .errors import ToolError

RESTRAINT_MODES: tuple[str, ...] = (
    "receptor_backbone",
    "receptor_heavy",
    "solute_heavy",
    "pocket_shell",
    "ca",
)

WATER_RESNAMES: frozenset[str] = frozenset({
    "DOD",
    "H2O",
    "HOH",
    "OH2",
    "OPC",
    "OPC3",
    "SOL",
    "SPC",
    "SPCE",
    "TIP",
    "TIP3",
    "TIP3P",
    "TIP4",
    "TIP4P",
    "TIP5",
    "TIP5P",
    "TP3",
    "TP4",
    "TP5",
    "WAT",
})

ION_RESNAMES: frozenset[str] = frozenset({
    "NA",
    "CL",
    "K",
    "MG",
    "CA",
    "ZN",
    "MN",
    "FE",
    "CU",
    "LI",
    "CS",
    "RB",
    "BR",
    "I",
    "F",
    "SOD",
    "POT",
    "CLA",
    "NA+",
    "CL-",
})

_BACKBONE_ATOM_NAMES: frozenset[str] = frozenset({"N", "CA", "C", "O"})
_NON_HYDROGEN_H_METALS: frozenset[str] = frozenset({"HG", "HF", "HO", "HS"})
_METAL_OR_ION_RESNAMES: frozenset[str] = _NON_HYDROGEN_H_METALS | ION_RESNAMES
_TWO_LETTER_HETATM_METALS: frozenset[str] = frozenset({
    "NA",
    "CL",
    "MG",
    "CA",
    "ZN",
    "MN",
    "FE",
    "CU",
    "LI",
    "CS",
    "RB",
    "BR",
    "HG",
    "HF",
    "HO",
    "HS",
})
_PDB_RECORD_PREFIXES: tuple[str, ...] = (
    "ATOM  ",
    "HETATM",
    "HEADER",
    "TITLE ",
    "REMARK",
    "MODEL ",
    "CRYST1",
    "COMPND",
    "TER",
    "END",
)
_DISTANCE_RESTRAINT_REQUIRED_FIELDS: frozenset[str] = frozenset({
    "name",
    "atom_indices_group1",
    "atom_indices_group2",
    "force_constant_kj_mol_nm2",
    "target_distance_nm",
})
_DISTANCE_RESTRAINT_ALLOWED_FIELDS: frozenset[str] = (
    _DISTANCE_RESTRAINT_REQUIRED_FIELDS | frozenset({"use_periodic"})
)
_DISTANCE_RESTRAINT_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_HYBRID36_UPPER_OFFSET = 10_000
_HYBRID36_LOWER_OFFSET = 10_000 + 26 * (36**3)


def _read_pdb_text(pdb_text_or_path: str | Path) -> str:
    """Safely distinguish a PDB file path from inline PDB text and return text."""
    if isinstance(pdb_text_or_path, Path):
        resolved = pdb_text_or_path.expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"PDB file not found: {pdb_text_or_path}")
        return resolved.read_text(encoding="utf-8", errors="replace")

    if not isinstance(pdb_text_or_path, str):
        raise TypeError(
            f"Expected str or Path for PDB input, got {type(pdb_text_or_path).__name__}"
        )

    if "\n" in pdb_text_or_path or "\r" in pdb_text_or_path:
        return pdb_text_or_path

    if not pdb_text_or_path.strip():
        return ""

    if len(pdb_text_or_path) <= 4096:
        path = Path(pdb_text_or_path).expanduser()
        try:
            exists = path.is_file()
        except OSError:
            exists = False
        if exists:
            return path.read_text(encoding="utf-8", errors="replace")

    if pdb_text_or_path.lstrip().startswith(_PDB_RECORD_PREFIXES):
        return pdb_text_or_path

    raise FileNotFoundError(f"PDB file not found: {pdb_text_or_path}")


def _decode_pdb_resseq(resseq_raw: str) -> int:
    """Decode a 4-column PDB residue sequence number (decimal or hybrid-36)."""
    text = resseq_raw.strip()
    if not text:
        raise ValueError("empty_pdb_resseq")
    try:
        return int(text)
    except ValueError:
        pass

    if len(text) == 4:
        first = text[0]
        rest = text[1:]
        if "A" <= first <= "Z" and all(
            ("0" <= ch <= "9") or ("A" <= ch <= "Z") for ch in rest
        ):
            return (
                _HYBRID36_UPPER_OFFSET
                + (ord(first) - ord("A")) * (36**3)
                + int(rest, 36)
            )
        if "a" <= first <= "z" and all(
            ("0" <= ch <= "9") or ("a" <= ch <= "z") for ch in rest
        ):
            return (
                _HYBRID36_LOWER_OFFSET
                + (ord(first) - ord("a")) * (36**3)
                + int(rest, 36)
            )

    raise ValueError(f"invalid_pdb_resseq: {resseq_raw!r}")


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    allow_zero: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if numeric < 0.0:
            raise ValueError(f"{name} must be >= 0, got {value!r}")
    else:
        if numeric <= 0.0:
            raise ValueError(f"{name} must be > 0, got {value!r}")
    return numeric


def parse_pdb_atoms(pdb_text_or_path: str | Path) -> list[dict[str, Any]]:
    """Parse model-1 ``ATOM``/``HETATM`` records from a PDB path or text.

    Stops at the first ``ENDMDL`` record so multi-model PDB files return only
    model 1 in 0-based topology order. Supports 4-character CHARMM/OpenMM
    residue names (columns 18-21) and hybrid-36 residue numbers (``>= 10,000``).
    Hydrogen detection inspects the PDB element column (columns 77-78) first
    and excludes metal ``HETATM`` entries (``HG``, ``HF``, ``HO``, ``HS``)
    when their residue name is a metal/ion rather than an organic residue.
    ``is_ion`` is set only for single-atom residues matching ``ION_RESNAMES``.
    """
    pdb_text = _read_pdb_text(pdb_text_or_path)
    atoms: list[dict[str, Any]] = []

    for line in pdb_text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if len(line) < 54:
            continue

        record = line[:6].strip()
        atom_name = line[12:16].strip()
        resname = line[17:21].strip()
        resname_upper = resname.upper()
        chain = line[21:22].strip()
        resseq_raw = line[22:26].strip()
        icode = line[26:27].strip()

        try:
            resseq = _decode_pdb_resseq(resseq_raw)
            x = float(line[30:38].strip())
            y = float(line[38:46].strip())
            z = float(line[46:54].strip())
        except ValueError as exc:
            raise ValueError(
                f"malformed_pdb_atom_record: cannot parse coordinates or resseq from line: {line!r}"
            ) from exc

        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError(
                f"non_finite_pdb_coordinates: atom {atom_name!r} in residue "
                f"{resname} {chain}:{resseq} has non-finite coordinates"
            )

        elem_raw = line[76:78].strip() if len(line) >= 77 else ""
        elem_alpha = "".join(ch for ch in elem_raw if ch.isalpha()).upper()
        atom_upper = atom_name.upper()
        atom_alpha = "".join(
            ch for ch in atom_upper.lstrip("0123456789") if ch.isalpha()
        )

        if elem_alpha:
            element = elem_alpha
            is_hydrogen = element == "H"
        elif (
            record == "HETATM"
            and resname_upper in _METAL_OR_ION_RESNAMES
            and (
                atom_upper in _NON_HYDROGEN_H_METALS
                or resname_upper in _NON_HYDROGEN_H_METALS
            )
        ):
            element = (
                atom_upper
                if atom_upper in _NON_HYDROGEN_H_METALS
                else resname_upper
            )
            is_hydrogen = False
        elif (
            record == "HETATM"
            and len(atom_alpha) >= 2
            and atom_alpha[:2] in _TWO_LETTER_HETATM_METALS
            and (
                resname_upper in ION_RESNAMES
                or resname_upper == atom_alpha[:2]
            )
        ):
            element = atom_alpha[:2]
            is_hydrogen = False
        else:
            element = atom_alpha[:1] if atom_alpha else ""
            is_hydrogen = element == "H"

        atoms.append({
            "index": len(atoms),
            "atom_name": atom_name,
            "resname": resname,
            "chain": chain,
            "resseq": resseq,
            "icode": icode,
            "x": x,
            "y": y,
            "z": z,
            "element": element,
            "is_hydrogen": is_hydrogen,
            "is_water": resname_upper in WATER_RESNAMES,
            "is_ion": False,
        })

    # Classify monoatomic ions by residue group so multi-atom residues sharing
    # an ion code (e.g. cardiolipin "CL", inosine "I") stay solute.
    residue_counts: dict[tuple[str, int, str, str], int] = {}
    for atom in atoms:
        key = (atom["chain"], atom["resseq"], atom["icode"], atom["resname"].upper())
        residue_counts[key] = residue_counts.get(key, 0) + 1
    for atom in atoms:
        res_upper = atom["resname"].upper()
        key = (atom["chain"], atom["resseq"], atom["icode"], res_upper)
        atom["is_ion"] = (res_upper in ION_RESNAMES) and (residue_counts[key] == 1)

    return atoms


def _validate_coordinates_angstrom(
    coordinates_angstrom: Sequence[tuple[float, float, float]],
    expected_n_atoms: int,
) -> list[tuple[float, float, float]]:
    if isinstance(coordinates_angstrom, (str, bytes)) or not isinstance(
        coordinates_angstrom, Sequence
    ):
        raise ValueError(
            "invalid_coordinates_angstrom: coordinates_angstrom must be a sequence of (x, y, z) tuples"
        )
    if len(coordinates_angstrom) != expected_n_atoms:
        raise ValueError(
            f"invalid_coordinates_angstrom: expected {expected_n_atoms} coordinates, "
            f"got {len(coordinates_angstrom)}"
        )
    validated: list[tuple[float, float, float]] = []
    for idx, xyz in enumerate(coordinates_angstrom):
        if isinstance(xyz, (str, bytes)) or not isinstance(xyz, Sequence) or len(xyz) != 3:
            raise ValueError(
                f"invalid_coordinates_angstrom: entry {idx} must be a 3-element (x, y, z) sequence"
            )
        coords: list[float] = []
        for axis, val in enumerate(xyz):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(
                    f"invalid_coordinates_angstrom: entry {idx}[{axis}] must be a finite float, got {val!r}"
                )
            num = float(val)
            if not math.isfinite(num):
                raise ValueError(
                    f"invalid_coordinates_angstrom: entry {idx}[{axis}] is non-finite"
                )
            coords.append(num)
        validated.append((coords[0], coords[1], coords[2]))
    return validated


def select_restraint_atom_indices(
    pdb_text_or_path: str | Path,
    *,
    mode: str = "receptor_backbone",
    peptide_chains: Iterable[str] = (),
    receptor_chains: Iterable[str] | None = None,
    pocket_cutoff_angstrom: float = 6.0,
    coordinates_angstrom: Sequence[tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    """Select 0-based atom indices for positional restraints.

    Modes:
    - ``"receptor_backbone"``: ``N, CA, C, O`` heavy atoms of receptor chains.
    - ``"ca"``: ``CA`` atoms of receptor chains.
    - ``"receptor_heavy"``: heavy atoms of receptor chains.
    - ``"solute_heavy"``: all non-water, non-ion heavy atoms.
    - ``"pocket_shell"``: receptor heavy atoms strictly outside
      ``pocket_cutoff_angstrom`` of all peptide heavy atoms, leaving the
      binding pocket flexible (returned in ``flexible_pocket_indices``).
      When ``coordinates_angstrom`` is provided (for example from a
      ``state.xml`` override), pocket distances are computed from those
      coordinates rather than the PDB coordinates.
    """
    if mode not in RESTRAINT_MODES:
        raise ValueError(
            f"invalid_restraint_mode: {mode!r}; expected one of {RESTRAINT_MODES}"
        )
    cutoff = _validate_finite_float(
        pocket_cutoff_angstrom, "pocket_cutoff_angstrom", allow_zero=False
    )

    atoms = parse_pdb_atoms(pdb_text_or_path)
    override_xyz = (
        _validate_coordinates_angstrom(coordinates_angstrom, len(atoms))
        if coordinates_angstrom is not None
        else None
    )

    peptide_chain_set = {str(chain).strip() for chain in peptide_chains}
    receptor_chain_set = (
        {str(chain).strip() for chain in receptor_chains}
        if receptor_chains is not None
        else None
    )
    if receptor_chain_set is not None:
        overlap = sorted(receptor_chain_set & peptide_chain_set)
        if overlap:
            raise ValueError(
                f"restraint_chain_overlap: receptor_chains and peptide_chains overlap on {overlap}"
            )

    solute_atoms = [
        atom for atom in atoms if not atom["is_water"] and not atom["is_ion"]
    ]
    peptide_atoms = [
        atom for atom in solute_atoms if atom["chain"] in peptide_chain_set
    ]
    if receptor_chain_set is not None:
        receptor_atoms = [
            atom for atom in solute_atoms if atom["chain"] in receptor_chain_set
        ]
    else:
        receptor_atoms = [
            atom for atom in solute_atoms if atom["chain"] not in peptide_chain_set
        ]

    flexible_pocket_indices: list[int] = []
    if mode == "receptor_backbone":
        restrained_indices = [
            atom["index"]
            for atom in receptor_atoms
            if not atom["is_hydrogen"] and atom["atom_name"] in _BACKBONE_ATOM_NAMES
        ]
    elif mode == "ca":
        restrained_indices = [
            atom["index"]
            for atom in receptor_atoms
            if not atom["is_hydrogen"] and atom["atom_name"] == "CA"
        ]
    elif mode == "receptor_heavy":
        restrained_indices = [
            atom["index"] for atom in receptor_atoms if not atom["is_hydrogen"]
        ]
    elif mode == "solute_heavy":
        restrained_indices = [
            atom["index"] for atom in solute_atoms if not atom["is_hydrogen"]
        ]
    else:  # mode == "pocket_shell"
        peptide_heavy = [
            atom for atom in peptide_atoms if not atom["is_hydrogen"]
        ]
        receptor_heavy = [
            atom for atom in receptor_atoms if not atom["is_hydrogen"]
        ]
        if not peptide_heavy:
            raise ValueError(
                "pocket_shell_requires_peptide_atoms: no peptide heavy atoms matched "
                f"peptide_chains={sorted(peptide_chain_set)!r}"
            )
        if not receptor_heavy:
            raise ValueError(
                "empty_receptor_selection: no receptor heavy atoms available for pocket_shell selection"
            )

        def _atom_xyz(atom: dict[str, Any]) -> tuple[float, float, float]:
            if override_xyz is not None:
                return override_xyz[atom["index"]]
            return (atom["x"], atom["y"], atom["z"])

        pep_xyz = [_atom_xyz(a) for a in peptide_heavy]
        px_min = min(p[0] for p in pep_xyz) - cutoff
        px_max = max(p[0] for p in pep_xyz) + cutoff
        py_min = min(p[1] for p in pep_xyz) - cutoff
        py_max = max(p[1] for p in pep_xyz) + cutoff
        pz_min = min(p[2] for p in pep_xyz) - cutoff
        pz_max = max(p[2] for p in pep_xyz) + cutoff
        cutoff_sq = cutoff * cutoff

        restrained_indices = []
        for atom in receptor_heavy:
            rx, ry, rz = _atom_xyz(atom)
            if (
                rx < px_min
                or rx > px_max
                or ry < py_min
                or ry > py_max
                or rz < pz_min
                or rz > pz_max
            ):
                restrained_indices.append(atom["index"])
                continue
            within_pocket = False
            for px, py, pz in pep_xyz:
                dx = rx - px
                dy = ry - py
                dz = rz - pz
                if dx * dx + dy * dy + dz * dz <= cutoff_sq:
                    within_pocket = True
                    break
            if within_pocket:
                flexible_pocket_indices.append(atom["index"])
            else:
                restrained_indices.append(atom["index"])

    return {
        "mode": mode,
        "restrained_indices": restrained_indices,
        "restrained_count": len(restrained_indices),
        "flexible_pocket_indices": flexible_pocket_indices,
        "peptide_atom_count": len(peptide_atoms),
        "receptor_atom_count": len(receptor_atoms),
    }


def _validate_atom_index_group(
    raw_group: Any,
    *,
    item_index: int,
    field_name: str,
) -> list[int]:
    if not isinstance(raw_group, (list, tuple)) or not raw_group:
        raise ValueError(
            f"distance_restraints_invalid: distance_restraints[{item_index}].{field_name} "
            "must be a non-empty list of non-negative integers."
        )
    indices: list[int] = []
    seen: set[int] = set()
    for elem in raw_group:
        if isinstance(elem, bool) or not isinstance(elem, int) or elem < 0:
            raise ValueError(
                f"distance_restraints_invalid: distance_restraints[{item_index}].{field_name} "
                f"contains invalid atom index {elem!r}; expected non-negative int (not bool)."
            )
        if elem in seen:
            raise ValueError(
                f"distance_restraints_invalid: distance_restraints[{item_index}].{field_name} "
                f"contains duplicate atom index {elem}."
            )
        seen.add(elem)
        indices.append(elem)
    return sorted(indices)


def normalize_distance_restraints(
    distance_restraints: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Validate and canonicalize index-based centroid distance restraint specs."""
    if distance_restraints is None:
        return []
    if not isinstance(distance_restraints, (list, tuple)):
        raise ValueError(
            "distance_restraints_invalid: distance_restraints must be a list of dicts or None."
        )
    if len(distance_restraints) == 0:
        return []

    normalized: list[dict[str, Any]] = []
    names: set[str] = set()
    for idx, item in enumerate(distance_restraints):
        if not isinstance(item, dict):
            raise ValueError(
                f"distance_restraints_invalid: distance_restraints[{idx}] must be a dict."
            )
        keys = set(item)
        missing = _DISTANCE_RESTRAINT_REQUIRED_FIELDS - keys
        unknown = keys - _DISTANCE_RESTRAINT_ALLOWED_FIELDS
        if missing or unknown:
            details: list[str] = []
            if missing:
                details.append("missing " + ", ".join(sorted(missing)))
            if unknown:
                details.append("unknown " + ", ".join(sorted(unknown)))
            raise ValueError(
                f"distance_restraints_invalid: distance_restraints[{idx}] has "
                + "; ".join(details)
                + "."
            )

        name = item["name"]
        if not isinstance(name, str) or not _DISTANCE_RESTRAINT_NAME_RE.fullmatch(name):
            raise ValueError(
                f"distance_restraints_invalid: distance_restraints[{idx}].name "
                f"{name!r} must match ^[A-Za-z][A-Za-z0-9_]*$."
            )
        if name in names:
            raise ValueError(
                f"distance_restraints_invalid: duplicate distance restraint name {name!r}."
            )
        names.add(name)

        group1 = _validate_atom_index_group(
            item["atom_indices_group1"],
            item_index=idx,
            field_name="atom_indices_group1",
        )
        group2 = _validate_atom_index_group(
            item["atom_indices_group2"],
            item_index=idx,
            field_name="atom_indices_group2",
        )
        overlap = sorted(set(group1) & set(group2))
        if overlap:
            raise ValueError(
                f"distance_restraint_groups_overlap: restraint {name!r} groups share "
                f"atom index(es) {overlap}; groups must be disjoint."
            )

        force_constant = _validate_finite_float(
            item["force_constant_kj_mol_nm2"],
            f"distance_restraints[{idx}].force_constant_kj_mol_nm2",
            allow_zero=False,
        )
        target_distance = _validate_finite_float(
            item["target_distance_nm"],
            f"distance_restraints[{idx}].target_distance_nm",
            allow_zero=True,
        )

        use_periodic = item.get("use_periodic", True)
        if not isinstance(use_periodic, bool):
            raise ValueError(
                f"distance_restraints_invalid: distance_restraints[{idx}].use_periodic "
                f"must be a bool, got {use_periodic!r}."
            )

        normalized.append({
            "name": name,
            "atom_indices_group1": group1,
            "atom_indices_group2": group2,
            "force_constant_kj_mol_nm2": force_constant,
            "target_distance_nm": target_distance,
            "use_periodic": use_periodic,
        })

    return normalized


def distance_restraint_signature(
    normalized: Sequence[dict[str, Any]] | None,
) -> str:
    """Return a deterministic SHA-256 hex digest for distance restraint specs."""
    canonical = normalize_distance_restraints(
        list(normalized) if normalized is not None else None
    )
    payload = {
        "kind": "openmm_centroid_distance_restraints",
        "restraints": sorted(canonical, key=lambda spec: spec["name"]),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_openmm_positional_restraint_force(
    reference_positions_nm: Any,
    atom_indices: Sequence[int],
    force_constant_kj_mol_nm2: float,
    *,
    periodic: bool = True,
) -> Any:
    """Build an OpenMM ``CustomExternalForce`` harmonic positional restraint.

    Uses ``0.5*k_pos*periodicdistance(x,y,z,x0,y0,z0)^2`` when ``periodic=True``
    and Cartesian ``0.5*k_pos*((x-x0)^2+(y-y0)^2+(z-z0)^2)`` otherwise, with
    tunable global parameter ``k_pos`` (kJ mol^-1 nm^-2) and per-particle
    reference coordinates ``x0, y0, z0`` (nm). Rejects duplicate or out-of-range
    atom indices before registering particles.
    """
    k_val = _validate_finite_float(
        force_constant_kj_mol_nm2, "force_constant_kj_mol_nm2", allow_zero=True
    )
    if not isinstance(periodic, bool):
        raise ValueError(f"periodic must be a bool, got {periodic!r}")

    validated_indices: list[int] = []
    seen_indices: set[int] = set()
    for raw_idx in atom_indices:
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or raw_idx < 0:
            raise ValueError(
                f"invalid_restraint_atom_index: {raw_idx!r} must be a non-negative int"
            )
        if raw_idx in seen_indices:
            raise ValueError(
                f"duplicate_restraint_atom_indices: atom index {raw_idx} appears more than once"
            )
        seen_indices.add(raw_idx)
        validated_indices.append(raw_idx)

    if not hasattr(reference_positions_nm, "value_in_unit"):
        n_raw = len(reference_positions_nm)
        for idx in validated_indices:
            if idx >= n_raw:
                raise ValueError(
                    f"restraint_atom_index_out_of_range: index {idx} >= {n_raw}"
                )

    try:
        import openmm
        from openmm import unit as openmm_unit
    except ImportError as exc:
        raise ToolError(
            "openmm_unavailable: OpenMM is required to build positional restraint forces.",
            error_type="unavailable",
            retriable=False,
            backend="OpenMM",
        ) from exc

    if hasattr(reference_positions_nm, "value_in_unit"):
        raw_positions = reference_positions_nm.value_in_unit(openmm_unit.nanometer)
    else:
        raw_positions = reference_positions_nm

    positions_list = list(raw_positions)
    n_positions = len(positions_list)
    for idx in validated_indices:
        if idx >= n_positions:
            raise ValueError(
                f"restraint_atom_index_out_of_range: index {idx} >= {n_positions}"
            )

    expr = (
        "0.5*k_pos*periodicdistance(x,y,z,x0,y0,z0)^2"
        if periodic
        else "0.5*k_pos*((x-x0)^2+(y-y0)^2+(z-z0)^2)"
    )
    force = openmm.CustomExternalForce(expr)
    force.addGlobalParameter("k_pos", k_val)
    force.addPerParticleParameter("x0")
    force.addPerParticleParameter("y0")
    force.addPerParticleParameter("z0")

    for idx in validated_indices:
        pos = positions_list[idx]
        if hasattr(pos, "value_in_unit"):
            coords = pos.value_in_unit(openmm_unit.nanometer)
        else:
            coords = pos
        x0, y0, z0 = float(coords[0]), float(coords[1]), float(coords[2])
        if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(z0)):
            raise ValueError(
                f"non_finite_reference_position: atom index {idx} has non-finite coordinates"
            )
        force.addParticle(idx, [x0, y0, z0])

    return force


def build_openmm_centroid_distance_force(
    restraint_spec: dict[str, Any],
    *,
    n_particles: int | None = None,
    periodic_override: bool | None = None,
) -> Any:
    """Build an OpenMM ``CustomCentroidBondForce`` for one distance restraint.

    When ``n_particles`` is provided, validates all atom indices are strictly
    less than ``n_particles``. When ``periodic_override`` is provided, uses it
    in place of ``restraint_spec["use_periodic"]`` (e.g. forcing ``False`` on
    non-periodic / implicit-solvent systems).
    """
    spec = normalize_distance_restraints([restraint_spec])[0]
    if n_particles is not None:
        if isinstance(n_particles, bool) or not isinstance(n_particles, int) or n_particles <= 0:
            raise ValueError(
                f"n_particles must be a positive int, got {n_particles!r}"
            )
        for field in ("atom_indices_group1", "atom_indices_group2"):
            for idx in spec[field]:
                if idx >= n_particles:
                    raise ValueError(
                        f"restraint_atom_index_out_of_range: restraint {spec['name']!r} "
                        f"{field} index {idx} >= {n_particles}"
                    )
    if periodic_override is not None and not isinstance(periodic_override, bool):
        raise ValueError(
            f"periodic_override must be a bool or None, got {periodic_override!r}"
        )

    try:
        import openmm
    except ImportError as exc:
        raise ToolError(
            "openmm_unavailable: OpenMM is required to build centroid distance forces.",
            error_type="unavailable",
            retriable=False,
            backend="OpenMM",
        ) from exc

    use_pbc = (
        bool(spec["use_periodic"])
        if periodic_override is None
        else periodic_override
    )
    force = openmm.CustomCentroidBondForce(
        2, "0.5*k_dist*(distance(g1,g2)-r0)^2"
    )
    force.addPerBondParameter("k_dist")
    force.addPerBondParameter("r0")
    force.setUsesPeriodicBoundaryConditions(use_pbc)

    group1_id = force.addGroup(spec["atom_indices_group1"])
    group2_id = force.addGroup(spec["atom_indices_group2"])
    force.addBond(
        [group1_id, group2_id],
        [spec["force_constant_kj_mol_nm2"], spec["target_distance_nm"]],
    )
    return force


def _ns_to_steps(time_ns: float, timestep_fs: float, *, label: str) -> int:
    if time_ns == 0.0:
        return 0
    steps = int(round(time_ns * 1_000_000.0 / timestep_fs))
    if steps <= 0:
        raise ValueError(
            f"{label}={time_ns} ns is shorter than one integration step at {timestep_fs} fs."
        )
    return steps


def plan_integrator_and_protocol(
    *,
    hmr: bool = False,
    timestep_fs: float | None = None,
    temperature_kelvin: float = 300.0,
    pressure_bar: float | None = 1.0,
    implicit_solvent: bool = False,
    friction_per_ps: float = 1.0,
    nvt_time_ns: float = 0.1,
    npt_time_ns: float = 0.5,
    production_time_ns: float = 10.0,
    segment_ns: float = 1.0,
    parent_temperature_kelvin: float | None = None,
    temperature_explicitly_set: bool = False,
    k_schedule_kj_mol_nm2: Sequence[float] = (1000.0, 500.0, 100.0, 25.0, 0.0),
) -> dict[str, Any]:
    """Validate MD integrator settings and build a deterministic step protocol.

    Enforces HMR timestep safety (``> 2.5 fs`` requires ``hmr=True``), refuses
    barostats under implicit solvent, guards against silent 300 K temperature
    resets when restarting from non-300 K equilibration parents, and computes
    exact integer step counts plus a deterministic ``protocol_sha256``.
    """
    if not isinstance(hmr, bool):
        raise ValueError(f"hmr must be a bool, got {hmr!r}")
    if not isinstance(implicit_solvent, bool):
        raise ValueError(f"implicit_solvent must be a bool, got {implicit_solvent!r}")
    if not isinstance(temperature_explicitly_set, bool):
        raise ValueError(
            f"temperature_explicitly_set must be a bool, got {temperature_explicitly_set!r}"
        )

    if timestep_fs is None:
        dt_fs = 4.0 if hmr else 2.0
    else:
        dt_fs = _validate_finite_float(timestep_fs, "timestep_fs", allow_zero=False)

    if not hmr and dt_fs > 2.5:
        raise ValueError(
            f"hmr_required_for_timestep: timestep_fs={dt_fs} exceeds 2.5 fs without HMR; "
            "enable hmr=True (hydrogen mass repartitioning) or use timestep_fs <= 2.5."
        )

    temp_k = _validate_finite_float(
        temperature_kelvin, "temperature_kelvin", allow_zero=False
    )
    if parent_temperature_kelvin is not None:
        parent_temp_k = _validate_finite_float(
            parent_temperature_kelvin, "parent_temperature_kelvin", allow_zero=False
        )
        if abs(parent_temp_k - 300.0) > 1e-6 and not temperature_explicitly_set:
            raise ValueError(
                f"eq_restart_temperature_unstated: parent ran at {parent_temp_k} K "
                "(!= 300 K) and temperature_explicitly_set=False; pass temperature_kelvin "
                "explicitly with temperature_explicitly_set=True to confirm the target temperature."
            )

    if pressure_bar is not None:
        resolved_pressure = _validate_finite_float(
            pressure_bar, "pressure_bar", allow_zero=True
        )
    else:
        resolved_pressure = None

    if implicit_solvent and resolved_pressure is not None and resolved_pressure > 0.0:
        raise ValueError(
            f"implicit_solvent_forbids_barostat: pressure_bar={resolved_pressure} bar "
            "cannot be used with implicit_solvent=True; use pressure_bar=None or 0.0 (NVT)."
        )

    friction = _validate_finite_float(
        friction_per_ps, "friction_per_ps", allow_zero=False
    )
    nvt_ns = _validate_finite_float(nvt_time_ns, "nvt_time_ns", allow_zero=True)
    npt_ns = _validate_finite_float(npt_time_ns, "npt_time_ns", allow_zero=True)
    prod_ns = _validate_finite_float(
        production_time_ns, "production_time_ns", allow_zero=True
    )
    seg_ns = _validate_finite_float(segment_ns, "segment_ns", allow_zero=False)

    if isinstance(k_schedule_kj_mol_nm2, (str, bytes)) or not isinstance(
        k_schedule_kj_mol_nm2, Sequence
    ):
        raise ValueError(
            "invalid_restraint_schedule: k_schedule_kj_mol_nm2 must be a non-empty sequence of numbers."
        )
    if len(k_schedule_kj_mol_nm2) == 0:
        raise ValueError(
            "invalid_restraint_schedule: k_schedule_kj_mol_nm2 must not be empty."
        )
    k_schedule: list[float] = []
    for idx, k_val in enumerate(k_schedule_kj_mol_nm2):
        k_num = _validate_finite_float(
            k_val, f"k_schedule_kj_mol_nm2[{idx}]", allow_zero=True
        )
        if k_schedule and k_num > k_schedule[-1]:
            raise ValueError(
                "invalid_restraint_schedule: k_schedule_kj_mol_nm2 must be non-increasing "
                f"(index {idx}: {k_num} > {k_schedule[-1]})."
            )
        k_schedule.append(k_num)

    barostat_enabled = (
        not implicit_solvent
        and resolved_pressure is not None
        and resolved_pressure > 0.0
    )
    ensemble = "NPT" if barostat_enabled else "NVT"
    effective_requested_npt_ns = npt_ns if barostat_enabled else 0.0

    nvt_steps = _ns_to_steps(nvt_ns, dt_fs, label="nvt_time_ns")
    npt_steps = (
        _ns_to_steps(npt_ns, dt_fs, label="npt_time_ns")
        if barostat_enabled
        else 0
    )
    segment_steps = _ns_to_steps(seg_ns, dt_fs, label="segment_ns")

    warnings: list[str] = []
    if not barostat_enabled and npt_ns > 0.0:
        warnings.append(
            "NPT barostat is disabled; npt_steps set to 0 for NVT-only equilibration."
        )

    if prod_ns == 0.0:
        segment_count = 0
    else:
        raw_segments = prod_ns / seg_ns
        segment_count = max(1, int(round(raw_segments)))
        if not math.isclose(raw_segments, segment_count, rel_tol=1e-9, abs_tol=1e-9):
            warnings.append(
                f"production_time_ns={prod_ns} is not an exact multiple of segment_ns={seg_ns}; "
                f"rounded to {segment_count} segment(s)."
            )

    total_production_steps = segment_count * segment_steps
    effective_nvt_ns = round(nvt_steps * dt_fs / 1_000_000.0, 9)
    effective_npt_ns = round(npt_steps * dt_fs / 1_000_000.0, 9)
    effective_segment_ns = round(segment_steps * dt_fs / 1_000_000.0, 9)
    effective_production_ns = round(total_production_steps * dt_fs / 1_000_000.0, 9)

    protocol: dict[str, Any] = {
        "integrator_type": "LangevinMiddleIntegrator",
        "hmr": hmr,
        "timestep_fs": dt_fs,
        "temperature_kelvin": temp_k,
        "pressure_bar": resolved_pressure if barostat_enabled else None,
        "implicit_solvent": implicit_solvent,
        "barostat_enabled": barostat_enabled,
        "ensemble": ensemble,
        "friction_per_ps": friction,
        "nvt_time_ns": nvt_ns,
        "npt_time_ns": effective_requested_npt_ns,
        "production_time_ns": prod_ns,
        "segment_ns": seg_ns,
        "nvt_steps": nvt_steps,
        "npt_steps": npt_steps,
        "segment_steps": segment_steps,
        "segment_count": segment_count,
        "total_production_steps": total_production_steps,
        "effective_nvt_ns": effective_nvt_ns,
        "effective_npt_ns": effective_npt_ns,
        "effective_segment_ns": effective_segment_ns,
        "effective_production_ns": effective_production_ns,
        "k_schedule_kj_mol_nm2": k_schedule,
        "warnings": warnings,
    }
    canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
    protocol["protocol_sha256"] = hashlib.sha256(canonical).hexdigest()
    return protocol


__all__ = [
    "ION_RESNAMES",
    "RESTRAINT_MODES",
    "WATER_RESNAMES",
    "build_openmm_centroid_distance_force",
    "build_openmm_positional_restraint_force",
    "distance_restraint_signature",
    "normalize_distance_restraints",
    "parse_pdb_atoms",
    "plan_integrator_and_protocol",
    "select_restraint_atom_indices",
]

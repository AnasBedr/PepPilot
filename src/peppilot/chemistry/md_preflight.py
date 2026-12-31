"""Pure-Python MD preflight QC checks for force fields, disulfides, terminal caps, and charges.

Adapted from matsunagalab/mdclaw (MIT License, Copyright (c) 2026 Yasuhiro Matsunaga,
Matsunaga Lab, Saitama University).

Uses only the Python standard library at module import time so minimal PepPilot wheels
without RDKit or OpenMM can run preflight audits cleanly.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..engines.errors import get_guardrail_action

# ---------------------------------------------------------------------------
# Force-field, water, and implicit-solvent compatibility catalogs
# ---------------------------------------------------------------------------

def _ff(
    status: str, xml: str, rec: tuple[str, ...] = (), acc: tuple[str, ...] = (),
    blk: tuple[str, ...] = (), phosaa: str | None = None,
    impl_variant: str | None = None, notes: str = "",
) -> dict[str, Any]:
    return {
        "status": status, "openmm_xml": (xml,), "recommended_waters": rec,
        "acceptable_waters": acc, "blocked_waters": blk, "phosaa": phosaa,
        "implicit_variant": impl_variant, "notes": notes,
    }


PROTEIN_FORCEFIELDS: dict[str, dict[str, Any]] = {
    "ff19SB": _ff(
        "recommended", "amber/protein.ff19SB.xml", ("opc", "opc3"), ("tip4pew",), ("tip3p", "spce"), "phosaa19SB", None,
        "Stony Brook 2019 (CMAP). Pairs with OPC/OPC3; TIP3P and SPC/E are incompatible.",
    ),
    "ff14SB": _ff(
        "supported", "amber/protein.ff14SB.xml", ("tip3p", "opc"), ("spce", "tip4pew", "opc3"), (), "phosaa14SB", "ff14SBonlysc",
        "Legacy default; pairs with TIP3P/OPC. openmmforcefields ff14SB mismatches phosaa14SB; use ff19SB+phosaa19SB for phospho PTMs.",
    ),
    "ff14SBonlysc": _ff(
        "supported_implicit", "amber/protein.ff14SBonlysc.xml", (), (), (), "phosaa14SB", None,
        "Implicit-solvent (GBn2/GBneck2) variant: ff99SB backbone + ff14SB sidechains.",
    ),
    "ff15ipq": _ff("supported", "amber/protein.ff15ipq.xml", ("spce",), (), ("tip3p", "opc"), None, None, "IPolQ family; requires SPC/E water."),
    "fb15": _ff("supported", "amber/protein.fb15.xml", ("tip3pfb", "tip4pfb"), (), ("tip3p", "opc"), "phosfb18", None, "ForceBalance family; pair with tip3pfb or tip4pfb."),
    "ff99": _ff("obsolete", "amber/ff99.xml", notes="Amber25 manual section 3.12 — obsolete."),
    "ff96": _ff("obsolete", "amber/ff96.xml", notes="Amber25 manual section 3.12 — obsolete."),
    "ff94": _ff("obsolete", "amber/ff94.xml", notes="Amber25 manual section 3.12 — obsolete."),
}

_PROTEIN_ALIASES: dict[str, str] = {
    **{k.lower(): k for k in PROTEIN_FORCEFIELDS},
    "oldff/ff99": "ff99", "oldff/ff96": "ff96", "oldff/ff94": "ff94", "oldff/ff14sb": "ff14SB",
}

WATER_FORCEFIELDS: dict[str, dict[str, Any]] = {
    "opc": {"openmm_xml": "amber/opc_standard.xml", "requires_extra_particles": True, "notes": "4-site water recommended for ff19SB."},
    "opc3": {"openmm_xml": "amber/opc3_standard.xml", "requires_extra_particles": False, "notes": "3-site OPC family; pairs with ff19SB and ff14SB."},
    "tip3p": {"openmm_xml": "amber/tip3p_standard.xml", "requires_extra_particles": False, "notes": "Legacy 3-site water; default for ff14SB."},
    "spce": {"openmm_xml": "amber/spce_standard.xml", "requires_extra_particles": False, "notes": "Required for ff15ipq."},
    "tip4pew": {"openmm_xml": "amber/tip4pew_standard.xml", "requires_extra_particles": True, "notes": "4-site Ewald-tuned water (requires extra particles)."},
    "tip3pfb": {"openmm_xml": "amber/tip3pfb_standard.xml", "requires_extra_particles": False, "notes": "ForceBalance 3-site water; pairs with fb15."},
    "tip4pfb": {"openmm_xml": "amber/tip4pfb_standard.xml", "requires_extra_particles": True, "notes": "ForceBalance 4-site water (requires extra particles)."},
}

_WATER_ALIASES: dict[str, str] = {
    **{k.lower(): k for k in WATER_FORCEFIELDS},
    "spc/e": "spce", "tip4p-ew": "tip4pew", "tip3p-fb": "tip3pfb", "tip4p-fb": "tip4pfb",
}

IMPLICIT_SOLVENT_MODELS: dict[str, str] = {
    "hct": "implicit/hct.xml", "obc1": "implicit/obc1.xml", "obc2": "implicit/obc2.xml",
    "gbn": "implicit/gbn.xml", "gbn2": "implicit/gbn2.xml",
}

_IMPLICIT_ALIASES: dict[str, str] = {
    **{k.lower(): k for k in IMPLICIT_SOLVENT_MODELS},
    "gbneck": "gbn", "gbneck2": "gbn2", "obc": "obc2",
    "igb1": "hct", "igb2": "obc1", "igb5": "obc2", "igb7": "gbn", "igb8": "gbn2",
}

_PHOSAA_XML: dict[str, str] = {
    "phosaa19SB": "amber/phosaa19SB.xml", "phosaa14SB": "amber/phosaa14SB.xml", "phosfb18": "amber/phosfb18.xml",
}

UNBONDED_DISULFIDE_ANGSTROM = 2.5
METAL_SULFUR_ANGSTROM = 3.5
DISULFIDE_METAL_ELEMENTS = frozenset({"ZN", "FE", "CU", "NI", "CO", "MN", "CD", "HG", "PT", "AU", "AG", "MO", "W"})
_SOLVENT_RESNAMES = frozenset({"HOH", "WAT", "TIP", "TIP3", "TIP4", "OPC", "SOL"})
_CYS_RESNAMES = frozenset({"CYS", "CYX", "CYM"})
_ACE_REQUIRED_HEAVY = frozenset({"C", "O", "CH3"})


def _issue(code: str, message: str, next_action: str | None = None) -> dict[str, str]:
    return {"code": code, "message": message, "next_action": next_action or get_guardrail_action(code)}


def _protein_ffs_for_water(water: str) -> tuple[list[str], list[str]]:
    rec = [k for k, e in PROTEIN_FORCEFIELDS.items() if e["status"] != "obsolete" and water not in e["blocked_waters"] and water in e["recommended_waters"]]
    acc = [k for k, e in PROTEIN_FORCEFIELDS.items() if e["status"] != "obsolete" and water not in e["blocked_waters"] and water in e["acceptable_waters"]]
    return rec, acc


def evaluate_forcefield_compatibility(
    protein_ff: str, *, water_model: str | None = None, implicit_solvent: str | None = None,
    has_phospho_ptm: bool = False, for_production: bool = True,
) -> dict[str, Any]:
    """Validate protein force-field, solvent model, and phospho PTM compatibility."""
    raw_ff = (protein_ff or "").strip()
    canon_ff = _PROTEIN_ALIASES.get(raw_ff.lower()) if raw_ff else None
    raw_water = water_model.strip() if isinstance(water_model, str) and water_model.strip() else None
    canon_water = _WATER_ALIASES.get(raw_water.lower()) if raw_water is not None else None
    raw_impl = implicit_solvent.strip() if isinstance(implicit_solvent, str) and implicit_solvent.strip() else None
    canon_impl = _IMPLICIT_ALIASES.get(raw_impl.lower()) if raw_impl is not None else None
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []

    def _finalize(xmls: list[str]) -> dict[str, Any]:
        if errors:
            verdict, primary, resolved = "blocked", errors[0], []
        elif warnings:
            verdict, primary, resolved = "acceptable", warnings[0], list(dict.fromkeys(xmls))
        else:
            verdict, primary, resolved = "recommended", _issue("ok", "Force-field and solvent pairing is recommended."), list(dict.fromkeys(xmls))
        return {
            "ok": not errors, "verdict": verdict, "code": primary["code"], "next_action": primary["next_action"],
            "protein_ff": canon_ff or raw_ff, "water_model": canon_water or raw_water,
            "implicit_solvent": canon_impl or raw_impl, "openmm_xml": resolved, "warnings": warnings, "errors": errors,
        }

    if canon_ff is None:
        errors.append(_issue("ff_unknown", f"Unknown protein force field {protein_ff!r}. Supported: {sorted(PROTEIN_FORCEFIELDS)}."))
        return _finalize([])

    entry = PROTEIN_FORCEFIELDS[canon_ff]
    if entry["status"] == "obsolete":
        errors.append(_issue("ff_obsolete", f"Force field {canon_ff!r} is obsolete per Amber25 manual section 3.12.", "Use protein_ff='ff19SB' (with opc) or protein_ff='ff14SB' (with tip3p)."))
        return _finalize([])

    if raw_water is not None and raw_impl is not None:
        errors.append(_issue("ff_implicit_conflict", f"Conflicting solvent settings: water_model={raw_water!r} and implicit_solvent={raw_impl!r}."))
    if raw_water is not None and canon_water is None:
        errors.append(_issue("ff_water_unknown", f"Unknown water model {raw_water!r}. Supported: {sorted(WATER_FORCEFIELDS)}."))
    if raw_impl is not None and canon_impl is None:
        errors.append(_issue("ff_implicit_model_unsupported", f"Unsupported implicit-solvent model {raw_impl!r}. Supported: {sorted(IMPLICIT_SOLVENT_MODELS)}."))
    if for_production and raw_water is None and raw_impl is None:
        errors.append(_issue("vacuum_production_disallowed", f"Vacuum production MD is disallowed for {canon_ff!r}; specify water_model or implicit_solvent."))

    if has_phospho_ptm and (canon_ff in {"ff14SB", "ff14SBonlysc"} or entry["phosaa"] not in _PHOSAA_XML):
        errors.append(_issue(
            "ff_phospho_xml_incompatible",
            f"{canon_ff} cannot safely load phosphorylated residue XMLs in openmmforcefields (phosaa={entry['phosaa']!r}); switch to ff19SB + phosaa19SB.",
            "Switch to protein_ff='ff19SB' with water_model='opc' (loads amber/phosaa19SB.xml).",
        ))

    if canon_water is not None and raw_impl is None:
        rec_waters = entry["recommended_waters"]
        rec_w = rec_waters[0] if rec_waters else ""
        if entry["status"] == "supported_implicit":
            warnings.append(_issue("ff_pairing_acceptable", f"{canon_ff} is tuned for implicit solvent; explicit water {canon_water!r} is unusual.", "Prefer implicit_solvent='gbn2' (with water_model=None) for ff14SBonlysc."))
        elif canon_water in entry["blocked_waters"]:
            rec_ffs, acc_ffs = _protein_ffs_for_water(canon_water)
            alt_ffs = rec_ffs or acc_ffs
            exits = [x for x in (f"change water_model to {rec_w!r}" if rec_w else "", f"or keep water_model={canon_water!r} and switch protein_ff to {alt_ffs[0]!r}" if alt_ffs else "") if x]
            errors.append(_issue(
                "ff_water_incompatible",
                f"{canon_ff} + {canon_water} is incompatible per Amber25 recommendations. {canon_ff} recommends {', '.join(rec_waters) or '(see manual)'}.",
                ("; ".join(exits) + ".") if exits else None,
            ))
        elif canon_water in entry["acceptable_waters"] or canon_water not in rec_waters:
            msg = f"{canon_ff} + {canon_water} is acceptable but not preferred; recommended: {', '.join(rec_waters)}." if canon_water in entry["acceptable_waters"] else f"{canon_ff} + {canon_water} is not an enumerated recommended pairing."
            warnings.append(_issue("ff_pairing_acceptable", msg, f"Prefer water_model={rec_w!r} for production runs." if rec_w else None))

    if canon_impl is not None and raw_water is None and entry["status"] != "supported_implicit":
        variant = entry["implicit_variant"] or "ff14SBonlysc"
        warnings.append(_issue("ff_implicit_recommended_variant", f"{canon_ff} with implicit solvent {canon_impl} is allowed, but {variant} is recommended for GB runs.", f"Consider protein_ff={variant!r} with implicit_solvent={canon_impl!r}."))

    xmls = list(entry["openmm_xml"])
    if has_phospho_ptm and entry["phosaa"] in _PHOSAA_XML and not errors:
        xmls.append(_PHOSAA_XML[entry["phosaa"]])
    if canon_water is not None and raw_impl is None:
        xmls.append(WATER_FORCEFIELDS[canon_water]["openmm_xml"])
    if canon_impl is not None and raw_water is None:
        xmls.append(IMPLICIT_SOLVENT_MODELS[canon_impl])
    return _finalize(xmls)


# ---------------------------------------------------------------------------
# Minimal pure-Python PDB parsing helpers (hybrid-36 & 4-char resname safe)
# ---------------------------------------------------------------------------

_PDB_RECORD_PREFIXES = ("ATOM  ", "HETATM", "SSBOND", "HEADER", "REMARK", "TITLE ", "MODEL ", "TER", "END")


def _read_pdb_text(pdb_text_or_path: str | Path) -> str:
    if isinstance(pdb_text_or_path, Path):
        return pdb_text_or_path.read_text(encoding="utf-8")
    text = str(pdb_text_or_path)
    if "\n" in text or "\r" in text:
        return text
    try:
        candidate = Path(text)
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    except OSError:
        pass
    if text.strip().lower().endswith((".pdb", ".ent")) or not text.startswith(_PDB_RECORD_PREFIXES):
        raise FileNotFoundError(text)
    return text


def _maybe_int(value: str) -> int | str:
    stripped = value.strip()
    try:
        return int(stripped)
    except ValueError:
        return stripped


def _norm_resnum_str(value: Any) -> str:
    return str(_maybe_int(str(value)))


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _extract_element(line: str, record: str, atom_name: str, resname: str) -> str:
    if len(line) >= 78 and line[76:78].strip():
        return line[76:78].strip().upper()
    if record == "HETATM" or resname in DISULFIDE_METAL_ELEMENTS:
        alpha = "".join(ch for ch in atom_name if ch.isalpha()).upper()
        if alpha in DISULFIDE_METAL_ELEMENTS:
            return alpha
    return ""


def _parse_pdb_first_model(pdb_text: str) -> tuple[
    list[dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]],
    list[tuple[float, float, float]], list[dict[str, Any]],
]:
    """Parse residues, cysteines, metal coordinates, and SSBOND records from model 1."""
    ordered_residues: list[dict[str, Any]] = []
    residue_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    metals: list[tuple[float, float, float]] = []
    ssbond_records: list[dict[str, Any]] = []

    for line in pdb_text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("SSBOND") and len(line) >= 35:
            c1, r1, i1 = line[15:16].strip(), line[17:21].strip(), line[21:22].strip()
            c2, r2, i2 = line[29:30].strip(), line[31:35].strip(), line[35:36].strip() if len(line) >= 36 else ""
            if r1 and r2:
                r1_n, r2_n = _norm_resnum_str(r1), _norm_resnum_str(r2)
                ssbond_records.append({
                    "cys1": {"chain": c1, "resnum": _maybe_int(r1_n), "resnum_str": r1_n, "icode": i1},
                    "cys2": {"chain": c2, "resnum": _maybe_int(r2_n), "resnum_str": r2_n, "icode": i2},
                })
            continue
        if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
            continue

        record, atom_name, altloc = line[:6].strip(), line[12:16].strip().upper(), line[16:17].strip().upper()
        resname, chain, resnum_raw, icode = line[17:21].strip().upper(), line[21:22].strip(), line[22:26].strip(), line[26:27].strip()
        if not resnum_raw:
            continue
        resnum_str = _norm_resnum_str(resnum_raw)
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue

        if _extract_element(line, record, atom_name, resname) in DISULFIDE_METAL_ELEMENTS:
            metals.append(xyz)

        key = (chain, resnum_str, icode)
        res = residue_map.get(key)
        if res is None:
            res = {
                "key": key, "chain": chain, "resnum": _maybe_int(resnum_str), "resnum_str": resnum_str,
                "icode": icode, "resname": resname, "atoms": set(), "sg_xyz": None, "sg_altloc": None,
            }
            residue_map[key] = res
            ordered_residues.append(res)
        res["atoms"].add(atom_name)
        if atom_name == "SG" and resname in _CYS_RESNAMES and (
            res["sg_xyz"] is None or (res["sg_altloc"] not in ("", "A") and altloc in ("", "A"))
        ):
            res["sg_xyz"], res["sg_altloc"] = xyz, altloc

    return ordered_residues, {k: v for k, v in residue_map.items() if v["resname"] in _CYS_RESNAMES}, metals, ssbond_records


# ---------------------------------------------------------------------------
# Disulfide bond & sulfur chemistry audit
# ---------------------------------------------------------------------------

def _extract_declared_endpoint(pair: dict[str, Any], number: int) -> tuple[str, str, str | None]:
    cys_key, res_key = f"cys{number}", f"residue_{'a' if number == 1 else 'b'}"
    if pair.get(cys_key) is not None:
        end = pair[cys_key]
        if not isinstance(end, dict):
            raise ValueError(f"Disulfide endpoint {cys_key!r} must be a dict.")
        chain, resnum, icode = end.get("chain", ""), end.get("resnum"), end.get("icode")
    elif pair.get(res_key) is not None:
        end = pair[res_key]
        if not isinstance(end, dict):
            raise ValueError(f"Disulfide endpoint {res_key!r} must be a dict.")
        chain, resnum, icode = end.get("chain_id", ""), end.get("residue_number"), end.get("icode")
    else:
        chain, resnum, icode = pair.get(f"chain{number}", ""), pair.get(f"resnum{number}"), pair.get(f"icode{number}")
    if resnum is None or isinstance(resnum, bool) or not _norm_resnum_str(resnum):
        raise ValueError(f"Missing or invalid residue number for disulfide endpoint {number}: {pair!r}")
    return str(chain or "").strip(), _norm_resnum_str(resnum), None if icode is None else str(icode).strip()


def _format_site(key: tuple[str, str, str], resname: str = "") -> str:
    prefix = f"{key[0]}:{key[1]}{key[2]}"
    return f"{prefix} {resname}".strip() if resname else prefix


def _pair_record(
    k1: tuple[str, str, str], k2: tuple[str, str, str], *,
    form_bond: bool = True, source: str | None = None, distance_angstrom: float | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "cys1": {"chain": k1[0], "resnum": _maybe_int(k1[1]), "icode": k1[2]},
        "cys2": {"chain": k2[0], "resnum": _maybe_int(k2[1]), "icode": k2[2]},
        "form_bond": form_bond,
    }
    if source is not None:
        rec["source"] = source
    if distance_angstrom is not None:
        rec["distance_angstrom"] = distance_angstrom
    return rec


def audit_pdb_disulfides(
    pdb_text_or_path: str | Path, *, declared_pairs: list[dict[str, Any]] | None = None,
    unbonded_cutoff_angstrom: float = UNBONDED_DISULFIDE_ANGSTROM,
) -> dict[str, Any]:
    """Audit PDB SSBOND records, declared disulfide plans, sulfur chemistry, and close unbonded SG-SG pairs."""
    _, cys_map, metals, ssbond_raw = _parse_pdb_first_model(_read_pdb_text(pdb_text_or_path))
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    chemistry_errors: list[str] = []

    ssbond_pairs, ssbond_raw_pairs = [], []
    ssbond_keys: set[frozenset[tuple[str, str, str]]] = set()
    for rec in ssbond_raw:
        e1, e2 = rec["cys1"], rec["cys2"]
        k1, k2 = (e1["chain"], e1["resnum_str"], e1["icode"]), (e2["chain"], e2["resnum_str"], e2["icode"])
        ssbond_raw_pairs.append((k1, k2))
        if k1 != k2:
            ssbond_keys.add(frozenset({k1, k2}))
        p1 = cys_map[k1]["sg_xyz"] if k1 in cys_map else None
        p2 = cys_map[k2]["sg_xyz"] if k2 in cys_map else None
        d = round(_dist3(p1, p2), 3) if p1 is not None and p2 is not None else None
        ssbond_pairs.append(_pair_record(k1, k2, form_bond=True, source="pdb_ssbond", distance_angstrom=d))

    normalized_declared, reduced_pairs = [], []
    active_declared_keys: set[frozenset[tuple[str, str, str]]] = set()
    reduced_keys: set[frozenset[tuple[str, str, str]]] = set()
    declared_partners: dict[tuple[str, str, str], tuple[str, str, str]] = {}

    def _has_conflict(
        k1: tuple[str, str, str], k2: tuple[str, str, str],
        partner_maps: tuple[tuple[dict[tuple[str, str, str], tuple[str, str, str]], str], ...],
    ) -> bool:
        conflict = False
        for a, b in ((k1, k2), (k2, k1)):
            for pmap, label in partner_maps:
                prev = pmap.get(a)
                if prev is not None and prev != b:
                    errors.append(_issue("disulfide_plan_conflict", f"Cysteine {_format_site(a)} has conflicting {label} partners: {_format_site(prev)} and {_format_site(b)}."))
                    conflict = True
        return conflict

    if declared_pairs is not None:
        if not isinstance(declared_pairs, list):
            errors.append(_issue("disulfide_plan_conflict", f"declared_pairs must be a list of dicts, got {type(declared_pairs).__name__}."))
            iterable_pairs: list[dict[str, Any]] = []
        else:
            iterable_pairs = declared_pairs

        for idx, pair in enumerate(iterable_pairs):
            if not isinstance(pair, dict):
                errors.append(_issue("disulfide_plan_conflict", f"declared_pairs[{idx}] must be a dict, got {type(pair).__name__}."))
                continue
            form_bond = pair.get("form_bond", True)
            if not isinstance(form_bond, bool):
                errors.append(_issue("disulfide_plan_conflict", f"declared_pairs[{idx}].form_bond must be a bool, got {form_bond!r}."))
                continue
            try:
                ep1, ep2 = _extract_declared_endpoint(pair, 1), _extract_declared_endpoint(pair, 2)
            except ValueError as exc:
                errors.append(_issue("disulfide_plan_conflict", str(exc)))
                continue

            resolved: list[tuple[str, str, str]] = []
            for chain, resnum_str, icode in (ep1, ep2):
                matches = [k for k, r in cys_map.items() if r["chain"] == chain and r["resnum_str"] == resnum_str and (icode is None or r["icode"] == icode)]
                if len(matches) != 1:
                    errors.append(_issue("disulfide_site_not_found", f"Disulfide site {chain}:{resnum_str}:{icode!r} matched {len(matches)} cysteine residue(s)."))
                else:
                    resolved.append(matches[0])
            if len(resolved) != 2:
                continue

            k1, k2 = resolved
            if k1 == k2:
                errors.append(_issue("disulfide_plan_conflict", f"A disulfide cannot bond cysteine {_format_site(k1)} to itself."))
                continue
            pair_key = frozenset({k1, k2})
            rec = _pair_record(k1, k2, form_bond=form_bond, source="declared")
            normalized_declared.append(rec)
            if not form_bond:
                if pair_key in active_declared_keys:
                    errors.append(_issue("disulfide_plan_conflict", f"Pair {_format_site(k1)} - {_format_site(k2)} is declared both bonded and reduced."))
                reduced_keys.add(pair_key)
                reduced_pairs.append(rec)
                continue
            if pair_key in reduced_keys:
                errors.append(_issue("disulfide_plan_conflict", f"Pair {_format_site(k1)} - {_format_site(k2)} is declared both bonded and reduced."))
                continue
            if not _has_conflict(k1, k2, ((declared_partners, "declared"),)):
                declared_partners[k1], declared_partners[k2] = k2, k1
                active_declared_keys.add(pair_key)

    # Validate active native SSBOND records (even when declared_pairs=None) unless overridden with form_bond=False
    active_ssbond_keys: set[frozenset[tuple[str, str, str]]] = set()
    ssbond_partners: dict[tuple[str, str, str], tuple[str, str, str]] = {}
    for k1, k2 in ssbond_raw_pairs:
        if k1 == k2:
            errors.append(_issue("disulfide_plan_conflict", f"Native SSBOND cannot bond cysteine {_format_site(k1)} to itself."))
            continue
        pair_key = frozenset({k1, k2})
        if pair_key in reduced_keys:
            continue
        missing_ep = [k for k in (k1, k2) if k not in cys_map]
        for k in missing_ep:
            errors.append(_issue("disulfide_site_not_found", f"Native SSBOND site {_format_site(k)} matched 0 cysteine residue(s)."))
        if missing_ep:
            continue
        if not _has_conflict(k1, k2, ((ssbond_partners, "native SSBOND"), (declared_partners, "declared vs native SSBOND"))):
            ssbond_partners[k1], ssbond_partners[k2] = k2, k1
            active_ssbond_keys.add(pair_key)

    effective_bonded_keys = active_ssbond_keys | active_declared_keys
    bonded_neighbors: dict[tuple[str, str, str], set[tuple[str, str, str]]] = {}
    for pair_key in effective_bonded_keys:
        a, b = tuple(pair_key)
        bonded_neighbors.setdefault(a, set()).add(b)
        bonded_neighbors.setdefault(b, set()).add(a)

    if declared_pairs is not None:
        for pair_key in sorted(ssbond_keys, key=lambda pk: sorted(pk)):
            if pair_key not in active_declared_keys and pair_key not in reduced_keys:
                a, b = sorted(pair_key)
                errors.append(_issue("detected_disulfides_suppressed", f"Native SSBOND {_format_site(a)} - {_format_site(b)} was omitted from declared_pairs without form_bond=false."))

    # Unified sulfur chemistry audit (deduplicated per cysteine across native SSBOND + declared pairs)
    unbonded_cyx_messages: list[str] = []
    for key in sorted(cys_map):
        res = cys_map[key]
        resname, has_sg, has_hg = res["resname"], "SG" in res["atoms"], "HG" in res["atoms"]
        count, label = len(bonded_neighbors.get(key, set())), _format_site(key, res["resname"])

        def _chem_err(msg: str) -> None:
            chemistry_errors.append(msg)
            errors.append(_issue("disulfide_sulfur_chemistry_error", msg))

        if count > 0 and not has_sg:
            _chem_err(f"{label}: missing SG atom for bonded disulfide.")
        if resname == "CYM" and count > 0:
            _chem_err(f"{label}: anionic CYM cannot be bonded in a disulfide (partners={count}).")
        if resname == "CYX" and has_hg:
            _chem_err(f"{label}: CYX carries thiol HG atom; oxidized cysteines must not have HG.")
        elif count > 0 and has_hg:
            _chem_err(f"{label}: bonded disulfide cysteine still carries thiol HG atom.")
        if count > 1:
            _chem_err(f"{label}: cysteine participates in {count} conflicting disulfide bonds.")
        if resname == "CYX" and count == 0:
            unbonded_cyx_messages.append(f"{label}: CYX has no disulfide partner (SG-SG partners=0).")

    close_unbonded: list[dict[str, Any]] = []
    sulfur_keys = sorted(k for k, v in cys_map.items() if v["sg_xyz"] is not None)
    for idx, k1 in enumerate(sulfur_keys):
        p1 = cys_map[k1]["sg_xyz"]
        for k2 in sulfur_keys[idx + 1 :]:
            pair_key = frozenset({k1, k2})
            if pair_key in effective_bonded_keys or pair_key in reduced_keys:
                continue
            p2 = cys_map[k2]["sg_xyz"]
            if abs(p1[0] - p2[0]) >= unbonded_cutoff_angstrom:
                continue
            dist = _dist3(p1, p2)
            if dist >= unbonded_cutoff_angstrom or any(_dist3(m, p1) <= METAL_SULFUR_ANGSTROM and _dist3(m, p2) <= METAL_SULFUR_ANGSTROM for m in metals):
                continue
            dist_r = round(dist, 3)
            close_unbonded.append(_pair_record(k1, k2, form_bond=False, source="close_unbonded", distance_angstrom=dist_r))
            errors.append(_issue("unbonded_disulfide_geometry", f"{_format_site(k1, cys_map[k1]['resname'])} - {_format_site(k2, cys_map[k2]['resname'])}: SG-SG {dist_r:.3f} A (< {unbonded_cutoff_angstrom} A) with no S-S bond."))

    for msg in unbonded_cyx_messages:
        chemistry_errors.append(msg)
        errors.append(_issue("disulfide_sulfur_chemistry_error", msg))

    primary = errors[0] if errors else _issue("ok", "Disulfide audit passed.")
    return {
        "ok": not errors, "code": primary["code"], "next_action": primary["next_action"],
        "declared_pairs": normalized_declared, "ssbond_pairs": ssbond_pairs,
        "reduced_pairs": reduced_pairs, "close_unbonded_pairs": close_unbonded,
        "chemistry_errors": chemistry_errors, "errors": errors, "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Terminal cap & formal charge conservation audits
# ---------------------------------------------------------------------------

def audit_terminal_caps(
    pdb_text_or_path: str | Path, *, native_termini: dict[str, dict[str, bool]] | None = None,
) -> dict[str, Any]:
    """Audit ACE/NME terminal caps for required heavy atoms and native-terminus conflicts."""
    ordered_residues, _, _, _ = _parse_pdb_first_model(_read_pdb_text(pdb_text_or_path))
    by_chain: dict[str, list[dict[str, Any]]] = {}
    for res in ordered_residues:
        if res["resname"] not in _SOLVENT_RESNAMES:
            by_chain.setdefault(res["chain"], []).append(res)

    caps_found: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for chain, residues in by_chain.items():
        chain_native = (native_termini or {}).get(chain, {})
        for idx, res in enumerate(residues):
            resname = res["resname"]
            if resname not in {"ACE", "NME"}:
                continue
            atoms = res["atoms"]
            if resname == "ACE":
                terminus, missing = "n", sorted(_ACE_REQUIRED_HEAVY - atoms)
                if chain_native.get("n_native") is True and idx == 0:
                    errors.append(_issue("terminal_cap_on_native_terminus", f"Chain {chain or '?'} residue ACE {res['resnum']}{res['icode']} sits on a native N-terminus."))
            else:
                terminus = "c"
                missing = [atom for atom, present in (("N", "N" in atoms), ("C|CH3", bool(atoms & {"C", "CH3"}))) if not present]
                if chain_native.get("c_native") is True and idx == len(residues) - 1:
                    errors.append(_issue("terminal_cap_on_native_terminus", f"Chain {chain or '?'} residue NME {res['resnum']}{res['icode']} sits on a native C-terminus."))
            if missing:
                errors.append(_issue("terminal_cap_missing_atoms", f"Chain {chain or '?'} terminal cap {resname} {res['resnum']}{res['icode']} is missing required heavy atom(s): {', '.join(missing)}."))
            caps_found.append({"chain": chain, "resnum": res["resnum"], "icode": res["icode"], "resname": resname, "terminus": terminus, "atoms": sorted(atoms), "missing_atoms": missing})

    primary = errors[0] if errors else _issue("ok", "Terminal cap audit passed.")
    return {"ok": not errors, "code": primary["code"], "next_action": primary["next_action"], "caps_found": caps_found, "errors": errors, "warnings": []}


def audit_formal_charge_conservation(
    partial_charges: Sequence[float], expected_formal_charge: float, *,
    tolerance: float = 1e-4, label: str = "ligand",
) -> dict[str, Any]:
    """Verify partial charges are non-empty, finite, and sum to expected formal charge."""
    def _invalid(atom_count: int = 0, expected_q: float | None = None, tol_val: float | None = tolerance) -> dict[str, Any]:
        return {
            "ok": False, "code": "charge_array_invalid", "next_action": get_guardrail_action("charge_array_invalid"),
            "label": label, "atom_count": atom_count, "charge_sum_e": None,
            "expected_formal_charge_e": expected_q, "delta_e": None, "tolerance_e": tol_val,
        }

    if isinstance(expected_formal_charge, bool) or isinstance(tolerance, bool):
        return _invalid()
    try:
        expected_q, tol = float(expected_formal_charge), float(tolerance)
    except (TypeError, ValueError):
        return _invalid()
    if not math.isfinite(expected_q) or not math.isfinite(tol) or tol < 0.0:
        return _invalid(expected_q=expected_q if math.isfinite(expected_q) else None, tol_val=tol if math.isfinite(tol) else None)
    try:
        raw_items = [] if isinstance(partial_charges, (str, bytes)) else list(partial_charges)
    except TypeError:
        raw_items = []
    if not raw_items:
        return _invalid(expected_q=expected_q, tol_val=tol)

    charges: list[float] = []
    for item in raw_items:
        try:
            q = math.nan if isinstance(item, bool) else float(item)
        except (TypeError, ValueError):
            q = math.nan
        if not math.isfinite(q):
            return _invalid(atom_count=len(raw_items), expected_q=expected_q, tol_val=tol)
        charges.append(q)

    charge_sum = float(math.fsum(charges))
    delta = abs(charge_sum - expected_q)
    ok = delta <= tol
    code = "ok" if ok else "charge_conservation_failed"
    return {
        "ok": ok, "code": code, "next_action": get_guardrail_action(code), "label": label,
        "atom_count": len(charges), "charge_sum_e": charge_sum,
        "expected_formal_charge_e": expected_q, "delta_e": delta, "tolerance_e": tol,
    }


def audit_all_provisional_bundles(tolerance: float = 1e-4) -> dict[str, Any]:
    """Audit formal charge conservation across all registered provisional parameter bundles."""
    from .parameter_bundles import CROSSLINKER_PARAMETER_BUNDLES, audit_bundle_charge_conservation

    passed_bundles: list[str] = []
    failed_bundles: list[dict[str, Any]] = []
    results: dict[str, Any] = {}
    for bundle_id in CROSSLINKER_PARAMETER_BUNDLES:
        res = audit_bundle_charge_conservation(bundle_id, tol=tolerance)
        results[bundle_id] = res
        (passed_bundles.append(bundle_id) if res.get("passed") else failed_bundles.append(res))
    return {"ok": not failed_bundles, "bundle_count": len(CROSSLINKER_PARAMETER_BUNDLES), "passed_bundles": passed_bundles, "failed_bundles": failed_bundles, "results": results}


__all__ = [
    "DISULFIDE_METAL_ELEMENTS", "IMPLICIT_SOLVENT_MODELS", "METAL_SULFUR_ANGSTROM",
    "PROTEIN_FORCEFIELDS", "UNBONDED_DISULFIDE_ANGSTROM", "WATER_FORCEFIELDS",
    "audit_all_provisional_bundles", "audit_formal_charge_conservation",
    "audit_pdb_disulfides", "audit_terminal_caps", "evaluate_forcefield_compatibility",
]

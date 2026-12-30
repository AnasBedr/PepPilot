"""Strict notation and connectivity checks shared by opt-in single-site scans."""

from __future__ import annotations

import math
import re

from ..chemistry.notation import CompiledPeptide, parse_notation

RING = "head_to_tail_cyclic"


def validate_chain(x: CompiledPeptide) -> str:
    links = x.chemical_spec["connections"]
    simple = (x.topology_class == "linear" and not links) or (
        x.topology_class == RING
        and len(links) == 1
        and links[0].get("connection_id") == f"head_to_tail_1_{x.length}"
    )
    if not simple or x.chemical_spec.get("components") or x.length < 2:
        raise ValueError(
            "Expected a linear peptide or simple head-to-tail ring without other links"
        )
    if not x.rdkit_verified or not x.isomeric_smiles:
        raise ValueError("Single edits require a verified isomeric graph")
    return x.isomeric_smiles


def compile_chain(text: str, pH: float) -> CompiledPeptide:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a peptide notation string")
    if (
        isinstance(pH, bool)
        or not isinstance(pH, (int, float))
        or not math.isfinite(pH)
    ):
        raise ValueError("pH must be finite")
    text = text.strip()
    if "$" in text:
        poly, conn, *extra = text.split("$")
        block = re.fullmatch(r"(PEPTIDE[0-9]+)\{([^{}|]+)\}", poly)
        if (
            not block
            or any(
                not re.fullmatch(r"(?:\[[^\[\]]+\]|[^\[\]]+)", token.strip())
                for token in block[2].split(".")
            )
            or len(extra) > 3
            or (len(extra) == 3 and extra[2].strip() not in {"", "V2.0"})
            or any(t.strip() for t in extra[:2])
        ):
            raise ValueError("Expected a single unannotated HELM peptide")
        if conn.strip():
            parts = [w.strip() for w in conn.split(",")]
            if len(parts) != 3 or parts[:2] != [block[1], block[1]]:
                raise ValueError("Invalid HELM closure")
            n = len(block[2].split("."))
            if parts[2] not in {f"1:R1-{n}:R2", f"{n}:R2-1:R1"}:
                raise ValueError("Expected a single N-to-C backbone closure")
    else:
        body = (
            text[6:-1]
            if text.lower().startswith("cyclo(") and text.endswith(")")
            else text
        )
        if (
            "@" in text
            or "." in text
            or any(not part.strip() for part in body.split("-"))
        ):
            raise ValueError(
                "Expected a single chain with no empty residues or extra components"
            )
    x = parse_notation(text, pH=pH, verify_rdkit=True)
    validate_chain(x)
    # The legacy parser recognizes a closure even if its R1/R2 ends are
    # reversed. Never drop an extra connection when rebuilding a single edit.
    anchors = [(m.index, port) for m in x.monomers for _, port in m.anchors]
    if anchors and (
        anchors != [(1, 1), (x.length, 2)] or text.lower().startswith("cyclo(")
    ):
        raise ValueError("Unexpected attachment sites for a simple chain")
    return x

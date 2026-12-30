"""One-residue edits for linear and simply head-to-tail connected peptides.

Positions are always 1-based in the input. Canonicalizing a rotation is for
selection only. The returned compounds keep the input register and end caps.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from functools import lru_cache
from itertools import pairwise, zip_longest
from typing import NamedTuple

from ..chemistry.notation import (
    CANONICAL_AA,
    NNAA_MONOMERS,
    PEPTOID_MONOMERS,
    CompiledPeptide,
    MonomerToken,
    parse_notation,
)
from .cyclic_nme import Structure, morgan_counts, normalized_counts

EDIT_TYPES = ("canonical", "d_inversion", "n_methyl", "nnaa")
EDIT_MODES = ("residue_pairs", "morgan3")
RING = "head_to_tail_cyclic"
_DEFAULT_NNAA = {
    "M": "Nle",
    "F": "Cha",
    "W": "Nal",
    "A": "Aib",
    "G": "Aib",
    "S": "Aib",
    "K": "Orn",
}
_STRATEGY = {
    "canonical": "canonical_point_mutant",
    "d_inversion": "d_enantiomer_scan",
    "n_methyl": "n_methyl_scan",
    "nnaa": "nnaa_bioisostere",
}


class Edit(NamedTuple):
    product: CompiledPeptide
    kind: str
    sites: list[int]
    target: str

    @property
    def strategy(self) -> str:
        if self.kind == "nnaa" and self.target == "Aib":
            return "helix_turn_constraint"
        return _STRATEGY[self.kind]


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
            or any(not s.strip() for s in block[2].split("."))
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


def _code(m: MonomerToken) -> str:
    # Both spellings denote exactly the same graph in the compiler.
    return "meG" if m.nnaa_code == "Sar" else m.raw


def sequence(x: CompiledPeptide) -> tuple:
    context = (x.topology_class, x.n_terminus, x.c_terminus)
    return (context, tuple(_code(m) for m in x.monomers))


@lru_cache(maxsize=8192)
def edit_distance(a: tuple, b: tuple) -> int | None:
    """Minimum number of changed tokens. Never rotate a linear chain."""
    (context, s), (other, t) = a, b
    if context != other or len(s) != len(t):
        return None
    shifts = range(len(t)) if context[0] == RING else (0,)
    return min(sum(x != y for x, y in zip(s, t[k:] + t[:k])) for k in shifts)


@lru_cache(maxsize=4096)
def edit_structure(notation: str, pH: float, mode: str) -> Structure:
    x = compile_chain(notation, pH)
    g = validate_chain(x)
    seq = sequence(x)
    if mode == "residue_pairs":
        tokens = seq[1]
        if x.topology_class == RING:
            tokens = (*tokens, tokens[0])
        else:
            tokens = ("N:" + x.n_terminus, *tokens, "C:" + x.c_terminus)
        counts = Counter(pairwise(tokens))
    elif mode == "morgan3":
        counts = morgan_counts(g)
    else:
        raise ValueError("Unknown single-edit feature mode")
    return Structure(g, seq, normalized_counts(counts))


def _checked(items, allowed, label):
    if (
        not isinstance(items, (tuple, list))
        or not items
        or any(not isinstance(k, str) or k not in allowed for k in items)
        or len(set(items)) != len(items)
    ):
        raise ValueError(f"{label} must contain distinct supported names")
    return tuple(sorted(items))


def _changes(
    m: MonomerToken, kinds: tuple, aas: str, targets: tuple | None, free_first: bool
) -> Iterator[tuple[str, str]]:
    if m.nnaa_code in (None, "Sar"):
        prefix = "me" if m.n_methyl or m.nnaa_code == "Sar" else ""
        if "canonical" in kinds:
            for aa in aas:
                if aa == m.base_aa or (aa == "P" and prefix):
                    continue
                d = "d" if m.stereo == "D" and aa != "G" else ""
                yield "canonical", prefix + d + aa
        if "d_inversion" in kinds and m.stereo == "L":
            yield "d_inversion", prefix + "d" + m.base_aa
    # A free terminal amine is not a backbone amide.
    if (
        "n_methyl" in kinds
        and not free_first
        and not m.n_methyl
        and m.base_aa != "P"
        and m.nnaa_code not in PEPTOID_MONOMERS
    ):
        yield "n_methyl", "me" + m.raw
    if "nnaa" in kinds and not m.n_methyl and m.stereo != "D" and m.nnaa_code != "Sar":
        if targets is None:
            default = _DEFAULT_NNAA.get(m.base_aa) if m.nnaa_code is None else None
            targets = (default,) if default else ()
        for target in targets:
            if target != m.raw:
                yield "nnaa", target


def _notation(x: CompiledPeptide, tokens: list[str]) -> str:
    chain = "-".join(tokens)
    if x.topology_class == RING:
        return f"cyclo({chain})"
    start = {"acetylated": "ac-", "chloroacetylated": "clac-", "free": ""}[x.n_terminus]
    return start + chain + ("-nh2" if x.c_terminus == "primary_amide" else "")


def generate(
    x: CompiledPeptide,
    *,
    pH: float,
    fixed: list[int] | None,
    limit: int,
    edit_types: list[str] | None,
    canonical_subset: str | None,
    nnaa_subset: list[str] | None,
    enabled: dict[str, bool],
) -> tuple[list[Edit], dict]:
    if type(limit) is not int or limit < 1:
        raise ValueError("max_candidates must be a positive integer")
    if fixed is not None and (
        not isinstance(fixed, (list, tuple))
        or any(type(i) is not int or not 1 <= i <= x.length for i in fixed)
    ):
        raise ValueError(f"fixed_positions must be integer sites within 1..{x.length}")
    if any(type(v) is not bool for v in enabled.values()):
        raise ValueError("Expected boolean edit flags")
    requested = (
        EDIT_TYPES
        if edit_types is None
        else _checked(edit_types, EDIT_TYPES, "edit_types")
    )
    kinds = tuple(k for k in EDIT_TYPES if k in requested and enabled[k])
    if not kinds:
        raise ValueError("No edit types enabled")
    if canonical_subset is not None and "canonical" not in kinds:
        raise ValueError("canonical_subset requires canonical edits")
    if nnaa_subset is not None and "nnaa" not in kinds:
        raise ValueError("nnaa_subset requires nnaa edits")
    if canonical_subset is None:
        canonical_subset = "".join(sorted(CANONICAL_AA))
    if not isinstance(canonical_subset, str):
        raise TypeError("Expected a canonical_subset string")
    aas = "".join(_checked(list(canonical_subset), CANONICAL_AA, "canonical_subset"))
    targets = (
        None
        if nnaa_subset is None
        else _checked(nnaa_subset, NNAA_MONOMERS, "nnaa_subset")
    )
    locked = set(fixed or ())
    original = validate_chain(x)
    ring = x.topology_class == RING
    # Canonicalize the register using all residues and locks. Repeated motifs
    # give several equivalent origins; keep every unlocked site for reporting.
    tokens = [m.raw for m in x.monomers]
    context = tuple((_code(m), m.index in locked) for m in x.monomers)
    offsets = range(x.length) if ring else (0,)
    start = min(offsets, key=lambda j: context[j:] + context[:j])
    order = x.monomers[start:] + x.monomers[:start]
    changes = {k: defaultdict(list) for k in kinds}
    for m in order:
        if m.index in locked:
            continue
        free = not ring and m.index == 1 and x.n_terminus == "free"
        for kind, target in _changes(m, kinds, aas, targets, free):
            changes[kind][m.index].append((m.index, target))

    def interleave(by_site):
        # A small cap should not spend all slots on the first editable residue.
        for options in zip_longest(*by_site.values()):
            yield from (choice for choice in options if choice is not None)

    # Round-robin across families. Deduplicate by verified product identity
    # before applying the cap, collecting symmetry-equivalent sites.
    products: dict[str, Edit] = {}
    seen: set[str] = set()
    for row in zip_longest(*(interleave(changes[k]) for k in kinds)):
        for kind, choice in zip(kinds, row):
            if choice is None:
                continue
            site, target = choice
            edited = tokens.copy()
            edited[site - 1] = target
            y = compile_chain(_notation(x, edited), pH)
            g = validate_chain(y)
            if (
                sequence(x)[0] != sequence(y)[0]
                or [m.raw for m in y.monomers] != edited
            ):
                raise ValueError(
                    "Edit changed topology, termini or unexpected residues"
                )
            if g == original:
                continue
            if g not in seen:
                seen.add(g)
                if len(products) < limit:
                    products[g] = Edit(y, kind, [site], target)
            elif g in products:
                old = products[g]
                if site < min(old.sites):
                    # Align the actual edited notation with the representative site.
                    products[g] = Edit(y, kind, old.sites, target)
                if site not in old.sites:
                    old.sites.append(site)
    edits = [products[g] for g in sorted(products)]
    for ed in edits:
        ed.sites.sort()
    return edits, {
        "scan_mode": "single_edit",
        "edit_types": list(kinds),
        "total_unique_candidates": len(seen),
        "max_candidates": limit,
        "truncated": len(seen) > limit,
    }

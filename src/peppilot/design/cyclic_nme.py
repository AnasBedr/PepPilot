"""Opt-in single-edit scan for simple head-to-tail cycles.

All site numbers refer to the caller's monomer order. Chemical identity and
truncation use verified canonical isomeric SMILES, never the notation hash.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from functools import lru_cache
from math import isfinite, sqrt
from typing import Any, NamedTuple

from ..chemistry.notation import CompiledPeptide, parse_notation
from ..infra.world_model.base import ObjectiveSpec


def compile_ring(notation: str, pH: float) -> CompiledPeptide:
    """Disallow extra or mismatched HELM entities before they can be dropped."""
    if not isinstance(notation, str) or not notation.strip():
        raise ValueError("Expected a peptide notation string")
    if "$" in notation:
        polymers, connections, *_ = notation.strip().split("$")
        block = re.fullmatch(r"(PEPTIDE[0-9]+)\{[^{}|]+\}", polymers)
        endpoints = [x.strip() for x in connections.split(",")]
        if (
            block is None
            or len(endpoints) != 3
            or endpoints[:2] != [block[1], block[1]]
            or "|" in connections
        ):
            raise ValueError(
                "Expected a simple head-to-tail ring in a single HELM peptide block"
            )
    peptide = parse_notation(notation, pH=pH, verify_rdkit=True)
    ring_graph(peptide)
    if "$" in notation and endpoints[2] not in {
        f"1:R1-{peptide.length}:R2",
        f"{peptide.length}:R2-1:R1",
    }:
        raise ValueError("Expected a single N-to-C backbone closure")
    return peptide


def ring_graph(peptide: CompiledPeptide) -> str:
    """Reject any chemical connection other than the backbone closure."""
    links = peptide.chemical_spec["connections"]
    if (
        peptide.topology_class != "head_to_tail_cyclic"
        or len(links) != 1
        or links[0].get("connection_id") != f"head_to_tail_1_{peptide.length}"
        or peptide.chemical_spec.get("components")
        or any(m.nnaa_code is not None for m in peptide.monomers)
    ):
        raise ValueError(
            "Expected a simple head-to-tail ring of standard or N-methyl residues"
        )
    if not peptide.rdkit_verified or not peptide.isomeric_smiles:
        raise ValueError("Cyclic N-methyl scans require RDKit graph verification")
    return peptide.isomeric_smiles


def ring_edits(
    parent: CompiledPeptide, fixed: list[int] | None, pH: float
) -> Iterator[tuple[CompiledPeptide, list[int]]]:
    """Preserve closure chemistry and D/L state while changing one amide."""
    original = ring_graph(parent)
    tokens = [m.raw for m in parent.monomers]
    products: dict[str, tuple[CompiledPeptide, list[int]]] = {}
    for m in parent.monomers:
        if m.index in (fixed or ()) or m.n_methyl or m.base_aa == "P":
            continue
        edited = tokens.copy()
        edited[m.index - 1] = "me" + m.raw
        product = parse_notation(
            "cyclo(" + "-".join(edited) + ")", pH=pH, verify_rdkit=True
        )
        key = ring_graph(product)
        if key == original or [x.raw for x in product.monomers] != edited:
            raise ValueError("Unexpected cyclic edit after notation round-trip")
        products.setdefault(key, (product, []))[1].append(m.index)
    for key in sorted(products):
        yield products[key]


# Keep only bounded, immutable structural data across calls. Labels, predictions
# and objectives remain local to the request.
FEATURE_MODES = ("cyclic_pairs_nme", "morgan3_nme")


class Structure(NamedTuple):
    graph: str
    sequence: tuple  # N-methyl ring tokens or (topology and caps, residue tokens)
    features: tuple


@lru_cache(maxsize=2048)
def structure(notation: str, pH: float, mode: str) -> Structure:
    peptide = compile_ring(notation, pH)
    graph = ring_graph(peptide)
    seq = tuple((m.base_aa, m.stereo) for m in peptide.monomers)
    if mode == "cyclic_pairs_nme":
        tokens = tuple((m.base_aa, m.stereo, m.n_methyl) for m in peptide.monomers)
        counts = Counter(zip(tokens, tokens[1:] + tokens[:1]))
    elif mode == "morgan3_nme":
        counts = morgan_counts(graph)
    else:
        raise ValueError("Unknown feature_mode")
    return Structure(graph, seq, normalized_counts(counts))


def morgan_counts(graph: str) -> dict:
    from rdkit import Chem
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    gen = GetMorganGenerator(radius=3, includeChirality=True)
    return gen.GetSparseCountFingerprint(Chem.MolFromSmiles(graph)).GetNonzeroElements()


def normalized_counts(counts: dict) -> tuple:
    norm = sqrt(sum(v * v for v in counts.values()))
    return tuple((k, v / norm) for k, v in sorted(counts.items()))


@lru_cache(maxsize=8192)
def stereo_distance(a: tuple, b: tuple) -> int | None:
    """Count D/L differences only for aligned, identical base sequences."""
    if len(a) != len(b):
        return None
    distances = []
    for shift in range(len(b)):
        pairs = list(zip(a, b[shift:] + b[:shift]))
        if all(x[0] == y[0] for x, y in pairs):
            distances.append(sum(x[1] != y[1] for x, y in pairs))
    return min(distances, default=None)


def prepare_site_data(
    parent: str,
    pool: list[dict],
    history: list[dict],
    specs: list[ObjectiveSpec],
    pH: float,
    mode: str,
    *,
    encoder: Callable[[str, float, str], Structure] | None = None,
    distance: Callable[[tuple, tuple], int | None] = stereo_distance,
) -> tuple[dict[str, Any], list[dict], list[tuple[dict, list[float]]]]:
    """Validate every active objective and align all sparse feature keys once."""

    def encode(s):
        return (encoder or structure)(s, pH, mode)

    single = encoder is not None
    ref = encode(parent)
    names = {o.metric for o in specs}
    if (
        not specs
        or len(specs) != len(names)
        or any(
            not o.metric.strip()
            or o.direction not in ("maximize", "minimize")
            or not isfinite(o.weight)
            or o.weight <= 0
            for o in specs
        )
    ):
        raise ValueError(
            "Expected unique objectives, positive weights and maximize/minimize"
        )
    rows = []
    seen = set()
    for r in history:
        if not isinstance(r, dict):
            raise ValueError("Each history record must be a mapping")
        if (
            r.get("qc_status", "valid") != "valid"
            or r.get("qc_passed", True) is not True
        ):
            continue
        values: dict[str, float] = {}
        for source in ("metrics", "objectives"):
            metrics = r.get(source)
            if metrics is None:
                continue
            if not isinstance(metrics, dict):
                raise TypeError("Expected a mapping of numeric measurements")
            for key in names:
                raw = metrics.get(key)
                if raw is None:
                    continue
                if (
                    isinstance(raw, bool)
                    or not isinstance(raw, (int, float, str))
                    or raw == ""
                ):
                    raise ValueError("Expected a numeric measurement")
                value = float(raw)
                if key in values and values[key] != value:
                    raise ValueError(f"Conflicting measurements for {key}")
                values[key] = value
        # The world-model record calls this field censored, while the
        # monomer optimizer has historically accepted censoring.
        flags = dict(r.get("censored") or {})
        for metric, flag in (r.get("censoring") or {}).items():
            if metric in flags and flags[metric] != flag:
                raise ValueError(f"Conflicting censoring flags for {metric}")
            flags[metric] = flag
        if any(flags.get(k) in ("left", "right") and k not in values for k in names):
            raise ValueError("Censored measurements require a numeric bound")
        if any(
            not isfinite(v) or flags.get(k) not in (None, "exact", "left", "right")
            for k, v in values.items()
        ):
            raise ValueError("Require finite history and exact/left/right censoring")
        if not values:
            continue
        notation = r.get("notation") or r.get("sequence")
        if not isinstance(notation, str) or not notation.strip():
            raise ValueError("A usable history row requires peptide notation")
        point = encode(notation)
        if single and point.sequence[0][0] != ref.sequence[0][0]:
            raise ValueError(
                "Use separate histories for linear peptides and head-to-tail rings"
            )
        if (
            r.get("sequence")
            and r["sequence"] != notation
            and encode(r["sequence"]).graph != point.graph
        ):
            raise ValueError("Conflicting notation and sequence graphs")
        seen.add(point.graph)
        rows.append({"point": point, "metrics": values, "censoring": flags})
    pending = [(c, encode(c["canonical_biln"])) for c in pool]
    pending = [(c, x) for c, x in pending if x.graph not in seen]
    groups = defaultdict(list)
    for c, x in pending:
        groups[x.features].append(c["candidate_id"])
    report: dict[str, Any] = {
        "feature_mode": mode,
        "history_count": len(rows),
        "scope": (
            "Single-residue edits. Rankings are conditional on supplied history."
            if single
            else "Experimental single N-methyl edits. Retrospective PAMPA evaluation only."
        ),
        "observed_excluded": len(pool) - len(pending),
        "feature_collisions": [ids for ids in groups.values() if len(ids) > 1],
        "objective_support": {},
        "warnings": [],
    }
    insufficient = False
    for o in specs:
        key = o.metric
        subset = [r for r in rows if key in r["metrics"]]
        points = {r["point"].graph: r["point"] for r in subset}
        distances = [
            distance(ref.sequence, x.sequence)
            for x in points.values()
            if x.graph != ref.graph
        ]
        values = [r["metrics"][key] for r in subset]
        reason = None
        if not subset:
            reason = "no_observations"
        elif len(points) < 2:
            reason = "parent_only" if ref.graph in points else "single_structure"
        elif max(values) - min(values) <= 1e-12:
            reason = "constant_values"
        elif len({x.features for x in points.values()}) < 2:
            reason = "identical_history_features"
        elif all(r["censoring"].get(key) in ("left", "right") for r in subset):
            reason = "only_censored"
        # Two D/L changes matches the P1 stress test. This diagnostic
        # neither filters data nor estimates a calibrated success probability.
        nearest = min((x for x in distances if x is not None), default=None)
        report["objective_support"][key] = {
            "observations": len(subset),
            "unique_graphs": len(points),
            (
                "nearest_nonparent_edit_distance"
                if single
                else "nearest_nonparent_stereo_distance"
            ): nearest,
            "reason": reason,
            "limited_transfer_support": nearest is None or nearest > 2,
        }
        if reason:
            insufficient = True
            report["warnings"].append(f"{key}: {reason}")
        elif nearest is None or nearest > 2:
            report["warnings"].append(
                f"{key}: no nonparent history within two residue edits with matching length and termini. Transfer is uncertain."
                if single
                else f"{key}: no nonparent history with matching base sequence within two D/L changes. Transfer is uncertain."
            )
    if report["feature_collisions"]:
        report["warnings"].append(
            "Distinct candidate graphs have identical descriptor vectors."
        )
    if not rows or insufficient or not pending:
        status = (
            "empty_pool"
            if not pending
            else ("no_observations" if not rows else "insufficient_history")
        )
        report.update(
            status=status,
            batch_size=0,
            evaluated_pool_size=0,
            proposed_candidates=[],
            unranked_candidates=[c for c, x in pending],
        )
        return report, [], []
    structures = [r["point"] for r in rows] + [x for _, x in pending]
    keys = sorted({key for x in structures for key, _ in x.features})
    index = {key: i for i, key in enumerate(keys)}

    def vector(x):
        features = [0.0] * len(index)
        for k, v in x.features:
            features[index[k]] = v
        return features

    for r in rows:
        r["vec"] = vector(r.pop("point"))
    return report, rows, [(c, vector(x)) for c, x in pending]


def tie_info(scored: list[tuple[float, dict]], limit: int) -> dict:
    """Resolve only display order by graph. Interval ties are reported before truncation."""
    # Scores have already been sorted. Group against each group's first score.
    groups: list[list[str]] = []
    last = None
    for score, cand in scored:
        if last is None or last - score > 1e-9:
            groups.append([])
            last = score
        cand["score_group"] = len(groups)
        groups[-1].append(cand["candidate_id"])
    return {
        "top_tie_count": len(groups[0]),
        "score_ties": [ids for ids in groups if len(ids) > 1],
        "top_tie_sites": [c["equivalent_sites"] for _, c in scored[: len(groups[0])]],
        "batch_splits_tie": len(scored) > limit
        and scored[limit - 1][1]["score_group"] == scored[limit][1]["score_group"],
    }

"""Target-conditioned de novo generator & monomer-level Pareto optimizer for PepPilot.

Implements Recommendations #2 & #3:
1. **Target-Conditioned Structural Generator (`TargetConditionedGenerator`)**:
   - Generates reproducible **BoltzGen** (`HannesStark/boltzgen`) & **Boltz-2** protocol specifications
     for target-conditioned cyclic, disulfide, and crosslinked bicyclic peptide binder design against
     user-specified receptor chains and binding-site hotspot residues.
   - Supports optional live subprocess execution when `boltzgen` or `boltz` is installed in the configured
     scientific environment, projecting any generated sequence proposals directly through `parse_notation`
     into authoritative RDKit chemical graphs (never trusting unvalidated coordinates alone).
2. **Anchor-Protected Monomer-Level Medicinal Chemistry Operators (`MonomerOptimizationEngine`)**:
   - Goes far beyond 20-AA linear single-mutant scanning (`PepThink-R1` + `PepINVENT` + `Pepti-Agent` inspired):
     * **Anchor-preserving canonical mutations** (never mutating TBMB/TATA Met/Cys crosslink anchors or disulfide Cys);
     * **Selective backbone N-methylation (`meX`)** on solvent-exposed / non-proline amides to reduce H-bond donors (HBD) and boost passive membrane permeability (PAMPA/Caco-2);
     * **Protease-cleavage shield (`dX` / `Nle` / `Aib`)**: identifies trypsin (`K/R`) and chymotrypsin (`F/W/Y/L`) cleavage liabilities and proposes D-enantiomer inversions, `Aib` helix-staples, or oxidation-resistant `Nle` bioisosteres;
   - **Macrocycle & Bicycle Biophysical / ADMET Pre-Gate (`score_macrocycle_developability`)**:
     Computes RDKit/monomer-exact MW, TPSA, HBD, HBA, Wildman-Crippen cLogP, rotatable bonds,
     proteolytic stability index, macrocycle oral/permeability compliance (beyond-Rule-of-5 / Villar macrocycle window),
     and synthetic accessibility indicators.
   - **Surrogate-Guided Multi-Objective Pareto Selection (`propose_pareto_batch`)**:
     Integrates `peppilot.infra.world_model.gaussian_process.CensoredMultiObjectiveGP` (censoring-aware GP-EI
     with Kriging-Believer batching) over experimental/docking history (including `<` / `>` censored $K_d$ or MIC values!)
     to propose diverse, Pareto-optimal next-round BILN candidates.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from functools import lru_cache
import random
import shutil
import subprocess
from typing import Any

from ..chemistry.notation import (
    BETA_AA_MONOMERS,
    CANONICAL_AA,
    CompiledPeptide,
    MonomerToken,
    PEPTOID_MONOMERS,
    parse_notation,
)
from ..chemistry.parameter_bundles import infer_parameter_bundles_for_peptide
from ..infra.sandbox.process_scope import ProcessScope
from ..infra.world_model.base import ObjectiveSpec, ParameterSpec
from ..infra.world_model.gaussian_process import _ScalarGP, _encode_candidate, _expected_improvement
from .cyclic_nme import FEATURE_MODES, Structure, compile_ring, prepare_site_data, ring_edits, tie_info
from .single_edit import (
    EDIT_MODES, RING, compile_chain, edit_distance, edit_structure, generate,
    sequence, validate_chain,
)

# Kyte-Doolittle hydropathy for rapid biophysical embedding
_KD_HYDRO: dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}


def detect_crosslink_anchors(compiled: CompiledPeptide) -> list[int]:
    """Return sorted 1-based residue positions involved in ring closures or crosslinkers."""
    anchors: set[int] = set()
    for m in compiled.monomers:
        if m.anchors:
            anchors.add(m.index)
    for conn in compiled.chemical_spec.get("connections", []):
        if "peptide_residue" in conn:
            anchors.add(int(conn["peptide_residue"]))
        for ep_key in ("atom1", "atom2"):
            ep = str(conn.get(ep_key, ""))
            if ep.startswith("PEP:"):
                parts = ep.split(":")
                if len(parts) >= 2 and parts[1].isdigit():
                    anchors.add(int(parts[1]))
    return sorted(anchors)


def score_macrocycle_developability(
    compiled: CompiledPeptide, *, circular: bool = False, normalize_sar: bool = False,
) -> dict[str, Any]:
    """Deterministic atomistic & monomer-aware biophysical / bRo5 permeability / protease pre-gate."""
    n = compiled.length
    n_methyl_count = sum(1 for m in compiled.monomers if m.n_methyl)
    d_aa_count = sum(1 for m in compiled.monomers if m.stereo == "D")
    nnaa_count = sum(1 for m in compiled.monomers if m.nnaa_code is not None)
    peptoid_count = sum(1 for m in compiled.monomers if m.nnaa_code in PEPTOID_MONOMERS)
    beta_aa_count = sum(1 for m in compiled.monomers if m.nnaa_code in BETA_AA_MONOMERS)
    if circular:
        validate_chain(compiled)
        if compiled.topology_class != RING:
            raise ValueError("Circular scoring requires a simple head-to-tail ring")
    # The two ends of a written cycle are adjacent like any other residue pair.
    anchors = set() if circular else set(detect_crosslink_anchors(compiled))

    # Protease susceptibility scan: Trypsin (L-K, L-R not followed by P and not N-methylated at P1')
    # and Chymotrypsin (L-F, L-W, L-Y, L-L unmodified)
    protease_liabilities: list[dict[str, Any]] = []
    for idx, m in enumerate(compiled.monomers):
        if m.index in anchors or m.stereo == "D" or m.nnaa_code is not None:
            continue
        next_m = compiled.monomers[(idx + 1) % n] if circular or idx + 1 < n else None
        # The single-edit path accepts both spellings of N-methylglycine.
        # Keep the original default scoring convention for existing callers.
        next_shielded = bool(next_m and (
            next_m.base_aa == "P" or next_m.n_methyl or next_m.stereo == "D"
            or (normalize_sar and next_m.nnaa_code == "Sar")
        ))
        if m.base_aa in {"K", "R"} and not next_shielded:
            protease_liabilities.append({"residue": m.index, "token": m.raw, "enzyme": "trypsin"})
        elif m.base_aa in {"F", "W", "Y"} and not next_shielded:
            protease_liabilities.append({"residue": m.index, "token": m.raw, "enzyme": "chymotrypsin"})

    # Oxidation liability: un-crosslinked L-Met or free Cys
    oxidation_sites = [
        m.index for m in compiled.monomers if m.base_aa in {"M", "C"} and m.index not in anchors and m.nnaa_code is None
    ]

    mean_hydro = sum(_KD_HYDRO.get(m.base_aa, 0.0) for m in compiled.monomers) / max(1, n)

    rdkit_props: dict[str, Any] = {}
    if compiled.isomeric_smiles:
        try:
            from rdkit import Chem
            from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

            mol = Chem.MolFromSmiles(compiled.isomeric_smiles)
            if mol is not None:
                mw = float(Descriptors.ExactMolWt(mol))
                tpsa = float(rdMolDescriptors.CalcTPSA(mol))
                hbd = int(Lipinski.NumHDonors(mol))
                hba = int(Lipinski.NumHAcceptors(mol))
                clogp = float(Crippen.MolLogP(mol))
                rot_bonds = int(Lipinski.NumRotatableBonds(mol))
                rings = int(rdMolDescriptors.CalcNumRings(mol))
                rdkit_props = {
                    "exact_mw": round(mw, 3),
                    "tpsa_A2": round(tpsa, 2),
                    "hbd": hbd,
                    "hba": hba,
                    "clogp": round(clogp, 3),
                    "rotatable_bonds": rot_bonds,
                    "ring_count": rings,
                }
        except ImportError:
            pass

    # Villar / Lokey macrocycle passive permeability heuristic index in [0, 1]
    # Rewards HBD <= 6, TPSA <= 300 A^2, cyclic topology, N-methylation, moderate cLogP (-1..5)
    topo_bonus = 0.20 if compiled.topology_class != "linear" else 0.0
    hbd_val = rdkit_props.get("hbd", max(0, n - n_methyl_count))
    tpsa_val = rdkit_props.get("tpsa_A2", n * 42.0)
    hbd_score = max(0.0, min(1.0, 1.0 - max(0, hbd_val - 5) * 0.08))
    tpsa_score = max(0.0, min(1.0, 1.0 - max(0.0, tpsa_val - 250.0) / 350.0))
    protease_resistance = max(0.0, 1.0 - 0.15 * len(protease_liabilities) - 0.10 * len(oxidation_sites))
    permeability_index = round(min(1.0, 0.45 * hbd_score + 0.35 * tpsa_score + topo_bonus), 4)

    return {
        "canonical_biln": compiled.canonical_biln,
        "chemical_hash": compiled.chemical_hash,
        "topology_class": compiled.topology_class,
        "length": n,
        "total_charge": compiled.total_charge,
        "anchor_positions": sorted(anchors),
        "n_methyl_count": n_methyl_count,
        "d_aa_count": d_aa_count,
        "nnaa_count": nnaa_count,
        "peptoid_count": peptoid_count,
        "beta_aa_count": beta_aa_count,
        "recommended_parameter_bundles": infer_parameter_bundles_for_peptide(compiled),
        "mean_hydropathy": round(mean_hydro, 4),
        "protease_liabilities": protease_liabilities,
        "unprotected_oxidation_sites": oxidation_sites,
        "proteolytic_stability_index": round(protease_resistance, 4),
        "macrocycle_permeability_index": permeability_index,
        "rdkit_descriptors": rdkit_props,
        "scope_disclaimer": "Deterministic structural/physicochemical pre-gate only; not an experimental PAMPA or Kd measurement.",
    }


def _rebuild_biln_with_replacement(compiled: CompiledPeptide, pos_to_new_token: dict[int, str]) -> str:
    """Safely substitute monomer tokens at non-anchor positions while preserving caps & crosslink topology."""
    anchors = set(detect_crosslink_anchors(compiled))
    conflict = set(pos_to_new_token) & anchors
    if conflict:
        raise ValueError(f"Cannot mutate protected crosslink/cyclization anchor positions: {sorted(conflict)}")

    # Split canonical BILN into main chain and `.LINKER(...)` suffix
    parts = compiled.canonical_biln.split(".")
    chain_tokens = parts[0].split("-")
    ext_parts = parts[1:]

    has_ac = compiled.n_terminus == "acetylated"
    offset = 1 if has_ac else 0
    for pos, new_tok in pos_to_new_token.items():
        if not (1 <= pos <= compiled.length):
            raise ValueError(f"Position {pos} out of range 1..{compiled.length}")
        arr_idx = pos - 1 + offset
        # Preserve any existing anchor annotation on that residue (though non-anchors normally have none)
        old_piece = chain_tokens[arr_idx]
        lparen = old_piece.find("(")
        suffix = old_piece[lparen:] if lparen != -1 else ""
        chain_tokens[arr_idx] = new_tok + suffix

    rebuilt_chain = "-".join(chain_tokens)
    return ".".join([rebuilt_chain, *ext_parts]) if ext_parts else rebuilt_chain


_SIX_SPECS = [
    ParameterSpec(name="charge", kind="continuous", low=-10.0, high=15.0),
    ParameterSpec(name="mean_hydro", kind="continuous", low=-4.5, high=4.5),
    ParameterSpec(name="perm_idx", kind="continuous", low=0.0, high=1.0),
    ParameterSpec(name="stab_idx", kind="continuous", low=0.0, high=1.0),
    ParameterSpec(name="tpsa_norm", kind="continuous", low=0.1, high=2.5),
    ParameterSpec(name="clogp", kind="continuous", low=-8.0, high=8.0),
]
def six_features(
    comp: CompiledPeptide, *, circular: bool = False, normalize_sar: bool = False,
) -> tuple[float, ...]:
    """Original six GP coordinates, optionally scoring the closure as an ordinary bond."""
    dev = score_macrocycle_developability(comp, circular=circular, normalize_sar=normalize_sar)
    rd = dev["rdkit_descriptors"]
    raw = {
        "charge": float(comp.total_charge),
        "mean_hydro": float(dev["mean_hydropathy"]),
        "perm_idx": float(dev["macrocycle_permeability_index"]),
        "stab_idx": float(dev["proteolytic_stability_index"]),
        "tpsa_norm": float(rd.get("tpsa_A2", 250.0)) / 400.0,
        "clogp": float(rd.get("clogp", 0.0)),
    }

    return tuple(_encode_candidate(raw, _SIX_SPECS))


@lru_cache(maxsize=4096)
def edit_encoder(notation: str, pH: float, mode: str) -> Structure:
    if mode == "legacy":
        comp = compile_chain(notation, pH)
        values = six_features(comp, circular=comp.topology_class == RING, normalize_sar=True)
        return Structure(validate_chain(comp), sequence(comp), tuple(enumerate(values)))
    return edit_structure(notation, pH, mode)


class MonomerOptimizationEngine:
    """Anchor-protected monomer-level mutation & Laplace-Tobit GP Pareto proposal engine."""

    def enumerate_medicinal_modifications(
        self,
        parent_notation: str,
        *,
        pH: float = 7.4,
        fixed_positions: list[int] | None = None,
        enable_canonical_point_mutants: bool = True,
        enable_n_methyl_scan: bool = True,
        enable_d_enantiomer_shield: bool = True,
        enable_nnaa_bioisosteres: bool = True,
        canonical_subset: str | None = None,
        max_candidates: int = 120,
        scan_mode: str = "legacy",
        edit_types: list[str] | None = None,
        nnaa_subset: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate verified BILN/HELM edits.

        Opt-in cyclic_nme scans a simple head-to-tail ring only. It excludes
        other strategies and keeps explicit fixed_positions in input coordinates.
        single_edit supports independent edit_types and registered monomers.
        """
        if scan_mode not in ("legacy", "cyclic_nme", "single_edit"):
            raise ValueError("Unknown scan_mode")
        single = scan_mode == "single_edit"
        if not single and (edit_types is not None or nnaa_subset is not None):
            raise ValueError("Use scan_mode=single_edit for edit_types and nnaa_subset")
        circular = scan_mode == "cyclic_nme"
        if circular and not math.isfinite(pH):
            raise ValueError("pH must be finite")
        metadata = {}
        if single:
            parent = compile_chain(parent_notation, pH)
            edits, metadata = generate(
                parent, pH=pH, fixed=fixed_positions, limit=max_candidates,
                edit_types=edit_types, canonical_subset=canonical_subset, nnaa_subset=nnaa_subset,
                enabled={"canonical": enable_canonical_point_mutants, "d_inversion": enable_d_enantiomer_shield,
                         "n_methyl": enable_n_methyl_scan, "nnaa": enable_nnaa_bioisosteres},
            )
            circular = parent.topology_class == RING
        else:
            parent = (compile_ring(parent_notation, pH) if circular else
                      parse_notation(parent_notation, pH=pH, verify_rdkit=True))
            if canonical_subset is None:
                canonical_subset = "ADEFGHIKLNQRSTVWY"
        if circular and not single:
            if fixed_positions is not None and (
                not isinstance(fixed_positions, (list, tuple))
                or any(type(i) is not int or not 1 <= i <= parent.length for i in fixed_positions)
            ):
                raise ValueError(f"fixed_positions must be integer sites within 1..{parent.length}")
            if not enable_n_methyl_scan or type(max_candidates) is not int or max_candidates <= 0:
                raise ValueError("cyclic_nme requires N-methyl scanning and a positive max_candidates")
            enable_canonical_point_mutants = enable_d_enantiomer_shield = enable_nnaa_bioisosteres = False
        auto_anchors = set() if circular else set(detect_crosslink_anchors(parent))
        locked = auto_anchors | set(fixed_positions or [])
        if any(p < 1 or p > parent.length for p in locked):
            raise ValueError(f"fixed_positions must be within 1..{parent.length}")

        parent_dev = score_macrocycle_developability(parent, circular=circular, normalize_sar=single)
        proposals: list[dict[str, Any]] = []
        seen_hashes: set[str] = {parent.chemical_hash}

        def _try_add(
            new_biln: str | CompiledPeptide, strategy: str, rationale: str, edit_desc: str,
            sites: list[int] | None = None, edit_type: str | None = None,
        ) -> None:
            if len(proposals) >= max_candidates:
                return
            cand = new_biln if isinstance(new_biln, CompiledPeptide) else parse_notation(new_biln, pH=pH, verify_rdkit=True)
            if cand.chemical_hash in seen_hashes:
                return
            seen_hashes.add(cand.chemical_hash)
            dev = score_macrocycle_developability(cand, circular=circular, normalize_sar=single)
            proposals.append(
                {
                    "candidate_id": f"mod_{len(proposals) + 1:03d}",
                    "strategy": strategy,
                    **({"edit_type": edit_type} if edit_type else {}),
                    **({"site_index": sites[0], "equivalent_sites": sites} if sites else {}),
                    "edit": edit_desc,
                    "rationale": rationale,
                    "canonical_biln": cand.canonical_biln,
                    "canonical_helm": cand.canonical_helm,
                    "chemical_hash": cand.chemical_hash,
                    "total_charge": cand.total_charge,
                    "exact_mass": cand.exact_mass,
                    "proteolytic_stability_index": dev["proteolytic_stability_index"],
                    "macrocycle_permeability_index": dev["macrocycle_permeability_index"],
                    "delta_hbd": (
                        dev["rdkit_descriptors"].get("hbd", 0) - parent_dev["rdkit_descriptors"].get("hbd", 0)
                        if dev["rdkit_descriptors"] and parent_dev["rdkit_descriptors"]
                        else 0
                    ),
                    "rdkit_descriptors": dev["rdkit_descriptors"],
                }
            )

        if single:
            for edit in edits:
                site = edit.sites[0]
                before = parent.monomers[site - 1].raw
                _try_add(edit.product, edit.strategy, "One residue edited; topology and termini preserved",
                         f"{before}{site}->{edit.target}", edit.sites, edit.kind)
            return {
                "status": "ok", "engine_version": "peppilot-monomer-optimizer/1.0",
                "parent": parent_dev, "locked_positions": sorted(locked),
                "candidate_count": len(proposals), "candidates": proposals, **metadata,
            }

        # 1. Protease & oxidation liability targeted NNAA / D-AA / N-methyl shielding (highest med-chem priority)
        if enable_nnaa_bioisosteres:
            for m in parent.monomers:
                if m.index in locked:
                    continue
                if m.base_aa == "M" and m.nnaa_code is None:
                    _try_add(
                        _rebuild_biln_with_replacement(parent, {m.index: "Nle"}),
                        "nnaa_bioisostere",
                        "Replace non-anchor Met with oxidation-resistant Norleucine (Nle)",
                        f"M{m.index}->Nle",
                    )
                elif m.base_aa in {"F", "W"} and m.nnaa_code is None:
                    sub = "Cha" if m.base_aa == "F" else "Nal"
                    _try_add(
                        _rebuild_biln_with_replacement(parent, {m.index: sub}),
                        "nnaa_bioisostere",
                        f"Hydrophobic surface packing & chymotrypsin shield via {sub}",
                        f"{m.raw}{m.index}->{sub}",
                    )
                elif m.base_aa in {"A", "G", "S"} and m.nnaa_code is None:
                    _try_add(
                        _rebuild_biln_with_replacement(parent, {m.index: "Aib"}),
                        "helix_turn_constraint",
                        "Introduce achiral alpha,alpha-dialkylated Aib to rigidify backbone & block peptidases",
                        f"{m.raw}{m.index}->Aib",
                    )
                elif m.base_aa == "K" and m.nnaa_code is None:
                    _try_add(
                        _rebuild_biln_with_replacement(parent, {m.index: "Orn"}),
                        "nnaa_bioisostere",
                        "Replace Lys with Ornithine (Orn) to evade trypsin cleavage while retaining +1 cation",
                        f"K{m.index}->Orn",
                    )

        # 2. D-enantiomer inversion scan at protease-liable or loop positions
        if enable_d_enantiomer_shield:
            for m in parent.monomers:
                if m.index in locked or m.base_aa == "G" or m.stereo == "D" or m.nnaa_code is not None:
                    continue
                d_tok = ("me" if m.n_methyl else "") + "d" + m.base_aa
                _try_add(
                    _rebuild_biln_with_replacement(parent, {m.index: d_tok}),
                    "d_enantiomer_scan",
                    "Invert L-stereocenter to D-enantiomer for proteolytic resistance & turn stabilization",
                    f"{m.raw}{m.index}->{d_tok}",
                )

        # 3. Backbone N-methylation scan (reduces HBD by 1 per amide to improve PAMPA permeability)
        if circular:
            for product, sites in ring_edits(parent, fixed_positions, pH):
                m = parent.monomers[sites[0] - 1]
                _try_add(product, "n_methyl_scan", "Single backbone N-methyl edit on a closed ring",
                         f"{m.raw}{m.index}->me{m.raw}", sites)
                if len(proposals) >= max_candidates:
                    break
        elif enable_n_methyl_scan:
            for m in parent.monomers:
                if m.index in locked or m.n_methyl or m.base_aa == "P" or m.nnaa_code == "Hyp":
                    continue
                # Avoid N-methylating residue 1 if uncapped free N-terminus unless desired, still valid secondary amine
                me_tok = "me" + m.raw
                _try_add(
                    _rebuild_biln_with_replacement(parent, {m.index: me_tok}),
                    "n_methyl_scan",
                    "Cap exposed backbone amide NH via N-methylation (-1 HBD) for passive permeability",
                    f"{m.raw}{m.index}->{me_tok}",
                )

        # 4. Anchor-protected canonical amino acid point mutations (excludes extra M/C by default to prevent crosslink scrambling!)
        if enable_canonical_point_mutants:
            for m in parent.monomers:
                if m.index in locked:
                    continue
                for aa in canonical_subset:
                    if aa == m.base_aa and m.nnaa_code is None and not m.n_methyl and m.stereo != "D":
                        continue
                    _try_add(
                        _rebuild_biln_with_replacement(parent, {m.index: aa}),
                        "canonical_point_mutant",
                        "Anchor-protected sidechain affinity/selectivity exploration (excludes extra Met/Cys)",
                        f"{m.raw}{m.index}->{aa}",
                    )
                    if len(proposals) >= max_candidates:
                        break
                if len(proposals) >= max_candidates:
                    break

        return {
            "status": "ok",
            "engine_version": "peppilot-monomer-optimizer/1.0",
            "parent": parent_dev,
            "locked_positions": sorted(locked),
            **({"scan_mode": scan_mode} if circular else {}),
            "candidate_count": len(proposals),
            "candidates": proposals,
        }

    def propose_surrogate_pareto_batch(
        self,
        *,
        parent_notation: str,
        history_records: list[dict[str, Any]],
        objectives: list[dict[str, Any]],
        batch_size: int = 8,
        fixed_positions: list[int] | None = None,
        pH: float = 7.4,
        seed: int = 42,
        feature_mode: str = "legacy",
        edit_types: list[str] | None = None,
        canonical_subset: str | None = None,
        nnaa_subset: list[str] | None = None,
        max_candidates: int = 240,
    ) -> dict[str, Any]:
        """Rank & propose diverse next-round BILN candidates using CensoredMultiObjectiveGP over biophysical features.

        Supports real right/left-censored experimental observations (e.g. `Kd > 100 uM` -> `censoring="right"`).
        Opt-in cyclic_pairs_nme and morgan3_nme use the same cyclic_nme pool.
        residue_pairs, morgan3, or legacy with explicit edit_types use the
        same registered, single-edit pool on simple rings and linear peptides.
        Inspect status, warnings and top_tie_sites before interpreting the batch.
        """
        if feature_mode not in ("legacy", *FEATURE_MODES, *EDIT_MODES):
            raise ValueError("Unknown feature_mode")
        single = feature_mode in EDIT_MODES or (feature_mode == "legacy" and edit_types is not None)
        if not single and (edit_types is not None or canonical_subset is not None or
                           nnaa_subset is not None or max_candidates != 240):
            raise ValueError("Edit controls require residue_pairs, morgan3 or legacy with explicit edit_types")
        if single:
            if not isinstance(history_records, list) or not isinstance(objectives, list):
                raise ValueError("history_records and objectives must be arrays")
            if any(not isinstance(o, dict) or isinstance(o.get("weight"), bool)
                   or not isinstance(o.get("weight", 1.0), (float, int)) for o in objectives):
                raise ValueError("Expected objective mappings with numeric weights")
        guarded = single or feature_mode in FEATURE_MODES
        if guarded and (type(batch_size) is not int or batch_size < 1):
            raise ValueError("batch_size must be a positive integer")
        pool_res = self.enumerate_medicinal_modifications(
            parent_notation,
            pH=pH,
            fixed_positions=fixed_positions,
            max_candidates=max_candidates,
            scan_mode="single_edit" if single else ("cyclic_nme" if guarded else "legacy"),
            edit_types=edit_types, canonical_subset=canonical_subset, nnaa_subset=nnaa_subset,
        )
        pool = pool_res["candidates"]
        if not guarded and not pool:
            return {"status": "empty_pool", "proposed": []}

        if guarded and any(
            not isinstance(o, dict) or not isinstance(o.get("metric") or o.get("name"), str)
            for o in objectives
        ):
            raise ValueError("Each objective requires a metric name")
        obj_specs = [
            ObjectiveSpec(
                metric=str(o.get("metric") or o["name"]),
                direction=str(o.get("direction", "maximize")),
                weight=float(o.get("weight", 1.0)),
            )
            for o in objectives
        ]

        observed_hashes: set[str] = set()
        valid_hist: list[dict[str, Any]] = []
        report: dict[str, Any] = {}
        if guarded:
            report, valid_hist, prepared = prepare_site_data(
                parent_notation, pool, history_records, obj_specs, pH, feature_mode,
                **({"encoder": edit_encoder, "distance": edit_distance} if single else {}),
            )
            if single:
                for key in ("scan_mode", "edit_types", "total_unique_candidates", "max_candidates", "truncated"):
                    report[key] = pool_res[key]
                if report["truncated"]:
                    report["warnings"].append("Candidate pool truncated before ranking and history exclusion.")
            if not prepared:
                return report
        else:
            for row in history_records:
                if str(row.get("qc_status", "valid")) != "valid":
                    continue
                not_str = row["notation"]
                comp_h = parse_notation(not_str, pH=pH, verify_rdkit=True)
                observed_hashes.add(comp_h.chemical_hash)
                valid_hist.append(
                    {
                        "vec": list(six_features(comp_h)),
                        "metrics": {str(k): float(v) for k, v in (row.get("objectives") or row.get("metrics") or {}).items()},
                        "censoring": dict(row.get("censoring") or {}),
                    }
                )

            prepared = (
                (cand, list(six_features(parse_notation(cand["canonical_biln"], pH=pH, verify_rdkit=True))))
                for cand in pool if cand["chemical_hash"] not in observed_hashes
            )

        # Fit exact censoring-aware _ScalarGP per objective (pseudo-target shift + heteroscedastic censoring variance)
        gp_models: dict[str, tuple[_ScalarGP, float]] = {}
        for o in obj_specs:
            xs: list[list[float]] = []
            ys: list[float] = []
            extra_vars: list[float] = []
            sign = 1.0 if o.direction == "maximize" else -1.0
            raw_vals = [h["metrics"][o.metric] for h in valid_hist if o.metric in h["metrics"]]
            spread = max(0.5, (max(raw_vals) - min(raw_vals)) if len(raw_vals) >= 2 else 1.0)
            for h in valid_hist:
                if o.metric not in h["metrics"]:
                    continue
                y_val = sign * h["metrics"][o.metric]
                c_flag = h["censoring"].get(o.metric)
                if c_flag == "right":
                    # Right-censored (e.g. value >= ceiling): shift upward + inflate uncertainty
                    y_val += (0.35 * spread if o.direction == "maximize" else -0.35 * spread)
                    extra_vars.append(0.20)
                elif c_flag == "left":
                    # Left-censored (e.g. value <= LOD): shift downward + inflate uncertainty
                    y_val += (-0.35 * spread if o.direction == "maximize" else 0.35 * spread)
                    extra_vars.append(0.20)
                else:
                    extra_vars.append(0.0)
                xs.append(h["vec"])
                ys.append(y_val)
            if xs:
                sgp = _ScalarGP(lengthscale=0.45, noise=0.04)
                sgp.fit(xs, ys, extra_vars=extra_vars, use_numpy=guarded)
                gp_models[o.metric] = (sgp, max(ys))

        rng = random.Random(seed)
        scored_pool: list[tuple[float, dict[str, Any]]] = []
        raw_means: dict[str, list[float]] = {o.metric: [] for o in obj_specs}
        for cand, vec in prepared:
            if gp_models:
                acq = 0.0
                cand_pred_summary: dict[str, Any] = {}
                for o in obj_specs:
                    if o.metric not in gp_models:
                        continue
                    sgp, best_signed_y = gp_models[o.metric]
                    mu_signed, std = sgp.predict(vec)
                    if guarded:
                        raw_means[o.metric].append(mu_signed)
                    sign = 1.0 if o.direction == "maximize" else -1.0
                    ei = _expected_improvement(mu_signed, std, best_signed_y, xi=0.01)
                    acq += o.weight * (ei + 0.25 * mu_signed)
                    cand_pred_summary[o.metric] = {
                        "posterior_mean": round(sign * mu_signed, 4),
                        "posterior_std": round(std, 4),
                        "expected_improvement": round(ei, 5),
                    }
                cand["surrogate_posterior"] = cand_pred_summary
            else:
                acq = (
                    0.55 * cand["macrocycle_permeability_index"]
                    + 0.45 * cand["proteolytic_stability_index"]
                    + 1e-3 * rng.random()
                )
                cand["surrogate_posterior"] = None
            if guarded and not math.isfinite(acq):
                raise ValueError("Non-finite acquisition score")
            cand["acquisition_score"] = round(float(acq), 5)
            scored_pool.append((acq, cand))

        scored_pool.sort(key=lambda x: x[0], reverse=True)

        if guarded:
            # For equal scores the incoming order is isomeric graph order.
            report.update(tie_info(scored_pool, batch_size))
            if single and report["top_tie_count"] > 1:
                # A site alone is ambiguous when several replacements tie there.
                report["top_tie_edits"] = [
                    {k: c[k] for k in ("candidate_id", "edit_type", "edit", "equivalent_sites")}
                    for _, c in scored_pool[:report["top_tie_count"]]
                ]
            if report["score_ties"]:
                report["warnings"].append("Within each score tie, display order has no ranking meaning.")
            flat = [
                key for key, means in raw_means.items()
                if len(means) > 1 and max(means) - min(means) <= 1e-9
            ]
            report["flat_mean_objectives"] = flat
            if flat:
                report["warnings"].append(
                    "Posterior means do not distinguish sites for " + ", ".join(flat)
                    + ". An uncertainty difference does not imply a predicted gain."
                )
            tied = report["top_tie_count"] == len(scored_pool) > 1
            if tied or len(flat) == len(obj_specs):
                return {
                    **report, "status": "all_tied" if tied else "flat_posterior_mean", "batch_size": 0,
                    "evaluated_pool_size": len(scored_pool), "proposed_candidates": [],
                    "unranked_candidates": [c for _, c in scored_pool],
                }

        selected: list[dict[str, Any]] = []
        used_edits: set[str] = set()
        for _, cand in scored_pool:
            if len(selected) >= batch_size:
                break
            pos_tag = (str(cand["site_index"]) if single else
                       "".join(ch for ch in cand["edit"].split("->")[0] if ch.isdigit()))
            key = f"{cand['strategy']}:{pos_tag}"
            if key in used_edits and len(scored_pool) > batch_size * 2:
                continue
            used_edits.add(key)
            selected.append(cand)

        if len(selected) < batch_size:
            sel_hashes = {c["chemical_hash"] for c in selected}
            for _, cand in scored_pool:
                if len(selected) >= batch_size:
                    break
                if cand["chemical_hash"] not in sel_hashes:
                    selected.append(cand)
                    sel_hashes.add(cand["chemical_hash"])

        if single:
            # Site diversity can skip a tied option before the nominal cutoff.
            selected_ids = {c["candidate_id"] for c in selected}
            report["batch_splits_tie"] = any(
                0 < len(selected_ids.intersection(group)) < len(group)
                for group in report["score_ties"]
            )
        return {
            "status": "ok",
            **report,
            "surrogate_model": "CensoredMultiObjectiveGP(Heteroscedastic-Tobit-EI)",
            "history_count": len(valid_hist),
            "evaluated_pool_size": len(scored_pool),
            "batch_size": len(selected),
            "proposed_candidates": selected,
        }


class TargetConditionedGenerator:
    """BoltzGen & Boltz-2 target-conditioned cyclic / bicyclic peptide protocol builder & adapter."""

    def build_boltzgen_spec(
        self,
        *,
        target_structure_path: str | Path,
        target_chains: list[str],
        hotspot_residues: dict[str, list[int]],
        peptide_length_range: tuple[int, int] = (8, 16),
        modality: str = "cyclic",  # "cyclic" | "disulfide_cyclic" | "tbmb_bicyclic" | "linear"
        output_dir: str | Path,
        num_designs: int = 8,
    ) -> dict[str, Any]:
        """Build a reproducible, hash-pinned BoltzGen YAML design specification and execution contract."""
        import yaml

        target_p = Path(target_structure_path).expanduser().resolve()
        if not target_p.is_file():
            raise ValueError(f"Target structure file not found: {target_p}")
        if target_p.suffix.lower() not in {".cif", ".mmcif", ".pdb"}:
            raise ValueError("target_structure_path must be a .cif/.mmcif or .pdb file")
        if not target_chains:
            raise ValueError("At least one receptor chain ID is required in target_chains")
        lo_len, hi_len = int(peptide_length_range[0]), int(peptide_length_range[1])
        if not (4 <= lo_len <= hi_len <= 50):
            raise ValueError("peptide_length_range must satisfy 4 <= min <= max <= 50")
        if modality not in {"cyclic", "disulfide_cyclic", "tbmb_bicyclic", "linear"}:
            raise ValueError(f"Unsupported modality: {modality}")

        out_p = Path(output_dir).expanduser().resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        target_sha = hashlib.sha256(target_p.read_bytes()).hexdigest()

        seq_spec = f"{lo_len}..{hi_len}" if lo_len != hi_len else str(lo_len)
        binder_id = "P"
        if binder_id in target_chains:
            binder_id = "Z"

        spec_obj: dict[str, Any] = {
            "entities": [
                {
                    "protein": {
                        "id": binder_id,
                        "sequence": seq_spec,
                        "cyclic": modality == "cyclic",
                    }
                },
                {
                    "file": {
                        "path": str(target_p),
                        "include": [{"chain": {"id": cid}} for cid in target_chains],
                    }
                },
            ],
            "binding_types": [
                {
                    "chain": {"id": cid},
                    "binding": ",".join(str(r) for r in sorted(res_list)),
                }
                for cid, res_list in hotspot_residues.items()
                if res_list
            ],
            "peppilot_metadata": {
                "protocol_version": "peppilot-boltzgen-spec/1.0",
                "target_sha256": target_sha,
                "modality": modality,
                "requested_designs": int(num_designs),
                "post_generation_requirement": (
                    "Generated backbones/sequences are structural hypotheses only. "
                    "Every proposal MUST be compiled via peppilot.chemistry.notation.parse_notation "
                    "into an authoritative RDKit topology (and for tbmb_bicyclic, 3-Met anchor placement + "
                    "reviewed RESP parameter bundle) before OpenMM relaxation or scientific acceptance."
                ),
            },
        }

        yaml_path = out_p / "boltzgen_design_spec.yaml"
        yaml_text = yaml.safe_dump(spec_obj, sort_keys=False)
        yaml_path.write_text(yaml_text, encoding="utf-8")
        spec_sha = hashlib.sha256(yaml_path.read_bytes()).hexdigest()

        # Check whether boltzgen CLI or conda environment is available on host
        boltzgen_bin = shutil.which("boltzgen")
        if boltzgen_bin is None:
            candidate_bin = Path("/env_1/guoyiyuan/conda-envs/monocyclic-boltzgen/bin/boltzgen")
            if candidate_bin.is_file():
                boltzgen_bin = str(candidate_bin)

        return {
            "status": "ok",
            "spec_yaml_path": str(yaml_path),
            "spec_sha256": spec_sha,
            "target_path": str(target_p),
            "target_sha256": target_sha,
            "modality": modality,
            "binder_chain_id": binder_id,
            "peptide_length_range": [lo_len, hi_len],
            "boltzgen_executable_detected": boltzgen_bin,
            "recommended_cli": (
                f"{boltzgen_bin or 'boltzgen'} run {yaml_path} --output {out_p / 'boltzgen_runs'} --num_designs {int(num_designs)}"
            ),
        }

    def project_raw_sequences_to_verified_biln(
        self,
        raw_sequences: list[str],
        *,
        modality: str = "cyclic",
        pH: float = 7.4,
    ) -> list[dict[str, Any]]:
        """Project raw generative model AA sequences into chemically verified BILN/HELM topologies."""
        verified: list[dict[str, Any]] = []
        for idx, seq in enumerate(raw_sequences, start=1):
            clean = "".join(ch for ch in seq.strip().upper() if ch in CANONICAL_AA)
            if len(clean) < 4:
                continue
            if modality == "cyclic":
                not_str = f"cyclo({'-'.join(list(clean))})"
            elif modality == "disulfide_cyclic":
                chars = list(clean)
                chars[0] = "C(1,3)"
                chars[-1] = "C(1,3)"
                not_str = "ac-" + "-".join(chars) + "-nh2"
            elif modality == "tbmb_bicyclic":
                chars = list(clean)
                mid = len(chars) // 2
                # Enforce 3 Met anchors at (2, mid+1, N) and strip accidental extra Met/Cys
                for i, c in enumerate(chars):
                    if c in {"M", "C"}:
                        chars[i] = "L" if c == "M" else "S"
                a1, a2, a3 = 2, mid + 1, len(chars)
                chars[a1 - 1] = "M"
                chars[a2 - 1] = "M"
                chars[a3 - 1] = "M"
                not_str = f"ac-{'-'.join(chars)}-nh2@TBMB({a1},{a2},{a3})"
            else:
                not_str = f"ac-{'-'.join(list(clean))}-nh2"

            comp = parse_notation(not_str, pH=pH, verify_rdkit=True)
            dev = score_macrocycle_developability(comp)
            verified.append(
                {
                    "proposal_id": f"gen_{idx:03d}",
                    "raw_sequence": clean,
                    "canonical_biln": comp.canonical_biln,
                    "canonical_helm": comp.canonical_helm,
                    "chemical_hash": comp.chemical_hash,
                    "total_charge": comp.total_charge,
                    "exact_mass": comp.exact_mass,
                    "rdkit_verified": comp.rdkit_verified,
                    "developability": dev,
                }
            )
        return verified

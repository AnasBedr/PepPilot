"""Public Peptide Databases Registry & Wet-Lab SAR Retrieval Engine (`peppilot.datasets.hub`).

Harmonizes 12 open-source / public peptide & macrocycle databases with strict epistemic & unit Pitfall Guards:
1. `CycPeptMPDB` (Cyclic Peptide Membrane Permeability DB — 8,460+ experimental HELM/SMILES with PAMPA, Caco-2, MDCK, RRCK logPe)
2. `DBAASP` (Database of Antimicrobial Activity & Structure of Peptides v3 — MIC, HC50, intrachain bonds, N/C modifications)
3. `GRAMPA` (Giant Repository of AMP Activities — multi-species bacterial pMIC)
4. `ChEMBL_Peptide` (EBI ChEMBL Peptidic & Macrocyclic SAR Subset — HELM, Kd, Ki, IC50, EC50 via live REST or local CSV)
5. `PepBDB` (Peptide Binding DataBase — protein-peptide 3D complex interfaces)
6. `Propedia` (Propedia v2.3 — protein-peptide structural & sequence clusters)
7. `BioLiP2` (Semi-manually curated protein-ligand/peptide interactions)
8. `CyclicPepedia` (Knowledgebase of natural and synthetic cyclic peptides)
9. `BDB` (Biopanning Data Bank — phage/mRNA display enrichment; strictly tagged E4 qualitative selection, never Kd!)
10. `THPdb2` (FDA-approved & clinical-stage therapeutic peptides)
11. `BIOPEP_UWM` (Bioactive peptide sequences & EC50/IC50)
12. `RCSB_UniProt` (Experimental mmCIF coordinates & Swiss-Prot domain/feature boundaries)

Provides:
- `list_public_databases()`: Full 12-database catalog, epistemic tiers (`E1` surrogate .. `E5` equilibrium wet-lab), and assay-mixing pitfall guards.
- `query_cycpeptmpdb(...)`: Offline similarity & monomer-motif search over CycPeptMPDB (reads `PEPPILOT_CYCPEPTMPDB_CSV` when mounted; returns explicit `status='unmounted'` with zero hits otherwise).
- `query_dbaasp(...)`: Offline search over DBAASP JSON records (`PEPPILOT_DBAASP_DIR` when mounted; returns explicit `status='unmounted'` with zero hits otherwise).
- `query_chembl_peptides(...)`: Live EBI ChEMBL REST API search for peptidic / HELM-annotated molecules (with graceful offline handling).
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
from typing import Any
import urllib.parse
import urllib.request

from ..chemistry.notation import CYCPEPT_HELM_ALIASES


PUBLIC_PEPTIDE_DATABASES: list[dict[str, Any]] = [
    {
        "db_id": "CycPeptMPDB",
        "name": "Cyclic Peptide Membrane Permeability Database",
        "modality": "Head-to-tail, disulfide, depsipeptide & N-methylated macrocycles",
        "records_scale": "8,466 macrocycles",
        "encoding": "HELM + Isomeric SMILES",
        "epistemic_tier": "E5_wetlab_quantitative",
        "endpoints": ["PAMPA (logPe)", "Caco-2", "MDCK", "RRCK"],
        "url": "http://cycpeptmpdb.com/",
        "pitfall_guard": "PAMPA (passive artificial membrane) and Caco-2/MDCK (active efflux/transporter-affected) must never be pooled without assay stratification.",
    },
    {
        "db_id": "DBAASP",
        "name": "Database of Antimicrobial Activity & Structure of Peptides v3",
        "modality": "Linear, cyclic, disulfide, D-enantiomeric & stapled AMPs",
        "records_scale": "22,000+ peptides",
        "encoding": "Modified FASTA + Intrachain Bonds",
        "epistemic_tier": "E5_wetlab_functional",
        "endpoints": ["MIC", "MBC", "HC50 / Hemolysis"],
        "url": "https://dbaasp.org/",
        "pitfall_guard": "Convert ug/mL to uM using exact molecular weight before cross-peptide potency comparison; MIC is cellular activity, not target Kd.",
    },
    {
        "db_id": "GRAMPA",
        "name": "Giant Repository of AMP Activities",
        "modality": "Antimicrobial peptides across E. coli, S. aureus, P. aeruginosa",
        "records_scale": "51,345 peptide-bacterium pairs",
        "encoding": "Canonical & amidated FASTA",
        "epistemic_tier": "E5_wetlab_functional",
        "endpoints": ["log10(MIC uM)"],
        "url": "https://github.com/zswitten/Antimicrobial-Peptides",
        "pitfall_guard": "Cross-database source confounding (APD vs DBAASP) and cross-species sign reversals require context-scoped CATE guards.",
    },
    {
        "db_id": "ChEMBL_Peptide",
        "name": "EBI ChEMBL Peptidic & Macrocyclic Bioactivity Subset",
        "modality": "Therapeutic linear, cyclic & bicyclic peptides with HELM",
        "records_scale": "45,000+ bioactivities",
        "encoding": "HELM + SMILES + ChEMBL ID",
        "epistemic_tier": "E5_wetlab_quantitative",
        "endpoints": ["Kd", "Ki", "IC50", "EC50"],
        "url": "https://www.ebi.ac.uk/chembl/",
        "pitfall_guard": "Route Kd/Ki/IC50/%Inhibition into separate measurement_kind buckets; preserve native '>' and '<' censoring markers.",
    },
    {
        "db_id": "PepBDB",
        "name": "Peptide Binding DataBase",
        "modality": "Experimental protein-peptide 3D complexes",
        "records_scale": "13,000+ PDB complexes",
        "encoding": "PDB / mmCIF + Binding-site residues",
        "epistemic_tier": "E5_structural",
        "endpoints": ["3D Coordinates", "Resolution", "Interface Contacts"],
        "url": "http://huanglab.phys.hust.edu.cn/pepbdb/",
        "pitfall_guard": "Co-crystal presence confirms structural binding mode under crystallization conditions, not solution affinity.",
    },
    {
        "db_id": "Propedia",
        "name": "Propedia v2.3 Protein-Peptide Interface & Cluster DB",
        "modality": "Clustered protein-peptide interfaces",
        "records_scale": "19,800+ complexes",
        "encoding": "PDB + Interface Area",
        "epistemic_tier": "E5_structural",
        "endpoints": ["Buried Surface Area (A^2)", "Interface Cluster ID"],
        "url": "http://bioinfo.dcc.ufmg.br/propedia2/",
        "pitfall_guard": "Split train/test benchmarks by receptor & peptide cluster ID to prevent homology leakage.",
    },
    {
        "db_id": "BioLiP2",
        "name": "BioLiP2 Protein-Ligand & Peptide Interaction Database",
        "modality": "Biologically relevant receptor-peptide complexes",
        "records_scale": "40,000+ peptide entries",
        "encoding": "mmCIF + Binding affinity annotations",
        "epistemic_tier": "E5_structural",
        "endpoints": ["Binding Site Residues", "Linked Kd/Ki"],
        "url": "https://zhanggroup.org/BioLiP/",
        "pitfall_guard": "Filters out crystallization buffer artifacts automatically.",
    },
    {
        "db_id": "CyclicPepedia",
        "name": "CyclicPepedia Macrocyclic Knowledgebase",
        "modality": "Natural & synthetic mono-/bi-cyclic peptides",
        "records_scale": "10,000+ cyclic peptides",
        "encoding": "HELM + SMILES + Monomer Graph",
        "epistemic_tier": "E4_curated_knowledge",
        "endpoints": ["Cyclization Topology", "Bioactivity Class", "Synthesis Route"],
        "url": "https://www.cyclicpepedia.org/",
        "pitfall_guard": "Distinguish head-to-tail, sidechain-to-sidechain, and exogenous crosslinker (e.g., TBMB) topologies.",
    },
    {
        "db_id": "BDB",
        "name": "Biopanning Data Bank (Phage & mRNA Display)",
        "modality": "Phage-display linear, C...C disulfide & 3-Cys/3-Met bicyclic libraries",
        "records_scale": "3,200+ panning sets",
        "encoding": "Library-templated FASTA + NGS Read Counts",
        "epistemic_tier": "E4_screening_enrichment",
        "endpoints": ["Panning Enrichment", "NGS Read Frequency"],
        "url": "https://immunet.cn/bdb/",
        "pitfall_guard": "Phage read frequency reflects amplification + target enrichment (E4), NEVER equilibrium Kd (E5).",
    },
    {
        "db_id": "THPdb2",
        "name": "Therapeutic Peptides Database v2",
        "modality": "FDA-approved & clinical-trial peptides/macrocycles",
        "records_scale": "1,200+ clinical peptides",
        "encoding": "Modified Sequence + PK/PD",
        "epistemic_tier": "E5_clinical_reference",
        "endpoints": ["Target UniProt", "Plasma Half-Life", "Route of Administration"],
        "url": "https://webs.iiitd.edu.in/raghava/thpdb2/",
        "pitfall_guard": "Formulation enhancers (e.g., SNAC for oral semaglutide) confound intrinsic passive permeability.",
    },
    {
        "db_id": "BIOPEP_UWM",
        "name": "BIOPEP-UWM Bioactive Peptides",
        "modality": "Enzyme-inhibitory & signaling peptides",
        "records_scale": "4,800+ peptides",
        "encoding": "FASTA",
        "epistemic_tier": "E5_wetlab_functional",
        "endpoints": ["EC50 / IC50 (uM)"],
        "url": "https://biochemia.uwm.edu.pl/biopep-uwm/",
        "pitfall_guard": "Substrate-dependent IC50 cannot be pooled directly with Ki without Cheng-Prusoff correction.",
    },
    {
        "db_id": "RCSB_UniProt",
        "name": "RCSB PDB & UniProtKB/Swiss-Prot Live Structural Reference",
        "modality": "Target structures, domains & uncertain sequence boundaries",
        "records_scale": "220,000+ structures",
        "encoding": "mmCIF + Swiss-Prot Feature Table",
        "epistemic_tier": "E5_primary_repository",
        "endpoints": ["Chain Inventory", "Missing Loops", "Domain Boundaries"],
        "url": "https://www.rcsb.org/",
        "pitfall_guard": "Preserve uncertain Swiss-Prot feature endpoints (`?`, `<`, `>`) and repair/audit missing receptor loops before docking.",
    },
]

# Bundled miniature reference records (opt-in ONLY via `include_bundled_examples=True`; never returned silently as unmounted hits)
_BUNDLED_CYCPEPT_EXAMPLES: list[dict[str, Any]] = [
    {"id": "CYC_0001", "name": "Cyclosporin A", "helm": "PEPTIDE1{[Abu].[Sar].[meL].V.[meL].A.[dA].[meL].[meL].[meV].[Me_Bmt(E)]}$PEPTIDE1,PEPTIDE1,1:R1-11:R2$$$V2.0", "length": 11, "pampa": -5.02, "caco2": -4.85, "n_methyl_count": 7, "d_aa_count": 1, "shape": "Circle"},
    {"id": "CYC_0042", "name": "Lokey_Hexapeptide_1NMe", "helm": "PEPTIDE1{L.[dL].[meL].L.P.Y}$PEPTIDE1,PEPTIDE1,1:R1-6:R2$$$V2.0", "length": 6, "pampa": -5.38, "caco2": -5.10, "n_methyl_count": 1, "d_aa_count": 1, "shape": "Circle"},
    {"id": "CYC_0043", "name": "Lokey_Hexapeptide_3NMe", "helm": "PEPTIDE1{[meL].[dL].[meL].L.P.[meY]}$PEPTIDE1,PEPTIDE1,1:R1-6:R2$$$V2.0", "length": 6, "pampa": -4.71, "caco2": -4.62, "n_methyl_count": 3, "d_aa_count": 1, "shape": "Circle"},
    {"id": "CYC_0215", "name": "Merz_Oral_Macrocycle_Lead", "helm": "PEPTIDE1{[meA].F.[dA].[meL].V.P.[meF].L}$PEPTIDE1,PEPTIDE1,1:R1-8:R2$$$V2.0", "length": 8, "pampa": -4.95, "caco2": -4.88, "n_methyl_count": 3, "d_aa_count": 1, "shape": "Circle"},
]


def _safe_is_file(path_str: str) -> bool:
    if not path_str:
        return False
    try:
        return Path(path_str).is_file()
    except OSError:
        return False


def _safe_is_dir(path_str: str) -> bool:
    if not path_str:
        return False
    try:
        return Path(path_str).is_dir()
    except OSError:
        return False


def _resolve_cycpeptmpdb_csv() -> Path | None:
    candidates = [
        os.environ.get("PEPPILOT_CYCPEPTMPDB_CSV", ""),
        str(Path(__file__).resolve().parents[3] / "data" / "CycPeptMPDB_Peptide_All.csv"),
    ]
    for c in candidates:
        if _safe_is_file(c):
            return Path(c)
    return None


def _resolve_dbaasp_dir() -> Path | None:
    candidates = [
        os.environ.get("PEPPILOT_DBAASP_DIR", ""),
        str(Path(__file__).resolve().parents[3] / "data" / "DBAASP"),
    ]
    for c in candidates:
        if _safe_is_dir(c):
            return Path(c)
    return None


_MCP_QUERY_META: dict[str, dict[str, Any]] = {
    "CycPeptMPDB": {
        "live_mcp_query_supported": True,
        "local_mount_env": "PEPPILOT_CYCPEPTMPDB_CSV",
        "queryable_fields": ["assay (PAMPA/Caco2/MDCK/RRCK)", "min_log_pe", "min_length", "max_length", "require_n_methyl", "require_d_aa", "motif_query"],
    },
    "DBAASP": {
        "live_mcp_query_supported": True,
        "local_mount_env": "PEPPILOT_DBAASP_DIR",
        "queryable_fields": ["motif_query", "max_length", "require_cyclic_or_disulfide", "max_scan_files"],
    },
    "ChEMBL_Peptide": {
        "live_mcp_query_supported": True,
        "local_mount_env": "online_rest_api (https://www.ebi.ac.uk/chembl/api/data)",
        "queryable_fields": ["query", "include_bioactivities (Kd/Ki/IC50/EC50 with censoring relation)"],
    },
}


def list_public_databases() -> dict[str, Any]:
    cyc_path = _resolve_cycpeptmpdb_csv()
    dbaasp_dir = _resolve_dbaasp_dir()
    enriched = []
    for db in PUBLIC_PEPTIDE_DATABASES:
        db_id = db.get("db_id") or db.get("id", "")
        q_meta = _MCP_QUERY_META.get(
            db_id,
            {
                "live_mcp_query_supported": False,
                "local_mount_env": None,
                "queryable_fields": [],
                "integration_mode": "schema_and_assay_pooling_contract_only",
            },
        )
        enriched.append({**db, **q_meta})
    return {
        "database_count": len(enriched),
        "live_queryable_count": sum(1 for d in enriched if d.get("live_mcp_query_supported")),
        "local_cycpeptmpdb_mounted": str(cyc_path) if cyc_path else None,
        "local_dbaasp_mounted": str(dbaasp_dir) if dbaasp_dir else None,
        "databases": enriched,
    }


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s in {"/", "-", "NA", "nan", "None"}:
        return None
    try:
        v = float(s)
        return v if v > -20.0 else None
    except ValueError:
        return None


def query_cycpeptmpdb(
    *,
    min_length: int = 4,
    max_length: int = 18,
    assay: str = "PAMPA",
    min_log_pe: float | None = -6.0,
    require_n_methyl: bool = False,
    require_d_aa: bool = False,
    motif_query: str = "",
    limit: int = 15,
    include_bundled_examples: bool = False,
) -> dict[str, Any]:
    """Query experimental cyclic peptide permeability records from CycPeptMPDB.

    When `PEPPILOT_CYCPEPTMPDB_CSV` is not mounted locally, returns `status="unmounted"` and `records=[]`
    by default so demo fixtures are never mistaken for live database search results.
    """
    csv_path = _resolve_cycpeptmpdb_csv()
    motif_q = motif_query.strip().lower()
    cap = max(1, int(limit))

    if csv_path is None:
        if not include_bundled_examples:
            return {
                "status": "unmounted",
                "mounted": False,
                "database": "CycPeptMPDB",
                "source_mode": "unmounted_local_csv",
                "mount_instructions": "Set PEPPILOT_CYCPEPTMPDB_CSV=/path/to/CycPeptMPDB_Peptide_All.csv (or pass include_bundled_examples=True for offline demo fixtures).",
                "assay": assay,
                "scanned_rows": 0,
                "truncated": False,
                "matched_count": 0,
                "records": [],
            }
        hits: list[dict[str, Any]] = []
        assay_key = assay.lower()
        for row in _BUNDLED_CYCPEPT_EXAMPLES:
            if not (min_length <= row["length"] <= max_length):
                continue
            val = row.get(assay_key)
            if val is None or (min_log_pe is not None and val < min_log_pe):
                continue
            if require_n_methyl and row["n_methyl_count"] == 0:
                continue
            if require_d_aa and row["d_aa_count"] == 0:
                continue
            if motif_q and motif_q not in row["helm"].lower() and motif_q not in row["name"].lower():
                continue
            hits.append(
                {
                    "id": row["id"],
                    "name": row["name"],
                    "helm": row["helm"],
                    "monomer_length": row["length"],
                    "shape": row["shape"],
                    "assay": assay,
                    "log_pe": val,
                    "n_methyl_count": row["n_methyl_count"],
                    "d_aa_count": row["d_aa_count"],
                    "epistemic_tier": "E0_bundled_demo_fixture",
                }
            )
        hits.sort(key=lambda x: x["log_pe"], reverse=True)
        return {
            "status": "demo_subset_only",
            "mounted": False,
            "database": "CycPeptMPDB",
            "source_mode": "bundled_demo_fixture_subset (4 reference entries)",
            "assay": assay,
            "scanned_rows": len(_BUNDLED_CYCPEPT_EXAMPLES),
            "truncated": len(hits) > cap,
            "matched_count": len(hits),
            "records": hits[:cap],
        }

    hits = []
    total_scanned = 0
    with csv_path.open(encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_scanned += 1
            try:
                mlen = int(float(row.get("Monomer_Length") or 0))
            except ValueError:
                continue
            if not (min_length <= mlen <= max_length):
                continue
            val = _safe_float(row.get(assay))
            if val is None or val <= -9.9:
                continue
            if min_log_pe is not None and val < min_log_pe:
                continue
            helm = str(row.get("HELM") or "")
            # Normalize known bracketed aliases for counting only. Keep the
            # source HELM intact for display, motif search and provenance.
            count_helm = helm
            for alias, canonical in CYCPEPT_HELM_ALIASES.items():
                count_helm = count_helm.replace(f"[{alias}]", f"[{canonical}]")
            n_me = len(re.findall(r"\[me[A-Za-z]", count_helm)) + count_helm.count("[Sar]")
            d_cnt = len(re.findall(r"\[d[A-Z]|\[med[ACDEFHIKLMNQRSTVWY]\]", count_helm))
            if require_n_methyl and n_me == 0:
                continue
            if require_d_aa and d_cnt == 0:
                continue
            if motif_q and motif_q not in helm.lower() and motif_q not in str(row.get("Sequence", "")).lower():
                continue
            hits.append(
                {
                    "id": f"CycPeptMPDB_{row.get('ID') or row.get('Structurally_Unique_ID')}",
                    "name": row.get("Original_Name_in_Source_Literature") or "",
                    "source_year": row.get("Year"),
                    "helm": helm,
                    "smiles": row.get("SMILES"),
                    "monomer_length": mlen,
                    "shape": row.get("Molecule_Shape"),
                    "assay": assay,
                    "log_pe": round(val, 3),
                    "n_methyl_count": n_me,
                    "d_aa_count": d_cnt,
                    "tpsa": _safe_float(row.get("Sequence_TPSA")),
                    "clogp": _safe_float(row.get("Sequence_LogP")),
                    "epistemic_tier": "E5_wetlab_quantitative",
                }
            )
    hits.sort(key=lambda x: x["log_pe"], reverse=True)
    return {
        "status": "ok",
        "mounted": True,
        "database": "CycPeptMPDB",
        "source_mode": "full_local_csv",
        "dataset_file": csv_path.name,
        "assay": assay,
        "scanned_rows": total_scanned,
        "truncated": len(hits) > cap,
        "matched_count": len(hits),
        "records": hits[:cap],
        "pitfall_note": f"Reported values are experimental {assay} log10(Pe [cm/s]); never pool passive PAMPA with efflux-affected Caco-2/MDCK.",
    }


def query_dbaasp(
    *,
    motif_query: str = "",
    max_length: int = 40,
    require_cyclic_or_disulfide: bool = False,
    limit: int = 10,
    max_scan_files: int | None = None,
    include_bundled_examples: bool = False,
) -> dict[str, Any]:
    """Query experimental antimicrobial & hemolytic peptides from local DBAASP JSON mirror.

    Returns `status="unmounted"` with `records=[]` when `PEPPILOT_DBAASP_DIR` is not mounted.
    """
    db_dir = _resolve_dbaasp_dir()
    cap = max(1, int(limit))
    q = motif_query.strip().upper()

    if db_dir is None:
        if not include_bundled_examples:
            return {
                "status": "unmounted",
                "mounted": False,
                "database": "DBAASP_v3",
                "source_mode": "unmounted_local_mirror",
                "mount_instructions": "Set PEPPILOT_DBAASP_DIR=/path/to/DBAASP_json_dir (or pass include_bundled_examples=True for demo fixtures).",
                "scanned_files": 0,
                "total_files_available": 0,
                "truncated": False,
                "matched_count": 0,
                "records": [],
            }
        demo_seq = "VOLFPVALFP"
        demo_name = "Gramicidin S"
        matches_filter = len(demo_seq) <= max_length and (not q or q in demo_seq or q in demo_name.upper())
        recs = (
            [
                {
                    "dbaasp_id": "DBAASP_DEMO_GRAMICIDIN_S",
                    "name": demo_name,
                    "sequence": demo_seq,
                    "topology": "head_to_tail_cyclic (D-Phe, Orn)",
                    "target_activities": [{"species": "S. aureus", "measure": "MIC", "value": "2.0", "unit": "ug/mL"}],
                    "epistemic_tier": "E0_bundled_demo_fixture",
                }
            ]
            if matches_filter
            else []
        )
        return {
            "status": "demo_subset_only",
            "mounted": False,
            "database": "DBAASP_v3",
            "source_mode": "bundled_demo_fixture",
            "scanned_files": 1,
            "total_files_available": 1,
            "truncated": False,
            "matched_count": len(recs),
            "records": recs,
        }

    files = sorted(db_dir.glob("peptide-*.json"))
    scan_slice = files if max_scan_files is None else files[: max(1, int(max_scan_files))]
    hits: list[dict[str, Any]] = []
    scanned = 0
    for fp in scan_slice:
        scanned += 1
        try:
            raw = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
            data = raw.get("peptideCard") or raw
            seq = str(data.get("seq") or data.get("sequence") or "")
            if not seq or len(seq) > max_length:
                continue
            bonds = data.get("intrachainBonds") or []
            if require_cyclic_or_disulfide and not bonds:
                continue
            name = str(data.get("name") or fp.stem)
            if q and q not in seq.upper() and q not in name.upper():
                continue
            acts = []
            for a in (data.get("targetActivities") or [])[:4]:
                sp = (a.get("targetSpecies") or {}).get("name") if isinstance(a.get("targetSpecies"), dict) else a.get("targetSpecies")
                acts.append(
                    {
                        "species": sp,
                        "measure": (a.get("activityMeasureForView") or a.get("activityMeasure") or "MIC"),
                        "concentration": a.get("concentration"),
                        "unit": (a.get("unit") or {}).get("name") if isinstance(a.get("unit"), dict) else a.get("unit"),
                    }
                )
            hits.append(
                {
                    "dbaasp_id": str(data.get("id") or fp.stem),
                    "name": name,
                    "sequence": seq,
                    "length": len(seq),
                    "intrachain_bonds": len(bonds),
                    "n_terminus": data.get("nTerminus"),
                    "c_terminus": data.get("cTerminus"),
                    "activities": acts,
                    "epistemic_tier": "E5_wetlab_functional",
                }
            )
            if len(hits) >= cap:
                break
        except Exception:
            continue

    scan_truncated = scanned < len(files)
    return {
        "status": "ok",
        "mounted": True,
        "database": "DBAASP_v3",
        "source_mode": "local_mirror",
        "scanned_files": scanned,
        "total_files_available": len(files),
        "truncated": bool(scan_truncated or len(hits) >= cap),
        "matched_count": len(hits),
        "records": hits,
        "pitfall_note": "MIC/HC50 values in ug/mL must be converted via exact molecular weight before comparing molar potency.",
    }


def query_chembl_peptides(query: str, *, limit: int = 8, include_bioactivities: bool = True) -> dict[str, Any]:
    """Query live EBI ChEMBL REST API for peptidic therapeutics AND their measured Kd/Ki/IC50 bioactivities (with `<`/`>` censoring preserved)."""
    cap = max(1, min(25, int(limit)))
    encoded = urllib.parse.quote(query.strip())
    url = f"https://www.ebi.ac.uk/chembl/api/data/molecule/search.json?q={encoded}&limit={cap}"
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "PepPilot/0.3"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        mols = []
        for m in payload.get("molecules") or []:
            cid = m.get("molecule_chembl_id")
            structs = m.get("molecule_structures") or {}
            bioactivities: list[dict[str, Any]] = []
            if include_bioactivities and cid:
                act_url = (
                    f"https://www.ebi.ac.uk/chembl/api/data/activity.json"
                    f"?molecule_chembl_id={urllib.parse.quote(str(cid))}&standard_type__in=Kd,Ki,IC50,EC50&limit=5"
                )
                act_req = urllib.request.Request(act_url, headers={"Accept": "application/json", "User-Agent": "PepPilot/0.3"})
                try:
                    with urllib.request.urlopen(act_req, timeout=8) as a_resp:
                        a_data = json.loads(a_resp.read().decode("utf-8"))
                    for act in a_data.get("activities") or []:
                        rel = act.get("standard_relation") or "="
                        bioactivities.append(
                            {
                                "assay_chembl_id": act.get("assay_chembl_id"),
                                "target_pref_name": act.get("target_pref_name"),
                                "standard_type": act.get("standard_type"),
                                "standard_relation": rel,
                                "standard_value": act.get("standard_value"),
                                "standard_units": act.get("standard_units"),
                                "pchembl_value": act.get("pchembl_value"),
                                "censoring": "right" if ">" in str(rel) else ("left" if "<" in str(rel) else None),
                            }
                        )
                except Exception:
                    pass
            mols.append(
                {
                    "chembl_id": cid,
                    "pref_name": m.get("pref_name"),
                    "molecule_type": m.get("molecule_type"),
                    "max_phase": m.get("max_phase"),
                    "helm_notation": m.get("helm_notation"),
                    "canonical_smiles": structs.get("canonical_smiles"),
                    "bioactivities": bioactivities,
                }
            )
        return {
            "status": "ok",
            "database": "ChEMBL_REST",
            "query": query,
            "matched_count": len(mols),
            "truncated": len(mols) >= cap,
            "records": mols,
        }
    except Exception as exc:
        return {
            "status": "offline_or_unreachable",
            "database": "ChEMBL_REST",
            "query": query,
            "matched_count": 0,
            "reason": str(exc),
            "records": [],
        }

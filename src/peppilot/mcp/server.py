"""Standalone MCP 2025-11-25 JSON-RPC 2.0 stdio server for PepPilot × OpenAI Codex CLI (and Claude Code).

Zero external MCP SDK dependency (100% pure Python stdlib JSON-RPC 2.0 transport + optional RDKit/scientific modules).
Exposes 16 high-rigor peptide discovery, verification, surrogate optimization, epistemic/ATMS, and controlled job tools
under the unified `peppilot_*` namespace:

1. Notation & Chemistry:
   - `peppilot_compile_notation`: Compile BILN / HELM / sequence into RDKit-verified chemical_spec, formula, mass, charge & SHA-256 hash.
   - `peppilot_score_developability`: Deterministic macrocycle/bicycle bRo5 permeability, TPSA, HBD, protease & oxidation liability pre-gate.
2. Target Research & De Novo / Med-Chem Design:
   - `peppilot_assess_target_pdb`: Retrieve RCSB PDB mmCIF and compute independent chain/residue/missing-region inventory.
   - `peppilot_prepare_boltzgen_spec`: Create target-conditioned BoltzGen cyclic/bicyclic binder design YAML + project raw proposals to verified BILN.
   - `peppilot_enumerate_modifications`: Anchor-protected monomer-level medicinal chemistry modifications (N-methyl, D-AA, NNAA bioisosteres, point mutants).
   - `peppilot_propose_pareto_batch`: Censoring-aware Laplace-Tobit GP (`CensoredMultiObjectiveGP`) multi-objective Pareto next-round batch proposal.
3. Four-Stage Deterministic Scientific Validators:
   - `peppilot_validate_stage`: Run `graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, or `md_stability/1.0` independently on artifacts.
4. Two-Tier Controlled Scientific Jobs (`exploratory_template` & `production_qualified`):
   - `peppilot_catalog_domain_tools`: List the 14 pinned domain tools (RDKit, Boltz, xTB, P2Rank, DiffDock, AMBER/OpenMM, Vina, CPMP) and SHA-256 pins.
   - `peppilot_job_profiles`: List registered operator profiles and exploratory template slots.
   - `peppilot_job_submit`: Submit an exploratory or production job with explicit resource budgets and slot values.
   - `peppilot_job_manage`: Check `status`, `collect` normalized/validated deliverables, `cancel`, or `resume` a persistent job.
5. Epistemic Claims, ATMS Rollback, Skills & Tamper-Evident Lineage (from `bioma-infra` core):
   - `peppilot_epistemic_claim`: Register testable scientific hypotheses, ingest supporting/refuting evidence, or run dependency-directed ATMS rollback.
   - `peppilot_fork_audit`: Compare competing computational/experimental methodology forks to detect scale flips or sign inversions.
   - `peppilot_search_skills`: Search curated peptide/structural `SKILL.md` modules.
   - `peppilot_read_skill`: Read a registered `SKILL.md` protocol.
   - `peppilot_backtrack_lineage`: Verify SHA-256 hash-chained `journal.jsonl` and trace full DAG provenance in `lineage.json`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from ..chemistry.notation import parse_notation
from ..design.generators import (
    MonomerOptimizationEngine,
    TargetConditionedGenerator,
    score_macrocycle_developability,
)
from ..infra.bus.skill_loader import SkillRegistry
from ..infra.bus.skill_runtime import SkillRuntime
from ..infra.core.epistemic import ClaimContract, EpistemicEngine, EvidenceObservation, EvidencePacket
from ..infra.core.journal import ScientificJournal
from ..infra.core.lineage import LineageGraph
from ..infra.verifier.fork_probe import ForkVariant, evaluate_forks, format_markdown_report
from ..jobs.broker import Broker
from ..jobs.catalog import catalog as domain_catalog
from ..jobs.contracts import artifact_reference
from ..validators.suite import VALIDATOR_REGISTRY, resolve_validator

PROTOCOL_VERSION = "2025-11-25"
SUPPORTED_VERSIONS = {"2024-11-05", "2025-03-26", "2025-06-18", PROTOCOL_VERSION}


class PepPilotMCPServer:
    """Zero-bloat MCP JSON-RPC 2.0 stdio server powering PepPilot inside Codex CLI."""

    def __init__(
        self,
        *,
        repo_root: str | Path | None = None,
        skill_roots: list[str | Path] | None = None,
        registry_path: str | Path | None = None,
        job_root: str | Path | None = None,
        workspace_dir: str | Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[3]).resolve()
        default_skills = [self.repo_root / "skills" / "peppilot"]
        if (self.repo_root / "skills" / "model_capabilities" / "our-skills").is_dir():
            default_skills.append(self.repo_root / "skills" / "model_capabilities" / "our-skills")
        self.skills = SkillRegistry([str(p) for p in (skill_roots or default_skills) if Path(p).exists()])
        self.skill_runtime = SkillRuntime(registry=self.skills)
        self.registry_path = str(registry_path or os.environ.get("PEPPILOT_REGISTRY") or os.environ.get("BIOMA_PEPTIDE_REGISTRY") or "")
        self.job_root = str(job_root or os.environ.get("PEPPILOT_JOB_ROOT") or os.environ.get("BIOMA_PEPTIDE_JOB_ROOT") or "")
        self.workspace_dir = Path(workspace_dir or os.environ.get("PEPPILOT_WORKSPACE") or (self.repo_root / ".peppilot_workspace")).resolve()
        self.optimizer = MonomerOptimizationEngine()
        self.generator = TargetConditionedGenerator()
        self.epistemic = EpistemicEngine()
        self.initialized = False

    def _broker(self) -> Broker:
        if not self.registry_path or not self.job_root:
            raise ValueError(
                "Controlled job registry is not configured. Pass --registry / --job-root or set PEPPILOT_REGISTRY and PEPPILOT_JOB_ROOT."
            )
        return Broker(self.job_root, self.registry_path)

    def tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "peppilot_compile_notation",
                "description": "Deterministically compile BILN, HELM v2, or canonical sequence (linear, head-to-tail cyclic, disulfide, lactam, or TBMB/TATA/DBMB bicyclic with D-AA, N-methyl, and NNAAs) into an RDKit-verified chemical_spec, canonical BILN/HELM, exact mass, charge, and SHA-256 chemical_hash.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "notation": {"type": "string", "description": "e.g. 'ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)' or 'cyclo(G-A-V-dA-meL-Aib-F)'"},
                        "pH": {"type": "number", "default": 7.4},
                        "verify_rdkit": {"type": "boolean", "default": True},
                    },
                    "required": ["notation"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_score_developability",
                "description": "Evaluate deterministic atomistic & monomer-level developability metrics for a peptide/macrocycle/bicycle (exact MW, TPSA, HBD, HBA, cLogP, trypsin/chymotrypsin protease cleavage liabilities, oxidation sites, and macrocycle passive permeability index).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "notation": {"type": "string"},
                        "pH": {"type": "number", "default": 7.4},
                    },
                    "required": ["notation"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_assess_target_pdb",
                "description": "Download an experimental PDB mmCIF from RCSB and compute an independently checked inventory of chains, residue spans, missing regions, hetero components, and finite coordinates before receptor preparation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"pdb_id": {"type": "string", "description": "4-character PDB ID e.g. '4GJT' or '9KKJ'"}},
                    "required": ["pdb_id"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_prepare_boltzgen_spec",
                "description": "Generate a reproducible, hash-pinned BoltzGen YAML specification for target-conditioned cyclic/bicyclic peptide binder design against receptor hotspot residues, and optionally project raw sequence proposals into RDKit-verified BILN.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "target_structure_path": {"type": "string"},
                        "target_chains": {"type": "array", "items": {"type": "string"}},
                        "hotspot_residues": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "integer"}}},
                        "min_length": {"type": "integer", "default": 8},
                        "max_length": {"type": "integer", "default": 16},
                        "modality": {"type": "string", "enum": ["cyclic", "disulfide_cyclic", "tbmb_bicyclic", "linear"], "default": "cyclic"},
                        "output_dir": {"type": "string"},
                        "num_designs": {"type": "integer", "default": 8},
                        "raw_sequences_to_project": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["target_structure_path", "target_chains", "hotspot_residues", "output_dir"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_enumerate_modifications",
                "description": "Generate anchor-protected monomer-level medicinal chemistry modifications (selective N-methylation, D-enantiomer protease shielding, NNAA bioisosteres Nle/Aib/Cha/Nal/Orn, and canonical point mutants without scrambling crosslink anchors).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "parent_notation": {"type": "string"},
                        "pH": {"type": "number", "default": 7.4},
                        "fixed_positions": {"type": "array", "items": {"type": "integer"}},
                        "enable_canonical_point_mutants": {"type": "boolean", "default": True},
                        "enable_n_methyl_scan": {"type": "boolean", "default": True},
                        "enable_d_enantiomer_shield": {"type": "boolean", "default": True},
                        "enable_nnaa_bioisosteres": {"type": "boolean", "default": True},
                        "max_candidates": {"type": "integer", "default": 60},
                    },
                    "required": ["parent_notation"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_propose_pareto_batch",
                "description": "Propose a strategy-diverse next-round candidate batch in BILN using PepPilot's censoring-aware Laplace-Tobit Gaussian Process (`CensoredMultiObjectiveGP`), supporting `<`/`>` censored Kd, MIC, or PAMPA measurements.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "parent_notation": {"type": "string"},
                        "history_records": {"type": "array", "items": {"type": "object"}},
                        "objectives": {"type": "array", "items": {"type": "object"}},
                        "batch_size": {"type": "integer", "default": 8},
                        "fixed_positions": {"type": "array", "items": {"type": "integer"}},
                        "pH": {"type": "number", "default": 7.4},
                        "seed": {"type": "integer", "default": 42},
                    },
                    "required": ["parent_notation", "objectives"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_validate_stage",
                "description": "Execute one of the 4 independent deterministic scientific validators (`graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, `md_stability/1.0`) over hash-checked artifacts.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "validator_name": {"type": "string", "enum": sorted(VALIDATOR_REGISTRY.keys())},
                        "root_dir": {"type": "string"},
                        "artifact_paths": {"type": "array", "items": {"type": "string"}, "description": "Relative paths inside root_dir"},
                        "validator_spec": {"type": "object"},
                    },
                    "required": ["validator_name", "root_dir", "artifact_paths", "validator_spec"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_catalog_domain_tools",
                "description": "Inspect the 14 registered atomistic peptide computation tools (RDKit topology/conformers, Boltz, GFN-xTB, P2Rank, DiffDock, AMBER/TLEaP/OpenMM relaxation, Vina rescoring, CPMP permeability) and their source SHA-256 hashes.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "peppilot_job_profiles",
                "description": "List operator-registered controlled job profiles (`exploratory_template` with dynamic parameter slots and `production_qualified` frozen profiles).",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "peppilot_job_submit",
                "description": "Submit a zero-trust persistent scientific computation job to the PepPilot supervisor with explicit resource budgets and optional exploratory template slot_values.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "profile": {"type": "string"},
                        "input_refs": {"type": "array", "items": {"type": "string"}},
                        "idempotency_key": {"type": "string"},
                        "resources": {"type": "object"},
                        "slot_values": {"type": "object"},
                    },
                    "required": ["profile", "input_refs", "idempotency_key", "resources"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_job_manage",
                "description": "Query `status`, `collect` normalized/scientifically-validated deliverables, `cancel`, or `resume` a persistent PepPilot computation job.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["status", "collect", "cancel", "resume", "reattach"]},
                        "job_id": {"type": "string"},
                    },
                    "required": ["action", "job_id"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_epistemic_claim",
                "description": "Manage testable scientific claims (`register`, `ingest_evidence`, `rollback`, `summary`) with Shiryaev-Roberts falsification and dependency-directed ATMS rollback.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["register", "ingest_evidence", "rollback", "summary"]},
                        "claim_id": {"type": "string"},
                        "statement": {"type": "string"},
                        "domain_scope": {"type": "object"},
                        "round_id": {"type": "string"},
                        "effect_value": {"type": "number"},
                        "producer_kind": {"type": "string", "default": "deterministic_validator"},
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_fork_audit",
                "description": "Compare a primary scientific score/prediction against competing methodology forks (e.g. RDKit vs Boltz conformers, DiffDock vs Vina, pH 6.0 vs 7.4) to flag 100x scale flips or sign inversions.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "primary_name": {"type": "string"},
                        "primary_value": {},
                        "variants": {"type": "array", "items": {"type": "object"}},
                    },
                    "required": ["primary_name", "primary_value", "variants"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_search_skills",
                "description": "Search mounted PepPilot peptide/structural `SKILL.md` workflow guides by keyword or domain.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "default": 10},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_read_skill",
                "description": "Read the full `SKILL.md` specification of a registered PepPilot skill.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"skill_id": {"type": "string"}},
                    "required": ["skill_id"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_backtrack_lineage",
                "description": "Verify tamper-evident SHA-256 `journal.jsonl` and `lineage.json` DAG integrity in a job/campaign root and backtrack full provenance for a node.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "work_dir": {"type": "string"},
                        "node_id": {"type": "string"},
                    },
                    "required": ["work_dir"],
                    "additionalProperties": False,
                },
            },
        ]

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "peppilot_compile_notation":
            comp = parse_notation(
                args["notation"],
                pH=float(args.get("pH", 7.4)),
                verify_rdkit=bool(args.get("verify_rdkit", True)),
            )
            return comp.to_dict()

        if name == "peppilot_score_developability":
            comp = parse_notation(args["notation"], pH=float(args.get("pH", 7.4)), verify_rdkit=True)
            return score_macrocycle_developability(comp)

        if name == "peppilot_assess_target_pdb":
            from ..jobs.target_research import assess

            raw = assess(str(args["pdb_id"]).strip())
            return json.loads(raw) if isinstance(raw, str) else raw

        if name == "peppilot_prepare_boltzgen_spec":
            res = self.generator.build_boltzgen_spec(
                target_structure_path=args["target_structure_path"],
                target_chains=list(args["target_chains"]),
                hotspot_residues=dict(args["hotspot_residues"]),
                peptide_length_range=(int(args.get("min_length", 8)), int(args.get("max_length", 16))),
                modality=str(args.get("modality", "cyclic")),
                output_dir=args["output_dir"],
                num_designs=int(args.get("num_designs", 8)),
            )
            if args.get("raw_sequences_to_project"):
                res["projected_verified_candidates"] = self.generator.project_raw_sequences_to_verified_biln(
                    list(args["raw_sequences_to_project"]),
                    modality=str(args.get("modality", "cyclic")),
                )
            return res

        if name == "peppilot_enumerate_modifications":
            return self.optimizer.enumerate_medicinal_modifications(
                args["parent_notation"],
                pH=float(args.get("pH", 7.4)),
                fixed_positions=args.get("fixed_positions"),
                enable_canonical_point_mutants=bool(args.get("enable_canonical_point_mutants", True)),
                enable_n_methyl_scan=bool(args.get("enable_n_methyl_scan", True)),
                enable_d_enantiomer_shield=bool(args.get("enable_d_enantiomer_shield", True)),
                enable_nnaa_bioisosteres=bool(args.get("enable_nnaa_bioisosteres", True)),
                max_candidates=int(args.get("max_candidates", 60)),
            )

        if name == "peppilot_propose_pareto_batch":
            return self.optimizer.propose_surrogate_pareto_batch(
                parent_notation=args["parent_notation"],
                history_records=list(args.get("history_records") or []),
                objectives=list(args["objectives"]),
                batch_size=int(args.get("batch_size", 8)),
                fixed_positions=args.get("fixed_positions"),
                pH=float(args.get("pH", 7.4)),
                seed=int(args.get("seed", 42)),
            )

        if name == "peppilot_validate_stage":
            root = Path(args["root_dir"]).resolve(strict=True)
            spec = dict(args["validator_spec"])
            spec["name"] = args["validator_name"]
            ident = {"adhoc_validation": True}
            refs = [
                artifact_reference(root, rel, job_id="adhoc-validate", identity=ident)
                for rel in args["artifact_paths"]
            ]
            validator = resolve_validator(spec)
            return validator(root, refs, ident)

        if name == "peppilot_catalog_domain_tools":
            rows = domain_catalog(self.repo_root)
            return {"tool_count": len(rows), "tools": rows}

        if name == "peppilot_job_profiles":
            b = self._broker()
            return {
                "status": "ok",
                "profiles": [
                    {
                        "profile_id": pid,
                        "tier": p.get("tier", "production_qualified"),
                        "method": p["method"],
                        "purpose": p.get("purpose"),
                        "approved": p.get("approved", False),
                        "inputs": p.get("inputs", []),
                        "parameter_slots": p.get("parameter_slots", {}),
                        "resource_caps": p.get("resource_caps"),
                    }
                    for pid, p in b.registry.get("profiles", {}).items()
                ],
            }

        if name == "peppilot_job_submit":
            b = self._broker()
            return b.submit(
                profile=args["profile"],
                input_refs=list(args["input_refs"]),
                idempotency_key=args["idempotency_key"],
                resources=dict(args["resources"]),
                slot_values=args.get("slot_values"),
            )

        if name == "peppilot_job_manage":
            b = self._broker()
            action = args["action"]
            jid = args["job_id"]
            return getattr(b, action)(jid)

        if name == "peppilot_epistemic_claim":
            act = args["action"]
            if act == "register":
                cid = args["claim_id"]
                stmt = args.get("statement", cid)
                contract = ClaimContract(
                    claim_id=cid,
                    statement=stmt,
                    metric=str(args.get("metric", "effect")),
                    direction="greater_than",
                    null_threshold=0.0,
                    alt_effect_size=0.5,
                    scope=dict(args.get("domain_scope") or {}),
                )
                node = self.epistemic.register_claim(contract)
                return {"status": "registered", "claim": node.to_dict()}
            if act == "ingest_evidence":
                import hashlib as _hl

                rid = str(args.get("round_id", "r1"))
                val = float(args.get("effect_value", 0.0))
                ev_id = f"ev_{rid}_{len(self.epistemic.evidence_order) + 1}"
                sha = _hl.sha256(f"{ev_id}:{val}".encode()).hexdigest()
                pkt = EvidencePacket(
                    evidence_id=ev_id,
                    source_receipt_sha256=sha,
                    observations=[
                        EvidenceObservation(
                            candidate_id=f"cand_{rid}",
                            metric=str(args.get("metric", "effect")),
                            value=val,
                            censor_flag=args.get("censor_flag"),
                        )
                    ],
                    assumptions={rid},
                )
                res = self.epistemic.ingest_evidence(pkt, claim_ids=[args["claim_id"]] if args.get("claim_id") else None)
                return {k: v.to_dict() for k, v in res.items()}
            if act == "rollback":
                rid = str(args.get("round_id", "r1"))
                return self.epistemic.invalidate_assumption(rid, reason="contaminated_or_invalidated_round")
            return self.epistemic.summary()

        if name == "peppilot_fork_audit":
            variants = [ForkVariant(**v) for v in args["variants"]]
            audit = evaluate_forks(
                primary_name=args["primary_name"],
                primary_value=args["primary_value"],
                variants=variants,
            )
            return {**audit, "markdown": format_markdown_report(audit)}

        if name == "peppilot_search_skills":
            return {
                "skills": self.skills.search_skills(
                    query=str(args.get("query") or ""),
                    limit=int(args.get("limit", 10)),
                )
            }

        if name == "peppilot_read_skill":
            return {"skill_id": args["skill_id"], "markdown": self.skills.read_skill(args["skill_id"])}

        if name == "peppilot_backtrack_lineage":
            wdir = Path(args["work_dir"]).resolve(strict=True)
            j_path = wdir / "journal.jsonl"
            l_path = wdir / "lineage.json"
            out: dict[str, Any] = {"work_dir": str(wdir)}
            if j_path.is_file():
                first = json.loads(j_path.read_text(encoding="utf-8").splitlines()[0])
                journal = ScientificJournal(j_path, run_id=first["run_id"])
                out["journal"] = {"verified": True, **journal.summary()}
            if l_path.is_file():
                lg = LineageGraph.load(l_path)
                out["lineage_integrity"] = lg.verify_integrity()
                if args.get("node_id") and args["node_id"] in lg.nodes:
                    out["provenance_chain"] = lg.trace_provenance(args["node_id"])
            return out

        raise KeyError(f"Unknown MCP tool: {name}")

    def handle_rpc(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "notifications/initialized":
            self.initialized = True
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "initialize":
            client_ver = str(params.get("protocolVersion") or PROTOCOL_VERSION)
            negotiated = client_ver if client_ver in SUPPORTED_VERSIONS else PROTOCOL_VERSION
            self.initialized = True
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {"listChanged": False}, "resources": {"listChanged": False}},
                    "serverInfo": {"name": "peppilot-mcp", "version": "0.2.0"},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": self.tool_definitions()}}

        if method == "resources/list":
            res_list = [
                {
                    "uri": f"peppilot://skills/{s['id']}",
                    "name": s["name"],
                    "description": s["description"],
                    "mimeType": "text/markdown",
                }
                for s in self.skills.list_skills()
            ]
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"resources": res_list}}

        if method == "resources/read":
            uri = str(params.get("uri", ""))
            if uri.startswith("peppilot://skills/"):
                sid = uri.removeprefix("peppilot://skills/")
                md = self.skills.read_skill(sid)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": md}]},
                }
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"}}

        if method == "tools/call":
            t_name = str(params.get("name", ""))
            t_args = dict(params.get("arguments") or {})
            try:
                payload = self.call_tool(t_name, t_args)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                }
            except Exception as exc:
                err_payload = {"error": type(exc).__name__, "message": str(exc)}
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}],
                        "isError": True,
                    },
                }

        if msg_id is not None:
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        return None

    def serve_stdio(self) -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.handle_rpc(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="peppilot-mcp", description="PepPilot MCP 2025-11-25 stdio server for Codex CLI")
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--skills-dir", action="append", default=None)
    parser.add_argument("--registry", default=None)
    parser.add_argument("--job-root", default=None)
    args = parser.parse_args(argv)
    server = PepPilotMCPServer(
        repo_root=args.repo_root,
        skill_roots=args.skills_dir,
        registry_path=args.registry,
        job_root=args.job_root,
    )
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Two-tier controlled scientific job broker for PepPilot.

Supports two governance tiers while preserving zero-trust path/command isolation:
1. `production_qualified` (default / strict frozen profile):
   Identical to original PepPilot-Peptide fail-closed contract: all inputs, hashes, arguments,
   receptor policy, and (for MD) `production_gate` + `worker_qualification_ref` are pre-frozen
   by the operator.
2. `exploratory_template` (`tier: "exploratory_template"`):
   Operator pins executables, source hashes, resource caps, and an explicit `parameter_slots`
   whitelist schema (e.g. `notation` BILN/HELM string, `base_seed`, `target_ensemble_size`,
   `pH`, `solvent`). The Agent supplies `slot_values` (never raw shell strings or host paths!).
   The Broker deterministically compiles BILN/HELM notations into immutable `chemical_spec` JSON
   snapshots inside the job directory, binds their SHA-256 into `request.json` and `ScientificJournal`,
   and unblocks multi-round autonomous sequence/macrocycle exploration without loosening security.

Also generalizes docking receptor/charge policies (`allowed_charges` or `expected_charge` instead of
hardcoding `+5` only, and explicit `retain_cofactors` / `receptor_policy` matching) and expands
registered domain methods to all 16 peptide structure, docking, relaxation, permeability, and MD stages.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from typing import Any

from .contracts import (
    TOOLS,
    artifact_reference,
    confined,
    digest,
    normalize,
    sha256,
    verify_reference,
)
from ..chemistry.notation import parse_notation
from ..infra.core.journal import ScientificJournal
from ..infra.core.lineage import LineageGraph
from ..validators.suite import resolve_validator

ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
TERMINAL = {"completed", "failed", "cancelled", "timed_out", "interrupted", "blocked"}

EXTENDED_TOOLS = {
    **TOOLS,
    "parameterize_tbmb_scaffold": "tbmb_bicyclic_docking",
    "relax_complexes": "tbmb_bicyclic_docking",
    "predict_cyclic_peptide_permeability": "peptide_permeability",
    "predict_cyclic_peptide_structure": "peptide_structure",
    "tbmb_md_stage_a": "tbmb_md_stage_a",
    "tbmb_md_build": "tbmb_md_build",
    "tbmb_md_minimize": "tbmb_md_minimize",
    "tbmb_md_equilibrate": "tbmb_md_equilibrate",
}


def write_json(path: str | Path, value: Any) -> None:
    p = Path(path)
    temp = p.with_name(p.name + "." + uuid.uuid4().hex + ".tmp")
    with temp.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(p)


def process_identity(pid: int | None) -> str | None:
    if pid is None:
        return None
    try:
        data = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if data[0] == "Z":
            return None
        return data[19]
    except (OSError, IndexError):
        return None


def job_identity(request: dict[str, Any]) -> dict[str, Any]:
    return {
        **request["profile"]["identity"],
        "config": request["fingerprint"],
        "inputs": {ref: item["sha256"] for ref, item in request["inputs"].items()},
    }


def _validate_slot_values(slot_schema: dict[str, dict[str, Any]], slot_values: dict[str, Any]) -> dict[str, Any]:
    """Deterministically validate Agent-supplied slot values against operator whitelist."""
    unknown = set(slot_values) - set(slot_schema)
    if unknown:
        raise ValueError(f"disallowed_template_slots:{sorted(unknown)}")

    resolved: dict[str, Any] = {}
    for key, rules in slot_schema.items():
        if key in slot_values:
            val = slot_values[key]
        elif "default" in rules:
            val = rules["default"]
        elif rules.get("required", False):
            raise ValueError(f"missing_required_template_slot:{key}")
        else:
            continue

        kind = rules.get("type", "string")
        if kind == "integer":
            if type(val) is not int:
                raise ValueError(f"slot_{key}_must_be_int")
            if "min" in rules and val < rules["min"]:
                raise ValueError(f"slot_{key}_below_min")
            if "max" in rules and val > rules["max"]:
                raise ValueError(f"slot_{key}_above_max")
        elif kind == "number":
            if type(val) not in (int, float) or type(val) is bool:
                raise ValueError(f"slot_{key}_must_be_number")
            if "min" in rules and float(val) < float(rules["min"]):
                raise ValueError(f"slot_{key}_below_min")
            if "max" in rules and float(val) > float(rules["max"]):
                raise ValueError(f"slot_{key}_above_max")
            val = float(val)
        elif kind == "enum":
            if val not in rules.get("choices", []):
                raise ValueError(f"slot_{key}_not_in_enum")
        elif kind == "peptide_notation":
            if not isinstance(val, str) or len(val) > 512 or "/" in val or "\\" in val or ".." in val:
                raise ValueError(f"slot_{key}_invalid_notation")
        elif kind == "string":
            if not isinstance(val, str) or len(val) > int(rules.get("max_length", 128)):
                raise ValueError(f"slot_{key}_invalid_string")
            # Strictly forbid path traversal or shell metacharacters in string slots
            if any(ch in val for ch in ("/", "\\", "..", ";", "|", "&", "$", "`", ">", "<")):
                raise ValueError(f"slot_{key}_contains_forbidden_characters")
        else:
            raise ValueError(f"unsupported_slot_schema_type:{kind}")
        resolved[key] = val
    return resolved


def _substitute_slots(obj: Any, resolved_slots: dict[str, Any]) -> Any:
    if isinstance(obj, dict):
        return {k: _substitute_slots(v, resolved_slots) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute_slots(v, resolved_slots) for v in obj]
    if isinstance(obj, str) and obj.startswith("$slot:"):
        s_name = obj.removeprefix("$slot:")
        if s_name not in resolved_slots:
            raise ValueError(f"unbound_template_slot:{s_name}")
        return resolved_slots[s_name]
    return obj


class Broker:
    """Two-tier zero-trust job broker with append-only SHA-256 ScientificJournal & LineageGraph."""

    def __init__(self, root: str | Path, registry: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.registry_path = Path(registry).resolve(strict=True)
        self.registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
        self.db = self.root / "jobs.sqlite3"
        self.journal = ScientificJournal(self.root / "journal.jsonl", run_id="peppilot-broker")
        self.lineage_path = self.root / "lineage.json"
        with self.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, idem TEXT UNIQUE, fingerprint TEXT, created REAL)"
            )

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db, timeout=30)
        db.execute("PRAGMA journal_mode=WAL")
        try:
            with db:
                yield db
        finally:
            db.close()

    def _load_lineage(self) -> LineageGraph:
        if self.lineage_path.exists():
            return LineageGraph.load(self.lineage_path)
        return LineageGraph(experiment_id="peppilot-broker")

    def directory(self, job_id: str) -> Path:
        if not ID.fullmatch(job_id):
            raise ValueError("invalid_job_id")
        with self.connect() as db:
            if not db.execute("SELECT id FROM jobs WHERE id=?", (job_id,)).fetchone():
                raise ValueError("unknown_job_id")
        return self.root / job_id

    def _verify_docking_policy(self, profile: dict[str, Any]) -> None:
        policy = profile.get("task_profile", {})
        if not policy.get("target_id") or not policy.get("target_domain") or not policy.get("retain_chains"):
            raise ValueError("blocked_profile_missing_target_or_chain_scope")
        allowed_policies = {"retain_selected_polymer_only", "retain_polymer_and_explicit_cofactors"}
        if policy.get("receptor_policy") not in allowed_policies:
            raise ValueError("blocked_profile_outside_supported_receptor_policy")
        if policy.get("receptor_policy") == "retain_polymer_and_explicit_cofactors" and not policy.get("retain_cofactors"):
            raise ValueError("explicit_cofactor_list_required")
        # Generalized charge policy: supports legacy exact `ligand_charge` OR `allowed_charges` list
        if "ligand_charge" not in policy and "allowed_charges" not in policy:
            raise ValueError("blocked_profile_missing_charge_constraint")
        if "ligand_charge" in policy and type(policy["ligand_charge"]) is not int:
            raise ValueError("invalid_ligand_charge_constraint")
        if "allowed_charges" in policy and (
            not isinstance(policy["allowed_charges"], list)
            or not policy["allowed_charges"]
            or any(type(c) is not int for c in policy["allowed_charges"])
        ):
            raise ValueError("invalid_allowed_charges_constraint")

    def submit(
        self,
        *,
        profile: str,
        input_refs: list[str],
        idempotency_key: str,
        resources: dict[str, int],
        slot_values: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not ID.fullmatch(idempotency_key):
            raise ValueError("invalid_idempotency_key")
        raw_p = self.registry["profiles"].get(profile)
        if not raw_p:
            raise ValueError("unregistered_profile")
        p = json.loads(json.dumps(raw_p))
        tier = p.get("tier", "production_qualified")
        if tier not in {"production_qualified", "exploratory_template"}:
            raise ValueError("invalid_profile_tier")

        if p.get("purpose") in {"production_md", "md_canary"} or p.get("method") == "tbmb_md_production":
            if tier == "exploratory_template":
                raise ValueError("blocked_production_md_cannot_use_exploratory_template")
            from .admission import production_gate

            production_gate(p, self.registry)

        if p.get("approved") is not True or not p.get("review_id"):
            raise ValueError("blocked_unreviewed_profile")

        if slot_values and tier != "exploratory_template":
            raise ValueError("blocked_slot_values_not_allowed_on_frozen_profile")

        resolved_slots: dict[str, Any] = {}
        compiled_peptide = None
        if tier == "exploratory_template":
            resolved_slots = _validate_slot_values(p.get("parameter_slots", {}), slot_values or {})
            if "arguments" in p:
                p["arguments"] = _substitute_slots(p["arguments"], resolved_slots)
            # If a peptide_notation slot is present, compile deterministically via BILN/HELM compiler!
            for s_key, s_rule in p.get("parameter_slots", {}).items():
                if s_rule.get("type") == "peptide_notation" and s_key in resolved_slots:
                    ph_val = float(resolved_slots.get("pH", p.get("default_pH", 7.4)))
                    compiled_peptide = parse_notation(resolved_slots[s_key], pH=ph_val, verify_rdkit=True)
                    p.setdefault("identity", {})["chemical_hash"] = compiled_peptide.chemical_hash
                    p["identity"]["canonical_biln"] = compiled_peptide.canonical_biln
                    p["identity"]["total_charge"] = compiled_peptide.total_charge
                    # Auto-bind graph/1.0 validator if RDKit compiled an exact isomeric SMILES and profile asks for auto_graph_validation
                    if p.get("auto_graph_validator") and compiled_peptide.isomeric_smiles:
                        from rdkit import rdBase

                        cand_id = str(resolved_slots.get("candidate_id", "cand_01"))
                        art_rel = p["auto_graph_validator"]["artifact"]
                        p["candidates"] = [cand_id]
                        p["validator"] = {
                            "name": "graph/1.0",
                            "rdkit_version": rdBase.rdkitVersion,
                            "candidates": {
                                cand_id: {
                                    "artifact": art_rel,
                                    "smiles": compiled_peptide.isomeric_smiles,
                                    "charge": compiled_peptide.total_charge,
                                }
                            },
                        }

        if p.get("method") in {
            "prepare_receptor",
            "detect_pockets",
            "diffdock_screen",
            "vina_refine",
            "parameterize_tbmb_scaffold",
            "relax_complexes",
        }:
            self._verify_docking_policy(p)
            if compiled_peptide is not None:
                pol = p["task_profile"]
                allowed_c = pol.get("allowed_charges", [pol["ligand_charge"]] if "ligand_charge" in pol else [])
                if compiled_peptide.total_charge not in allowed_c:
                    raise ValueError(f"compiled_peptide_charge_{compiled_peptide.total_charge}_outside_policy_{allowed_c}")

        if p["method"] not in {*EXTENDED_TOOLS, "engineering_canary", "tbmb_md_production"}:
            raise ValueError("method_not_allowed")
        if sorted(input_refs) != sorted(p["inputs"]) or len(set(input_refs)) != len(input_refs):
            raise ValueError("registered_inputs_mismatch")

        expected_resources = {"seconds", "cpu_seconds", "memory_bytes", "output_bytes", "cpus"}
        if p.get("gpu_ids"):
            expected_resources.add("gpu_memory_mib")
        if set(resources) != expected_resources:
            raise ValueError("explicit_resource_budget_required")
        for key, value in resources.items():
            if type(value) is not int or not 0 < value <= p["resource_caps"][key]:
                raise ValueError("resource_budget_outside_profile")

        if p.get("gpu_ids"):
            if len(p["gpu_ids"]) != 1 or not re.fullmatch(r"GPU-[a-fA-F0-9-]+", p["gpu_ids"][0]):
                raise ValueError("blocked_gpu_profile_requires_single_registered_device")
            monitor = p.get("gpu_monitor", {})
            if (
                not Path(monitor.get("path", "")).is_absolute()
                or sha256(monitor["path"]) != monitor.get("sha256")
                or type(p.get("gpu_address_space_bytes")) is not int
                or p["gpu_address_space_bytes"] < resources["memory_bytes"]
            ):
                raise ValueError("gpu_monitor_and_address_space_budget_required")

        interpreter = p.get("interpreter")
        if interpreter:
            binary = Path(interpreter["path"])
            if not binary.is_absolute() or sha256(binary) != interpreter["sha256"]:
                raise ValueError("worker_interpreter_identity_mismatch")

        inputs: dict[str, dict[str, Any]] = {}
        for ref in input_refs:
            item = self.registry["inputs"][ref]
            path = confined(self.registry["input_root"], item["path"])
            if sha256(path) != item["sha256"]:
                raise ValueError("input_hash_mismatch")
            inputs[ref] = dict(item, source=str(path))

        request: dict[str, Any] = {
            "profile_id": profile,
            "tier": tier,
            "slot_values": resolved_slots,
            "profile": p,
            "inputs": inputs,
            "resources": resources,
            "registry_hash": digest(self.registry),
        }
        if compiled_peptide is not None:
            request["compiled_peptide"] = compiled_peptide.to_dict()

        fingerprint = digest(request)
        with (self.root / ".submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.connect() as db:
                previous = db.execute("SELECT id,fingerprint FROM jobs WHERE idem=?", (idempotency_key,)).fetchone()
                if previous:
                    if previous[1] != fingerprint:
                        raise ValueError("idempotency_conflict")
                    return self.status(previous[0])
                job_id = "job-" + uuid.uuid4().hex
                folder = self.root / job_id
                folder.mkdir(mode=0o700)
                (folder / "inputs").mkdir()
                (folder / "output").mkdir()
                for ref, item in inputs.items():
                    if not ID.fullmatch(ref):
                        raise ValueError("invalid_input_reference")
                    dst = folder / "inputs" / ref
                    shutil.copyfile(item["source"], dst)
                    if sha256(dst) != item["sha256"]:
                        raise ValueError("input_changed_during_registration")
                    dst.chmod(0o400)

                # Materialize compiled chemical_spec snapshot as a read-only input if exploratory notation was provided
                if compiled_peptide is not None:
                    spec_dst = folder / "inputs" / "_compiled_chemical_spec"
                    spec_bytes = json.dumps(compiled_peptide.chemical_spec, sort_keys=True, indent=2).encode("utf-8")
                    spec_dst.write_bytes(spec_bytes)
                    spec_dst.chmod(0o400)
                    spec_sha = sha256(spec_dst)
                    request["inputs"]["_compiled_chemical_spec"] = {
                        "path": "_compiled_chemical_spec.json",
                        "staged_path": "_compiled_chemical_spec.json",
                        "sha256": spec_sha,
                        "source": str(spec_dst),
                    }

                # Prepare & validate lineage DAG update BEFORE mutating SQLite or Journal so interrupted/failed loads leave zero drift
                lineage = self._load_lineage()
                parent_nodes: list[str] = []
                for ref, item in request["inputs"].items():
                    in_nid = f"input:{ref}:{item['sha256'][:12]}"
                    if in_nid not in lineage.nodes:
                        lineage.record(in_nid, kind="input_data", sha256=item["sha256"], metadata={"ref": ref})
                    parent_nodes.append(in_nid)
                lineage.record(
                    f"job:{job_id}",
                    kind="compute_artifact",
                    sha256=fingerprint,
                    parents=parent_nodes,
                    metadata={"profile_id": profile, "tier": tier, "method": p["method"]},
                )

                request.update(job_id=job_id, fingerprint=fingerprint)
                write_json(folder / "request.json", request)
                write_json(folder / "state.json", {"job_id": job_id, "status": "queued", "attempt": 0})
                lineage.save(self.lineage_path)
                db.execute("INSERT INTO jobs VALUES (?,?,?,?)", (job_id, idempotency_key, fingerprint, time.time()))
                self.journal.append(
                    "job_submitted",
                    {
                        "job_id": job_id,
                        "profile_id": profile,
                        "tier": tier,
                        "method": p["method"],
                        "fingerprint": fingerprint,
                        "chemical_hash": p.get("identity", {}).get("chemical_hash"),
                    },
                )

            self._dispatch(folder)
        return self.status(job_id)

    def _dispatch(self, folder: Path) -> None:
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(folder),
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
        }
        with (folder / "supervisor.log").open("ab") as log:
            proc = subprocess.Popen(
                [sys.executable, "-m", "peppilot.jobs.worker", str(folder)],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
            threading.Thread(target=proc.wait, daemon=True).start()

    def status(self, job_id: str) -> dict[str, Any]:
        folder = self.directory(job_id)
        state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
        if state["status"] == "running" and process_identity(state.get("supervisor_pid")) != state.get("supervisor_start"):
            state = dict(state, status="interrupted", reason="supervisor_lost; explicit_resume_required")
        return state

    def cancel(self, job_id: str) -> dict[str, Any]:
        folder = self.directory(job_id)
        state = self.status(job_id)
        if state["status"] in TERMINAL:
            return dict(state, cancellation="already_terminal")
        write_json(folder / "cancel.json", {"requested_at": time.time(), "job_id": job_id})
        self.journal.append("job_cancel_requested", {"job_id": job_id})
        return {"job_id": job_id, "cancellation": "requested", "status": state["status"]}

    def reattach(self, job_id: str) -> dict[str, Any]:
        return self.status(job_id)

    def resume(self, job_id: str) -> dict[str, Any]:
        folder = self.directory(job_id)
        with (self.root / ".submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = self.status(job_id)
            if state["status"] in {"running", "completed"}:
                return state
            request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
            if digest(self.registry) != request["registry_hash"]:
                raise ValueError("checkpoint_profile_mismatch")
            for ref, item in request["inputs"].items():
                if sha256(folder / "inputs" / ref) != item["sha256"]:
                    raise ValueError("checkpoint_input_mismatch")
            if state["status"] != "queued" and request["profile"]["method"] not in {
                "engineering_canary",
                "optimize_conformer_ensemble_with_xtb",
                "tbmb_md_production",
            }:
                raise ValueError("resume_not_supported_by_method")
            if state.get("child_pid") and process_identity(state["child_pid"]) == state.get("child_start"):
                raise ValueError("orphan_process_requires_operator_reconciliation")
            if (folder / "cancel.json").exists():
                (folder / "cancel.json").rename(folder / f'cancel-attempt-{state["attempt"]}.json')
            write_json(folder / "resume.json", {"job_id": job_id, "requested_at": time.time(), "previous": state})
            with (folder / ".worker.lock").open("a") as worker_lock:
                fcntl.flock(worker_lock, fcntl.LOCK_EX)
                write_json(folder / "state.json", dict(state, status="queued"))
            self.journal.append("job_resumed", {"job_id": job_id, "previous_attempt": state["attempt"]})
            self._dispatch(folder)
        return {"job_id": job_id, "resume": "requested"}

    def collect(self, job_id: str) -> dict[str, Any]:
        folder = self.directory(job_id)
        state = self.status(job_id)
        request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
        refs = []
        identity = job_identity(request)
        if state["status"] in TERMINAL and (folder / "artifacts.json").exists():
            refs = json.loads((folder / "artifacts.json").read_text(encoding="utf-8"))
            for ref in refs:
                verify_reference(folder, ref, identity)
        raw_path = folder / "output" / "result.json"
        raw = {"status": "ok" if state["status"] == "completed" else state["status"]}
        if raw_path.exists() and raw_path.stat().st_size <= 2 * 1024 * 1024:
            raw = json.loads(raw_path.read_text(encoding="utf-8"))

        validator = resolve_validator(request["profile"].get("validator"))
        result = normalize(
            raw,
            tool=request["profile"]["method"],
            task_id=request["profile_id"],
            job_id=job_id,
            identity=identity,
            method_version=request["profile"].get("method_version", "1"),
            root=folder,
            artifacts=refs,
            candidates=request["profile"].get("candidates", []),
            validator=validator,
        )
        result["job_status"] = state["status"]
        result["tier"] = request.get("tier", "production_qualified")
        if state["status"] != "completed":
            result["execution_status"] = state["status"]
            result["deliverable"] = False
        self.journal.append(
            "job_collected",
            {
                "job_id": job_id,
                "execution_status": result["execution_status"],
                "artifact_validation_status": result["artifact_validation_status"],
                "scientific_validation_status": result["scientific_validation_status"],
                "deliverable": result["deliverable"],
            },
        )
        return result

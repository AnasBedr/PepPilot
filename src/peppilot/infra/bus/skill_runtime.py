"""Executable, Auditable Local-First Skill Runtime for PepPilot.

Bridges passive SKILL.md discovery (`SkillRegistry`) to real, verified subprocess
execution with tamper-evident SHA-256 receipts in `ScientificJournal` and `LineageGraph`:
- Guarantees genuine local Skill invocation (every `read_skill` and `run_skill` emits an
  unforgeable SHA-256 event with script path, arguments digest, exit code, elapsed time,
  backend label, and output digest).
- Enforces path-confinement (only executes scripts inside `<skill_dir>/scripts/`),
  `ProcessScope` descendant reaping, bounded stdout/stderr windows, and timeouts.
- Exposes OpenAI-compatible function-calling tool schemas (`list_skills`, `read_skill`,
  `run_skill`) so any LLM (Volcengine Ark, DeepSeek Official, Claude, GPT) can invoke
  local scientific Skills reliably.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from ..core.journal import ScientificJournal, digest as canonical_digest
from ..core.lineage import LineageGraph
from ..sandbox.process_scope import ProcessScope
from ..sandbox.terminal import BoundedTerminalLog
from .skill_loader import SkillRegistry


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class SkillRuntime:
    """Executes standard SKILL.md scripts with ProcessScope safety and SHA-256 audit receipts."""

    def __init__(
        self,
        *,
        registry: SkillRegistry,
        journal: ScientificJournal | None = None,
        lineage: LineageGraph | None = None,
        python_executable: str | None = None,
        default_timeout_s: float = 180.0,
        env_overrides: dict[str, str] | None = None,
    ) -> None:
        self.registry = registry
        self.journal = journal
        self.lineage = lineage
        self.python_executable = python_executable or sys.executable
        self.default_timeout_s = default_timeout_s
        self.env_overrides = dict(env_overrides or {})

        self.skills_read: list[str] = []
        self.execution_receipts: list[dict[str, Any]] = []
        self._exec_counter = 0

    def resolve_entrypoint(self, skill_id: str) -> Path:
        """Resolve and strictly confine a skill's executable Python entrypoint inside scripts/."""
        manifest = self.registry.get_manifest(skill_id)
        if manifest.root_dir is None:
            raise ValueError(f"Skill {skill_id!r} has no local root_dir")
        scripts_dir = (manifest.root_dir / "scripts").resolve()
        if not scripts_dir.is_dir():
            raise FileNotFoundError(f"Skill {skill_id!r} has no scripts/ directory at {scripts_dir}")

        declared = (manifest.metadata or {}).get("entrypoint")
        if declared:
            candidate = (manifest.root_dir / declared).resolve()
        else:
            py_files = sorted(p for p in scripts_dir.glob("*.py") if not p.name.startswith("_"))
            if len(py_files) != 1:
                raise FileNotFoundError(
                    f"Skill {skill_id!r} requires frontmatter 'entrypoint:' when scripts/ has {len(py_files)} .py files"
                )
            candidate = py_files[0].resolve()

        try:
            candidate.relative_to(scripts_dir)
        except ValueError as exc:
            raise PermissionError(
                f"Refused entrypoint outside scripts/ boundary for skill {skill_id!r}: {candidate}"
            ) from exc
        if not candidate.is_file():
            raise FileNotFoundError(f"Skill {skill_id!r} entrypoint not found: {candidate}")
        return candidate

    def list_skills(self) -> list[dict[str, Any]]:
        items = self.registry.list_skills()
        enriched: list[dict[str, Any]] = []
        for item in items:
            enriched.append(self._enrich_skill_item(item))
        return enriched

    def _enrich_skill_item(self, item: dict[str, Any]) -> dict[str, Any]:
        entry_rel = item.get("entrypoint")
        executable = False
        try:
            ep = self.resolve_entrypoint(item["id"])
            manifest = self.registry.get_manifest(item["id"])
            entry_rel = str(ep.relative_to(manifest.root_dir)).replace("\\", "/") if manifest.root_dir else ep.name
            executable = True
        except Exception:
            executable = False
        return {**item, "entrypoint": entry_rel, "executable": executable}

    def search_skills(
        self,
        query: str = "",
        *,
        backend: str | None = None,
        risk_tier: str | None = None,
        domain: str | None = None,
        executable_only: bool = False,
        verified_only: bool = False,
        limit: int = 10,
        iteration: int | None = None,
    ) -> dict[str, Any]:
        """On-demand skill search scaling cleanly to 100+ mounted external skill packs."""
        total_mounted = len(self.registry.list_skills())
        raw_matches = self.registry.search_skills(
            query=query,
            backend=backend,
            risk_tier=risk_tier,
            domain=domain,
            verified_only=verified_only,
            limit=max(total_mounted, 1),
        )
        enriched = [self._enrich_skill_item(m) for m in raw_matches]
        if executable_only:
            enriched = [m for m in enriched if m.get("executable")]
        top = enriched[: max(1, int(limit))]
        if self.journal is not None:
            self.journal.append(
                "skill_search",
                {
                    "query": query,
                    "backend": backend,
                    "risk_tier": risk_tier,
                    "domain": domain,
                    "executable_only": executable_only,
                    "verified_only": verified_only,
                    "total_mounted": total_mounted,
                    "total_matched": len(enriched),
                    "returned_ids": [m["id"] for m in top],
                    "iteration": iteration,
                },
            )
        return {
            "query": query,
            "total_mounted": total_mounted,
            "total_matched": len(enriched),
            "returned": len(top),
            "matches": top,
        }

    def read_skill(self, skill_id: str, *, iteration: int | None = None) -> dict[str, Any]:
        """Read full SKILL.md instructions and append a verifiable `skill_read` event to the journal."""
        text = self.registry.read_skill(skill_id)
        manifest = self.registry.get_manifest(skill_id)
        md_sha = _sha256_text(text)
        self.skills_read.append(skill_id)
        j_sha = None
        if self.journal is not None:
            rec = self.journal.append(
                "skill_read",
                {
                    "skill_id": skill_id,
                    "iteration": iteration,
                    "skill_md_sha256": md_sha,
                    "risk_tier": manifest.risk_tier,
                    "backend": (manifest.metadata or {}).get("backend", "local_cpu"),
                },
            )
            j_sha = rec.get("sha256")
        return {
            "skill_id": skill_id,
            "risk_tier": manifest.risk_tier,
            "backend": (manifest.metadata or {}).get("backend", "local_cpu"),
            "skill_md_sha256": md_sha,
            "journal_sha256": j_sha,
            "content": text,
        }

    def run_skill(
        self,
        skill_id: str,
        *,
        cli_args: list[str] | None = None,
        stdin_json: dict[str, Any] | list[Any] | None = None,
        timeout_s: float | None = None,
        iteration: int | None = None,
        parent_node_id: str | None = None,
        cwd: str | Path | None = None,
    ) -> dict[str, Any]:
        """Execute a local Skill script in a ProcessScope-guarded subprocess with SHA-256 receipt."""
        manifest = self.registry.get_manifest(skill_id)
        script_path = self.resolve_entrypoint(skill_id)
        args_list = [str(a) for a in (cli_args or [])]
        stdin_str = json.dumps(stdin_json, ensure_ascii=False) if stdin_json is not None else None
        args_sha = canonical_digest({"skill_id": skill_id, "cli_args": args_list, "stdin_json": stdin_json})

        cmd = [self.python_executable, str(script_path), *args_list]
        env = dict(os.environ)
        env.update(self.env_overrides)
        # Ensure `peppilot` package is importable inside skill scripts (both source checkout & wheel)
        pkg_parent = Path(__file__).resolve().parents[2]
        cand_paths = [str(pkg_parent)]
        maybe_repo = pkg_parent.parent
        if (maybe_repo / "pyproject.toml").is_file():
            cand_paths.append(str(maybe_repo))
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join([p for p in [*cand_paths, prev_pp] if p])

        eff_timeout = float(timeout_s if timeout_s is not None else self.default_timeout_s)
        work_cwd = str(Path(cwd).resolve()) if cwd is not None else str(manifest.root_dir)
        t0 = time.monotonic()
        timed_out = False
        stdout_text = ""
        stderr_text = ""
        exit_code = -1

        with ProcessScope():
            with subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE if stdin_str is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=work_cwd,
                env=env,
            ) as proc:
                try:
                    stdout_text, stderr_text = proc.communicate(input=stdin_str, timeout=eff_timeout)
                    exit_code = int(proc.returncode)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    proc.kill()
                    try:
                        stdout_text, stderr_text = proc.communicate(timeout=2)
                    except Exception:
                        pass
                    exit_code = -9

        elapsed_s = round(time.monotonic() - t0, 3)
        out_log = BoundedTerminalLog(max_bytes=16384, overflow_tail_bytes=8192)
        err_log = BoundedTerminalLog(max_bytes=4096, overflow_tail_bytes=2048)
        out_log.write((stdout_text or "").encode("utf-8", errors="replace"))
        err_log.write((stderr_text or "").encode("utf-8", errors="replace"))

        parsed_result: Any = None
        stripped = (stdout_text or "").strip()
        if stripped:
            try:
                parsed_result = json.loads(stripped)
            except json.JSONDecodeError:
                # Some CLI tools emit progress lines before final JSON object
                lines = [ln for ln in stripped.splitlines() if ln.strip()]
                if lines:
                    try:
                        parsed_result = json.loads(lines[-1])
                    except json.JSONDecodeError:
                        parsed_result = None

        declared_backend = str((manifest.metadata or {}).get("backend", "local_cpu"))
        actual_backend = (
            str(parsed_result.get("backend"))
            if isinstance(parsed_result, dict) and parsed_result.get("backend")
            else declared_backend
        )
        ok = (exit_code == 0) and (not timed_out)
        output_sha = _sha256_text(stdout_text or "")

        self._exec_counter += 1
        node_id = f"skill-{self._exec_counter:03d}:{skill_id}"
        while self.lineage is not None and node_id in self.lineage.nodes:
            self._exec_counter += 1
            node_id = f"skill-{self._exec_counter:03d}:{skill_id}"
        receipt = {
            "receipt_id": node_id,
            "skill_id": skill_id,
            "iteration": iteration,
            "script": str(script_path.name),
            "cli_args": args_list,
            "exit_code": exit_code,
            "ok": ok,
            "timed_out": timed_out,
            "elapsed_s": elapsed_s,
            "backend": actual_backend,
            "args_sha256": args_sha,
            "output_sha256": output_sha,
        }

        if self.journal is not None:
            j_rec = self.journal.append("skill_executed", receipt)
            receipt["journal_sha256"] = j_rec.get("sha256")
        if self.lineage is not None:
            self.lineage.record(
                node_id,
                kind="compute",
                sha256=output_sha,
                parents=[parent_node_id] if parent_node_id else [],
                metadata={
                    "skill_id": skill_id,
                    "backend": actual_backend,
                    "exit_code": exit_code,
                    "args_sha256": args_sha,
                    "iteration": iteration,
                },
            )
        self.execution_receipts.append(receipt)

        return {
            **receipt,
            "result": parsed_result,
            "stdout_tail": out_log.text(4000) if parsed_result is None else "",
            "stderr_tail": err_log.text(1500),
        }

    def openai_tool_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI function-calling tool definitions for LLM agents (scales to 100+ skills)."""
        skill_ids = [s["id"] for s in self.list_skills()]
        # Avoid schema enum bloat or provider enum caps when large external skill packs (e.g. 168+) are mounted
        id_schema: dict[str, Any] = (
            {"type": "string", "enum": skill_ids}
            if 0 < len(skill_ids) <= 24
            else {"type": "string", "description": "Exact skill_id returned by search_skills or list_skills."}
        )
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_skills",
                    "description": (
                        "Search mounted scientific Skills by keyword/domain/backend/verification status and return "
                        "Top-K matches (preferred over list_skills when external skill packs are mounted)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Keywords e.g. 'peptide', 'folding', 'rnaseq', 'protocol'."},
                            "backend": {"type": "string", "description": "Optional backend filter e.g. 'local_gpu', 'local_cpu'."},
                            "risk_tier": {"type": "string"},
                            "domain": {"type": "string"},
                            "executable_only": {"type": "boolean", "description": "Return only skills with a verified scripts/ entrypoint."},
                            "verified_only": {"type": "boolean", "description": "Return only verified-tier skills."},
                            "limit": {"type": "integer", "description": "Maximum number of results (default 10)."},
                        },
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_skills",
                    "description": "List installed local scientific Skills (prefer search_skills when many skills are mounted).",
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_skill",
                    "description": "Read the full SKILL.md instructions for a local scientific Skill before running it.",
                    "parameters": {
                        "type": "object",
                        "properties": {"skill_id": id_schema},
                        "required": ["skill_id"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_skill",
                    "description": (
                        "Execute a local scientific Skill script in a ProcessScope-guarded subprocess and return "
                        "structured JSON + SHA-256 audit receipt. Local-first: prefer local_gpu/local_cpu skills."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "skill_id": id_schema,
                            "cli_args": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "CLI flags/arguments documented in SKILL.md.",
                            },
                            "stdin_json": {
                                "type": "object",
                                "description": "Optional JSON object piped to the skill script's stdin.",
                            },
                        },
                        "required": ["skill_id"],
                        "additionalProperties": False,
                    },
                },
            },
        ]

    def dispatch_tool_call(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        iteration: int | None = None,
        parent_node_id: str | None = None,
        cwd: str | Path | None = None,
    ) -> dict[str, Any]:
        """Dispatch an LLM tool call (`search_skills`, `list_skills`, `read_skill`, `run_skill`) safely."""
        if name == "search_skills":
            return self.search_skills(
                query=str(arguments.get("query") or ""),
                backend=arguments.get("backend"),
                risk_tier=arguments.get("risk_tier"),
                domain=arguments.get("domain"),
                executable_only=bool(arguments.get("executable_only", False)),
                verified_only=bool(arguments.get("verified_only", False)),
                limit=int(arguments.get("limit", 10)),
                iteration=iteration,
            )
        if name == "list_skills":
            return {"skills": self.list_skills()}
        if name == "read_skill":
            return self.read_skill(str(arguments["skill_id"]), iteration=iteration)
        if name == "run_skill":
            return self.run_skill(
                str(arguments["skill_id"]),
                cli_args=list(arguments.get("cli_args") or []),
                stdin_json=arguments.get("stdin_json"),
                iteration=iteration,
                parent_node_id=parent_node_id,
                cwd=cwd,
            )
        raise ValueError(f"Unsupported SkillRuntime tool: {name}")

    def audit_summary(self) -> dict[str, Any]:
        """Return an unforgeable summary of real Skill reads & executions backed by journal hashes."""
        backends: dict[str, int] = {}
        for r in self.execution_receipts:
            b = str(r.get("backend", "unknown"))
            backends[b] = backends.get(b, 0) + 1
        j_ver = self.journal.verify_integrity() if self.journal is not None else None
        return {
            "skills_discovered": [s["id"] for s in self.list_skills()],
            "skills_read": sorted(set(self.skills_read)),
            "skill_read_count": len(self.skills_read),
            "skills_executed": sorted({r["skill_id"] for r in self.execution_receipts}),
            "total_skill_executions": len(self.execution_receipts),
            "successful_executions": sum(1 for r in self.execution_receipts if r["ok"]),
            "failed_executions": sum(1 for r in self.execution_receipts if not r["ok"]),
            "backends_used": backends,
            "journal_verified": bool(j_ver["verified"]) if j_ver is not None else None,
            "execution_receipts": list(self.execution_receipts),
        }

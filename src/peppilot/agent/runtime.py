"""Standalone Open-Source Python Agent Runtime for PepPilot (`peppilot.agent.runtime`).

Ensures 100% zero vendor/binary lock-in and strict endpoint privacy:
- By default (`allow_fallback=False`), requests are sent ONLY to the user-configured endpoint
  (e.g., local vLLM/Ollama `http://127.0.0.1:8000/v1` or specified API); timeouts, rate limits,
  or connection errors NEVER silently fail over to external cloud endpoints unless explicitly enabled.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..design.cyclic_nme import FEATURE_MODES
from ..design.edit_inputs import is_single_edit_batch
from ..infra.core.causal_memory import CausalFourLayerMemory
from ..infra.core.journal import ScientificJournal
from ..infra.core.lineage import LineageGraph
from ..infra.core.llm import LLMConfig, ResilientLLMClient, build_provider_configs, load_env_file
from ..mcp.server import PepPilotMCPServer


def _site_abstention(trace: list[dict[str, Any]]) -> str | None:
    """Guard only single-parent, ranking-only sessions with no supported result."""
    if not trace or trace[-1].get("ranking_status") in (None, "ok"):
        return None
    parent = trace[-1]["arguments"].get("parent_notation")
    for call in trace:
        if (
            call["tool"] != "peppilot_propose_pareto_batch"
            or call["arguments"].get("parent_notation") != parent
            or not (
                call["arguments"].get("feature_mode") in FEATURE_MODES
                or is_single_edit_batch(call["arguments"])
            )
            or (call["ok"] and call.get("ranking_status") in (None, "ok"))
        ):
            return None
    return trace[-1]["ranking_status"]


def _tool_text(out: Any, limit: int = 12000) -> str:
    """Preserve ranking status and keep large single-edit previews valid JSON."""
    text = json.dumps(out, ensure_ascii=False)
    if len(text) <= limit:
        return text
    if not isinstance(out, dict) or out.get("scan_mode") != "single_edit":
        return text[:limit] + "...<truncated>"

    preview = {**out, "preview_truncated": True, "omitted_counts": {}}
    # Do not surface an arbitrary prefix of a list the optimizer declined to rank.
    for key in ("unranked_candidates", "candidates", "proposed_candidates", "score_ties",
                "feature_collisions", "top_tie_sites", "top_tie_edits", "warnings", "objective_support"):
        if not out.get(key):
            continue
        items = out[key]
        keep = min(8, len(items)) if isinstance(items, list) and key != "unranked_candidates" else 0
        while True:
            preview[key] = items[:keep] if isinstance(items, list) else {}
            preview["omitted_counts"][key] = len(items) - keep
            text = json.dumps(preview, ensure_ascii=False)
            if len(text) <= limit:
                return text
            if not keep:
                break
            keep //= 2
    return json.dumps({
        "status": out.get("status"), "scan_mode": "single_edit", "preview_truncated": True,
        "warnings": ["Result exceeds the agent preview limit. Inspect the full tool result."],
    })


def build_flexible_llm_client(
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    env_file: str | Path | None = None,
    temperature: float = 0.2,
    allow_fallback: bool = False,
) -> ResilientLLMClient:
    """Create an LLM client pinned strictly to the chosen endpoint unless `allow_fallback=True` is explicitly requested."""
    if env_file:
        load_env_file(env_file, override=False)

    env_api_key_name = os.environ.get("PEPPILOT_LLM_API_KEY_ENV")
    explicit_target = bool(
        base_url
        or model
        or api_key_env
        or env_api_key_name
        or os.environ.get("PEPPILOT_LLM_BASE_URL")
        or os.environ.get("PEPPILOT_LLM_MODEL")
    )
    if explicit_target:
        from urllib.parse import urlparse

        # 1. Resolve candidate base URL first so CLI `base_url` and `PEPPILOT_LLM_BASE_URL` behave identically!
        candidate_url = (base_url or os.environ.get("PEPPILOT_LLM_BASE_URL") or "").strip()
        host = (urlparse(candidate_url).hostname or "").lower() if candidate_url else ""
        is_local_url = bool(
            host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}
            or host.endswith(".local")
            or any(tok in candidate_url.lower() for tok in ("localhost", "127.0.0.1", "[::1]", "0.0.0.0"))
        )

        # 2. Select credential variable strictly AFTER resolving the endpoint address
        eff_key_env = (api_key_env or env_api_key_name or "").strip()
        if eff_key_env:
            resolved_env = eff_key_env
        elif is_local_url:
            resolved_env = "PEPPILOT_LOCAL_LLM_KEY"
        elif "volces.com" in host:
            resolved_env = "HUOSHYAN_API_KEY"
        elif "deepseek.com" in host:
            resolved_env = "DEEPSEEK_API_KEY"
        elif candidate_url:
            # Explicit custom non-local URL without provider match defaults cleanly to PEPPILOT_LLM_API_KEY or OPENAI_API_KEY
            resolved_env = "PEPPILOT_LLM_API_KEY" if os.environ.get("PEPPILOT_LLM_API_KEY") else "OPENAI_API_KEY"
        elif os.environ.get("HUOSHYAN_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
            resolved_env = "HUOSHYAN_API_KEY"
        elif os.environ.get("DEEPSEEK_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
            resolved_env = "DEEPSEEK_API_KEY"
        else:
            resolved_env = "OPENAI_API_KEY"

        resolved_url = (
            candidate_url
            or ("https://ark.cn-beijing.volces.com/api/v3" if resolved_env == "HUOSHYAN_API_KEY" else None)
            or ("https://api.deepseek.com/v1" if resolved_env == "DEEPSEEK_API_KEY" else None)
            or "https://api.openai.com/v1"
        )
        resolved_model = model or os.environ.get("PEPPILOT_LLM_MODEL") or "deepseek-chat"
        eff_temp = 1.0 if any(t in resolved_model.lower() for t in ("kimi-k3", "kimi-k2.5", "reasoner")) else temperature
        if is_local_url and not os.environ.get(resolved_env):
            os.environ.setdefault(resolved_env, "EMPTY_LOCAL_KEY")

        cfg = LLMConfig(
            base_url=resolved_url,
            model=resolved_model,
            api_key_env=resolved_env,
            provider_name="local_openai_compatible" if is_local_url else "custom_openai_compatible",
            temperature=eff_temp,
            timeout_s=360.0,
            max_retries=3,
        )
        if not allow_fallback:
            return ResilientLLMClient(cfg, fallback_configs=[])
        fallbacks = build_provider_configs(env_file=env_file)
        return ResilientLLMClient(cfg, fallback_configs=[f for f in fallbacks if f.base_url != cfg.base_url])

    configs = build_provider_configs(env_file=env_file)
    if configs:
        return ResilientLLMClient(configs[0], fallback_configs=configs[1:] if allow_fallback else [])

    cfg = LLMConfig(
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        model=os.environ.get("PEPPILOT_LLM_MODEL", "gpt-4.1"),
        api_key_env="OPENAI_API_KEY",
        provider_name="openai_default",
        temperature=temperature,
    )
    return ResilientLLMClient(cfg, fallback_configs=[])


class PepPilotAgent:
    """Native Python tool-calling scientific agent backed by PepPilotMCPServer + CausalFourLayerMemory."""

    def __init__(
        self,
        *,
        llm_client: Any,
        work_dir: str | Path,
        repo_root: str | Path | None = None,
        registry_path: str | Path | None = None,
        job_root: str | Path | None = None,
        max_steps: int = 12,
    ) -> None:
        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[3]).resolve()
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.journal = ScientificJournal(self.work_dir / "journal.jsonl", run_id="peppilot-agent")
        self.lineage_path = self.work_dir / "lineage.json"
        self.lineage = LineageGraph.load(self.lineage_path) if self.lineage_path.is_file() else LineageGraph(experiment_id="peppilot-agent")
        self.mcp = PepPilotMCPServer(
            repo_root=self.repo_root,
            registry_path=registry_path,
            job_root=job_root,
            workspace_dir=self.work_dir,
        )
        self.memory = self.mcp.memory
        self.llm_client = llm_client
        self.max_steps = max(1, int(max_steps))

    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["inputSchema"],
                },
            }
            for t in self.mcp.tool_definitions()
        ]

    def system_prompt(self) -> str:
        agents_md = self.repo_root / "AGENTS.md"
        if agents_md.is_file():
            return agents_md.read_text(encoding="utf-8")
        bundled = Path(__file__).resolve().parents[1] / "assets" / "AGENTS.md"
        if bundled.is_file():
            return bundled.read_text(encoding="utf-8")
        return "You are PepPilot, a physics-gated peptide discovery assistant."

    def run(self, query: str) -> dict[str, Any]:
        """Execute an evidence-grounded multi-turn tool-calling session with explicit terminal status reporting."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt()},
            {"role": "user", "content": query},
        ]
        tools = self.openai_tools()
        tool_trace: list[dict[str, Any]] = []
        final_answer = ""
        terminated_naturally = False

        self.journal.append("agent_query_started", {"query": query})
        q_node = f"query:{len(self.journal.events)}:{len(self.lineage.nodes) + 1}"
        self.lineage.record(q_node, kind="input_data", payload={"query": query})
        last_node = q_node

        for step in range(1, self.max_steps + 1):
            resp = self.llm_client.complete(messages, tools=tools, tool_choice="auto")
            content = str(resp.get("content") or "")
            tool_calls = list(resp.get("tool_calls") or [])
            final_answer = content

            self.journal.append(
                "agent_turn",
                {
                    "step": step,
                    "provider": resp.get("provider"),
                    "model": resp.get("model"),
                    "tool_calls": [tc["name"] for tc in tool_calls],
                },
            )

            asst_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                asst_msg["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": tc["arguments_raw"]},
                    }
                    for tc in tool_calls
                ]
            messages.append(asst_msg)

            if not tool_calls:
                terminated_naturally = True
                break

            for tc_idx, tc in enumerate(tool_calls):
                try:
                    out = self.mcp.call_tool(tc["name"], tc["arguments"])
                    ok = not (isinstance(out, dict) and out.get("error"))
                except Exception as exc:
                    out = {"error": type(exc).__name__, "message": str(exc)}
                    ok = False

                t_node = f"tool:{len(self.lineage.nodes) + 1}:{step}:{tc_idx}:{tc['id']}"
                self.lineage.record(
                    t_node,
                    kind="compute_artifact",
                    payload={"tool": tc["name"], "ok": ok},
                    parents=[last_node],
                    metadata={"tool": tc["name"], "ok": ok},
                )
                last_node = t_node
                self.memory.record_working_tool_receipt({"step": step, "tool": tc["name"], "ok": ok})
                # An abstention is a successful tool call without a site recommendation.
                rank_receipt = {}
                if (tc["name"] == "peppilot_propose_pareto_batch" and isinstance(out, dict)
                        and "feature_mode" in out and "objective_support" in out):
                    rank_receipt = {
                        "ranking_status": out["status"],
                        "feature_mode": out["feature_mode"],
                        "top_tie_count": out.get("top_tie_count"),
                        "ranking_warnings": out.get("warnings", []),
                    }
                    if out.get("scan_mode") == "single_edit":
                        rank_receipt.update(scan_mode="single_edit", edit_types=out["edit_types"])
                tool_trace.append(
                    {
                        **rank_receipt,
                        "step": step,
                        "tool": tc["name"],
                        "ok": ok,
                        "arguments": tc["arguments"],
                        "error": out.get("message") if (not ok and isinstance(out, dict)) else None,
                    }
                )

                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": _tool_text(out)})

        self.lineage.save(self.lineage_path)
        failed_calls = sum(1 for t in tool_trace if not t["ok"])
        succeeded_calls = sum(1 for t in tool_trace if t["ok"])

        if not terminated_naturally:
            if tool_trace and not tool_trace[-1]["ok"] and not final_answer.strip():
                run_status = "failed_tool_error"
            else:
                run_status = "max_steps_reached"
        elif tool_trace and succeeded_calls == 0 and failed_calls > 0:
            run_status = "failed_tool_error"
        else:
            run_status = "completed"

        # Even a model that called the right tool can misread candidate display
        # order as a recommendation. Leave mixed workflows and legacy runs alone.
        guard = _site_abstention(tool_trace)
        delivery = {}
        if guard:
            delivery = {"ranking_abstention": guard}
            zh = any("\u4e00" <= ch <= "\u9fff" for ch in query)
            if zh:
                final_answer = f"本次未得到有效的位点排序（{guard}）。不能据此推荐修饰位点。"
            else:
                final_answer = f"No supported site ranking ({guard}). No site is recommended."
            warnings = tool_trace[-1].get("ranking_warnings", [])
            if warnings:
                final_answer += "\n" + "\n".join(warnings)

        self.journal.append(
            "agent_query_finished",
            {
                "status": run_status,
                **delivery,
                "tool_calls_total": len(tool_trace),
                "tool_calls_succeeded": succeeded_calls,
                "tool_calls_failed": failed_calls,
            },
        )
        dag_check = self.lineage.verify_integrity()
        return {
            "status": run_status,
            **delivery,
            "answer": final_answer,
            "tool_calls_count": len(tool_trace),
            "tool_calls_succeeded": succeeded_calls,
            "tool_calls_failed": failed_calls,
            "tool_trace": tool_trace,
            "journal_events": len(self.journal.events),
            "journal_head_sha256": self.journal.head,
            "lineage_dag_valid": dag_check["verified"],
            "lineage_verified": dag_check["verified"],
            "provenance_note": "lineage_dag_valid certifies provenance DAG acyclicity & hash integrity only, not scientific claim validity.",
            "work_dir": str(self.work_dir),
        }

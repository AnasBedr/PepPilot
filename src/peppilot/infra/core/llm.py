"""Resilient, retry-capable OpenAI-compatible LLM HTTP client with native tool calling & failover.

Supports:
- Native OpenAI function calling (`tools`, `tool_choice`, `tool_calls`) and preserves
  `reasoning_content` without stripping thinking tokens (North Star Law #5).
- Zero-hardcoded-key provider profiles loaded from `.env` or environment variables:
  Volcengine Ark (`HUOSHYAN_BASE_URL` / `HUOSHYAN_API_KEY`) and DeepSeek Official
  (`DEEPSEEK_BASE_URL` / `DEEPSEEK_API_KEY`), with automatic failover on transient outages.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request


TRANSIENT_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})


def load_env_file(path: str | Path, *, override: bool = False) -> dict[str, str]:
    """Load KEY=VALUE pairs from a `.env` file into `os.environ` without ever printing secrets."""
    p = Path(path)
    loaded: dict[str, str] = {}
    if not p.is_file():
        return loaded
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if not key:
            continue
        loaded[key] = val
        if val and (override or not os.environ.get(key)):
            os.environ[key] = val
    return loaded


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    provider_name: str = "openai_compatible"
    timeout_s: float = 120.0
    max_retries: int = 3
    backoff_base_s: float = 1.5
    temperature: float | None = 0.2
    reasoning_effort: str | None = None
    soft_spend_warn_usd: float | None = None


def build_provider_configs(
    *,
    primary: str = "auto",
    env_file: str | Path | None = None,
    volcengine_model: str = "deepseek-v4-1-flash-261214",
    deepseek_model: str = "deepseek-flash",
) -> list[LLMConfig]:
    """Construct ordered primary+fallback LLMConfigs favoring Volcengine Ark & DeepSeek Official.

    Reads credentials strictly from environment variables (optionally hydrating from `env_file`).
    """
    if env_file is not None:
        load_env_file(env_file, override=False)

    candidates: dict[str, LLMConfig] = {}
    if os.environ.get("HUOSHYAN_API_KEY"):
        candidates["volcengine"] = LLMConfig(
            base_url=os.environ.get("HUOSHYAN_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3"),
            model=os.environ.get("PEPPILOT_VOLC_MODEL", volcengine_model),
            api_key_env="HUOSHYAN_API_KEY",
            provider_name="volcengine_ark",
        )
    if os.environ.get("DEEPSEEK_API_KEY"):
        candidates["deepseek"] = LLMConfig(
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            model=os.environ.get("PEPPILOT_DEEPSEEK_MODEL", deepseek_model),
            api_key_env="DEEPSEEK_API_KEY",
            provider_name="deepseek_official",
        )
    if os.environ.get("OPENROUTERAI_API_KEY"):
        candidates["openrouter"] = LLMConfig(
            base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            model=os.environ.get("PEPPILOT_OPENROUTER_MODEL", "deepseek/deepseek-chat"),
            api_key_env="OPENROUTERAI_API_KEY",
            provider_name="openrouter",
        )

    order = (
        ["volcengine", "deepseek", "openrouter"]
        if primary in {"auto", "volcengine", "ark", "huoshyan"}
        else ["deepseek", "volcengine", "openrouter"]
        if primary in {"deepseek", "deepseek_official"}
        else [primary, "volcengine", "deepseek", "openrouter"]
    )
    out: list[LLMConfig] = []
    seen: set[str] = set()
    for name in order:
        if name in candidates and name not in seen:
            out.append(candidates[name])
            seen.add(name)
    return out


def _parse_tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    raw_calls = message.get("tool_calls") or []
    parsed: list[dict[str, Any]] = []
    for idx, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        name = str(fn.get("name") or call.get("name") or "")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            args_dict = raw_args
            args_str = json.dumps(raw_args, ensure_ascii=False)
        else:
            args_str = str(raw_args or "{}")
            try:
                loaded = json.loads(args_str)
                args_dict = loaded if isinstance(loaded, dict) else {"value": loaded}
            except json.JSONDecodeError:
                args_dict = {"_raw": args_str}
        parsed.append(
            {
                "id": str(call.get("id") or f"call_{idx + 1}"),
                "name": name,
                "arguments_raw": args_str,
                "arguments": args_dict,
            }
        )
    return parsed


class ResilientLLMClient:
    """Zero-dependency retryable OpenAI-compatible chat client with native tool calls & failover.

    Unlike strict benchmark reservation ledgers, transient gateway disconnects
    are cleanly retried with bounded exponential backoff and automatic provider
    failover so scientific workflows never brick mid-iteration.
    """

    def __init__(
        self,
        config: LLMConfig,
        *,
        fallback_configs: list[LLMConfig] | None = None,
    ) -> None:
        self.config = config
        self.fallback_configs = list(fallback_configs or [])
        self.calls: int = 0
        self.total_tokens: int = 0
        self.estimated_spend_usd: float = 0.0

    @classmethod
    def from_env(
        cls,
        *,
        primary: str = "auto",
        env_file: str | Path | None = None,
        volcengine_model: str = "deepseek-v4-1-flash-261214",
        deepseek_model: str = "deepseek-flash",
    ) -> "ResilientLLMClient":
        cfgs = build_provider_configs(
            primary=primary,
            env_file=env_file,
            volcengine_model=volcengine_model,
            deepseek_model=deepseek_model,
        )
        if not cfgs:
            raise RuntimeError(
                "No LLM provider API keys found in environment (expected HUOSHYAN_API_KEY or DEEPSEEK_API_KEY)."
            )
        return cls(cfgs[0], fallback_configs=cfgs[1:])

    def _complete_single(
        self,
        cfg: LLMConfig,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        api_key = os.environ.get(cfg.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Missing environment variable: {cfg.api_key_env}")
        body: dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "stream": False,
            **extra,
        }
        if cfg.temperature is not None:
            body.setdefault("temperature", cfg.temperature)
        if cfg.reasoning_effort is not None:
            body.setdefault("reasoning_effort", cfg.reasoning_effort)
        if tools:
            body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = tool_choice

        url = cfg.base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = url + "/chat/completions"
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last_error: Exception | None = None

        for attempt in range(cfg.max_retries + 1):
            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "peppilot/0.2",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self.calls += 1
                usage = data.get("usage") or {}
                self.total_tokens += int(usage.get("total_tokens") or 0)
                if isinstance(usage.get("cost"), (int, float)):
                    self.estimated_spend_usd += float(usage["cost"])
                msg = (data.get("choices") or [{}])[0].get("message") or {}
                tool_calls = _parse_tool_calls(msg)
                return {
                    "content": msg.get("content") or "",
                    "reasoning_content": msg.get("reasoning_content") or "",
                    "tool_calls": tool_calls,
                    "raw_message": msg,
                    "usage": usage,
                    "model": data.get("model", cfg.model),
                    "provider": cfg.provider_name,
                    "base_url": cfg.base_url,
                    "attempts": attempt + 1,
                    "soft_spend_warning": (
                        cfg.soft_spend_warn_usd is not None
                        and self.estimated_spend_usd >= cfg.soft_spend_warn_usd
                    ),
                }
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read(512).decode("utf-8", errors="replace")
                except Exception:
                    pass
                last_error = RuntimeError(f"HTTP {exc.code} from {cfg.provider_name}: {err_body}")
                if exc.code not in TRANSIENT_STATUSES or attempt >= cfg.max_retries:
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_error = exc
                if attempt >= cfg.max_retries:
                    raise
            time.sleep(cfg.backoff_base_s * (2**attempt))

        assert last_error is not None
        raise last_error

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        errors: list[str] = []
        for cfg in [self.config, *self.fallback_configs]:
            try:
                return self._complete_single(cfg, messages, tools=tools, tool_choice=tool_choice, extra=extra)
            except Exception as exc:
                errors.append(f"{cfg.provider_name}: {exc}")
        raise RuntimeError("All configured LLM providers failed: " + " | ".join(errors))

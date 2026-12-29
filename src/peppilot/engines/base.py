"""Typed, deterministic tool descriptor contract for PepPilot atomistic engines."""
from __future__ import annotations

from dataclasses import dataclass, field
import functools
from typing import Any, Callable, Type

from pydantic import BaseModel


class ToolInput(BaseModel):
    model_config = {"arbitrary_types_allowed": True, "extra": "forbid"}


@dataclass(frozen=True)
class EngineTool:
    name: str
    description: str
    category: str
    version: str
    author: str
    func: Callable[..., Any]
    args_schema: Type[ToolInput] | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)
    requires_network: bool = False
    result_kind: str = "computed_prediction"
    result_validator: Callable[[Any, dict], bool] | None = None
    external_effect: bool = False
    replay_safe: bool = False
    resources: tuple[str, ...] = field(default_factory=tuple)

    def parameters_schema(self) -> dict[str, Any]:
        if self.args_schema is None:
            return {"type": "object", "properties": {}, "additionalProperties": False}
        schema = self.args_schema.model_json_schema()
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        return schema


def peppilot_tool(
    *,
    name: str | None = None,
    description: str | None = None,
    category: str = "computation",
    version: str = "1.0.0",
    author: str = "PepPilot",
    args_schema: Type[ToolInput] | None = None,
    tags: list[str] | tuple[str, ...] = (),
    requires_network: bool = False,
    result_kind: str = "computed_prediction",
    result_validator: Callable[[Any, dict], bool] | None = None,
    external_effect: bool = False,
    replay_safe: bool = False,
    resources: tuple[str, ...] = (),
    **_: Any,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a typed deterministic atomistic engine entrypoint."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

        spec = EngineTool(
            name=name or func.__name__,
            description=description or (func.__doc__ or "").strip().split("\n")[0],
            category=category,
            version=version,
            author="PepPilot",
            func=wrapper,
            args_schema=args_schema,
            tags=tuple(tags or ()),
            requires_network=requires_network,
            result_kind=result_kind,
            result_validator=result_validator,
            external_effect=external_effect,
            replay_safe=replay_safe,
            resources=tuple(resources or ()),
        )
        wrapper._peppilot_tool = spec  # type: ignore[attr-defined]
        return wrapper

    return decorator

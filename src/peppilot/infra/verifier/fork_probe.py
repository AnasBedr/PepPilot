"""Lightweight adversarial fork-comparison verifier (extracted from falsifier.py)."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Callable


@dataclass(frozen=True)
class ForkVariant:
    name: str
    description: str
    value: Any


def evaluate_forks(
    *,
    primary_name: str,
    primary_value: Any,
    variants: list[ForkVariant],
    rel_tol: float = 0.05,
    abs_tol: float = 1e-6,
) -> dict[str, Any]:
    """Compare a primary scientific result against alternative methodology forks.

    Detects high-risk discrepancies such as:
    - p-value vs padj filtering shifts
    - [0, 1] fraction vs [0, 100] percentage scale flips
    - Sign/polarity inversion
    - Full-universe vs annotated-subset background shifts
    """
    rows: list[dict[str, Any]] = []
    alerts: list[str] = []

    def is_num(v: Any) -> bool:
        return type(v) in (int, float) and math.isfinite(float(v))

    for var in variants:
        row: dict[str, Any] = {
            "variant": var.name,
            "description": var.description,
            "value": var.value,
            "matches_primary": False,
            "flags": [],
        }
        if is_num(primary_value) and is_num(var.value):
            p, v = float(primary_value), float(var.value)
            close = math.isclose(p, v, rel_tol=rel_tol, abs_tol=abs_tol)
            row["matches_primary"] = close
            if not close:
                if p != 0 and (math.isclose(p * 100.0, v, rel_tol=0.02) or math.isclose(p / 100.0, v, rel_tol=0.02)):
                    row["flags"].append("possible_percent_vs_fraction_100x_scale_mismatch")
                if p != 0 and math.isclose(-p, v, rel_tol=0.05):
                    row["flags"].append("sign_or_polarity_inversion")
                if not row["flags"]:
                    row["flags"].append("material_numeric_divergence")
                alerts.append(f"{var.name}: {row['flags'][0]} (primary={p}, variant={v})")
        else:
            same = str(primary_value).strip() == str(var.value).strip()
            row["matches_primary"] = same
            if not same:
                row["flags"].append("categorical_or_identifier_divergence")
                alerts.append(f"{var.name}: categorical divergence (primary={primary_value!r}, variant={var.value!r})")
        rows.append(row)

    return {
        "schema": "peppilot-fork-audit-v1",
        "primary": {"name": primary_name, "value": primary_value},
        "variants": rows,
        "divergent_count": sum(not r["matches_primary"] for r in rows),
        "high_risk_alerts": alerts,
        "status": "attention_required" if alerts else "consistent_across_forks",
    }


def run_fork_probe(
    *,
    primary_fn: Callable[[], Any],
    fork_fns: dict[str, tuple[str, Callable[[], Any]]],
    primary_name: str = "primary",
) -> dict[str, Any]:
    """Execute primary and competing fork callables in isolation and audit differences."""
    primary_val = primary_fn()
    variants = [
        ForkVariant(name=name, description=desc, value=fn())
        for name, (desc, fn) in fork_fns.items()
    ]
    return evaluate_forks(primary_name=primary_name, primary_value=primary_val, variants=variants)


def format_markdown_report(audit: dict[str, Any]) -> str:
    lines = [
        f"# Scientific Fork Audit (`{audit['status']}`)",
        "",
        f"- **Primary (`{audit['primary']['name']}`)**: `{audit['primary']['value']}`",
        f"- **Divergent Forks**: {audit['divergent_count']} / {len(audit['variants'])}",
        "",
        "| Variant | Description | Value | Match | Flags |",
        "|---|---|---:|---|---|",
    ]
    for row in audit["variants"]:
        flags = ", ".join(row["flags"]) if row["flags"] else "ok"
        lines.append(
            f"| `{row['variant']}` | {row['description']} | `{row['value']}` | "
            f"{'PASS' if row['matches_primary'] else 'DIFF'} | {flags} |"
        )
    if audit["high_risk_alerts"]:
        lines.append("")
        lines.append("## High-Risk Alerts")
        for alert in audit["high_risk_alerts"]:
            lines.append(f"- {alert}")
    return "\n".join(lines) + "\n"

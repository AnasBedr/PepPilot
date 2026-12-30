#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(
            json.dumps(
                {
                    "skill": "propedia-family-split",
                    "source": "Propedia 2026 v15",
                    "required": ["metadata", "clusters", "output_dir"],
                    "optional": {"threads": 4, "timeout_seconds": 1200},
                    "outputs": ["split.parquet", "audit.json"],
                }
            )
        )
        return
    try:
        payload = json.loads(
            Path(args.input).read_text() if args.input else sys.stdin.read()
        )
        required = {"metadata", "clusters", "output_dir"}
        if (
            not isinstance(payload, dict)
            or not required <= set(payload)
            or set(payload) - required - {"threads", "timeout_seconds"}
        ):
            raise ValueError("invalid payload fields")
        if any(not isinstance(payload[k], str) or not payload[k] for k in required):
            raise ValueError(
                "metadata, clusters and output_dir must be nonempty path strings"
            )
        root = Path(__file__).resolve().parents[4] / "src"
        if root.is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from peppilot.datasets.propedia_split import build_release

        result = build_release(
            Path(payload["metadata"]),
            Path(payload["clusters"]),
            Path(payload["output_dir"]),
            threads=payload.get("threads", 4),
            timeout=payload.get("timeout_seconds", 1200),
        )
        print(json.dumps({"status": "ok", **result}, sort_keys=True))
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()

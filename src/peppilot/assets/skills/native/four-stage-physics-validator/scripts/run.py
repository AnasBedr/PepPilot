#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from peppilot.jobs.contracts import artifact_reference
from peppilot.validators.suite import VALIDATOR_REGISTRY, resolve_validator

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({"skill": "four-stage-physics-validator", "validators": sorted(VALIDATOR_REGISTRY.keys())}))
        return
    payload = json.loads(Path(args.input).read_text()) if args.input else json.loads(sys.stdin.read() or "{}")
    root = Path(payload["root_dir"]).resolve(strict=True)
    spec = dict(payload["validator_spec"])
    spec["name"] = payload["validator_name"]
    ident = {"heavy_cli_validation": True}
    refs = [artifact_reference(root, rel, job_id="skill-val", identity=ident) for rel in payload["artifact_paths"]]
    fn = resolve_validator(spec)
    print(json.dumps(fn(root, refs, ident), ensure_ascii=False))

if __name__ == "__main__":
    main()

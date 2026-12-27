"""PepPilot unified command-line interface (`peppilot`).

Designed for seamless integration with OpenAI Codex CLI (`codex`), Claude Code, and standalone CLI automation:
- `peppilot doctor`: Audit Python, RDKit, OpenMM, BioPython, Boltz, BoltzGen, xTB, Vina, AmberTools, and Codex CLI readiness.
- `peppilot compile <notation>`: Compile BILN / HELM / sequence into RDKit-verified chemical_spec, formula, mass, charge & SHA-256.
- `peppilot optimize <notation>`: Run anchor-protected monomer-level medicinal chemistry enumeration or Laplace-Tobit GP Pareto batch proposal.
- `peppilot catalog`: Inspect the 14 registered atomistic peptide computation tools and SHA-256 source pins.
- `peppilot submit / status / collect / cancel / resume / reattach`: Two-tier zero-trust persistent job management.
- `peppilot mcp`: Start the MCP 2025-11-25 stdio server (or `--print-codex-cmd` / `--install-codex` to bind directly into Codex CLI).
"""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from .chemistry.notation import parse_notation
from .design.generators import MonomerOptimizationEngine, score_macrocycle_developability
from .jobs.broker import Broker
from .jobs.catalog import catalog as domain_catalog


def _doctor_report(repo_root: Path) -> dict[str, Any]:
    pkgs = {}
    for pkg, mod_name in [
        ("rdkit", "rdkit"),
        ("openmm", "openmm"),
        ("biopython", "Bio"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("pydantic", "pydantic"),
        ("PyYAML", "yaml"),
        ("boltz", "boltz"),
        ("torch", "torch"),
    ]:
        try:
            __import__(mod_name)
            try:
                pkgs[pkg] = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                pkgs[pkg] = "installed"
        except Exception:
            pkgs[pkg] = None

    env_bin = Path(sys.executable).resolve().parent
    binaries = {}
    for b in ["codex", "xtb", "vina", "tleap", "antechamber", "obabel", "boltz", "boltzgen", "p2rank", "docker", "apptainer"]:
        found = shutil.which(b)
        if not found and (env_bin / b).is_file():
            found = str(env_bin / b)
        if not found and b == "boltzgen":
            alt = Path("/env_1/guoyiyuan/conda-envs/monocyclic-boltzgen/bin/boltzgen")
            if alt.is_file():
                found = str(alt)
        if not found and b == "p2rank":
            alt_p2 = Path("/env_1/guoyiyuan/tools/p2rank/prank")
            if alt_p2.is_file():
                found = str(alt_p2)
        binaries[b] = found

    tools = domain_catalog(repo_root)
    return {
        "peppilot_version": "0.2.0",
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "repo_root": str(repo_root),
        "agents_md_present": (repo_root / "AGENTS.md").is_file(),
        "registered_domain_tools": len(tools),
        "packages": pkgs,
        "executables": binaries,
        "codex_mcp_command": f"codex mcp add peppilot -- {sys.executable} -m peppilot.mcp.server --repo-root {repo_root}",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="peppilot",
        description="PepPilot: Evidence-Grounded Peptide, Macrocycle & Bicyclic Discovery OS for Codex Agents",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Audit scientific packages, external binaries, and Codex CLI readiness")
    p_doc.add_argument("--source-root", default=None)

    p_comp = sub.add_parser("compile", help="Compile BILN / HELM / sequence into RDKit-verified chemical_spec & developability")
    p_comp.add_argument("notation", help="BILN, HELM v2, or sequence string")
    p_comp.add_argument("--pH", type=float, default=7.4)
    p_comp.add_argument("--developability", action="store_true", help="Include bRo5 permeability & protease liability metrics")

    p_opt = sub.add_parser("optimize", help="Enumerate anchor-protected monomer modifications or GP Pareto batch")
    p_opt.add_argument("notation", help="Parent BILN or HELM notation")
    p_opt.add_argument("--pH", type=float, default=7.4)
    p_opt.add_argument("--max-candidates", type=int, default=40)
    p_opt.add_argument("--history-json", default=None, help="Optional JSON file of prior observations for Laplace-Tobit GP proposal")
    p_opt.add_argument("--batch-size", type=int, default=8)

    p_cat = sub.add_parser("catalog", help="List the 14 hash-pinned peptide computation tools")
    p_cat.add_argument("--source-root", default=None)

    p_mcp = sub.add_parser("mcp", help="Run PepPilot MCP 2025-11-25 stdio server or register with Codex CLI")
    p_mcp.add_argument("--repo-root", default=None)
    p_mcp.add_argument("--registry", default=None)
    p_mcp.add_argument("--job-root", default=None)
    p_mcp.add_argument("--skills-dir", action="append", default=None)
    p_mcp.add_argument("--print-codex-cmd", action="store_true", help="Print `codex mcp add` registration command")
    p_mcp.add_argument("--install-codex", action="store_true", help="Automatically register `peppilot` into local Codex CLI")

    for name in ("submit", "status", "collect", "cancel", "resume", "reattach"):
        p_job = sub.add_parser(name, help=f"Controlled job action: {name}")
        p_job.add_argument("--root", required=True)
        p_job.add_argument("--registry", required=True)
        if name == "submit":
            p_job.add_argument("--request", required=True)
        else:
            p_job.add_argument("--job-id", required=True)

    args = parser.parse_args(argv)
    default_root = Path(__file__).resolve().parents[2]

    if args.cmd == "doctor":
        root = Path(args.source_root).resolve() if args.source_root else default_root
        print(json.dumps(_doctor_report(root), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "compile":
        comp = parse_notation(args.notation, pH=args.pH, verify_rdkit=True)
        out = comp.to_dict()
        if args.developability:
            out["developability"] = score_macrocycle_developability(comp)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "optimize":
        eng = MonomerOptimizationEngine()
        if args.history_json:
            hist_data = json.loads(Path(args.history_json).read_text(encoding="utf-8"))
            res = eng.propose_surrogate_pareto_batch(
                parent_notation=args.notation,
                history_records=hist_data.get("history", []),
                objectives=hist_data.get("objectives", [{"name": "score", "direction": "maximize"}]),
                batch_size=args.batch_size,
                pH=args.pH,
            )
        else:
            res = eng.enumerate_medicinal_modifications(
                args.notation,
                pH=args.pH,
                max_candidates=args.max_candidates,
            )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "catalog":
        root = Path(args.source_root).resolve() if args.source_root else default_root
        print(json.dumps(domain_catalog(root), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "mcp":
        root = Path(args.repo_root).resolve() if args.repo_root else default_root
        cmd_parts = ["codex", "mcp", "add", "peppilot", "--", sys.executable, "-m", "peppilot.mcp.server", "--repo-root", str(root)]
        if args.registry:
            cmd_parts += ["--registry", str(Path(args.registry).resolve())]
        if args.job_root:
            cmd_parts += ["--job-root", str(Path(args.job_root).resolve())]
        if args.print_codex_cmd:
            print(" ".join(cmd_parts))
            return 0
        if args.install_codex:
            codex_bin = shutil.which("codex")
            if not codex_bin:
                print("Error: `codex` binary not found on PATH.", file=sys.stderr)
                return 1
            subprocess.run(["codex", "mcp", "remove", "peppilot"], capture_output=True)
            completed = subprocess.run(cmd_parts, check=False, text=True, capture_output=True)
            sys.stdout.write(completed.stdout)
            sys.stderr.write(completed.stderr)
            return completed.returncode
        from .mcp.server import PepPilotMCPServer

        srv = PepPilotMCPServer(
            repo_root=root,
            skill_roots=args.skills_dir,
            registry_path=args.registry,
            job_root=args.job_root,
        )
        srv.serve_stdio()
        return 0

    broker = Broker(args.root, args.registry)
    if args.cmd == "submit":
        req = json.loads(Path(args.request).read_text(encoding="utf-8"))
        out = broker.submit(
            profile=req["profile"],
            input_refs=req["input_refs"],
            idempotency_key=req["idempotency_key"],
            resources=req["resources"],
            slot_values=req.get("slot_values"),
        )
    else:
        out = getattr(broker, args.cmd)(args.job_id)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

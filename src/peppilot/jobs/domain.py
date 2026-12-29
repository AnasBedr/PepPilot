"""Execute hash-pinned atomistic domain methods from PepPilot engines."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from typing import Any

from .contracts import TOOLS, sha256


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_tools(repo: str | Path, source_hashes: dict[str, str]):
    repo = Path(repo).resolve(strict=True)
    required = {
        "src/peppilot/engines/base.py",
        "src/peppilot/engines/errors.py",
        "src/peppilot/engines/crosslinked_peptide_structure.py",
        "src/peppilot/engines/tbmb_bicyclic_docking.py",
    }
    required |= {f"src/peppilot/engines/_crosslinked_impl/{x}.py" for x in set(TOOLS.values()) if x != "tbmb_bicyclic_docking"}
    contract = "src/peppilot/engines/_crosslinked_impl/ensemble_contract.py"
    optional_modules = [
        "tbmb_md_stage_a",
        "tbmb_md_build",
        "tbmb_md_production",
        "tbmb_md_equilibrate",
        "tbmb_md_minimize",
        "peptide_permeability",
        "peptide_structure",
    ]
    for module in optional_modules:
        relative = f"src/peppilot/engines/{module}.py"
        if relative in source_hashes:
            required.add(relative)
    if (repo / contract).exists():
        required.add(contract)
    if not required <= source_hashes.keys():
        raise ValueError(f"incomplete_source_pin:{sorted(required - source_hashes.keys())}")
    for relative in required:
        if sha256(repo / relative) != source_hashes[relative]:
            raise ValueError(f"domain_source_changed:{relative}")

    src_dir = str(repo / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    import peppilot.engines.base as base

    if sha256(base.__file__) != source_hashes["src/peppilot/engines/base.py"]:
        raise ValueError("domain_package_source_mismatch")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    if contract in required:
        import importlib

        module = importlib.import_module("peppilot.engines._crosslinked_impl.ensemble_contract")
        if sha256(module.__file__) != source_hashes[contract]:
            raise ValueError("domain_contract_source_mismatch")

    cross = load_module("peptide_domain_cross", repo / "src/peppilot/engines/crosslinked_peptide_structure.py")
    docking = load_module("peptide_domain_docking", repo / "src/peppilot/engines/tbmb_bicyclic_docking.py")
    extra_loaded: list[Any] = [cross, docking]
    for extra in ("peptide_permeability", "peptide_structure"):
        rel = f"src/peppilot/engines/{extra}.py"
        if rel in source_hashes and (repo / rel).is_file():
            extra_loaded.append(load_module(f"peptide_domain_{extra}", repo / rel))

    tools: dict[str, Any] = {}
    all_tool_names = {
        *TOOLS,
        "parameterize_tbmb_scaffold",
        "relax_complexes",
        "predict_cyclic_peptide_permeability",
        "predict_cyclic_peptide_structure",
    }
    for name in all_tool_names:
        for mod in extra_loaded:
            if hasattr(mod, name):
                fn = getattr(mod, name)
                if hasattr(fn, "_peppilot_tool"):
                    tools[name] = fn._peppilot_tool
                    break
    return tools, docking


def execute(folder: Path, request: dict[str, Any]):
    profile = request["profile"]
    tools, docking = load_tools(profile["source_root"], profile["source_hashes"])
    original_popen = subprocess.Popen

    def allowed_popen(argv, *args, **kwargs):
        if kwargs.get("shell") or kwargs.get("start_new_session") or kwargs.get("preexec_fn") or isinstance(argv, str) or not argv:
            raise ValueError("shell_execution_rejected")
        binary = shutil.which(str(argv[0]))
        if not binary or profile.get("executables", {}).get(str(Path(binary).resolve())) != sha256(binary):
            raise ValueError("unregistered_executable")
        return original_popen(argv, *args, **kwargs)

    subprocess.Popen = allowed_popen
    staged = folder / "working_inputs"
    staged.mkdir(exist_ok=True)
    mapped: dict[str, Path] = {}
    for ref, item in request["inputs"].items():
        relative = Path(item.get("staged_path", ref + Path(item["path"]).suffix))
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("invalid_staged_path")
        mapped[ref] = staged / relative
        mapped[ref].parent.mkdir(parents=True, exist_ok=True)
    if len(set(mapped.values())) != len(mapped):
        raise ValueError("duplicate_staged_path")

    aliases: dict[str, str] = {}
    for ref, item in request["inputs"].items():
        aliases[item["source"]] = str(mapped[ref])
        aliases[item["path"]] = str(mapped[ref])

    def rewrite(value):
        if isinstance(value, dict):
            return {k: (str(folder / "output") if k in {"workdir", "output_dir"} else rewrite(v)) for k, v in value.items()}
        if isinstance(value, list):
            return [rewrite(v) for v in value]
        if isinstance(value, str):
            if value in aliases:
                return aliases[value]
            if value.startswith("/"):
                if value in profile.get("executables", {}):
                    return value
                raise ValueError("unregistered_transitive_input")
            if ".." in Path(value).parts:
                raise ValueError("transitive_path_traversal")
        return value

    for ref, item in request["inputs"].items():
        source = folder / "inputs" / ref
        if mapped[ref].suffix in {".json", ".yaml", ".yml"}:
            import yaml

            obj = json.loads(source.read_text(encoding="utf-8")) if mapped[ref].suffix == ".json" else yaml.safe_load(source.read_text(encoding="utf-8"))
            mapped[ref].write_text(json.dumps(rewrite(obj)), encoding="utf-8")
        else:
            shutil.copyfile(source, mapped[ref])

    def fixed_run(command, log, cwd=None):
        argv = shlex.split(command)
        if not argv or any(token in {"|", ">", ">>", "<", "&&", ";", "&"} for token in argv):
            raise ValueError("shell_template_rejected")
        binary = Path(argv[0])
        approved = profile.get("executables", {})
        if not binary.is_absolute() or approved.get(str(binary)) != sha256(binary):
            raise ValueError("unregistered_executable")
        result = subprocess.run(argv, shell=False, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_bytes(result.stdout)
        if result.returncode:
            raise RuntimeError("domain_program_failed")

    docking._run = fixed_run

    def resolve(value):
        if isinstance(value, dict):
            return {k: resolve(v) for k, v in value.items()}
        if isinstance(value, list):
            return [resolve(v) for v in value]
        if not isinstance(value, str):
            return value
        if value == "$compiled_chemical_spec":
            if "_compiled_chemical_spec" not in mapped:
                raise ValueError("missing_compiled_chemical_spec")
            return mapped["_compiled_chemical_spec"].read_text(encoding="utf-8")
        if value.startswith("$bundle:"):
            relative = Path(value.removeprefix("$bundle:"))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("invalid_bundle")
            path = staged / relative
            if not path.is_dir():
                raise ValueError("unregistered_bundle")
            return str(path)
        if value == "$output":
            return str(folder / "output")
        if value.startswith("$input:"):
            ref = value.removeprefix("$input:")
            if ref not in request["inputs"]:
                raise ValueError("unregistered_input")
            return str(mapped[ref])
        if value.startswith("$json:"):
            ref = value.removeprefix("$json:")
            if ref not in request["inputs"]:
                raise ValueError("unregistered_input")
            obj = json.loads(mapped[ref].read_text(encoding="utf-8"))
            return json.dumps(resolve(obj))
        if value in {str(p) for p in mapped.values()} or value in profile.get("executables", {}):
            return value
        if value.startswith("/") or value.startswith("~") or ".." in Path(value).parts:
            raise ValueError("unregistered_path_in_profile")
        return value

    args = resolve(profile["arguments"])
    if profile["method"] in {
        "prepare_receptor",
        "detect_pockets",
        "diffdock_screen",
        "vina_refine",
        "parameterize_tbmb_scaffold",
        "relax_complexes",
    }:
        import yaml

        query = yaml.safe_load(Path(args["query_path"]).read_text(encoding="utf-8"))
        policy = profile["task_profile"]
        if sorted(query["retain_chains"]) != sorted(policy["retain_chains"]):
            raise ValueError("receptor_profile_chain_mismatch")

    if profile["method"] == "tbmb_md_production":
        for name in ["tbmb_md_minimize", "tbmb_md_equilibrate", "tbmb_md_production"]:
            relative = f"src/peppilot/engines/{name}.py"
            if profile["source_hashes"].get(relative) != sha256(Path(profile["source_root"]) / relative):
                raise ValueError("unbound_md_source")
            module = load_module("peppilot.engines." + name, Path(profile["source_root"]) / relative)
        config = args["config"]
        config["output_dir"] = str(folder / "output" / "md")
        config.setdefault("runtime", {})["platform"] = "CUDA" if profile.get("gpu_ids") else "CPU"
        if profile.get("gpu_ids"):
            config["runtime"]["platform_properties"] = {"DeviceIndex": "0", "Precision": "mixed"}
        scope = profile["production_scope"]
        if (
            config["candidate_count"] != scope["candidate_count"]
            or config["replicas_per_candidate"] != scope["replicas_per_candidate"]
            or config["production"]["duration_ns"] != scope["ns_per_replica"]
        ):
            raise ValueError("approved_md_scope_mismatch")
        return module.run_production(config, staged, args.get("rank"), args.get("replica"), resume=True, overwrite=False)

    if profile["method"] not in tools:
        raise ValueError(f"tool_not_loaded:{profile['method']}")
    tool = tools[profile["method"]]
    args = tool.args_schema.model_validate(args).model_dump()
    raw = tool.func(**args)
    return json.loads(raw) if isinstance(raw, str) else raw

"""Dedicated contract tests for all 25 unified skills (10 Tier-1 Native + 5 Tier-2 Adapters + 10 Tier-3 Community)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from peppilot.infra.bus.skill_loader import SkillRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_unified_three_tier_skill_directory_and_cli_contracts():
    native_dir = REPO_ROOT / "skills" / "native"
    adapters_dir = REPO_ROOT / "skills" / "adapters"
    community_dir = REPO_ROOT / "skills" / "community" / "adaptyvbio"

    reg_native = SkillRegistry([native_dir])
    reg_adapters = SkillRegistry([adapters_dir])
    reg_comm = SkillRegistry([community_dir])

    expected_native = len(list(native_dir.glob("*/SKILL.md")))
    assert len(reg_native.list_skills()) == expected_native >= 14
    assert len(reg_adapters.list_skills()) == 5
    assert len(reg_comm.list_skills()) == 10

    # Every Tier-1 Native and Tier-2 Adapter skill must have an executable entrypoint supporting `--help` and `--describe`
    for sk in reg_native.list_skills() + reg_adapters.list_skills():
        ep = sk.get("entrypoint")
        assert ep, f"Missing entrypoint in {sk['id']}"
        script_path = Path(sk["path"]) / ep
        assert script_path.is_file(), f"Missing script {script_path}"

        help_proc = subprocess.run([sys.executable, str(script_path), "--help"], capture_output=True, text=True, timeout=20)
        assert help_proc.returncode == 0, f"--help failed for {sk['id']}: {help_proc.stderr}"

        desc_proc = subprocess.run([sys.executable, str(script_path), "--describe"], capture_output=True, text=True, timeout=20)
        assert desc_proc.returncode == 0, f"--describe failed for {sk['id']}: {desc_proc.stderr}"
        meta = json.loads(desc_proc.stdout)
        assert isinstance(meta, dict)


def test_flagship_tbmb_and_crosslinked_native_skills_execute_payload():
    for rel_script, payload in [
        (
            "skills/native/tbmb-bicyclic-docking/scripts/run.py",
            {"notation": "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)", "retain_chains": ["A"]},
        ),
        (
            "skills/native/crosslinked-peptide-structure/scripts/run.py",
            {"notation": "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)", "num_conformers": 2},
        ),
    ]:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / rel_script)],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert out["status"] == "ok"

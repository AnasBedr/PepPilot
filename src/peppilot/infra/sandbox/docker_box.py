"""Lightweight reproducible Docker compute sandbox for Python/R/CLI science."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import time
from typing import Any

from .process_scope import ProcessScope
from .terminal import BoundedTerminalLog


@dataclass
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    elapsed_s: float
    image: str
    artifact_hashes: dict[str, str]


class DockerSandbox:
    """Isolated read-only input container runner supporting Python, R, and CLI tools."""

    DEFAULT_BIO_IMAGE = "sha256:eb08016fb46c327e3bb51e98e97c1a96e1c3d3bea5a4767e869db41f5fe658ae"

    def __init__(
        self,
        *,
        image: str = DEFAULT_BIO_IMAGE,
        docker_host: str | None = None,
        cpus: float = 4.0,
        memory_gb: int = 8,
        pids_limit: int = 256,
        network: str = "none",
    ) -> None:
        self.image = image
        self.docker_host = docker_host
        self.cpus = cpus
        self.memory_gb = memory_gb
        self.pids_limit = pids_limit
        self.network = network

    def _base_cmd(self) -> list[str]:
        cmd = ["docker"]
        if self.docker_host:
            cmd.extend(["-H", self.docker_host])
        return cmd

    def build_run_command(
        self,
        *,
        script_path: Path,
        input_dir: Path,
        output_dir: Path,
        interpreter: str | None = None,
        argv: list[str] | None = None,
    ) -> list[str]:
        script = script_path.resolve()
        if interpreter is None:
            interpreter = "/opt/conda-r/bin/Rscript" if script.suffix.lower() == ".r" else "/opt/python/bin/python"
        return [
            *self._base_cmd(),
            "run",
            "--rm",
            "--read-only",
            "--network",
            self.network,
            "--cpus",
            str(self.cpus),
            "--memory",
            f"{self.memory_gb}g",
            "--pids-limit",
            str(self.pids_limit),
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=1g",
            "--mount",
            f"type=bind,src={input_dir.resolve()},dst=/inputs/data,readonly",
            "--mount",
            f"type=bind,src={script.parent},dst=/scripts,readonly",
            "--mount",
            f"type=bind,src={output_dir.resolve()},dst=/workspace",
            "-w",
            "/workspace",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
            "-e",
            "OMP_NUM_THREADS=1",
            self.image,
            interpreter,
            f"/scripts/{script.name}",
            *(argv or []),
        ]

    @staticmethod
    def hash_artifacts(output_dir: Path) -> dict[str, str]:
        hashes: dict[str, str] = {}
        if not output_dir.is_dir():
            return hashes
        for path in sorted(output_dir.rglob("*")):
            if path.is_file() and not path.is_symlink():
                h = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        h.update(chunk)
                hashes[path.relative_to(output_dir).as_posix()] = h.hexdigest()
        return hashes

    def run_script(
        self,
        *,
        script_path: str | Path,
        input_dir: str | Path,
        output_dir: str | Path,
        interpreter: str | None = None,
        argv: list[str] | None = None,
        timeout_s: int = 300,
    ) -> SandboxResult:
        out = Path(output_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        cmd = self.build_run_command(
            script_path=Path(script_path),
            input_dir=Path(input_dir),
            output_dir=out,
            interpreter=interpreter,
            argv=argv,
        )
        started = time.monotonic()
        stdout_log = BoundedTerminalLog()
        stderr_log = BoundedTerminalLog()
        with ProcessScope():
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s)
        stdout_log.write(proc.stdout)
        stderr_log.write(proc.stderr)
        return SandboxResult(
            exit_code=proc.returncode,
            stdout=stdout_log.text(),
            stderr=stderr_log.text(),
            elapsed_s=time.monotonic() - started,
            image=self.image,
            artifact_hashes=self.hash_artifacts(out),
        )

    def replay_check(
        self,
        *,
        script_path: str | Path,
        input_dir: str | Path,
        work_root: str | Path,
        trials: int = 2,
        timeout_s: int = 300,
    ) -> dict[str, Any]:
        root = Path(work_root).resolve()
        results = []
        for idx in range(1, trials + 1):
            res = self.run_script(
                script_path=script_path,
                input_dir=input_dir,
                output_dir=root / f"trial-{idx}",
                timeout_s=timeout_s,
            )
            results.append(res)
        first = results[0].artifact_hashes if results else {}
        reproducible = bool(results) and all(
            r.exit_code == 0 and r.artifact_hashes == first for r in results
        )
        return {
            "reproducible": reproducible,
            "trials": len(results),
            "exit_codes": [r.exit_code for r in results],
            "artifact_hashes": first,
        }

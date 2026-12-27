"""Stdlib-only NVIDIA GPU availability probe (respects Exclusive_Process compute mode & CUDA_VISIBLE_DEVICES).

Shared by local GPU skills (`esm2-local-scorer`, `colabfold-local`) and `ESM2GPUWorldModel`
so automated runs never collide with occupied `Exclusive_Process` GPUs or low-VRAM cards on
multi-user GPU clusters.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import shutil
import subprocess
from typing import Sequence


@dataclass(frozen=True)
class GpuInfo:
    index: int
    pci_bus_id: str
    compute_mode: str
    memory_free_mib: int
    memory_total_mib: int
    active_app_count: int

    @property
    def usable(self) -> bool:
        mode = self.compute_mode.strip().lower()
        if mode == "prohibited":
            return False
        if mode in {"exclusive_process", "exclusive_thread"} and self.active_app_count > 0:
            return False
        return True


def parse_nvidia_smi_output(gpu_csv: str, apps_csv: str = "") -> list[GpuInfo]:
    """Parse CSV outputs from `nvidia-smi --query-gpu` and `--query-compute-apps`."""
    app_counts: dict[str, int] = {}
    for raw_line in (apps_csv or "").splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("gpu_bus_id"):
            continue
        bus_id = line.split(",")[0].strip().upper()
        if bus_id:
            app_counts[bus_id] = app_counts.get(bus_id, 0) + 1

    gpus: list[GpuInfo] = []
    for raw_line in (gpu_csv or "").splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("index"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            compute_mode = parts[1]
            mem_free = int(float(parts[2].replace("MiB", "").strip()))
            mem_total = int(float(parts[3].replace("MiB", "").strip()))
            bus_id = parts[4].upper()
        except ValueError:
            continue
        gpus.append(
            GpuInfo(
                index=idx,
                pci_bus_id=bus_id,
                compute_mode=compute_mode,
                memory_free_mib=mem_free,
                memory_total_mib=mem_total,
                active_app_count=app_counts.get(bus_id, 0),
            )
        )
    return gpus


def query_local_gpus(timeout_s: float = 5.0) -> list[GpuInfo]:
    """Query local NVIDIA GPUs via `nvidia-smi`. Returns empty list when unavailable."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        gpu_proc = subprocess.run(
            [
                smi,
                "--query-gpu=index,compute_mode,memory.free,memory.total,pci.bus_id",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if gpu_proc.returncode != 0 or not gpu_proc.stdout.strip():
            return []
        apps_proc = subprocess.run(
            [smi, "--query-compute-apps=gpu_bus_id,pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        apps_out = apps_proc.stdout if apps_proc.returncode == 0 else ""
        return parse_nvidia_smi_output(gpu_proc.stdout, apps_out)
    except Exception:
        return []


def parse_visible_gpu_tokens(visible_env: str | None) -> list[str] | None:
    """Parse `CUDA_VISIBLE_DEVICES`. Returns None if unset, [] if explicitly masked off."""
    if visible_env is None:
        return None
    raw = visible_env.strip()
    if not raw or raw.lower() in {"-1", "nodevfiles", "none"}:
        return []
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if any(tok.lower() in {"-1", "nodevfiles"} for tok in tokens):
        return []
    return tokens


def select_best_physical_gpu(
    *,
    min_free_mib: int = 1024,
    preferred_index: int | None = None,
    allowed_visible: str | None = None,
    respect_env: bool = True,
    gpus: Sequence[GpuInfo] | None = None,
) -> tuple[GpuInfo | None, str | None]:
    """Select the cleanest usable NVIDIA GPU, skipping Prohibited and occupied Exclusive_Process cards.

    Returns `(selected_gpu, note_or_reason)`.
    """
    env_val = allowed_visible if allowed_visible is not None else (os.environ.get("CUDA_VISIBLE_DEVICES") if respect_env else None)
    tokens = parse_visible_gpu_tokens(env_val)
    if tokens is not None and len(tokens) == 0:
        return None, "cuda_masked_out_by_CUDA_VISIBLE_DEVICES"

    all_gpus = list(gpus) if gpus is not None else query_local_gpus()
    if not all_gpus:
        return None, "no_nvidia_gpus_detected"

    if tokens is not None:
        allowed_set = {t.upper() for t in tokens}
        candidates = [
            g for g in all_gpus if str(g.index) in allowed_set or g.pci_bus_id.upper() in allowed_set
        ]
        if not candidates:
            return None, f"no_gpus_matched_CUDA_VISIBLE_DEVICES={env_val!r}"
    else:
        candidates = list(all_gpus)

    usable = [g for g in candidates if g.usable]
    if not usable:
        busy_desc = ", ".join(
            f"GPU {g.index} ({g.compute_mode}, apps={g.active_app_count})" for g in candidates
        )
        return None, f"all_visible_gpus_unavailable_or_exclusive_busy: {busy_desc}"

    sufficient = [g for g in usable if g.memory_free_mib >= min_free_mib]
    pool = sufficient if sufficient else usable
    low_vram_note = None if sufficient else f"below_min_free_mib_{min_free_mib}"

    if preferred_index is not None:
        for g in pool:
            if g.index == preferred_index:
                return g, low_vram_note

    # Sort by free VRAM descending, then fewer active apps, then lowest index
    pool.sort(key=lambda g: (-g.memory_free_mib, g.active_app_count, g.index))
    chosen = pool[0]
    note = low_vram_note
    if preferred_index is not None and chosen.index != preferred_index:
        note = f"preferred_gpu_{preferred_index}_unavailable_selected_gpu_{chosen.index}"
    return chosen, note

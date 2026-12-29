#!/usr/bin/env python3
"""Local GPU ESM-2 Skill entrypoint for zero-cost sequence scoring & closed-loop proposals."""
from __future__ import annotations
import sys as _s, json as _j
if "--describe" in _s.argv:
    print(_j.dumps({"skill": "esm2-local-scorer", "status": "ready"}))
    raise SystemExit(0)


import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT / "src"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from peppilot.infra.sandbox.gpu_probe import select_best_physical_gpu
from peppilot.infra.world_model.base import ObjectiveSpec, ObservationRecord, ParameterSpec


def _prepare_gpu_environment(requested_device: str | None) -> tuple[str | None, int | None, str | None]:
    """Select a clean usable GPU BEFORE importing torch so CUDA never touches occupied Exclusive_Process GPUs."""
    req = (requested_device or "auto").strip().lower()
    if req == "cpu":
        return "cpu", None, None

    pref_idx: int | None = None
    if req.startswith("cuda:"):
        try:
            pref_idx = int(req.split(":", 1)[1])
        except ValueError:
            pref_idx = None

    # Only pre-pin when CUDA_VISIBLE_DEVICES is unset or lists multiple GPUs; never escape an explicit single-GPU mask
    existing_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    best, note = select_best_physical_gpu(
        min_free_mib=1536,
        preferred_index=(pref_idx if not existing_vis else None),
        allowed_visible=existing_vis,
        respect_env=True,
    )
    if best is None:
        if note and note != "no_nvidia_gpus_detected":
            return "cpu", None, note
        return requested_device, None, note

    # Pin CUDA_VISIBLE_DEVICES to the single verified physical GPU before torch initializes CUDA
    os.environ["CUDA_VISIBLE_DEVICES"] = str(best.index)
    return "cuda:0", best.index, note


def _resolve_default_model(explicit: str | None) -> str:
    if explicit:
        return explicit
    env_m = os.environ.get("PEPPILOT_ESM2_MODEL")
    if env_m:
        return env_m
    for local_cand in [
        ROOT / "data" / "models" / "esm2_t33_650M_UR50D",
        ROOT / "data" / "models" / "esm2_t12_35M_UR50D",
    ]:
        if local_cand.is_dir() and (
            (local_cand / "model.safetensors").is_file() or (local_cand / "pytorch_model.bin").is_file()
        ):
            return str(local_cand)
    return "facebook/esm2_t12_35M_UR50D"


def main() -> int:
    parser = argparse.ArgumentParser(description="Local GPU ESM-2 scoring & active-learning proposal Skill")
    parser.add_argument("--input", type=Path, default=None, help="JSON query file (or stdin)")
    parser.add_argument("--model", default=None, help="Local model directory or HF repo id")
    parser.add_argument("--device", default=None, help="Device: auto (default), cuda:0, or cpu")
    parser.add_argument("--seed", type=int, default=42)
    args, unknown_args = parser.parse_known_args()

    raw = args.input.read_text(encoding="utf-8") if args.input is not None else sys.stdin.read()
    if not raw.strip():
        print(
            json.dumps(
                {
                    "schema": "peppilot-esm2-local-skill-v1",
                    "ok": False,
                    "error": "Empty JSON input on stdin/--input.",
                    "expected_example": {"mode": "score", "sequences": ["KWKLFKKIGAVLKVL"], "top_k": 5},
                },
                indent=2,
            )
        )
        return 2
    payload = json.loads(raw)
    t0 = time.monotonic()

    requested_device = str(args.device or payload.get("device") or "auto")
    effective_device, physical_gpu, pre_note = _prepare_gpu_environment(requested_device)

    from plugins.world_models.esm2_gpu_adapter import ESM2GPUWorldModel

    model_path = _resolve_default_model(args.model or payload.get("model"))
    mode = str(payload.get("mode", "score")).lower()
    pool = list(payload.get("candidate_pool") or payload.get("sequences") or [])
    backbone = str(payload.get("backbone") or (pool[0] if pool else ""))
    positions = [int(x) for x in (payload.get("mutable_positions") or [])]

    wm = ESM2GPUWorldModel(
        model_name=model_path,
        device=effective_device,
        seed=int(payload.get("seed", args.seed)),
        candidate_pool=pool or None,
    )
    backend_tag = "local_gpu" if str(wm.device).startswith("cuda") else "local_cpu"
    fallback_reason = wm.device_fallback_reason or pre_note

    if mode == "propose":
        metric = str(payload.get("metric", "fitness"))
        direction = str(payload.get("direction", "maximize"))
        batch_size = int(payload.get("batch_size", 8))
        iteration = int(payload.get("iteration", 1))
        space = [
            ParameterSpec(
                name="variant_seq",
                kind="sequence_mutation",
                backbone=backbone,
                mutable_positions=positions,
                max_mutations=max(1, len(positions) or 3),
            )
        ]
        objs = [ObjectiveSpec(metric=metric, direction=direction)]
        history = [
            ObservationRecord(
                candidate_id=str(h.get("candidate_id", f"obs_{i}")),
                parameters=dict(h.get("parameters") or {"variant_seq": h.get("sequence", "")}),
                sequence=str(h.get("sequence") or (h.get("parameters") or {}).get("variant_seq", "")),
                metrics={k: float(v) for k, v in (h.get("metrics") or {}).items()},
                qc_passed=bool(h.get("qc_passed", True)),
                censored=dict(h.get("censored") or {}),
                round_index=int(h.get("round_index", 1)),
            )
            for i, h in enumerate(payload.get("history") or [], start=1)
        ]
        props = wm.propose(
            search_space=space,
            objectives=objs,
            batch_size=batch_size,
            history=history,
            iteration=iteration,
            constraints=payload.get("constraints"),
        )
        out: dict[str, Any] = {
            "schema": "peppilot-esm2-local-skill-v1",
            "mode": "propose",
            "backend": backend_tag,
            "device": wm.device,
            "requested_device": requested_device,
            "physical_gpu": physical_gpu if backend_tag == "local_gpu" else None,
            "device_fallback_reason": fallback_reason,
            "model": model_path,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "proposals": [p.to_dict() for p in props],
        }
    else:
        seqs = list(dict.fromkeys(pool))
        llrs = wm.score_zero_shot_llr(seqs, backbone, positions)
        embs = wm.embed_sequences(seqs, positions)
        import numpy as np

        centered = embs - embs.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(centered, axis=1)
        scored = [
            {
                "sequence": s,
                "zero_shot_llr": round(float(llr), 5),
                "embedding_novelty": round(float(nrm), 5),
            }
            for s, llr, nrm in zip(seqs, llrs, norms)
        ]
        if any(abs(x["zero_shot_llr"]) > 1e-9 for x in scored):
            scored.sort(key=lambda x: x["zero_shot_llr"], reverse=True)
        else:
            scored.sort(key=lambda x: x["embedding_novelty"], reverse=True)
        top_k = int(payload.get("top_k", len(scored)))
        out = {
            "schema": "peppilot-esm2-local-skill-v1",
            "mode": "score",
            "backend": backend_tag,
            "device": wm.device,
            "requested_device": requested_device,
            "physical_gpu": physical_gpu if backend_tag == "local_gpu" else None,
            "device_fallback_reason": fallback_reason,
            "model": model_path,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "total_scored": len(scored),
            "ranked_sequences": scored[:top_k],
        }
    if unknown_args:
        out["ignored_cli_args"] = unknown_args

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

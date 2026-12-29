#!/usr/bin/env python3
"""Aggregate individual single-model AnewDesignBench JSON outputs into the sanitized multi-model scorecard."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

OFFICIAL_KEYS = [
    "official_valid",
    "official_outcome_score_static_only",
    "official_static_recall",
    "official_recovered_count",
    "official_reference_count",
    "official_clash_penalty_points",
    "official_clashing_pairs",
    "official_cis_amide_penalty_points",
    "official_cis_amide_count",
    "official_novelty_ok",
    "official_max_tanimoto_similarity",
    "official_aa_units",
    "official_thioether_rings",
]


def sanitize_arm(arm_data: dict) -> dict:
    clean = {"sequence": arm_data.get("sequence") or arm_data.get("selected_sequence_by_local_env")}
    if "estimated_local_score" in arm_data:
        clean["estimated_local_env_score_max40"] = arm_data["estimated_local_score"]
    elif "best_local_env_score" in arm_data:
        clean["estimated_local_env_score_max40"] = arm_data["best_local_env_score"]
    for k in OFFICIAL_KEYS:
        if k in arm_data:
            clean[k] = arm_data[k]
    if isinstance(arm_data.get("local_trials"), list):
        clean["local_trials"] = [
            {
                "trial": t.get("trial", i + 1),
                "sequence": t.get("sequence"),
                "normalized_biln": t.get("normalized_biln"),
                "estimated_local_static_score_max40": t.get("estimated_local_static_score_max40"),
            }
            for i, t in enumerate(arm_data["local_trials"])
        ]
    for extra in ("agent_status", "agent_journal_events", "agent_tool_calls", "lineage_verified"):
        if extra in arm_data:
            clean[extra] = arm_data[extra]
    if isinstance(arm_data.get("iterative_build_history"), list):
        hist = arm_data["iterative_build_history"]
        clean["macrocycle_builds_count"] = len(hist)
        clean["iterative_build_history"] = [
            {
                "attempt": h.get("attempt"),
                "normalized_biln": h.get("normalized_biln"),
                "closure_cys_position": h.get("closure_cys_position"),
                "prolif_interaction_recall": h.get("prolif_interaction_recall"),
                "target_interactions_recovered": h.get("target_interactions_recovered"),
                "vdw_clashing_pairs_charged": h.get("vdw_clashing_pairs_charged"),
                "cis_amides": h.get("cis_amides"),
                "estimated_local_static_score_max40": h.get("estimated_local_static_score_max40"),
            }
            for h in hist
        ]
    return clean


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge single-model AnewDesignBench JSON runs without touching existing files unless --out is passed.")
    ap.add_argument("inputs", nargs="+", help="Paths to single-model evaluation JSON files")
    ap.add_argument("--out", required=True, help="Destination path for combined multi-model JSON")
    args = ap.parse_args()

    models_out = []
    for in_file in args.inputs:
        raw = json.loads(Path(in_file).read_text(encoding="utf-8"))
        tasks_clean = []
        for t in raw.get("tasks", []):
            t_out = {"task_id": t["task_id"], "elapsed_sec": t.get("elapsed_sec"), "official_scorer": t.get("official_scorer")}
            for arm_key in (
                "arm1_bare_centroid_no_pose_opt",
                "arm2_oneshot_same_3d_pose_opt",
                "arm3_best_of_4_same_3d_pose_opt",
                "arm4_peppilot_closed_loop_agent",
            ):
                if arm_key in t:
                    t_out[arm_key] = sanitize_arm(t[arm_key])
            tasks_clean.append(t_out)
        models_out.append(
            {
                "llm_backbone": raw.get("llm_backbone_matched", Path(in_file).stem),
                "aggregate_metrics": raw.get("aggregate_metrics", {}),
                "tasks": tasks_clean,
            }
        )

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"models": models_out}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Aggregated {len(models_out)} model scorecards -> {out_path}")


if __name__ == "__main__":
    main()

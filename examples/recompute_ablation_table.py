#!/usr/bin/env python3
"""Zero-dependency, read-only audit & table recomputation for `examples/results/anewdesignbench_peptide_ablation.json`."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean


def main() -> None:
    path = Path(__file__).resolve().parent / "results" / "anewdesignbench_peptide_ablation.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    print(f"{'Model':28s} | {'Task':30s} | {'Arm1':>5s} | {'Arm2':>6s} | {'Arm3':>6s} | {'Arm4':>6s} | {'Builds':>6s} | {'1stBest':>7s}")
    print("-" * 112)
    for model in data["models"]:
        keys = sorted(model["aggregate_metrics"])
        for task in model["tasks"]:
            a, b, c, d = [task[k] for k in keys]
            assert a["sequence"] == b["sequence"], "Arm 1 & Arm 2 single-shot proposal must match"
            trials, builds = c["local_trials"], d["iterative_build_history"]
            for entry, attempts in [(c, trials), (d, builds)]:
                best = max(attempts, key=lambda x: x["estimated_local_static_score_max40"])
                assert entry["sequence"] == best["normalized_biln"], "Selected candidate must match first local optimum"
            assert len(builds) == d["macrocycle_builds_count"]
            first_best_idx = next(
                i + 1
                for i, x in enumerate(builds)
                if x["estimated_local_static_score_max40"] == max(y["estimated_local_static_score_max40"] for y in builds)
            )
            scores = [entry["official_outcome_score_static_only"] for entry in (a, b, c, d)]
            proxy_first4 = [max(x["estimated_local_static_score_max40"] for x in t[:4]) for t in (trials, builds)]
            rows.append([*scores, len(trials), len(builds), *proxy_first4])
            print(
                f"{model['llm_backbone']:28s} | {task['task_id']:30s} | "
                f"{scores[0]:5.2f} | {scores[1]:6.2f} | {scores[2]:6.2f} | {scores[3]:6.2f} | "
                f"{len(builds):6d} | {first_best_idx:7d}"
            )

    means = [round(mean(col), 3) for col in zip(*rows)]
    print("-" * 112)
    print(f"Equal-weight means (Arm1..Arm4): {means[:4]} | Total builds Arm3={sum(r[4] for r in rows)}, Arm4={sum(r[5] for r in rows)}")
    print(f"First-4 local proxy maxima (Arm3 vs Arm4): {means[6]} vs {means[7]}")
    for i, label in [(1, "Arm 2 (1-Shot+Same3D)"), (2, "Arm 3 (Best-of-4+Same3D)")]:
        diffs = [r[3] - r[i] for r in rows]
        print(f"Arm 4 vs {label}: wins={sum(v > 0 for v in diffs)}, ties={diffs.count(0)}, losses={sum(v < 0 for v in diffs)}")


if __name__ == "__main__":
    main()

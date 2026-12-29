# PepPilot Examples & Official Benchmark Reproduction

1. **[`quickstart_pipeline.py`](quickstart_pipeline.py) (30-Second Zero-Config Quickstart)**:
   Runs offline on CPU with zero API keys: compiles a `TBMB` 3-arm bicyclic peptide (`BILN <-> HELM v2`), proposes a censoring-aware **Tobit-EI Gaussian Process** lead-optimization batch preserving `<` / `>` assay bounds, and builds/validates a 3D `D`-amino-acid + `N`-methylated internal-Cys lariat thioether macrocycle.
   ```bash
   python examples/quickstart_pipeline.py
   ```
2. **[`evaluate_anewdesignbench_peptides.py`](evaluate_anewdesignbench_peptides.py) (4-Arm Zero-Leakage Official Benchmark)**:
   Runs the 4-arm Apples-to-Apples live LLM evaluation on [`AnewLabs/AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) thioether macrocyclic peptide tasks (`cp-core-o60885-p3--thioether` & `cp-core-p01584-p1--thioether`) using the unmodified official `tests/runtime/scorer.py::measure` blind verifier.
3. **[`results/anewdesignbench_peptide_ablation.json`](results/anewdesignbench_peptide_ablation.json)**:
   Sanitized 4-model (`DeepSeek-V4-Pro`, `GLM-5.4`, `Kimi-K3.1-Pro`, `DeepSeek-V4.1-Flash`) × 4-arm evaluation scorecard.

4. **[`recompute_ablation_table.py`](recompute_ablation_table.py)**: Zero-dependency, read-only verifier that audits and recomputes all multi-model table statistics directly from the published JSON.
5. **[`aggregate_anewdesignbench_results.py`](aggregate_anewdesignbench_results.py)**: Combines single-model JSON outputs into a sanitized multi-model scorecard.

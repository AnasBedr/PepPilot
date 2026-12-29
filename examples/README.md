# PepPilot Examples & Official Benchmark Reproduction

- [`evaluate_anewdesignbench_peptides.py`](evaluate_anewdesignbench_peptides.py): Zero-leakage, 4-arm Apples-to-Apples live LLM evaluation on [`AnewLabs/AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) thioether macrocyclic peptide tasks (`cp-core-o60885-p3--thioether` & `cp-core-p01584-p1--thioether`), invoking the unmodified official `tests/runtime/scorer.py::measure` blind verifier.
- [`results/anewdesignbench_peptide_ablation.json`](results/anewdesignbench_peptide_ablation.json): Sanitized 4-model (`DeepSeek-V4-Pro`, `GLM-5.4`, `Kimi-K3.1-Pro`, `DeepSeek-V4.1-Flash`) × 4-arm evaluation scorecard.

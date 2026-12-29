---
name: esm2-local-scorer
description: Local GPU protein & peptide language model scoring and active-learning proposal Skill powered by PyTorch + Transformers ESM-2 (zero cloud API cost, runs on local CUDA GPUs or CPU fallback).
risk_tier: sandbox_compute
entrypoint: scripts/score_esm2.py
backend: local_gpu
domain: protein_engineering
verification_tier: verified
---

# Local GPU ESM-2 Scorer & Active-Learning Skill

Runs Meta's open-weight **ESM-2** (`facebook/esm2_t12_35M_UR50D` or `esm2_t33_650M_UR50D`) strictly locally on available CUDA GPUs (`$0` API cost) to:
1. Rank candidate protein/peptide sequences via **masked-marginal log-likelihood ratio (LLR)** (when `mutable_positions` is non-empty on a shared backbone) and **embedding diversity (`embedding_novelty`)** (used for variable-length peptide libraries when `mutable_positions` is empty; `zero_shot_llr` is `0.0` in that case) (`mode: "score"`).
2. Propose next-round closed-loop batches via **WT-centered site-resolved GPU embedding RBF GP-EI** given observed wet-lab history (`mode: "propose"`).

## Input Contract (JSON via stdin or `--input path.json`)

```json
{
  "mode": "score",
  "sequences": ["KWKLFKKIGAVLKVL", "GIGKFLHSAKKF"],
  "backbone": "KWKLFKKIGAVLKVL",
  "mutable_positions": [],
  "top_k": 8
}
```

Or closed-loop active learning:

```json
{
  "mode": "propose",
  "candidate_pool": ["..."],
  "history": [{"candidate_id": "r01_c01", "sequence": "...", "metrics": {"pMIC": 1.2}, "qc_passed": true}],
  "metric": "pMIC",
  "direction": "maximize",
  "batch_size": 8,
  "iteration": 2
}
```

## CLI & `run_skill` Usage

When invoking via `run_skill`, **ALWAYS pass `cli_args: []`** and pass the JSON object in `stdin_json`:
- The model path is auto-resolved from `PEPPILOT_ESM2_MODEL` or local weights cache.
- Device selection defaults to `auto`, automatically selecting the cleanest available CUDA GPU (skipping `Prohibited` and occupied `Exclusive_Process` cards, respecting `CUDA_VISIBLE_DEVICES`, and falling back transparently to `cpu` only if no usable GPU is available).

Standalone CLI example:

```bash
python skills/esm2-local-scorer/scripts/score_esm2.py --device auto --input query.json
```

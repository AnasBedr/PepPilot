#!/usr/bin/env python3
"""Executable Heavy-CLI entrypoint for ESM-2 mutation matrices, contacts, embeddings & developability predictors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))



def main() -> None:
    ap = argparse.ArgumentParser(description="PepPilot ESM-2 & Protein Developability Predictors Skill")
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({
            "skill": "protein-developability-predictors",
            "version": "1.0.0",
            "actions": ["esm2_mutations", "esm2_matrix", "esm2_contacts", "esm2_embeddings", "netsolp", "pptstab", "deeptp", "ephod", "saprot"],
        }))
        return
    from peppilot.protein import (
        deeptp_predict_protein_properties,
        ephod_predict_optimal_ph,
        evaluate_mutation_matrix_with_esm2,
        evaluate_mutations_with_esm2,
        extract_protein_embeddings_with_esm2,
        netsolp_predict_solubility,
        pptstab_predict_tm,
        predict_protein_contacts_with_esm2,
        saprot_predict_function,
    )
    payload = json.loads(Path(args.input).read_text(encoding="utf-8")) if args.input else json.loads(sys.stdin.read() or "{}")
    act = str(payload.get("action", "esm2_mutations")).lower()
    if act == "esm2_mutations":
        out = evaluate_mutations_with_esm2(payload["sequence"], payload["mutations"], model_name=payload.get("model_name", "esm2_t6_8M_UR50D"))
    elif act == "esm2_matrix":
        out = evaluate_mutation_matrix_with_esm2(payload["candidates"], model_name=payload.get("model_name", "esm2_t6_8M_UR50D"))
    elif act == "esm2_contacts":
        out = predict_protein_contacts_with_esm2(payload["sequence"], top_k=int(payload.get("top_k", 20)))
    elif act == "esm2_embeddings":
        out = extract_protein_embeddings_with_esm2(payload["sequence"], model_name=payload.get("model_name", "esm2_t6_8M_UR50D"))
    elif act == "netsolp":
        out = netsolp_predict_solubility(payload.get("sequence_id", "query"), payload["sequence"])
    elif act == "pptstab":
        out = pptstab_predict_tm(payload.get("sequence_id", "query"), payload["sequence"])
    elif act == "deeptp":
        out = deeptp_predict_protein_properties(payload.get("sequence_id", "query"), payload["sequence"])
    elif act == "ephod":
        out = ephod_predict_optimal_ph(payload.get("sequence_id", "query"), payload["sequence"])
    elif act == "saprot":
        out = saprot_predict_function(payload["structure_url"], mode=payload.get("mode", "Thermostability"), sequence=payload.get("sequence", ""))
    else:
        raise ValueError(f"Unsupported action: {act}")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()

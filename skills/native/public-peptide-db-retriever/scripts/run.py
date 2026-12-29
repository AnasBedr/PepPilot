#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from peppilot.datasets.hub import list_public_databases, query_chembl_peptides, query_cycpeptmpdb, query_dbaasp

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({"skill": "public-peptide-db-retriever", "databases_harmonized": 12}))
        return
    payload = json.loads(Path(args.input).read_text()) if args.input else json.loads(sys.stdin.read() or "{}")
    db = str(payload.get("database", "list")).lower()
    if db == "cycpeptmpdb":
        res = query_cycpeptmpdb(
            assay=payload.get("assay", "PAMPA"),
            min_log_pe=payload.get("min_log_pe", -6.0),
            require_n_methyl=bool(payload.get("require_n_methyl", False)),
            motif_query=str(payload.get("query", "")),
            limit=int(payload.get("limit", 8)),
        )
    elif db == "dbaasp":
        res = query_dbaasp(motif_query=str(payload.get("query", "")), limit=int(payload.get("limit", 8)))
    elif db == "chembl":
        res = query_chembl_peptides(str(payload.get("query", "cyclosporin")), limit=int(payload.get("limit", 8)))
    else:
        res = list_public_databases()
    print(json.dumps(res, ensure_ascii=False))

if __name__ == "__main__":
    main()

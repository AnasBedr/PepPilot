"""Verify all hash-pinned atomistic engines in `src/peppilot/engines/` load cleanly with schemas & validators."""
from __future__ import annotations

from pathlib import Path

from peppilot.jobs.catalog import catalog, source_files
from peppilot.jobs.contracts import sha256
from peppilot.jobs.domain import load_tools

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_all_fourteen_atomistic_engines_load_and_validate():
    rows = catalog(REPO_ROOT)
    assert len(rows) == 14
    files = source_files(REPO_ROOT)
    tools, _ = load_tools(REPO_ROOT, {p: sha256(REPO_ROOT / p) for p in files})
    assert len(tools) == 14
    for name, tool in tools.items():
        assert tool.result_kind == "computed_prediction"
        assert tool.author == "PepPilot"
        schema = tool.parameters_schema()
        assert schema["type"] == "object"
        assert schema["properties"]
        if callable(tool.result_validator):
            assert not tool.result_validator({"execution_status": "ok", "scientific_validation_status": "passed"}, {})

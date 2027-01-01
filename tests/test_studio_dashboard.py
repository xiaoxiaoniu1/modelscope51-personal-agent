"""Regression tests for the PA-51 static interactive visual studio bundle."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pa.cli import build_parser

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIO_DIR = REPO_ROOT / "studio"


def test_studio_dashboard_bundle_complete_and_zero_privacy_leak() -> None:
    assert (STUDIO_DIR / "index.html").is_file()
    assert (STUDIO_DIR / "styles.css").is_file()
    assert (STUDIO_DIR / "app.js").is_file()
    data_path = STUDIO_DIR / "data" / "dashboard_data.json"
    assert data_path.is_file()

    raw = data_path.read_text(encoding="utf-8")
    assert not re.search(r"(wxid|caimi|biobank|朵朵|/Users/|/data1/|10\.160\.)", raw, re.I)

    payload = json.loads(raw)
    assert payload["schema_version"] == "pa51_studio_dashboard.v1"
    assert len(payload["scenarios"]) == 6
    assert payload["benchmarks"]["grand_totals"]["total_runs"] == 578

    for sc in payload["scenarios"]:
        assert sc["agent"]["mock_simulated_tokens"] == 0
        assert sc["b0"]["mock_simulated_tokens"] == 0
        for ev in sc["events"]:
            if ev.get("media_url"):
                assert (STUDIO_DIR / ev["media_url"]).is_file(), f"Missing media: {ev['media_url']}"


def test_cli_dashboard_subcommand_parses() -> None:
    args = build_parser().parse_args(["dashboard", "--port", "8765", "--host", "127.0.0.1"])
    assert args.cmd == "dashboard"
    assert args.port == 8765
    assert args.host == "127.0.0.1"

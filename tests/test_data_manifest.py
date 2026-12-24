"""Tests for primary data manifest, read-only --verify, and BIS MAR21 calibration."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from frtbsbm.calibration import (
    COMMODITY_DELTA_RW,
    CSR_NONSEC_DELTA_RW,
    EQUITY_DELTA_RW,
    FX_DELTA_RW_BASE,
    GIRR_DELTA_RW_BASE,
    RRAO_EXOTIC_RW,
    RRAO_OTHER_RW,
    vega_rw,
)
from frtbsbm.portfolio import load_fdic_dealers, load_market_snapshot

ROOT = Path(__file__).resolve().parent.parent
FETCH = ROOT / "scripts" / "fetch_data.py"
MANIFEST = ROOT / "data" / "manifest.json"
RAW_DIR = ROOT / "data" / "raw"


def test_fetch_verify_readonly_and_exact() -> None:
    mtime_before = MANIFEST.stat().st_mtime_ns
    r = subprocess.run([sys.executable, str(FETCH), "--verify"], capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"--verify failed: {r.stderr}"
    assert "VERIFY OK" in r.stdout
    assert MANIFEST.stat().st_mtime_ns == mtime_before


def test_fetch_cli_mutually_exclusive() -> None:
    for bad_args in ([], ["--download", "--verify"], ["--refresh", "--verify"], ["--download", "--refresh"]):
        r = subprocess.run([sys.executable, str(FETCH), *bad_args], capture_output=True, text=True, check=False)
        assert r.returncode != 0


def test_pinned_primary_sources_contents() -> None:
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert m["expected_file_count"] == 21
    assert len(m["files"]) == 21

    mar21_html = (RAW_DIR / "bis_mar21.html").read_text(encoding="utf-8", errors="ignore")
    for p in ("MAR21.4", "MAR21.5", "MAR21.6", "MAR21.41", "MAR21.54", "MAR21.82", "MAR21.95"):
        assert p in mar21_html
    mar23_html = (RAW_DIR / "bis_mar23.html").read_text(encoding="utf-8", errors="ignore")
    assert "23.8" in mar23_html and "1.0%" in mar23_html and "0.1%" in mar23_html

    dealers = load_fdic_dealers(top_n=10)
    assert len(dealers) == 10
    assert dealers[0].trade_m > 100_000.0  # > $100B
    assert all(d.rbct1_m > 0.0 and d.asset_m > 0.0 for d in dealers)

    mkt = load_market_snapshot()
    assert len(mkt.yields_pct) == 8
    assert 0.0 < mkt.yields_pct[10.0] < 20.0
    assert 0.0 < mkt.ig_oas_pct < mkt.hy_oas_pct
    assert mkt.sp500 > 1000.0 and mkt.vix_pct > 5.0 and mkt.wti_usd > 10.0


def test_calibration_constants_match_mar21_tables() -> None:
    assert GIRR_DELTA_RW_BASE[0.25] == 0.017
    assert GIRR_DELTA_RW_BASE[10.0] == 0.011
    assert CSR_NONSEC_DELTA_RW[1] == 0.005
    assert CSR_NONSEC_DELTA_RW[11] == 0.120
    assert CSR_NONSEC_DELTA_RW[17] == 0.015
    assert CSR_NONSEC_DELTA_RW[18] == 0.050
    assert EQUITY_DELTA_RW[12] == 0.15
    assert EQUITY_DELTA_RW[11] == 0.70
    assert COMMODITY_DELTA_RW[2] == 0.35
    assert COMMODITY_DELTA_RW[7] == 0.20
    assert FX_DELTA_RW_BASE == 0.15
    assert abs(vega_rw("EQUITY_LARGE_INDEX") - 0.55 * (2.0**0.5)) < 1e-12
    assert vega_rw("GIRR") == 1.0
    assert RRAO_EXOTIC_RW == 0.01 and RRAO_OTHER_RW == 0.001

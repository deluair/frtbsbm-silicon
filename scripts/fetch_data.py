#!/usr/bin/env python3
"""Fetch and verify primary public Basel MAR21/MAR23, FDIC Call Report, and FRED market data.

CLI modes (mutually exclusive, required):
  --download  Download primary data files if absent and write data/manifest.json
  --refresh   Force re-download of all primary data files and rewrite data/manifest.json
  --verify    Strictly read-only verification against data/manifest.json and exact expected file set
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"

USER_AGENT = "frtbsbm-silicon/1.0 (https://github.com/deluair/frtbsbm-silicon)"

SOURCES: dict[str, dict[str, str]] = {
    "bis_mar21.html": {
        "url": "https://www.bis.org/committees/bcbs/basel-framework/standard/mar/21/inforce/2023-01-01/published/2026-03-23",
        "source": "BCBS Basel Framework MAR21 (Sensitivities-Based Method)",
        "category": "regulatory_standard",
    },
    "bis_mar23.html": {
        "url": "https://www.bis.org/committees/bcbs/basel-framework/standard/mar/23/inforce/2023-01-01/published/2020-03-27",
        "source": "BCBS Basel Framework MAR23 (Residual Risk Add-On)",
        "category": "regulatory_standard",
    },
    "fdic_dealers_q3_2026.json": {
        "url": (
            "https://api.fdic.gov/banks/financials?"
            "filters=ACTIVE:1%20AND%20INSFDIC:1%20AND%20REPDTE:20260930%20AND%20TRADE:%5B1000000%20TO%20*%5D&"
            "fields=CERT,NAME,REPDTE,ASSET,LIAB,EQTOT,RBCT1J,RBCRWAJ,RBC1AAJ,"
            "TRADE,TRADEL,TRFOR,OBSDIR,SC,SCUST,SCAGE,SCMUNI,SCMTGBK&"
            "sort_by=TRADE&sort_order=DESC&limit=25"
        ),
        "source": "FDIC BankFind Financials API (Call Report Q3 2026, ACTIVE:1 AND INSFDIC:1)",
        "category": "bank_call_report",
    },
    "fred_dgs3mo.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO",
        "source": "FRED H.15 3-Month Treasury Constant Maturity Rate",
        "category": "rates_girr",
    },
    "fred_dgs6mo.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS6MO",
        "source": "FRED H.15 6-Month Treasury Constant Maturity Rate",
        "category": "rates_girr",
    },
    "fred_dgs1.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS1",
        "source": "FRED H.15 1-Year Treasury Constant Maturity Rate",
        "category": "rates_girr",
    },
    "fred_dgs2.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2",
        "source": "FRED H.15 2-Year Treasury Constant Maturity Rate",
        "category": "rates_girr",
    },
    "fred_dgs3.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3",
        "source": "FRED H.15 3-Year Treasury Constant Maturity Rate",
        "category": "rates_girr",
    },
    "fred_dgs5.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS5",
        "source": "FRED H.15 5-Year Treasury Constant Maturity Rate",
        "category": "rates_girr",
    },
    "fred_dgs7.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS7",
        "source": "FRED H.15 7-Year Treasury Constant Maturity Rate",
        "category": "rates_girr",
    },
    "fred_dgs10.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10",
        "source": "FRED H.15 10-Year Treasury Constant Maturity Rate",
        "category": "rates_girr",
    },
    "fred_dgs20.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS20",
        "source": "FRED H.15 20-Year Treasury Constant Maturity Rate",
        "category": "rates_girr",
    },
    "fred_dgs30.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS30",
        "source": "FRED H.15 30-Year Treasury Constant Maturity Rate",
        "category": "rates_girr",
    },
    "fred_bamlc0a0cm.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAMLC0A0CM",
        "source": "FRED ICE BofA US Corporate Index Option-Adjusted Spread (IG)",
        "category": "credit_csr",
    },
    "fred_bamlh0a0hym2.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAMLH0A0HYM2",
        "source": "FRED ICE BofA US High Yield Index Option-Adjusted Spread (HY)",
        "category": "credit_csr",
    },
    "fred_dexuseu.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXUSEU",
        "source": "FRED H.10 U.S. Dollars to One Euro Spot Exchange Rate",
        "category": "fx",
    },
    "fred_dexjpus.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXJPUS",
        "source": "FRED H.10 Japanese Yen to One U.S. Dollar Spot Exchange Rate",
        "category": "fx",
    },
    "fred_dexusuk.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXUSUK",
        "source": "FRED H.10 U.S. Dollars to One U.K. Pound Spot Exchange Rate",
        "category": "fx",
    },
    "fred_sp500.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500",
        "source": "FRED S&P 500 Equity Index",
        "category": "equity",
    },
    "fred_vixcls.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS",
        "source": "FRED CBOE Volatility Index (VIX)",
        "category": "volatility",
    },
    "fred_dcoilwtico.csv": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILWTICO",
        "source": "FRED Crude Oil Prices: West Texas Intermediate (WTI) Cushing",
        "category": "commodity",
    },
}

EXPECTED_FILES: frozenset[str] = frozenset(SOURCES.keys())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            size += len(chunk)
            h.update(chunk)
    return size, h.hexdigest()


def fetch_one(
    name: str,
    meta: dict[str, str],
    force: bool,
    pinned_files: dict[str, dict[str, object]] | None = None,
) -> tuple[str, int, str, bool]:
    dst = RAW_DIR / name
    if dst.exists() and not force:
        size, digest = sha256_file(dst)
        if pinned_files is not None:
            pin = pinned_files.get(name)
            if pin is None or size != pin.get("bytes") or digest != pin.get("sha256"):
                raise RuntimeError(
                    f"Integrity mismatch for existing local file {name} vs pinned data/manifest.json "
                    f"(got {size} B {digest[:16]}...). Refusing to bless tampered file; "
                    f"run --refresh explicitly to re-download from official primary URLs."
                )
        return name, size, digest, False

    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(meta["url"], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} for {name}")
                payload = resp.read()
            if len(payload) < 100:
                raise RuntimeError(f"Suspiciously small payload ({len(payload)} B) for {name}")
            # Sanity-check payload shape before pinning
            if name.endswith(".json"):
                parsed = json.loads(payload.decode("utf-8"))
                if not parsed.get("data"):
                    raise RuntimeError(f"Empty FDIC data payload for {name}")
            elif name.endswith(".html"):
                if b"MAR21" not in payload and b"MAR23" not in payload:
                    raise RuntimeError(f"Missing MAR chapter markers in {name}")
            elif name.endswith(".csv") and b"," not in payload.splitlines()[0]:
                raise RuntimeError(f"Malformed CSV header in {name}")
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            tmp.write_bytes(payload)
            tmp.replace(dst)
            return name, len(payload), sha256_bytes(payload), True
        except (OSError, urllib.error.URLError, ValueError, RuntimeError) as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {name}: {last_err}")


def do_download(force: bool) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # Reject stray extra files in data/raw before writing manifest
    existing = {p.name for p in RAW_DIR.iterdir() if not p.name.endswith(".tmp")}
    extras = existing - EXPECTED_FILES
    if extras:
        print(f"ERROR: unexpected extra files in data/raw/: {sorted(extras)}", file=sys.stderr)
        return 2

    pinned_files: dict[str, dict[str, object]] | None = None
    if MANIFEST_PATH.is_file() and not force:
        try:
            existing_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(existing_manifest.get("files"), dict):
                pinned_files = existing_manifest["files"]
        except (OSError, ValueError) as exc:
            print(f"ERROR: existing data/manifest.json is unreadable: {exc}", file=sys.stderr)
            return 3

    records: dict[str, dict[str, object]] = {}
    any_downloaded = False
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = {
                pool.submit(fetch_one, name, meta, force, pinned_files): name
                for name, meta in SOURCES.items()
            }
            for fut in concurrent.futures.as_completed(futs):
                name, size, digest, downloaded = fut.result()
                any_downloaded = any_downloaded or downloaded
                meta = SOURCES[name]
                records[name] = {
                    "path": f"data/raw/{name}",
                    "bytes": size,
                    "sha256": digest,
                    "url": meta["url"],
                    "source": meta["source"],
                    "category": meta["category"],
                }
                tag = "DL" if downloaded else "OK"
                print(f"  [{tag}] {name:<28s} {size:>10,d} B  {digest[:16]}...")
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3

    if not force and pinned_files is not None and not any_downloaded and frozenset(pinned_files.keys()) == EXPECTED_FILES:
        print(f"All {len(records)} pinned primary files already verified; manifest unchanged.")
        return 0

    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expected_file_count": len(EXPECTED_FILES),
        "files": {k: records[k] for k in sorted(records)},
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH.relative_to(ROOT)} ({len(records)} pinned primary files).")
    return 0


def do_verify() -> int:
    """Strictly read-only, fail-closed verification on exact expected file set."""
    if not MANIFEST_PATH.is_file():
        print("FAIL: data/manifest.json missing", file=sys.stderr)
        return 1
    if not RAW_DIR.is_dir():
        print("FAIL: data/raw directory missing", file=sys.stderr)
        return 1

    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"FAIL: cannot parse data/manifest.json: {exc}", file=sys.stderr)
        return 1

    files_meta = manifest.get("files")
    if not isinstance(files_meta, dict):
        print("FAIL: manifest.files missing or malformed", file=sys.stderr)
        return 1

    manifest_keys = frozenset(files_meta.keys())
    if manifest_keys != EXPECTED_FILES:
        missing = sorted(EXPECTED_FILES - manifest_keys)
        extra = sorted(manifest_keys - EXPECTED_FILES)
        print(f"FAIL: manifest key set mismatch (missing={missing}, extra={extra})", file=sys.stderr)
        return 2

    disk_entries = list(RAW_DIR.iterdir())
    non_regular = [p.name for p in disk_entries if not p.is_file() or p.is_symlink()]
    if non_regular:
        print(f"FAIL: non-regular or symlink entries in data/raw/: {sorted(non_regular)}", file=sys.stderr)
        return 3

    disk_names = frozenset(p.name for p in disk_entries)
    if disk_names != EXPECTED_FILES:
        missing = sorted(EXPECTED_FILES - disk_names)
        extra = sorted(disk_names - EXPECTED_FILES)
        print(f"FAIL: data/raw/ exact file set mismatch (missing={missing}, extra={extra})", file=sys.stderr)
        return 4

    for name in sorted(EXPECTED_FILES):
        entry = files_meta[name]
        expected_path = f"data/raw/{name}"
        if entry.get("path") != expected_path:
            print(f"FAIL: unexpected path field for {name}: {entry.get('path')}", file=sys.stderr)
            return 5
        size, digest = sha256_file(RAW_DIR / name)
        if size != entry.get("bytes") or digest != entry.get("sha256"):
            print(
                f"FAIL: integrity mismatch for {name}: "
                f"got ({size} B, {digest}), expected ({entry.get('bytes')} B, {entry.get('sha256')})",
                file=sys.stderr,
            )
            return 6

    print(f"VERIFY OK: all {len(EXPECTED_FILES)} primary files match manifest SHA-256 and exact set.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch or verify primary BIS MAR21/23, FDIC, and FRED data."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true", help="Download missing primary files and write manifest")
    group.add_argument("--refresh", action="store_true", help="Re-download all primary files and rewrite manifest")
    group.add_argument("--verify", action="store_true", help="Read-only fail-closed integrity verification")
    args = parser.parse_args(argv)

    if args.verify:
        return do_verify()
    return do_download(force=args.refresh)


if __name__ == "__main__":
    raise SystemExit(main())

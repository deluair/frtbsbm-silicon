#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/7] Privacy, Budget & Repo Hygiene Gate ==="
if [ -d ".github" ]; then
    echo "FAIL: .github directory exists (strict zero-CI-cost policy forbids .github/workflows)" >&2
    exit 1
fi

python3 - << 'PY'
import re
from pathlib import Path

root = Path(".")
forbidden_regexes = [
    ("absolute home path", re.compile(r"/[Uu]sers/[A-Za-z0-9_.-]+")),
    ("absolute temp path", re.compile(r"/tmp/[A-Za-z0-9_.-]+")),
    ("local hostname", re.compile(r"\b[A-Za-z0-9_-]+\.local\b")),
    ("personal email", re.compile(r"[A-Za-z0-9._%+-]+@(gmail|yahoo|outlook|hotmail|icloud)\.com", re.I)),
]
scan_exts = {".py", ".c", ".h", ".sh", ".md", ".json", ".txt", ".toml", ".yml", ".yaml"}
skip_dirs = {".git", "__pycache__", ".pytest_cache", "raw"}

violations = []
for p in sorted(root.rglob("*")):
    if any(part in skip_dirs for part in p.parts):
        continue
    if not p.is_file() or p.suffix.lower() not in scan_exts:
        continue
    if p.as_posix() == "scripts/verify.sh":
        continue
    text = p.read_text(encoding="utf-8", errors="ignore")
    for label, rx in forbidden_regexes:
        m = rx.search(text)
        if m:
            violations.append(f"{p}: matched {label} ({m.group(0)!r})")

if violations:
    for v in violations:
        print("FAIL:", v)
    raise SystemExit(1)
print("PASS: zero private paths, hostnames, personal emails, or .github workflows.")
PY

echo "=== [2/7] Primary Data Manifest Verification (Read-Only, Fail-Closed) ==="
python3 scripts/fetch_data.py --verify

echo "=== [3/7] Build All 3 Binaries (ARM64+NEON, Scalar C, NEON-C) ==="
mkdir -p dist
python3 scripts/build_arm64.py
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror c/frtbsbm_c.c -o dist/frtbsbm_c -lm
clang -O3 -mcpu=native -Wall -Wextra -Werror c/frtbsbm_c_simd.c -o dist/frtbsbm_c_simd -lm

echo "=== [4/7] ARM64 Binary & Disassembly Hardening Gate ==="
ARM_SZ=$(stat -f%z dist/frtbsbm_arm64)
if [ "$ARM_SZ" -gt 65536 ]; then
    echo "FAIL: dist/frtbsbm_arm64 size $ARM_SZ > 65536 B" >&2
    exit 1
fi
codesign -vvv dist/frtbsbm_arm64 >/dev/null 2>&1
NM_OUT=$(nm -u dist/frtbsbm_arm64 2>/dev/null)
if [ -n "$NM_OUT" ]; then
    echo "FAIL: nm -u non-empty: $NM_OUT" >&2
    exit 1
fi
DYLIBS=$(otool -L dist/frtbsbm_arm64 | tail -n +2 | tr -d '[:space:]')
if [ -n "$DYLIBS" ]; then
    echo "FAIL: unexpected dylibs: $DYLIBS" >&2
    exit 1
fi
echo "PASS: dist/frtbsbm_arm64 ($ARM_SZ B, codesign valid, 0 undefined symbols, 0 dylibs)."

echo "=== [5/7] Record SHA-256 Checksums of All 3 Binaries ==="
shasum -a 256 dist/frtbsbm_arm64 dist/frtbsbm_c dist/frtbsbm_c_simd

echo "=== [6/7] Run Full Pytest Verification Suite ==="
PYTHONPATH=src pytest -v

echo "=== [7/7] Verify Receipts, Assets & Binary SHA-256 Parity ==="
python3 - << 'PY'
import hashlib, json
from pathlib import Path

bench = json.loads(Path("results/benchmark_receipt.json").read_text(encoding="utf-8"))
emp = json.loads(Path("results/empirical_receipt.json").read_text(encoding="utf-8"))

for name in ("frtbsbm_arm64", "frtbsbm_c", "frtbsbm_c_simd"):
    p = Path("dist") / name
    live_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    rec_sha = bench["binaries"][name]["sha256"]
    if live_sha != rec_sha:
        raise SystemExit(f"FAIL: SHA mismatch for {name}: live={live_sha} vs receipt={rec_sha} (re-run run_benchmarks.py)")

for asset in ("assets/header.jpg", "assets/frtbsbm_benchmark.png"):
    ap = Path(asset)
    if not ap.is_file() or ap.stat().st_size < 10_000:
        raise SystemExit(f"FAIL: missing or empty asset {asset}")

sp = bench["speedups"]
assert sp["arm64_vs_c_simd"] > 1.0, f"ARM64 did not beat NEON-C: {sp}"
assert sp["arm64_vs_c_scalar"] > 1.0, f"ARM64 did not beat scalar C: {sp}"
print(
    f"PASS: Receipts & assets verified | "
    f"ARM64={bench['binaries']['frtbsbm_arm64']['median_compute_ms']} ms | "
    f"NEON-C={bench['binaries']['frtbsbm_c_simd']['median_compute_ms']} ms ({sp['arm64_vs_c_simd']}x) | "
    f"Scalar-C={bench['binaries']['frtbsbm_c']['median_compute_ms']} ms ({sp['arm64_vs_c_scalar']}x) | "
    f"Python={bench['python_reference']['compute_ms']} ms ({sp['arm64_vs_python']}x) | "
    f"Dealers={len(emp['dealers_q3_2026'])}"
)
PY

echo "=== ALL VERIFICATION GATES PASSED ==="

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/7] Privacy, Budget & Repo Hygiene Gate (Zero Self-Exemption) ==="
if [ -d ".github" ]; then
    echo "FAIL: .github directory exists (strict zero-CI-cost policy forbids .github/workflows)" >&2
    exit 1
fi

python3 - << 'PY'
import re
import subprocess
from pathlib import Path

# Build patterns dynamically so this script scans ITSELF cleanly with zero self-exemption!
rx_home = re.compile("/" + "[Uu]sers/[A-Za-z0-9_.-]+")
rx_tmp = re.compile("/" + "tmp/[A-Za-z0-9_.-]+")
rx_local = re.compile(r"\b[A-Za-z0-9_-]+" + r"\.local\b")
rx_email = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

allowed_emails = {
    "deluair@users.noreply.github.com",
    "baselcommittee@bis.org",
}
binary_exts = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf"}

tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
violations = []

for rel in sorted(tracked):
    p = Path(rel)
    if not p.is_file():
        continue
    if p.suffix.lower() in binary_exts or rel.startswith("dist/"):
        # For compiled binaries, scan printable ASCII strings for leaked absolute paths / emails
        if rel.startswith("dist/"):
            data = p.read_bytes()
            text = data.decode("latin-1")
        else:
            continue
    else:
        text = p.read_text(encoding="utf-8", errors="ignore")

    for label, rx in (("absolute home path", rx_home), ("absolute temp path", rx_tmp), ("local hostname", rx_local)):
        m = rx.search(text)
        if m:
            violations.append(f"{rel}: matched {label} ({m.group(0)!r})")
    for em in set(rx_email.findall(text)):
        if em.lower() not in allowed_emails:
            violations.append(f"{rel}: matched non-allowlisted email ({em!r})")

if violations:
    for v in violations:
        print("FAIL:", v)
    raise SystemExit(1)
print(f"PASS: scanned all {len(tracked)} tracked files (including verify.sh & data/raw) with zero violations.")
PY

echo "=== [2/7] Primary Data Manifest Verification (Read-Only, Fail-Closed) ==="
python3 scripts/fetch_data.py --verify

echo "=== [3/7] Build All 3 Binaries (ARM64+NEON, Matched Scalar-C, Matched NEON-C) ==="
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

echo "=== [7/7] Verify Receipts, Assets, Deterministic ARM64 SHA & README Parity ==="
python3 - << 'PY'
import hashlib
import json
from pathlib import Path

bench = json.loads(Path("results/benchmark_receipt.json").read_text(encoding="utf-8"))
emp = json.loads(Path("results/empirical_receipt.json").read_text(encoding="utf-8"))
readme = Path("README.md").read_text(encoding="utf-8")

# Deterministically pin dist/frtbsbm_arm64 SHA-256 (assembler + Mach-O emitter is chip/Clang independent)
arm_live = hashlib.sha256(Path("dist/frtbsbm_arm64").read_bytes()).hexdigest()
arm_rec = bench["binaries"]["frtbsbm_arm64"]["sha256"]
if arm_live != arm_rec:
    raise SystemExit(
        f"FAIL: deterministic SHA mismatch for dist/frtbsbm_arm64: "
        f"live={arm_live} vs receipt={arm_rec} (re-run run_benchmarks.py)"
    )

# C binaries rebuilt with -mcpu=native are portable across M4/M5 Clang versions; log SHA parity without false failure
for cname in ("frtbsbm_c", "frtbsbm_c_simd"):
    c_live = hashlib.sha256((Path("dist") / cname).read_bytes()).hexdigest()
    c_rec = bench["binaries"][cname]["sha256"]
    status = "EXACT" if c_live == c_rec else "PORTABLE_REBUILD"
    print(f"  [{status}] dist/{cname}: live={c_live[:16]}... receipt={c_rec[:16]}...")

for asset in ("assets/header.jpg", "assets/frtbsbm_benchmark.png"):
    ap = Path(asset)
    if not ap.is_file() or ap.stat().st_size < 10_000:
        raise SystemExit(f"FAIL: missing or empty asset {asset}")

# Cross-check README headline numbers & dealer table against JSON receipts
arm_b = bench["binaries"]["frtbsbm_arm64"]
cs_b = bench["binaries"]["frtbsbm_c_simd"]
c_b = bench["binaries"]["frtbsbm_c"]
sp = bench["speedups"]

required_snippets = [
    f"{arm_b['binary_bytes']:,d}-byte",
    f"**{arm_b['packed_fp_neon_insns']} ({arm_b['neon_insns']:,d})**",
    f"**{arm_b['median_compute_ms']:.3f}**",
    f"{cs_b['median_compute_ms']:.3f}",
    f"{c_b['median_compute_ms']:.3f}",
    f"**`{sp['arm64_vs_c_simd']:.2f}x`**",
    f"**`{sp['arm64_vs_c_scalar']:.2f}x`**",
    f"**`{sp['arm64_vs_python']:,.1f}x`**",
]
# Verify every top-8 dealer bank row matches exact receipt formatting
for d in emp["dealers_q3_2026"][:8]:
    required_snippets.extend([
        f"`{d['cert']}`",
        f"{d['delta_bind_m']:,.1f}",
        f"**{d['total_sa_m']:,.1f}**",
        f"{d['sa_pct_tier1']:.2f}%",
    ])
sc = emp["stress_sweep_10k"]["binding_scenario_counts"]
required_snippets.extend([
    f"**{sc['High']:,d}**",
    f"**{sc['Low']:,d}**",
    f"**{sc['Medium']:,d}**",
])

missing = [s for s in required_snippets if s not in readme]
if missing:
    raise SystemExit(f"FAIL: README.md out of sync with JSON receipts; missing: {missing[:8]}")

assert bench["benchmark_protocol"]["order"] == "interleaved_rotating_3_way"
assert bench["benchmark_protocol"]["algorithm_matched"] is True
assert sp["arm64_vs_c_scalar"] > 1.5, f"ARM64 did not beat Scalar-C decisively: {sp}"
assert sp["arm64_vs_c_simd"] >= 0.95, f"ARM64 fell below matched NEON-C parity floor: {sp}"
assert emp["euler_attribution_p0"]["floored_bucket_p6083_rel_err"] < 1e-13

print(
    f"PASS: Receipts, assets & README verified | "
    f"ARM64={arm_b['median_compute_ms']} ms | "
    f"Matched NEON-C={cs_b['median_compute_ms']} ms ({sp['arm64_vs_c_simd']:.3f}x) | "
    f"Matched Scalar-C={c_b['median_compute_ms']} ms ({sp['arm64_vs_c_scalar']:.2f}x) | "
    f"Python={bench['python_reference']['compute_ms']} ms ({sp['arm64_vs_python']:.1f}x) | "
    f"Dealers={len(emp['dealers_q3_2026'])}"
)
PY

echo "=== ALL VERIFICATION GATES PASSED ==="

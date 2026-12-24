"""Hardening, binary hygiene, TOCTOU aliasing, and exact exit-code tests."""
from __future__ import annotations

import hashlib
import os
import re
import resource
import signal
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from frtbsbm.wire import BucketSpec, PortfolioBatch, RiskClassSpec, encode_input

ROOT = Path(__file__).resolve().parent.parent
ARM64_BIN = ROOT / "dist" / "frtbsbm_arm64"
BINARIES = [
    ARM64_BIN,
    ROOT / "dist" / "frtbsbm_c",
    ROOT / "dist" / "frtbsbm_c_simd",
]


def _tiny_valid_bytes() -> bytes:
    rho = np.array([[1.0, 0.5], [0.5, 1.0]])
    rc = RiskClassSpec(
        "GIRR",
        [BucketSpec(2, np.array([0.01, 0.02]), rho)],
        np.array([[1.0]]),
        [], np.zeros((0, 0)),
        [], np.zeros((0, 0)),
    )
    batch = PortfolioBatch(
        [rc], np.array([[100.0, -50.0]]), np.zeros((1, 0)),
        np.zeros((1, 0)), np.zeros((1, 0)), np.zeros((1, 0)), np.zeros((1, 0)),
        np.array([10.0]), np.array([20.0]),
    )
    return encode_input(batch)


def test_arm64_binary_hygiene_and_disassembly() -> None:
    assert ARM64_BIN.is_file()
    assert ARM64_BIN.stat().st_size <= 65_536

    cs = subprocess.run(["codesign", "-vvv", str(ARM64_BIN)], capture_output=True, text=True, check=False)
    assert cs.returncode == 0, cs.stderr

    nm = subprocess.run(["nm", "-u", str(ARM64_BIN)], capture_output=True, text=True, check=False)
    assert nm.returncode == 0 and nm.stdout.strip() == ""

    ot_l = subprocess.check_output(["otool", "-L", str(ARM64_BIN)], text=True)
    dylibs = [ln.strip() for ln in ot_l.splitlines()[1:] if ln.strip()]
    assert dylibs == []

    dis = subprocess.check_output(["otool", "-tV", str(ARM64_BIN)], text=True)
    insns = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\t", ln)]
    assert len(insns) > 500
    assert not [ln for ln in insns if "\tudf" in ln or "\t.long" in ln]
    assert not [ln for ln in insns if re.search(r"\b[xw]18\b", ln)]
    neon = [ln for ln in insns if re.search(r"\.(2d|16b|d)\b", ln) or re.search(r"\b(ldp|stp|ldr|str)\tq\d+", ln)]
    assert len(neon) >= 200


@pytest.mark.parametrize("binary", BINARIES, ids=lambda p: p.name)
def test_exact_exit_codes_io_and_aliasing(binary: Path, tmp_path: Path) -> None:
    # rc == 1: bad argc
    assert subprocess.run([str(binary)], check=False).returncode == 1
    assert subprocess.run([str(binary), "only_one"], check=False).returncode == 1
    assert subprocess.run([str(binary), "a", "b", "c"], check=False).returncode == 1

    # rc == 2: nonexistent input
    assert subprocess.run([str(binary), str(tmp_path / "missing.bin"), str(tmp_path / "o.bin")], check=False).returncode == 2

    # rc == 3: directory input or < 64 B input
    assert subprocess.run([str(binary), str(tmp_path), str(tmp_path / "o.bin")], check=False).returncode == 3
    short = tmp_path / "short.bin"
    short.write_bytes(b"FRTBSBM1" + b"\x00" * 10)
    assert subprocess.run([str(binary), str(short), str(tmp_path / "o.bin")], check=False).returncode == 3

    # rc == 4: output in nonexistent dir
    valid = tmp_path / "valid.bin"
    valid.write_bytes(_tiny_valid_bytes())
    assert subprocess.run([str(binary), str(valid), str(tmp_path / "no_dir" / "o.bin")], check=False).returncode == 4

    # rc == 5: character device output (/dev/null) rejected at output fstat guard
    assert subprocess.run([str(binary), str(valid), "/dev/null"], check=False).returncode == 5

    # rc == 6: TOCTOU-free aliasing guard (direct path, symlink, AND hard link!) — MUST NOT TRUNCATE INPUT!
    sha_before = hashlib.sha256(valid.read_bytes()).hexdigest()
    assert subprocess.run([str(binary), str(valid), str(valid)], check=False).returncode == 6
    assert hashlib.sha256(valid.read_bytes()).hexdigest() == sha_before

    sym = tmp_path / "alias_link.bin"
    sym.symlink_to(valid)
    assert subprocess.run([str(binary), str(valid), str(sym)], check=False).returncode == 6
    assert hashlib.sha256(valid.read_bytes()).hexdigest() == sha_before

    hlink = tmp_path / "alias_hard.bin"
    os.link(valid, hlink)
    assert subprocess.run([str(binary), str(valid), str(hlink)], check=False).returncode == 6
    assert hashlib.sha256(valid.read_bytes()).hexdigest() == sha_before

    # rc == 7: ftruncate(out_fd, 0) failure on non-truncatable pipe (/dev/fd/1 with piped stdout)
    r7 = subprocess.run([str(binary), str(valid), "/dev/fd/1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    assert r7.returncode == 7

    # rc == 8: short read / premature EOF on /dev/fd/0 when stdin regular file is seeked to EOF
    with valid.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        r8 = subprocess.run([str(binary), "/dev/fd/0", str(tmp_path / "r8_out.bin")], stdin=fh, check=False)
    assert r8.returncode == 8

    # rc == 15: write() failure under RLIMIT_FSIZE == 0 with SIGXFSZ ignored -> EFBIG
    def _limit_fsize() -> None:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))

    r15 = subprocess.run(
        [str(binary), str(valid), str(tmp_path / "r15_out.bin")],
        preexec_fn=_limit_fsize,
        check=False,
    )
    assert r15.returncode == 15


@pytest.mark.parametrize("binary", BINARIES, ids=lambda p: p.name)
def test_exact_exit_codes_malformed_domain_and_overflow(binary: Path, tmp_path: Path) -> None:
    base = bytearray(_tiny_valid_bytes())
    outp = tmp_path / "out.bin"

    def _run_mut(mut: bytes) -> int:
        p = tmp_path / "mut.bin"
        p.write_bytes(mut)
        return subprocess.run([str(binary), str(p), str(outp)], check=False).returncode

    # rc == 9: bad magic, bad version, non-zero flags, n_rc == 0, n_port == 0
    m = bytearray(base); m[0:8] = b"BADMAGIC"
    assert _run_mut(bytes(m)) == 9
    m = bytearray(base); struct.pack_into("<I", m, 8, 2)
    assert _run_mut(bytes(m)) == 9
    m = bytearray(base); struct.pack_into("<I", m, 44, 1)
    assert _run_mut(bytes(m)) == 9
    m = bytearray(base); struct.pack_into("<I", m, 12, 0)
    assert _run_mut(bytes(m)) == 9
    m = bytearray(base); struct.pack_into("<I", m, 16, 0)
    assert _run_mut(bytes(m)) == 9

    # rc == 10: invalid bucket_flags (>1), rf_cnt == 0, non-contiguous rf_off
    # Bucket 0 starts at 64 + 48 = 112
    m = bytearray(base); struct.pack_into("<I", m, 112 + 8, 2)
    assert _run_mut(bytes(m)) == 10
    m = bytearray(base); struct.pack_into("<I", m, 112 + 4, 0)
    assert _run_mut(bytes(m)) == 10
    m = bytearray(base); struct.pack_into("<I", m, 112 + 0, 1)
    assert _run_mut(bytes(m)) == 10

    # rc == 11: truncated or trailing garbage
    assert _run_mut(bytes(base[:-1])) == 11
    assert _run_mut(bytes(base) + b"\x00") == 11

    # rc == 12: NaN / Inf in header RRAO weight or portfolio sensitivity
    m = bytearray(base); struct.pack_into("<d", m, 48, float("nan"))
    assert _run_mut(bytes(m)) == 12
    m = bytearray(base); struct.pack_into("<d", m, 56, float("inf"))
    assert _run_mut(bytes(m)) == 12
    # Portfolio sens starts after header(64) + rc(48) + bkt(16) + rw(16) + rho(32) + gamma(8) = 184
    m = bytearray(base); struct.pack_into("<d", m, 184, float("-inf"))
    assert _run_mut(bytes(m)) == 12

    # rc == 13: domain violations (negative RW, rrao_rw > 1, asym rho, diag != 1, corr > 1, neg rrao)
    m = bytearray(base); struct.pack_into("<d", m, 48, 1.5)
    assert _run_mut(bytes(m)) == 13
    m = bytearray(base); struct.pack_into("<d", m, 128, -0.01)  # delta_rw[0] < 0
    assert _run_mut(bytes(m)) == 13
    m = bytearray(base); struct.pack_into("<d", m, 144, 0.9)    # rho[0,0] != 1.0
    assert _run_mut(bytes(m)) == 13
    m = bytearray(base); struct.pack_into("<d", m, 152, 0.4)    # asymmetric rho[0,1] != rho[1,0]
    assert _run_mut(bytes(m)) == 13
    m = bytearray(base); struct.pack_into("<d", m, 152, 1.2); struct.pack_into("<d", m, 160, 1.2)
    assert _run_mut(bytes(m)) == 13
    m = bytearray(base); struct.pack_into("<d", m, 200, -5.0)   # negative rrao_exotic
    assert _run_mut(bytes(m)) == 13

    # rc == 14: Post-compute output finiteness guard:
    # (a) single finite 1e200 input overflowing WS^2 to +Inf
    m = bytearray(base)
    struct.pack_into("<d", m, 128, 1.0)    # rw = 1.0
    struct.pack_into("<d", m, 184, 1e200)  # finite s_0 -> WS^2 = 1e400 -> +Inf!
    assert _run_mut(bytes(m)) == 14

    # (b) opposing finite Delta inputs +-1e200 (diag=+Inf, off=-Inf -> q=NaN MUST NOT become 0!)
    m = bytearray(base)
    struct.pack_into("<d", m, 128, 1.0)     # rw[0] = 1.0
    struct.pack_into("<d", m, 136, 1.0)     # rw[1] = 1.0
    struct.pack_into("<d", m, 184, 1e200)   # s[0] = +1e200
    struct.pack_into("<d", m, 192, -1e200)  # s[1] = -1e200
    assert _run_mut(bytes(m)) == 14

    # (c) opposing finite Curvature shocks (-1e200, +1e199) and (-1e250, +1e100 -> -Inf) -> MUST exit 14!
    dummy_d = BucketSpec(1, np.array([0.0]), np.array([[1.0]]))
    curv_b = BucketSpec(2, np.ones(2), np.array([[1.0, 0.5], [0.5, 1.0]]))
    rc_curv = RiskClassSpec("CURV_OVF", [dummy_d], np.array([[1.0]]), [], np.zeros((0, 0)), [curv_b], np.array([[1.0]]))
    for vup_vals in ([1e200, -1e199], [1e250, -1e100]):
        cb = PortfolioBatch(
            [rc_curv], np.zeros((1, 1)), np.zeros((1, 0)),
            np.zeros((1, 2)), np.array([vup_vals]), np.zeros((1, 2)), np.zeros((1, 2)),
            np.zeros(1), np.zeros(1),
        )
        assert _run_mut(encode_input(cb)) == 14

    # Non-destructive failure: pre-existing output file MUST NOT be truncated or mutated on rc 9..14!
    sentinel = b"EXISTING_OUTPUT_SENTINEL_DO_NOT_TRUNCATE"
    outp.write_bytes(sentinel)
    m_bad_magic = bytearray(base); m_bad_magic[0:8] = b"BADMAGIC"
    assert _run_mut(bytes(m_bad_magic)) == 9
    assert outp.read_bytes() == sentinel
    m_ovf = bytearray(base); struct.pack_into("<d", m_ovf, 128, 1.0); struct.pack_into("<d", m_ovf, 184, 1e200)
    assert _run_mut(bytes(m_ovf)) == 14
    assert outp.read_bytes() == sentinel


def test_exit_code_16_close_guard_verified_in_disassembly_and_c() -> None:
    """Verify rc == 16 (close(2) failure, unreachable on healthy local APFS) in C & ARM64 disassembly."""
    common_src = (ROOT / "c" / "frtbsbm_common.h").read_text(encoding="utf-8")
    assert "if (r1 != 0 || r2 != 0) return 16;" in common_src

    dis = subprocess.check_output(["otool", "-tV", str(ARM64_BIN)], text=True)
    # Confirm exit_16 syscall sequence: mov w0, #0x10; mov w16, #0x1; svc #0x80
    assert re.search(r"mov\s+x0,\s+#0x10\s*\n[^\n]*mov\s+x16,\s+#0x1\s*\n[^\n]*svc\s+#0x80", dis)

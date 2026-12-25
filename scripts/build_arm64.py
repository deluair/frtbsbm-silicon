#!/usr/bin/env python3
"""Raw Apple Silicon ARM64+NEON Mach-O emitter for FRTB MAR21 SBM + MAR23 RRAO.

Emits a standalone ad-hoc codesigned ARM64 Mach-O binary (`dist/frtbsbm_arm64`,
<= 65,536 bytes, ZERO libc/libm imports, direct Darwin syscalls via `svc #0x80`).

Architecture highlights:
- Pre-packs static regulatory correlation matrices into contiguous L1/L2-hot
  3-scenario upper-triangle `(r_L, r_M, r_H)` streams + pre-scaled row-major
  matrices once at the start of the timed compute sweep.
- Pure FP/NEON 128-bit `ldr q` + `zip1.2d`/`zip2.2d` 4-portfolio AoSoA loading
  (zero cross-domain GPR->SIMD `ins_d_x` stalls in hot loops).
- Processes 4 portfolios simultaneously in NEON `.2d` registers with 6 live
  FP64 accumulators (`v16..v21`), loading each correlation triple once per
  `(i, j)` pair across 4 portfolios x 3 scenarios (12 portfolio-scenario terms
  per inner iteration, zero horizontal reductions, zero triangle parity tails).
- Fused 4-portfolio x 3-scenario NEON `.2d` inter-bucket aggregation with
  compact L1-resident bucket summaries and fast-path normal check; automatic
  exact MAR21.4(5)(b) negative-radical alternative specification fallback.
- Branchless 4-instruction NEON `fcmlt.2d` + `and.16b` + `bic.16b` for the
  MAR21.5 curvature psi(x, y) sign indicator and exact MAR21.5(3)(a)(iii)
  per-scenario upward/downward selection & tie-break.
- 4-portfolio-parallel NEON `.2d` Euler attribution fast path (plus 2-row x
  4-col unrolled NEON `.2d` per-lane fallback for mixed-scenario or clipped
  batches).
- Enforces all 8 hardening rules (TOCTOU-free aliasing guard, private input
  copy, input & post-compute IEEE-754 0x7FF finiteness guards, exact exit codes,
  zero x18, zero udf, clean disassembly).
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from frtbsbm.arm64_asm import FP, LR, SP, XZR, Asm, build_macho_arm64

DIST_BIN = ROOT / "dist" / "frtbsbm_arm64"

# Darwin ARM64 BSD syscall numbers
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

O_RDONLY = 0
O_WRONLY_CREAT = 0x0201  # O_WRONLY | O_CREAT (NO O_TRUNC!)
MODE_0644 = 0o644
PROT_RW = 3
MAP_PRIVATE_ANON = 0x1002
EINTR = 4

FRTB_MAX_FILE_BYTES = 512 * 1024 * 1024
FRTB_MAX_RC = 16
FRTB_MAX_PORTFOLIOS = 100_000
FRTB_MAX_RF_TOTAL = 4096
FRTB_MAX_BUCKETS_TOTAL = 512
FRTB_MAX_RF_PER_BUCKET = 64
FRTB_MAX_BUCKETS_PER_RC = 64

# Workspace arena layout (x21 = ws_base, size = 1.5 MiB)
WS_ARENA_SIZE = 0x180000

WS_IN_FD = 0x000
WS_OUT_FD = 0x008
WS_IN_LEN = 0x010
WS_OUT_LEN = 0x018
WS_N_RC = 0x020
WS_N_PORT = 0x028
WS_TOT_D_RF = 0x030
WS_TOT_V_RF = 0x038
WS_TOT_C_RF = 0x040
WS_N_D_BKT = 0x048
WS_N_V_BKT = 0x050
WS_N_C_BKT = 0x058
WS_RRAO_EX_RW = 0x060
WS_RRAO_OT_RW = 0x068
WS_RC_DESCS = 0x070
WS_D_BKTS = 0x078
WS_V_BKTS = 0x080
WS_C_BKTS = 0x088
WS_D_RW = 0x090
WS_V_RW = 0x098
WS_C_RW = 0x0A0
WS_RHO_POOL = 0x0A8
WS_GD_POOL = 0x0B0
WS_GV_POOL = 0x0B8
WS_GC_POOL = 0x0C0
WS_PORT_DATA = 0x0C8
WS_PORT_STRIDE = 0x0D0  # bytes per portfolio
WS_REC_SZ = 0x0D8       # bytes per output portfolio record
WS_EULER_D_P0 = 0x0E0
WS_EULER_V_P0 = 0x0E8
WS_EULER_D_MEAN = 0x0F0
WS_EULER_V_MEAN = 0x0F8
WS_T0 = 0x100
WS_ALT_HITS = 0x108
WS_SUM_SA = 0x110
WS_MAX_SA = 0x118
WS_RHO_TRI = 0x120
WS_RHO_SCEN = 0x128
WS_GAMMA_SCEN = 0x130
WS_RHO_TOT = 0x138
WS_GD_TOT = 0x140
WS_GV_TOT = 0x148
WS_GC_TOT = 0x150
WS_GAMMA_TOT = 0x158
WS_CORR_BUF = 0x160
WS_CORR_LEN = 0x168
WS_P_BASE = 0x170
WS_BATCH_REM = 0x178
WS_LANE_PTRS = 0x180    # 4 * 8 = 32 bytes
WS_LANE_RECS = 0x1A0    # 4 * 8 = 32 bytes
WS_LANE_MASKS = 0x1C0   # 4 * 8 = 32 bytes
WS_LANE_BEST_S = 0x1E0  # 4 * 8 = 32 bytes (binding_scen per lane)
WS_BATCH_ALT_ANY = 0x200  # non-zero if any MAR21.4(5)(b) triggered in current batch
WS_C_RW_DN = 0x208        # pointer to curv_rw_dn (MAR21.99 FAQ2)
WS_STAT_IN = 0x280      # 144 bytes
WS_STAT_OUT = 0x320     # 144 bytes
WS_GD_OFF = 0x400       # 16 * 8 = 128 bytes
WS_GV_OFF = 0x480       # 16 * 8 = 128 bytes
WS_GC_OFF = 0x500       # 16 * 8 = 128 bytes
WS_BKT_TRI_OFF = 0x600  # 1536 * 8 = 12288 bytes (0x600..0x3600)

# Hot L1 scratch slab for 4-portfolio SIMD loops (compact, L1D-resident!)
WS_CU4 = 0x4000         # 64 * 32 = 2048 bytes
WS_CD4 = 0x4800         # 64 * 32 = 2048 bytes
WS_KB4_L = 0x5000       # 64 * 32 = 2048 bytes
WS_KB4_M = 0x5800       # 64 * 32 = 2048 bytes
WS_KB4_H = 0x6000       # 64 * 32 = 2048 bytes
WS_CSB4_L = 0x6800      # 64 * 32 = 2048 bytes
WS_CSB4_M = 0x7000      # 64 * 32 = 2048 bytes
WS_CSB4_H = 0x7800      # 64 * 32 = 2048 bytes
WS_WS_EULER = 0x8000    # 64 * 8 = 512 bytes
WS_GB_EULER = 0x8200    # 64 * 8 = 512 bytes
WS_GB4_EULER = 0x8400   # 64 * 32 = 2048 bytes
WS_SEFF_TMP = 0x8C00    # 512 bytes scratch
WS_QRC4_TMP = 0x8E00    # 3 * 32 = 96 bytes (q_rc L/M/H for 4 lanes)
WS_DIAG4_TMP = 0x8E80   # 3 * 32 = 96 bytes (diag_rc L/M/H for 4 lanes)

# Compact L1-hot global-bucket summaries for current 4-portfolio batch:
# Indexed by global bucket index b_glob (0..511), stride 32 bytes (4 lanes!)
# Only the active buckets (e.g. 24 delta = 768 B, 16 vega = 512 B) are touched!
WS_D_SB4_ALL = 0x10000  # 512 * 32 = 16384 bytes
WS_D_KBO4_ALL = 0x14000 # 512 * 32 = 16384 bytes (OTHER_BUCKET abs_sum)
WS_V_SB4_ALL = 0x18000  # 512 * 32 = 16384 bytes
WS_V_KBO4_ALL = 0x1C000 # 512 * 32 = 16384 bytes

# Transposed 4-portfolio WS slab saved for the entire batch (only active RFs touched!)
# 160 delta RFs * 32 = 5,120 B; 64 vega RFs * 32 = 2,048 B -> 100% L1D hot!
WS_BATCH_WS4_D = 0x20000  # 4096 * 32 = 131072 bytes (0x20000..0x40000)
WS_BATCH_WS4_V = 0x40000  # 4096 * 32 = 131072 bytes (0x40000..0x60000)

# Rare MAR21.4(5)(b) cold save area (ONLY written when q_rc < 0 triggers!)
WS_D_ALT_SAVE = 0x60000   # (lane*16 + r) * 4 = 256 bytes
WS_V_ALT_SAVE = 0x60200   # 256 bytes
WS_D_KB_SAVE = 0x68000    # 0x18000 bytes (4*16*3*64*8)
WS_D_SEFF_SAVE = 0x80000  # 0x18000 bytes
WS_V_KB_SAVE = 0x98000    # 0x18000 bytes
WS_V_SEFF_SAVE = 0xB0000  # 0x18000 bytes

# L1-hot per-bucket 3-scenario 4-portfolio K_b: kb4[b_glob][3][4] = 96 B per bucket!
# Contiguous L (+0), M (+32), H (+64) eliminates 16 KiB L1D set-aliasing!
# 512 * 96 = 49,152 B = 0xC000 each
WS_D_KB4_ALL = 0xC8000    # 0xC8000..0xD4000
WS_V_KB4_ALL = 0xD4000    # 0xD4000..0xE0000


def emit_syscall(a: Asm, num: int) -> None:
    a.movz(16, num)
    a.svc(0x80)


def emit_exit_code(a: Asm, code: int) -> None:
    a.movz(0, code)
    emit_syscall(a, SYS_EXIT)


def emit_mmap_anon(a: Asm, len_reg: int, fail_lbl: str) -> None:
    if len_reg != 1:
        a.mov_reg(1, len_reg)
    a.movz(0, 0)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIVATE_ANON)
    a.movn(4, 0)
    a.movz(5, 0)
    emit_syscall(a, SYS_MMAP)
    a.b_cond("cs", fail_lbl)
    a.cbz(0, fail_lbl)


def emit_finiteness_loop(a: Asm, ptr_reg: int, cnt_reg: int, fail_lbl: str) -> None:
    """Verify every float64 in [ptr_reg, ptr_reg + cnt_reg*8) has exp != 0x7FF.
    Clobbers x9, x10, x11, x12.
    """
    l_loop = a.uid("fin_lp")
    l_done = a.uid("fin_dn")
    a.mov_reg(9, ptr_reg)
    a.mov_reg(10, cnt_reg)
    a.movz(12, 0x7FF)
    a.label(l_loop)
    a.cbz(10, l_done)
    a.ldr_uoff(11, 9, 0)
    a.add_imm(9, 9, 8)
    a.ubfx(11, 11, 52, 11)
    a.cmp_reg(11, 12)
    a.b_cond("eq", fail_lbl)
    a.sub_imm(10, 10, 1)
    a.b(l_loop)
    a.label(l_done)


def emit_corr_matrix_check(a: Asm) -> None:
    a.label("fn_check_corr_mat")
    a.cbz(1, "ccm_ok")
    a.ldr_f64_const(2, 1.0)
    a.ldr_f64_const(3, -1.0)
    a.movz(2, 0)
    a.label("ccm_i")
    a.cmp_reg(2, 1)
    a.b_cond("hs", "ccm_ok")
    a.mul(3, 2, 1)
    a.add_reg(4, 3, 2)
    a.ldr_d_reg_lsl3(0, 0, 4)
    a.fcmp_d(0, 2)
    a.b_cond("ne", "ccm_fail")
    a.add_imm(5, 2, 1)
    a.label("ccm_j")
    a.cmp_reg(5, 1)
    a.b_cond("hs", "ccm_i_next")
    a.add_reg(6, 3, 5)
    a.ldr_d_reg_lsl3(0, 0, 6)
    a.mul(7, 5, 1)
    a.add_reg(7, 7, 2)
    a.ldr_d_reg_lsl3(1, 0, 7)
    a.fcmp_d(0, 1)
    a.b_cond("ne", "ccm_fail")
    a.fcmp_d(0, 3)
    a.b_cond("lt", "ccm_fail")
    a.fcmp_d(0, 2)
    a.b_cond("gt", "ccm_fail")
    a.add_imm(5, 5, 1)
    a.b("ccm_j")
    a.label("ccm_i_next")
    a.add_imm(2, 2, 1)
    a.b("ccm_i")
    a.label("ccm_ok")
    a.movz(0, 0)
    a.ret()
    a.label("ccm_fail")
    a.movz(0, 1)
    a.ret()


def emit_validate_parse(a: Asm) -> None:
    a.label("fn_validate_parse")
    a.stp_pre(FP, LR, SP, -16)
    a.stp_pre(23, 24, SP, -16)
    a.stp_pre(25, 26, SP, -16)
    a.stp_pre(27, 28, SP, -16)

    a.ldr_uoff(0, 19, 0)
    a.mov_imm64(1, int.from_bytes(b"FRTBSBM1", "little"))
    a.cmp_reg(0, 1)
    a.b_cond("ne", "vp_err9")
    a.ldr_w_uoff(0, 19, 8)
    a.cmp_imm(0, 1)
    a.b_cond("ne", "vp_err9")
    a.ldr_w_uoff(0, 19, 44)
    a.cbnz(0, "vp_err9")

    a.ldr_w_uoff(2, 19, 12)
    a.cbz(2, "vp_err9")
    a.cmp_imm(2, FRTB_MAX_RC)
    a.b_cond("hi", "vp_err9")
    a.str_uoff(2, 21, WS_N_RC)

    a.ldr_w_uoff(3, 19, 16)
    a.cbz(3, "vp_err9")
    a.mov_imm64(4, FRTB_MAX_PORTFOLIOS)
    a.cmp_reg(3, 4)
    a.b_cond("hi", "vp_err9")
    a.str_uoff(3, 21, WS_N_PORT)

    a.ldr_w_uoff(4, 19, 20)
    a.cbz(4, "vp_err9")
    a.mov_imm64(5, FRTB_MAX_RF_TOTAL)
    a.cmp_reg(4, 5)
    a.b_cond("hi", "vp_err9")
    a.str_uoff(4, 21, WS_TOT_D_RF)

    a.ldr_w_uoff(6, 19, 24)
    a.cmp_reg(6, 5)
    a.b_cond("hi", "vp_err9")
    a.str_uoff(6, 21, WS_TOT_V_RF)

    a.ldr_w_uoff(7, 19, 28)
    a.cmp_reg(7, 5)
    a.b_cond("hi", "vp_err9")
    a.str_uoff(7, 21, WS_TOT_C_RF)

    a.ldr_w_uoff(8, 19, 32)
    a.cbz(8, "vp_err9")
    a.cmp_imm(8, FRTB_MAX_BUCKETS_TOTAL)
    a.b_cond("hi", "vp_err9")
    a.str_uoff(8, 21, WS_N_D_BKT)

    a.ldr_w_uoff(9, 19, 36)
    a.cmp_imm(9, FRTB_MAX_BUCKETS_TOTAL)
    a.b_cond("hi", "vp_err9")
    a.str_uoff(9, 21, WS_N_V_BKT)

    a.ldr_w_uoff(10, 19, 40)
    a.cmp_imm(10, FRTB_MAX_BUCKETS_TOTAL)
    a.b_cond("hi", "vp_err9")
    a.str_uoff(10, 21, WS_N_C_BKT)

    a.add_imm(0, 19, 48)
    a.movz(1, 2)
    emit_finiteness_loop(a, 0, 1, "vp_err12")
    a.ldr_d_uoff(0, 19, 48)
    a.ldr_d_uoff(1, 19, 56)
    a.str_d_uoff(0, 21, WS_RRAO_EX_RW)
    a.str_d_uoff(1, 21, WS_RRAO_OT_RW)
    a.ldr_f64_const(2, 1.0)
    a.fcmp_d_zero(0)
    a.b_cond("lt", "vp_err13")
    a.fcmp_d(0, 2)
    a.b_cond("gt", "vp_err13")
    a.fcmp_d_zero(1)
    a.b_cond("lt", "vp_err13")
    a.fcmp_d(1, 2)
    a.b_cond("gt", "vp_err13")

    a.ldr_uoff(23, 21, WS_IN_LEN)
    a.movz(24, 64)
    a.ldr_uoff(0, 21, WS_N_RC)
    a.movz(1, 48)
    a.mul(2, 0, 1)
    a.sub_reg(3, 23, 24)
    a.cmp_reg(3, 2)
    a.b_cond("lo", "vp_err11")
    a.add_reg(4, 19, 24)
    a.str_uoff(4, 21, WS_RC_DESCS)
    a.add_reg(24, 24, 2)

    a.ldr_uoff(0, 21, WS_N_D_BKT)
    a.ldr_uoff(1, 21, WS_N_V_BKT)
    a.ldr_uoff(2, 21, WS_N_C_BKT)
    a.add_reg(3, 0, 1)
    a.add_reg(3, 3, 2)
    a.lsl_imm(4, 3, 4)
    a.sub_reg(5, 23, 24)
    a.cmp_reg(5, 4)
    a.b_cond("lo", "vp_err11")
    a.add_reg(6, 19, 24)
    a.str_uoff(6, 21, WS_D_BKTS)
    a.add_reg(7, 6, 0, lsl=4)
    a.str_uoff(7, 21, WS_V_BKTS)
    a.add_reg(8, 7, 1, lsl=4)
    a.str_uoff(8, 21, WS_C_BKTS)
    a.add_reg(24, 24, 4)

    a.movz(0, 0)
    a.ldr_uoff(1, 21, WS_N_RC)
    a.ldr_uoff(2, 21, WS_RC_DESCS)
    for r in range(3, 12):
        a.movz(r, 0)
    a.label("vp_rc_lp")
    a.cmp_reg(0, 1)
    a.b_cond("hs", "vp_rc_dn")
    for disp_b, disp_bc, disp_r, disp_rc, r_bo, r_ro, r_gt, goff in (
        (0, 4, 8, 12, 3, 4, 9, WS_GD_OFF),
        (16, 20, 24, 28, 5, 6, 10, WS_GV_OFF),
        (32, 36, 40, 44, 7, 8, 11, WS_GC_OFF),
    ):
        a.ldr_w_uoff(12, 2, disp_b)
        a.cmp_reg(12, r_bo)
        a.b_cond("ne", "vp_err10")
        a.ldr_w_uoff(13, 2, disp_bc)
        a.cmp_imm(13, FRTB_MAX_BUCKETS_PER_RC)
        a.b_cond("hi", "vp_err10")
        a.ldr_w_uoff(14, 2, disp_r)
        a.cmp_reg(14, r_ro)
        a.b_cond("ne", "vp_err10")
        a.ldr_w_uoff(15, 2, disp_rc)
        a.add_imm(25, 21, goff)
        a.str_reg_lsl3(r_gt, 25, 0)
        a.madd(r_gt, 13, 13, r_gt)
        a.add_reg(r_bo, r_bo, 13)
        a.add_reg(r_ro, r_ro, 15)
    a.add_imm(2, 2, 48)
    a.add_imm(0, 0, 1)
    a.b("vp_rc_lp")

    a.label("vp_rc_dn")
    for r_chk, ws_off in (
        (3, WS_N_D_BKT), (4, WS_TOT_D_RF),
        (5, WS_N_V_BKT), (6, WS_TOT_V_RF),
        (7, WS_N_C_BKT), (8, WS_TOT_C_RF),
    ):
        a.ldr_uoff(12, 21, ws_off)
        a.cmp_reg(r_chk, 12)
        a.b_cond("ne", "vp_err10")

    a.str_uoff(9, 21, WS_GD_TOT)
    a.str_uoff(10, 21, WS_GV_TOT)
    a.str_uoff(11, 21, WS_GC_TOT)
    a.add_reg(12, 9, 10)
    a.add_reg(12, 12, 11)
    a.str_uoff(12, 21, WS_GAMMA_TOT)

    a.movz(25, 0)
    for bptr_off, bcnt_off, rftot_off, tag in (
        (WS_D_BKTS, WS_N_D_BKT, WS_TOT_D_RF, "d"),
        (WS_V_BKTS, WS_N_V_BKT, WS_TOT_V_RF, "v"),
        (WS_C_BKTS, WS_N_C_BKT, WS_TOT_C_RF, "c"),
    ):
        a.ldr_uoff(0, 21, bptr_off)
        a.ldr_uoff(1, 21, bcnt_off)
        a.movz(2, 0)
        a.movz(3, 0)
        a.label(f"vp_bk_{tag}")
        a.cmp_reg(2, 1)
        a.b_cond("hs", f"vp_bk_{tag}_dn")
        a.ldr_w_uoff(4, 0, 0)
        a.cmp_reg(4, 3)
        a.b_cond("ne", "vp_err10")
        a.ldr_w_uoff(5, 0, 4)
        a.cbz(5, "vp_err10")
        a.cmp_imm(5, FRTB_MAX_RF_PER_BUCKET)
        a.b_cond("hi", "vp_err10")
        a.ldr_w_uoff(6, 0, 8)
        a.cmp_imm(6, 1)
        a.b_cond("hi", "vp_err10")
        a.ldr_w_uoff(7, 0, 12)
        a.cmp_reg(7, 25)
        a.b_cond("ne", "vp_err10")
        a.add_reg(3, 3, 5)
        a.madd(25, 5, 5, 25)
        a.add_imm(0, 0, 16)
        a.add_imm(2, 2, 1)
        a.b(f"vp_bk_{tag}")
        a.label(f"vp_bk_{tag}_dn")
        a.ldr_uoff(4, 21, rftot_off)
        a.cmp_reg(3, 4)
        a.b_cond("ne", "vp_err10")
    a.str_uoff(25, 21, WS_RHO_TOT)

    a.movz(0, 0)
    a.ldr_uoff(1, 21, WS_N_RC)
    a.ldr_uoff(2, 21, WS_RC_DESCS)
    a.label("vp_rcsum_lp")
    a.cmp_reg(0, 1)
    a.b_cond("hs", "vp_rcsum_dn")
    for bptr_off, boff_disp, bcnt_disp, rcnt_disp, t in (
        (WS_D_BKTS, 0, 4, 12, "d"),
        (WS_V_BKTS, 16, 20, 28, "v"),
        (WS_C_BKTS, 32, 36, 44, "c"),
    ):
        a.ldr_uoff(3, 21, bptr_off)
        a.ldr_w_uoff(4, 2, boff_disp)
        a.ldr_w_uoff(5, 2, bcnt_disp)
        a.ldr_w_uoff(6, 2, rcnt_disp)
        a.add_reg(3, 3, 4, lsl=4)
        a.movz(7, 0)
        a.label(f"vp_rs_{t}")
        a.cbz(5, f"vp_rs_{t}_dn")
        a.ldr_w_uoff(8, 3, 4)
        a.add_reg(7, 7, 8)
        a.add_imm(3, 3, 16)
        a.sub_imm(5, 5, 1)
        a.b(f"vp_rs_{t}")
        a.label(f"vp_rs_{t}_dn")
        a.cmp_reg(7, 6)
        a.b_cond("ne", "vp_err10")
    a.add_imm(2, 2, 48)
    a.add_imm(0, 0, 1)
    a.b("vp_rcsum_lp")
    a.label("vp_rcsum_dn")

    a.ldr_uoff(0, 21, WS_TOT_D_RF)
    a.ldr_uoff(1, 21, WS_TOT_V_RF)
    a.ldr_uoff(2, 21, WS_TOT_C_RF)
    a.add_reg(26, 0, 1)
    a.add_reg(26, 26, 2, lsl=1)  # rw_elems = d + v + 2*c (curv_rw_up + curv_rw_dn)
    a.add_reg(3, 0, 1)
    a.add_reg(3, 3, 2, lsl=2)
    a.add_imm(3, 3, 2)
    a.lsl_imm(4, 3, 3)
    a.str_uoff(4, 21, WS_PORT_STRIDE)
    a.ldr_uoff(5, 21, WS_N_PORT)
    a.mul(6, 5, 3)
    a.ldr_uoff(7, 21, WS_GAMMA_TOT)
    a.add_reg(27, 26, 25)
    a.add_reg(27, 27, 7)
    a.add_reg(27, 27, 6)
    a.mov_imm64(8, FRTB_MAX_FILE_BYTES // 8)
    a.cmp_reg(27, 8)
    a.b_cond("hi", "vp_err11")
    a.add_reg(9, 24, 27, lsl=3)
    a.cmp_reg(9, 23)
    a.b_cond("ne", "vp_err11")

    a.add_reg(10, 19, 24)
    a.str_uoff(10, 21, WS_D_RW)
    a.add_reg(11, 10, 0, lsl=3)
    a.str_uoff(11, 21, WS_V_RW)
    a.add_reg(12, 11, 1, lsl=3)
    a.str_uoff(12, 21, WS_C_RW)
    a.add_reg(13, 12, 2, lsl=3)
    a.str_uoff(13, 21, WS_C_RW_DN)
    a.add_reg(13, 13, 2, lsl=3)
    a.str_uoff(13, 21, WS_RHO_POOL)
    a.add_reg(14, 13, 25, lsl=3)
    a.str_uoff(14, 21, WS_GD_POOL)
    a.ldr_uoff(0, 21, WS_GD_TOT)
    a.add_reg(14, 14, 0, lsl=3)
    a.str_uoff(14, 21, WS_GV_POOL)
    a.ldr_uoff(0, 21, WS_GV_TOT)
    a.add_reg(14, 14, 0, lsl=3)
    a.str_uoff(14, 21, WS_GC_POOL)
    a.ldr_uoff(0, 21, WS_GC_TOT)
    a.add_reg(14, 14, 0, lsl=3)
    a.str_uoff(14, 21, WS_PORT_DATA)

    emit_finiteness_loop(a, 10, 27, "vp_err12")

    a.ldr_uoff(0, 21, WS_D_RW)
    a.mov_reg(1, 26)
    a.label("vp_rw_lp")
    a.cbz(1, "vp_rw_dn")
    a.ldr_d_post(0, 0, 8)
    a.fcmp_d_zero(0)
    a.b_cond("lt", "vp_err13")
    a.sub_imm(1, 1, 1)
    a.b("vp_rw_lp")
    a.label("vp_rw_dn")

    a.ldr_uoff(24, 21, WS_D_BKTS)
    a.ldr_uoff(25, 21, WS_N_D_BKT)
    a.ldr_uoff(0, 21, WS_N_V_BKT)
    a.ldr_uoff(1, 21, WS_N_C_BKT)
    a.add_reg(25, 25, 0)
    a.add_reg(25, 25, 1)
    a.ldr_uoff(26, 21, WS_RHO_POOL)
    a.label("vp_rho_lp")
    a.cbz(25, "vp_rho_dn")
    a.ldr_w_uoff(1, 24, 4)
    a.ldr_w_uoff(2, 24, 12)
    a.add_reg(0, 26, 2, lsl=3)
    a.bl("fn_check_corr_mat")
    a.cbnz(0, "vp_err13")
    a.add_imm(24, 24, 16)
    a.sub_imm(25, 25, 1)
    a.b("vp_rho_lp")
    a.label("vp_rho_dn")

    a.movz(24, 0)
    a.ldr_uoff(25, 21, WS_N_RC)
    a.ldr_uoff(26, 21, WS_RC_DESCS)
    a.label("vp_gam_lp")
    a.cmp_reg(24, 25)
    a.b_cond("hs", "vp_gam_dn")
    for pool_off, goff_base, bcnt_disp in (
        (WS_GD_POOL, WS_GD_OFF, 4),
        (WS_GV_POOL, WS_GV_OFF, 20),
        (WS_GC_POOL, WS_GC_OFF, 36),
    ):
        a.ldr_w_uoff(1, 26, bcnt_disp)
        a.add_imm(2, 21, goff_base)
        a.ldr_reg_lsl3(2, 2, 24)
        a.ldr_uoff(0, 21, pool_off)
        a.add_reg(0, 0, 2, lsl=3)
        a.bl("fn_check_corr_mat")
        a.cbnz(0, "vp_err13")
    a.add_imm(26, 26, 48)
    a.add_imm(24, 24, 1)
    a.b("vp_gam_lp")
    a.label("vp_gam_dn")

    a.ldr_uoff(0, 21, WS_PORT_DATA)
    a.ldr_uoff(1, 21, WS_PORT_STRIDE)
    a.ldr_uoff(2, 21, WS_N_PORT)
    a.sub_imm(3, 1, 16)
    a.add_reg(0, 0, 3)
    a.label("vp_rrao_lp")
    a.cbz(2, "vp_ok")
    a.ldr_d_uoff(0, 0, 0)
    a.ldr_d_uoff(1, 0, 8)
    a.fcmp_d_zero(0)
    a.b_cond("lt", "vp_err13")
    a.fcmp_d_zero(1)
    a.b_cond("lt", "vp_err13")
    a.add_reg(0, 0, 1)
    a.sub_imm(2, 2, 1)
    a.b("vp_rrao_lp")

    a.label("vp_ok")
    a.movz(0, 0)
    a.b("vp_ret")
    for code in (9, 10, 11, 12, 13):
        a.label(f"vp_err{code}")
        a.movz(0, code)
        a.b("vp_ret")
    a.label("vp_ret")
    a.ldp_post(27, 28, SP, 16)
    a.ldp_post(25, 26, SP, 16)
    a.ldp_post(23, 24, SP, 16)
    a.ldp_post(FP, LR, SP, 16)
    a.ret()


def emit_prepack_corrs(a: Asm) -> None:
    a.label("fn_prepack_corrs")
    a.stp_pre(FP, LR, SP, -16)

    a.ldr_f64_const(24, 2.0)
    a.ldr_f64_const(25, 1.0)
    a.ldr_f64_const(26, 0.75)
    a.ldr_f64_const(27, 1.25)
    a.dup_2d_d0(28, 24)
    a.dup_2d_d0(29, 25)
    a.dup_2d_d0(30, 26)
    a.dup_2d_d0(31, 27)

    def _emit_scale_array(src_r: int, dst_r: int, cnt_r: int, tag: str) -> None:
        a.mov_reg(3, src_r)
        a.mov_reg(4, dst_r)
        a.add_reg(5, 4, cnt_r, lsl=3)
        a.add_reg(6, 5, cnt_r, lsl=3)
        a.mov_reg(7, cnt_r)
        a.label(f"ps2_{tag}")
        a.cmp_imm(7, 2)
        a.b_cond("lo", f"ps1_{tag}")
        a.ldr_q_post(0, 3, 16)
        a.fmul_2d(1, 0, 28)
        a.fsub_2d(1, 1, 29)
        a.fmul_2d(2, 0, 30)
        a.fmax_2d(1, 1, 2)
        a.fmul_2d(3, 0, 31)
        a.fmin_2d(3, 3, 29)
        a.str_q_post(1, 4, 16)
        a.str_q_post(0, 5, 16)
        a.str_q_post(3, 6, 16)
        a.sub_imm(7, 7, 2)
        a.b(f"ps2_{tag}")
        a.label(f"ps1_{tag}")
        a.cbz(7, f"psd_{tag}")
        a.ldr_d_post(0, 3, 8)
        a.fmul_d(1, 0, 24)
        a.fsub_d(1, 1, 25)
        a.fmul_d(2, 0, 26)
        a.fmax_d(1, 1, 2)
        a.fmul_d(3, 0, 27)
        a.fmin_d(3, 3, 25)
        a.str_d_post(1, 4, 8)
        a.str_d_post(0, 5, 8)
        a.str_d_post(3, 6, 8)
        a.label(f"psd_{tag}")

    a.ldr_uoff(0, 21, WS_RHO_POOL)
    a.ldr_uoff(1, 21, WS_RHO_SCEN)
    a.ldr_uoff(2, 21, WS_RHO_TOT)
    _emit_scale_array(0, 1, 2, "rho")

    a.ldr_uoff(0, 21, WS_GD_POOL)
    a.ldr_uoff(1, 21, WS_GAMMA_SCEN)
    a.ldr_uoff(2, 21, WS_GAMMA_TOT)
    _emit_scale_array(0, 1, 2, "gam")

    a.movz(0, 0)
    a.ldr_uoff(1, 21, WS_N_D_BKT)
    a.ldr_uoff(8, 21, WS_N_V_BKT)
    a.ldr_uoff(9, 21, WS_N_C_BKT)
    a.add_reg(1, 1, 8)
    a.add_reg(1, 1, 9)
    a.ldr_uoff(2, 21, WS_D_BKTS)
    a.ldr_uoff(4, 21, WS_RHO_TRI)
    a.mov_reg(3, 4)
    a.ldr_uoff(5, 21, WS_RHO_SCEN)
    a.ldr_uoff(8, 21, WS_RHO_TOT)
    a.add_reg(6, 5, 8, lsl=3)
    a.add_reg(7, 6, 8, lsl=3)

    a.label("pt_b_lp")
    a.cmp_reg(0, 1)
    a.b_cond("hs", "pt_done")
    a.sub_reg(8, 3, 4)
    a.add_imm(9, 21, WS_BKT_TRI_OFF)
    a.str_reg_lsl3(8, 9, 0)
    a.ldr_w_uoff(10, 2, 4)
    a.ldr_w_uoff(11, 2, 12)
    a.movz(12, 0)
    a.label("pt_i_lp")
    a.cmp_reg(12, 10)
    a.b_cond("hs", "pt_b_next")
    a.mul(13, 12, 10)
    a.add_reg(13, 13, 11)
    a.add_imm(14, 12, 1)
    a.label("pt_j_lp")
    a.cmp_reg(14, 10)
    a.b_cond("hs", "pt_i_next")
    a.add_reg(15, 13, 14)
    a.ldr_d_reg_lsl3(0, 5, 15)
    a.ldr_d_reg_lsl3(1, 6, 15)
    a.ldr_d_reg_lsl3(2, 7, 15)
    a.str_d_post(0, 3, 8)
    a.str_d_post(1, 3, 8)
    a.str_d_post(2, 3, 8)
    a.add_imm(14, 14, 1)
    a.b("pt_j_lp")
    a.label("pt_i_next")
    a.add_imm(12, 12, 1)
    a.b("pt_i_lp")
    a.label("pt_b_next")
    a.add_imm(2, 2, 16)
    a.add_imm(0, 0, 1)
    a.b("pt_b_lp")

    a.label("pt_done")
    a.ldp_post(FP, LR, SP, 16)
    a.ret()


def emit_eval_dv4_rc(a: Asm) -> None:
    """Fused 4-portfolio NEON .2d Delta/Vega kernel (intra + inter-bucket).

    Upgrades vs v1:
    1) Zero ins_d_x stalls: 128-bit `ldr q` + `zip1.2d`/`zip2.2d` transpose!
    2) Saves transposed `ws4` directly into L1-hot WS_BATCH_WS4_D/V for Euler!
    3) Saves compact L1-hot `sb4` & `kb_other` into WS_*_SB4_ALL / WS_*_KBO4_ALL!
    4) Fused 4-portfolio x 3-scenario NEON .2d inter-bucket aggregation with
       zero-overhead normal fast path; cold fallback ONLY on MAR21.4(5)(b) < 0!
    """
    a.label("fn_eval_dv4_rc")
    a.stp_pre(FP, LR, SP, -16)
    a.stp_pre(23, 24, SP, -16)
    a.stp_pre(25, 26, SP, -16)
    a.stp_pre(27, 28, SP, -16)
    a.sub_imm(SP, SP, 96, rd_is_sp=True, rn_is_sp=True)
    a.str_uoff(0, SP, 0, rn_is_sp=True)   # r
    a.str_uoff(1, SP, 8, rn_is_sp=True)   # is_vega

    a.ldr_uoff(2, 21, WS_RC_DESCS)
    a.movz(3, 48)
    a.madd(2, 0, 3, 2)

    a.cbnz(1, "dv4_setup_v")
    a.ldr_w_uoff(4, 2, 0)   # boff
    a.ldr_w_uoff(5, 2, 4)   # nb
    a.ldr_w_uoff(6, 2, 8)   # roff
    a.ldr_uoff(7, 21, WS_D_BKTS)
    a.add_reg(7, 7, 4, lsl=4)
    a.ldr_uoff(8, 21, WS_D_RW)
    a.add_reg(8, 8, 6, lsl=3)
    a.add_imm(9, 21, WS_GD_OFF)
    a.ldr_reg_lsl3(9, 9, 0)
    a.mov_reg(10, 4)        # bkt_global_base
    a.lsl_imm(11, 6, 3)     # sens_byte_off
    a.add_imm_any(12, 21, WS_BATCH_WS4_D)
    a.add_reg(12, 12, 6, lsl=5)   # ws4_rc_base
    a.add_imm_any(13, 21, WS_D_SB4_ALL)
    a.add_reg(13, 13, 4, lsl=5)   # sb4_rc_base
    a.add_imm_any(14, 21, WS_D_KB4_ALL)
    a.movz(15, 96)
    a.madd(14, 4, 15, 14)         # kb4_rc_base (96 B per bucket: L=+0, M=+32, H=+64)
    a.b("dv4_setup_dn")

    a.label("dv4_setup_v")
    a.ldr_w_uoff(4, 2, 16)
    a.ldr_w_uoff(5, 2, 20)
    a.ldr_w_uoff(6, 2, 24)
    a.ldr_uoff(7, 21, WS_V_BKTS)
    a.add_reg(7, 7, 4, lsl=4)
    a.ldr_uoff(8, 21, WS_V_RW)
    a.add_reg(8, 8, 6, lsl=3)
    a.add_imm(9, 21, WS_GV_OFF)
    a.ldr_reg_lsl3(9, 9, 0)
    a.ldr_uoff(12, 21, WS_GD_TOT)
    a.add_reg(9, 9, 12)
    a.ldr_uoff(10, 21, WS_N_D_BKT)
    a.add_reg(10, 10, 4)
    a.ldr_uoff(11, 21, WS_TOT_D_RF)
    a.add_reg(11, 11, 6)
    a.lsl_imm(11, 11, 3)
    a.add_imm_any(12, 21, WS_BATCH_WS4_V)
    a.add_reg(12, 12, 6, lsl=5)
    a.add_imm_any(13, 21, WS_V_SB4_ALL)
    a.add_reg(13, 13, 4, lsl=5)
    a.add_imm_any(14, 21, WS_V_KB4_ALL)
    a.movz(15, 96)
    a.madd(14, 4, 15, 14)         # kb4_rc_base (96 B per bucket)

    a.label("dv4_setup_dn")
    a.cbz(5, "dv4_epilogue")
    a.str_uoff(5, SP, 16, rn_is_sp=True)   # nb
    a.str_uoff(7, SP, 24, rn_is_sp=True)   # buckets
    a.str_uoff(8, SP, 32, rn_is_sp=True)   # rw_base
    a.str_uoff(9, SP, 40, rn_is_sp=True)   # gamma_off
    a.str_uoff(10, SP, 48, rn_is_sp=True)  # bkt_global_base
    a.str_uoff(11, SP, 56, rn_is_sp=True)  # sens_byte_off
    a.str_uoff(12, SP, 64, rn_is_sp=True)  # ws4_rc_base
    a.str_uoff(13, SP, 72, rn_is_sp=True)  # sb4_rc_base
    a.str_uoff(14, SP, 80, rn_is_sp=True)  # kb4_L_rc_base

    a.ldr_f64_const(28, 2.0)
    a.dup_2d_d0(28, 28)
    a.movi_2d_zero(29)

    a.movz(23, 0)       # bi
    a.movz(24, 0)       # rf_off_in_rc
    a.mov_reg(25, 7)    # bd_ptr
    a.mov_reg(26, 8)    # rw_base
    a.mov_reg(27, 10)   # bkt_global_idx
    a.mov_reg(28, 11)   # sens_byte_off

    a.label("dv4_bkt_lp")
    a.ldr_uoff(0, SP, 16, rn_is_sp=True)
    a.cmp_reg(23, 0)
    a.b_cond("hs", "dv4_inter_simd")

    a.ldr_w_uoff(1, 25, 4)  # m
    a.ldr_w_uoff(2, 25, 8)  # bucket_flags

    # 4 lane sens pointers
    a.add_reg(14, 28, 24, lsl=3)
    a.ldr_uoff(10, 21, WS_LANE_PTRS + 0)
    a.ldr_uoff(11, 21, WS_LANE_PTRS + 8)
    a.ldr_uoff(12, 21, WS_LANE_PTRS + 16)
    a.ldr_uoff(13, 21, WS_LANE_PTRS + 24)
    a.add_reg(10, 10, 14)
    a.add_reg(11, 11, 14)
    a.add_reg(12, 12, 14)
    a.add_reg(13, 13, 14)

    # Pure FP/NEON 2-RF-at-a-time 128-bit load + zip1/zip2 transpose -> WS_BATCH_WS4!
    # Separate standard path (no dead fabs/fadd!) vs OTHER_BUCKET path!
    a.movi_2d_zero(16)   # sb01
    a.movi_2d_zero(17)   # sb23
    a.movi_2d_zero(18)   # diag01
    a.movi_2d_zero(19)   # diag23

    a.ldr_uoff(3, SP, 64, rn_is_sp=True)
    a.add_reg(3, 3, 24, lsl=5)   # ws4_bkt_base (also kept in x15 for quad form!)
    a.mov_reg(15, 3)
    a.add_reg(4, 26, 24, lsl=3)  # rw_ptr
    a.mov_reg(5, 1)              # k_rem = m

    a.cbnz(2, "dv4_ws_oth_init")

    # Standard bucket (96%): skip dead fabs/abs_sum! (1-branch bottom-tested loop)
    a.cmp_imm(5, 2)
    a.b_cond("lo", "dv4_ws1_chk")
    a.label("dv4_ws2_lp")
    a.ldr_q_post(6, 4, 16)       # (rw_k, rw_{k+1})
    a.ldr_q_post(8, 10, 16)      # p0[k, k+1]
    a.ldr_q_post(9, 11, 16)      # p1[k, k+1]
    a.ldr_q_post(10, 12, 16)     # p2[k, k+1]
    a.ldr_q_post(11, 13, 16)     # p3[k, k+1]
    a.zip1_2d(0, 8, 9)           # k:   (p0, p1)
    a.zip1_2d(1, 10, 11)         # k:   (p2, p3)
    a.zip2_2d(2, 8, 9)           # k+1: (p0, p1)
    a.zip2_2d(3, 10, 11)         # k+1: (p2, p3)
    a.fmul_2d_elem(0, 0, 6, 0)
    a.fmul_2d_elem(1, 1, 6, 0)
    a.fmul_2d_elem(2, 2, 6, 1)
    a.fmul_2d_elem(3, 3, 6, 1)
    a.stp_q_post(0, 1, 3, 32)
    a.stp_q_post(2, 3, 3, 32)
    a.fadd_2d(16, 16, 0)
    a.fadd_2d(17, 17, 1)
    a.fmla_2d(18, 0, 0)
    a.fmla_2d(19, 1, 1)
    a.fadd_2d(16, 16, 2)
    a.fadd_2d(17, 17, 3)
    a.fmla_2d(18, 2, 2)
    a.fmla_2d(19, 3, 3)
    a.sub_imm(5, 5, 2)
    a.cmp_imm(5, 2)
    a.b_cond("hs", "dv4_ws2_lp")

    a.label("dv4_ws1_chk")
    a.cbz(5, "dv4_ws_std_dn")
    a.ldr_d_post(6, 4, 8)
    a.ldr_d_post(8, 10, 8)
    a.ldr_d_post(9, 11, 8)
    a.ldr_d_post(10, 12, 8)
    a.ldr_d_post(11, 13, 8)
    a.zip1_2d(0, 8, 9)
    a.zip1_2d(1, 10, 11)
    a.fmul_2d_elem(0, 0, 6, 0)
    a.fmul_2d_elem(1, 1, 6, 0)
    a.stp_q_post(0, 1, 3, 32)
    a.fadd_2d(16, 16, 0)
    a.fadd_2d(17, 17, 1)
    a.fmla_2d(18, 0, 0)
    a.fmla_2d(19, 1, 1)

    a.label("dv4_ws_std_dn")
    a.ldr_uoff(6, SP, 72, rn_is_sp=True)
    a.add_reg(6, 6, 23, lsl=5)
    a.stp_q_off(16, 17, 6, 0)
    # Fast path for single-RF buckets (m == 1, e.g. all 6 FX buckets): K_b = |ws| (0 fsqrt!)
    a.cmp_imm(1, 1)
    a.b_cond("ne", "dv4_quad_form")
    a.fabs_2d(0, 16)
    a.fabs_2d(1, 17)
    a.ldr_uoff(6, SP, 80, rn_is_sp=True)
    a.movz(7, 96)
    a.madd(6, 23, 7, 6)
    a.stp_q_off(0, 1, 6, 0)
    a.stp_q_off(0, 1, 6, 32)
    a.stp_q_off(0, 1, 6, 64)
    a.b("dv4_bkt_next")

    # OTHER_BUCKET path: compute abs_sum and store to kb4[bi][L/M/H] (contiguous 96 B)
    a.label("dv4_ws_oth_init")
    a.movi_2d_zero(20)
    a.movi_2d_zero(21)
    a.cbz(5, "dv4_wso_dn")
    a.label("dv4_wso_lp")
    a.ldr_d_post(6, 4, 8)
    a.ldr_d_post(8, 10, 8)
    a.ldr_d_post(9, 11, 8)
    a.ldr_d_post(10, 12, 8)
    a.ldr_d_post(11, 13, 8)
    a.zip1_2d(0, 8, 9)
    a.zip1_2d(1, 10, 11)
    a.fmul_2d_elem(0, 0, 6, 0)
    a.fmul_2d_elem(1, 1, 6, 0)
    a.stp_q_post(0, 1, 3, 32)
    a.fadd_2d(16, 16, 0)
    a.fadd_2d(17, 17, 1)
    a.fabs_2d(4, 0)
    a.fabs_2d(5, 1)
    a.fadd_2d(20, 20, 4)
    a.fadd_2d(21, 21, 5)
    a.subs_imm(5, 5, 1)
    a.b_cond("ne", "dv4_wso_lp")
    a.label("dv4_wso_dn")
    a.ldr_uoff(6, SP, 72, rn_is_sp=True)
    a.add_reg(6, 6, 23, lsl=5)
    a.stp_q_off(16, 17, 6, 0)
    a.ldr_uoff(6, SP, 80, rn_is_sp=True)
    a.movz(7, 96)
    a.madd(6, 23, 7, 6)
    a.stp_q_off(20, 21, 6, 0)
    a.stp_q_off(20, 21, 6, 32)
    a.stp_q_off(20, 21, 6, 64)
    a.b("dv4_bkt_next")

    # ------------------------------------------------------------------
    # HOTTEST INNER KERNEL: 2-Row i-Blocked 3-Scenario x 4-Portfolio Upper-Triangle
    # Processes rows (i, i+1) simultaneously: loads ws4[j] ONCE for both rows
    # (halving L1D ws4 bandwidth) and pins 12 FP64 accumulators (v16,v17,v20..v23
    # + v24..v27,v30,v31) across all 32 NEON registers with zero spills!
    # ------------------------------------------------------------------
    a.label("dv4_quad_form")
    for vr in (16, 17, 20, 21, 22, 23, 24, 25, 26, 27, 30, 31):
        a.movi_2d_zero(vr)

    a.add_imm_any(3, 21, WS_BKT_TRI_OFF)
    a.ldr_reg_lsl3(3, 3, 27)
    a.ldr_uoff(4, 21, WS_RHO_TRI)
    a.add_reg(4, 4, 3)            # x4 = rho_tri cursor for row i
    a.mov_reg(5, 15)              # x5 = ws4[i] cursor
    a.movz(6, 0)                  # x6 = i
    a.movz(11, 24)                # triple byte stride = 24

    a.cmp_imm(1, 3)
    a.b_cond("lo", "dv4_i1_tail")
    a.label("dv4_i2_lp")
    # rem_j = m - (i + 2) >= 1; row i has (rem_j + 1) triples -> row i+1 at x4 + (rem_j+1)*24
    a.add_imm(7, 6, 2)
    a.sub_reg(9, 1, 7)            # x9 = rem_j >= 1
    a.add_imm(12, 9, 1)           # len_i = rem_j + 1
    a.madd(10, 12, 11, 4)         # x10 = rho_tri cursor for row i+1
    a.ldp_q_off(0, 1, 5, 0)       # ws4[i]
    a.ldp_q_off(8, 9, 5, 32)      # ws4[i+1]

    # Single (i, i+1) pair (advances x4 to (i, i+2))
    a.ldr_q_uoff(10, 4, 0)
    a.ldr_d_uoff(11, 4, 16)
    a.add_imm(4, 4, 24)
    a.fmul_2d(4, 0, 8)
    a.fmul_2d(5, 1, 9)
    a.fmla_2d_elem(16, 4, 10, 0)
    a.fmla_2d_elem(17, 5, 10, 0)
    a.fmla_2d_elem(20, 4, 10, 1)
    a.fmla_2d_elem(21, 5, 10, 1)
    a.fmla_2d_elem(22, 4, 11, 0)
    a.fmla_2d_elem(23, 5, 11, 0)

    # Shared j = i+2 .. m-1 loop: load ws4[j] ONCE for both row i and row i+1!
    a.add_imm(8, 5, 64)
    a.label("dv4_i2_j_lp")
    a.ldp_q_post(2, 3, 8, 32)     # ws4[j] (reused by both rows!)
    a.ldr_q_uoff(10, 4, 0)        # rho_tri[i, j] L,M
    a.ldr_d_uoff(11, 4, 16)       # rho_tri[i, j] H
    a.add_imm(4, 4, 24)
    a.ldr_q_uoff(12, 10, 0)       # rho_tri[i+1, j] L,M
    a.ldr_d_uoff(13, 10, 16)      # rho_tri[i+1, j] H
    a.add_imm(10, 10, 24)
    a.fmul_2d(4, 0, 2)
    a.fmul_2d(5, 1, 3)
    a.fmul_2d(6, 8, 2)
    a.fmul_2d(7, 9, 3)
    a.fmla_2d_elem(16, 4, 10, 0)
    a.fmla_2d_elem(17, 5, 10, 0)
    a.fmla_2d_elem(20, 4, 10, 1)
    a.fmla_2d_elem(21, 5, 10, 1)
    a.fmla_2d_elem(22, 4, 11, 0)
    a.fmla_2d_elem(23, 5, 11, 0)
    a.fmla_2d_elem(24, 6, 12, 0)
    a.fmla_2d_elem(25, 7, 12, 0)
    a.fmla_2d_elem(26, 6, 12, 1)
    a.fmla_2d_elem(27, 7, 12, 1)
    a.fmla_2d_elem(30, 6, 13, 0)
    a.fmla_2d_elem(31, 7, 13, 0)
    a.subs_imm(9, 9, 1)
    a.b_cond("ne", "dv4_i2_j_lp")

    a.mov_reg(4, 10)              # x10 now points directly to row i+2!
    a.add_imm(5, 5, 64)
    a.add_imm(6, 6, 2)
    a.add_imm(7, 6, 3)
    a.cmp_reg(7, 1)
    a.b_cond("ls", "dv4_i2_lp")

    # At most 1 final pair (m-2, m-1) when m is even!
    a.label("dv4_i1_tail")
    a.add_imm(7, 6, 1)
    a.cmp_reg(7, 1)
    a.b_cond("hs", "dv4_qf_done")
    a.ldp_q_off(0, 1, 5, 0)
    a.ldp_q_off(2, 3, 5, 32)
    a.ldr_q_uoff(10, 4, 0)
    a.ldr_d_uoff(11, 4, 16)
    a.fmul_2d(4, 0, 2)
    a.fmul_2d(5, 1, 3)
    a.fmla_2d_elem(16, 4, 10, 0)
    a.fmla_2d_elem(17, 5, 10, 0)
    a.fmla_2d_elem(20, 4, 10, 1)
    a.fmla_2d_elem(21, 5, 10, 1)
    a.fmla_2d_elem(22, 4, 11, 0)
    a.fmla_2d_elem(23, 5, 11, 0)

    a.label("dv4_qf_done")
    # Merge dual accumulator banks
    a.fadd_2d(16, 16, 24)
    a.fadd_2d(17, 17, 25)
    a.fadd_2d(20, 20, 26)
    a.fadd_2d(21, 21, 27)
    a.fadd_2d(22, 22, 30)
    a.fadd_2d(23, 23, 31)
    a.ldr_uoff(6, SP, 80, rn_is_sp=True)
    a.movz(7, 96)
    a.madd(6, 23, 7, 6)
    for s_idx, (off0, off1) in enumerate(((16, 17), (20, 21), (22, 23))):
        a.mov_16b(0, 18)
        a.mov_16b(1, 19)
        a.fmla_2d(0, off0, 28)
        a.fmla_2d(1, off1, 28)
        a.fsub_2d(2, 0, 0)
        a.fsub_2d(3, 1, 1)
        a.fmax_2d(0, 0, 29)
        a.fmax_2d(1, 1, 29)
        a.fadd_2d(0, 0, 2)
        a.fadd_2d(1, 1, 3)
        a.fsqrt_2d(0, 0)
        a.fsqrt_2d(1, 1)
        a.stp_q_off(0, 1, 6, s_idx * 32)

    a.label("dv4_bkt_next")
    a.add_reg(24, 24, 1)
    a.add_imm(25, 25, 16)
    a.add_imm(27, 27, 1)
    a.add_imm(23, 23, 1)
    a.b("dv4_bkt_lp")

    # ------------------------------------------------------------------
    # PART 2: FUSED 4-PORTFOLIO x 3-SCENARIO NEON .2D INTER-BUCKET!
    # Computes diag_rc[L/M/H][4] and cross_rc[L/M/H][4] simultaneously!
    # ------------------------------------------------------------------
    a.label("dv4_inter_simd")
    a.ldr_uoff(2, SP, 16, rn_is_sp=True)   # nb
    a.ldr_uoff(7, SP, 24, rn_is_sp=True)   # buckets
    a.ldr_uoff(25, SP, 72, rn_is_sp=True)  # sb4_rc_base

    # Zero alt_save[lane, r] for all 4 lanes upfront (only 16 bytes!)
    a.ldr_uoff(0, SP, 0, rn_is_sp=True)    # r
    a.ldr_uoff(1, SP, 8, rn_is_sp=True)    # is_vega
    a.mov_imm64(3, WS_D_ALT_SAVE)
    a.mov_imm64(4, WS_V_ALT_SAVE)
    a.cmp_imm(1, 0)
    a.csel(3, 3, 4, "eq")
    a.add_reg(3, 21, 3)
    a.add_reg(3, 3, 0, lsl=2)
    a.str_w_uoff(XZR, 3, 0)
    a.str_w_uoff(XZR, 3, 64)
    a.str_w_uoff(XZR, 3, 128)
    a.str_w_uoff(XZR, 3, 192)

    # Accumulate diag_rc_L (v10,v11), diag_rc_M (v12,v13), diag_rc_H (v14,v15)
    # and cross_L (v16,v17), cross_M (v20,v21), cross_H (v22,v23)
    for vr in (10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23):
        a.movi_2d_zero(vr)

    # Gamma pointers for L, M, H
    a.ldr_uoff(3, 21, WS_GAMMA_SCEN)
    a.ldr_uoff(4, 21, WS_GAMMA_TOT)
    a.ldr_uoff(5, SP, 40, rn_is_sp=True)   # gamma_off
    a.add_reg(6, 3, 5, lsl=3)              # x6 = gamma_L
    a.add_reg(8, 6, 4, lsl=3)              # x8 = gamma_M
    a.add_reg(9, 8, 4, lsl=3)              # x9 = gamma_H

    a.ldr_uoff(26, SP, 80, rn_is_sp=True)   # kb4_rc_base (96 B/bkt: L=+0, M=+32, H=+64)

    a.movz(10, 0)  # b = 0
    a.label("dv4_is_b")
    a.cmp_reg(10, 2)
    a.b_cond("hs", "dv4_is_b_dn")
    # diag += kb^2 for L, M, H (all 3 scenarios adjacent in 96 B!)
    a.ldp_q_off(0, 1, 26, 0)
    a.ldp_q_off(2, 3, 26, 32)
    a.ldp_q_off(4, 5, 26, 64)
    a.add_imm(26, 26, 96)
    a.fmla_2d(10, 0, 0)
    a.fmla_2d(11, 1, 1)
    a.fmla_2d(12, 2, 2)
    a.fmla_2d(13, 3, 3)
    a.fmla_2d(14, 4, 4)
    a.fmla_2d(15, 5, 5)

    # Skip cross if bucket b is OTHER_BUCKET
    a.add_reg(11, 7, 10, lsl=4)
    a.ldr_w_uoff(12, 11, 8)
    a.cbnz(12, "dv4_is_bn")
    a.add_reg(11, 25, 10, lsl=5)
    a.ldp_q_off(0, 1, 11, 0)  # sb4[b][0..3]
    a.mul(13, 10, 2)          # b * nb
    a.add_imm(14, 10, 1)      # c = b + 1
    a.cmp_reg(14, 2)
    a.b_cond("hs", "dv4_is_bn")
    a.label("dv4_is_c")
    a.add_reg(15, 7, 14, lsl=4)
    a.ldr_w_uoff(12, 15, 8)
    a.cbnz(12, "dv4_is_cn")
    a.add_reg(15, 25, 14, lsl=5)
    a.ldp_q_off(2, 3, 15, 0)  # sb4[c][0..3]
    a.fmul_2d(4, 0, 2)        # prod[0..1]
    a.fmul_2d(5, 1, 3)        # prod[2..3]
    a.add_reg(15, 13, 14)     # b*nb + c
    a.ldr_d_reg_lsl3(6, 6, 15)  # g_L
    a.ldr_d_reg_lsl3(7, 8, 15)  # g_M
    a.ldr_d_reg_lsl3(8, 9, 15)  # g_H
    a.fmla_2d_elem(16, 4, 6, 0)
    a.fmla_2d_elem(17, 5, 6, 0)
    a.fmla_2d_elem(20, 4, 7, 0)
    a.fmla_2d_elem(21, 5, 7, 0)
    a.fmla_2d_elem(22, 4, 8, 0)
    a.fmla_2d_elem(23, 5, 8, 0)
    a.label("dv4_is_cn")
    a.add_imm(14, 14, 1)
    a.cmp_reg(14, 2)
    a.b_cond("lo", "dv4_is_c")
    a.label("dv4_is_bn")
    a.add_imm(10, 10, 1)
    a.b("dv4_is_b")

    a.label("dv4_is_b_dn")
    # Save diag_rc to WS_DIAG4_TMP in case rare MAR21.4(5)(b) triggers!
    a.add_imm_any(11, 21, WS_DIAG4_TMP)
    a.stp_q_off(10, 11, 11, 0)
    a.stp_q_off(12, 13, 11, 32)
    a.stp_q_off(14, 15, 11, 64)

    # q_rc = diag + 2.0 * cross in NEON .2d!
    a.fmla_2d(10, 16, 28)   # qL[0..1]
    a.fmla_2d(11, 17, 28)   # qL[2..3]
    a.fmla_2d(12, 20, 28)   # qM[0..1]
    a.fmla_2d(13, 21, 28)   # qM[2..3]
    a.fmla_2d(14, 22, 28)   # qH[0..1]
    a.fmla_2d(15, 23, 28)   # qH[2..3]

    # Single combined negative check across all 12 (4 lanes x 3 scenarios)!
    a.fcmlt_2d_zero(0, 10)
    a.fcmlt_2d_zero(1, 11)
    a.orr_16b(0, 0, 1)
    a.fcmlt_2d_zero(2, 12)
    a.fcmlt_2d_zero(3, 13)
    a.orr_16b(2, 2, 3)
    a.orr_16b(0, 0, 2)
    a.fcmlt_2d_zero(4, 14)
    a.fcmlt_2d_zero(5, 15)
    a.orr_16b(4, 4, 5)
    a.orr_16b(0, 0, 4)
    a.umov_x_d(12, 0, 0)
    a.umov_x_d(13, 0, 1)
    a.orr_reg(12, 12, 13)
    a.cbnz(12, "dv4_alt_cold")

    # FAST PATH (99.99%): all 12 q_rc >= 0 -> 6 vector fsqrt.2d & write straight to records!
    a.fsqrt_2d(10, 10)
    a.fsqrt_2d(11, 11)
    a.fsqrt_2d(12, 12)
    a.fsqrt_2d(13, 13)
    a.fsqrt_2d(14, 14)
    a.fsqrt_2d(15, 15)
    # Spill the 6 vectors to WS_QRC4_TMP (96 bytes L1) and scatter to active lanes
    a.add_imm_any(11, 21, WS_QRC4_TMP)
    a.stp_q_off(10, 11, 11, 0)
    a.stp_q_off(12, 13, 11, 32)
    a.stp_q_off(14, 15, 11, 64)

    # Compute byte offset inside each lane's output record: 64 + (is_vega ? n_rc*24 : 0) + r*24
    a.ldr_uoff(0, SP, 0, rn_is_sp=True)   # r
    a.ldr_uoff(1, SP, 8, rn_is_sp=True)   # is_vega
    a.ldr_uoff(3, 21, WS_N_RC)
    a.movz(4, 24)
    a.mul(5, 3, 4)                        # n_rc * 24
    a.movz(6, 64)
    a.cbz(1, "dv4_fast_off_d")
    a.add_reg(6, 6, 5)
    a.label("dv4_fast_off_d")
    a.madd(6, 0, 4, 6)                    # x6 = rec_field_off

    a.ldr_uoff(7, 21, WS_BATCH_REM)
    a.movz(8, 0)
    a.label("dv4_fast_wr")
    a.cmp_reg(8, 7)
    a.b_cond("hs", "dv4_epilogue")
    a.add_imm(9, 21, WS_LANE_RECS)
    a.ldr_reg_lsl3(9, 9, 8)
    a.add_reg(9, 9, 6)
    a.add_reg(10, 11, 8, lsl=3)
    a.ldr_d_uoff(0, 10, 0)
    a.ldr_d_uoff(1, 10, 32)
    a.ldr_d_uoff(2, 10, 64)
    a.str_d_uoff(0, 9, 0)
    a.str_d_uoff(1, 9, 8)
    a.str_d_uoff(2, 9, 16)
    a.add_imm(8, 8, 1)
    a.b("dv4_fast_wr")

    # ------------------------------------------------------------------
    # COLD PATH (0.005%): At least one (lane, scen) had q_rc < 0 -> MAR21.4(5)(b)!
    # Exact scalar handling per (lane < rem, scen in 0..2), saving kb & seff for Euler!
    # ------------------------------------------------------------------
    a.label("dv4_alt_cold")
    a.add_imm_any(11, 21, WS_QRC4_TMP)
    a.stp_q_off(10, 11, 11, 0)
    a.stp_q_off(12, 13, 11, 32)
    a.stp_q_off(14, 15, 11, 64)

    a.ldr_uoff(23, 21, WS_BATCH_REM)
    a.movz(24, 0)  # lane
    a.label("dv4_cl_lp")
    a.cmp_reg(24, 23)
    a.b_cond("hs", "dv4_epilogue")
    a.movz(26, 0)  # alt_bits for this (lane, r)
    a.movz(27, 0)  # scen = 0..2
    a.label("dv4_cs_lp")
    a.cmp_imm(27, 3)
    a.b_cond("hs", "dv4_cl_alt_st")

    # Load q_rc[scen][lane]
    a.add_imm_any(11, 21, WS_QRC4_TMP)
    a.add_reg(11, 11, 27, lsl=5)
    a.ldr_d_reg_lsl3(18, 11, 24)
    # Non-finite (NaN / +Inf / -Inf) skips MAR21.4(5)(b) and propagates NaN -> exit 14
    a.fsub_d(1, 18, 18)
    a.fcmp_d_zero(1)
    a.b_cond("vs", "dv4_cs_sqrt")
    a.fcmp_d_zero(18)
    a.b_cond("ge", "dv4_cs_sqrt")

    # Negative radical -> MAR21.4(5)(b) for this (lane, scen)!
    a.movz(8, 1)
    a.lsl_reg(8, 8, 27)
    a.orr_reg(26, 26, 8)
    a.movz(8, 1)
    a.str_uoff(8, 21, WS_BATCH_ALT_ANY)

    # Save kb[b] and clamped seff[b] into cold WS_*_KB_SAVE / WS_*_SEFF_SAVE
    a.ldr_uoff(0, SP, 0, rn_is_sp=True)   # r
    a.ldr_uoff(1, SP, 8, rn_is_sp=True)   # is_vega
    a.ldr_uoff(2, SP, 16, rn_is_sp=True)  # nb
    a.lsl_imm(3, 24, 4)
    a.add_reg(3, 3, 0)
    a.movz(4, 3)
    a.madd(3, 3, 4, 27)                   # slot3
    a.mov_imm64(4, WS_D_KB_SAVE)
    a.mov_imm64(5, WS_V_KB_SAVE)
    a.cmp_imm(1, 0)
    a.csel(4, 4, 5, "eq")
    a.add_reg(4, 21, 4)
    a.add_reg(4, 4, 3, lsl=9)             # dst_kb
    a.mov_imm64(5, WS_D_SEFF_SAVE)
    a.mov_imm64(6, WS_V_SEFF_SAVE)
    a.cmp_imm(1, 0)
    a.csel(5, 5, 6, "eq")
    a.add_reg(5, 21, 5)
    a.add_reg(5, 5, 3, lsl=9)             # dst_seff

    a.ldr_uoff(6, SP, 80, rn_is_sp=True)  # kb4_rc_base (96 B/bkt)
    a.add_reg(6, 6, 27, lsl=5)            # + scen * 32
    a.add_reg(6, 6, 24, lsl=3)            # src_kb4 (stride 96)
    a.add_reg(9, 25, 24, lsl=3)           # src_sb4 (stride 32)

    a.movz(8, 0)
    a.label("dv4_ccl_lp")
    a.cmp_reg(8, 2)
    a.b_cond("hs", "dv4_ccl_dn")
    a.ldr_d_uoff(0, 9, 0)                 # sb
    a.ldr_d_uoff(1, 6, 0)                 # kb
    a.str_d_reg_lsl3(1, 4, 8)
    a.fneg_d(2, 1)
    a.fmin_d(0, 0, 1)
    a.fmax_d(0, 0, 2)
    a.str_d_reg_lsl3(0, 5, 8)             # seff
    a.add_imm(6, 6, 96)
    a.add_imm(9, 9, 32)
    a.add_imm(8, 8, 1)
    a.b("dv4_ccl_lp")

    a.label("dv4_ccl_dn")
    # Recompute cross_alt using seff (x5) and gamma_scen[scen]
    a.ldr_uoff(6, 21, WS_GAMMA_SCEN)
    a.ldr_uoff(8, 21, WS_GAMMA_TOT)
    a.mul(8, 27, 8)
    a.ldr_uoff(9, SP, 40, rn_is_sp=True)
    a.add_reg(8, 8, 9)
    a.add_reg(6, 6, 8, lsl=3)             # gamma_s
    a.ldr_uoff(7, SP, 24, rn_is_sp=True)  # buckets
    a.fmov_d_x(17, XZR)
    a.movz(8, 0)
    a.label("dv4_cab_lp")
    a.cmp_reg(8, 2)
    a.b_cond("hs", "dv4_cab_dn")
    a.add_reg(9, 7, 8, lsl=4)
    a.ldr_w_uoff(10, 9, 8)
    a.cbnz(10, "dv4_cab_n")
    a.ldr_d_reg_lsl3(0, 5, 8)
    a.mul(11, 8, 2)
    a.add_imm(12, 8, 1)
    a.label("dv4_cac_lp")
    a.cmp_reg(12, 2)
    a.b_cond("hs", "dv4_cab_n")
    a.add_reg(13, 7, 12, lsl=4)
    a.ldr_w_uoff(14, 13, 8)
    a.cbnz(14, "dv4_cac_n")
    a.add_reg(15, 11, 12)
    a.ldr_d_reg_lsl3(1, 6, 15)
    a.ldr_d_reg_lsl3(2, 5, 12)
    a.fmul_d(1, 1, 0)
    a.fmadd_d(17, 1, 2, 17)
    a.label("dv4_cac_n")
    a.add_imm(12, 12, 1)
    a.b("dv4_cac_lp")
    a.label("dv4_cab_n")
    a.add_imm(8, 8, 1)
    a.b("dv4_cab_lp")
    a.label("dv4_cab_dn")
    a.add_imm_any(11, 21, WS_DIAG4_TMP)
    a.add_reg(11, 11, 27, lsl=5)
    a.ldr_d_reg_lsl3(16, 11, 24)
    a.ldr_f64_const(3, 2.0)
    a.fmadd_d(18, 17, 3, 16)

    a.label("dv4_cs_sqrt")
    a.fsub_d(1, 18, 18)
    a.fmov_d_x(0, XZR)
    a.fmax_d(18, 18, 0)
    a.fadd_d(18, 18, 1)
    a.fsqrt_d(18, 18)

    a.add_imm(8, 21, WS_LANE_RECS)
    a.ldr_reg_lsl3(8, 8, 24)
    a.add_imm(8, 8, 64)
    a.ldr_uoff(9, 21, WS_N_RC)
    a.movz(10, 24)
    a.mul(9, 9, 10)
    a.ldr_uoff(1, SP, 8, rn_is_sp=True)
    a.cbz(1, "dv4_cw_d")
    a.add_reg(8, 8, 9)
    a.label("dv4_cw_d")
    a.ldr_uoff(0, SP, 0, rn_is_sp=True)
    a.madd(8, 0, 10, 8)
    a.str_d_reg_lsl3(18, 8, 27)
    a.add_imm(27, 27, 1)
    a.b("dv4_cs_lp")

    a.label("dv4_cl_alt_st")
    a.cbz(26, "dv4_cl_next")
    a.ldr_uoff(0, SP, 0, rn_is_sp=True)
    a.ldr_uoff(1, SP, 8, rn_is_sp=True)
    a.lsl_imm(3, 24, 4)
    a.add_reg(3, 3, 0)
    a.mov_imm64(4, WS_D_ALT_SAVE)
    a.mov_imm64(5, WS_V_ALT_SAVE)
    a.cmp_imm(1, 0)
    a.csel(4, 4, 5, "eq")
    a.add_reg(4, 21, 4)
    a.add_reg(4, 4, 3, lsl=2)
    a.str_w_uoff(26, 4, 0)

    # Popcount 3-bit x26 -> WS_ALT_HITS
    a.movz(6, 0)
    a.mov_reg(7, 26)
    a.label("dv4_cpop")
    a.cbz(7, "dv4_cpop_dn")
    a.sub_imm(9, 7, 1)
    a.and_reg(7, 7, 9)
    a.add_imm(6, 6, 1)
    a.b("dv4_cpop")
    a.label("dv4_cpop_dn")
    a.ldr_uoff(8, 21, WS_ALT_HITS)
    a.add_reg(8, 8, 6)
    a.str_uoff(8, 21, WS_ALT_HITS)

    a.cmp_imm(0, 5)
    a.b_cond("hs", "dv4_cl_next")
    a.movz(6, 6)
    a.mul(6, 0, 6)
    a.movz(7, 3)
    a.madd(6, 1, 7, 6)
    a.lsl_reg(7, 26, 6)
    a.add_imm(8, 21, WS_LANE_MASKS)
    a.ldr_reg_lsl3(9, 8, 24)
    a.orr_reg(9, 9, 7)
    a.str_reg_lsl3(9, 8, 24)

    a.label("dv4_cl_next")
    a.add_imm(24, 24, 1)
    a.b("dv4_cl_lp")

    a.label("dv4_epilogue")
    a.add_imm(SP, SP, 96, rd_is_sp=True, rn_is_sp=True)
    a.ldp_post(27, 28, SP, 16)
    a.ldp_post(25, 26, SP, 16)
    a.ldp_post(23, 24, SP, 16)
    a.ldp_post(FP, LR, SP, 16)
    a.ret()


def emit_eval_curv4_rc(a: Asm) -> None:
    """Fused 4-portfolio NEON .2d Curvature kernel (zero ins_d_x stalls + SIMD inter-bucket!)."""
    a.label("fn_eval_curv4_rc")
    a.stp_pre(FP, LR, SP, -16)
    a.stp_pre(23, 24, SP, -16)
    a.stp_pre(25, 26, SP, -16)
    a.stp_pre(27, 28, SP, -16)
    a.sub_imm(SP, SP, 96, rd_is_sp=True, rn_is_sp=True)
    a.str_uoff(0, SP, 0, rn_is_sp=True)

    a.ldr_uoff(2, 21, WS_RC_DESCS)
    a.movz(3, 48)
    a.madd(2, 0, 3, 2)
    a.ldr_w_uoff(4, 2, 32)
    a.ldr_w_uoff(5, 2, 36)
    a.ldr_w_uoff(6, 2, 40)
    a.cbz(5, "cv4_epilogue")

    a.ldr_uoff(7, 21, WS_C_BKTS)
    a.add_reg(7, 7, 4, lsl=4)
    a.ldr_uoff(8, 21, WS_C_RW)
    a.add_reg(8, 8, 6, lsl=3)
    a.ldr_uoff(14, 21, WS_C_RW_DN)
    a.add_reg(14, 14, 6, lsl=3)
    a.str_uoff(14, SP, 64, rn_is_sp=True)   # rw_dn_base (MAR21.99 FAQ2)
    a.add_imm(9, 21, WS_GC_OFF)
    a.ldr_reg_lsl3(9, 9, 0)
    a.ldr_uoff(10, 21, WS_GD_TOT)
    a.ldr_uoff(11, 21, WS_GV_TOT)
    a.add_reg(9, 9, 10)
    a.add_reg(9, 9, 11)
    a.ldr_uoff(10, 21, WS_N_D_BKT)
    a.ldr_uoff(11, 21, WS_N_V_BKT)
    a.add_reg(10, 10, 11)
    a.add_reg(10, 10, 4)

    a.ldr_uoff(11, 21, WS_TOT_D_RF)
    a.ldr_uoff(12, 21, WS_TOT_V_RF)
    a.ldr_uoff(13, 21, WS_TOT_C_RF)
    a.add_reg(11, 11, 12)
    a.add_reg(12, 11, 6)
    a.lsl_imm(12, 12, 3)
    a.lsl_imm(13, 13, 3)

    a.str_uoff(5, SP, 8, rn_is_sp=True)
    a.str_uoff(7, SP, 16, rn_is_sp=True)
    a.str_uoff(8, SP, 24, rn_is_sp=True)
    a.str_uoff(9, SP, 32, rn_is_sp=True)
    a.str_uoff(10, SP, 40, rn_is_sp=True)
    a.str_uoff(12, SP, 48, rn_is_sp=True)
    a.str_uoff(13, SP, 56, rn_is_sp=True)

    a.ldr_f64_const(28, 2.0)
    a.dup_2d_d0(28, 28)
    a.movi_2d_zero(29)

    a.movz(23, 0)
    a.movz(24, 0)
    a.mov_reg(25, 7)
    a.mov_reg(26, 8)
    a.mov_reg(27, 10)

    a.label("cv4_bkt_lp")
    a.ldr_uoff(0, SP, 8, rn_is_sp=True)
    a.cmp_reg(23, 0)
    a.b_cond("hs", "cv4_inter_simd")

    a.ldr_w_uoff(1, 25, 4)
    a.ldr_w_uoff(2, 25, 8)

    for vr in range(16, 28):
        a.movi_2d_zero(vr)

    a.ldr_uoff(14, SP, 48, rn_is_sp=True)
    a.add_reg(14, 14, 24, lsl=3)
    a.ldr_uoff(15, SP, 56, rn_is_sp=True)

    a.add_imm_any(3, 21, WS_CU4)
    a.add_imm_any(4, 21, WS_CD4)
    a.add_reg(5, 26, 24, lsl=3)
    a.ldr_uoff(12, SP, 64, rn_is_sp=True)
    a.add_reg(12, 12, 24, lsl=3)  # x12 = rw_dn ptr
    a.movz(6, 0)

    # Pure FP/NEON ldr_d + zip1_2d (ZERO GPR->SIMD ins_d_x stalls! 1-branch loop)
    a.cbz(1, "cv4_fill_dn")
    a.label("cv4_fill_lp")
    a.ldr_d_post(10, 5, 8)        # d10 = rw_up[k]
    a.ldr_d_post(12, 12, 8)       # d12 = rw_dn[k] (MAR21.99 FAQ2)
    a.add_reg(7, 14, 6, lsl=3)

    for l0, l1, v_u, v_d in ((0, 1, 0, 2), (2, 3, 1, 3)):
        a.ldr_uoff(8, 21, WS_LANE_PTRS + l0 * 8)
        a.ldr_uoff(9, 21, WS_LANE_PTRS + l1 * 8)
        a.add_reg(8, 8, 7)
        a.add_reg(9, 9, 7)
        # v0
        a.ldr_d_uoff(4, 8, 0)
        a.ldr_d_uoff(11, 9, 0)
        a.zip1_2d(4, 4, 11)
        # vup
        a.add_reg(8, 8, 15)
        a.add_reg(9, 9, 15)
        a.ldr_d_uoff(5, 8, 0)
        a.ldr_d_uoff(11, 9, 0)
        a.zip1_2d(5, 5, 11)
        # vdn
        a.add_reg(8, 8, 15)
        a.add_reg(9, 9, 15)
        a.ldr_d_uoff(6, 8, 0)
        a.ldr_d_uoff(11, 9, 0)
        a.zip1_2d(6, 6, 11)
        # sdelta
        a.add_reg(8, 8, 15)
        a.add_reg(9, 9, 15)
        a.ldr_d_uoff(7, 8, 0)
        a.ldr_d_uoff(11, 9, 0)
        a.zip1_2d(7, 7, 11)

        a.fmul_2d_elem(13, 7, 10, 0)  # rw_up * sdelta
        a.fsub_2d(v_u, 5, 4)
        a.fsub_2d(v_u, v_u, 13)
        a.fneg_2d(v_u, v_u)
        a.fmul_2d_elem(7, 7, 12, 0)   # rw_dn * sdelta
        a.fsub_2d(v_d, 6, 4)
        a.fadd_2d(v_d, v_d, 7)
        a.fneg_2d(v_d, v_d)

    a.stp_q_post(0, 1, 3, 32)
    a.stp_q_post(2, 3, 4, 32)
    a.fadd_2d(16, 16, 0)
    a.fadd_2d(17, 17, 1)
    a.fadd_2d(18, 18, 2)
    a.fadd_2d(19, 19, 3)
    a.fmax_2d(4, 0, 29)
    a.fmax_2d(5, 1, 29)
    a.fmax_2d(6, 2, 29)
    a.fmax_2d(7, 3, 29)
    a.fmla_2d(20, 4, 4)
    a.fmla_2d(21, 5, 5)
    a.fmla_2d(22, 6, 6)
    a.fmla_2d(23, 7, 7)
    a.fadd_2d(24, 24, 4)
    a.fadd_2d(25, 25, 5)
    a.fadd_2d(26, 26, 6)
    a.fadd_2d(27, 27, 7)
    a.add_imm(6, 6, 1)
    a.cmp_reg(6, 1)
    a.b_cond("lo", "cv4_fill_lp")

    a.label("cv4_fill_dn")
    a.add_imm_any(10, 21, WS_SEFF_TMP)
    a.stp_q_off(16, 17, 10, 0)
    a.stp_q_off(18, 19, 10, 32)
    a.stp_q_off(20, 21, 10, 64)
    a.stp_q_off(22, 23, 10, 96)
    a.stp_q_off(24, 25, 10, 128)
    a.stp_q_off(26, 27, 10, 160)

    a.cbz(2, "cv4_quad")
    a.label("cv4_oth_start")
    a.movz(6, 0)
    a.label("cv4_oth_ln")
    a.cmp_imm(6, 4)
    a.b_cond("hs", "cv4_bkt_next")
    a.add_reg(7, 10, 6, lsl=3)
    a.ldr_d_uoff(0, 7, 128)
    a.ldr_d_uoff(1, 7, 160)
    a.ldr_d_uoff(2, 7, 0)
    a.ldr_d_uoff(3, 7, 32)
    a.fsub_d(4, 2, 2)
    a.fsub_d(5, 3, 3)
    a.fadd_d(4, 4, 5)
    a.fadd_d(0, 0, 4)
    a.fcmp_d(0, 1)
    a.b_cond("vs", "cv4_oth_nan")
    a.b_cond("gt", "cv4_oth_u")
    a.b_cond("lt", "cv4_oth_d")
    a.fcmp_d(2, 3)
    a.b_cond("gt", "cv4_oth_u")
    a.label("cv4_oth_d")
    a.fmov_d_d(0, 1)
    a.fmov_d_d(2, 3)
    a.b("cv4_oth_u")
    a.label("cv4_oth_nan")
    a.fadd_d(0, 0, 1)
    a.fmov_d_d(2, 0)
    a.label("cv4_oth_u")
    for kb_o, sb_o in ((WS_KB4_L, WS_CSB4_L), (WS_KB4_M, WS_CSB4_M), (WS_KB4_H, WS_CSB4_H)):
        a.add_imm_any(8, 21, kb_o)
        a.add_reg(8, 8, 23, lsl=5)
        a.str_d_reg_lsl3(0, 8, 6)
        a.add_imm_any(8, 21, sb_o)
        a.add_reg(8, 8, 23, lsl=5)
        a.str_d_reg_lsl3(2, 8, 6)
    a.add_imm(6, 6, 1)
    a.b("cv4_oth_ln")

    a.label("cv4_quad")
    # Fast path for single-RF curvature buckets (m == 1: all 4 GIRR + 4 FX = 8/22 buckets!):
    # ku = max(cu, 0), kd = max(cd, 0) identical for L/M/H (skips 12 fsqrt.2d per bucket!)
    a.cmp_imm(1, 1)
    a.b_cond("ne", "cv4_quad_multi")
    # For m==1, pos_sum_u == max(cu, 0) and pos_sum_d == max(cd, 0); exact same selection as OTHER!
    a.b("cv4_oth_start")

    a.label("cv4_quad_multi")
    # Fast path for m == 2 curvature buckets (single (0,1) pair; loads rho_tri once for both u & d!)
    a.cmp_imm(1, 2)
    a.b_cond("ne", "cv4_quad_gen")
    a.add_imm_any(3, 21, WS_BKT_TRI_OFF)
    a.ldr_reg_lsl3(3, 3, 27)
    a.ldr_uoff(4, 21, WS_RHO_TRI)
    a.add_reg(4, 4, 3)
    a.ldr_q_uoff(10, 4, 0)        # (rL, rM)
    a.ldr_d_uoff(11, 4, 16)       # rH
    a.add_imm_any(12, 21, WS_SEFF_TMP)
    for src_off, diag_disp, qout_disp in ((WS_CU4, 64, 192), (WS_CD4, 96, 288)):
        a.add_imm_any(5, 21, src_off)
        a.ldp_q_off(0, 1, 5, 0)   # c[0][0..3]
        a.ldp_q_off(2, 3, 5, 32)  # c[1][0..3]
        a.fcmlt_2d_zero(14, 0)
        a.fcmlt_2d_zero(15, 1)
        a.fcmlt_2d_zero(6, 2)
        a.fcmlt_2d_zero(7, 3)
        a.and_16b(14, 14, 6)
        a.and_16b(15, 15, 7)
        a.fmul_2d(4, 0, 2)
        a.fmul_2d(5, 1, 3)
        a.bic_16b(4, 4, 14)       # psi * c0 * c1 [0..1]
        a.bic_16b(5, 5, 15)       # psi * c0 * c1 [2..3]
        a.fmul_2d(4, 4, 28)       # 2.0 * psi * c0 * c1 [0..1]
        a.fmul_2d(5, 5, 28)       # 2.0 * psi * c0 * c1 [2..3]
        a.ldp_q_off(18, 19, 12, diag_disp)
        for s_i, (rreg, rlane) in enumerate(((10, 0), (10, 1), (11, 0))):
            a.mov_16b(0, 18)
            a.mov_16b(1, 19)
            a.fmla_2d_elem(0, 4, rreg, rlane)
            a.fmla_2d_elem(1, 5, rreg, rlane)
            a.fsub_2d(2, 0, 0)
            a.fsub_2d(3, 1, 1)
            a.fmax_2d(0, 0, 29)
            a.fmax_2d(1, 1, 29)
            a.fadd_2d(0, 0, 2)
            a.fadd_2d(1, 1, 3)
            a.fsqrt_2d(0, 0)
            a.fsqrt_2d(1, 1)
            a.stp_q_off(0, 1, 12, qout_disp + s_i * 32)
    a.b("cv4_sel_start")

    a.label("cv4_quad_gen")
    for p_tag, src_off, diag_disp, qout_disp in (
        ("u", WS_CU4, 64, 192),
        ("d", WS_CD4, 96, 288),
    ):
        a.movi_2d_zero(16)
        a.movi_2d_zero(17)
        a.movi_2d_zero(20)
        a.movi_2d_zero(21)
        a.movi_2d_zero(22)
        a.movi_2d_zero(23)

        a.add_imm_any(3, 21, WS_BKT_TRI_OFF)
        a.ldr_reg_lsl3(3, 3, 27)
        a.ldr_uoff(4, 21, WS_RHO_TRI)
        a.add_reg(4, 4, 3)
        a.add_imm_any(5, 21, src_off)
        a.movz(6, 0)
        a.label(f"cv4_i_{p_tag}")
        a.add_imm(7, 6, 1)
        a.cmp_reg(7, 1)
        a.b_cond("hs", f"cv4_done_{p_tag}")
        a.ldp_q_off(0, 1, 5, 0)
        a.fcmlt_2d_zero(12, 0)
        a.fcmlt_2d_zero(13, 1)
        a.add_imm(8, 5, 32)
        a.sub_reg(9, 1, 7)
        a.label(f"cv4_j_{p_tag}")
        a.ldp_q_post(2, 3, 8, 32)
        a.ldr_q_post(10, 4, 16)
        a.ldr_d_post(11, 4, 8)
        a.fcmlt_2d_zero(14, 2)
        a.fcmlt_2d_zero(15, 3)
        a.and_16b(14, 14, 12)
        a.and_16b(15, 15, 13)
        a.fmul_2d(4, 0, 2)
        a.fmul_2d(5, 1, 3)
        a.bic_16b(4, 4, 14)
        a.bic_16b(5, 5, 15)
        a.fmla_2d_elem(16, 4, 10, 0)
        a.fmla_2d_elem(17, 5, 10, 0)
        a.fmla_2d_elem(20, 4, 10, 1)
        a.fmla_2d_elem(21, 5, 10, 1)
        a.fmla_2d_elem(22, 4, 11, 0)
        a.fmla_2d_elem(23, 5, 11, 0)
        a.sub_imm(9, 9, 1)
        a.cbnz(9, f"cv4_j_{p_tag}")
        a.add_imm(5, 5, 32)
        a.add_imm(6, 6, 1)
        a.b(f"cv4_i_{p_tag}")

        a.label(f"cv4_done_{p_tag}")
        a.add_imm_any(10, 21, WS_SEFF_TMP)
        a.ldp_q_off(18, 19, 10, diag_disp)
        for s_i, (o0, o1) in enumerate(((16, 17), (20, 21), (22, 23))):
            a.mov_16b(0, 18)
            a.mov_16b(1, 19)
            a.fmla_2d(0, o0, 28)
            a.fmla_2d(1, o1, 28)
            a.fsub_2d(2, 0, 0)
            a.fsub_2d(3, 1, 1)
            a.fmax_2d(0, 0, 29)
            a.fmax_2d(1, 1, 29)
            a.fadd_2d(0, 0, 2)
            a.fadd_2d(1, 1, 3)
            a.fsqrt_2d(0, 0)
            a.fsqrt_2d(1, 1)
            a.stp_q_off(0, 1, 10, qout_disp + s_i * 32)

    a.label("cv4_sel_start")
    # Branchless 4-portfolio NEON .2d selection across all 3 scenarios (0 scalar branches!)
    a.add_imm_any(10, 21, WS_SEFF_TMP)
    a.ldp_q_off(16, 17, 10, 0)     # sum_u[0..1], sum_u[2..3]
    a.ldp_q_off(18, 19, 10, 32)    # sum_d[0..1], sum_d[2..3]
    a.fsub_2d(20, 16, 16)          # nan_su01
    a.fsub_2d(21, 17, 17)          # nan_su23
    a.fsub_2d(22, 18, 18)          # nan_sd01
    a.fsub_2d(23, 19, 19)          # nan_sd23
    a.fadd_2d(20, 20, 22)          # nan_sum01
    a.fadd_2d(21, 21, 23)          # nan_sum23
    a.fcmgt_2d(22, 16, 18)         # sgt01 = (sum_u > sum_d)
    a.fcmgt_2d(23, 17, 19)         # sgt23

    for s_i, (kb_o, sb_o) in enumerate(((WS_KB4_L, WS_CSB4_L), (WS_KB4_M, WS_CSB4_M), (WS_KB4_H, WS_CSB4_H))):
        a.ldp_q_off(0, 1, 10, 192 + s_i * 32)   # ku01, ku23
        a.ldp_q_off(2, 3, 10, 288 + s_i * 32)   # kd01, kd23
        a.fsub_2d(4, 0, 0)
        a.fsub_2d(5, 1, 1)
        a.fsub_2d(6, 2, 2)
        a.fsub_2d(7, 3, 3)
        a.fadd_2d(4, 4, 6)
        a.fadd_2d(5, 5, 7)
        a.fadd_2d(4, 4, 20)        # poison01 (0 if all 4 finite, NaN otherwise)
        a.fadd_2d(5, 5, 21)        # poison23
        a.fcmgt_2d(6, 0, 2)        # gt01 = (ku > kd)
        a.fcmgt_2d(7, 1, 3)        # gt23
        a.fcmeq_2d(8, 0, 2)        # eq01 = (ku == kd)
        a.fcmeq_2d(9, 1, 3)        # eq23
        a.and_16b(8, 8, 22)        # eq01 & sgt01
        a.and_16b(9, 9, 23)        # eq23 & sgt23
        a.orr_16b(6, 6, 8)         # pick_u01
        a.orr_16b(7, 7, 9)         # pick_u23
        a.mov_16b(8, 6)
        a.mov_16b(9, 7)
        a.bsl_16b(6, 0, 2)         # kb_sel01
        a.bsl_16b(7, 1, 3)         # kb_sel23
        a.bsl_16b(8, 16, 18)       # sb_sel01
        a.bsl_16b(9, 17, 19)       # sb_sel23
        a.fadd_2d(6, 6, 4)
        a.fadd_2d(7, 7, 5)
        a.fadd_2d(8, 8, 4)
        a.fadd_2d(9, 9, 5)
        a.add_imm_any(11, 21, kb_o)
        a.add_reg(11, 11, 23, lsl=5)
        a.stp_q_off(6, 7, 11, 0)
        a.add_imm_any(12, 21, sb_o)
        a.add_reg(12, 12, 23, lsl=5)
        a.stp_q_off(8, 9, 12, 0)

    a.label("cv4_bkt_next")
    a.add_reg(24, 24, 1)
    a.add_imm(25, 25, 16)
    a.add_imm(27, 27, 1)
    a.add_imm(23, 23, 1)
    a.b("cv4_bkt_lp")

    # ------------------------------------------------------------------
    # PART 2: 4-PORTFOLIO-PARALLEL NEON .2D CURVATURE INTER-BUCKET!
    # ------------------------------------------------------------------
    a.label("cv4_inter_simd")
    a.ldr_uoff(2, SP, 8, rn_is_sp=True)   # nb
    a.ldr_uoff(7, SP, 16, rn_is_sp=True)  # buckets
    a.add_imm_any(11, 21, WS_QRC4_TMP)    # store cap[3][4] here

    for s_i, (kb_o, sb_o) in enumerate(((WS_KB4_L, WS_CSB4_L), (WS_KB4_M, WS_CSB4_M), (WS_KB4_H, WS_CSB4_H))):
        a.ldr_uoff(6, 21, WS_GAMMA_SCEN)
        a.ldr_uoff(8, 21, WS_GAMMA_TOT)
        a.movz(9, s_i)
        a.mul(8, 9, 8)
        a.ldr_uoff(9, SP, 32, rn_is_sp=True)
        a.add_reg(8, 8, 9)
        a.add_reg(6, 6, 8, lsl=3)         # gamma_s

        a.add_imm_any(4, 21, kb_o)
        a.add_imm_any(5, 21, sb_o)
        a.movi_2d_zero(16)             # diag[0..1]
        a.movi_2d_zero(17)             # diag[2..3]
        a.movi_2d_zero(18)             # cross[0..1]
        a.movi_2d_zero(19)             # cross[2..3]

        a.movz(8, 0)                      # b = 0
        a.label(f"cv4_sb_{s_i}")
        a.cmp_reg(8, 2)
        a.b_cond("hs", f"cv4_sb_{s_i}_dn")
        a.add_reg(9, 4, 8, lsl=5)
        a.ldp_q_off(0, 1, 9, 0)
        a.fmla_2d(16, 0, 0)
        a.fmla_2d(17, 1, 1)
        a.add_reg(9, 7, 8, lsl=4)
        a.ldr_w_uoff(10, 9, 8)
        a.cbnz(10, f"cv4_sb_{s_i}_n")
        a.add_reg(9, 5, 8, lsl=5)
        a.ldp_q_off(0, 1, 9, 0)           # sb[b][0..3]
        a.fcmlt_2d_zero(12, 0)
        a.fcmlt_2d_zero(13, 1)
        a.mul(10, 8, 2)                   # b * nb
        a.add_imm(12, 8, 1)               # c = b + 1
        a.cmp_reg(12, 2)
        a.b_cond("hs", f"cv4_sb_{s_i}_n")
        a.label(f"cv4_sc_{s_i}")
        a.add_reg(13, 7, 12, lsl=4)
        a.ldr_w_uoff(14, 13, 8)
        a.cbnz(14, f"cv4_sc_{s_i}_n")
        a.add_reg(13, 5, 12, lsl=5)
        a.ldp_q_off(2, 3, 13, 0)          # sb[c][0..3]
        a.fcmlt_2d_zero(14, 2)
        a.fcmlt_2d_zero(15, 3)
        a.and_16b(14, 14, 12)
        a.and_16b(15, 15, 13)
        a.fmul_2d(2, 0, 2)
        a.fmul_2d(3, 1, 3)
        a.bic_16b(2, 2, 14)
        a.bic_16b(3, 3, 15)
        a.add_reg(15, 10, 12)
        a.ldr_d_reg_lsl3(6, 6, 15)        # gamma_s[b, c]
        a.fmla_2d_elem(18, 2, 6, 0)
        a.fmla_2d_elem(19, 3, 6, 0)
        a.label(f"cv4_sc_{s_i}_n")
        a.add_imm(12, 12, 1)
        a.cmp_reg(12, 2)
        a.b_cond("lo", f"cv4_sc_{s_i}")
        a.label(f"cv4_sb_{s_i}_n")
        a.add_imm(8, 8, 1)
        a.b(f"cv4_sb_{s_i}")

        a.label(f"cv4_sb_{s_i}_dn")
        a.fmla_2d(16, 18, 28)
        a.fmla_2d(17, 19, 28)
        a.fsub_2d(0, 16, 16)
        a.fsub_2d(1, 17, 17)
        a.fmax_2d(16, 16, 29)
        a.fmax_2d(17, 17, 29)
        a.fadd_2d(16, 16, 0)
        a.fadd_2d(17, 17, 1)
        a.fsqrt_2d(16, 16)
        a.fsqrt_2d(17, 17)
        a.stp_q_off(16, 17, 11, s_i * 32)

    # Scatter cap[0..2] into each active lane's rec + 64 + 2*n_rc*24 + r*24
    a.ldr_uoff(0, SP, 0, rn_is_sp=True)
    a.ldr_uoff(3, 21, WS_N_RC)
    a.movz(4, 48)
    a.movz(5, 64)
    a.madd(5, 3, 4, 5)
    a.movz(4, 24)
    a.madd(5, 0, 4, 5)                    # x5 = curv_field_off

    a.ldr_uoff(7, 21, WS_BATCH_REM)
    a.movz(8, 0)
    a.label("cv4_wr_lp")
    a.cmp_reg(8, 7)
    a.b_cond("hs", "cv4_epilogue")
    a.add_imm(9, 21, WS_LANE_RECS)
    a.ldr_reg_lsl3(9, 9, 8)
    a.add_reg(9, 9, 5)
    a.add_reg(10, 11, 8, lsl=3)
    a.ldr_d_uoff(0, 10, 0)
    a.ldr_d_uoff(1, 10, 32)
    a.ldr_d_uoff(2, 10, 64)
    a.str_d_uoff(0, 9, 0)
    a.str_d_uoff(1, 9, 8)
    a.str_d_uoff(2, 9, 16)
    a.add_imm(8, 8, 1)
    a.b("cv4_wr_lp")

    a.label("cv4_epilogue")
    a.add_imm(SP, SP, 96, rd_is_sp=True, rn_is_sp=True)
    a.ldp_post(27, 28, SP, 16)
    a.ldp_post(25, 26, SP, 16)
    a.ldp_post(23, 24, SP, 16)
    a.ldp_post(FP, LR, SP, 16)
    a.ret()


def emit_euler4_fast_rc(a: Asm) -> None:
    """fn_euler4_rc(x0=r, x1=is_vega, x2=best_s, x3=has_p0):
    4-PORTFOLIO-PARALLEL NEON .2D EULER ATTRIBUTION FAST PATH!

    Called when rem == 4, all 4 lanes share best_s, and no MAR21.4(5)(b)
    triggered in this batch. Reads L1-resident WS_BATCH_WS4_D/V and
    WS_*_SB4_ALL directly (zero DRAM port_data reloads, zero faddp inside
    the l-loop, 4x fewer euler_mean read-modify-writes!).
    """
    a.label("fn_euler4_rc")
    a.stp_pre(FP, LR, SP, -16)
    a.stp_pre(23, 24, SP, -16)
    a.stp_pre(25, 26, SP, -16)
    a.stp_pre(27, 28, SP, -16)
    a.sub_imm(SP, SP, 96, rd_is_sp=True, rn_is_sp=True)

    # Load RcDesc
    a.ldr_uoff(4, 21, WS_RC_DESCS)
    a.movz(5, 48)
    a.madd(4, 0, 5, 4)

    a.cbnz(1, "e4_set_v")
    a.ldr_w_uoff(5, 4, 0)    # boff
    a.ldr_w_uoff(6, 4, 4)    # nb
    a.ldr_w_uoff(7, 4, 8)    # roff
    a.ldr_uoff(8, 21, WS_D_BKTS)
    a.add_reg(8, 8, 5, lsl=4)
    a.ldr_uoff(9, 21, WS_D_RW)
    a.add_reg(9, 9, 7, lsl=3)
    a.add_imm(10, 21, WS_GD_OFF)
    a.ldr_reg_lsl3(10, 10, 0)
    a.add_imm_any(11, 21, WS_BATCH_WS4_D)
    a.add_reg(11, 11, 7, lsl=5)
    a.add_imm_any(12, 21, WS_D_SB4_ALL)
    a.add_reg(12, 12, 5, lsl=5)
    a.add_imm_any(13, 21, WS_D_KB4_ALL)
    a.movz(24, 96)
    a.madd(13, 5, 24, 13)          # kb4_rc_base (96 B/bkt)
    a.add_reg(13, 13, 2, lsl=5)    # + best_s * 32 -> kb4_rc_s (stride 96 B/bkt)
    a.ldr_uoff(14, 21, WS_EULER_D_MEAN)
    a.add_reg(14, 14, 7, lsl=3)
    a.ldr_uoff(15, 21, WS_EULER_D_P0)
    a.add_reg(15, 15, 7, lsl=3)
    a.movz(23, 64)
    a.movz(24, 24)
    a.madd(23, 0, 24, 23)  # rec offset for rc_delta[r, 0]
    a.b("e4_set_dn")

    a.label("e4_set_v")
    a.ldr_w_uoff(5, 4, 16)
    a.ldr_w_uoff(6, 4, 20)
    a.ldr_w_uoff(7, 4, 24)
    a.ldr_uoff(8, 21, WS_V_BKTS)
    a.add_reg(8, 8, 5, lsl=4)
    a.ldr_uoff(9, 21, WS_V_RW)
    a.add_reg(9, 9, 7, lsl=3)
    a.add_imm(10, 21, WS_GV_OFF)
    a.ldr_reg_lsl3(10, 10, 0)
    a.ldr_uoff(11, 21, WS_GD_TOT)
    a.add_reg(10, 10, 11)
    a.add_imm_any(11, 21, WS_BATCH_WS4_V)
    a.add_reg(11, 11, 7, lsl=5)
    a.add_imm_any(12, 21, WS_V_SB4_ALL)
    a.add_reg(12, 12, 5, lsl=5)
    a.add_imm_any(13, 21, WS_V_KB4_ALL)
    a.movz(24, 96)
    a.madd(13, 5, 24, 13)
    a.add_reg(13, 13, 2, lsl=5)    # kb4_rc_s (stride 96 B/bkt)
    a.ldr_uoff(14, 21, WS_EULER_V_MEAN)
    a.add_reg(14, 14, 7, lsl=3)
    a.ldr_uoff(15, 21, WS_EULER_V_P0)
    a.add_reg(15, 15, 7, lsl=3)
    a.ldr_uoff(23, 21, WS_N_RC)
    a.movz(24, 24)
    a.mul(23, 23, 24)
    a.add_imm(23, 23, 64)
    a.madd(23, 0, 24, 23)  # rec offset for rc_vega[r, 0]

    a.label("e4_set_dn")
    a.cbz(6, "e4_epilogue")

    # Load cap[0..3] for best_s (x2) and compute inv_cap4 = (cap > 0 ? 1/cap : 0) in NEON!
    a.add_reg(23, 23, 2, lsl=3)  # rec offset for rc_*[r, best_s]
    a.ldr_uoff(24, 21, WS_LANE_RECS + 0)
    a.ldr_uoff(25, 21, WS_LANE_RECS + 8)
    a.ldr_uoff(26, 21, WS_LANE_RECS + 16)
    a.ldr_uoff(27, 21, WS_LANE_RECS + 24)
    a.add_reg(24, 24, 23)
    a.add_reg(25, 25, 23)
    a.add_reg(26, 26, 23)
    a.add_reg(27, 27, 23)
    a.ldr_d_uoff(0, 24, 0)
    a.ldr_d_uoff(1, 25, 0)
    a.ldr_d_uoff(2, 26, 0)
    a.ldr_d_uoff(3, 27, 0)
    a.zip1_2d(24, 0, 1)          # cap01
    a.zip1_2d(25, 2, 3)          # cap23
    a.fcmgt_2d_zero(26, 24)      # mask(cap01 > 0)
    a.fcmgt_2d_zero(27, 25)      # mask(cap23 > 0)
    a.ldr_f64_const(0, 1.0)
    a.dup_2d_d0(0, 0)
    # Safe divide: replace <=0 lanes with 1.0 before fdiv, then mask out!
    a.mov_16b(1, 26)
    a.bsl_16b(1, 24, 0)
    a.mov_16b(2, 27)
    a.bsl_16b(2, 25, 0)
    a.fdiv_2d(24, 0, 1)
    a.fdiv_2d(25, 0, 2)
    a.and_16b(24, 24, 26)        # v24 = inv_cap[0..1] (0 if cap==0)
    a.and_16b(25, 25, 27)        # v25 = inv_cap[2..3] (0 if cap==0)

    # Save pointers on stack:
    # [sp+0]=nb, [sp+8]=buckets, [sp+16]=rw_base, [sp+24]=ws4_rc, [sp+32]=kbo4_rc,
    # [sp+40]=mean_dst, [sp+48]=p0_dst, [sp+56]=has_p0, [sp+64]=rho_scen_s
    a.str_uoff(6, SP, 0, rn_is_sp=True)
    a.str_uoff(8, SP, 8, rn_is_sp=True)
    a.str_uoff(9, SP, 16, rn_is_sp=True)
    a.str_uoff(11, SP, 24, rn_is_sp=True)
    a.str_uoff(13, SP, 32, rn_is_sp=True)
    a.str_uoff(14, SP, 40, rn_is_sp=True)
    a.str_uoff(15, SP, 48, rn_is_sp=True)
    a.str_uoff(3, SP, 56, rn_is_sp=True)

    a.ldr_uoff(23, 21, WS_RHO_SCEN)
    a.ldr_uoff(24, 21, WS_RHO_TOT)
    a.mul(24, 2, 24)
    a.add_reg(23, 23, 24, lsl=3)
    a.str_uoff(23, SP, 64, rn_is_sp=True)

    # Compute gb4[0..nb-1][0..3] in NEON .2d!
    a.ldr_uoff(23, 21, WS_GAMMA_SCEN)
    a.ldr_uoff(24, 21, WS_GAMMA_TOT)
    a.mul(24, 2, 24)
    a.add_reg(24, 24, 10)
    a.add_reg(23, 23, 24, lsl=3)     # gamma_s
    a.add_imm_any(24, 21, WS_GB4_EULER)
    a.movz(25, 0)                    # b = 0
    a.label("e4_gb_b")
    a.cmp_reg(25, 6)
    a.b_cond("hs", "e4_gb_dn")
    a.movi_2d_zero(16)
    a.movi_2d_zero(17)
    a.add_reg(26, 8, 25, lsl=4)
    a.ldr_w_uoff(27, 26, 8)
    a.cbnz(27, "e4_gb_st")
    a.mul(26, 25, 6)                 # b * nb
    a.movz(27, 0)                    # c = 0
    a.label("e4_gb_c")
    a.cmp_reg(27, 25)
    a.b_cond("eq", "e4_gb_cn")
    a.add_reg(28, 8, 27, lsl=4)
    a.ldr_w_uoff(0, 28, 8)
    a.cbnz(0, "e4_gb_cn")
    a.add_reg(28, 26, 27)
    a.ldr_d_reg_lsl3(2, 23, 28)      # gamma_s[b, c]
    a.add_reg(28, 12, 27, lsl=5)
    a.ldp_q_off(0, 1, 28, 0)         # sb4[c][0..3]
    a.fmla_2d_elem(16, 0, 2, 0)
    a.fmla_2d_elem(17, 1, 2, 0)
    a.label("e4_gb_cn")
    a.add_imm(27, 27, 1)
    a.cmp_reg(27, 6)
    a.b_cond("lo", "e4_gb_c")
    a.label("e4_gb_st")
    a.add_reg(28, 24, 25, lsl=5)
    a.stp_q_off(16, 17, 28, 0)
    a.add_imm(25, 25, 1)
    a.b("e4_gb_b")
    a.label("e4_gb_dn")

    # Loop over buckets b = 0..nb-1:
    # Keep v24, v25 = inv_cap[0..3]!
    a.movz(23, 0)  # b
    a.movz(24, 0)  # rf_off
    a.label("e4_bkt_lp")
    a.ldr_uoff(0, SP, 0, rn_is_sp=True)
    a.cmp_reg(23, 0)
    a.b_cond("hs", "e4_epilogue")

    a.ldr_uoff(1, SP, 8, rn_is_sp=True)
    a.add_reg(1, 1, 23, lsl=4)
    a.ldr_w_uoff(2, 1, 4)    # m
    a.ldr_w_uoff(3, 1, 8)    # flags
    a.ldr_w_uoff(4, 1, 12)   # rho_off

    a.ldr_uoff(5, SP, 16, rn_is_sp=True)
    a.add_reg(5, 5, 24, lsl=3)   # rw_b
    a.ldr_uoff(6, SP, 40, rn_is_sp=True)
    a.add_reg(6, 6, 24, lsl=3)   # mean_b
    a.ldr_uoff(7, SP, 48, rn_is_sp=True)
    a.add_reg(7, 7, 24, lsl=3)   # p0_b
    a.ldr_uoff(8, SP, 56, rn_is_sp=True)  # has_p0
    a.ldr_uoff(25, SP, 24, rn_is_sp=True)
    a.add_reg(25, 25, 24, lsl=5) # x25 = ws4_b

    a.cbz(3, "e4_std_bkt")
    # OTHER_BUCKET: 4-lane branchless NEON sign * kb4_s[b] * inv_cap4 * rw[k]
    a.ldr_uoff(9, SP, 32, rn_is_sp=True)
    a.movz(10, 96)
    a.madd(9, 23, 10, 9)
    a.ldp_q_off(26, 27, 9, 0)    # kb4_s[b][0..3]
    a.fmul_2d(26, 26, 24)        # kb * inv_cap[0..1]
    a.fmul_2d(27, 27, 25)        # kb * inv_cap[2..3]
    a.fneg_2d(28, 26)
    a.fneg_2d(29, 27)
    a.movi_2d_zero(30)
    a.movz(10, 0)
    a.label("e4_oth_lp")
    a.cmp_reg(10, 2)
    a.b_cond("hs", "e4_bkt_next")
    a.add_reg(11, 25, 10, lsl=5)
    a.ldp_q_off(0, 1, 11, 0)     # ws4[k][0..3]
    a.fcmgt_2d_zero(2, 0)
    a.fcmgt_2d_zero(3, 1)
    a.fcmlt_2d_zero(4, 0)
    a.fcmlt_2d_zero(5, 1)
    a.bsl_16b(2, 26, 30)         # >0 ? +kbo*inv : 0
    a.bsl_16b(3, 27, 30)
    a.bsl_16b(4, 28, 2)          # <0 ? -kbo*inv : prev
    a.bsl_16b(5, 29, 3)
    a.ldr_d_reg_lsl3(6, 5, 10)   # rw[k]
    a.fmul_2d_elem(4, 4, 6, 0)
    a.fmul_2d_elem(5, 5, 6, 0)
    a.cbz(8, "e4_oth_np0")
    a.str_d_reg_lsl3(4, 7, 10)   # lane 0 -> p0
    a.label("e4_oth_np0")
    a.fadd_2d(4, 4, 5)
    a.faddp_d(4, 4)
    a.ldr_d_reg_lsl3(6, 6, 10)
    a.fadd_d(6, 6, 4)
    a.str_d_reg_lsl3(6, 6, 10)
    a.add_imm(10, 10, 1)
    a.b("e4_oth_lp")

    # ------------------------------------------------------------------
    # STANDARD BUCKET: 4-ROW x 2-COL UNROLLED 4-PORTFOLIO NEON .2D MATVEC!
    # v26,v27 = gb4[b][0..3]; v28,v29 = mask(kb4[b] > 0) for exact floored Euler!
    # 8 independent accumulators (v16..v23) halve ws4 loads & eliminate FMA stalls!
    # ------------------------------------------------------------------
    a.label("e4_std_bkt")
    a.add_imm_any(9, 21, WS_GB4_EULER)
    a.add_reg(9, 9, 23, lsl=5)
    a.ldp_q_off(26, 27, 9, 0)    # gb4[b][0..3]
    a.ldr_uoff(9, SP, 32, rn_is_sp=True)
    a.movz(10, 96)
    a.madd(9, 23, 10, 9)
    a.ldp_q_off(0, 1, 9, 0)      # kb4_s[b][0..3]
    a.fcmgt_2d_zero(28, 0)       # v28 = mask(kb01 > 0)
    a.fcmgt_2d_zero(29, 1)       # v29 = mask(kb23 > 0)
    # Fast path for single-RF buckets (m == 1, e.g. all 6 FX buckets): R*ws = ws directly!
    a.cmp_imm(2, 1)
    a.b_cond("ne", "e4_std_multi")
    a.ldp_q_off(16, 17, 25, 0)   # ws4[0]
    a.and_16b(16, 16, 28)
    a.and_16b(17, 17, 29)
    a.fadd_2d(16, 16, 26)
    a.fadd_2d(17, 17, 27)
    a.ldr_d_uoff(6, 5, 0)        # rw[0]
    a.fmul_2d(16, 16, 24)
    a.fmul_2d(17, 17, 25)
    a.fmul_2d_elem(16, 16, 6, 0)
    a.fmul_2d_elem(17, 17, 6, 0)
    a.cbz(8, "e4_m1_np0")
    a.str_d_uoff(16, 7, 0)
    a.label("e4_m1_np0")
    a.fadd_2d(16, 16, 17)
    a.faddp_d(16, 16)
    a.ldr_d_uoff(1, 6, 0)
    a.fadd_d(1, 1, 16)
    a.str_d_uoff(1, 6, 0)
    a.b("e4_bkt_next")

    a.label("e4_std_multi")
    a.ldr_uoff(9, SP, 64, rn_is_sp=True)
    a.add_reg(9, 9, 4, lsl=3)    # x9 = rho_s_b
    a.lsl_imm(11, 2, 3)          # row_stride = m * 8
    a.movz(10, 0)                # k = 0

    a.cmp_imm(2, 4)
    a.b_cond("lo", "e4_k2_chk")
    a.label("e4_k4_lp")
    a.mul(12, 10, 11)
    a.add_reg(12, 9, 12)         # row0
    a.add_reg(13, 12, 11)        # row1
    a.add_reg(0, 13, 11)         # row2
    a.add_reg(1, 0, 11)          # row3
    a.mov_reg(14, 25)            # ws4 ptr
    a.mov_reg(15, 2)             # l_rem = m (>= 4 guaranteed here!)
    for vr in (16, 17, 18, 19, 20, 21, 22, 23):
        a.movi_2d_zero(vr)

    # 1-branch bottom-tested 4-col x 4-row inner loop (m >= 4 guaranteed!)
    a.label("e4_l4_4_lp")
    # 4 columns x 4 rows: ldp q fetches 4 row elements per load instruction!
    a.ldp_q_post(4, 8, 12, 32)   # row0[l..l+3]
    a.ldp_q_post(5, 9, 13, 32)   # row1[l..l+3]
    a.ldp_q_post(6, 10, 0, 32)   # row2[l..l+3]
    a.ldp_q_post(7, 11, 1, 32)   # row3[l..l+3]
    a.ldp_q_post(0, 1, 14, 32)   # ws4[l]
    a.ldp_q_post(2, 3, 14, 32)   # ws4[l+1]
    a.fmla_2d_elem(16, 0, 4, 0)
    a.fmla_2d_elem(17, 1, 4, 0)
    a.fmla_2d_elem(18, 0, 5, 0)
    a.fmla_2d_elem(19, 1, 5, 0)
    a.fmla_2d_elem(20, 0, 6, 0)
    a.fmla_2d_elem(21, 1, 6, 0)
    a.fmla_2d_elem(22, 0, 7, 0)
    a.fmla_2d_elem(23, 1, 7, 0)
    a.fmla_2d_elem(16, 2, 4, 1)
    a.fmla_2d_elem(17, 3, 4, 1)
    a.fmla_2d_elem(18, 2, 5, 1)
    a.fmla_2d_elem(19, 3, 5, 1)
    a.fmla_2d_elem(20, 2, 6, 1)
    a.fmla_2d_elem(21, 3, 6, 1)
    a.fmla_2d_elem(22, 2, 7, 1)
    a.fmla_2d_elem(23, 3, 7, 1)
    a.ldp_q_post(0, 1, 14, 32)   # ws4[l+2]
    a.ldp_q_post(2, 3, 14, 32)   # ws4[l+3]
    a.fmla_2d_elem(16, 0, 8, 0)
    a.fmla_2d_elem(17, 1, 8, 0)
    a.fmla_2d_elem(18, 0, 9, 0)
    a.fmla_2d_elem(19, 1, 9, 0)
    a.fmla_2d_elem(20, 0, 10, 0)
    a.fmla_2d_elem(21, 1, 10, 0)
    a.fmla_2d_elem(22, 0, 11, 0)
    a.fmla_2d_elem(23, 1, 11, 0)
    a.fmla_2d_elem(16, 2, 8, 1)
    a.fmla_2d_elem(17, 3, 8, 1)
    a.fmla_2d_elem(18, 2, 9, 1)
    a.fmla_2d_elem(19, 3, 9, 1)
    a.fmla_2d_elem(20, 2, 10, 1)
    a.fmla_2d_elem(21, 3, 10, 1)
    a.fmla_2d_elem(22, 2, 11, 1)
    a.fmla_2d_elem(23, 3, 11, 1)
    a.sub_imm(15, 15, 4)
    a.cmp_imm(15, 4)
    a.b_cond("hs", "e4_l4_4_lp")

    # Remainder < 4: at most one 2-col step!
    a.cmp_imm(15, 2)
    a.b_cond("lo", "e4_l1_4_chk")
    a.ldp_q_post(0, 1, 14, 32)   # ws4[l]
    a.ldp_q_post(2, 3, 14, 32)   # ws4[l+1]
    a.ldr_q_post(4, 12, 16)      # row0[l, l+1]
    a.ldr_q_post(5, 13, 16)      # row1[l, l+1]
    a.ldr_q_post(6, 0, 16)       # row2[l, l+1]
    a.ldr_q_post(7, 1, 16)       # row3[l, l+1]
    a.fmla_2d_elem(16, 0, 4, 0)
    a.fmla_2d_elem(17, 1, 4, 0)
    a.fmla_2d_elem(18, 0, 5, 0)
    a.fmla_2d_elem(19, 1, 5, 0)
    a.fmla_2d_elem(20, 0, 6, 0)
    a.fmla_2d_elem(21, 1, 6, 0)
    a.fmla_2d_elem(22, 0, 7, 0)
    a.fmla_2d_elem(23, 1, 7, 0)
    a.fmla_2d_elem(16, 2, 4, 1)
    a.fmla_2d_elem(17, 3, 4, 1)
    a.fmla_2d_elem(18, 2, 5, 1)
    a.fmla_2d_elem(19, 3, 5, 1)
    a.fmla_2d_elem(20, 2, 6, 1)
    a.fmla_2d_elem(21, 3, 6, 1)
    a.fmla_2d_elem(22, 2, 7, 1)
    a.fmla_2d_elem(23, 3, 7, 1)
    a.sub_imm(15, 15, 2)

    a.label("e4_l1_4_chk")
    a.cbz(15, "e4_k4_st")
    a.ldp_q_off(0, 1, 14, 0)
    a.ldr_d_uoff(4, 12, 0)
    a.ldr_d_uoff(5, 13, 0)
    a.ldr_d_uoff(6, 0, 0)
    a.ldr_d_uoff(7, 1, 0)
    a.fmla_2d_elem(16, 0, 4, 0)
    a.fmla_2d_elem(17, 1, 4, 0)
    a.fmla_2d_elem(18, 0, 5, 0)
    a.fmla_2d_elem(19, 1, 5, 0)
    a.fmla_2d_elem(20, 0, 6, 0)
    a.fmla_2d_elem(21, 1, 6, 0)
    a.fmla_2d_elem(22, 0, 7, 0)
    a.fmla_2d_elem(23, 1, 7, 0)

    a.label("e4_k4_st")
    for r0, r1 in ((16, 17), (18, 19), (20, 21), (22, 23)):
        a.and_16b(r0, r0, 28)
        a.and_16b(r1, r1, 29)
        a.fadd_2d(r0, r0, 26)
        a.fadd_2d(r1, r1, 27)
    a.add_reg(12, 5, 10, lsl=3)
    a.ldp_q_off(6, 7, 12, 0)     # v6=(rw_k, rw_{k+1}), v7=(rw_{k+2}, rw_{k+3})
    for r0, r1, rv, lane in ((16, 17, 6, 0), (18, 19, 6, 1), (20, 21, 7, 0), (22, 23, 7, 1)):
        a.fmul_2d(r0, r0, 24)
        a.fmul_2d(r1, r1, 25)
        a.fmul_2d_elem(r0, r0, rv, lane)
        a.fmul_2d_elem(r1, r1, rv, lane)
    a.cbz(8, "e4_k4_np0")
    a.ins_d_d(0, 0, 16, 0)
    a.ins_d_d(0, 1, 18, 0)
    a.ins_d_d(1, 0, 20, 0)
    a.ins_d_d(1, 1, 22, 0)
    a.add_reg(13, 7, 10, lsl=3)
    a.stp_q_off(0, 1, 13, 0)
    a.label("e4_k4_np0")
    a.fadd_2d(16, 16, 17)
    a.fadd_2d(18, 18, 19)
    a.fadd_2d(20, 20, 21)
    a.fadd_2d(22, 22, 23)
    a.faddp_d(16, 16)
    a.faddp_d(18, 18)
    a.faddp_d(20, 20)
    a.faddp_d(22, 22)
    a.ins_d_d(16, 1, 18, 0)
    a.ins_d_d(20, 1, 22, 0)
    a.add_reg(13, 6, 10, lsl=3)
    a.ldp_q_off(0, 1, 13, 0)
    a.fadd_2d(0, 0, 16)
    a.fadd_2d(1, 1, 20)
    a.stp_q_off(0, 1, 13, 0)
    a.add_imm(10, 10, 4)
    a.add_imm(12, 10, 4)
    a.cmp_reg(12, 2)
    a.b_cond("ls", "e4_k4_lp")

    a.label("e4_k2_chk")
    a.add_imm(12, 10, 2)
    a.cmp_reg(12, 2)
    a.b_cond("hi", "e4_k1_chk")
    a.mul(12, 10, 11)
    a.add_reg(12, 9, 12)         # row0
    a.add_reg(13, 12, 11)        # row1
    a.mov_reg(14, 25)            # ws4 ptr
    a.mov_reg(15, 2)             # l_rem = m (>= 2 guaranteed here!)
    a.movi_2d_zero(16)           # acc0_01 = 0 (masked by kb>0 then + gb4)
    a.movi_2d_zero(17)
    a.movi_2d_zero(18)
    a.movi_2d_zero(19)

    a.label("e4_l2_lp")
    a.ldp_q_post(0, 1, 14, 32)   # ws4[l]
    a.ldp_q_post(2, 3, 14, 32)   # ws4[l+1]
    a.ldr_q_post(4, 12, 16)      # row0[l, l+1]
    a.ldr_q_post(5, 13, 16)      # row1[l, l+1]
    a.fmla_2d_elem(16, 0, 4, 0)
    a.fmla_2d_elem(17, 1, 4, 0)
    a.fmla_2d_elem(16, 2, 4, 1)
    a.fmla_2d_elem(17, 3, 4, 1)
    a.fmla_2d_elem(18, 0, 5, 0)
    a.fmla_2d_elem(19, 1, 5, 0)
    a.fmla_2d_elem(18, 2, 5, 1)
    a.fmla_2d_elem(19, 3, 5, 1)
    a.sub_imm(15, 15, 2)
    a.cmp_imm(15, 2)
    a.b_cond("hs", "e4_l2_lp")

    a.label("e4_l1_chk")
    a.cbz(15, "e4_k2_st")
    a.ldp_q_off(0, 1, 14, 0)
    a.ldr_d_uoff(4, 12, 0)
    a.ldr_d_uoff(5, 13, 0)
    a.fmla_2d_elem(16, 0, 4, 0)
    a.fmla_2d_elem(17, 1, 4, 0)
    a.fmla_2d_elem(18, 0, 5, 0)
    a.fmla_2d_elem(19, 1, 5, 0)

    a.label("e4_k2_st")
    # Apply floored-bucket mask (kb <= 0 -> R*WS = 0) before adding gb4!
    a.and_16b(16, 16, 28)
    a.and_16b(17, 17, 29)
    a.and_16b(18, 18, 28)
    a.and_16b(19, 19, 29)
    a.fadd_2d(16, 16, 26)
    a.fadd_2d(17, 17, 27)
    a.fadd_2d(18, 18, 26)
    a.fadd_2d(19, 19, 27)
    a.add_reg(12, 5, 10, lsl=3)
    a.ldr_q_uoff(6, 12, 0)       # (rw_k, rw_{k+1})
    a.fmul_2d(16, 16, 24)
    a.fmul_2d(17, 17, 25)
    a.fmul_2d(18, 18, 24)
    a.fmul_2d(19, 19, 25)
    a.fmul_2d_elem(16, 16, 6, 0)
    a.fmul_2d_elem(17, 17, 6, 0)
    a.fmul_2d_elem(18, 18, 6, 1)
    a.fmul_2d_elem(19, 19, 6, 1)
    a.cbz(8, "e4_k2_np0")
    a.ins_d_d(0, 0, 16, 0)
    a.ins_d_d(0, 1, 18, 0)
    a.add_reg(13, 7, 10, lsl=3)
    a.str_q_uoff(0, 13, 0)
    a.label("e4_k2_np0")
    a.fadd_2d(16, 16, 17)
    a.fadd_2d(18, 18, 19)
    a.faddp_d(16, 16)
    a.faddp_d(18, 18)
    a.ins_d_d(16, 1, 18, 0)
    a.add_reg(13, 6, 10, lsl=3)
    a.ldr_q_uoff(1, 13, 0)
    a.fadd_2d(1, 1, 16)
    a.str_q_uoff(1, 13, 0)
    a.add_imm(10, 10, 2)

    # Odd final row k = m - 1
    a.label("e4_k1_chk")
    a.cmp_reg(10, 2)
    a.b_cond("hs", "e4_bkt_next")
    a.mul(12, 10, 11)
    a.add_reg(12, 9, 12)
    a.mov_reg(14, 25)
    a.mov_reg(15, 2)
    a.movi_2d_zero(16)
    a.movi_2d_zero(17)
    a.cbz(15, "e4_s_st")
    a.label("e4_s_lp")
    a.ldp_q_post(0, 1, 14, 32)
    a.ldr_d_post(4, 12, 8)
    a.fmla_2d_elem(16, 0, 4, 0)
    a.fmla_2d_elem(17, 1, 4, 0)
    a.subs_imm(15, 15, 1)
    a.b_cond("ne", "e4_s_lp")
    a.label("e4_s_st")
    a.and_16b(16, 16, 28)
    a.and_16b(17, 17, 29)
    a.fadd_2d(16, 16, 26)
    a.fadd_2d(17, 17, 27)
    a.ldr_d_reg_lsl3(6, 5, 10)
    a.fmul_2d(16, 16, 24)
    a.fmul_2d(17, 17, 25)
    a.fmul_2d_elem(16, 16, 6, 0)
    a.fmul_2d_elem(17, 17, 6, 0)
    a.cbz(8, "e4_s_np0")
    a.str_d_reg_lsl3(16, 7, 10)
    a.label("e4_s_np0")
    a.fadd_2d(16, 16, 17)
    a.faddp_d(16, 16)
    a.ldr_d_reg_lsl3(1, 6, 10)
    a.fadd_d(1, 1, 16)
    a.str_d_reg_lsl3(1, 6, 10)

    a.label("e4_bkt_next")
    a.add_reg(24, 24, 2)
    a.add_imm(23, 23, 1)
    a.b("e4_bkt_lp")

    a.label("e4_epilogue")
    a.add_imm(SP, SP, 96, rd_is_sp=True, rn_is_sp=True)
    a.ldp_post(27, 28, SP, 16)
    a.ldp_post(25, 26, SP, 16)
    a.ldp_post(23, 24, SP, 16)
    a.ldp_post(FP, LR, SP, 16)
    a.ret()


def emit_euler_single_rc(a: Asm) -> None:
    """Per-lane Euler fallback for mixed-scenario, tail (<4), or MAR21.4(5)(b) batches.
    Reads L1-hot WS_*_SB4_ALL / WS_*_KBO4_ALL when used_alt == 0, and cold
    WS_*_KB_SAVE / WS_*_SEFF_SAVE when MAR21.4(5)(b) is active!
    """
    a.label("fn_euler_rc")
    a.fcmp_d_zero(0)
    a.b_cond("le", "eu_fast_ret")

    a.stp_pre(FP, LR, SP, -16)
    a.stp_pre(23, 24, SP, -16)
    a.stp_pre(25, 26, SP, -16)
    a.stp_pre(27, 28, SP, -16)
    a.sub_imm(SP, SP, 112, rd_is_sp=True, rn_is_sp=True)

    a.ldr_f64_const(1, 1.0)
    a.fdiv_d(1, 1, 0)
    a.fmov_x_d(5, 1)
    a.str_uoff(5, SP, 0, rn_is_sp=True)    # inv_cap bits
    a.str_uoff(4, SP, 8, rn_is_sp=True)    # is_p0
    a.str_uoff(3, SP, 16, rn_is_sp=True)   # best_s
    a.str_uoff(0, SP, 80, rn_is_sp=True)   # lane

    a.ldr_uoff(6, 21, WS_RC_DESCS)
    a.movz(7, 48)
    a.madd(6, 1, 7, 6)

    a.lsl_imm(7, 0, 4)
    a.add_reg(7, 7, 1)                     # slot = lane*16 + r
    a.movz(8, 3)
    a.madd(8, 7, 8, 3)                     # slot3

    a.add_imm(9, 21, WS_LANE_PTRS)
    a.ldr_reg_lsl3(9, 9, 0)

    a.cbnz(2, "eu_setup_v")
    a.ldr_w_uoff(10, 6, 0)
    a.ldr_w_uoff(11, 6, 4)
    a.ldr_w_uoff(12, 6, 8)
    a.ldr_uoff(13, 21, WS_D_BKTS)
    a.add_reg(13, 13, 10, lsl=4)
    a.ldr_uoff(14, 21, WS_D_RW)
    a.add_reg(14, 14, 12, lsl=3)
    a.add_reg(15, 9, 12, lsl=3)
    a.add_imm(5, 21, WS_GD_OFF)
    a.ldr_reg_lsl3(5, 5, 1)
    a.ldr_uoff(23, 21, WS_EULER_D_MEAN)
    a.add_reg(23, 23, 12, lsl=3)
    a.ldr_uoff(24, 21, WS_EULER_D_P0)
    a.add_reg(24, 24, 12, lsl=3)
    a.mov_imm64(25, WS_D_KB_SAVE)
    a.mov_imm64(26, WS_D_SEFF_SAVE)
    a.mov_imm64(27, WS_D_SB4_ALL)
    a.mov_imm64(28, WS_D_ALT_SAVE)
    a.mov_imm64(6, WS_D_KB4_ALL)
    a.b("eu_setup_dn")

    a.label("eu_setup_v")
    a.ldr_w_uoff(10, 6, 16)
    a.ldr_w_uoff(11, 6, 20)
    a.ldr_w_uoff(12, 6, 24)
    a.ldr_uoff(13, 21, WS_V_BKTS)
    a.add_reg(13, 13, 10, lsl=4)
    a.ldr_uoff(14, 21, WS_V_RW)
    a.add_reg(14, 14, 12, lsl=3)
    a.ldr_uoff(5, 21, WS_TOT_D_RF)
    a.add_reg(5, 5, 12)
    a.add_reg(15, 9, 5, lsl=3)
    a.add_imm(5, 21, WS_GV_OFF)
    a.ldr_reg_lsl3(5, 5, 1)
    a.ldr_uoff(6, 21, WS_GD_TOT)
    a.add_reg(5, 5, 6)
    a.ldr_uoff(23, 21, WS_EULER_V_MEAN)
    a.add_reg(23, 23, 12, lsl=3)
    a.ldr_uoff(24, 21, WS_EULER_V_P0)
    a.add_reg(24, 24, 12, lsl=3)
    a.mov_imm64(25, WS_V_KB_SAVE)
    a.mov_imm64(26, WS_V_SEFF_SAVE)
    a.mov_imm64(27, WS_V_SB4_ALL)
    a.mov_imm64(28, WS_V_ALT_SAVE)
    a.mov_imm64(6, WS_V_KB4_ALL)

    a.label("eu_setup_dn")
    a.cbz(11, "eu_epilogue")
    a.add_reg(25, 21, 25)
    a.add_reg(25, 25, 8, lsl=9)    # x25 = cold kb[b] (valid when used_alt != 0)
    a.add_reg(26, 21, 26)
    a.add_reg(26, 26, 8, lsl=9)    # x26 = cold seff[b] (valid when used_alt != 0)
    a.add_reg(27, 21, 27)
    a.add_reg(27, 27, 10, lsl=5)
    a.add_reg(27, 27, 0, lsl=3)    # x27 = sb4[b_glob][lane] (stride 32!)
    a.add_reg(6, 21, 6)
    a.movz(9, 96)
    a.madd(6, 10, 9, 6)            # + b_glob * 96
    a.add_reg(6, 6, 3, lsl=5)      # + best_s * 32
    a.add_reg(6, 6, 0, lsl=3)      # x6 = kb4[b_glob][best_s][lane] (stride 96!)
    a.str_uoff(6, SP, 88, rn_is_sp=True)

    a.add_reg(28, 21, 28)
    a.add_reg(28, 28, 7, lsl=2)
    a.ldr_w_uoff(28, 28, 0)
    a.movz(6, 1)
    a.lsl_reg(6, 6, 3)
    a.and_reg(28, 28, 6)           # x28 = used_alt

    # If used_alt == 0, unpack sb4[b][lane] into contiguous WS_SEFF_TMP and point x26 there!
    a.cbnz(28, "eu_seff_ready")
    a.add_imm_any(26, 21, WS_SEFF_TMP)
    a.movz(6, 0)
    a.mov_reg(7, 27)
    a.label("eu_cpsb")
    a.cmp_reg(6, 11)
    a.b_cond("hs", "eu_seff_ready")
    a.ldr_d_uoff(0, 7, 0)
    a.str_d_reg_lsl3(0, 26, 6)
    a.add_imm(7, 7, 32)
    a.add_imm(6, 6, 1)
    a.b("eu_cpsb")

    a.label("eu_seff_ready")
    a.str_uoff(11, SP, 24, rn_is_sp=True)
    a.str_uoff(13, SP, 32, rn_is_sp=True)
    a.str_uoff(14, SP, 40, rn_is_sp=True)
    a.str_uoff(15, SP, 48, rn_is_sp=True)
    a.str_uoff(23, SP, 56, rn_is_sp=True)
    a.str_uoff(24, SP, 64, rn_is_sp=True)

    a.ldr_uoff(6, 21, WS_RHO_SCEN)
    a.ldr_uoff(7, 21, WS_RHO_TOT)
    a.mul(7, 3, 7)
    a.add_reg(6, 6, 7, lsl=3)
    a.str_uoff(6, SP, 72, rn_is_sp=True)

    # Compute gb[0..nb-1]
    a.ldr_uoff(6, 21, WS_GAMMA_SCEN)
    a.ldr_uoff(7, 21, WS_GAMMA_TOT)
    a.mul(7, 3, 7)
    a.add_reg(7, 7, 5)
    a.add_reg(6, 6, 7, lsl=3)
    a.add_imm_any(7, 21, WS_GB_EULER)
    a.movz(8, 0)
    a.label("eu_gb_b")
    a.cmp_reg(8, 11)
    a.b_cond("hs", "eu_gb_dn")
    a.fmov_d_x(0, XZR)
    a.add_reg(9, 13, 8, lsl=4)
    a.ldr_w_uoff(10, 9, 8)
    a.cbnz(10, "eu_gb_st")
    a.mul(12, 8, 11)
    a.movz(14, 0)
    a.label("eu_gb_c")
    a.cmp_reg(14, 8)
    a.b_cond("eq", "eu_gb_cn")
    a.add_reg(15, 13, 14, lsl=4)
    a.ldr_w_uoff(10, 15, 8)
    a.cbnz(10, "eu_gb_cn")
    a.add_reg(15, 12, 14)
    a.ldr_d_reg_lsl3(1, 6, 15)
    a.ldr_d_reg_lsl3(2, 26, 14)
    a.fmadd_d(0, 1, 2, 0)
    a.label("eu_gb_cn")
    a.add_imm(14, 14, 1)
    a.cmp_reg(14, 11)
    a.b_cond("lo", "eu_gb_c")
    a.label("eu_gb_st")
    a.str_d_reg_lsl3(0, 7, 8)
    a.add_imm(8, 8, 1)
    a.b("eu_gb_b")
    a.label("eu_gb_dn")

    a.movz(23, 0)
    a.movz(24, 0)
    a.label("eu_bkt_lp")
    a.ldr_uoff(0, SP, 24, rn_is_sp=True)
    a.cmp_reg(23, 0)
    a.b_cond("hs", "eu_epilogue")

    a.ldr_uoff(1, SP, 32, rn_is_sp=True)
    a.add_reg(1, 1, 23, lsl=4)
    a.ldr_w_uoff(2, 1, 4)
    a.ldr_w_uoff(3, 1, 8)
    a.ldr_w_uoff(4, 1, 12)

    a.ldr_uoff(5, SP, 40, rn_is_sp=True)
    a.ldr_uoff(6, SP, 48, rn_is_sp=True)
    a.add_reg(5, 5, 24, lsl=3)
    a.add_reg(6, 6, 24, lsl=3)
    a.add_imm_any(7, 21, WS_WS_EULER)
    a.mov_reg(8, 2)
    a.cmp_imm(8, 2)
    a.b_cond("lo", "eu_ws1")
    a.label("eu_ws2")
    a.ldr_q_post(0, 5, 16)
    a.ldr_q_post(1, 6, 16)
    a.fmul_2d(0, 0, 1)
    a.str_q_post(0, 7, 16)
    a.sub_imm(8, 8, 2)
    a.cmp_imm(8, 2)
    a.b_cond("hs", "eu_ws2")
    a.label("eu_ws1")
    a.cbz(8, "eu_ws_dn")
    a.ldr_d_post(0, 5, 8)
    a.ldr_d_post(1, 6, 8)
    a.fmul_d(0, 0, 1)
    a.str_d_post(0, 7, 8)
    a.label("eu_ws_dn")

    a.ldr_uoff(5, SP, 40, rn_is_sp=True)
    a.add_reg(5, 5, 24, lsl=3)
    a.ldr_uoff(6, SP, 56, rn_is_sp=True)
    a.add_reg(6, 6, 24, lsl=3)
    a.ldr_uoff(7, SP, 64, rn_is_sp=True)
    a.add_reg(7, 7, 24, lsl=3)
    a.ldr_uoff(8, SP, 8, rn_is_sp=True)
    a.ldr_uoff(9, SP, 0, rn_is_sp=True)
    a.fmov_d_x(24, 9)

    a.cbz(3, "eu_normal_bkt")
    # OTHER_BUCKET: read kb from kb4[b_glob][best_s][lane] (stride 96)!
    a.ldr_uoff(9, SP, 88, rn_is_sp=True)
    a.movz(10, 96)
    a.madd(9, 23, 10, 9)
    a.ldr_d_uoff(25, 9, 0)
    a.fmul_d(25, 25, 24)
    a.fneg_d(26, 25)
    a.fmov_d_x(27, XZR)
    a.add_imm_any(9, 21, WS_WS_EULER)
    a.movz(10, 0)
    a.label("eu_oth_lp")
    a.cmp_reg(10, 2)
    a.b_cond("hs", "eu_bkt_next")
    a.ldr_d_reg_lsl3(0, 9, 10)
    a.fcmp_d_zero(0)
    a.fcsel_d(1, 25, 27, "gt")
    a.fcsel_d(1, 26, 1, "lt")
    a.ldr_d_reg_lsl3(2, 5, 10)
    a.fmul_d(1, 1, 2)
    a.ldr_d_reg_lsl3(3, 6, 10)
    a.fadd_d(3, 3, 1)
    a.str_d_reg_lsl3(3, 6, 10)
    a.cbz(8, "eu_oth_np0")
    a.str_d_reg_lsl3(1, 7, 10)
    a.label("eu_oth_np0")
    a.add_imm(10, 10, 1)
    a.b("eu_oth_lp")

    a.label("eu_normal_bkt")
    a.add_imm_any(9, 21, WS_GB_EULER)
    a.ldr_d_reg_lsl3(26, 9, 23)
    a.fmov_d_d(25, 24)
    # Load kb_b from kb4[b_glob][best_s][lane] (stride 96)
    a.ldr_uoff(9, SP, 88, rn_is_sp=True)
    a.movz(10, 96)
    a.madd(9, 23, 10, 9)
    a.ldr_d_uoff(1, 9, 0)         # d1 = kb[b]
    a.cbz(28, "eu_chk_floor")
    # Clipped check: sb from sb4 (x27 stride 32)
    a.add_reg(9, 27, 23, lsl=5)
    a.ldr_d_uoff(0, 9, 0)
    a.fabs_d(2, 0)
    a.fcmp_d(2, 1)
    a.b_cond("le", "eu_chk_floor")
    a.fcmp_d_zero(1)
    a.b_cond("le", "eu_bkt_next")
    a.ldr_f64_const(3, 1.0)
    a.fneg_d(4, 3)
    a.fcmp_d_zero(0)
    a.fcsel_d(3, 3, 4, "gt")
    a.fmul_d(3, 3, 26)
    a.fdiv_d(3, 3, 1)
    a.ldr_f64_const(4, 1.0)
    a.fadd_d(3, 3, 4)
    a.fmul_d(25, 3, 24)
    a.fmov_d_x(26, XZR)
    a.b("eu_matvec")

    a.label("eu_chk_floor")
    a.fcmp_d_zero(1)
    a.b_cond("gt", "eu_matvec")
    # Floored intra-bucket quadratic (Q_b <= 0 -> K_b = 0): d(K_b^2)/d(WS) = 0; only gb[b]/cap!
    a.fmul_d(25, 26, 24)
    a.movz(10, 0)
    a.label("eu_floor_lp")
    a.cmp_reg(10, 2)
    a.b_cond("hs", "eu_bkt_next")
    a.ldr_d_reg_lsl3(1, 5, 10)
    a.fmul_d(1, 1, 25)
    a.ldr_d_reg_lsl3(2, 6, 10)
    a.fadd_d(2, 2, 1)
    a.str_d_reg_lsl3(2, 6, 10)
    a.cbz(8, "eu_floor_np0")
    a.str_d_reg_lsl3(1, 7, 10)
    a.label("eu_floor_np0")
    a.add_imm(10, 10, 1)
    a.b("eu_floor_lp")

    a.label("eu_matvec")
    a.ldr_uoff(9, SP, 72, rn_is_sp=True)
    a.add_reg(9, 9, 4, lsl=3)
    a.lsl_imm(11, 2, 3)
    a.movz(10, 0)
    a.cmp_imm(2, 2)
    a.b_cond("lo", "eu_k1_chk")
    a.label("eu_k2_lp")
    a.mul(12, 10, 11)
    a.add_reg(12, 9, 12)
    a.add_reg(13, 12, 11)
    a.add_imm_any(14, 21, WS_WS_EULER)
    a.mov_reg(15, 2)
    a.movi_2d_zero(16)
    a.movi_2d_zero(17)
    a.movi_2d_zero(18)
    a.movi_2d_zero(19)
    a.cmp_imm(15, 4)
    a.b_cond("lo", "eu_l2_chk")
    a.label("eu_l4_lp")
    a.ldp_q_post(0, 1, 14, 32)
    a.ldp_q_post(2, 3, 12, 32)
    a.ldp_q_post(4, 5, 13, 32)
    a.fmla_2d(16, 2, 0)
    a.fmla_2d(17, 3, 1)
    a.fmla_2d(18, 4, 0)
    a.fmla_2d(19, 5, 1)
    a.sub_imm(15, 15, 4)
    a.cmp_imm(15, 4)
    a.b_cond("hs", "eu_l4_lp")
    a.label("eu_l2_chk")
    a.cmp_imm(15, 2)
    a.b_cond("lo", "eu_l1_chk")
    a.ldr_q_post(0, 14, 16)
    a.ldr_q_post(2, 12, 16)
    a.ldr_q_post(4, 13, 16)
    a.fmla_2d(16, 2, 0)
    a.fmla_2d(18, 4, 0)
    a.sub_imm(15, 15, 2)
    a.label("eu_l1_chk")
    a.fadd_2d(16, 16, 17)
    a.fadd_2d(18, 18, 19)
    a.faddp_d(16, 16)
    a.faddp_d(18, 18)
    a.cbz(15, "eu_k2_st")
    a.ldr_d_uoff(0, 14, 0)
    a.ldr_d_uoff(2, 12, 0)
    a.ldr_d_uoff(4, 13, 0)
    a.fmadd_d(16, 2, 0, 16)
    a.fmadd_d(18, 4, 0, 18)
    a.label("eu_k2_st")
    a.ins_d_d(16, 1, 18, 0)
    a.dup_2d_d0(0, 26)
    a.fadd_2d(16, 16, 0)
    a.fmul_2d_elem(16, 16, 25, 0)
    a.add_reg(12, 5, 10, lsl=3)
    a.ldr_q_uoff(1, 12, 0)
    a.fmul_2d(16, 16, 1)
    a.add_reg(13, 6, 10, lsl=3)
    a.ldr_q_uoff(2, 13, 0)
    a.fadd_2d(2, 2, 16)
    a.str_q_uoff(2, 13, 0)
    a.cbz(8, "eu_k2_np0")
    a.add_reg(14, 7, 10, lsl=3)
    a.str_q_uoff(16, 14, 0)
    a.label("eu_k2_np0")
    a.add_imm(10, 10, 2)
    a.add_imm(12, 10, 2)
    a.cmp_reg(12, 2)
    a.b_cond("ls", "eu_k2_lp")

    a.label("eu_k1_chk")
    a.cmp_reg(10, 2)
    a.b_cond("hs", "eu_bkt_next")
    a.mul(12, 10, 11)
    a.add_reg(12, 9, 12)
    a.add_imm_any(14, 21, WS_WS_EULER)
    a.mov_reg(15, 2)
    a.movi_2d_zero(16)
    a.cmp_imm(15, 2)
    a.b_cond("lo", "eu_s1_chk")
    a.label("eu_s2_lp")
    a.ldr_q_post(0, 14, 16)
    a.ldr_q_post(2, 12, 16)
    a.fmla_2d(16, 2, 0)
    a.sub_imm(15, 15, 2)
    a.cmp_imm(15, 2)
    a.b_cond("hs", "eu_s2_lp")
    a.label("eu_s1_chk")
    a.faddp_d(16, 16)
    a.cbz(15, "eu_s1_st")
    a.ldr_d_uoff(0, 14, 0)
    a.ldr_d_uoff(2, 12, 0)
    a.fmadd_d(16, 2, 0, 16)
    a.label("eu_s1_st")
    a.fadd_d(16, 16, 26)
    a.fmul_d(16, 16, 25)
    a.ldr_d_reg_lsl3(1, 5, 10)
    a.fmul_d(16, 16, 1)
    a.ldr_d_reg_lsl3(2, 6, 10)
    a.fadd_d(2, 2, 16)
    a.str_d_reg_lsl3(2, 6, 10)
    a.cbz(8, "eu_bkt_next")
    a.str_d_reg_lsl3(16, 7, 10)

    a.label("eu_bkt_next")
    a.add_reg(24, 24, 2)
    a.add_imm(23, 23, 1)
    a.b("eu_bkt_lp")

    a.label("eu_epilogue")
    a.add_imm(SP, SP, 112, rd_is_sp=True, rn_is_sp=True)
    a.ldp_post(27, 28, SP, 16)
    a.ldp_post(25, 26, SP, 16)
    a.ldp_post(23, 24, SP, 16)
    a.ldp_post(FP, LR, SP, 16)
    a.label("eu_fast_ret")
    a.ret()


def emit_program() -> tuple[bytes, int]:
    a = Asm()

    a.label("_start")
    a.cmp_imm(0, 3)
    a.b_cond("ne", "exit_1")
    a.ldr_uoff(23, 1, 8)
    a.ldr_uoff(24, 1, 16)

    a.mov_imm64(1, WS_ARENA_SIZE)
    emit_mmap_anon(a, 1, "exit_8")
    a.mov_reg(21, 0)

    a.mov_reg(0, 23)
    a.movz(1, O_RDONLY)
    a.movz(2, 0)
    emit_syscall(a, SYS_OPEN)
    a.b_cond("cs", "exit_2")
    a.str_uoff(0, 21, WS_IN_FD)

    a.add_imm(1, 21, WS_STAT_IN)
    emit_syscall(a, SYS_FSTAT64)
    a.b_cond("cs", "close_in_exit_3")
    a.add_imm(1, 21, WS_STAT_IN)
    a.ldrh_uoff(2, 1, 4)
    a.movz(3, 0xF000)
    a.and_reg(2, 2, 3)
    a.movz(3, 0x8000)
    a.cmp_reg(2, 3)
    a.b_cond("ne", "close_in_exit_3")
    a.ldr_uoff(4, 1, 96)
    a.cmp_imm(4, 64)
    a.b_cond("lt", "close_in_exit_3")
    a.mov_imm64(5, FRTB_MAX_FILE_BYTES)
    a.cmp_reg(4, 5)
    a.b_cond("hi", "close_in_exit_3")
    a.str_uoff(4, 21, WS_IN_LEN)

    # Phase 1: load private input copy & validate BEFORE touching output file!
    a.ldr_uoff(1, 21, WS_IN_LEN)
    emit_mmap_anon(a, 1, "close_in_exit_8")
    a.mov_reg(19, 0)
    a.movz(25, 0)
    a.ldr_uoff(26, 21, WS_IN_LEN)
    a.label("read_lp")
    a.cmp_reg(25, 26)
    a.b_cond("hs", "read_dn")
    a.ldr_uoff(0, 21, WS_IN_FD)
    a.add_reg(1, 19, 25)
    a.sub_reg(2, 26, 25)
    emit_syscall(a, SYS_READ)
    a.b_cond("cc", "read_ok")
    a.cmp_imm(0, EINTR)
    a.b_cond("eq", "read_lp")
    a.b("close_in_exit_8")
    a.label("read_ok")
    a.cbz(0, "close_in_exit_8")
    a.add_reg(25, 25, 0)
    a.b("read_lp")
    a.label("read_dn")

    a.bl("fn_validate_parse")
    a.cbz(0, "parse_ok")
    a.mov_reg(27, 0)
    a.b("close_in_exit_x27")

    # Phase 2 (after input validation): open output with NO O_TRUNC, fstat + S_IFCHR + alias guard!
    a.label("parse_ok")
    a.mov_reg(0, 24)
    a.movz(1, O_WRONLY_CREAT)
    a.movz(2, MODE_0644)
    emit_syscall(a, SYS_OPEN)
    a.b_cond("cs", "close_in_exit_4")
    a.str_uoff(0, 21, WS_OUT_FD)

    a.add_imm(1, 21, WS_STAT_OUT)
    emit_syscall(a, SYS_FSTAT64)
    a.b_cond("cs", "close_both_exit_5")
    a.add_imm(1, 21, WS_STAT_OUT)
    a.ldrh_uoff(2, 1, 4)
    a.movz(3, 0xF000)
    a.and_reg(2, 2, 3)
    a.movz(3, 0x2000)  # S_IFCHR (e.g. /dev/null) rejected with rc=5
    a.cmp_reg(2, 3)
    a.b_cond("eq", "close_both_exit_5")

    a.add_imm(1, 21, WS_STAT_IN)
    a.add_imm(2, 21, WS_STAT_OUT)
    a.ldr_w_uoff(3, 1, 0)
    a.ldr_w_uoff(4, 2, 0)
    a.cmp_reg(3, 4)
    a.b_cond("ne", "alias_ok")
    a.ldr_uoff(3, 1, 8)
    a.ldr_uoff(4, 2, 8)
    a.cmp_reg(3, 4)
    a.b_cond("eq", "close_both_exit_6")

    a.label("alias_ok")
    a.ldr_uoff(0, 21, WS_N_RC)
    a.movz(1, 72)
    a.mul(2, 0, 1)
    a.add_imm(2, 2, 64)
    a.str_uoff(2, 21, WS_REC_SZ)
    a.ldr_uoff(3, 21, WS_N_PORT)
    a.mul(4, 3, 2)
    a.add_imm(4, 4, 64)
    a.ldr_uoff(5, 21, WS_TOT_D_RF)
    a.ldr_uoff(6, 21, WS_TOT_V_RF)
    a.add_reg(7, 5, 6)
    a.lsl_imm(8, 7, 4)
    a.add_reg(9, 4, 8)
    a.str_uoff(9, 21, WS_OUT_LEN)

    emit_mmap_anon(a, 9, "close_both_exit_8")
    a.mov_reg(20, 0)
    a.movi_2d_zero(0)
    a.mov_reg(1, 20)
    a.ldr_uoff(2, 21, WS_OUT_LEN)
    a.label("touch_out_lp")
    a.cmp_imm(2, 32)
    a.b_cond("lo", "touch_out_rem")
    a.stp_q_post(0, 0, 1, 32)
    a.sub_imm(2, 2, 32)
    a.b("touch_out_lp")
    a.label("touch_out_rem")
    a.cbz(2, "touch_out_dn")
    a.strb_uoff(XZR, 1, 0)
    a.add_imm(1, 1, 1)
    a.sub_imm(2, 2, 1)
    a.b("touch_out_rem")
    a.label("touch_out_dn")

    a.ldr_uoff(2, 21, WS_REC_SZ)
    a.ldr_uoff(3, 21, WS_N_PORT)
    a.mul(4, 3, 2)
    a.add_imm(4, 4, 64)
    a.ldr_uoff(5, 21, WS_TOT_D_RF)
    a.ldr_uoff(6, 21, WS_TOT_V_RF)
    a.add_reg(10, 20, 4)
    a.str_uoff(10, 21, WS_EULER_D_P0)
    a.add_reg(10, 10, 5, lsl=3)
    a.str_uoff(10, 21, WS_EULER_V_P0)
    a.add_reg(10, 10, 6, lsl=3)
    a.str_uoff(10, 21, WS_EULER_D_MEAN)
    a.add_reg(10, 10, 5, lsl=3)
    a.str_uoff(10, 21, WS_EULER_V_MEAN)

    a.ldr_uoff(0, 21, WS_RHO_TOT)
    a.ldr_uoff(1, 21, WS_GAMMA_TOT)
    a.movz(2, 40)
    a.mul(3, 0, 2)
    a.movz(2, 24)
    a.madd(3, 1, 2, 3)
    a.add_imm(3, 3, 4096)
    a.str_uoff(3, 21, WS_CORR_LEN)
    emit_mmap_anon(a, 3, "close_both_exit_8")
    a.str_uoff(0, 21, WS_CORR_BUF)
    a.mov_reg(1, 0)
    a.ldr_uoff(2, 21, WS_CORR_LEN)
    a.label("touch_cb_lp")
    a.str_uoff(XZR, 1, 0)
    a.add_imm(1, 1, 4096)
    a.cmp_imm(2, 4096)
    a.b_cond("ls", "touch_cb_dn")
    a.sub_imm(2, 2, 4096)
    a.b("touch_cb_lp")
    a.label("touch_cb_dn")

    a.ldr_uoff(0, 21, WS_CORR_BUF)
    a.str_uoff(0, 21, WS_RHO_TRI)
    a.ldr_uoff(1, 21, WS_RHO_TOT)
    a.lsl_imm(2, 1, 4)
    a.add_imm(2, 2, 64)
    a.add_reg(3, 0, 2)
    a.str_uoff(3, 21, WS_RHO_SCEN)
    a.movz(4, 24)
    a.madd(3, 1, 4, 3)
    a.add_imm(3, 3, 64)
    a.str_uoff(3, 21, WS_GAMMA_SCEN)

    # ==================================================================
    # TIMED COMPUTE SWEEP START (CNTVCT_EL0)
    # ==================================================================
    a.isb()
    a.mrs_cntvct(0)
    a.str_uoff(0, 21, WS_T0)

    a.str_uoff(XZR, 21, WS_ALT_HITS)
    a.str_uoff(XZR, 21, WS_SUM_SA)
    a.str_uoff(XZR, 21, WS_MAX_SA)

    a.bl("fn_prepack_corrs")

    a.movz(23, 0)
    a.label("port_batch_lp")
    a.ldr_uoff(0, 21, WS_N_PORT)
    a.cmp_reg(23, 0)
    a.b_cond("hs", "port_batch_dn")

    a.str_uoff(23, 21, WS_P_BASE)
    a.str_uoff(XZR, 21, WS_BATCH_ALT_ANY)
    a.sub_reg(1, 0, 23)
    a.cmp_imm(1, 4)
    a.movz(2, 4)
    a.csel(1, 2, 1, "hi")
    a.str_uoff(1, 21, WS_BATCH_REM)

    a.ldr_uoff(2, 21, WS_PORT_DATA)
    a.ldr_uoff(3, 21, WS_PORT_STRIDE)
    a.ldr_uoff(4, 21, WS_REC_SZ)
    a.add_imm(5, 20, 64)
    a.sub_imm(6, 0, 1)
    a.movz(7, 0)
    a.label("set_lane_lp")
    a.add_reg(8, 23, 7)
    a.cmp_reg(8, 6)
    a.csel(8, 6, 8, "hi")
    a.madd(9, 8, 3, 2)
    a.add_imm(10, 21, WS_LANE_PTRS)
    a.str_reg_lsl3(9, 10, 7)
    a.madd(9, 8, 4, 5)
    a.add_imm(10, 21, WS_LANE_RECS)
    a.str_reg_lsl3(9, 10, 7)
    a.add_imm(10, 21, WS_LANE_MASKS)
    a.str_reg_lsl3(XZR, 10, 7)
    a.add_imm(7, 7, 1)
    a.cmp_imm(7, 4)
    a.b_cond("lo", "set_lane_lp")

    # All risk classes (Delta, Vega, Curvature) in 4-portfolio NEON .2d!
    a.movz(24, 0)
    a.label("rc_loop")
    a.ldr_uoff(0, 21, WS_N_RC)
    a.cmp_reg(24, 0)
    a.b_cond("hs", "rc_loop_dn")
    a.mov_reg(0, 24)
    a.movz(1, 0)
    a.bl("fn_eval_dv4_rc")
    a.mov_reg(0, 24)
    a.movz(1, 1)
    a.bl("fn_eval_dv4_rc")
    a.mov_reg(0, 24)
    a.bl("fn_eval_curv4_rc")
    a.add_imm(24, 24, 1)
    a.b("rc_loop")

    # Finalize portfolio summaries & collect binding_scen[0..rem-1]
    a.label("rc_loop_dn")
    a.ldr_uoff(25, 21, WS_BATCH_REM)
    a.movz(24, 0)
    a.label("fin_lane_lp")
    a.cmp_reg(24, 25)
    a.b_cond("hs", "euler_dispatch")

    a.add_imm(0, 21, WS_LANE_RECS)
    a.ldr_reg_lsl3(26, 0, 24)
    a.add_imm(1, 26, 64)
    a.ldr_uoff(2, 21, WS_N_RC)
    a.movz(3, 24)
    a.mul(4, 2, 3)
    a.add_reg(5, 1, 4)
    a.add_reg(6, 5, 4)

    a.fmov_d_x(16, XZR)
    a.fmov_d_x(17, XZR)
    a.fmov_d_x(18, XZR)
    a.fmov_d_x(19, XZR)
    a.movz(7, 0)
    a.label("sum_rc_lp")
    a.cmp_reg(7, 2)
    a.b_cond("hs", "sum_rc_dn")
    a.ldr_d_uoff(0, 1, 0)
    a.ldr_d_uoff(8, 5, 0)
    a.ldr_d_uoff(9, 6, 0)
    a.fadd_d(0, 0, 8)
    a.fadd_d(0, 0, 9)
    a.fadd_d(16, 16, 0)
    a.ldr_d_uoff(10, 1, 8)
    a.ldr_d_uoff(8, 5, 8)
    a.ldr_d_uoff(9, 6, 8)
    a.fadd_d(10, 10, 8)
    a.fadd_d(10, 10, 9)
    a.fadd_d(17, 17, 10)
    a.ldr_d_uoff(11, 1, 16)
    a.ldr_d_uoff(8, 5, 16)
    a.ldr_d_uoff(9, 6, 16)
    a.fadd_d(11, 11, 8)
    a.fadd_d(11, 11, 9)
    a.fadd_d(18, 18, 11)
    a.fmax_d(0, 0, 10)
    a.fmax_d(0, 0, 11)
    a.fadd_d(19, 19, 0)
    a.add_imm(1, 1, 24)
    a.add_imm(5, 5, 24)
    a.add_imm(6, 6, 24)
    a.add_imm(7, 7, 1)
    a.b("sum_rc_lp")

    a.label("sum_rc_dn")
    a.movz(27, 0)
    a.fmov_d_d(20, 16)
    a.fcmp_d(17, 20)
    a.b_cond("le", "bs_chk2")
    a.fmov_d_d(20, 17)
    a.movz(27, 1)
    a.label("bs_chk2")
    a.fcmp_d(18, 20)
    a.b_cond("le", "bs_done")
    a.fmov_d_d(20, 18)
    a.movz(27, 2)
    a.label("bs_done")

    a.add_imm(0, 21, WS_LANE_BEST_S)
    a.str_reg_lsl3(27, 0, 24)

    a.add_imm(0, 21, WS_LANE_PTRS)
    a.ldr_reg_lsl3(0, 0, 24)
    a.ldr_uoff(1, 21, WS_PORT_STRIDE)
    a.sub_imm(1, 1, 16)
    a.add_reg(0, 0, 1)
    a.ldr_d_uoff(0, 0, 0)
    a.ldr_d_uoff(1, 0, 8)
    a.ldr_d_uoff(2, 21, WS_RRAO_EX_RW)
    a.ldr_d_uoff(3, 21, WS_RRAO_OT_RW)
    a.fmul_d(21, 0, 2)
    a.fmadd_d(21, 1, 3, 21)
    a.fadd_d(22, 20, 21)

    a.ldr_d_uoff(0, 21, WS_SUM_SA)
    a.fadd_d(0, 0, 22)
    a.str_d_uoff(0, 21, WS_SUM_SA)
    a.ldr_d_uoff(1, 21, WS_MAX_SA)
    a.add_reg(2, 23, 24)
    a.cbz(2, "set_max_sa")
    a.fmax_d(1, 1, 22)
    a.b("st_max_sa")
    a.label("set_max_sa")
    a.fmov_d_d(1, 22)
    a.label("st_max_sa")
    a.str_d_uoff(1, 21, WS_MAX_SA)

    a.str_d_uoff(16, 26, 0)
    a.str_d_uoff(17, 26, 8)
    a.str_d_uoff(18, 26, 16)
    a.str_d_uoff(20, 26, 24)
    a.str_d_uoff(19, 26, 32)
    a.str_d_uoff(21, 26, 40)
    a.str_d_uoff(22, 26, 48)
    a.str_w_uoff(27, 26, 56)
    a.add_imm(0, 21, WS_LANE_MASKS)
    a.ldr_reg_lsl3(0, 0, 24)
    a.str_w_uoff(0, 26, 60)

    a.add_imm(24, 24, 1)
    a.b("fin_lane_lp")

    # ------------------------------------------------------------------
    # EULER DISPATCH: 4-PORTFOLIO NEON FAST PATH vs PER-LANE FALLBACK!
    # ------------------------------------------------------------------
    a.label("euler_dispatch")
    a.cmp_imm(25, 4)
    a.b_cond("ne", "euler_per_lane")
    a.ldr_uoff(0, 21, WS_BATCH_ALT_ANY)
    a.cbnz(0, "euler_per_lane")
    a.ldr_uoff(0, 21, WS_LANE_BEST_S + 0)
    a.ldr_uoff(1, 21, WS_LANE_BEST_S + 8)
    a.cmp_reg(0, 1)
    a.b_cond("ne", "euler_per_lane")
    a.ldr_uoff(2, 21, WS_LANE_BEST_S + 16)
    a.cmp_reg(0, 2)
    a.b_cond("ne", "euler_per_lane")
    a.ldr_uoff(3, 21, WS_LANE_BEST_S + 24)
    a.cmp_reg(0, 3)
    a.b_cond("ne", "euler_per_lane")

    # HOMOGENEOUS 4-PORTFOLIO NEON FAST PATH!
    a.mov_reg(27, 0)  # shared best_s
    a.cmp_imm(23, 0)
    a.movz(1, 1)
    a.movz(2, 0)
    a.csel(28, 1, 2, "eq")  # has_p0
    a.movz(24, 0)           # r = 0..n_rc-1
    a.label("e4_rc_lp")
    a.ldr_uoff(0, 21, WS_N_RC)
    a.cmp_reg(24, 0)
    a.b_cond("hs", "port_batch_next")
    a.mov_reg(0, 24)
    a.movz(1, 0)
    a.mov_reg(2, 27)
    a.mov_reg(3, 28)
    a.bl("fn_euler4_rc")
    a.mov_reg(0, 24)
    a.movz(1, 1)
    a.mov_reg(2, 27)
    a.mov_reg(3, 28)
    a.bl("fn_euler4_rc")
    a.add_imm(24, 24, 1)
    a.b("e4_rc_lp")

    # Per-lane Euler fallback (mixed scenario, tail < 4, or MAR21.4(5)(b) batch)
    a.label("euler_per_lane")
    a.movz(24, 0)
    a.label("eu_ln_lp")
    a.cmp_reg(24, 25)
    a.b_cond("hs", "port_batch_next")
    a.add_imm(0, 21, WS_LANE_RECS)
    a.ldr_reg_lsl3(26, 0, 24)
    a.add_imm(0, 21, WS_LANE_BEST_S)
    a.ldr_reg_lsl3(27, 0, 24)
    a.add_reg(0, 23, 24)
    a.cmp_imm(0, 0)
    a.movz(1, 1)
    a.movz(2, 0)
    a.csel(28, 1, 2, "eq")
    a.sub_imm(SP, SP, 16, rd_is_sp=True, rn_is_sp=True)
    a.str_uoff(XZR, SP, 0, rn_is_sp=True)
    a.label("eu_rc_lp")
    a.ldr_uoff(1, SP, 0, rn_is_sp=True)
    a.ldr_uoff(2, 21, WS_N_RC)
    a.cmp_reg(1, 2)
    a.b_cond("hs", "eu_rc_dn")
    a.add_imm(5, 26, 64)
    a.movz(6, 24)
    a.madd(5, 1, 6, 5)
    a.ldr_d_reg_lsl3(0, 5, 27)
    a.mov_reg(0, 24)
    a.movz(2, 0)
    a.mov_reg(3, 27)
    a.mov_reg(4, 28)
    a.bl("fn_euler_rc")
    a.ldr_uoff(1, SP, 0, rn_is_sp=True)
    a.ldr_uoff(2, 21, WS_N_RC)
    a.movz(6, 24)
    a.add_imm(5, 26, 64)
    a.madd(5, 2, 6, 5)
    a.madd(5, 1, 6, 5)
    a.ldr_d_reg_lsl3(0, 5, 27)
    a.mov_reg(0, 24)
    a.movz(2, 1)
    a.mov_reg(3, 27)
    a.mov_reg(4, 28)
    a.bl("fn_euler_rc")
    a.ldr_uoff(1, SP, 0, rn_is_sp=True)
    a.add_imm(1, 1, 1)
    a.str_uoff(1, SP, 0, rn_is_sp=True)
    a.b("eu_rc_lp")
    a.label("eu_rc_dn")
    a.add_imm(SP, SP, 16, rd_is_sp=True, rn_is_sp=True)
    a.add_imm(24, 24, 1)
    a.b("eu_ln_lp")

    a.label("port_batch_next")
    a.add_imm(23, 23, 4)
    a.b("port_batch_lp")

    # ==================================================================
    # FINALIZE MEANS, STOP TIMER, POST-COMPUTE GUARD, WRITE & CLOSE
    # ==================================================================
    a.label("port_batch_dn")
    a.ldr_uoff(0, 21, WS_N_PORT)
    a.ucvtf_d_x(0, 0)
    a.ldr_f64_const(1, 1.0)
    a.fdiv_d(1, 1, 0)
    a.dup_2d_d0(2, 1)

    a.ldr_uoff(3, 21, WS_EULER_D_MEAN)
    a.ldr_uoff(4, 21, WS_TOT_D_RF)
    a.ldr_uoff(5, 21, WS_TOT_V_RF)
    a.add_reg(4, 4, 5)
    a.label("sc_e2")
    a.cmp_imm(4, 2)
    a.b_cond("lo", "sc_e1")
    a.ldr_q_uoff(0, 3, 0)
    a.fmul_2d(0, 0, 2)
    a.str_q_post(0, 3, 16)
    a.sub_imm(4, 4, 2)
    a.b("sc_e2")
    a.label("sc_e1")
    a.cbz(4, "sc_ed")
    a.ldr_d_uoff(0, 3, 0)
    a.fmul_d(0, 0, 1)
    a.str_d_post(0, 3, 8)
    a.label("sc_ed")

    a.isb()
    a.mrs_cntvct(6)
    a.ldr_uoff(7, 21, WS_T0)
    a.sub_reg(6, 6, 7)
    a.mrs_cntfrq(7)

    a.mov_imm64(8, int.from_bytes(b"FRTBOUT1", "little"))
    a.str_uoff(8, 20, 0)
    a.movz(8, 1)
    a.str_w_uoff(8, 20, 8)
    a.ldr_uoff(8, 21, WS_N_RC)
    a.str_w_uoff(8, 20, 12)
    a.ldr_uoff(8, 21, WS_N_PORT)
    a.str_w_uoff(8, 20, 16)
    a.ldr_uoff(8, 21, WS_TOT_D_RF)
    a.str_w_uoff(8, 20, 20)
    a.ldr_uoff(8, 21, WS_TOT_V_RF)
    a.str_w_uoff(8, 20, 24)
    a.ldr_uoff(8, 21, WS_ALT_HITS)
    a.str_w_uoff(8, 20, 28)
    a.str_uoff(6, 20, 32)
    a.str_uoff(7, 20, 40)
    a.ldr_d_uoff(0, 21, WS_SUM_SA)
    a.fmul_d(0, 0, 1)
    a.str_d_uoff(0, 20, 48)
    a.ldr_d_uoff(2, 21, WS_MAX_SA)
    a.str_d_uoff(2, 20, 56)

    # Post-compute output finiteness guard (exit 14)
    a.add_imm(0, 20, 48)
    a.movz(1, 2)
    emit_finiteness_loop(a, 0, 1, "close_both_exit_14")
    a.ldr_uoff(23, 21, WS_N_PORT)
    a.ldr_uoff(24, 21, WS_REC_SZ)
    a.ldr_uoff(25, 21, WS_N_RC)
    a.movz(2, 9)
    a.mul(25, 25, 2)
    a.add_imm(26, 20, 64)
    a.label("out_fin_lp")
    a.cbz(23, "out_fin_euler")
    a.movz(1, 7)
    emit_finiteness_loop(a, 26, 1, "close_both_exit_14")
    a.add_imm(0, 26, 64)
    emit_finiteness_loop(a, 0, 25, "close_both_exit_14")
    a.add_reg(26, 26, 24)
    a.sub_imm(23, 23, 1)
    a.b("out_fin_lp")
    a.label("out_fin_euler")
    a.ldr_uoff(0, 21, WS_EULER_D_P0)
    a.ldr_uoff(1, 21, WS_TOT_D_RF)
    a.ldr_uoff(2, 21, WS_TOT_V_RF)
    a.add_reg(1, 1, 2)
    a.lsl_imm(1, 1, 1)
    emit_finiteness_loop(a, 0, 1, "close_both_exit_14")

    # Phase 3 (after validated finite compute): defer ftruncate until right before write!
    a.ldr_uoff(0, 21, WS_OUT_FD)
    a.movz(1, 0)
    emit_syscall(a, SYS_FTRUNCATE)
    a.b_cond("cs", "close_both_exit_7")

    a.movz(25, 0)
    a.ldr_uoff(26, 21, WS_OUT_LEN)
    a.label("write_lp")
    a.cmp_reg(25, 26)
    a.b_cond("hs", "write_dn")
    a.ldr_uoff(0, 21, WS_OUT_FD)
    a.add_reg(1, 20, 25)
    a.sub_reg(2, 26, 25)
    emit_syscall(a, SYS_WRITE)
    a.b_cond("cc", "write_ok")
    a.cmp_imm(0, EINTR)
    a.b_cond("eq", "write_lp")
    a.b("close_both_exit_15")
    a.label("write_ok")
    a.cbz(0, "close_both_exit_15")
    a.add_reg(25, 25, 0)
    a.b("write_lp")

    a.label("write_dn")
    a.ldr_uoff(0, 21, WS_IN_FD)
    emit_syscall(a, SYS_CLOSE)
    a.b_cond("cs", "close_out_exit_16")
    a.ldr_uoff(0, 21, WS_OUT_FD)
    emit_syscall(a, SYS_CLOSE)
    a.b_cond("cs", "exit_16")
    emit_exit_code(a, 0)

    a.label("close_out_exit_16")
    a.ldr_uoff(0, 21, WS_OUT_FD)
    emit_syscall(a, SYS_CLOSE)
    a.label("exit_16")
    emit_exit_code(a, 16)

    for code in (1, 2, 8):
        a.label(f"exit_{code}")
        emit_exit_code(a, code)

    for code in (3, 4, 8):
        a.label(f"close_in_exit_{code}")
        a.ldr_uoff(0, 21, WS_IN_FD)
        emit_syscall(a, SYS_CLOSE)
        emit_exit_code(a, code)

    a.label("close_in_exit_x27")
    a.ldr_uoff(0, 21, WS_IN_FD)
    emit_syscall(a, SYS_CLOSE)
    a.mov_reg(0, 27)
    emit_syscall(a, SYS_EXIT)

    for code in (5, 6, 7, 8, 14, 15):
        a.label(f"close_both_exit_{code}")
        a.movz(27, code)
        a.b("close_both_exit_x27")

    a.label("close_both_exit_x27")
    a.ldr_uoff(0, 21, WS_IN_FD)
    emit_syscall(a, SYS_CLOSE)
    a.ldr_uoff(0, 21, WS_OUT_FD)
    emit_syscall(a, SYS_CLOSE)
    a.mov_reg(0, 27)
    emit_syscall(a, SYS_EXIT)

    emit_corr_matrix_check(a)
    emit_validate_parse(a)
    emit_prepack_corrs(a)
    emit_eval_dv4_rc(a)
    emit_eval_curv4_rc(a)
    emit_euler4_fast_rc(a)
    emit_euler_single_rc(a)

    return a.assemble()


def build_and_verify() -> dict[str, object]:
    DIST_BIN.parent.mkdir(parents=True, exist_ok=True)
    blob, code_len = emit_program()
    img = build_macho_arm64(blob, code_len)
    DIST_BIN.write_bytes(img)
    DIST_BIN.chmod(0o755)
    subprocess.check_call(["codesign", "-s", "-", "--force", str(DIST_BIN)], stderr=subprocess.DEVNULL)

    bin_size = DIST_BIN.stat().st_size
    assert bin_size <= 65_536, f"Binary exceeds 65,536 B: {bin_size}"

    cs = subprocess.run(["codesign", "-vvv", str(DIST_BIN)], capture_output=True, text=True, check=False)
    assert cs.returncode == 0, f"codesign -vvv failed: {cs.stderr}"

    nm = subprocess.run(["nm", "-u", str(DIST_BIN)], capture_output=True, text=True, check=False)
    assert nm.returncode == 0 and nm.stdout.strip() == "", f"nm -u non-empty: rc={nm.returncode}, out={nm.stdout!r}"

    ot_l = subprocess.check_output(["otool", "-L", str(DIST_BIN)], text=True)
    dylib_lines = [ln.strip() for ln in ot_l.splitlines()[1:] if ln.strip()]
    assert not dylib_lines, f"Unexpected dylibs: {dylib_lines}"

    dis = subprocess.check_output(["otool", "-tV", str(DIST_BIN)], text=True)
    insn_lines = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\t", ln)]
    bad_udf = [ln for ln in insn_lines if "\tudf" in ln or "\t.long" in ln]
    bad_x18 = [ln for ln in insn_lines if re.search(r"\b[xw]18\b", ln)]
    assert not bad_udf, f"Invalid/UDF instructions found: {bad_udf[:5]}"
    assert not bad_x18, f"Forbidden x18/w18 register found: {bad_x18[:5]}"

    neon_lines = [
        ln for ln in insn_lines
        if re.search(r"\.(2d|16b|d)\b", ln) or re.search(r"\b(ldp|stp|ldr|str)\tq\d+", ln)
    ]
    info = {
        "binary": str(DIST_BIN.relative_to(ROOT)),
        "bytes": bin_size,
        "code_bytes": code_len,
        "total_insns": len(insn_lines),
        "neon_insns": len(neon_lines),
        "dylibs": len(dylib_lines),
    }
    print(
        f"BUILT {info['binary']}: {info['bytes']:,d} B "
        f"(code={info['code_bytes']:,d} B, insns={info['total_insns']}, "
        f"NEON={info['neon_insns']}, dylibs=0, codesign=OK, x18=0, udf=0)"
    )
    return info


if __name__ == "__main__":
    build_and_verify()

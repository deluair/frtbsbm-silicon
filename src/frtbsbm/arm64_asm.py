"""Minimal, strictly-validated ARM64 + NEON instruction assembler & Mach-O emitter.

Hardening guarantees enforced at assembly time:
- Zero x18/w18 usage (Apple Silicon platform register strictly forbidden)
- Explicit ZR (31=XZR/WZR) vs SP (31=SP) register checking
- Zero UDF (0x00000000) instructions in emitted __TEXT,__text
- Standalone PIE Mach-O 64-bit executable with ZERO LC_LOAD_DYLIB (no libc/libm)
"""
from __future__ import annotations

import struct

# Register constants
XZR = 31
WZR = 31
SP = 31
FP = 29
LR = 30

# Condition codes
COND = {
    "eq": 0x0, "ne": 0x1, "cs": 0x2, "hs": 0x2, "cc": 0x3, "lo": 0x3,
    "mi": 0x4, "pl": 0x5, "vs": 0x6, "vc": 0x7, "hi": 0x8, "ls": 0x9,
    "ge": 0xA, "lt": 0xB, "gt": 0xC, "le": 0xD, "al": 0xE,
}


def _chk_gpr(r: int, allow_31: bool = False) -> int:
    if r == 18:
        raise ValueError("Forbidden platform register x18/w18")
    hi = 31 if allow_31 else 30
    if not (0 <= r <= hi):
        raise ValueError(f"Invalid GPR {r} (allow_31={allow_31})")
    return r


def _chk_vec(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Invalid SIMD/FP register v{v}")
    return v


class Asm:
    """Two-pass ARM64 + NEON assembler with branch/ADR label resolution."""

    def __init__(self) -> None:
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str, int]] = []
        self.const_f64: dict[int, str] = {}
        self.const_order: list[int] = []
        self._uid = 0

    def uid(self, prefix: str = "L") -> str:
        self._uid += 1
        return f"{prefix}_{self._uid}"

    def pos(self) -> int:
        return len(self.words) * 4

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label {name}")
        self.labels[name] = self.pos()

    def emit(self, word: int) -> None:
        w = word & 0xFFFFFFFF
        if w == 0:
            raise ValueError("Refusing to emit UDF (0x00000000)")
        self.words.append(w)

    def f64_const_label(self, val: float) -> str:
        bits = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
        if bits not in self.const_f64:
            lbl = f"__f64_{len(self.const_order)}"
            self.const_f64[bits] = lbl
            self.const_order.append(bits)
        return self.const_f64[bits]

    def emit_const_pool(self) -> bytes:
        # Align to 8 bytes
        if self.pos() % 8 != 0:
            self.nop()
        base = self.pos()
        raw = bytearray()
        for idx, bits in enumerate(self.const_order):
            lbl = self.const_f64[bits]
            self.labels[lbl] = base + idx * 8
            raw += struct.pack("<Q", bits)
        return bytes(raw)

    # ------------------------------------------------------------------
    # System / Barriers / Misc
    # ------------------------------------------------------------------
    def nop(self) -> None:
        self.emit(0xD503201F)

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def mrs_cntvct(self, rd: int) -> None:
        # MRS Xt, CNTVCT_EL0 -> op0=3, op1=3, CRn=14, CRm=0, op2=2 => 0xD53BE040
        self.emit(0xD53BE040 | _chk_gpr(rd))

    def mrs_cntfrq(self, rd: int) -> None:
        # MRS Xt, CNTFRQ_EL0 -> op0=3, op1=3, CRn=14, CRm=0, op2=0 => 0xD53BE000
        self.emit(0xD53BE000 | _chk_gpr(rd))

    def ret(self, rn: int = LR) -> None:
        self.emit(0xD65F0000 | (_chk_gpr(rn) << 5))

    # ------------------------------------------------------------------
    # Branches & Labels
    # ------------------------------------------------------------------
    def b(self, target: str) -> None:
        self.fixups.append((len(self.words), "b26", target, 0))
        self.emit(0x14000000)

    def bl(self, target: str) -> None:
        self.fixups.append((len(self.words), "b26", target, 0))
        self.emit(0x94000000)

    def b_cond(self, cond: str, target: str) -> None:
        cc = COND[cond.lower()]
        self.fixups.append((len(self.words), "b19", target, cc))
        self.emit(0x54000000 | cc)

    def cbz(self, rt: int, target: str, is_64: bool = True) -> None:
        sf = 0x80000000 if is_64 else 0
        self.fixups.append((len(self.words), "b19", target, 0))
        self.emit(sf | 0x34000000 | _chk_gpr(rt))

    def cbnz(self, rt: int, target: str, is_64: bool = True) -> None:
        sf = 0x80000000 if is_64 else 0
        self.fixups.append((len(self.words), "b19", target, 0))
        self.emit(sf | 0x35000000 | _chk_gpr(rt))

    def tbz(self, rt: int, bit: int, target: str) -> None:
        b5 = (bit >> 5) & 1
        b40 = bit & 0x1F
        self.fixups.append((len(self.words), "b14", target, 0))
        self.emit((b5 << 31) | 0x36000000 | (b40 << 19) | _chk_gpr(rt))

    def tbnz(self, rt: int, bit: int, target: str) -> None:
        b5 = (bit >> 5) & 1
        b40 = bit & 0x1F
        self.fixups.append((len(self.words), "b14", target, 0))
        self.emit((b5 << 31) | 0x37000000 | (b40 << 19) | _chk_gpr(rt))

    def adr(self, rd: int, target: str) -> None:
        self.fixups.append((len(self.words), "adr", target, 0))
        self.emit(0x10000000 | _chk_gpr(rd))

    def ldr_d_lit(self, vt: int, target: str) -> None:
        """LDR Dt, label (PC-relative 64-bit FP literal load, +-1 MiB)."""
        self.fixups.append((len(self.words), "b19", target, 0))
        self.emit(0x5C000000 | _chk_vec(vt))

    def ldr_f64_const(self, vt: int, val: float) -> None:
        self.ldr_d_lit(vt, self.f64_const_label(val))

    # ------------------------------------------------------------------
    # Integer Moves, Immediates & ALU
    # ------------------------------------------------------------------
    def movz(self, rd: int, imm16: int, shift: int = 0, is_64: bool = True) -> None:
        assert shift in (0, 16, 32, 48)
        sf = 0x80000000 if is_64 else 0
        hw = shift // 16
        self.emit(sf | 0x52800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _chk_gpr(rd))

    def movk(self, rd: int, imm16: int, shift: int = 0, is_64: bool = True) -> None:
        assert shift in (0, 16, 32, 48)
        sf = 0x80000000 if is_64 else 0
        hw = shift // 16
        self.emit(sf | 0x72800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _chk_gpr(rd))

    def movn(self, rd: int, imm16: int, shift: int = 0, is_64: bool = True) -> None:
        assert shift in (0, 16, 32, 48)
        sf = 0x80000000 if is_64 else 0
        hw = shift // 16
        self.emit(sf | 0x12800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _chk_gpr(rd))

    def mov_imm64(self, rd: int, val: int) -> None:
        v = val & 0xFFFFFFFFFFFFFFFF
        if v == 0:
            self.movz(rd, 0)
            return
        if (~v & 0xFFFFFFFFFFFFFFFF) <= 0xFFFF:
            self.movn(rd, (~v) & 0xFFFF)
            return
        first = True
        for shift in (0, 16, 32, 48):
            chunk = (v >> shift) & 0xFFFF
            if chunk != 0:
                if first:
                    self.movz(rd, chunk, shift)
                    first = False
                else:
                    self.movk(rd, chunk, shift)

    def mov_reg(self, rd: int, rm: int, is_64: bool = True) -> None:
        # ORR Xd, XZR, Xm
        sf = 0x80000000 if is_64 else 0
        self.emit(sf | 0x2A0003E0 | (_chk_gpr(rm, allow_31=True) << 16) | _chk_gpr(rd))

    def mov_from_sp(self, rd: int) -> None:
        self.add_imm(rd, SP, 0, rd_is_sp=False, rn_is_sp=True)

    def mov_to_sp(self, rn: int) -> None:
        self.add_imm(SP, rn, 0, rd_is_sp=True, rn_is_sp=False)

    def add_imm(self, rd: int, rn: int, imm: int, is_64: bool = True,
                rd_is_sp: bool = False, rn_is_sp: bool = False) -> None:
        sf = 0x80000000 if is_64 else 0
        sh = 0
        if 0 <= imm <= 0xFFF:
            val = imm
        elif imm > 0 and (imm & 0xFFF) == 0 and (imm >> 12) <= 0xFFF:
            sh = 1
            val = imm >> 12
        else:
            raise ValueError(f"add_imm out of range: {imm}")
        self.emit(sf | 0x11000000 | (sh << 22) | (val << 10)
                  | (_chk_gpr(rn, allow_31=rn_is_sp) << 5)
                  | _chk_gpr(rd, allow_31=rd_is_sp))

    def sub_imm(self, rd: int, rn: int, imm: int, is_64: bool = True,
                rd_is_sp: bool = False, rn_is_sp: bool = False) -> None:
        sf = 0x80000000 if is_64 else 0
        sh = 0
        if 0 <= imm <= 0xFFF:
            val = imm
        elif imm > 0 and (imm & 0xFFF) == 0 and (imm >> 12) <= 0xFFF:
            sh = 1
            val = imm >> 12
        else:
            raise ValueError(f"sub_imm out of range: {imm}")
        self.emit(sf | 0x51000000 | (sh << 22) | (val << 10)
                  | (_chk_gpr(rn, allow_31=rn_is_sp) << 5)
                  | _chk_gpr(rd, allow_31=rd_is_sp))

    def add_imm_any(self, rd: int, rn: int, imm: int, tmp: int | None = None) -> None:
        if 0 <= imm <= 0xFFF or (imm > 0 and (imm & 0xFFF) == 0 and (imm >> 12) <= 0xFFF):
            self.add_imm(rd, rn, imm)
        elif 0 <= imm <= 0xFFFFFF:
            hi = imm & ~0xFFF
            lo = imm & 0xFFF
            self.add_imm(rd, rn, hi)
            if lo:
                self.add_imm(rd, rd, lo)
        else:
            assert tmp is not None and tmp != rn
            self.mov_imm64(tmp, imm)
            self.add_reg(rd, rn, tmp)

    def subs_imm(self, rd: int, rn: int, imm: int, is_64: bool = True, rn_is_sp: bool = False) -> None:
        sf = 0x80000000 if is_64 else 0
        sh = 0
        if 0 <= imm <= 0xFFF:
            val = imm
        elif imm > 0 and (imm & 0xFFF) == 0 and (imm >> 12) <= 0xFFF:
            sh = 1
            val = imm >> 12
        else:
            raise ValueError(f"subs_imm out of range: {imm}")
        self.emit(sf | 0x71000000 | (sh << 22) | (val << 10)
                  | (_chk_gpr(rn, allow_31=rn_is_sp) << 5)
                  | _chk_gpr(rd, allow_31=True))

    def cmp_imm(self, rn: int, imm: int, is_64: bool = True) -> None:
        self.subs_imm(XZR, rn, imm, is_64=is_64)

    def add_reg(self, rd: int, rn: int, rm: int, lsl: int = 0, is_64: bool = True) -> None:
        sf = 0x80000000 if is_64 else 0
        assert 0 <= lsl <= 63
        self.emit(sf | 0x0B000000 | (_chk_gpr(rm) << 16) | (lsl << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def sub_reg(self, rd: int, rn: int, rm: int, lsl: int = 0, is_64: bool = True) -> None:
        sf = 0x80000000 if is_64 else 0
        assert 0 <= lsl <= 63
        self.emit(sf | 0x4B000000 | (_chk_gpr(rm) << 16) | (lsl << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def subs_reg(self, rd: int, rn: int, rm: int, is_64: bool = True) -> None:
        sf = 0x80000000 if is_64 else 0
        self.emit(sf | 0x6B000000 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd, allow_31=True))

    def cmp_reg(self, rn: int, rm: int, is_64: bool = True) -> None:
        self.subs_reg(XZR, rn, rm, is_64=is_64)

    def mul(self, rd: int, rn: int, rm: int, is_64: bool = True) -> None:
        sf = 0x80000000 if is_64 else 0
        self.emit(sf | 0x1B007C00 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def madd(self, rd: int, rn: int, rm: int, ra: int, is_64: bool = True) -> None:
        sf = 0x80000000 if is_64 else 0
        self.emit(sf | 0x1B000000 | (_chk_gpr(rm) << 16) | (_chk_gpr(ra) << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def udiv(self, rd: int, rn: int, rm: int, is_64: bool = True) -> None:
        sf = 0x80000000 if is_64 else 0
        self.emit(sf | 0x1AC00800 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def and_reg(self, rd: int, rn: int, rm: int, is_64: bool = True) -> None:
        sf = 0x80000000 if is_64 else 0
        self.emit(sf | 0x0A000000 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def orr_reg(self, rd: int, rn: int, rm: int, is_64: bool = True) -> None:
        sf = 0x80000000 if is_64 else 0
        self.emit(sf | 0x2A000000 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def orr_reg_lsl(self, rd: int, rn: int, rm: int, lsl: int, is_64: bool = True) -> None:
        sf = 0x80000000 if is_64 else 0
        self.emit(sf | 0x2A000000 | (_chk_gpr(rm) << 16) | ((lsl & 0x3F) << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def lsl_reg(self, rd: int, rn: int, rm: int, is_64: bool = True) -> None:
        sf = 0x80000000 if is_64 else 0
        self.emit(sf | 0x1AC02000 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def lsl_imm(self, rd: int, rn: int, shift: int) -> None:
        # UBFM Xd, Xn, #(-shift mod 64), #(63 - shift)
        assert 1 <= shift <= 63
        immr = (64 - shift) & 63
        imms = 63 - shift
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def lsr_imm(self, rd: int, rn: int, shift: int) -> None:
        # UBFM Xd, Xn, #shift, #63
        assert 1 <= shift <= 63
        self.emit(0xD340FC00 | (shift << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def ubfx(self, rd: int, rn: int, lsb: int, width: int) -> None:
        # UBFM Xd, Xn, #lsb, #(lsb + width - 1)
        assert 0 <= lsb < 64 and 1 <= width <= 64 - lsb
        imms = lsb + width - 1
        self.emit(0xD3400000 | (lsb << 16) | (imms << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def csel(self, rd: int, rn: int, rm: int, cond: str, is_64: bool = True) -> None:
        sf = 0x80000000 if is_64 else 0
        cc = COND[cond.lower()]
        self.emit(sf | 0x1A800000 | (_chk_gpr(rm) << 16) | (cc << 12) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    # ------------------------------------------------------------------
    # Integer Loads & Stores
    # ------------------------------------------------------------------
    def ldr_uoff(self, rt: int, rn: int, byte_off: int = 0, rn_is_sp: bool = False) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) <= 0xFFF
        self.emit(0xF9400000 | ((byte_off // 8) << 10) | (_chk_gpr(rn, allow_31=rn_is_sp) << 5) | _chk_gpr(rt))

    def str_uoff(self, rt: int, rn: int, byte_off: int = 0, rn_is_sp: bool = False) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) <= 0xFFF
        self.emit(0xF9000000 | ((byte_off // 8) << 10) | (_chk_gpr(rn, allow_31=rn_is_sp) << 5) | _chk_gpr(rt, allow_31=True))

    def ldr_w_uoff(self, rt: int, rn: int, byte_off: int = 0, rn_is_sp: bool = False) -> None:
        assert byte_off >= 0 and byte_off % 4 == 0 and (byte_off // 4) <= 0xFFF
        self.emit(0xB9400000 | ((byte_off // 4) << 10) | (_chk_gpr(rn, allow_31=rn_is_sp) << 5) | _chk_gpr(rt))

    def str_w_uoff(self, rt: int, rn: int, byte_off: int = 0, rn_is_sp: bool = False) -> None:
        assert byte_off >= 0 and byte_off % 4 == 0 and (byte_off // 4) <= 0xFFF
        self.emit(0xB9000000 | ((byte_off // 4) << 10) | (_chk_gpr(rn, allow_31=rn_is_sp) << 5) | _chk_gpr(rt, allow_31=True))

    def ldrh_uoff(self, rt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 2 == 0 and (byte_off // 2) <= 0xFFF
        self.emit(0x79400000 | ((byte_off // 2) << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def ldrb_uoff(self, rt: int, rn: int, byte_off: int = 0) -> None:
        assert 0 <= byte_off <= 0xFFF
        self.emit(0x39400000 | (byte_off << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def strb_uoff(self, rt: int, rn: int, byte_off: int = 0) -> None:
        assert 0 <= byte_off <= 0xFFF
        self.emit(0x39000000 | (byte_off << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rt, allow_31=True))

    def ldr_reg_lsl3(self, rt: int, rn: int, rm: int) -> None:
        # LDR Xt, [Xn, Xm, LSL #3]
        self.emit(0xF8607800 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def str_reg_lsl3(self, rt: int, rn: int, rm: int) -> None:
        # STR Xt, [Xn, Xm, LSL #3]
        self.emit(0xF8207800 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rt, allow_31=True))

    def stp_pre(self, rt1: int, rt2: int, rn: int, byte_off: int, rn_is_sp: bool = True) -> None:
        assert byte_off % 8 == 0 and -512 <= byte_off <= 504
        imm7 = (byte_off // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (_chk_gpr(rt2) << 10) | (_chk_gpr(rn, allow_31=rn_is_sp) << 5) | _chk_gpr(rt1))

    def ldp_post(self, rt1: int, rt2: int, rn: int, byte_off: int, rn_is_sp: bool = True) -> None:
        assert byte_off % 8 == 0 and -512 <= byte_off <= 504
        imm7 = (byte_off // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (_chk_gpr(rt2) << 10) | (_chk_gpr(rn, allow_31=rn_is_sp) << 5) | _chk_gpr(rt1))

    def stp_off(self, rt1: int, rt2: int, rn: int, byte_off: int, rn_is_sp: bool = True) -> None:
        assert byte_off % 8 == 0 and -512 <= byte_off <= 504
        imm7 = (byte_off // 8) & 0x7F
        self.emit(0xA9000000 | (imm7 << 15) | (_chk_gpr(rt2) << 10) | (_chk_gpr(rn, allow_31=rn_is_sp) << 5) | _chk_gpr(rt1))

    def ldp_off(self, rt1: int, rt2: int, rn: int, byte_off: int, rn_is_sp: bool = True) -> None:
        assert byte_off % 8 == 0 and -512 <= byte_off <= 504
        imm7 = (byte_off // 8) & 0x7F
        self.emit(0xA9400000 | (imm7 << 15) | (_chk_gpr(rt2) << 10) | (_chk_gpr(rn, allow_31=rn_is_sp) << 5) | _chk_gpr(rt1))

    # ------------------------------------------------------------------
    # FP64 / NEON 128-bit Loads & Stores
    # ------------------------------------------------------------------
    def ldr_d_uoff(self, vt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) <= 0xFFF
        self.emit(0xFD400000 | ((byte_off // 8) << 10) | (_chk_gpr(rn) << 5) | _chk_vec(vt))

    def str_d_uoff(self, vt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) <= 0xFFF
        self.emit(0xFD000000 | ((byte_off // 8) << 10) | (_chk_gpr(rn) << 5) | _chk_vec(vt))

    def ldr_d_post(self, vt: int, rn: int, byte_off: int) -> None:
        assert -256 <= byte_off <= 255
        self.emit(0xFC400400 | ((byte_off & 0x1FF) << 12) | (_chk_gpr(rn) << 5) | _chk_vec(vt))

    def str_d_post(self, vt: int, rn: int, byte_off: int) -> None:
        assert -256 <= byte_off <= 255
        self.emit(0xFC000400 | ((byte_off & 0x1FF) << 12) | (_chk_gpr(rn) << 5) | _chk_vec(vt))

    def ldr_d_reg_lsl3(self, vt: int, rn: int, rm: int) -> None:
        self.emit(0xFC607800 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_vec(vt))

    def str_d_reg_lsl3(self, vt: int, rn: int, rm: int) -> None:
        self.emit(0xFC207800 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_vec(vt))

    def ldr_q_uoff(self, vt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 16 == 0 and (byte_off // 16) <= 0xFFF
        self.emit(0x3DC00000 | ((byte_off // 16) << 10) | (_chk_gpr(rn) << 5) | _chk_vec(vt))

    def str_q_uoff(self, vt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 16 == 0 and (byte_off // 16) <= 0xFFF
        self.emit(0x3D800000 | ((byte_off // 16) << 10) | (_chk_gpr(rn) << 5) | _chk_vec(vt))

    def ldr_q_post(self, vt: int, rn: int, byte_off: int) -> None:
        assert -256 <= byte_off <= 255
        self.emit(0x3CC00400 | ((byte_off & 0x1FF) << 12) | (_chk_gpr(rn) << 5) | _chk_vec(vt))

    def str_q_post(self, vt: int, rn: int, byte_off: int) -> None:
        assert -256 <= byte_off <= 255
        self.emit(0x3C800400 | ((byte_off & 0x1FF) << 12) | (_chk_gpr(rn) << 5) | _chk_vec(vt))

    def ldp_q_off(self, vt1: int, vt2: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off % 16 == 0 and -1024 <= byte_off <= 1008
        imm7 = (byte_off // 16) & 0x7F
        self.emit(0xAD400000 | (imm7 << 15) | (_chk_vec(vt2) << 10) | (_chk_gpr(rn) << 5) | _chk_vec(vt1))

    def stp_q_off(self, vt1: int, vt2: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off % 16 == 0 and -1024 <= byte_off <= 1008
        imm7 = (byte_off // 16) & 0x7F
        self.emit(0xAD000000 | (imm7 << 15) | (_chk_vec(vt2) << 10) | (_chk_gpr(rn) << 5) | _chk_vec(vt1))

    def ldp_q_post(self, vt1: int, vt2: int, rn: int, byte_off: int) -> None:
        assert byte_off % 16 == 0 and -1024 <= byte_off <= 1008
        imm7 = (byte_off // 16) & 0x7F
        self.emit(0xACC00000 | (imm7 << 15) | (_chk_vec(vt2) << 10) | (_chk_gpr(rn) << 5) | _chk_vec(vt1))

    def stp_q_post(self, vt1: int, vt2: int, rn: int, byte_off: int) -> None:
        assert byte_off % 16 == 0 and -1024 <= byte_off <= 1008
        imm7 = (byte_off // 16) & 0x7F
        self.emit(0xAC800000 | (imm7 << 15) | (_chk_vec(vt2) << 10) | (_chk_gpr(rn) << 5) | _chk_vec(vt1))

    def ldp_d_off(self, vt1: int, vt2: int, rn: int, byte_off: int = 0, rn_is_sp: bool = False) -> None:
        assert byte_off % 8 == 0 and -512 <= byte_off <= 504
        imm7 = (byte_off // 8) & 0x7F
        self.emit(0x6D400000 | (imm7 << 15) | (_chk_vec(vt2) << 10) | (_chk_gpr(rn, allow_31=rn_is_sp) << 5) | _chk_vec(vt1))

    def stp_d_off(self, vt1: int, vt2: int, rn: int, byte_off: int = 0, rn_is_sp: bool = False) -> None:
        assert byte_off % 8 == 0 and -512 <= byte_off <= 504
        imm7 = (byte_off // 8) & 0x7F
        self.emit(0x6D000000 | (imm7 << 15) | (_chk_vec(vt2) << 10) | (_chk_gpr(rn, allow_31=rn_is_sp) << 5) | _chk_vec(vt1))

    def stp_d_pre(self, vt1: int, vt2: int, rn: int, byte_off: int, rn_is_sp: bool = True) -> None:
        assert byte_off % 8 == 0 and -512 <= byte_off <= 504
        imm7 = (byte_off // 8) & 0x7F
        self.emit(0x6D800000 | (imm7 << 15) | (_chk_vec(vt2) << 10) | (_chk_gpr(rn, allow_31=rn_is_sp) << 5) | _chk_vec(vt1))

    def ldp_d_post(self, vt1: int, vt2: int, rn: int, byte_off: int, rn_is_sp: bool = True) -> None:
        assert byte_off % 8 == 0 and -512 <= byte_off <= 504
        imm7 = (byte_off // 8) & 0x7F
        self.emit(0x6CC00000 | (imm7 << 15) | (_chk_vec(vt2) << 10) | (_chk_gpr(rn, allow_31=rn_is_sp) << 5) | _chk_vec(vt1))

    # ------------------------------------------------------------------
    # Scalar FP64 Arithmetic
    # ------------------------------------------------------------------
    def fmov_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E670000 | (_chk_gpr(rn, allow_31=True) << 5) | _chk_vec(vd))

    def fmov_x_d(self, rd: int, vn: int) -> None:
        self.emit(0x9E660000 | (_chk_vec(vn) << 5) | _chk_gpr(rd))

    def fmov_d_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E604000 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def ucvtf_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E630000 | (_chk_gpr(rn) << 5) | _chk_vec(vd))

    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E602800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E603800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E600800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E601800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmadd_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(0x1F400000 | (_chk_vec(vm) << 16) | (_chk_vec(va) << 10) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsqrt_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E61C000 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fabs_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E60C000 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fneg_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E614000 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmax_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E604800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmin_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E605800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmp_d(self, vn: int, vm: int) -> None:
        self.emit(0x1E602000 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5))

    def fcmp_d_zero(self, vn: int) -> None:
        self.emit(0x1E602008 | (_chk_vec(vn) << 5))

    def fcsel_d(self, vd: int, vn: int, vm: int, cond: str) -> None:
        cc = COND[cond.lower()]
        self.emit(0x1E600C00 | (_chk_vec(vm) << 16) | (cc << 12) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    # ------------------------------------------------------------------
    # NEON SIMD (.2D and .16B)
    # ------------------------------------------------------------------
    def dup_2d_d0(self, vd: int, vn: int) -> None:
        # DUP Vd.2D, Vn.D[0]: 0x4E080400 | (vn<<5) | vd
        self.emit(0x4E080400 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def dup_2d_x(self, vd: int, rn: int) -> None:
        # DUP Vd.2D, Xn: 0x4E080C00 | (rn<<5) | vd
        self.emit(0x4E080C00 | (_chk_gpr(rn, allow_31=True) << 5) | _chk_vec(vd))

    def ins_d_x(self, vd: int, lane: int, rn: int) -> None:
        assert lane in (0, 1)
        imm5 = 0x08 | (lane << 4)
        self.emit(0x4E001C00 | (imm5 << 16) | (_chk_gpr(rn, allow_31=True) << 5) | _chk_vec(vd))

    def ins_d_d(self, vd: int, dst_lane: int, vn: int, src_lane: int) -> None:
        assert dst_lane in (0, 1) and src_lane in (0, 1)
        imm5 = 0x08 | (dst_lane << 4)
        imm4 = src_lane << 3
        self.emit(0x6E000400 | (imm5 << 16) | (imm4 << 11) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def umov_x_d(self, rd: int, vn: int, lane: int) -> None:
        assert lane in (0, 1)
        imm5 = 0x08 | (lane << 4)
        self.emit(0x4E003C00 | (imm5 << 16) | (_chk_vec(vn) << 5) | _chk_gpr(rd))

    def mov_16b(self, vd: int, vn: int) -> None:
        self.orr_16b(vd, vn, vn)

    def movi_2d_zero(self, vd: int) -> None:
        # MOVI Vd.2D, #0 (zero-cycle rename zeroing idiom on Apple Silicon): 0x6F00E400 | vd
        self.emit(0x6F00E400 | _chk_vec(vd))

    def eor_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E201C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def and_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E201C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def bic_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E601C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def orr_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EA01C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E601C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def zip1_2d(self, vd: int, vn: int, vm: int) -> None:
        # ZIP1 Vd.2D, Vn.2D, Vm.2D
        self.emit(0x4EC03800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def zip2_2d(self, vd: int, vn: int, vm: int) -> None:
        # ZIP2 Vd.2D, Vn.2D, Vm.2D
        self.emit(0x4EC07800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60FC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60CC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmla_2d_elem(self, vd: int, vn: int, vm: int, lane: int) -> None:
        # FMLA Vd.2D, Vn.2D, Vm.D[lane]: Q=1, U=0, sz=11, L=0, H=lane => 0x4FC01000 | (H<<11) | (vm<<16) | (vn<<5) | vd
        assert lane in (0, 1)
        self.emit(0x4FC01000 | (_chk_vec(vm) << 16) | (lane << 11) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmul_2d_elem(self, vd: int, vn: int, vm: int, lane: int) -> None:
        # FMUL Vd.2D, Vn.2D, Vm.D[lane]: Q=1, U=0, sz=11, L=0, H=lane => 0x4FC09000 | (H<<11) | (vm<<16) | (vn<<5) | vd
        assert lane in (0, 1)
        self.emit(0x4FC09000 | (_chk_vec(vm) << 16) | (lane << 11) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsqrt_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE1F800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fabs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE0F800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fneg_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE0F800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60F400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmin_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0F400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def faddp_d(self, vd: int, vn: int) -> None:
        # Scalar FADDP Dd, Vn.2D: 0x7E70D800 | (vn<<5) | vd
        self.emit(0x7E70D800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmlt_2d_zero(self, vd: int, vn: int) -> None:
        # FCMLT Vd.2D, Vn.2D, #0.0: 0x4EE0E800 | (vn<<5) | vd
        self.emit(0x4EE0E800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmgt_2d_zero(self, vd: int, vn: int) -> None:
        # FCMGT Vd.2D, Vn.2D, #0.0: 0x4EE0C800 | (vn<<5) | vd
        self.emit(0x4EE0C800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        # FCMGT Vd.2D, Vn.2D, Vm.2D: 0x6EE0E400 | (vm<<16) | (vn<<5) | vd
        self.emit(0x6EE0E400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmeq_2d(self, vd: int, vn: int, vm: int) -> None:
        # FCMEQ Vd.2D, Vn.2D, Vm.2D: 0x4E60E400 | (vm<<16) | (vn<<5) | vd
        self.emit(0x4E60E400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    # ------------------------------------------------------------------
    # Link / Finalize & Emit Standalone Mach-O 64-bit Executable
    # ------------------------------------------------------------------
    def assemble(self) -> tuple[bytes, int]:
        """Resolve all labels and return (code_plus_const_bytes, code_only_len)."""
        code_len = self.pos()
        pool = self.emit_const_pool()
        words = list(self.words)
        for idx, kind, target, _extra in self.fixups:
            if target not in self.labels:
                raise ValueError(f"Unresolved label {target}")
            pc = idx * 4
            delta = self.labels[target] - pc
            if kind == "b26":
                assert delta % 4 == 0
                imm = delta >> 2
                assert -(1 << 25) <= imm < (1 << 25), f"b26 overflow to {target}: {delta}"
                words[idx] |= imm & 0x03FFFFFF
            elif kind == "b19":
                assert delta % 4 == 0
                imm = delta >> 2
                assert -(1 << 18) <= imm < (1 << 18), f"b19 overflow to {target}: {delta}"
                words[idx] |= (imm & 0x7FFFF) << 5
            elif kind == "b14":
                assert delta % 4 == 0
                imm = delta >> 2
                assert -(1 << 13) <= imm < (1 << 13), f"b14 overflow to {target}: {delta}"
                words[idx] |= (imm & 0x3FFF) << 5
            elif kind == "adr":
                assert -(1 << 20) <= delta < (1 << 20), f"adr overflow to {target}: {delta}"
                immlo = delta & 0x3
                immhi = (delta >> 2) & 0x7FFFF
                words[idx] |= (immlo << 29) | (immhi << 5)
            else:
                raise ValueError(f"Unknown fixup kind {kind}")
        blob = b"".join(struct.pack("<I", w) for w in words) + pool
        return blob, code_len


def build_macho_arm64(code_plus_pool: bytes, code_len: int) -> bytes:
    """Wrap raw ARM64 code + const pool into a standalone PIE Mach-O (ZERO dylibs)."""
    page = 0x4000
    text_vm = 0x100000000
    code_off = 0x0400
    text_end = code_off + len(code_plus_pool)
    text_pages = (text_end + page - 1) // page
    text_size = text_pages * page

    lc_pagezero = struct.pack(
        "<II16sQQQQIIII", 0x19, 72, b"__PAGEZERO", 0, text_vm, 0, 0, 0, 0, 0, 0
    )
    lc_text_seg = struct.pack(
        "<II16sQQQQIIII", 0x19, 152, b"__TEXT", text_vm, text_size, 0, text_size, 5, 5, 1, 0
    )
    # Mark only instruction bytes in __text section (const pool lives in __TEXT right after)
    sec_text = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__text", b"__TEXT", text_vm + code_off, code_len, code_off, 2, 0, 0, 0x80000400, 0, 0, 0,
    )
    lc_linkedit = struct.pack(
        "<II16sQQQQIIII", 0x19, 72, b"__LINKEDIT", text_vm + text_size, page, text_size, 0, 1, 1, 0, 0
    )
    lc_symtab = struct.pack("<IIIIII", 0x2, 24, 0, 0, 0, 0)
    lc_dysymtab = struct.pack("<II18I", 0xB, 80, *([0] * 18))
    dylink_str = b"/usr/lib/dyld\x00\x00\x00\x00\x00\x00\x00"
    lc_dylinker = struct.pack("<III", 0xE, 12 + len(dylink_str), 12) + dylink_str
    lc_build = struct.pack("<IIIIII", 0x32, 24, 1, 14 << 16, 14 << 16, 0)
    lc_main = struct.pack("<IIQQ", 0x80000028, 24, code_off, 0)

    lcs = (
        lc_pagezero + lc_text_seg + sec_text + lc_linkedit
        + lc_symtab + lc_dysymtab + lc_dylinker + lc_build + lc_main
    )
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 8, len(lcs), 0x200005, 0)
    assert len(hdr) + len(lcs) <= code_off

    img = bytearray(text_size)
    img[0 : len(hdr)] = hdr
    img[len(hdr) : len(hdr) + len(lcs)] = lcs
    img[code_off : code_off + len(code_plus_pool)] = code_plus_pool
    return bytes(img)

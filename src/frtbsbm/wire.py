"""Binary wire format FRTBSBM1 (input) and FRTBOUT1 (output)."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

INPUT_MAGIC = b"FRTBSBM1"
OUTPUT_MAGIC = b"FRTBOUT1"
WIRE_VERSION = 1

BUCKET_FLAG_OTHER = 1  # MAR21.56 / MAR21.79 simple sum of |WS_k|

RC_NAMES: tuple[str, ...] = ("GIRR", "CSR", "Equity", "Commodity", "FX")
SCEN_NAMES: tuple[str, ...] = ("Low", "Medium", "High")

HEADER_FMT = "<8s10I2d"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 64

RC_DESC_FMT = "<12I"
RC_DESC_SIZE = struct.calcsize(RC_DESC_FMT)
assert RC_DESC_SIZE == 48

BUCKET_DESC_FMT = "<4I"
BUCKET_DESC_SIZE = struct.calcsize(BUCKET_DESC_FMT)
assert BUCKET_DESC_SIZE == 16

OUT_HEADER_FMT = "<8s6I2Q2d"
OUT_HEADER_SIZE = struct.calcsize(OUT_HEADER_FMT)
assert OUT_HEADER_SIZE == 64


@dataclass(frozen=True)
class BucketSpec:
    rf_count: int
    rw: np.ndarray            # shape (rf_count,) float64 (upward RW for curvature)
    rho: np.ndarray           # shape (rf_count, rf_count) float64
    is_other: bool = False
    rw_dn: np.ndarray | None = None  # optional downward RW (MAR21.99 FAQ2); defaults to rw


@dataclass(frozen=True)
class RiskClassSpec:
    name: str
    delta_buckets: list[BucketSpec]
    delta_gamma: np.ndarray   # shape (nb_d, nb_d) float64
    vega_buckets: list[BucketSpec]
    vega_gamma: np.ndarray    # shape (nb_v, nb_v) float64
    curv_buckets: list[BucketSpec]
    curv_gamma: np.ndarray    # shape (nb_c, nb_c) float64 (already squared rho^2/gamma^2)


@dataclass(frozen=True)
class PortfolioBatch:
    risk_classes: list[RiskClassSpec]
    s_delta: np.ndarray       # (N, total_delta_rf)
    s_vega: np.ndarray        # (N, total_vega_rf)
    curv_v0: np.ndarray       # (N, total_curv_rf)
    curv_vup: np.ndarray      # (N, total_curv_rf)
    curv_vdn: np.ndarray      # (N, total_curv_rf)
    curv_sdelta: np.ndarray   # (N, total_curv_rf)
    rrao_exotic: np.ndarray   # (N,)
    rrao_other: np.ndarray    # (N,)
    rrao_exotic_rw: float = 0.01
    rrao_other_rw: float = 0.001
    flags: int = 0


@dataclass(frozen=True)
class EngineOutput:
    n_rc: int
    n_portfolios: int
    total_delta_rf: int
    total_vega_rf: int
    alt_spec_hits: int
    compute_ticks: int
    cntfrq_hz: int
    mean_total_sa: float
    max_total_sa: float
    sbm_scen: np.ndarray          # (N, 3)
    sbm_port: np.ndarray          # (N,)
    sbm_rc_max: np.ndarray        # (N,)
    rrao: np.ndarray              # (N,)
    total_sa: np.ndarray          # (N,)
    binding_scen: np.ndarray      # (N,) uint32
    alt_spec_mask: np.ndarray     # (N,) uint32
    rc_delta: np.ndarray          # (N, n_rc, 3)
    rc_vega: np.ndarray           # (N, n_rc, 3)
    rc_curv: np.ndarray           # (N, n_rc, 3)
    euler_delta_p0: np.ndarray    # (total_delta_rf,)
    euler_vega_p0: np.ndarray     # (total_vega_rf,)
    euler_delta_mean: np.ndarray  # (total_delta_rf,)
    euler_vega_mean: np.ndarray   # (total_vega_rf,)

    @property
    def compute_ms(self) -> float:
        return (self.compute_ticks * 1e3 / self.cntfrq_hz) if self.cntfrq_hz else 0.0


def encode_input(batch: PortfolioBatch) -> bytes:
    rcs = batch.risk_classes
    n_rc = len(rcs)
    n_port = int(batch.s_delta.shape[0])

    rc_descs = []
    d_bdescs: list[tuple[int, int, int, int]] = []
    v_bdescs: list[tuple[int, int, int, int]] = []
    c_bdescs: list[tuple[int, int, int, int]] = []

    delta_rw_parts: list[np.ndarray] = []
    vega_rw_parts: list[np.ndarray] = []
    curv_rw_parts: list[np.ndarray] = []
    curv_rw_dn_parts: list[np.ndarray] = []
    rho_parts: list[np.ndarray] = []
    gamma_d_parts: list[np.ndarray] = []
    gamma_v_parts: list[np.ndarray] = []
    gamma_c_parts: list[np.ndarray] = []

    d_roff = 0
    v_roff = 0
    c_roff = 0
    rho_off = 0

    # Pass 1: delta buckets across all RCs
    for rc in rcs:
        for b in rc.delta_buckets:
            rf = b.rf_count
            d_bdescs.append((d_roff, rf, BUCKET_FLAG_OTHER if b.is_other else 0, rho_off))
            delta_rw_parts.append(np.asarray(b.rw, dtype=np.float64).reshape(rf))
            rho_parts.append(np.asarray(b.rho, dtype=np.float64).reshape(rf * rf))
            d_roff += rf
            rho_off += rf * rf
        gamma_d_parts.append(np.asarray(rc.delta_gamma, dtype=np.float64).reshape(-1))

    # Pass 2: vega buckets across all RCs
    for rc in rcs:
        for b in rc.vega_buckets:
            rf = b.rf_count
            v_bdescs.append((v_roff, rf, BUCKET_FLAG_OTHER if b.is_other else 0, rho_off))
            vega_rw_parts.append(np.asarray(b.rw, dtype=np.float64).reshape(rf))
            rho_parts.append(np.asarray(b.rho, dtype=np.float64).reshape(rf * rf))
            v_roff += rf
            rho_off += rf * rf
        gamma_v_parts.append(np.asarray(rc.vega_gamma, dtype=np.float64).reshape(-1))

    # Pass 3: curv buckets across all RCs
    for rc in rcs:
        for b in rc.curv_buckets:
            rf = b.rf_count
            c_bdescs.append((c_roff, rf, BUCKET_FLAG_OTHER if b.is_other else 0, rho_off))
            rw_up = np.asarray(b.rw, dtype=np.float64).reshape(rf)
            rw_dn = rw_up if b.rw_dn is None else np.asarray(b.rw_dn, dtype=np.float64).reshape(rf)
            curv_rw_parts.append(rw_up)
            curv_rw_dn_parts.append(rw_dn)
            rho_parts.append(np.asarray(b.rho, dtype=np.float64).reshape(rf * rf))
            c_roff += rf
            rho_off += rf * rf
        gamma_c_parts.append(np.asarray(rc.curv_gamma, dtype=np.float64).reshape(-1))

    # Build RC descriptors
    d_bo = d_ro = v_bo = v_ro = c_bo = c_ro = 0
    for rc in rcs:
        nb_d = len(rc.delta_buckets)
        nr_d = sum(b.rf_count for b in rc.delta_buckets)
        nb_v = len(rc.vega_buckets)
        nr_v = sum(b.rf_count for b in rc.vega_buckets)
        nb_c = len(rc.curv_buckets)
        nr_c = sum(b.rf_count for b in rc.curv_buckets)
        rc_descs.append((d_bo, nb_d, d_ro, nr_d, v_bo, nb_v, v_ro, nr_v, c_bo, nb_c, c_ro, nr_c))
        d_bo += nb_d
        d_ro += nr_d
        v_bo += nb_v
        v_ro += nr_v
        c_bo += nb_c
        c_ro += nr_c

    total_d_rf, total_v_rf, total_c_rf = d_roff, v_roff, c_roff
    n_d_b, n_v_b, n_c_b = len(d_bdescs), len(v_bdescs), len(c_bdescs)

    buf = bytearray()
    buf += struct.pack(
        HEADER_FMT,
        INPUT_MAGIC,
        WIRE_VERSION,
        n_rc,
        n_port,
        total_d_rf,
        total_v_rf,
        total_c_rf,
        n_d_b,
        n_v_b,
        n_c_b,
        batch.flags,
        float(batch.rrao_exotic_rw),
        float(batch.rrao_other_rw),
    )
    for desc in rc_descs:
        buf += struct.pack(RC_DESC_FMT, *desc)
    for bd in d_bdescs + v_bdescs + c_bdescs:
        buf += struct.pack(BUCKET_DESC_FMT, *bd)

    def _cat(parts: list[np.ndarray]) -> bytes:
        if not parts:
            return b""
        return np.ascontiguousarray(np.concatenate(parts), dtype="<f8").tobytes()

    buf += _cat(delta_rw_parts)
    buf += _cat(vega_rw_parts)
    buf += _cat(curv_rw_parts)
    buf += _cat(curv_rw_dn_parts)
    buf += _cat(rho_parts)
    buf += _cat(gamma_d_parts + gamma_v_parts + gamma_c_parts)

    # Portfolio records packed as contiguous float64 matrix (N, record_f64s)
    sd = np.ascontiguousarray(batch.s_delta, dtype="<f8").reshape(n_port, total_d_rf)
    sv = np.ascontiguousarray(batch.s_vega, dtype="<f8").reshape(n_port, total_v_rf)
    cv0 = np.ascontiguousarray(batch.curv_v0, dtype="<f8").reshape(n_port, total_c_rf)
    cvu = np.ascontiguousarray(batch.curv_vup, dtype="<f8").reshape(n_port, total_c_rf)
    cvd = np.ascontiguousarray(batch.curv_vdn, dtype="<f8").reshape(n_port, total_c_rf)
    csd = np.ascontiguousarray(batch.curv_sdelta, dtype="<f8").reshape(n_port, total_c_rf)
    re = np.ascontiguousarray(batch.rrao_exotic, dtype="<f8").reshape(n_port, 1)
    ro = np.ascontiguousarray(batch.rrao_other, dtype="<f8").reshape(n_port, 1)
    port_mat = np.ascontiguousarray(np.hstack([sd, sv, cv0, cvu, cvd, csd, re, ro]), dtype="<f8")
    buf += port_mat.tobytes()
    return bytes(buf)


def write_input(path: Path, batch: PortfolioBatch) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_input(batch))
    return path


def decode_output(raw: bytes) -> EngineOutput:
    if len(raw) < OUT_HEADER_SIZE:
        raise ValueError(f"Output truncated: {len(raw)} < {OUT_HEADER_SIZE}")
    (
        magic, version, n_rc, n_port, total_d_rf, total_v_rf,
        alt_hits, ticks, frq, mean_sa, max_sa,
    ) = struct.unpack_from(OUT_HEADER_FMT, raw, 0)
    if magic != OUTPUT_MAGIC or version != WIRE_VERSION:
        raise ValueError(f"Invalid output header: magic={magic!r}, version={version}")

    # Per-portfolio record: 7 f64 + 2 u32 + (3 * n_rc * 3) f64
    rec_dtype = np.dtype([
        ("sbm_scen", "<f8", (3,)),
        ("sbm_port", "<f8"),
        ("sbm_rc_max", "<f8"),
        ("rrao", "<f8"),
        ("total_sa", "<f8"),
        ("binding_scen", "<u4"),
        ("alt_spec_mask", "<u4"),
        ("rc_delta", "<f8", (n_rc, 3)),
        ("rc_vega", "<f8", (n_rc, 3)),
        ("rc_curv", "<f8", (n_rc, 3)),
    ])
    off = OUT_HEADER_SIZE
    rec_bytes = n_port * rec_dtype.itemsize
    recs = np.frombuffer(raw, dtype=rec_dtype, count=n_port, offset=off).copy()
    off += rec_bytes

    def _read_f64(count: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<f8", count=count, offset=off).copy()
        off += count * 8
        return arr

    euler_d_p0 = _read_f64(total_d_rf)
    euler_v_p0 = _read_f64(total_v_rf)
    euler_d_mean = _read_f64(total_d_rf)
    euler_v_mean = _read_f64(total_v_rf)
    if off != len(raw):
        raise ValueError(f"Output size mismatch: parsed {off} B, file has {len(raw)} B")

    return EngineOutput(
        n_rc=n_rc,
        n_portfolios=n_port,
        total_delta_rf=total_d_rf,
        total_vega_rf=total_v_rf,
        alt_spec_hits=alt_hits,
        compute_ticks=ticks,
        cntfrq_hz=frq,
        mean_total_sa=mean_sa,
        max_total_sa=max_sa,
        sbm_scen=recs["sbm_scen"],
        sbm_port=recs["sbm_port"],
        sbm_rc_max=recs["sbm_rc_max"],
        rrao=recs["rrao"],
        total_sa=recs["total_sa"],
        binding_scen=recs["binding_scen"],
        alt_spec_mask=recs["alt_spec_mask"],
        rc_delta=recs["rc_delta"],
        rc_vega=recs["rc_vega"],
        rc_curv=recs["rc_curv"],
        euler_delta_p0=euler_d_p0,
        euler_vega_p0=euler_v_p0,
        euler_delta_mean=euler_d_mean,
        euler_vega_mean=euler_v_mean,
    )


def read_output(path: Path) -> EngineOutput:
    return decode_output(path.read_bytes())

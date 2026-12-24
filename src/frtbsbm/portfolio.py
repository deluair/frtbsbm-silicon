"""Real US Dealer Bank (FDIC Q3 2026) + FRED (Dec 2026) FRTB MAR21 portfolio builder.

Primary public inputs come from pinned files in data/raw/:
- fdic_dealers_q3_2026.json: Q3 2026 Call Reports (ACTIVE:1 AND INSFDIC:1)
- fred_*.csv: Dec 2026 H.15 Treasury curve, ICE BofA IG/HY OAS, H.10 FX
  (EUR/USD, USD/JPY, GBP/USD), S&P 500, VIX, WTI crude oil

Mapping & modeling assumptions disclosure:
Public FDIC Call Reports disclose aggregate trading assets (TRADE), trading liabilities
(TRADEL), foreign-office trading assets (TRFOR), and total derivative notional (OBSDIR),
not desk-level risk-factor sensitivities. This module maps each bank's reported Call
Report footprint into a reproducible multi-asset institutional book:
- Asset-class weights of adjusted net book: GIRR 50%, CSR non-sec 22%, Equity 14%,
  Commodity 4%, and FX 6.5%-12.5% (0.10 * (0.5 + fx_share), fx_share in [0.15, 0.75]).
- Hardcoded implied vols: GIRR normal vol 0.0085 (85 bps), Commodity 0.30, FX 0.095
  (Equity vol uses pinned FRED VIXCLS).
- Hardcoded non-H.10 FX spots: USD/CHF = 1.12, USD/CAD = 0.72, USD/CLP = 0.0011.
- Yield/spot proxies: US Treasury H.15 curve applied across USD/EUR/JPY/GBP GIRR curves;
  WTI crude spot (DCOILWTICO) used as spot proxy for Natural Gas and Gold options.
- RRAO gross notionals are assumed fractions of OBSDIR (1.5 bps exotic, 12 bps other).
- Default Risk Charge (MAR22 DRC) and CSR securitisations (MAR21.58-71) are excluded.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .calibration import (
    COMMODITY_DELTA_RW,
    COMMODITY_INTRA_RHO_CTY,
    COMMODITY_RHO_BASIS,
    COMMODITY_RHO_TENOR,
    CSR_NONSEC_DELTA_RW,
    CSR_RHO_NAME_INDEX,
    CSR_RHO_NAME_SINGLE,
    CSR_RHO_TENOR,
    EQUITY_DELTA_RW,
    FX_INTER_BUCKET_GAMMA,
    GIRR_CURV_RW_BASE,
    GIRR_INTER_BUCKET_GAMMA,
    RRAO_EXOTIC_RW,
    RRAO_OTHER_RW,
    SQRT2,
    commodity_inter_bucket_gamma,
    csr_inter_bucket_gamma,
    equity_inter_bucket_gamma,
    equity_intra_bucket_rho,
    fx_delta_rw,
    girr_delta_rw,
    girr_tenor_corr,
    vega_opt_maturity_corr,
    vega_rw,
)
from .wire import BucketSpec, PortfolioBatch, RiskClassSpec

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "data" / "raw"

GIRR_8_TENORS = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)
GIRR_CURRENCIES = ("USD", "EUR", "JPY", "GBP")
CSR_BUCKETS = (1, 3, 4, 6, 17, 18)
EQUITY_BUCKETS = (5, 6, 8, 12, 11)  # 11 = Other sector (MAR21.79 simple sum)
COMMODITY_BUCKETS = (2, 6, 7)       # 2=WTI Liquid, 6=NatGas, 7=Gold
FX_PAIRS = ("USD/EUR", "USD/JPY", "USD/GBP", "USD/CHF", "USD/CAD", "USD/CLP")


@dataclass(frozen=True)
class MarketSnapshot:
    as_of_date: str
    yields_pct: dict[float, float]
    ig_oas_pct: float
    hy_oas_pct: float
    eurusd: float
    usdjpy: float
    gbpusd: float
    sp500: float
    vix_pct: float
    wti_usd: float


@dataclass(frozen=True)
class DealerBank:
    cert: int
    name: str
    repdte: str
    trade_m: float       # Trading assets ($M)
    tradel_m: float      # Trading liabilities ($M)
    trfor_m: float       # Foreign-office trading assets ($M)
    obsdir_m: float      # Derivatives notional ($M)
    rbct1_m: float       # Tier 1 capital ($M)
    asset_m: float       # Total assets ($M)


def _latest_fred(filename: str) -> tuple[str, float]:
    path = RAW_DIR / filename
    last_date = ""
    last_val = float("nan")
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        next(reader)  # header
        for row in reader:
            if len(row) >= 2 and row[1] not in ("", "."):
                last_date = row[0]
                last_val = float(row[1])
    if not math.isfinite(last_val):
        raise RuntimeError(f"No valid FRED observation in {filename}")
    return last_date, last_val


def load_market_snapshot() -> MarketSnapshot:
    tenor_files = {
        0.25: "fred_dgs3mo.csv",
        0.5: "fred_dgs6mo.csv",
        1.0: "fred_dgs1.csv",
        2.0: "fred_dgs2.csv",
        3.0: "fred_dgs3.csv",
        5.0: "fred_dgs5.csv",
        10.0: "fred_dgs10.csv",
        30.0: "fred_dgs30.csv",
    }
    yields_pct: dict[float, float] = {}
    latest_date = ""
    for tenor, fname in tenor_files.items():
        dt, val = _latest_fred(fname)
        yields_pct[tenor] = val
        latest_date = max(latest_date, dt)

    _, ig_oas = _latest_fred("fred_bamlc0a0cm.csv")
    _, hy_oas = _latest_fred("fred_bamlh0a0hym2.csv")
    _, eurusd = _latest_fred("fred_dexuseu.csv")
    _, usdjpy = _latest_fred("fred_dexjpus.csv")
    _, gbpusd = _latest_fred("fred_dexusuk.csv")
    dt_sp, sp500 = _latest_fred("fred_sp500.csv")
    _, vix = _latest_fred("fred_vixcls.csv")
    _, wti = _latest_fred("fred_dcoilwtico.csv")
    latest_date = max(latest_date, dt_sp)

    return MarketSnapshot(
        as_of_date=latest_date,
        yields_pct=yields_pct,
        ig_oas_pct=ig_oas,
        hy_oas_pct=hy_oas,
        eurusd=eurusd,
        usdjpy=usdjpy,
        gbpusd=gbpusd,
        sp500=sp500,
        vix_pct=vix,
        wti_usd=wti,
    )


def load_fdic_dealers(top_n: int = 10) -> list[DealerBank]:
    raw = json.loads((RAW_DIR / "fdic_dealers_q3_2026.json").read_text(encoding="utf-8"))
    out: list[DealerBank] = []
    for item in raw["data"][:top_n]:
        r = item["data"]
        # FDIC reports values in thousands of USD -> convert to USD millions
        out.append(
            DealerBank(
                cert=int(r["CERT"]),
                name=str(r["NAME"]),
                repdte=str(r["REPDTE"]),
                trade_m=float(r.get("TRADE") or 0.0) / 1e3,
                tradel_m=float(r.get("TRADEL") or 0.0) / 1e3,
                trfor_m=float(r.get("TRFOR") or 0.0) / 1e3,
                obsdir_m=float(r.get("OBSDIR") or 0.0) / 1e3,
                rbct1_m=float(r.get("RBCT1J") or 0.0) / 1e3,
                asset_m=float(r.get("ASSET") or 0.0) / 1e3,
            )
        )
    return out


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / SQRT2))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _bs_call(spot: float, strike: float, rate: float, vol: float, t: float) -> tuple[float, float, float]:
    """Black-Scholes call price, delta*S (equity/FX SBM sensitivity), and vega*vol."""
    srt = vol * math.sqrt(t)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * t) / srt
    d2 = d1 - srt
    df = math.exp(-rate * t)
    price = spot * _norm_cdf(d1) - strike * df * _norm_cdf(d2)
    delta_s = spot * _norm_cdf(d1)          # MAR21.21-22: s_k = S * dV/dS
    vega_s = spot * _norm_pdf(d1) * math.sqrt(t) * vol  # MAR21.25: vega * sigma
    return price, delta_s, vega_s


def build_mar21_topology(mkt: MarketSnapshot | None = None) -> tuple[list[RiskClassSpec], list[str], list[str]]:
    """Build 5-risk-class Basel MAR21 topology (160 delta, 60 vega, 36 curv RFs).

    Strictly enforces:
    - MAR21.8: one GIRR curvature risk factor per currency (all curves shifted together)
    - MAR21.8 & MAR21.13: prescribed vega option maturities only {0.5, 1, 3, 5, 10}
    - MAR21.83: commodity delivery-location factor 0.999 applied only when delivery
      location differs (distinct commodity grades), not for tenor-only pairs
    - MAR21.99 FAQ2: CSR downward curvature RW capped at min(RW_k, OAS) when
      shocked credit spreads are floored at zero
    """
    if mkt is None:
        mkt = load_market_snapshot()
    delta_labels: list[str] = []
    vega_labels: list[str] = []

    # --- 1. GIRR: 4 currencies x 16 delta RFs (8 tenors x 2 curves), 20 vega, 4 curv ---
    girr_d_buckets: list[BucketSpec] = []
    girr_v_buckets: list[BucketSpec] = []
    girr_c_buckets: list[BucketSpec] = []
    vega_expiries_5 = (0.5, 1.0, 3.0, 5.0, 10.0)  # MAR21.8 prescribed maturities only

    for ccy in GIRR_CURRENCIES:
        rws = np.array([girr_delta_rw(t, ccy) for _c in range(2) for t in GIRR_8_TENORS], dtype=np.float64)
        rho = np.eye(16, dtype=np.float64)
        for i in range(16):
            ci, ti = divmod(i, 8)
            for j in range(i + 1, 16):
                cj, tj = divmod(j, 8)
                r = girr_tenor_corr(GIRR_8_TENORS[ti], GIRR_8_TENORS[tj], same_curve=(ci == cj))
                rho[i, j] = rho[j, i] = r
        girr_d_buckets.append(BucketSpec(16, rws, rho))
        for cname in ("OIS", "SWP"):
            for t in GIRR_8_TENORS:
                delta_labels.append(f"GIRR:{ccy}:{cname}:{t:g}Y")

        vrw = np.full(5, vega_rw("GIRR"), dtype=np.float64)
        vrho = np.eye(5, dtype=np.float64)
        for i in range(5):
            for j in range(i + 1, 5):
                # MAR21.94: option maturity x underlying maturity (same underlying 10Y)
                r = vega_opt_maturity_corr(vega_expiries_5[i], vega_expiries_5[j])
                vrho[i, j] = vrho[j, i] = r
        girr_v_buckets.append(BucketSpec(5, vrw, vrho))
        for t in vega_expiries_5:
            vega_labels.append(f"GIRR_V:{ccy}:{t:g}Y")

        # MAR21.8: single GIRR curvature risk factor per currency (all curves shifted together)
        crw = np.array([GIRR_CURV_RW_BASE / SQRT2], dtype=np.float64)
        crho = np.array([[1.0]], dtype=np.float64)
        girr_c_buckets.append(BucketSpec(1, crw, crho))

    girr_dg = np.full((4, 4), GIRR_INTER_BUCKET_GAMMA, dtype=np.float64)
    np.fill_diagonal(girr_dg, 1.0)
    girr_cg = girr_dg ** 2  # MAR21.101
    np.fill_diagonal(girr_cg, 1.0)
    girr_rc = RiskClassSpec("GIRR", girr_d_buckets, girr_dg, girr_v_buckets, girr_dg.copy(), girr_c_buckets, girr_cg)

    # --- 2. CSR non-sec: 6 buckets x 8 delta RFs (2 names x 4 tenors), 4x4 vega, 6x2 curv ---
    csr_d_buckets: list[BucketSpec] = []
    csr_v_buckets: list[BucketSpec] = []
    csr_c_buckets: list[BucketSpec] = []
    csr_tenors = (1.0, 3.0, 5.0, 10.0)

    for b in CSR_BUCKETS:
        rw_val = CSR_NONSEC_DELTA_RW[b]
        rws = np.full(8, rw_val, dtype=np.float64)
        rho_name = CSR_RHO_NAME_INDEX if b in (17, 18) else CSR_RHO_NAME_SINGLE
        rho = np.eye(8, dtype=np.float64)
        for i in range(8):
            ni, ti = divmod(i, 4)
            for j in range(i + 1, 8):
                nj, tj = divmod(j, 4)
                r = (1.0 if ni == nj else rho_name) * (1.0 if ti == tj else CSR_RHO_TENOR)
                rho[i, j] = rho[j, i] = r
        csr_d_buckets.append(BucketSpec(8, rws, rho))
        for n in range(2):
            for t in csr_tenors:
                delta_labels.append(f"CSR:B{b}:N{n+1}:{t:g}Y")

        oas = (mkt.hy_oas_pct if b == 18 else mkt.ig_oas_pct) / 100.0
        rw_dn_val = min(rw_val, oas)  # MAR21.99 FAQ2: cap downward RW when spread is floored at 0
        crho = np.array([[1.0, rho_name**2], [rho_name**2, 1.0]], dtype=np.float64)
        csr_c_buckets.append(
            BucketSpec(
                2,
                np.full(2, rw_val, dtype=np.float64),
                crho,
                rw_dn=np.full(2, rw_dn_val, dtype=np.float64),
            )
        )

    # Vega on first 4 CSR buckets (IG Sov, IG Fin, IG Ind, IG Tech), 4 RFs (2 names x 2 expiries)
    csr_v_exp = (1.0, 5.0)
    for b in CSR_BUCKETS[:4]:
        vrho = np.eye(4, dtype=np.float64)
        for i in range(4):
            ni, ei = divmod(i, 2)
            for j in range(i + 1, 4):
                nj, ej = divmod(j, 2)
                r = (1.0 if ni == nj else CSR_RHO_NAME_SINGLE) * vega_opt_maturity_corr(csr_v_exp[ei], csr_v_exp[ej])
                vrho[i, j] = vrho[j, i] = r
        csr_v_buckets.append(BucketSpec(4, np.full(4, vega_rw("CSR"), dtype=np.float64), vrho))
        for n in range(2):
            for e in csr_v_exp:
                vega_labels.append(f"CSR_V:B{b}:N{n+1}:{e:g}Y")

    csr_dg = np.array([[csr_inter_bucket_gamma(b, c) for c in CSR_BUCKETS] for b in CSR_BUCKETS], dtype=np.float64)
    csr_vg = np.array([[csr_inter_bucket_gamma(b, c) for c in CSR_BUCKETS[:4]] for b in CSR_BUCKETS[:4]], dtype=np.float64)
    csr_cg = csr_dg ** 2
    np.fill_diagonal(csr_cg, 1.0)
    csr_rc = RiskClassSpec("CSR", csr_d_buckets, csr_dg, csr_v_buckets, csr_vg, csr_c_buckets, csr_cg)

    # --- 3. Equity: 5 buckets (5,6,8,12,11[Other]) x 6 delta RFs, 3x4 vega, 5x2 curv ---
    eq_d_buckets: list[BucketSpec] = []
    eq_v_buckets: list[BucketSpec] = []
    eq_c_buckets: list[BucketSpec] = []

    for b in EQUITY_BUCKETS:
        is_other = (b == 11)
        rw_val = EQUITY_DELTA_RW[b]
        r_intra = equity_intra_bucket_rho(b)
        rho = np.full((6, 6), r_intra, dtype=np.float64)
        np.fill_diagonal(rho, 1.0)
        eq_d_buckets.append(BucketSpec(6, np.full(6, rw_val, dtype=np.float64), rho, is_other=is_other))
        for n in range(6):
            delta_labels.append(f"EQ:B{b}:S{n+1}")

        crho = np.array([[1.0, r_intra**2], [r_intra**2, 1.0]], dtype=np.float64)
        eq_c_buckets.append(BucketSpec(2, np.full(2, rw_val, dtype=np.float64), crho, is_other=is_other))

    eq_v_buckets_ids = (5, 8, 12)  # Large cap & Index -> LH=20 -> RW=77.78%
    eq_v_exp = (0.5, 1.0)
    for b in eq_v_buckets_ids:
        r_intra = equity_intra_bucket_rho(b)
        vrho = np.eye(4, dtype=np.float64)
        for i in range(4):
            ni, ei = divmod(i, 2)
            for j in range(i + 1, 4):
                nj, ej = divmod(j, 2)
                r = (1.0 if ni == nj else r_intra) * vega_opt_maturity_corr(eq_v_exp[ei], eq_v_exp[ej])
                vrho[i, j] = vrho[j, i] = r
        eq_v_buckets.append(BucketSpec(4, np.full(4, vega_rw("EQUITY_LARGE_INDEX"), dtype=np.float64), vrho))
        for n in range(2):
            for e in eq_v_exp:
                vega_labels.append(f"EQ_V:B{b}:S{n+1}:{e:g}Y")

    eq_dg = np.array([[equity_inter_bucket_gamma(b, c) for c in EQUITY_BUCKETS] for b in EQUITY_BUCKETS], dtype=np.float64)
    eq_vg = np.array([[equity_inter_bucket_gamma(b, c) for c in eq_v_buckets_ids] for b in eq_v_buckets_ids], dtype=np.float64)
    eq_cg = eq_dg ** 2
    np.fill_diagonal(eq_cg, 1.0)
    eq_rc = RiskClassSpec("Equity", eq_d_buckets, eq_dg, eq_v_buckets, eq_vg, eq_c_buckets, eq_cg)

    # --- 4. Commodity: 3 buckets (2=WTI, 6=NatGas, 7=Gold) x 4 delta RFs, 2x3 vega, 3x2 curv ---
    com_d_buckets: list[BucketSpec] = []
    com_v_buckets: list[BucketSpec] = []
    com_c_buckets: list[BucketSpec] = []

    for b in COMMODITY_BUCKETS:
        rw_val = COMMODITY_DELTA_RW[b]
        r_cty = COMMODITY_INTRA_RHO_CTY[b]
        rho = np.eye(4, dtype=np.float64)
        for i in range(4):
            gi, ti = divmod(i, 2)
            for j in range(i + 1, 4):
                gj, tj = divmod(j, 2)
                # MAR21.83: rho_basis (0.999) applies only when delivery location differs (gi != gj)
                r = (1.0 if gi == gj else r_cty * COMMODITY_RHO_BASIS) * (1.0 if ti == tj else COMMODITY_RHO_TENOR)
                rho[i, j] = rho[j, i] = min(1.0, r)
        com_d_buckets.append(BucketSpec(4, np.full(4, rw_val, dtype=np.float64), rho))
        for g in range(2):
            for t in ("3M", "1Y"):
                delta_labels.append(f"COM:B{b}:G{g+1}:{t}")

        crho = np.array([[1.0, r_cty**2], [r_cty**2, 1.0]], dtype=np.float64)
        com_c_buckets.append(BucketSpec(2, np.full(2, rw_val, dtype=np.float64), crho))

    com_v_ids = (2, 7)  # WTI & Gold options
    com_v_exp = (0.5, 1.0, 3.0)  # MAR21.13 prescribed maturities only
    for b in com_v_ids:
        vrho = np.eye(3, dtype=np.float64)
        for i in range(3):
            for j in range(i + 1, 3):
                vrho[i, j] = vrho[j, i] = vega_opt_maturity_corr(com_v_exp[i], com_v_exp[j])
        com_v_buckets.append(BucketSpec(3, np.full(3, vega_rw("COMMODITY"), dtype=np.float64), vrho))
        for e in com_v_exp:
            vega_labels.append(f"COM_V:B{b}:{e:g}Y")

    com_dg = np.array([[commodity_inter_bucket_gamma(b, c) for c in COMMODITY_BUCKETS] for b in COMMODITY_BUCKETS], dtype=np.float64)
    com_vg = np.array([[commodity_inter_bucket_gamma(b, c) for c in com_v_ids] for b in com_v_ids], dtype=np.float64)
    com_cg = com_dg ** 2
    np.fill_diagonal(com_cg, 1.0)
    com_rc = RiskClassSpec("Commodity", com_d_buckets, com_dg, com_v_buckets, com_vg, com_c_buckets, com_cg)

    # --- 5. FX: 6 currency pair buckets x 1 delta RF, 3x2 vega, 4x1 curv ---
    fx_d_buckets: list[BucketSpec] = []
    fx_v_buckets: list[BucketSpec] = []
    fx_c_buckets: list[BucketSpec] = []

    for pair in FX_PAIRS:
        rw_val = fx_delta_rw(pair)
        fx_d_buckets.append(BucketSpec(1, np.array([rw_val]), np.array([[1.0]])))
        delta_labels.append(f"FX:{pair}")

    for pair in FX_PAIRS[:3]:
        vrho = np.array([[1.0, vega_opt_maturity_corr(0.5, 1.0)], [vega_opt_maturity_corr(0.5, 1.0), 1.0]], dtype=np.float64)
        fx_v_buckets.append(BucketSpec(2, np.full(2, vega_rw("FX"), dtype=np.float64), vrho))
        vega_labels.append(f"FX_V:{pair}:0.5Y")
        vega_labels.append(f"FX_V:{pair}:1Y")

    for pair in FX_PAIRS[:4]:
        fx_c_buckets.append(BucketSpec(1, np.array([fx_delta_rw(pair)]), np.array([[1.0]])))

    fx_dg = np.full((6, 6), FX_INTER_BUCKET_GAMMA, dtype=np.float64)
    np.fill_diagonal(fx_dg, 1.0)
    fx_vg = np.full((3, 3), FX_INTER_BUCKET_GAMMA, dtype=np.float64)
    np.fill_diagonal(fx_vg, 1.0)
    fx_cg = np.full((4, 4), FX_INTER_BUCKET_GAMMA**2, dtype=np.float64)
    np.fill_diagonal(fx_cg, 1.0)
    fx_rc = RiskClassSpec("FX", fx_d_buckets, fx_dg, fx_v_buckets, fx_vg, fx_c_buckets, fx_cg)

    rcs = [girr_rc, csr_rc, eq_rc, com_rc, fx_rc]
    assert sum(b.rf_count for rc in rcs for b in rc.delta_buckets) == 160
    assert sum(b.rf_count for rc in rcs for b in rc.vega_buckets) == 60
    assert sum(b.rf_count for rc in rcs for b in rc.curv_buckets) == 36
    return rcs, delta_labels, vega_labels


def _bank_sensitivities(bank: DealerBank, mkt: MarketSnapshot) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Map one FDIC dealer bank's real Q3 2026 Call Report footprint into MAR21 sensitivities ($M)."""
    # Net directional trading scale (assets minus liabilities, bounded below by 25% of assets)
    net_book = max(bank.trade_m - 0.85 * bank.tradel_m, 0.25 * bank.trade_m)
    # Foreign currency share from reported TRFOR / TRADE
    fx_share = min(max(bank.trfor_m / max(bank.trade_m, 1.0), 0.15), 0.75)
    # Derivatives-to-cash ratio for option book sizing
    deriv_factor = min(max(math.log1p(bank.obsdir_m / max(bank.trade_m, 1.0)) / 5.0, 0.20), 1.0)

    s_delta = np.zeros(160, dtype=np.float64)
    s_vega = np.zeros(60, dtype=np.float64)
    cv0 = np.zeros(36, dtype=np.float64)
    cvu = np.zeros(36, dtype=np.float64)
    cvd = np.zeros(36, dtype=np.float64)
    csd = np.zeros(36, dtype=np.float64)

    # 1. GIRR (50% of net book across USD/EUR/JPY/GBP)
    # Rate DV01 sensitivity per unit decimal yield change: s_k = -Duration * Notional
    girr_book = 0.50 * net_book
    ccy_weights = (1.0 - 0.55 * fx_share, 0.28 * fx_share, 0.15 * fx_share, 0.12 * fx_share)
    tenor_weights = (0.04, 0.06, 0.10, 0.16, 0.14, 0.20, 0.20, 0.10)
    idx = 0
    cidx = 0
    for ci, cw in enumerate(ccy_weights):
        ccy_notional = girr_book * cw
        # Curve 0 (Treasury/OIS) long bonds, Curve 1 (Swap) partial hedge (-0.62x)
        for curve_idx, curve_mult in enumerate((1.0, -0.62)):
            for ti, (t, tw) in enumerate(zip(GIRR_8_TENORS, tenor_weights)):
                y = mkt.yields_pct[t] / 100.0
                mod_dur = t / (1.0 + y)
                # Sensitivity in $M per 1.0 (100%) rate shift, matching MAR21.42 decimal RW (e.g. 0.011)
                s_delta[idx] = -curve_mult * (ccy_notional * tw) * mod_dur
                idx += 1
        # MAR21.8: single GIRR curvature risk factor per currency (all curves shifted together)
        y10 = mkt.yields_pct[10.0] / 100.0
        rw_c = GIRR_CURV_RW_BASE / SQRT2
        opt_notional = 0.06 * ccy_notional * deriv_factor
        v0 = opt_notional * math.exp(-10.0 * y10)
        # Negative convexity adjustment from embedded call option
        neg_conv = 140.0 * opt_notional
        v_up = opt_notional * math.exp(-10.0 * (y10 + rw_c)) - 0.5 * neg_conv * (rw_c ** 2)
        v_dn = opt_notional * math.exp(-10.0 * (y10 - rw_c)) - 0.5 * neg_conv * (rw_c ** 2)
        s_lin = -10.0 * v0
        cv0[cidx], cvu[cidx], cvd[cidx], csd[cidx] = v0, v_up, v_dn, s_lin
        cidx += 1

    # GIRR Vega (20 RFs: 4 ccys x 5 MAR21.8 prescribed expiries)
    vidx = 0
    ir_vol = 0.0085  # ~85 bps normal vol -> scaled vega
    for ci, cw in enumerate(ccy_weights):
        for ei, exp in enumerate((0.5, 1.0, 3.0, 5.0, 10.0)):
            sign = 1.0 if (ei % 3 != 2) else -0.45
            s_vega[vidx] = sign * 0.0018 * girr_book * cw * deriv_factor * math.sqrt(exp) * (ir_vol / 0.0085)
            vidx += 1

    # 2. CSR non-sec (22% of net book, scaled by real FRED IG/HY OAS)
    csr_book = 0.22 * net_book
    csr_b_weights = (0.28, 0.22, 0.16, 0.12, 0.14, 0.08)  # B1, B3, B4, B6, B17, B18
    csr_t_weights = (0.15, 0.25, 0.35, 0.25)
    for bi, (b, bw) in enumerate(zip(CSR_BUCKETS, csr_b_weights)):
        oas = (mkt.hy_oas_pct if b == 18 else mkt.ig_oas_pct) / 100.0
        for n in range(2):
            n_mult = 0.65 if n == 0 else -0.25  # long cash bonds, partial CDS hedge
            for t, tw in zip((1.0, 3.0, 5.0, 10.0), csr_t_weights):
                spread_dur = t / (1.0 + mkt.yields_pct[5.0] / 100.0 + oas)
                s_delta[idx] = -n_mult * (csr_book * bw * tw) * spread_dur
                idx += 1
            # CSR curvature (2 names per bucket), exact MAR21.99 FAQ2 treatment:
            # upward shock uses uncapped rw_up; downward shock floors credit spread at 0
            # and caps effective downward shift & linear delta adjustment at rw_dn = min(rw_up, oas).
            rw_up = CSR_NONSEC_DELTA_RW[b]
            rw_dn = min(rw_up, oas)
            opt_n = 0.04 * csr_book * bw * deriv_factor * (0.6 if n == 0 else 0.4)
            v0 = opt_n * math.exp(-5.0 * oas)
            neg_conv_csr = 35.0 * opt_n
            v_up = opt_n * math.exp(-5.0 * (oas + rw_up)) - 0.5 * neg_conv_csr * (rw_up ** 2)
            v_dn = opt_n * math.exp(-5.0 * (oas - rw_dn)) - 0.5 * neg_conv_csr * (rw_dn ** 2)
            s_lin = -5.0 * v0
            cv0[cidx], cvu[cidx], cvd[cidx], csd[cidx] = v0, v_up, v_dn, s_lin
            cidx += 1

    for bi in range(4):
        for n in range(2):
            for e in (1.0, 5.0):
                s_vega[vidx] = (0.7 if n == 0 else -0.3) * 0.0012 * csr_book * csr_b_weights[bi] * deriv_factor * math.sqrt(e)
                vidx += 1

    # 3. Equity (14% of net book, Black-Scholes at Dec 2026 SP500 & VIX)
    eq_book = 0.14 * net_book
    eq_b_weights = (0.18, 0.18, 0.24, 0.34, 0.06)  # B5, B6, B8, B12(SP500), B11(Other)
    eq_vol = mkt.vix_pct / 100.0
    r_usd = mkt.yields_pct[1.0] / 100.0
    for bi, (b, bw) in enumerate(zip(EQUITY_BUCKETS, eq_b_weights)):
        for n in range(6):
            pos_mult = (0.28 - 0.03 * n) if n < 4 else -0.14  # long cash/calls, short hedge puts/futures
            s_delta[idx] = pos_mult * eq_book * bw
            idx += 1
        # Exact Black-Scholes short-option curvature on 2 equity underlyings per bucket
        rw_c = EQUITY_DELTA_RW[b]
        for n in range(2):
            notional = 0.08 * eq_book * bw * deriv_factor * (0.6 if n == 0 else 0.4)
            units = notional / mkt.sp500
            # Net short ATM call position -> negative gamma -> positive curvature capital!
            p0, ds0, _ = _bs_call(mkt.sp500, mkt.sp500, r_usd, eq_vol, 0.5)
            pu, _, _ = _bs_call(mkt.sp500 * (1.0 + rw_c), mkt.sp500, r_usd, eq_vol, 0.5)
            pd, _, _ = _bs_call(mkt.sp500 * (1.0 - rw_c), mkt.sp500, r_usd, eq_vol, 0.5)
            sign = -1.0 if n == 0 else 0.35
            cv0[cidx] = sign * units * p0
            cvu[cidx] = sign * units * pu
            cvd[cidx] = sign * units * pd
            csd[cidx] = sign * units * ds0
            cidx += 1

    for bi, b_idx in enumerate((0, 2, 3)):
        bw = eq_b_weights[b_idx]
        for n in range(2):
            for exp in (0.5, 1.0):
                notional = 0.08 * eq_book * bw * deriv_factor
                units = notional / mkt.sp500
                _, _, vs = _bs_call(mkt.sp500, mkt.sp500, r_usd, eq_vol, exp)
                s_vega[vidx] = (-0.5 if n == 0 else 0.85) * units * vs
                vidx += 1

    # 4. Commodity (4% of net book, WTI crude / NatGas / Gold)
    com_book = 0.04 * net_book
    com_b_weights = (0.48, 0.22, 0.30)  # B2 WTI, B6 NatGas, B7 Gold
    com_vol = 0.30
    for bi, (b, bw) in enumerate(zip(COMMODITY_BUCKETS, com_b_weights)):
        for k in range(4):
            mult = 0.40 if k < 2 else -0.18
            s_delta[idx] = mult * com_book * bw
            idx += 1
        rw_c = COMMODITY_DELTA_RW[b]
        for n in range(2):
            notional = 0.12 * com_book * bw * deriv_factor
            units = notional / mkt.wti_usd
            p0, ds0, _ = _bs_call(mkt.wti_usd, mkt.wti_usd, r_usd, com_vol, 0.5)
            pu, _, _ = _bs_call(mkt.wti_usd * (1.0 + rw_c), mkt.wti_usd, r_usd, com_vol, 0.5)
            pd, _, _ = _bs_call(mkt.wti_usd * (1.0 - rw_c), mkt.wti_usd, r_usd, com_vol, 0.5)
            sign = -0.8 if n == 0 else 0.3
            cv0[cidx] = sign * units * p0
            cvu[cidx] = sign * units * pu
            cvd[cidx] = sign * units * pd
            csd[cidx] = sign * units * ds0
            cidx += 1

    for bi, b_idx in enumerate((0, 2)):
        bw = com_b_weights[b_idx]
        for exp in (0.5, 1.0, 3.0):
            notional = 0.10 * com_book * bw * deriv_factor
            units = notional / mkt.wti_usd
            _, _, vs = _bs_call(mkt.wti_usd, mkt.wti_usd, r_usd, com_vol, exp)
            s_vega[vidx] = 0.65 * units * vs
            vidx += 1

    # 5. FX (10% of net book, scaled by foreign trading share & FRED H.10 spots)
    fx_book = 0.10 * net_book * (0.5 + fx_share)
    fx_weights = (0.34, -0.22, 0.18, -0.10, 0.12, 0.08)
    fx_spots = (mkt.eurusd, 1.0 / mkt.usdjpy, mkt.gbpusd, 1.12, 0.72, 0.0011)
    for fi, fw in enumerate(fx_weights):
        s_delta[idx] = fw * fx_book
        idx += 1

    fx_vol = 0.095
    for fi in range(3):
        spot = fx_spots[fi]
        for exp in (0.5, 1.0):
            notional = 0.10 * fx_book * abs(fx_weights[fi]) * deriv_factor
            units = notional / spot
            _, _, vs = _bs_call(spot, spot, r_usd, fx_vol, exp)
            s_vega[vidx] = (0.9 if fi != 1 else -0.5) * units * vs
            vidx += 1

    for fi in range(4):
        spot = fx_spots[fi]
        rw_c = fx_delta_rw(FX_PAIRS[fi])
        notional = 0.10 * fx_book * abs(fx_weights[fi]) * deriv_factor
        units = notional / spot
        p0, ds0, _ = _bs_call(spot, spot, r_usd, fx_vol, 0.5)
        pu, _, _ = _bs_call(spot * (1.0 + rw_c), spot, r_usd, fx_vol, 0.5)
        pd, _, _ = _bs_call(spot * (1.0 - rw_c), spot, r_usd, fx_vol, 0.5)
        sign = -0.85 if fi % 2 == 0 else 0.40
        cv0[cidx] = sign * units * p0
        cvu[cidx] = sign * units * pu
        cvd[cidx] = sign * units * pd
        csd[cidx] = sign * units * ds0
        cidx += 1

    assert idx == 160 and vidx == 60 and cidx == 36
    # RRAO gross notional (MAR23.8): small exotic fraction of OBSDIR + structured residual
    rrao_exotic = 0.00015 * bank.obsdir_m   # 1.5 bps of total derivatives notional as exotic underlying
    rrao_other = 0.0012 * bank.obsdir_m     # 12 bps as other residual risk (e.g. gap/correlation)
    return s_delta, s_vega, cv0, cvu, cvd, csd, rrao_exotic, rrao_other


def build_empirical_batch(n_portfolios: int = 10_000, seed: int = 20261224) -> tuple[PortfolioBatch, list[DealerBank], MarketSnapshot, list[str], list[str]]:
    """Build the 10,000-portfolio US dealer bank FRTB-SBM empirical & stress batch.

    Portfolios 0..9:   Top 10 FDIC-insured US dealer banks (Q3 2026 Call Reports).
    Portfolios 10..N-1: Deterministic desk stress, curve-twist, and hedge-rebalance
                        scenarios anchored to the 10 dealer bank books so all three
                        MAR21.6 correlation scenarios (Low, Med, High) and MAR21.4(5)(b)
                        transitions occur naturally in the 10,000-portfolio sweep.
    """
    mkt = load_market_snapshot()
    dealers = load_fdic_dealers(top_n=10)
    rcs, d_labels, v_labels = build_mar21_topology(mkt)

    n_banks = len(dealers)
    assert n_portfolios >= n_banks

    s_delta = np.zeros((n_portfolios, 160), dtype=np.float64)
    s_vega = np.zeros((n_portfolios, 60), dtype=np.float64)
    cv0 = np.zeros((n_portfolios, 36), dtype=np.float64)
    cvu = np.zeros((n_portfolios, 36), dtype=np.float64)
    cvd = np.zeros((n_portfolios, 36), dtype=np.float64)
    csd = np.zeros((n_portfolios, 36), dtype=np.float64)
    rrao_ex = np.zeros(n_portfolios, dtype=np.float64)
    rrao_ot = np.zeros(n_portfolios, dtype=np.float64)

    for i, bank in enumerate(dealers):
        sd, sv, c0, cu, cd, cs, re, ro = _bank_sensitivities(bank, mkt)
        s_delta[i] = sd
        s_vega[i] = sv
        cv0[i] = c0
        cvu[i] = cu
        cvd[i] = cd
        csd[i] = cs
        rrao_ex[i] = re
        rrao_ot[i] = ro

    # Generate remaining desk rebalance / stress / hedging scenarios deterministically
    rng = np.random.default_rng(seed)
    rem = n_portfolios - n_banks
    if rem > 0:
        base_idx = np.arange(rem) % n_banks
        # Mix directional books (High corr binds) and hedged/spread books (Low corr binds!)
        hedge_mode = (np.arange(rem) % 3)  # 0: directional, 1: curve/basis hedged, 2: cross-bucket long/short
        d_scale = rng.normal(1.0, 0.22, size=(rem, 160))
        v_scale = rng.normal(1.0, 0.25, size=(rem, 60))
        c_scale = rng.uniform(0.65, 1.45, size=(rem, 36))

        sd_rem = s_delta[base_idx] * d_scale
        # Mode 1: basis/curve-hedged RV desk (stronger offsetting legs -> Low correlation binds!)
        m1 = hedge_mode == 1
        sd_rem[m1, 8:16] *= 1.62    # USD swap offsets USD OIS
        sd_rem[m1, 24:32] *= 1.62   # EUR swap offsets EUR OIS
        sd_rem[m1, 40:48] *= 1.62   # JPY swap offsets JPY OIS
        sd_rem[m1, 56:64] *= 1.62   # GBP swap offsets GBP OIS
        sd_rem[m1, 68:72] *= -2.4   # CSR B1 name2 hedge
        sd_rem[m1, 76:80] *= -2.4   # CSR B3 name2 hedge
        sd_rem[m1, 84:88] *= -2.4   # CSR B4 name2 hedge
        sd_rem[m1, 100:104] *= -2.4 # CSR B17 index hedge
        sd_rem[m1, 112:142] *= np.tile(np.array([1.0, -0.95, 1.0, -0.95, 1.0, -0.95]), 5)
        # Mode 2: cross-bucket long/short macro desk (EUR/JPY short vs USD long, HY short vs IG long)
        m2 = hedge_mode == 2
        sd_rem[m2, 16:32] *= -1.85
        sd_rem[m2, 32:48] *= -1.85
        sd_rem[m2, 48:64] *= -1.85
        sd_rem[m2, 80:96] *= -1.65
        sd_rem[m2, 104:112] *= -2.2
        sd_rem[m2, 124:136] *= -1.45

        s_delta[n_banks:] = sd_rem
        s_vega[n_banks:] = s_vega[base_idx] * v_scale
        cv0[n_banks:] = cv0[base_idx] * c_scale
        cvu[n_banks:] = cvu[base_idx] * c_scale
        cvd[n_banks:] = cvd[base_idx] * c_scale
        csd[n_banks:] = csd[base_idx] * c_scale
        rrao_ex[n_banks:] = rrao_ex[base_idx] * rng.uniform(0.8, 1.25, size=rem)
        rrao_ot[n_banks:] = rrao_ot[base_idx] * rng.uniform(0.8, 1.25, size=rem)

    batch = PortfolioBatch(
        risk_classes=rcs,
        s_delta=s_delta,
        s_vega=s_vega,
        curv_v0=cv0,
        curv_vup=cvu,
        curv_vdn=cvd,
        curv_sdelta=csd,
        rrao_exotic=rrao_ex,
        rrao_other=rrao_ot,
        rrao_exotic_rw=RRAO_EXOTIC_RW,
        rrao_other_rw=RRAO_OTHER_RW,
    )
    return batch, dealers, mkt, d_labels, v_labels

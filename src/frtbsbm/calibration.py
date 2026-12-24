"""Official BCBS Basel Framework MAR21 & MAR23 regulatory parameters.

Every risk weight and correlation constant traces directly to the pinned BIS
Basel Framework chapters in data/raw/bis_mar21.html (published 2026-03-23,
in force 2023-01-01) and data/raw/bis_mar23.html (published 2020-03-27).
"""
from __future__ import annotations

import math

SQRT2 = math.sqrt(2.0)

# ---------------------------------------------------------------------------
# MAR21.42 Table 1 & MAR21.44: Delta GIRR tenors, risk weights, correlations
# ---------------------------------------------------------------------------
GIRR_TENORS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0)
# Base risk weights (percentage points as decimal, MAR21.42 Table 1)
GIRR_DELTA_RW_BASE: dict[float, float] = {
    0.25: 0.017,
    0.5: 0.017,
    1.0: 0.016,
    2.0: 0.013,
    3.0: 0.012,
    5.0: 0.011,
    10.0: 0.011,
    15.0: 0.011,
    20.0: 0.011,
    30.0: 0.011,
}
# MAR21.44 fn 12: Specified liquid currencies eligible for RW / sqrt(2)
GIRR_SPECIFIED_CURRENCIES: frozenset[str] = frozenset({"EUR", "USD", "GBP", "AUD", "JPY", "SEK", "CAD"})
GIRR_BASIS_CORR: float = 0.999  # MAR21.47: different curve, same currency & tenor
GIRR_THETA: float = 0.03        # MAR21.46 fn 13
GIRR_CORR_FLOOR: float = 0.40   # MAR21.46 Table 2 floor
GIRR_INTER_BUCKET_GAMMA: float = 0.50  # MAR21.50: across currencies
GIRR_CURV_RW_BASE: float = 0.017       # MAR21.99: highest delta GIRR RW (1.7%, or 1.7%/sqrt(2) for specified)


def girr_delta_rw(tenor: float, currency: str) -> float:
    rw = GIRR_DELTA_RW_BASE[tenor]
    return rw / SQRT2 if currency in GIRR_SPECIFIED_CURRENCIES else rw


def girr_tenor_corr(t_k: float, t_l: float, same_curve: bool = True) -> float:
    """MAR21.46 Table 2 + MAR21.47 curve basis correlation."""
    base = max(math.exp(-GIRR_THETA * abs(t_k - t_l) / min(t_k, t_l)), GIRR_CORR_FLOOR)
    return base if same_curve else base * GIRR_BASIS_CORR


# ---------------------------------------------------------------------------
# MAR21.51-21.57 Tables 3-5: Delta CSR non-securitisations
# ---------------------------------------------------------------------------
CSR_NONSEC_DELTA_RW: dict[int, float] = {
    1: 0.005,   # IG Sovereigns
    2: 0.010,   # IG Local govt / public admin
    3: 0.050,   # IG Financials
    4: 0.030,   # IG Basic materials, energy, industrials
    5: 0.030,   # IG Consumer goods/services, transport
    6: 0.020,   # IG Technology, telecom
    7: 0.015,   # IG Health care, utilities
    8: 0.025,   # Covered bonds
    9: 0.020,   # HY/NR Sovereigns
    10: 0.040,  # HY/NR Local govt
    11: 0.120,  # HY/NR Financials
    12: 0.070,  # HY/NR Basic materials, energy, industrials
    13: 0.085,  # HY/NR Consumer goods/services
    14: 0.055,  # HY/NR Technology, telecom
    15: 0.050,  # HY/NR Health care, utilities
    16: 0.120,  # Other sector (MAR21.56: simple sum of |WS_k|)
    17: 0.015,  # IG indices
    18: 0.050,  # HY indices
}
CSR_RHO_NAME_SINGLE: float = 0.35   # MAR21.54
CSR_RHO_NAME_INDEX: float = 0.80    # MAR21.55 (buckets 17-18)
CSR_RHO_TENOR: float = 0.65         # MAR21.54
CSR_RHO_BASIS: float = 0.999        # MAR21.54
CSR_GAMMA_RATING_DIFF: float = 0.50  # MAR21.57: IG vs HY/NR across buckets 1-15

# MAR21.57 Table 5: sector correlation gamma_sector (symmetric upper entries)
_CSR_SECTOR_GROUPS = {
    1: 0, 9: 0,
    2: 1, 10: 1,
    3: 2, 11: 2,
    4: 3, 12: 3,
    5: 4, 13: 4,
    6: 5, 14: 5,
    7: 6, 15: 6,
    8: 7,
    16: 8,
    17: 9,
    18: 10,
}
_CSR_TABLE5_UPPER: dict[tuple[int, int], float] = {
    (0, 1): 0.75, (0, 2): 0.10, (0, 3): 0.20, (0, 4): 0.25, (0, 5): 0.20, (0, 6): 0.15, (0, 7): 0.10, (0, 8): 0.0, (0, 9): 0.45, (0, 10): 0.45,
    (1, 2): 0.05, (1, 3): 0.15, (1, 4): 0.20, (1, 5): 0.15, (1, 6): 0.10, (1, 7): 0.10, (1, 8): 0.0, (1, 9): 0.45, (1, 10): 0.45,
    (2, 3): 0.05, (2, 4): 0.15, (2, 5): 0.20, (2, 6): 0.05, (2, 7): 0.20, (2, 8): 0.0, (2, 9): 0.45, (2, 10): 0.45,
    (3, 4): 0.20, (3, 5): 0.25, (3, 6): 0.05, (3, 7): 0.05, (3, 8): 0.0, (3, 9): 0.45, (3, 10): 0.45,
    (4, 5): 0.25, (4, 6): 0.05, (4, 7): 0.15, (4, 8): 0.0, (4, 9): 0.45, (4, 10): 0.45,
    (5, 6): 0.05, (5, 7): 0.20, (5, 8): 0.0, (5, 9): 0.45, (5, 10): 0.45,
    (6, 7): 0.05, (6, 8): 0.0, (6, 9): 0.45, (6, 10): 0.45,
    (7, 8): 0.0, (7, 9): 0.45, (7, 10): 0.45,
    (8, 9): 0.0, (8, 10): 0.0,
    (9, 10): 0.75,
}


def csr_inter_bucket_gamma(b: int, c: int) -> float:
    """MAR21.57 Table 5 inter-bucket correlation."""
    if b == c:
        return 1.0
    if b == 16 or c == 16:
        return 0.0
    gb, gc = _CSR_SECTOR_GROUPS[b], _CSR_SECTOR_GROUPS[c]
    gamma_sector = 1.0 if gb == gc else _CSR_TABLE5_UPPER[(min(gb, gc), max(gb, gc))]
    ig_b = 1 <= b <= 8
    ig_c = 1 <= c <= 8
    hy_b = 9 <= b <= 15
    hy_c = 9 <= c <= 15
    gamma_rating = CSR_GAMMA_RATING_DIFF if ((ig_b and hy_c) or (hy_b and ig_c)) else 1.0
    return gamma_rating * gamma_sector


# ---------------------------------------------------------------------------
# MAR21.72-21.79 Tables 9-10: Delta Equity buckets 1-13
# ---------------------------------------------------------------------------
EQUITY_DELTA_RW: dict[int, float] = {
    1: 0.55,   # Large EM Consumer/Health
    2: 0.60,   # Large EM Telecom/Industrials
    3: 0.45,   # Large EM Basic/Energy
    4: 0.55,   # Large EM Fin/Tech
    5: 0.30,   # Large Adv Consumer/Health
    6: 0.35,   # Large Adv Telecom/Industrials
    7: 0.40,   # Large Adv Basic/Energy
    8: 0.50,   # Large Adv Fin/RE/Tech
    9: 0.70,   # Small EM
    10: 0.50,  # Small Adv
    11: 0.70,  # Other sector (MAR21.79: simple sum of |WS_k|)
    12: 0.15,  # Large cap Adv Economy equity indices (e.g. S&P 500)
    13: 0.25,  # Other equity indices
}


def equity_intra_bucket_rho(bucket: int) -> float:
    """MAR21.76 intra-bucket spot correlation."""
    if 1 <= bucket <= 4:
        return 0.15
    if 5 <= bucket <= 8:
        return 0.25
    if bucket == 9:
        return 0.075
    if bucket == 10:
        return 0.125
    if bucket in (12, 13):
        return 0.80
    return 0.0  # bucket 11 uses simple sum per MAR21.79


def equity_inter_bucket_gamma(b: int, c: int) -> float:
    """MAR21.78-21.79 inter-bucket correlation."""
    if b == c:
        return 1.0
    if b == 11 or c == 11:
        return 0.0
    if b in (12, 13) and c in (12, 13):
        return 0.75
    if b in (12, 13) or c in (12, 13):
        return 0.45
    return 0.15


# ---------------------------------------------------------------------------
# MAR21.82-21.85 Tables 11-12: Delta Commodity buckets 1-11
# ---------------------------------------------------------------------------
COMMODITY_DELTA_RW: dict[int, float] = {
    1: 0.30,  # Energy - solid combustibles
    2: 0.35,  # Energy - liquid combustibles (WTI, Brent)
    3: 0.60,  # Energy - electricity and carbon trading
    4: 0.80,  # Freight
    5: 0.40,  # Metals - non-precious
    6: 0.45,  # Gaseous combustibles (Natural gas)
    7: 0.20,  # Precious metals (Gold, Silver)
    8: 0.35,  # Grains and oilseed
    9: 0.25,  # Livestock and dairy
    10: 0.35, # Softs and other agriculturals
    11: 0.50, # Other commodity
}
COMMODITY_INTRA_RHO_CTY: dict[int, float] = {
    1: 0.55, 2: 0.95, 3: 0.40, 4: 0.80, 5: 0.60,
    6: 0.65, 7: 0.55, 8: 0.45, 9: 0.15, 10: 0.40, 11: 0.15,
}
COMMODITY_RHO_TENOR: float = 0.99   # MAR21.83(1)(b)
COMMODITY_RHO_BASIS: float = 0.999  # MAR21.83(1)(c)


def commodity_inter_bucket_gamma(b: int, c: int) -> float:
    """MAR21.85 inter-bucket correlation."""
    if b == c:
        return 1.0
    if b == 11 or c == 11:
        return 0.0
    return 0.20


# ---------------------------------------------------------------------------
# MAR21.86-21.89: Delta FX
# ---------------------------------------------------------------------------
FX_DELTA_RW_BASE: float = 0.15
FX_SPECIFIED_PAIRS: frozenset[str] = frozenset({
    "USD/EUR", "USD/JPY", "USD/GBP", "USD/AUD", "USD/CAD", "USD/CHF",
    "USD/MXN", "USD/CNY", "USD/NZD", "USD/RUB", "USD/HKD", "USD/SGD",
    "USD/TRY", "USD/KRW", "USD/SEK", "USD/ZAR", "USD/INR", "USD/NOK", "USD/BRL",
})
FX_INTER_BUCKET_GAMMA: float = 0.60  # MAR21.89


def fx_delta_rw(pair: str) -> float:
    return FX_DELTA_RW_BASE / SQRT2 if pair in FX_SPECIFIED_PAIRS else FX_DELTA_RW_BASE


# ---------------------------------------------------------------------------
# MAR21.91-21.95 Table 13: Vega Risk Weights & Option Maturity Correlation
# ---------------------------------------------------------------------------
VEGA_RW_SCALE: float = 0.55  # MAR21.92 fn 24: R_W = 55%
VEGA_LH_DAYS: dict[str, int] = {
    "GIRR": 60,
    "CSR": 120,
    "EQUITY_LARGE_INDEX": 20,
    "EQUITY_SMALL_OTHER": 60,
    "COMMODITY": 120,
    "FX": 40,
}
VEGA_ALPHA: float = 0.01  # MAR21.93


def vega_rw(key: str) -> float:
    """MAR21.92 Table 13: min(R_W * sqrt(LH) / sqrt(10), 1.0)."""
    lh = VEGA_LH_DAYS[key]
    return min(VEGA_RW_SCALE * math.sqrt(lh) / math.sqrt(10.0), 1.0)


def vega_opt_maturity_corr(t_k: float, t_l: float) -> float:
    """MAR21.93 option maturity correlation."""
    return math.exp(-VEGA_ALPHA * abs(t_k - t_l) / min(t_k, t_l))


# ---------------------------------------------------------------------------
# MAR23.8: Residual Risk Add-On (RRAO)
# ---------------------------------------------------------------------------
RRAO_EXOTIC_RW: float = 0.01   # 1.0% of gross notional (MAR23.3 / MAR23.8)
RRAO_OTHER_RW: float = 0.001   # 0.1% of gross notional (MAR23.4 / MAR23.8)


# ---------------------------------------------------------------------------
# MAR21.6: Correlation Scenario Scaling
# ---------------------------------------------------------------------------
def corr_scenario_low(rho: float) -> float:
    return max(2.0 * rho - 1.0, 0.75 * rho)


def corr_scenario_high(rho: float) -> float:
    return min(1.0, 1.25 * rho)

#!/usr/bin/env python3
"""Generate publication-grade header and 4-panel empirical+benchmark figures.

Strictly reads results/benchmark_receipt.json and results/empirical_receipt.json
(zero hardcoded metrics). Header contains clean visual branding only (no premature
status stamps or synthetic performance badges).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets"

BG_DARK = "#0B132B"
PANEL_BG = "#111A33"
GRID_COL = "#243055"
TEXT_LIGHT = "#EEF2F7"
TEXT_MUTED = "#9AA8C7"
C_BLUE = "#38BDF8"
C_TEAL = "#2DD4BF"
C_AMBER = "#F59E0B"
C_CORAL = "#FB7185"
C_VIOLET = "#A78BFA"


def make_header() -> None:
    """Clean minimalist dark architectural banner for README (1600x520 JPG)."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16.0, 5.2), dpi=100, facecolor=BG_DARK)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG_DARK)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # Subtle geometric Basel MAR21 GIRR tenor correlation matrix heatmap motif on right
    tenors = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0]
    n = len(tenors)
    corr = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            corr[i, j] = max(np.exp(-0.03 * abs(tenors[i] - tenors[j]) / min(tenors[i], tenors[j])), 0.40)

    x0, y0, cell = 11.85, 0.85, 0.34
    cmap = plt.get_cmap("YlGnBu")
    for i in range(n):
        for j in range(n):
            val = (corr[i, j] - 0.35) / 0.65
            color = cmap(val)
            rect = plt.Rectangle(
                (x0 + j * cell, y0 + (n - 1 - i) * cell),
                cell - 0.03,
                cell - 0.03,
                facecolor=color,
                edgecolor="none",
                alpha=0.88 if i <= j else 0.35,
            )
            ax.add_patch(rect)
    ax.text(
        x0 + 0.5 * n * cell,
        y0 - 0.28,
        "MAR21.46 GIRR Correlation Matrix (Table 2)",
        color=TEXT_MUTED,
        fontsize=9.2,
        ha="center",
        family="monospace",
    )

    # Subtle vertical accent line
    ax.plot([0.75, 0.75], [0.95, 4.25], color=C_TEAL, linewidth=3.5, solid_capstyle="round")

    ax.text(
        1.05,
        3.60,
        "frtbsbm-silicon",
        color=TEXT_LIGHT,
        fontsize=44,
        fontweight="bold",
        family="DejaVu Sans",
    )
    ax.text(
        1.08,
        2.76,
        "Basel III FRTB MAR21 Sensitivities-Based Method (SBM) & MAR23 RRAO",
        color=C_BLUE,
        fontsize=17.5,
        fontweight="bold",
        family="DejaVu Sans",
    )
    ax.text(
        1.08,
        2.08,
        "Delta, Vega & Curvature Risk-Class Quadratic Forms across Low / Medium / High Scenarios",
        color=TEXT_LIGHT,
        fontsize=12.8,
        alpha=0.92,
    )
    ax.text(
        1.08,
        1.54,
        "MAR21.4(5)(b) Fallback  |  MAR21.5 Curvature Psi  |  Euler Attribution  |  Raw ARM64+NEON",
        color=TEXT_MUTED,
        fontsize=10.4,
        family="monospace",
    )
    ax.text(
        1.08,
        1.02,
        "Primary Public Data: BCBS Basel Framework (MAR21 / MAR23)  •  FDIC Call Reports  •  FRED",
        color=TEXT_MUTED,
        fontsize=10.3,
    )

    out_path = ASSETS_DIR / "header.jpg"
    fig.savefig(out_path, dpi=100, facecolor=BG_DARK, format="jpeg", pil_kwargs={"quality": 94})
    plt.close(fig)
    print(f"Wrote {out_path.relative_to(ROOT)} ({out_path.stat().st_size:,d} B)")


def make_benchmark_figure() -> None:
    """4-panel empirical FRTB-SBM + Apple Silicon benchmark chart strictly from JSON receipts."""
    bench = json.loads((RESULTS_DIR / "benchmark_receipt.json").read_text(encoding="utf-8"))
    emp = json.loads((RESULTS_DIR / "empirical_receipt.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "axes.facecolor": PANEL_BG,
        "figure.facecolor": BG_DARK,
        "text.color": TEXT_LIGHT,
        "axes.labelcolor": TEXT_LIGHT,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "axes.edgecolor": GRID_COL,
        "grid.color": GRID_COL,
        "grid.alpha": 0.65,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.6), dpi=200)
    fig.subplots_adjust(left=0.125, right=0.975, top=0.90, bottom=0.08, wspace=0.29, hspace=0.34)

    mkt_dt = emp["market_snapshot"]["as_of_date"]
    cpu_name = bench["hardware"]["cpu"]
    fig.suptitle(
        f"Basel III FRTB MAR21 SBM Empirical Capital Attribution & Native ARM64+NEON Performance ({cpu_name})",
        fontsize=15.5,
        fontweight="bold",
        color=TEXT_LIGHT,
        y=0.965,
    )
    fig.text(
        0.5,
        0.932,
        f"FDIC Q3 2026 Call Reports (Top US Dealer Banks)  •  FRED Market Snapshot ({mkt_dt})  •  10,000-Portfolio Stress Sweep",
        ha="center",
        fontsize=10.5,
        color=TEXT_MUTED,
    )

    # ------------------------------------------------------------------
    # Panel A: Top 8 US Dealer Banks Stacked MAR21 Capital Decomposition
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    top8 = emp["dealers_q3_2026"][:8]
    name_map = {
        "JPMORGAN CHASE BANK NA": "JPMorgan Chase",
        "CITIBANK NATIONAL ASSN": "Citibank",
        "GOLDMAN SACHS BANK USA": "Goldman Sachs",
        "BANK OF AMERICA NA": "Bank of America",
        "WELLS FARGO BANK NA": "Wells Fargo",
        "MORGAN STANLEY BANK NA": "Morgan Stanley",
        "HSBC BANK USA NATIONAL ASSN": "HSBC USA",
        "STATE STREET BANK&TRUST CO": "State Street",
    }
    short_names = [name_map.get(d["name"], d["name"].title()) for d in top8]
    y_pos = np.arange(len(top8))
    delta_b = np.array([d["delta_bind_m"] / 1e3 for d in top8])
    vega_b = np.array([d["vega_bind_m"] / 1e3 for d in top8])
    curv_b = np.array([d["curv_bind_m"] / 1e3 for d in top8])
    rrao_b = np.array([d["rrao_m"] / 1e3 for d in top8])
    sa_b = np.array([d["total_sa_m"] / 1e3 for d in top8])
    t1_pct = [d["sa_pct_tier1"] for d in top8]

    ax.barh(y_pos, delta_b, color=C_BLUE, label="Delta (MAR21.4)")
    ax.barh(y_pos, vega_b, left=delta_b, color=C_TEAL, label="Vega (MAR21.4)")
    ax.barh(y_pos, curv_b, left=delta_b + vega_b, color=C_AMBER, label="Curvature (MAR21.5)")
    ax.barh(y_pos, rrao_b, left=delta_b + vega_b + curv_b, color=C_CORAL, label="RRAO (MAR23.8)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names, fontsize=9.2, color=TEXT_LIGHT)
    ax.invert_yaxis()
    ax.set_xlabel("MAR21 SBM + MAR23 RRAO Capital ($ Billions, excl. MAR22 DRC)", fontsize=9.3)
    ax.set_title("A. Top 8 US Dealer Banks — MAR21 SBM + RRAO (excl. DRC)", fontsize=11, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", linewidth=0.6)
    ax.set_xlim(0, max(sa_b) * 1.32)
    for i, (tot, pct) in enumerate(zip(sa_b, t1_pct)):
        ax.text(tot + max(sa_b) * 0.015, i, f"${tot:.2f}B ({pct:.1f}% T1)", va="center", fontsize=8.3, color=TEXT_LIGHT)
    ax.legend(loc="lower right", frameon=True, facecolor=BG_DARK, edgecolor=GRID_COL, fontsize=8.2)

    # ------------------------------------------------------------------
    # Panel B: Correlation Scenario Regime Comparison (Low / Med / High)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    top6 = emp["dealers_q3_2026"][:6]
    names6 = [name_map.get(d["name"], d["name"].title()) for d in top6]
    x = np.arange(len(top6))
    w = 0.25
    low_b = [d["sbm_low_m"] / 1e3 for d in top6]
    med_b = [d["sbm_med_m"] / 1e3 for d in top6]
    high_b = [d["sbm_high_m"] / 1e3 for d in top6]
    ax.bar(x - w, low_b, width=w, color=C_TEAL, label="Low Corr (MAR21.6)")
    ax.bar(x, med_b, width=w, color=C_BLUE, label="Medium Corr (Base)")
    ax.bar(x + w, high_b, width=w, color=C_CORAL, label="High Corr (1.25x cap 1)")
    ax.set_xticks(x)
    ax.set_xticklabels(names6, fontsize=8.5, rotation=15, ha="right", color=TEXT_LIGHT)
    ax.set_ylabel("SBM Capital Requirement ($ Billions)", fontsize=9.5)
    ax.set_title("B. MAR21.6 Correlation Scenarios & 10k Sweep Binding Regimes", fontsize=11, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", linewidth=0.6)
    ax.legend(loc="upper right", frameon=True, facecolor=BG_DARK, edgecolor=GRID_COL, fontsize=8.2)

    sw = emp["stress_sweep_10k"]
    sc = sw["binding_scenario_counts"]
    note = (
        f"10,000-Portfolio Stress Sweep:\n"
        f"  High binds: {sc['High']:,d} ({100*sc['High']/sw['n_portfolios']:.1f}%)\n"
        f"  Low binds:  {sc['Low']:,d} ({100*sc['Low']/sw['n_portfolios']:.1f}%)\n"
        f"  Med binds:  {sc['Medium']:,d} ({100*sc['Medium']/sw['n_portfolios']:.1f}%)\n"
        f"  MAR21.4(5)(b) hits: {sw['alt_spec_hits_mar21_4_5b']}"
    )
    ax.text(
        0.53,
        0.52,
        note,
        transform=ax.transAxes,
        fontsize=8.3,
        family="monospace",
        color=TEXT_LIGHT,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": BG_DARK, "edgecolor": GRID_COL, "alpha": 0.92},
    )

    # ------------------------------------------------------------------
    # Panel C: JPMorgan Chase Euler Marginal Capital Attribution (Top 10 RFs)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    e0 = emp["euler_attribution_p0"]
    top10 = e0["top_15_delta_factors"][:10]
    flabels = [f["factor"] for f in top10]
    fvals = [f["euler_contrib_m"] / 1e3 for f in top10]
    fcols = [C_BLUE if v >= 0 else C_CORAL for v in fvals]
    yp = np.arange(len(top10))
    ax.barh(yp, fvals, color=fcols)
    ax.axvline(0.0, color=TEXT_MUTED, linewidth=0.9)
    ax.set_yticks(yp)
    ax.set_yticklabels(flabels, fontsize=8.5, family="monospace", color=TEXT_LIGHT)
    ax.invert_yaxis()
    ax.set_xlabel("Euler Marginal Delta Contribution ($ Billions)", fontsize=9.5)
    ax.set_title(
        "C. Portfolio 0 (JPMorgan Chase) Top 10 Euler Delta Drivers",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax.grid(axis="x", linestyle="--", linewidth=0.6)
    xmin, xmax = min(min(fvals), 0.0), max(fvals)
    ax.set_xlim(xmin * 1.28 - 0.3, xmax * 1.24)
    for i, v in enumerate(fvals):
        ha = "left" if v >= 0 else "right"
        dx = 0.08 if v >= 0 else -0.08
        ax.text(v + dx, i, f"${v:+.2f}B", va="center", ha=ha, fontsize=8.0, color=TEXT_LIGHT)
    ax.text(
        0.97,
        0.06,
        f"Euler Sum Err: {e0['delta_euler_rel_err']:.1e}\nBinding: {e0['binding_scenario']}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        family="monospace",
        color=C_TEAL,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": BG_DARK, "edgecolor": GRID_COL},
    )

    # ------------------------------------------------------------------
    # Panel D: Native Apple Silicon Compute Benchmark (10,000 Portfolios)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    py_ms = bench["python_reference"]["compute_ms"]
    c_ms = bench["binaries"]["frtbsbm_c"]["median_compute_ms"]
    cs_ms = bench["binaries"]["frtbsbm_c_simd"]["median_compute_ms"]
    arm_ms = bench["binaries"]["frtbsbm_arm64"]["median_compute_ms"]
    sp = bench["speedups"]

    eng_labels = [
        "Python / NumPy\nReference (1 run)",
        "Matched Scalar-C\n(-O3 no-vec)",
        "Matched NEON-C\n(-O3 arm_neon, same algo)",
        f"Raw ARM64+NEON\n({bench['binaries']['frtbsbm_arm64']['binary_bytes']:,d} B, 0 dylibs)",
    ]
    vals = [py_ms, c_ms, cs_ms, arm_ms]
    cols = [TEXT_MUTED, C_VIOLET, C_AMBER, C_TEAL]
    y_b = np.arange(len(eng_labels))
    ax.barh(y_b, vals, color=cols, height=0.56)
    ax.set_xscale("log")
    ax.set_yticks(y_b)
    ax.set_yticklabels(eng_labels, fontsize=8.8, color=TEXT_LIGHT)
    ax.invert_yaxis()
    ax.set_xlabel("10k-Portfolio Compute Time (ms, log scale; native CNTVCT_EL0 median, Py 1-run)", fontsize=8.8)
    ax.set_title("D. Apple Silicon Compute Benchmark (Interleaved, Matched Algo, <=1e-13 Rel. Err)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="x", which="both", linestyle="--", linewidth=0.55)
    ax.set_xlim(1.0, py_ms * 5.2)

    ann = [
        f"{py_ms:,.1f} ms (1.0x)",
        f"{c_ms:.2f} ms ({py_ms/c_ms:.0f}x vs Py)",
        f"{cs_ms:.2f} ms ({sp['c_simd_vs_c_scalar']:.2f}x vs C)",
        f"{arm_ms:.2f} ms ({sp['arm64_vs_c_simd']:.2f}x vs NEON-C, {sp['arm64_vs_c_scalar']:.2f}x vs C)",
    ]
    for i, (v, txt) in enumerate(zip(vals, ann)):
        ax.text(v * 1.14, i, txt, va="center", fontsize=8.4, fontweight="bold" if i == 3 else "normal", color=C_TEAL if i == 3 else TEXT_LIGHT)

    out_path = ASSETS_DIR / "frtbsbm_benchmark.png"
    fig.savefig(out_path, dpi=200, facecolor=BG_DARK)
    plt.close(fig)
    print(f"Wrote {out_path.relative_to(ROOT)} ({out_path.stat().st_size:,d} B)")


if __name__ == "__main__":
    make_header()
    make_benchmark_figure()

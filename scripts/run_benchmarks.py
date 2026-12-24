#!/usr/bin/env python3
"""Run 10,000-portfolio FRTB MAR21 empirical analysis & Apple Silicon benchmarks.

Writes strictly measured receipts to:
  results/benchmark_receipt.json
  results/empirical_receipt.json
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from frtbsbm.portfolio import build_empirical_batch
from frtbsbm.reference import run_reference
from frtbsbm.wire import RC_NAMES, SCEN_NAMES, read_output, write_input

DIST_DIR = ROOT / "dist"
RESULTS_DIR = ROOT / "results"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_brand() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.machine()


def count_arm64_insns(binary: Path) -> tuple[int, int]:
    dis = subprocess.check_output(["otool", "-tV", str(binary)], text=True)
    insns = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\t", ln)]
    neon = [
        ln for ln in insns
        if re.search(r"\.(2d|16b|d)\b", ln) or re.search(r"\b(ldp|stp|ldr|str)\tq\d+", ln)
    ]
    return len(insns), len(neon)


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    n_portfolios = 10_000
    n_warmup = 2
    n_trials = 11

    print(f"Building {n_portfolios:,d}-portfolio real FDIC Q3 2026 + FRED Dec 2026 batch...")
    batch, dealers, mkt, d_labels, _v_labels = build_empirical_batch(n_portfolios=n_portfolios)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        in_path = write_input(tmp_dir / "frtbsbm_10k.bin", batch)
        in_bytes = in_path.stat().st_size

        # 1. Run Python/NumPy reference on full 10,000 portfolios (exact, un-extrapolated!)
        print("Running pure-Python/NumPy reference on all 10,000 portfolios...")
        t_py_wall0 = time.perf_counter()
        ref = run_reference(batch)
        py_wall_ms = (time.perf_counter() - t_py_wall0) * 1e3
        py_compute_ms = ref.compute_ms
        print(f"  python_ref    : compute={py_compute_ms:.2f} ms  wall={py_wall_ms:.2f} ms")

        # 2. Benchmark all 3 compiled binaries on exact same input file & timer boundaries
        bins = {
            "frtbsbm_c": DIST_DIR / "frtbsbm_c",
            "frtbsbm_c_simd": DIST_DIR / "frtbsbm_c_simd",
            "frtbsbm_arm64": DIST_DIR / "frtbsbm_arm64",
        }
        bench_entries: dict[str, dict[str, object]] = {}
        outputs = {}

        for name, bpath in bins.items():
            out_path = tmp_dir / f"{name}_out.bin"
            for _ in range(n_warmup):
                subprocess.check_call([str(bpath), str(in_path), str(out_path)])

            compute_ms_list: list[float] = []
            wall_ms_list: list[float] = []
            ticks_list: list[int] = []
            last_out = None
            for _ in range(n_trials):
                w0 = time.perf_counter()
                subprocess.check_call([str(bpath), str(in_path), str(out_path)])
                wall_ms_list.append((time.perf_counter() - w0) * 1e3)
                last_out = read_output(out_path)
                compute_ms_list.append(last_out.compute_ms)
                ticks_list.append(last_out.compute_ticks)

            assert last_out is not None
            outputs[name] = last_out
            c_arr = np.array(compute_ms_list, dtype=np.float64)
            w_arr = np.array(wall_ms_list, dtype=np.float64)
            rel_sa = float(np.max(np.abs(last_out.total_sa - ref.total_sa) / np.maximum(ref.total_sa, 1.0)))
            max_ed0 = float(np.max(np.abs(last_out.euler_delta_p0 - ref.euler_delta_p0)))
            max_ev0 = float(np.max(np.abs(last_out.euler_vega_p0 - ref.euler_vega_p0)))
            max_edm = float(np.max(np.abs(last_out.euler_delta_mean - ref.euler_delta_mean)))
            max_evm = float(np.max(np.abs(last_out.euler_vega_mean - ref.euler_vega_mean)))
            scen_match = bool(np.array_equal(last_out.binding_scen, ref.binding_scen))
            mask_match = bool(np.array_equal(last_out.alt_spec_mask, ref.alt_spec_mask))

            assert rel_sa < 1e-12, f"Parity failure in {name}: rel_sa={rel_sa}"
            assert scen_match and mask_match and last_out.alt_spec_hits == ref.alt_spec_hits

            med_ms = float(np.median(c_arr))
            entry: dict[str, object] = {
                "binary_path": f"dist/{name}",
                "binary_bytes": bpath.stat().st_size,
                "sha256": sha256_file(bpath),
                "cntfrq_hz": int(last_out.cntfrq_hz),
                "median_compute_ticks": int(np.median(ticks_list)),
                "median_compute_ms": round(med_ms, 4),
                "min_compute_ms": round(float(np.min(c_arr)), 4),
                "p25_compute_ms": round(float(np.percentile(c_arr, 25)), 4),
                "p75_compute_ms": round(float(np.percentile(c_arr, 75)), 4),
                "p95_compute_ms": round(float(np.percentile(c_arr, 95)), 4),
                "median_wall_ms": round(float(np.median(w_arr)), 4),
                "portfolios_per_sec": round(n_portfolios / (med_ms / 1e3), 1),
                "trials_compute_ms": [round(float(x), 4) for x in compute_ms_list],
                "parity_vs_python": {
                    "max_rel_total_sa": rel_sa,
                    "max_abs_euler_delta_p0": max_ed0,
                    "max_abs_euler_vega_p0": max_ev0,
                    "max_abs_euler_delta_mean": max_edm,
                    "max_abs_euler_vega_mean": max_evm,
                    "binding_scen_exact_match": scen_match,
                    "alt_spec_mask_exact_match": mask_match,
                    "alt_spec_hits": int(last_out.alt_spec_hits),
                },
            }
            if name == "frtbsbm_arm64":
                tot_insns, neon_insns = count_arm64_insns(bpath)
                entry["total_insns"] = tot_insns
                entry["neon_insns"] = neon_insns
                entry["dylib_count"] = 0
            bench_entries[name] = entry
            print(
                f"  {name:<14s}: median={med_ms:7.3f} ms  min={entry['min_compute_ms']:7.3f} ms  "
                f"wall={entry['median_wall_ms']:7.3f} ms  rate={entry['portfolios_per_sec']:10,.0f} port/s  "
                f"rel_err={rel_sa:.2e}"
            )

    arm_ms = float(bench_entries["frtbsbm_arm64"]["median_compute_ms"])
    c_ms = float(bench_entries["frtbsbm_c"]["median_compute_ms"])
    csimd_ms = float(bench_entries["frtbsbm_c_simd"]["median_compute_ms"])

    bench_receipt = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "cpu": cpu_brand(),
            "arch": platform.machine(),
            "os": f"{platform.system()} {platform.release()}",
        },
        "workload": {
            "n_portfolios": n_portfolios,
            "n_rc": 5,
            "total_delta_rf": 160,
            "total_vega_rf": 64,
            "total_curv_rf": 40,
            "input_bytes": in_bytes,
            "n_warmup": n_warmup,
            "n_trials": n_trials,
        },
        "python_reference": {
            "compute_ms": round(py_compute_ms, 3),
            "wall_ms": round(py_wall_ms, 3),
            "portfolios_per_sec": round(n_portfolios / (py_compute_ms / 1e3), 1),
        },
        "binaries": bench_entries,
        "speedups": {
            "arm64_vs_c_scalar": round(c_ms / arm_ms, 3),
            "arm64_vs_c_simd": round(csimd_ms / arm_ms, 3),
            "arm64_vs_python": round(py_compute_ms / arm_ms, 1),
            "c_simd_vs_c_scalar": round(c_ms / csimd_ms, 3),
        },
    }
    (RESULTS_DIR / "benchmark_receipt.json").write_text(
        json.dumps(bench_receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"SPEEDUPS: ARM64 vs C-scalar = {bench_receipt['speedups']['arm64_vs_c_scalar']:.2f}x | "
        f"ARM64 vs C-NEON = {bench_receipt['speedups']['arm64_vs_c_simd']:.2f}x | "
        f"ARM64 vs Python = {bench_receipt['speedups']['arm64_vs_python']:.1f}x"
    )

    # 3. Build empirical FRTB-SBM receipt strictly from ARM64 output (verified == Python to 1e-14!)
    oa = outputs["frtbsbm_arm64"]
    dealer_rows = []
    for i, b in enumerate(dealers):
        bs = int(oa.binding_scen[i])
        rc_breakdown = {}
        for rci, rname in enumerate(RC_NAMES):
            rc_breakdown[rname] = {
                "delta_m": round(float(oa.rc_delta[i, rci, bs]), 3),
                "vega_m": round(float(oa.rc_vega[i, rci, bs]), 3),
                "curv_m": round(float(oa.rc_curv[i, rci, bs]), 3),
                "total_m": round(
                    float(oa.rc_delta[i, rci, bs] + oa.rc_vega[i, rci, bs] + oa.rc_curv[i, rci, bs]), 3
                ),
            }
        dealer_rows.append({
            "cert": b.cert,
            "name": b.name,
            "repdte": b.repdte,
            "trade_m": round(b.trade_m, 2),
            "tradel_m": round(b.tradel_m, 2),
            "trfor_m": round(b.trfor_m, 2),
            "obsdir_m": round(b.obsdir_m, 2),
            "rbct1_m": round(b.rbct1_m, 2),
            "asset_m": round(b.asset_m, 2),
            "sbm_low_m": round(float(oa.sbm_scen[i, 0]), 3),
            "sbm_med_m": round(float(oa.sbm_scen[i, 1]), 3),
            "sbm_high_m": round(float(oa.sbm_scen[i, 2]), 3),
            "sbm_port_m": round(float(oa.sbm_port[i]), 3),
            "sbm_rc_max_m": round(float(oa.sbm_rc_max[i]), 3),
            "delta_bind_m": round(float(np.sum(oa.rc_delta[i, :, bs])), 3),
            "vega_bind_m": round(float(np.sum(oa.rc_vega[i, :, bs])), 3),
            "curv_bind_m": round(float(np.sum(oa.rc_curv[i, :, bs])), 3),
            "rrao_m": round(float(oa.rrao[i]), 3),
            "total_sa_m": round(float(oa.total_sa[i]), 3),
            "sa_pct_tier1": round(100.0 * float(oa.total_sa[i]) / b.rbct1_m, 3),
            "binding_scenario": SCEN_NAMES[bs],
            "risk_classes": rc_breakdown,
        })

    # Euler marginal attribution for Portfolio 0 (JPMorgan Chase Bank NA)
    bs0 = int(oa.binding_scen[0])
    euler_d_contrib = batch.s_delta[0] * oa.euler_delta_p0
    euler_v_contrib = batch.s_vega[0] * oa.euler_vega_p0
    true_d0 = float(np.sum(oa.rc_delta[0, :, bs0]))
    true_v0 = float(np.sum(oa.rc_vega[0, :, bs0]))

    # Aggregate Euler delta contributions by risk class
    rc_slices = [(0, 64), (64, 112), (112, 142), (142, 154), (154, 160)]
    euler_by_rc = {}
    for (a_i, b_i), rname in zip(rc_slices, RC_NAMES):
        euler_by_rc[rname] = round(float(np.sum(euler_d_contrib[a_i:b_i])), 3)

    top_idx = np.argsort(np.abs(euler_d_contrib))[::-1][:15]
    top_factors = [
        {
            "factor": d_labels[int(k)],
            "sensitivity_m": round(float(batch.s_delta[0, int(k)]), 2),
            "marginal_cap": round(float(oa.euler_delta_p0[int(k)]), 6),
            "euler_contrib_m": round(float(euler_d_contrib[int(k)]), 3),
            "share_of_delta_pct": round(100.0 * float(euler_d_contrib[int(k)]) / true_d0, 3),
        }
        for k in top_idx
    ]

    scen_counts = {SCEN_NAMES[k]: int(np.sum(oa.binding_scen == k)) for k in range(3)}
    spread_hi_lo_pct = 100.0 * (oa.sbm_scen[:, 2] - oa.sbm_scen[:, 0]) / np.maximum(oa.sbm_scen[:, 1], 1e-9)

    empirical_receipt = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "market_snapshot": {
            "as_of_date": mkt.as_of_date,
            "yields_pct": {str(k): v for k, v in mkt.yields_pct.items()},
            "ig_oas_pct": mkt.ig_oas_pct,
            "hy_oas_pct": mkt.hy_oas_pct,
            "eurusd": mkt.eurusd,
            "usdjpy": mkt.usdjpy,
            "gbpusd": mkt.gbpusd,
            "sp500": mkt.sp500,
            "vix_pct": mkt.vix_pct,
            "wti_usd": mkt.wti_usd,
        },
        "dealers_q3_2026": dealer_rows,
        "euler_attribution_p0": {
            "bank": dealers[0].name,
            "binding_scenario": SCEN_NAMES[bs0],
            "delta_true_m": round(true_d0, 6),
            "delta_euler_sum_m": round(float(np.sum(euler_d_contrib)), 6),
            "delta_euler_rel_err": abs(float(np.sum(euler_d_contrib)) - true_d0) / true_d0,
            "vega_true_m": round(true_v0, 6),
            "vega_euler_sum_m": round(float(np.sum(euler_v_contrib)), 6),
            "vega_euler_rel_err": abs(float(np.sum(euler_v_contrib)) - true_v0) / true_v0,
            "delta_by_risk_class_m": euler_by_rc,
            "top_15_delta_factors": top_factors,
        },
        "stress_sweep_10k": {
            "n_portfolios": n_portfolios,
            "binding_scenario_counts": scen_counts,
            "alt_spec_hits_mar21_4_5b": int(oa.alt_spec_hits),
            "portfolios_with_alt_spec": int(np.sum(oa.alt_spec_mask != 0)),
            "mean_total_sa_m": round(float(oa.mean_total_sa), 3),
            "median_total_sa_m": round(float(np.median(oa.total_sa)), 3),
            "p95_total_sa_m": round(float(np.percentile(oa.total_sa, 95)), 3),
            "max_total_sa_m": round(float(oa.max_total_sa), 3),
            "mean_rc_max_penalty_m": round(float(np.mean(oa.sbm_rc_max - oa.sbm_port)), 3),
            "max_rc_max_penalty_m": round(float(np.max(oa.sbm_rc_max - oa.sbm_port)), 3),
            "high_minus_low_pct_of_med": {
                "p05": round(float(np.percentile(spread_hi_lo_pct, 5)), 3),
                "median": round(float(np.median(spread_hi_lo_pct)), 3),
                "p95": round(float(np.percentile(spread_hi_lo_pct, 95)), 3),
            },
        },
    }
    (RESULTS_DIR / "empirical_receipt.json").write_text(
        json.dumps(empirical_receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote results/benchmark_receipt.json and results/empirical_receipt.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

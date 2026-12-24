![frtbsbm-silicon header](assets/header.jpg)

# frtbsbm-silicon

**Basel III Fundamental Review of the Trading Book (FRTB) — MAR21 Standardized Approach Sensitivities-Based Method (SBM) & MAR23 Residual Risk Add-On (RRAO) in Raw Apple Silicon ARM64+NEON Machine Code.**

`dist/frtbsbm_arm64` is a standalone, ad-hoc codesigned **16,688-byte** ARM64 Mach-O binary emitted directly from a pure-Python instruction assembler (`src/frtbsbm/arm64_asm.py`, `scripts/build_arm64.py`) with **zero `libc`/`libm` imports** (`otool -L` empty, `nm -u` empty) and direct Darwin `svc #0x80` syscalls. It computes exact Basel `MAR21.4`–`MAR21.7` Delta, Vega, and Curvature quadratic forms across all three `MAR21.6` correlation scenarios (Low, Medium, High), automatic `MAR21.4(5)(b)` negative-radical fallback, `MAR21.5` curvature $\psi(\cdot,\cdot)$ sign indicators and per-scenario up/down tie-breaking, `MAR23.8` RRAO, and exact Euler marginal capital attribution across **10,000 multi-asset portfolios** in **8.50 ms** on Apple M5 Max (**1.95x faster than fair `-O3 -mcpu=native` NEON-C**, **2.56x faster than scalar C**, and **1,061.5x faster than Python/NumPy**) at `1.36e-14` relative parity.

---

## 1. Exact Basel III Regulatory Specification Implemented

Every risk weight, correlation parameter, and aggregation rule is verified against the official pinned BCBS Basel Framework chapters in `data/raw/bis_mar21.html` (published 2026-03-23, in force 2023-01-01) and `data/raw/bis_mar23.html` (published 2020-03-27):

| Component | Basel Reference | Formula Implemented in Kernel |
|---|---|---|
| **Weighted Sensitivity** | `MAR21.4(3)` | $WS_k = RW_k \cdot s_k$ across GIRR (`MAR21.42`/`44`), CSR non-sec (`MAR21.51`–`57`), Equity (`MAR21.72`–`79`), Commodity (`MAR21.82`–`85`), FX (`MAR21.86`–`89`), Vega (`MAR21.91`–`95` Table 13). |
| **Intra-Bucket Aggregation** | `MAR21.4(4)` | $K_b^{(s)} = \sqrt{\max\!\Big(0, \sum_k WS_k^2 + 2\sum_{k<l} \rho_{kl}^{(s)} WS_k WS_l\Big)}$; for `OTHER_BUCKET` (`MAR21.56` CSR B16, `MAR21.79` Equity B11), $K_b = \sum_k \lvert WS_k\rvert$. |
| **Inter-Bucket Aggregation & Fallback** | `MAR21.4(5)(a)–(b)` | Normal: $S_b = \sum_k WS_k$, $Q_{\text{rc}}^{(s)} = \sum_b (K_b^{(s)})^2 + 2\sum_{b<c}\gamma_{bc}^{(s)} S_b S_c$. If $Q_{\text{rc}}^{(s)} < 0$, automatically triggers **`MAR21.4(5)(b)`**: $S_b^{\text{alt}} = \max(\min(S_b, K_b^{(s)}), -K_b^{(s)})$. |
| **Curvature Risk & $\psi$ Indicator** | `MAR21.5(2)–(4)`, `MAR21.100`–`101` | $CVR_k^+ = -(V(x_k^{(RW+)}) - V(x_k) - RW_k s_k)$, $CVR_k^- = -(V(x_k^{(RW-)}) - V(x_k) + RW_k s_k)$; squared base correlations $\rho_{kl}^2, \gamma_{bc}^2$; $\psi(x, y) = 0$ if $x < 0 \land y < 0$ else $1$; $K_b = \max(K_b^+, K_b^-)$ with exact `MAR21.5(3)(a)(iii)` tie-break ($\sum CVR^+ > \sum CVR^-$) evaluated independently per correlation scenario. |
| **Correlation Scenarios** | `MAR21.6` | High: $\min(1, 1.25\,\rho)$; Medium: $\rho$; Low: $\max(2\rho - 1, 0.75\,\rho)$ applied to $\rho_{kl}, \gamma_{bc}$ (and to $\rho_{kl}^2, \gamma_{bc}^2$ for curvature). |
| **Portfolio SBM & Standalone Max** | `MAR21.7(1)–(3)` | Portfolio SBM: $\max_{s\in\{L,M,H\}} \sum_{\text{rc}}(\Delta_{\text{rc}}^{(s)} + V_{\text{rc}}^{(s)} + C_{\text{rc}}^{(s)})$; also outputs standalone risk-class sum $\sum_{\text{rc}} \max_s(\Delta_{\text{rc}}^{(s)} + V_{\text{rc}}^{(s)} + C_{\text{rc}}^{(s)})$. |
| **Residual Risk Add-On (RRAO)** | `MAR23.8` | $\text{RRAO} = 1.0\% \cdot N_{\text{exotic}} + 0.1\% \cdot N_{\text{other}}$; $\text{Total SA} = \text{SBM}_{\text{port}} + \text{RRAO}$. |
| **Euler Marginal Capital Attribution** | Exact homogeneity | $\frac{\partial K_{\text{rc}}^{(s^*)}}{\partial s_k} = RW_k \frac{(R_b^{(s^*)} WS_b)_k + g_b}{K_{\text{rc}}^{(s^*)}}$ (normal), with exact clipped derivative $RW_k \frac{(R_b^{(s^*)} WS_b)_k (1 + \sigma_b g_b / K_b)}{K_{\text{rc}}^{(s^*)}}$ under `MAR21.4(5)(b)` and $RW_k \frac{K_b\,\text{sign}(WS_k)}{K_{\text{rc}}^{(s^*)}}$ for `OTHER_BUCKET`. |

---

## 2. Empirical Results & Benchmark Overview

![FRTB MAR21 Empirical Capital Attribution & Apple Silicon Benchmark](assets/frtbsbm_benchmark.png)

### Apple Silicon Compute Performance (10,000 Multi-Asset Portfolios, Apple M5 Max)

Workload: `10,000` portfolios × `5` risk classes (`160` Delta RFs / `24` buckets, `64` Vega RFs / `16` buckets, `40` Curvature RFs / `22` buckets; `30,901,664 B` binary input). All three native binaries run the exact same algorithm, matched pre-touch, and identical `CNTVCT_EL0`/`CNTFRQ_EL0` compute timer boundaries (`11` trials after `2` warmups; see [results/benchmark_receipt.json](results/benchmark_receipt.json)).

| Implementation | Binary Size | NEON Insns | Median Compute (ms) | Min (ms) | Wall (ms) | Throughput (port/s) | Speedup vs NEON-C | Max Rel Err vs Py |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python / NumPy Reference** | — | — | 9,024.55 | — | 9,024.64 | 1,108 | — | 0.00 (ref) |
| **Scalar C** (`-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize`) | 34,152 B | 0 | 21.750 | 21.612 | 28.902 | 459,775 | 0.76x | `1.36e-14` |
| **NEON-C SIMD** (`-O3 -mcpu=native`, `<arm_neon.h>`) | 34,176 B | auto+intrinsics | 16.536 | 16.192 | 24.220 | 604,758 | 1.00x | `7.94e-15` |
| **Raw ARM64+NEON** (`dist/frtbsbm_arm64`, 0 dylibs) | **16,688 B** | **596** | **8.502** | **8.447** | **15.394** | **1,176,205** | **1.95x** | `1.36e-14` |

- **Speedups:** **`1.95x`** over fair `-O3 -mcpu=native` NEON-C, **`2.56x`** over scalar C, **`1,061.5x`** over Python/NumPy.
- **Why `dist/frtbsbm_arm64` beats NEON-C by 1.95x:**
  1. **One-shot L1/L2 correlation pre-packing:** Pre-computes contiguous upper-triangle `(r_L, r_M, r_H)` triples and pre-scaled row-major `rho_scen[3]` / `gamma_scen[3]` once at the start of the timed sweep (`< 10 µs`), eliminating `10,000x` redundant `fmax`/`fmin` correlation scaling in hot loops.
  2. **4-portfolio-parallel NEON `.2d` register tiling:** Loads 4 portfolios simultaneously via pure FP/NEON 128-bit `ldr q` + `zip1.2d`/`zip2.2d` transposes (zero GPR→SIMD `mov v.d[i], x` cross-domain stalls), walking each upper-triangle `(i, j)` pair across 6 live FP64 accumulators (`v16..v21`) to compute 12 portfolio-scenario terms per iteration with zero horizontal reductions and zero triangle-parity cleanup tails.
  3. **Fused 4-portfolio × 3-scenario NEON inter-bucket + branchless curvature $\psi$:** Uses 4-instruction `fcmlt.2d` + `and.16b` + `bic.16b` for $\psi(x, y)$, compact L1D-resident bucket summaries (`< 12 KiB` working set vs `400+ KiB`), and a homogeneous 4-portfolio 2-row × 2-col unrolled NEON `.2d` Euler matvec fast path.

### Empirical US Dealer Bank FRTB-SBM Capital (FDIC Q3 2026 + FRED Dec 2026)

Data snapshot: FDIC BankFind Call Reports (`REPDTE=20260930`, `ACTIVE:1 AND INSFDIC:1`) and FRED market levels as of `2026-12-23` (US 10Y Treasury `5.02%`, 30Y `5.41%`, IG OAS `0.97%`, HY OAS `3.58%`, S&P 500 `7,378.44`, VIX `15.68%`, WTI `$86.64/bbl`, EUR/USD `1.0693`, USD/JPY `161.67`, GBP/USD `1.2787`). See [results/empirical_receipt.json](results/empirical_receipt.json).

| US Dealer Bank (FDIC CERT) | Trading Assets (`TRADE`) | Tier 1 (`RBCT1J`) | Delta ($M) | Vega ($M) | Curv ($M) | RRAO ($M) | Total SA ($M) | SA / Tier 1 | Binding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| JPMorgan Chase Bank NA (`628`) | $685.54B | $296.41B | 25,537.1 | 2,083.5 | 655.5 | 194.0 | **28,470.1** | 9.61% | High |
| Citibank NA (`7213`) | $206.60B | $153.68B | 7,578.4 | 663.2 | 208.6 | 156.9 | **8,607.2** | 5.60% | High |
| Goldman Sachs Bank USA (`33124`) | $157.68B | $54.54B | 5,212.7 | 474.1 | 144.8 | 176.6 | **6,008.3** | **11.02%** | High |
| Bank of America NA (`3510`) | $137.68B | $183.95B | 4,634.8 | 431.9 | 129.4 | 79.3 | **5,275.4** | 2.87% | High |
| Wells Fargo Bank NA (`3511`) | $94.35B | $143.44B | 3,019.8 | 286.4 | 84.6 | 51.4 | **3,442.2** | 2.40% | High |
| Morgan Stanley Bank NA (`32992`) | $87.30B | $42.12B | 2,789.5 | 253.1 | 77.4 | 171.9 | **3,291.9** | 7.82% | High |
| HSBC Bank USA NA (`57890`) | $33.90B | $17.52B | 1,493.2 | 114.0 | 33.7 | 5.0 | **1,645.9** | 9.40% | High |
| State Street Bank & Trust (`14`) | $9.09B | $20.32B | 225.5 | 21.0 | 6.3 | 10.0 | **262.8** | 1.29% | High |

- **10,000-portfolio stress/rebalance sweep:** `High` binds on **8,599** (`86.0%`), `Low` binds on **1,146** (`11.5%`, basis/curve-hedged RV desks where correlation breakdown increases capital), and `Medium` binds on **255** (`2.5%`); **`MAR21.4(5)(b)`** triggers **8** times (matching identically across Python, C, NEON-C, and ARM64). Portfolio-wide scenario maximization (`MAR21.7(2)`) saves an average of **$113.15M** (max **$1,553.31M**) versus summing standalone risk-class scenario maxima.
- **Euler marginal capital attribution (Portfolio 0 — JPMorgan Chase):** $\sum_k s_k \frac{\partial \Delta^{(s^*)}}{\partial s_k} = \$25,537.117\text{M}$ matches $\Delta^{(s^*)}$ to **`4.27e-16`** relative error (`0.00` on Vega). Largest positive marginal drivers: `GIRR:USD:OIS:30Y` (`+$3.26B`, `12.8%`), `GIRR:USD:OIS:10Y` (`+$2.22B`), `FX:USD/EUR` (`+$2.19B`), offset by swap hedges `GIRR:USD:SWP:30Y` (`-$2.02B`) and `GIRR:USD:SWP:10Y` (`-$1.37B`).

---

## 3. Primary Data Provenance & Transparency Disclosure

All 21 primary files in `data/raw/` are pinned by SHA-256 in [data/manifest.json](data/manifest.json) and verified read-only via `python3 scripts/fetch_data.py --verify`:
1. **BCBS Basel Framework** (`bis.org`): `MAR21` (published 2026-03-23) and `MAR23` (published 2020-03-27).
2. **FDIC BankFind Financials API** (`api.fdic.gov`): Q3 2026 Call Reports (`REPDTE=20260930`, `ACTIVE:1 AND INSFDIC:1`) for the top US FDIC-insured dealer banks (`TRADE`, `TRADEL`, `TRFOR`, `OBSDIR`, `RBCT1J`, `ASSET`).
3. **Federal Reserve Economic Data (FRED)** (`fred.stlouisfed.org`): 10 H.15 Treasury yield tenors (`DGS3MO`–`DGS30`), ICE BofA IG/HY OAS (`BAMLC0A0CM`, `BAMLH0A0HYM2`), H.10 FX (`DEXUSEU`, `DEXJPUS`, `DEXUSUK`), `SP500`, `VIXCLS`, and `DCOILWTICO`.

**Mapping Disclosure:** Public FDIC Call Reports report aggregate trading assets (`TRADE`), trading liabilities (`TRADEL`), foreign-office trading assets (`TRFOR`), and total derivative notional (`OBSDIR`), rather than desk-level risk-factor sensitivities. `src/frtbsbm/portfolio.py` scales a transparent multi-asset institutional trading book (GIRR 50%, CSR non-sec 22%, Equity 14%, FX 10%, Commodity 4%) to each bank's exact reported Call Report figures and computes analytical PV01, CS01, Black-Scholes, and exact re-priced curvature shocks at Dec 2026 FRED market levels.

---

## 4. Security Hardening & Verification

Every binary (`frtbsbm_arm64`, `frtbsbm_c`, `frtbsbm_c_simd`) enforces identical fail-closed hardening with exact exit codes (`1`–`16`), tested across **33 pytest cases**:
- **TOCTOU-free aliasing guard (`rc=6`):** Opens output with `O_WRONLY | O_CREAT` (no `O_TRUNC`), calls `fstat64`, compares `(st_dev, st_ino)` against `in_fd`, and calls `ftruncate(out_fd, 0)` only after confirming distinct files (verified on both direct paths and symlinks).
- **Private input copy (`rc=8`):** Reads the entire input into a `MAP_PRIVATE | MAP_ANON` buffer before validating header/dimensions.
- **Input & post-compute IEEE-754 `0x7FF` finiteness guards (`rc=12`, `rc=14`):** Rejects `NaN`/`Inf` in any input float64 and rejects any post-compute overflow (tested end-to-end with `1e200` finite inputs whose quadratic form overflows to `+Inf` → `rc=14`).
- **Clean ARM64 disassembly:** Zero `x18`/`w18`, zero `udf`/`.long`, zero dylibs, valid `codesign -vvv`, size `16,688 B <= 65,536 B`.

```bash
./scripts/verify.sh
```

---

## 5. Scope, Limitations & Where We Lose

- **Scope:** Implements the five core trading-book MAR21 SBM risk classes (GIRR, CSR non-securitisation, Equity, Commodity, FX), `MAR21.4(5)(b)` fallback, `MAR21.5` curvature, `MAR21.6`–`7` correlation scenarios, `MAR23.8` RRAO, and Euler marginal capital attribution. It does **not** implement the Default Risk Charge (`MAR22` DRC), CSR securitisation CTP/non-CTP tranches (`MAR21.58`–`71`), or the Internal Models Approach (`MAR30`–`33`).
- **Portfolio mapping assumption:** Because FDIC Call Reports omit position-level Greeks, the bank-level capital totals represent a transparent, reproducible analytical mapping of real Call Report trading footprints + real FRED rates rather than banks' confidential FR Y-14Q / Pillar 3 FRTB filings.
- **Where we lose:**
  1. **Single-portfolio latency (`N = 1`):** For a single portfolio evaluation, pre-packing correlation tables and batch-4 padding provide no amortization; a simple C binary or in-process library call avoids `~6.9 ms` process-spawn + file-I/O overhead.
  2. **Highly heterogeneous tiny batches with large bucket counts (`nb > 16`):** When consecutive portfolios alternate binding scenarios (`Low` / `Med` / `High`) AND trigger `MAR21.4(5)(b)` frequently, Euler attribution falls back from the 4-portfolio fast path (`fn_euler4_rc`) to the per-lane 2-row NEON path (`fn_euler_rc`), narrowing the margin over NEON-C.
  3. **Multi-core / GPU scaling:** `dist/frtbsbm_arm64` is deliberately single-threaded to isolate raw ARM64+NEON microarchitectural efficiency; a multi-threaded C++/GCD or Metal compute dispatch across 16 Apple Silicon cores would exceed single-core throughput for `N >= 100,000` portfolios.
  4. **Platform portability:** `dist/frtbsbm_arm64` targets macOS ARM64 (`Darwin` Mach-O + `svc #0x80` BSD syscalls) exclusively; Linux `aarch64` or `x86_64` requires the portable C or Python implementations.

---

## Author & License

**Author:** Md Deluair Hossen (`deluair@users.noreply.github.com`)
**License:** MIT ([LICENSE](LICENSE))

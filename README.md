![frtbsbm-silicon header](assets/header.jpg)

# frtbsbm-silicon

**Basel III Fundamental Review of the Trading Book (FRTB) — MAR21 Standardized Approach Sensitivities-Based Method (SBM) & MAR23 Residual Risk Add-On (RRAO) in Raw Apple Silicon ARM64+NEON Machine Code.**

`dist/frtbsbm_arm64` is a standalone, ad-hoc codesigned **16,688-byte** ARM64 Mach-O binary emitted directly from a pure-Python instruction assembler (`src/frtbsbm/arm64_asm.py`, `scripts/build_arm64.py`) with **zero `libc`/`libm` imports** (`otool -L` empty, `nm -u` empty) and direct Darwin `svc #0x80` syscalls. It computes Basel `MAR21.4`–`MAR21.7` Delta, Vega, and Curvature quadratic forms across all three `MAR21.6` correlation scenarios (Low, Medium, High), automatic `MAR21.4(5)(b)` negative-radical fallback, `MAR21.5` curvature $\psi(\cdot,\cdot)$ sign indicators and per-scenario up/down tie-breaking, `MAR21.99 FAQ2` capped downward CSR curvature risk weights, `MAR23.8` RRAO, and exact Delta+Vega Euler marginal capital attribution (including exact zero intra-bucket derivative on floored $Q_b \le 0$ buckets).

Across **10,000 multi-asset portfolios** on Apple M5 Max (15 interleaved rotating trials, 100% algorithm-matched strict-IEEE-754 baselines), `dist/frtbsbm_arm64` completes in **5.506 ms** (**1.00x / 1.0005x vs 100%-matched `-O3 -mcpu=native` NEON-C** in a **3.0x smaller** zero-dylib binary, **3.24x faster than matched Scalar-C**, and **1,659.7x faster than Python/NumPy**) at `9.74e-15` maximum relative error.

---

## 1. Basel III Regulatory Specification Implemented

Every risk weight, correlation parameter, and aggregation rule is verified against the official pinned BCBS Basel Framework chapters in `data/raw/bis_mar21.html` (published 2026-03-23, in force 2023-01-01) and `data/raw/bis_mar23.html` (published 2020-03-27):

| Component | Basel Reference | Formula Implemented in Kernel |
|---|---|---|
| **Risk-Factor Topology** | `MAR21.8`, `MAR21.13`, `MAR21.83` | 5 core risk classes (`160` Delta, `60` Vega, `36` Curvature RFs): **1 GIRR curvature RF per currency** (`MAR21.8`, shifting all curves together); vega maturities strictly from prescribed `{0.5, 1, 3, 5, 10}` years (`MAR21.8`, `MAR21.13`); commodity `0.999` basis factor applied only when delivery location differs (`MAR21.83`). |
| **Weighted Sensitivity** | `MAR21.4(3)` | $WS_k = RW_k \cdot s_k$ across GIRR (`MAR21.42`/`44`), CSR non-sec (`MAR21.51`–`57`), Equity (`MAR21.72`–`80`), Commodity (`MAR21.82`–`85`), FX (`MAR21.86`–`89`), Vega (`MAR21.91`–`95` Table 13). |
| **Intra-Bucket Aggregation** | `MAR21.4(4)` | $K_b^{(s)} = \sqrt{\max\!\Big(0, \sum_k WS_k^2 + 2\sum_{k<l} \rho_{kl}^{(s)} WS_k WS_l\Big)}$; for `OTHER_BUCKET` (`MAR21.56` CSR B16, `MAR21.79` Equity B11), $K_b = \sum_k \lvert WS_k\rvert$. |
| **Inter-Bucket Aggregation & Fallback** | `MAR21.4(5)(a)–(b)` | Normal: $S_b = \sum_k WS_k$, $Q_{\text{rc}}^{(s)} = \sum_b (K_b^{(s)})^2 + 2\sum_{b<c}\gamma_{bc}^{(s)} S_b S_c$. If $Q_{\text{rc}}^{(s)} < 0$, automatically triggers **`MAR21.4(5)(b)`**: $S_b^{\text{alt}} = \max(\min(S_b, K_b^{(s)}), -K_b^{(s)})$. |
| **Curvature Risk, $\psi$ & CSR Cap** | `MAR21.5(2)–(4)`, `MAR21.99 FAQ2`, `MAR21.100`–`101` | $CVR_k^+ = -(V(x_k^{(RW^+)}) - V(x_k) - RW_k^+ s_k)$, $CVR_k^- = -(V(x_k^{(RW^-)}) - V(x_k) + RW_k^- s_k)$, with CSR downward $RW_k^- = \min(RW_k, x_k)$ when credit spread is floored at zero (`MAR21.99 FAQ2`) and uncapped $RW_k^+$; squared correlations $\rho_{kl}^2, \gamma_{bc}^2$; $\psi(x, y) = 0$ if $x < 0 \land y < 0$ else $1$; `MAR21.5(3)(a)(iii)` tie-break per scenario. |
| **Correlation Scenarios** | `MAR21.6` | High: $\min(1, 1.25\,\rho)$; Medium: $\rho$; Low: $\max(2\rho - 1, 0.75\,\rho)$ applied to $\rho_{kl}, \gamma_{bc}$ (and to $\rho_{kl}^2, \gamma_{bc}^2$ for curvature). |
| **Portfolio SBM & Standalone Max** | `MAR21.7(1)–(3)` | Portfolio SBM: $\max_{s\in\{L,M,H\}} \sum_{\text{rc}}(\Delta_{\text{rc}}^{(s)} + V_{\text{rc}}^{(s)} + C_{\text{rc}}^{(s)})$; also outputs standalone risk-class sum $\sum_{\text{rc}} \max_s(\Delta_{\text{rc}}^{(s)} + V_{\text{rc}}^{(s)} + C_{\text{rc}}^{(s)})$. |
| **Residual Risk Add-On (RRAO)** | `MAR23.8` | $\text{RRAO} = 1.0\% \cdot N_{\text{exotic}} + 0.1\% \cdot N_{\text{other}}$; reported $\text{SBM + RRAO} = \text{SBM}_{\text{port}} + \text{RRAO}$ (**excludes `MAR22` DRC**). |
| **Euler Marginal Attribution (Delta & Vega only)** | Exact homogeneity | Covers **Delta and Vega only** (excludes Curvature and RRAO). Normal ($K_b > 0$): $RW_k \frac{(R_b^{(s^*)} WS_b)_k + g_b}{K_{\text{rc}}^{(s^*)}}$; floored intra-bucket ($Q_b \le 0 \Rightarrow K_b = 0$): $RW_k \frac{g_b}{K_{\text{rc}}^{(s^*)}}$ ($\partial K_b^2/\partial WS = 0$); clipped (`MAR21.4(5)(b)`): $RW_k \frac{(R_b^{(s^*)} WS_b)_k (1 + \sigma_b g_b / K_b)}{K_{\text{rc}}^{(s^*)}}$ (`0` if $K_b = 0$); `OTHER_BUCKET`: $RW_k \frac{K_b\,\text{sign}(WS_k)}{K_{\text{rc}}^{(s^*)}}$. |

---

## 2. Empirical Results & Controlled Benchmark Overview

![FRTB MAR21 Empirical Capital Attribution & Apple Silicon Benchmark](assets/frtbsbm_benchmark.png)

### Controlled Apple Silicon Compute Performance (10,000 Multi-Asset Portfolios, Apple M5 Max)

Workload: `10,000` portfolios × `5` risk classes (`160` Delta RFs / `24` buckets, `60` Vega RFs / `16` buckets, `36` Curvature RFs / `22` buckets; `29,301,440 B` binary input). **Fairness protocol:** all three compiled binaries implement the **exact same algorithm** (one-shot correlation pre-pack inside the timer, cached `WS`, non-aliasing bucket scratch, symmetric buffer pre-touch before timing, identical `CNTVCT_EL0`/`CNTFRQ_EL0` boundaries) and run **15 interleaved rotating trials** after 2 warmups (Python/NumPy is a single un-extrapolated `perf_counter_ns` run; see [results/benchmark_receipt.json](results/benchmark_receipt.json)).

| Implementation | Binary Size | Packed FP NEON (Total NEON) | Median Compute (ms) | Min (ms) | Wall (ms) | Throughput (port/s) | Speedup vs Matched NEON-C | Max Rel Err vs Py |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python / NumPy Reference** (1 run) | — | — | 9,137.78 | — | 9,137.83 | 1,094 | — | 0.00 (ref) |
| **Matched Scalar-C** (`-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize`) | 34,200 B | 0 (76) | 17.811 | 17.423 | 24.418 | 561,436 | 0.31x | `1.30e-14` |
| **Matched NEON-C SIMD** (`-O3 -mcpu=native`, `<arm_neon.h>`, same algo) | 50,864 B | 605 (1,164) | 5.508 | 5.463 | 12.302 | 1,815,432 | 1.00x | `9.74e-15` |
| **Raw ARM64+NEON** (`dist/frtbsbm_arm64`, 0 dylibs) | **16,688 B** | **623 (1,038)** | **5.506** | **5.424** | **12.258** | **1,816,297** | **1.00x** | `9.74e-15` |

- **Controlled speedups:** **`1.00x`** (`1.0005x`) vs 100%-matched `-O3 -mcpu=native` NEON-C (matching Apple Clang `-O3` on the exact same 4-portfolio SIMD algorithm in a **3.0x smaller** standalone binary with **0 dylib imports**), **`3.24x`** vs matched Scalar-C, and **`1,659.7x`** vs Python/NumPy.
- **Note on Scalar-C NEON count:** under the repository's disassembly filter, Scalar-C contains `0` packed FP `.2d` arithmetic instructions and `76` scalar/vector register moves emitted by Clang for `memset`/copies.
- **ARM64 microarchitectural design (`16,688 B` single 16 KiB Mach-O page):**
  1. **Zero-cycle `movi.2d #0` idiom & 1-branch bottom-tested loops:** eliminates all 91 `eor.16b` non-zeroing register stalls (`0` `eor.16b`, `91` `movi.2d #0`), unchains `rho_tri` address loads, and uses 1-branch bottom-tested hot loops (`subs + b.ne` / `cmp + b.hs`).
  2. **2-row `i`-blocked 3-scenario × 4-portfolio NEON `.2d` upper-triangle kernel:** loads `ws4[j]` once for rows `(i, i+1)` and pins 12 independent FP64 accumulators (`v16, v17, v20..v27, v30, v31`) across all 32 NEON registers to hide Apple Silicon's 4-cycle FP64 FMA latency.
  3. **4-row × 4-column unrolled NEON `.2d` Euler matvec:** uses 8 independent accumulators (`v16..v23`) and `ldp q` row loads with branchless `fcmgt.2d` + `and.16b` floored-bucket masking (`Q_b <= 0` -> zero intra-bucket derivative).
  4. **Branchless NEON `.2d` curvature $\psi$ & direction selection:** `fcmlt.2d` + `and.16b` + `bic.16b` for $\psi(x, y)$ and `fcmgt.2d` + `fcmeq.2d` + `bsl.16b` for `MAR21.5(3)(a)(iii)` selection, with zero-branch IEEE-754 `NaN`/`±Inf` propagation via `q - q`.

### Empirical US Dealer Bank MAR21 SBM + RRAO Capital (FDIC Q3 2026 + FRED Dec 2026, excl. DRC)

Data snapshot: FDIC BankFind Call Reports (`REPDTE=20260930`, `ACTIVE:1 AND INSFDIC:1`) and FRED market levels as of `2026-12-23` (US 10Y Treasury `5.02%`, 30Y `5.41%`, IG OAS `0.97%`, HY OAS `3.58%`, S&P 500 `7,378.44`, VIX `15.68%`, WTI `$86.64/bbl`, EUR/USD `1.0693`, USD/JPY `161.67`, GBP/USD `1.2787`). Reported totals are **MAR21 SBM + MAR23 RRAO only (excluding `MAR22` Default Risk Charge)**. See [results/empirical_receipt.json](results/empirical_receipt.json).

| US Dealer Bank (FDIC CERT) | Trading Assets (`TRADE`) | Tier 1 (`RBCT1J`) | Delta ($M) | Vega ($M) | Curv ($M) | RRAO ($M) | SBM+RRAO ($M) | % Tier 1 | Binding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| JPMorgan Chase Bank NA (`628`) | $685.54B | $296.41B | 25,537.1 | 3,166.9 | 482.3 | 194.0 | **29,380.2** | 9.91% | High |
| Citibank NA (`7213`) | $206.60B | $153.68B | 7,578.4 | 1,008.1 | 153.5 | 156.9 | **8,896.9** | 5.79% | High |
| Goldman Sachs Bank USA (`33124`) | $157.68B | $54.54B | 5,212.7 | 727.7 | 106.0 | 176.6 | **6,223.0** | **11.41%** | High |
| Bank of America NA (`3510`) | $137.68B | $183.95B | 4,634.8 | 666.7 | 94.5 | 79.3 | **5,475.3** | 2.98% | High |
| Wells Fargo Bank NA (`3511`) | $94.35B | $143.44B | 3,019.8 | 443.8 | 61.7 | 51.4 | **3,576.7** | 2.49% | High |
| Morgan Stanley Bank NA (`32992`) | $87.30B | $42.12B | 2,789.4 | 388.2 | 56.7 | 171.9 | **3,406.3** | 8.09% | High |
| HSBC Bank USA NA (`57890`) | $33.90B | $17.52B | 1,493.2 | 176.7 | 24.5 | 5.0 | **1,699.5** | 9.70% | High |
| State Street Bank & Trust (`14`) | $9.09B | $20.32B | 225.5 | 32.5 | 4.6 | 10.0 | **272.6** | 1.34% | High |

- **10,000-portfolio stress/rebalance sweep:** `High` binds on **9,136** (`91.4%`), `Low` binds on **630** (`6.3%`, basis/curve-hedged RV desks where correlation breakdown increases capital), and `Medium` binds on **234** (`2.3%`); **`MAR21.4(5)(b)`** triggers **8** times identically across Python, Scalar-C, NEON-C, and ARM64. Portfolio-wide scenario maximization (`MAR21.7(2)`) saves an average of **$105.21M** (max **$1,423.68M**) versus summing standalone risk-class scenario maxima.
- **Exact Euler marginal capital attribution (Delta & Vega only, excluding Curvature & RRAO):**
  - **Portfolio 0 (JPMorgan Chase):** $\sum_k s_k \frac{\partial \Delta^{(s^*)}}{\partial s_k} = \$25,537.117\text{M}$ matches $\Delta^{(s^*)}$ to **`2.85e-16`** relative error (`0.00` on Vega). Largest positive marginal drivers: `GIRR:USD:OIS:30Y` (`+$3.26B`, `12.8%`), `GIRR:USD:OIS:10Y` (`+$2.22B`), `FX:USD/EUR` (`+$2.19B`), offset by swap hedges `GIRR:USD:SWP:30Y` (`-$2.02B`) and `GIRR:USD:SWP:10Y` (`-$1.37B`).
  - **Floored-bucket stress Portfolio 6083 (`Q_b <= 0`):** $\sum_k s_k \frac{\partial \Delta^{(s^*)}}{\partial s_k} = \$3,880.935\text{M}$ matches $\Delta^{(s^*)}$ to **`0.00`** relative error across all four implementations.

---

## 3. Primary Data Provenance & Full Modeling Disclosure

All 21 primary public data files in `data/raw/` are pinned by SHA-256 in [data/manifest.json](data/manifest.json) and verified read-only via `python3 scripts/fetch_data.py --verify` (`--download` fails closed if any local file mismatches the pinned manifest):
1. **BCBS Basel Framework** (`bis.org`): `MAR21` (published 2026-03-23) and `MAR23` (published 2020-03-27).
2. **FDIC BankFind Financials API** (`api.fdic.gov`): Q3 2026 Call Reports (`REPDTE=20260930`, `ACTIVE:1 AND INSFDIC:1`) for the top US FDIC-insured dealer banks (`TRADE`, `TRADEL`, `TRFOR`, `OBSDIR`, `RBCT1J`, `ASSET`).
3. **Federal Reserve Economic Data (FRED)** (`fred.stlouisfed.org`): 10 H.15 Treasury yield tenors (`DGS3MO`–`DGS30`), ICE BofA IG/HY OAS (`BAMLC0A0CM`, `BAMLH0A0HYM2`), H.10 FX (`DEXUSEU`, `DEXJPUS`, `DEXUSUK`), `SP500`, `VIXCLS`, and `DCOILWTICO`.

**Complete Empirical Mapping & Proxy Disclosure (`src/frtbsbm/portfolio.py`):**
Public FDIC Call Reports report aggregate trading assets (`TRADE`), trading liabilities (`TRADEL`), foreign-office trading assets (`TRFOR`), and total derivative notional (`OBSDIR`), not confidential desk-level Greeks. To map each bank's reported Call Report footprint into reproducible MAR21 sensitivities, `portfolio.py` uses these explicit assumptions:
- **Asset-class mix (of adjusted net book `max(TRADE - 0.85*TRADEL, 0.25*TRADE)`):** GIRR `50%`, CSR non-sec `22%`, Equity `14%`, Commodity `4%`, and **FX `6.5%`–`12.5%`** (`0.10 * (0.5 + fx_share)` with `fx_share = clamp(TRFOR/TRADE, 0.15, 0.75)`).
- **Hardcoded implied volatilities:** GIRR normal vol `0.0085` (85 bps), Commodity vol `0.30`, FX vol `0.095` (Equity vol uses pinned FRED `VIXCLS`).
- **Hardcoded non-H.10 FX spot proxies:** `USD/CHF = 1.12`, `USD/CAD = 0.72`, `USD/CLP = 0.0011` (`EUR/USD`, `USD/JPY`, `GBP/USD` come from pinned FRED H.10).
- **Curve & commodity spot proxies:** the pinned US Treasury H.15 yield curve is applied across USD, EUR, JPY, and GBP GIRR curves; pinned WTI crude spot (`DCOILWTICO`) is used as the spot proxy for Natural Gas and Gold option pricing.
- **RRAO gross notionals:** assumed fractions of reported `OBSDIR` (`1.5 bps` exotic underlying, `12 bps` other residual risk).
- **Excluded FRTB-SA components:** `MAR22` Default Risk Charge (**DRC**) and `MAR21.58`–`71` CSR securitisation tranches are **excluded**; reported bank totals are partial FRTB-SA (`MAR21 SBM + MAR23 RRAO`).
- **Euler attribution scope:** exact marginal capital attribution covers **Delta and Vega only** (excludes Curvature and RRAO).

---

## 4. Security Hardening & Verification

Every binary (`frtbsbm_arm64`, `frtbsbm_c`, `frtbsbm_c_simd`) enforces identical fail-closed hardening, verified across **42 pytest cases**:
- **Non-destructive deferred output truncation (`rc=4, 5, 6, 7, 9–14`):** Input is read into a private `MAP_PRIVATE | MAP_ANON` buffer (`rc=8`) and fully validated (`rc=9`–`13`) **before** the output path is even opened. Output is opened with `O_WRONLY | O_CREAT` (never `O_TRUNC`), checked against character devices (`rc=5`) and `(st_dev, st_ino)` aliasing on direct paths, symlinks, and hard links (`rc=6`). `ftruncate(out_fd, 0)` (`rc=7`) runs only **after** compute and post-compute finiteness checks (`rc=14`) pass, so invalid or overflowing runs never destroy an existing output file.
- **Input & intermediate/post-compute IEEE-754 finiteness guards (`rc=12`, `rc=14`):** Rejects `NaN`/`Inf` in any input float64 (`rc=12`) and propagates intermediate `NaN`/`±Inf` through flooring and curvature direction selection to deterministic `rc=14` (tested on `+1e200`, opposing `±1e200` Delta, and opposing `-1e200/+1e199` and `-1e250/+1e100` Curvature shocks across all three binaries).
- **Exit-code coverage:** Exit codes `1`–`15` are verified by exact live OS/adversarial pytest assertions across all three binaries (`rc=5` via `/dev/null`, `rc=7` via `/dev/fd/1` pipe, `rc=8` via `/dev/fd/0` EOF, `rc=15` via `RLIMIT_FSIZE=0`); `rc=16` (`close(2)` error, unreachable on healthy local APFS) is verified structurally in `c/frtbsbm_common.h` and `dist/frtbsbm_arm64` disassembly.
- **Clean ARM64 disassembly & zero-exemption verification gate:** Zero `x18`/`w18`, zero `udf`/`.long`, zero dylibs, valid `codesign -vvv`, size `16,688 B <= 65,536 B`. `./scripts/verify.sh` scans **all** tracked files (including itself and `data/raw/`) with zero self-exemption, pins `dist/frtbsbm_arm64` SHA-256 deterministically while keeping C rebuild checks portable across Apple Silicon / Clang versions, and cross-checks README numbers against the JSON receipts.

```bash
./scripts/verify.sh
```

---

## 5. Scope, Limitations & Where We Lose

- **Scope:** Implements the five core trading-book MAR21 SBM risk classes (GIRR, CSR non-securitisation, Equity, Commodity, FX), `MAR21.4(5)(b)` fallback, `MAR21.5` curvature + `MAR21.99 FAQ2` CSR downward cap, `MAR21.6`–`7` correlation scenarios, `MAR23.8` RRAO, and Delta+Vega Euler marginal attribution. Does **not** implement `MAR22` DRC, CSR securitisations (`MAR21.58`–`71`), or IMA (`MAR30`–`33`).
- **Where we lose:**
  1. **Single-portfolio CLI latency (`N = 1`):** All three CLI binaries pay process-spawn + file-I/O overhead (`1.99 ms` ARM64, `2.07 ms` NEON-C, `2.06 ms` Scalar-C wall vs `6–12 µs` compute at `N = 1`; `~6.8 ms` spawn + 29.3 MB I/O at `N = 10,000`). Only an **in-process library call** avoids process-spawn and file-I/O overhead.
  2. **Matched-algorithm throughput ceiling vs Clang `-O3`:** Once NEON-C is given the exact same correlation pre-pack, 4-portfolio batching, 2-row/12-accumulator upper-triangle tiling, 4-row Euler unrolling, cached `WS`, and `restrict` qualification, hand-assembled ARM64+NEON (`5.506 ms`) ties Clang `-O3 -mcpu=native` (`5.508 ms`) at `1.0005x` (`1.00x`) rather than a multi-x margin; the decisive advantages over matched NEON-C are **3.0x smaller binary size** (`16,688 B` vs `50,864 B`), **zero dylib dependencies**, and **deterministic bit-identical builds** independent of host Clang versions.
  3. **Highly heterogeneous tiny batches with frequent `MAR21.4(5)(b)`:** When consecutive portfolios alternate binding scenarios or trigger `MAR21.4(5)(b)`, Euler attribution falls back from the 4-portfolio fast path (`fn_euler4_rc`) to the per-lane NEON path (`fn_euler_rc`).
  4. **Multi-core / GPU scaling & platform portability:** Single-threaded Darwin ARM64 Mach-O (`svc #0x80`) by design; multi-core GCD/Metal scales better for `N >= 100,000`, and Linux `aarch64` or `x86_64` requires the portable C or Python solvers.

---

## Author & License

**Author:** Md Deluair Hossen (`deluair@users.noreply.github.com`)
**License:** MIT ([LICENSE](LICENSE))

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (frtbsbm-silicon):** **No for general production (`1.00×`, exact statistical tie vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Exact tie (`1.0005×`, `5.506` vs `5.508 ms`, `1.82M` port/s) vs symmetrically matched strict-IEEE-754 NEON-C; all `1,660×` vs Python comes from 4-portfolio NEON batching + pre-packed correlation matrices + 12-accumulator tiling, which Rust/C matches 1:1. Virtually all of the speedup over scalar C (`3.24×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,688 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Basel III FRTB MAR21 SBM + Euler (10,000 Portfolios)`) | **`5.506 ms`** (`1.00×`) | `5.508 ms` (**`1.00×`**) | `17.811 ms` (`3.24×`) | 9,137.78 ms (`1,659.7×` vs Python NumPy) |
| **Binary Footprint & Imports** | **`16,688 B`**, `1,038` NEON/Q ops (`623` packed FP), **`0` libc/libm imports** | `50,864 B` (`clang`/LLVM; same backend as `rustc`) | `34,200 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Field | Value |
| :--- | :--- |
| **Machine & Compiler** | Apple M5 Max (`Darwin 27.3.0`, Apple Clang 21.0.0, `-O3 -mcpu=native`, 15 interleaved rotating `CNTVCT_EL0` trials) |
| **`arm64_ms`** | `5.506 ms` (`5.5057 ms` median, `5.4236 ms` min; `1,816,297` port/s; `16,688 B`, `0` dylibs) |
| **`fair_c_ms`** | `5.508 ms` (`5.5083 ms` median, `5.4627 ms` min; `1,815,432` port/s; `50,864 B`) |
| **`live_ratio`** | **`1.0005×`** (`fair_c_ms / arm64_ms`, exact statistical tie) |
| **`prior_ratio`** | `1.0012×` (`7.034 ms / 7.026 ms`, prior M5 Max receipt before symmetric handicap fixes) |
| **`handicap_fixed`** | **Symmetric both sides (`-21.6%` / `1.28×` faster on both):** ARM64 replaced 91 `eor.16b` non-zeroing stalls with `movi.2d #0`, converted 2-branch hot loops to 1-branch bottom-tested loops, and unchained `rho_tri` loads (`7.026 -> 5.506 ms`); C-SIMD added `restrict`, skipped dead `fabs` on standard buckets, and matched 2-row/12-acc upper-triangle + 4-row Euler + 2×4 fallback + branchless curvature (`7.034 -> 5.508 ms`) |
| **`c_ffast_math_check`** | **PASS — ZERO `-ffast-math` / `-Ofast`** (`clang -O3 -mcpu=native -Wall -Wextra -Werror`, strict IEEE-754; both ARM64 & NEON-C match Python to `9.74e-15` max rel err and `42/42` pytest pass) |
| **`verdict`** | **TIE (`1.0005×`) — Pragmatic choice is Rust/C + explicit NEON intrinsics; raw ARM64+NEON wins on 3.0× smaller zero-dylib binary (`16,688 B`)** |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

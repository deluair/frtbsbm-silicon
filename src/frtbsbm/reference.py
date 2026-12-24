"""Exact pure-Python/NumPy reference implementation of Basel MAR21 SBM & MAR23 RRAO.

Implements:
- MAR21.4: Delta & Vega intra-bucket and inter-bucket quadratic forms
- MAR21.4(5)(b): Alternative specification S_b = max(min(sum WS_k, K_b), -K_b)
  whenever the inter-bucket radical is negative
- MAR21.5: Curvature asymmetric shocks (including MAR21.99 FAQ2 capped downward
  CSR risk weights), psi(x, y) sign indicator, per-scenario upward/downward
  bucket selection (including tie-break MAR21.5(3)(a)(iii)), and squared
  correlations rho^2 / gamma^2 (MAR21.100-21.101)
- MAR21.6: Low / Medium / High correlation scenarios
- MAR21.7: Portfolio-level SBM = max_s sum_rc (Delta + Vega + Curvature)
  and standalone risk-class sum sum_rc max_s (Delta + Vega + Curvature)
- MAR23.8: Residual Risk Add-On (RRAO)
- Exact Euler marginal capital attribution for Delta and Vega only:
  d(Delta^(s*))/ds_k, d(Vega^(s*))/ds_k (excluding Curvature and RRAO)
"""
from __future__ import annotations

import math
import time

import numpy as np

from .wire import BucketSpec, EngineOutput, PortfolioBatch


def _sqrt_pos(q: float) -> float:
    """Square root floored at 0 while strictly propagating NaN/Inf."""
    if math.isnan(q):
        return q
    return math.sqrt(q) if q > 0.0 else 0.0


def _scale_corr(mat: np.ndarray, scen: int) -> np.ndarray:
    """MAR21.6: 0=Low max(2r-1, 0.75r), 1=Medium r, 2=High min(1, 1.25r), diag=1."""
    if scen == 1:
        out = mat.copy()
    elif scen == 0:
        out = np.maximum(2.0 * mat - 1.0, 0.75 * mat)
    else:
        out = np.minimum(1.0, 1.25 * mat)
    np.fill_diagonal(out, 1.0)
    return out


def _delta_or_vega_rc(
    buckets: list[BucketSpec],
    gamma_base: np.ndarray,
    sens: np.ndarray,
) -> tuple[np.ndarray, int, list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]]]:
    """Compute Delta or Vega capital for one risk class across 3 scenarios.

    Returns:
      cap[3]: capital charge for Low, Med, High
      alt_mask_3bits: bit s set if MAR21.4(5)(b) triggered for scenario s
      state_per_scen: list of (K_b, S_tilde, WS_list_or_cat, used_alt) for Euler
    """
    nb = len(buckets)
    if nb == 0:
        return np.zeros(3, dtype=np.float64), 0, []

    ws_list: list[np.ndarray] = []
    off = 0
    for b in buckets:
        ws_list.append(b.rw * sens[off : off + b.rf_count])
        off += b.rf_count

    caps = np.zeros(3, dtype=np.float64)
    alt_bits = 0
    states = []

    for s in range(3):
        kb = np.zeros(nb, dtype=np.float64)
        sb = np.zeros(nb, dtype=np.float64)
        for bi, b in enumerate(buckets):
            ws = ws_list[bi]
            sb[bi] = float(np.sum(ws))
            if b.is_other:
                kb[bi] = float(np.sum(np.abs(ws)))
            else:
                r = _scale_corr(b.rho, s)
                q = float(ws @ r @ ws)
                kb[bi] = _sqrt_pos(q)

        g = _scale_corr(gamma_base, s)
        # Normal inter-bucket aggregation MAR21.4(5)(a)
        cross = 0.0
        for bi in range(nb):
            if buckets[bi].is_other:
                continue
            for ci in range(bi + 1, nb):
                if buckets[ci].is_other:
                    continue
                cross += g[bi, ci] * sb[bi] * sb[ci]
        q_rc = float(np.sum(kb * kb)) + 2.0 * cross
        used_alt = False
        s_eff = sb.copy()
        if q_rc < 0.0:
            # MAR21.4(5)(b) alternative specification
            used_alt = True
            alt_bits |= 1 << s
            s_eff = np.maximum(np.minimum(sb, kb), -kb)
            cross_alt = 0.0
            for bi in range(nb):
                if buckets[bi].is_other:
                    continue
                for ci in range(bi + 1, nb):
                    if buckets[ci].is_other:
                        continue
                    cross_alt += g[bi, ci] * s_eff[bi] * s_eff[ci]
            q_rc = float(np.sum(kb * kb)) + 2.0 * cross_alt
        caps[s] = _sqrt_pos(q_rc)
        states.append((kb, s_eff, sb, used_alt))

    return caps, alt_bits, states


def _euler_rc(
    buckets: list[BucketSpec],
    gamma_base: np.ndarray,
    sens: np.ndarray,
    scen: int,
    cap: float,
    state: tuple[np.ndarray, np.ndarray, np.ndarray, bool],
) -> np.ndarray:
    """Exact Euler marginal capital d(K_rc^(scen))/d(s_k)."""
    total_rf = sum(b.rf_count for b in buckets)
    grad = np.zeros(total_rf, dtype=np.float64)
    if total_rf == 0 or cap <= 0.0:
        return grad

    kb, s_eff, sb, used_alt = state
    nb = len(buckets)
    g = _scale_corr(gamma_base, scen)

    # Inter-bucket cross gradient g_b = sum_{c != b} gamma_{bc} * s_eff[c]
    gb = np.zeros(nb, dtype=np.float64)
    for bi in range(nb):
        if buckets[bi].is_other:
            continue
        acc = 0.0
        for ci in range(nb):
            if ci == bi or buckets[ci].is_other:
                continue
            acc += g[bi, ci] * s_eff[ci]
        gb[bi] = acc

    off = 0
    for bi, b in enumerate(buckets):
        rf = b.rf_count
        ws = b.rw * sens[off : off + rf]
        if b.is_other:
            # K_b = sum |WS_k|, d(K_b^2)/d(WS_k) = 2 * K_b * sign(WS_k)
            sgn = np.where(ws > 0.0, 1.0, np.where(ws < 0.0, -1.0, 0.0))
            grad[off : off + rf] = b.rw * (kb[bi] * sgn / cap)
        else:
            r = _scale_corr(b.rho, scen)
            r_ws = r @ ws
            clipped = used_alt and (abs(sb[bi]) > kb[bi])
            if clipped:
                if kb[bi] > 0.0:
                    sigma = 1.0 if sb[bi] > 0.0 else -1.0
                    scale = (1.0 + sigma * gb[bi] / kb[bi]) / cap
                    grad[off : off + rf] = b.rw * (r_ws * scale)
            elif kb[bi] <= 0.0:
                # Floored intra-bucket quadratic (Q_b <= 0 -> K_b = 0):
                # d(K_b^2)/d(WS) = 0; only the inter-bucket S_b * g_b term contributes.
                grad[off : off + rf] = b.rw * (gb[bi] / cap)
            else:
                grad[off : off + rf] = b.rw * ((r_ws + gb[bi]) / cap)
        off += rf

    return grad


def _curv_rc(
    buckets: list[BucketSpec],
    gamma_base: np.ndarray,
    v0: np.ndarray,
    vup: np.ndarray,
    vdn: np.ndarray,
    sdelta: np.ndarray,
) -> np.ndarray:
    """Exact MAR21.5 + MAR21.100-21.101 Curvature capital across 3 scenarios."""
    nb = len(buckets)
    if nb == 0:
        return np.zeros(3, dtype=np.float64)

    cvr_up_list: list[np.ndarray] = []
    cvr_dn_list: list[np.ndarray] = []
    off = 0
    for b in buckets:
        sl = slice(off, off + b.rf_count)
        rw_dn = b.rw if b.rw_dn is None else b.rw_dn
        # MAR21.5(2) + MAR21.99 FAQ2:
        #   CVR^+ = -(V(x^{RW+}) - V(x) - RW^+ * s_k)
        #   CVR^- = -(V(x^{RW-}) - V(x) + RW^- * s_k)
        cvr_up_list.append(-(vup[sl] - v0[sl] - b.rw * sdelta[sl]))
        cvr_dn_list.append(-(vdn[sl] - v0[sl] + rw_dn * sdelta[sl]))
        off += b.rf_count

    caps = np.zeros(3, dtype=np.float64)
    for s in range(3):
        kb = np.zeros(nb, dtype=np.float64)
        sb = np.zeros(nb, dtype=np.float64)
        for bi, b in enumerate(buckets):
            cu = cvr_up_list[bi]
            cd = cvr_dn_list[bi]
            if b.is_other:
                ku = float(np.sum(np.maximum(cu, 0.0)))
                kd = float(np.sum(np.maximum(cd, 0.0)))
            else:
                r = _scale_corr(b.rho, s)
                # Diagonal: sum max(CVR_k, 0)^2; off-diag: 2 * sum_{k<l} r_{kl} CVR_k CVR_l psi(CVR_k, CVR_l)
                def _bucket_q(cv: np.ndarray, r_mat: np.ndarray = r) -> float:
                    pos = np.maximum(cv, 0.0)
                    q = float(np.sum(pos * pos))
                    rf = len(cv)
                    for k in range(rf):
                        ck = float(cv[k])
                        for l in range(k + 1, rf):
                            cl = float(cv[l])
                            if not (ck < 0.0 and cl < 0.0):
                                q += 2.0 * float(r_mat[k, l]) * ck * cl
                    return _sqrt_pos(q)

                ku = _bucket_q(cu)
                kd = _bucket_q(cd)

            # MAR21.5(3)(a): select upward or downward per scenario, with tie-break (iii)
            sum_u = float(np.sum(cu))
            sum_d = float(np.sum(cd))
            if math.isnan(ku) or math.isnan(kd) or not math.isfinite(sum_u) or not math.isfinite(sum_d):
                kb[bi] = float("nan")
                sb[bi] = float("nan")
            elif ku > kd or (ku == kd and sum_u > sum_d):
                kb[bi] = ku
                sb[bi] = sum_u
            else:
                kb[bi] = kd
                sb[bi] = sum_d

        g = _scale_corr(gamma_base, s)
        q_rc = float(np.sum(kb * kb))
        for bi in range(nb):
            if buckets[bi].is_other:
                continue
            for ci in range(bi + 1, nb):
                if buckets[ci].is_other:
                    continue
                if not (sb[bi] < 0.0 and sb[ci] < 0.0):
                    q_rc += 2.0 * float(g[bi, ci]) * float(sb[bi]) * float(sb[ci])
        caps[s] = _sqrt_pos(q_rc)

    return caps


def run_reference(batch: PortfolioBatch) -> EngineOutput:
    """Run exact reference FRTB-SBM + RRAO + Euler attribution across all portfolios."""
    t0 = time.perf_counter_ns()
    rcs = batch.risk_classes
    n_rc = len(rcs)
    n_port = int(batch.s_delta.shape[0])
    total_d_rf = int(batch.s_delta.shape[1])
    total_v_rf = int(batch.s_vega.shape[1])

    sbm_scen = np.zeros((n_port, 3), dtype=np.float64)
    sbm_port = np.zeros(n_port, dtype=np.float64)
    sbm_rc_max = np.zeros(n_port, dtype=np.float64)
    rrao = np.zeros(n_port, dtype=np.float64)
    total_sa = np.zeros(n_port, dtype=np.float64)
    binding_scen = np.zeros(n_port, dtype=np.uint32)
    alt_spec_mask = np.zeros(n_port, dtype=np.uint32)
    rc_delta = np.zeros((n_port, n_rc, 3), dtype=np.float64)
    rc_vega = np.zeros((n_port, n_rc, 3), dtype=np.float64)
    rc_curv = np.zeros((n_port, n_rc, 3), dtype=np.float64)

    euler_d_p0 = np.zeros(total_d_rf, dtype=np.float64)
    euler_v_p0 = np.zeros(total_v_rf, dtype=np.float64)
    euler_d_sum = np.zeros(total_d_rf, dtype=np.float64)
    euler_v_sum = np.zeros(total_v_rf, dtype=np.float64)

    alt_hits = 0

    for p in range(n_port):
        d_off = v_off = c_off = 0
        mask = 0
        d_states_all = []
        v_states_all = []

        for rci, rc in enumerate(rcs):
            nr_d = sum(b.rf_count for b in rc.delta_buckets)
            nr_v = sum(b.rf_count for b in rc.vega_buckets)
            nr_c = sum(b.rf_count for b in rc.curv_buckets)

            dc, dbits, dst = _delta_or_vega_rc(
                rc.delta_buckets, rc.delta_gamma, batch.s_delta[p, d_off : d_off + nr_d]
            )
            vc, vbits, vst = _delta_or_vega_rc(
                rc.vega_buckets, rc.vega_gamma, batch.s_vega[p, v_off : v_off + nr_v]
            )
            cc = _curv_rc(
                rc.curv_buckets,
                rc.curv_gamma,
                batch.curv_v0[p, c_off : c_off + nr_c],
                batch.curv_vup[p, c_off : c_off + nr_c],
                batch.curv_vdn[p, c_off : c_off + nr_c],
                batch.curv_sdelta[p, c_off : c_off + nr_c],
            )
            rc_delta[p, rci] = dc
            rc_vega[p, rci] = vc
            rc_curv[p, rci] = cc
            d_states_all.append((d_off, nr_d, dst))
            v_states_all.append((v_off, nr_v, vst))

            if rci < 5:
                mask |= dbits << (rci * 6)
                mask |= vbits << (rci * 6 + 3)
            alt_hits += dbits.bit_count() + vbits.bit_count()

            d_off += nr_d
            v_off += nr_v
            c_off += nr_c

        tot_by_scen = np.sum(rc_delta[p] + rc_vega[p] + rc_curv[p], axis=0)
        sbm_scen[p] = tot_by_scen
        # Deterministic tie-break: Low (0) -> Med (1) -> High (2), strict >
        best_s = 0
        best_v = tot_by_scen[0]
        if tot_by_scen[1] > best_v:
            best_v = tot_by_scen[1]
            best_s = 1
        if tot_by_scen[2] > best_v:
            best_v = tot_by_scen[2]
            best_s = 2
        binding_scen[p] = best_s
        sbm_port[p] = best_v
        sbm_rc_max[p] = float(np.sum(np.max(rc_delta[p] + rc_vega[p] + rc_curv[p], axis=1)))
        rrao_p = batch.rrao_exotic_rw * float(batch.rrao_exotic[p]) + batch.rrao_other_rw * float(batch.rrao_other[p])
        rrao[p] = rrao_p
        total_sa[p] = best_v + rrao_p
        alt_spec_mask[p] = mask

        # Euler marginal attribution under binding scenario best_s
        ed_p = np.zeros(total_d_rf, dtype=np.float64)
        ev_p = np.zeros(total_v_rf, dtype=np.float64)
        for rci, rc in enumerate(rcs):
            do, nd, dst = d_states_all[rci]
            if nd > 0:
                ed_p[do : do + nd] = _euler_rc(
                    rc.delta_buckets, rc.delta_gamma, batch.s_delta[p, do : do + nd],
                    best_s, float(rc_delta[p, rci, best_s]), dst[best_s],
                )
            vo, nv, vst = v_states_all[rci]
            if nv > 0:
                ev_p[vo : vo + nv] = _euler_rc(
                    rc.vega_buckets, rc.vega_gamma, batch.s_vega[p, vo : vo + nv],
                    best_s, float(rc_vega[p, rci, best_s]), vst[best_s],
                )
        if p == 0:
            euler_d_p0[:] = ed_p
            euler_v_p0[:] = ev_p
        euler_d_sum += ed_p
        euler_v_sum += ev_p

    elapsed_ns = time.perf_counter_ns() - t0
    return EngineOutput(
        n_rc=n_rc,
        n_portfolios=n_port,
        total_delta_rf=total_d_rf,
        total_vega_rf=total_v_rf,
        alt_spec_hits=alt_hits,
        compute_ticks=elapsed_ns,
        cntfrq_hz=1_000_000_000,
        mean_total_sa=float(np.mean(total_sa)),
        max_total_sa=float(np.max(total_sa)),
        sbm_scen=sbm_scen,
        sbm_port=sbm_port,
        sbm_rc_max=sbm_rc_max,
        rrao=rrao,
        total_sa=total_sa,
        binding_scen=binding_scen,
        alt_spec_mask=alt_spec_mask,
        rc_delta=rc_delta,
        rc_vega=rc_vega,
        rc_curv=rc_curv,
        euler_delta_p0=euler_d_p0,
        euler_vega_p0=euler_v_p0,
        euler_delta_mean=euler_d_sum / n_port,
        euler_vega_mean=euler_v_sum / n_port,
    )

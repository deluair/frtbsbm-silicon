/* Fair NEON-C SIMD baseline for FRTB MAR21 SBM + MAR23 RRAO + Euler Attribution.
 * Compiled with: clang -O3 -mcpu=native
 * Uses explicit <arm_neon.h> float64x2_t SIMD intrinsics, fused 3-scenario
 * quadratic forms, branchless NEON psi indicator, and matched pre-touch.
 */
#include <arm_neon.h>
#include "frtbsbm_common.h"

static inline double scale_corr_scalar(double r, int scen) {
    if (scen == 1) return r;
    if (scen == 0) {
        double a = 2.0 * r - 1.0;
        double b = 0.75 * r;
        return a > b ? a : b;
    }
    double h = 1.25 * r;
    return h < 1.0 ? h : 1.0;
}

static void eval_delta_or_vega_rc_simd(
    const BucketDesc *buckets,
    uint32_t nb,
    const double *rw_base,
    const double *rho_pool,
    const double *gamma_base,
    const double *sens,
    double caps_out[3],
    uint32_t *alt_bits_out,
    double kb_save[3][FRTB_MAX_BUCKETS_PER_RC],
    double seff_save[3][FRTB_MAX_BUCKETS_PER_RC],
    double sb_save[FRTB_MAX_BUCKETS_PER_RC],
    uint8_t used_alt_save[3]
) {
    if (nb == 0) {
        caps_out[0] = caps_out[1] = caps_out[2] = 0.0;
        *alt_bits_out = 0;
        return;
    }
    const float64x2_t v2 = vdupq_n_f64(2.0);
    const float64x2_t v1 = vdupq_n_f64(1.0);
    const float64x2_t v075 = vdupq_n_f64(0.75);
    const float64x2_t v125 = vdupq_n_f64(1.25);

    double ws_all[FRTB_MAX_BUCKETS_PER_RC][FRTB_MAX_RF_PER_BUCKET];
    uint32_t rf_off = 0;

    for (uint32_t bi = 0; bi < nb; bi++) {
        uint32_t m = buckets[bi].rf_cnt;
        float64x2_t vsb = vdupq_n_f64(0.0);
        float64x2_t vdiag = vdupq_n_f64(0.0);
        float64x2_t vabs = vdupq_n_f64(0.0);
        uint32_t k = 0;
        for (; k + 2 <= m; k += 2) {
            float64x2_t rw = vld1q_f64(rw_base + rf_off + k);
            float64x2_t sv = vld1q_f64(sens + rf_off + k);
            float64x2_t w = vmulq_f64(rw, sv);
            vst1q_f64(ws_all[bi] + k, w);
            vsb = vaddq_f64(vsb, w);
            vdiag = vfmaq_f64(vdiag, w, w);
            vabs = vaddq_f64(vabs, vabsq_f64(w));
        }
        double sb = vaddvq_f64(vsb);
        double diag = vaddvq_f64(vdiag);
        double abs_sum = vaddvq_f64(vabs);
        for (; k < m; k++) {
            double w = rw_base[rf_off + k] * sens[rf_off + k];
            ws_all[bi][k] = w;
            sb += w;
            diag += w * w;
            abs_sum += fabs(w);
        }
        sb_save[bi] = sb;

        if (buckets[bi].bucket_flags & BUCKET_FLAG_OTHER) {
            kb_save[0][bi] = kb_save[1][bi] = kb_save[2][bi] = abs_sum;
        } else {
            const double *rho = rho_pool + buckets[bi].rho_off;
            float64x2_t acc_l = vdupq_n_f64(0.0);
            float64x2_t acc_m = vdupq_n_f64(0.0);
            float64x2_t acc_h = vdupq_n_f64(0.0);
            double tail_l = 0.0, tail_m = 0.0, tail_h = 0.0;

            for (uint32_t i = 0; i < m; i++) {
                double wi = ws_all[bi][i];
                float64x2_t vwi = vdupq_n_f64(wi);
                const double *row = rho + (size_t)i * m;
                uint32_t j = i + 1;
                for (; j + 2 <= m; j += 2) {
                    float64x2_t wj = vld1q_f64(ws_all[bi] + j);
                    float64x2_t prod = vmulq_f64(vwi, wj);
                    float64x2_t r = vld1q_f64(row + j);
                    float64x2_t rl = vmaxq_f64(vsubq_f64(vmulq_f64(v2, r), v1), vmulq_f64(v075, r));
                    float64x2_t rh = vminq_f64(v1, vmulq_f64(v125, r));
                    acc_l = vfmaq_f64(acc_l, rl, prod);
                    acc_m = vfmaq_f64(acc_m, r, prod);
                    acc_h = vfmaq_f64(acc_h, rh, prod);
                }
                for (; j < m; j++) {
                    double prod = wi * ws_all[bi][j];
                    double r = row[j];
                    double rl = (2.0 * r - 1.0 > 0.75 * r) ? (2.0 * r - 1.0) : (0.75 * r);
                    double rh = (1.25 * r < 1.0) ? (1.25 * r) : 1.0;
                    tail_l += rl * prod;
                    tail_m += r * prod;
                    tail_h += rh * prod;
                }
            }
            double ql = diag + 2.0 * (vaddvq_f64(acc_l) + tail_l);
            double qm = diag + 2.0 * (vaddvq_f64(acc_m) + tail_m);
            double qh = diag + 2.0 * (vaddvq_f64(acc_h) + tail_h);
            kb_save[0][bi] = ql > 0.0 ? sqrt(ql) : 0.0;
            kb_save[1][bi] = qm > 0.0 ? sqrt(qm) : 0.0;
            kb_save[2][bi] = qh > 0.0 ? sqrt(qh) : 0.0;
        }
        rf_off += m;
    }

    uint32_t alt_bits = 0;
    for (int s = 0; s < 3; s++) {
        double diag_rc = 0.0;
        double cross_rc = 0.0;
        for (uint32_t b = 0; b < nb; b++) {
            double kb = kb_save[s][b];
            diag_rc += kb * kb;
            seff_save[s][b] = sb_save[b];
            if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) continue;
            for (uint32_t c = b + 1; c < nb; c++) {
                if (buckets[c].bucket_flags & BUCKET_FLAG_OTHER) continue;
                cross_rc += scale_corr_scalar(gamma_base[(size_t)b * nb + c], s) * sb_save[b] * sb_save[c];
            }
        }
        double q_rc = diag_rc + 2.0 * cross_rc;
        if (q_rc < 0.0) {
            used_alt_save[s] = 1;
            alt_bits |= (1U << s);
            for (uint32_t b = 0; b < nb; b++) {
                double sb = sb_save[b];
                double kb = kb_save[s][b];
                if (sb > kb) sb = kb;
                if (sb < -kb) sb = -kb;
                seff_save[s][b] = sb;
            }
            double cross_alt = 0.0;
            for (uint32_t b = 0; b < nb; b++) {
                if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) continue;
                for (uint32_t c = b + 1; c < nb; c++) {
                    if (buckets[c].bucket_flags & BUCKET_FLAG_OTHER) continue;
                    cross_alt += scale_corr_scalar(gamma_base[(size_t)b * nb + c], s) * seff_save[s][b] * seff_save[s][c];
                }
            }
            q_rc = diag_rc + 2.0 * cross_alt;
        } else {
            used_alt_save[s] = 0;
        }
        caps_out[s] = q_rc > 0.0 ? sqrt(q_rc) : 0.0;
    }
    *alt_bits_out = alt_bits;
}

static void eval_euler_rc_simd(
    const BucketDesc *buckets,
    uint32_t nb,
    const double *rw_base,
    const double *rho_pool,
    const double *gamma_base,
    const double *sens,
    int scen,
    double cap,
    const double kb[FRTB_MAX_BUCKETS_PER_RC],
    const double seff[FRTB_MAX_BUCKETS_PER_RC],
    const double sb[FRTB_MAX_BUCKETS_PER_RC],
    uint8_t used_alt,
    double *grad_out
) {
    uint32_t total_rf = 0;
    for (uint32_t b = 0; b < nb; b++) total_rf += buckets[b].rf_cnt;
    if (total_rf == 0 || cap <= 0.0) {
        memset(grad_out, 0, (size_t)total_rf * sizeof(double));
        return;
    }
    const float64x2_t v2 = vdupq_n_f64(2.0);
    const float64x2_t v1 = vdupq_n_f64(1.0);
    const float64x2_t v075 = vdupq_n_f64(0.75);
    const float64x2_t v125 = vdupq_n_f64(1.25);

    double gb[FRTB_MAX_BUCKETS_PER_RC];
    for (uint32_t b = 0; b < nb; b++) {
        if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) { gb[b] = 0.0; continue; }
        double acc = 0.0;
        for (uint32_t c = 0; c < nb; c++) {
            if (c == b || (buckets[c].bucket_flags & BUCKET_FLAG_OTHER)) continue;
            acc += scale_corr_scalar(gamma_base[(size_t)b * nb + c], scen) * seff[c];
        }
        gb[b] = acc;
    }

    uint32_t off = 0;
    double inv_cap = 1.0 / cap;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t m = buckets[b].rf_cnt;
        double ws[FRTB_MAX_RF_PER_BUCKET];
        for (uint32_t k = 0; k < m; k++) ws[k] = rw_base[off + k] * sens[off + k];
        if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) {
            for (uint32_t k = 0; k < m; k++) {
                double sgn = ws[k] > 0.0 ? 1.0 : (ws[k] < 0.0 ? -1.0 : 0.0);
                grad_out[off + k] = rw_base[off + k] * (kb[b] * sgn * inv_cap);
            }
        } else {
            const double *rho = rho_pool + buckets[b].rho_off;
            int clipped = used_alt && (fabs(sb[b]) > kb[b]);
            if (clipped && kb[b] <= 0.0) {
                memset(grad_out + off, 0, (size_t)m * sizeof(double));
            } else {
                double scale = inv_cap;
                double add_gb = gb[b];
                if (clipped) {
                    double sigma = sb[b] > 0.0 ? 1.0 : -1.0;
                    scale = (1.0 + sigma * gb[b] / kb[b]) * inv_cap;
                    add_gb = 0.0;
                }
                for (uint32_t k = 0; k < m; k++) {
                    const double *row = rho + (size_t)k * m;
                    float64x2_t vacc = vdupq_n_f64(0.0);
                    uint32_t l = 0;
                    for (; l + 2 <= m; l += 2) {
                        float64x2_t wl = vld1q_f64(ws + l);
                        float64x2_t r = vld1q_f64(row + l);
                        float64x2_t rs;
                        if (scen == 1) rs = r;
                        else if (scen == 0) rs = vmaxq_f64(vsubq_f64(vmulq_f64(v2, r), v1), vmulq_f64(v075, r));
                        else rs = vminq_f64(v1, vmulq_f64(v125, r));
                        vacc = vfmaq_f64(vacc, rs, wl);
                    }
                    double rws = vaddvq_f64(vacc);
                    for (; l < m; l++) rws += scale_corr_scalar(row[l], scen) * ws[l];
                    /* Diagonal rho[k,k] = 1 -> scale_corr(1.0) = 1.0 already exact for all 3 scenarios! */
                    grad_out[off + k] = rw_base[off + k] * (rws + add_gb) * scale;
                }
            }
        }
        off += m;
    }
}

static void eval_curv_rc_simd(
    const BucketDesc *buckets,
    uint32_t nb,
    const double *rw_base,
    const double *rho_pool,
    const double *gamma_base,
    const double *v0,
    const double *vup,
    const double *vdn,
    const double *sdelta,
    double caps_out[3]
) {
    if (nb == 0) {
        caps_out[0] = caps_out[1] = caps_out[2] = 0.0;
        return;
    }
    const float64x2_t v0z = vdupq_n_f64(0.0);
    const float64x2_t v2 = vdupq_n_f64(2.0);
    const float64x2_t v1 = vdupq_n_f64(1.0);
    const float64x2_t v075 = vdupq_n_f64(0.75);
    const float64x2_t v125 = vdupq_n_f64(1.25);

    double kb[3][FRTB_MAX_BUCKETS_PER_RC];
    double sb[3][FRTB_MAX_BUCKETS_PER_RC];
    uint32_t rf_off = 0;

    for (uint32_t bi = 0; bi < nb; bi++) {
        uint32_t m = buckets[bi].rf_cnt;
        double cu[FRTB_MAX_RF_PER_BUCKET], cd[FRTB_MAX_RF_PER_BUCKET];
        double sum_u = 0.0, sum_d = 0.0;
        double diag_u = 0.0, diag_d = 0.0;
        double pos_sum_u = 0.0, pos_sum_d = 0.0;
        for (uint32_t k = 0; k < m; k++) {
            double rw = rw_base[rf_off + k];
            double u = -(vup[rf_off + k] - v0[rf_off + k] - rw * sdelta[rf_off + k]);
            double d = -(vdn[rf_off + k] - v0[rf_off + k] + rw * sdelta[rf_off + k]);
            cu[k] = u;
            cd[k] = d;
            sum_u += u;
            sum_d += d;
            if (u > 0.0) { diag_u += u * u; pos_sum_u += u; }
            if (d > 0.0) { diag_d += d * d; pos_sum_d += d; }
        }
        if (buckets[bi].bucket_flags & BUCKET_FLAG_OTHER) {
            double ksel = pos_sum_u, ssel = sum_u;
            if (!(pos_sum_u > pos_sum_d || (pos_sum_u == pos_sum_d && sum_u > sum_d))) {
                ksel = pos_sum_d;
                ssel = sum_d;
            }
            for (int s = 0; s < 3; s++) { kb[s][bi] = ksel; sb[s][bi] = ssel; }
        } else {
            const double *rho = rho_pool + buckets[bi].rho_off;
            float64x2_t ou_l = v0z, ou_m = v0z, ou_h = v0z;
            float64x2_t od_l = v0z, od_m = v0z, od_h = v0z;
            double tu_l = 0.0, tu_m = 0.0, tu_h = 0.0;
            double td_l = 0.0, td_m = 0.0, td_h = 0.0;

            for (uint32_t i = 0; i < m; i++) {
                float64x2_t vui = vdupq_n_f64(cu[i]);
                float64x2_t vdi = vdupq_n_f64(cd[i]);
                uint64x2_t mui = vcltq_f64(vui, v0z);
                uint64x2_t mdi = vcltq_f64(vdi, v0z);
                const double *row = rho + (size_t)i * m;
                uint32_t j = i + 1;
                for (; j + 2 <= m; j += 2) {
                    float64x2_t r = vld1q_f64(row + j);
                    float64x2_t rl = vmaxq_f64(vsubq_f64(vmulq_f64(v2, r), v1), vmulq_f64(v075, r));
                    float64x2_t rh = vminq_f64(v1, vmulq_f64(v125, r));

                    float64x2_t vuj = vld1q_f64(cu + j);
                    uint64x2_t both_neg_u = vandq_u64(mui, vcltq_f64(vuj, v0z));
                    float64x2_t pu = vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(vmulq_f64(vui, vuj)), both_neg_u));
                    ou_l = vfmaq_f64(ou_l, rl, pu);
                    ou_m = vfmaq_f64(ou_m, r, pu);
                    ou_h = vfmaq_f64(ou_h, rh, pu);

                    float64x2_t vdj = vld1q_f64(cd + j);
                    uint64x2_t both_neg_d = vandq_u64(mdi, vcltq_f64(vdj, v0z));
                    float64x2_t pd = vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(vmulq_f64(vdi, vdj)), both_neg_d));
                    od_l = vfmaq_f64(od_l, rl, pd);
                    od_m = vfmaq_f64(od_m, r, pd);
                    od_h = vfmaq_f64(od_h, rh, pd);
                }
                for (; j < m; j++) {
                    double r = row[j];
                    double rl = (2.0 * r - 1.0 > 0.75 * r) ? (2.0 * r - 1.0) : (0.75 * r);
                    double rh = (1.25 * r < 1.0) ? (1.25 * r) : 1.0;
                    if (!(cu[i] < 0.0 && cu[j] < 0.0)) {
                        double p = cu[i] * cu[j];
                        tu_l += rl * p; tu_m += r * p; tu_h += rh * p;
                    }
                    if (!(cd[i] < 0.0 && cd[j] < 0.0)) {
                        double p = cd[i] * cd[j];
                        td_l += rl * p; td_m += r * p; td_h += rh * p;
                    }
                }
            }
            double qu[3] = {
                diag_u + 2.0 * (vaddvq_f64(ou_l) + tu_l),
                diag_u + 2.0 * (vaddvq_f64(ou_m) + tu_m),
                diag_u + 2.0 * (vaddvq_f64(ou_h) + tu_h)
            };
            double qd[3] = {
                diag_d + 2.0 * (vaddvq_f64(od_l) + td_l),
                diag_d + 2.0 * (vaddvq_f64(od_m) + td_m),
                diag_d + 2.0 * (vaddvq_f64(od_h) + td_h)
            };
            for (int s = 0; s < 3; s++) {
                double ku = qu[s] > 0.0 ? sqrt(qu[s]) : 0.0;
                double kd = qd[s] > 0.0 ? sqrt(qd[s]) : 0.0;
                if (ku > kd || (ku == kd && sum_u > sum_d)) {
                    kb[s][bi] = ku;
                    sb[s][bi] = sum_u;
                } else {
                    kb[s][bi] = kd;
                    sb[s][bi] = sum_d;
                }
            }
        }
        rf_off += m;
    }

    for (int s = 0; s < 3; s++) {
        double q_rc = 0.0;
        for (uint32_t b = 0; b < nb; b++) {
            q_rc += kb[s][b] * kb[s][b];
            if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) continue;
            for (uint32_t c = b + 1; c < nb; c++) {
                if (buckets[c].bucket_flags & BUCKET_FLAG_OTHER) continue;
                if (!(sb[s][b] < 0.0 && sb[s][c] < 0.0)) {
                    q_rc += 2.0 * scale_corr_scalar(gamma_base[(size_t)b * nb + c], s) * sb[s][b] * sb[s][c];
                }
            }
        }
        caps_out[s] = q_rc > 0.0 ? sqrt(q_rc) : 0.0;
    }
}

int main(int argc, char **argv) {
    int in_fd = -1, out_fd = -1;
    uint8_t *in_buf = NULL;
    size_t in_len = 0;
    int rc = io_open_and_load(argc, argv, &in_fd, &out_fd, &in_buf, &in_len);
    if (rc != 0) return rc;

    ParsedInput pi;
    rc = validate_and_parse(in_buf, in_len, &pi);
    if (rc != 0) {
        munmap(in_buf, in_len);
        close(in_fd);
        close(out_fd);
        return rc;
    }

    const FrtbHeader *h = &pi.hdr;
    size_t out_len = output_total_bytes(h);
    uint8_t *out_buf = (uint8_t *)mmap(NULL, out_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) {
        munmap(in_buf, in_len);
        close(in_fd);
        close(out_fd);
        return 8;
    }
    memset(out_buf, 0, out_len);

    size_t rec_sz = output_record_bytes(h->n_rc);
    double *euler_d_p0 = (double *)(out_buf + sizeof(FrtbOutHeader) + (size_t)h->n_portfolios * rec_sz);
    double *euler_v_p0 = euler_d_p0 + h->total_delta_rf;
    double *euler_d_mean = euler_v_p0 + h->total_vega_rf;
    double *euler_v_mean = euler_d_mean + h->total_delta_rf;
    double tmp_ed[FRTB_MAX_RF_TOTAL];
    double tmp_ev[FRTB_MAX_RF_TOTAL];

    uint64_t t0 = read_cntvct();

    uint32_t total_alt_hits = 0;
    double sum_sa = 0.0;
    double max_sa = 0.0;

    for (uint32_t p = 0; p < h->n_portfolios; p++) {
        const double *pr = pi.port_data + (size_t)p * pi.port_stride_f64;
        const double *sd = pr;
        const double *sv = sd + h->total_delta_rf;
        const double *cv0 = sv + h->total_vega_rf;
        const double *cvu = cv0 + h->total_curv_rf;
        const double *cvd = cvu + h->total_curv_rf;
        const double *csd = cvd + h->total_curv_rf;
        double re = csd[h->total_curv_rf];
        double ro = csd[h->total_curv_rf + 1];

        uint8_t *rec = out_buf + sizeof(FrtbOutHeader) + (size_t)p * rec_sz;
        double *rc_d = (double *)(rec + 64);
        double *rc_v = rc_d + (size_t)h->n_rc * 3ULL;
        double *rc_c = rc_v + (size_t)h->n_rc * 3ULL;

        double d_kb[FRTB_MAX_RC][3][FRTB_MAX_BUCKETS_PER_RC];
        double d_seff[FRTB_MAX_RC][3][FRTB_MAX_BUCKETS_PER_RC];
        double d_sb[FRTB_MAX_RC][FRTB_MAX_BUCKETS_PER_RC];
        uint8_t d_alt[FRTB_MAX_RC][3];

        double v_kb[FRTB_MAX_RC][3][FRTB_MAX_BUCKETS_PER_RC];
        double v_seff[FRTB_MAX_RC][3][FRTB_MAX_BUCKETS_PER_RC];
        double v_sb[FRTB_MAX_RC][FRTB_MAX_BUCKETS_PER_RC];
        uint8_t v_alt[FRTB_MAX_RC][3];

        uint32_t mask = 0;
        double tot_scen[3] = {0.0, 0.0, 0.0};
        double sbm_rc_max = 0.0;

        for (uint32_t r = 0; r < h->n_rc; r++) {
            const RcDesc *rd = &pi.rc_descs[r];
            uint32_t dbits = 0, vbits = 0;
            eval_delta_or_vega_rc_simd(
                pi.d_buckets + rd->d_boff, rd->d_bcnt,
                pi.delta_rw + rd->d_roff, pi.rho_pool,
                pi.gamma_d_pool + pi.gamma_d_off[r],
                sd + rd->d_roff, rc_d + r * 3, &dbits,
                d_kb[r], d_seff[r], d_sb[r], d_alt[r]
            );
            eval_delta_or_vega_rc_simd(
                pi.v_buckets + rd->v_boff, rd->v_bcnt,
                pi.vega_rw + rd->v_roff, pi.rho_pool,
                pi.gamma_v_pool + pi.gamma_v_off[r],
                sv + rd->v_roff, rc_v + r * 3, &vbits,
                v_kb[r], v_seff[r], v_sb[r], v_alt[r]
            );
            eval_curv_rc_simd(
                pi.c_buckets + rd->c_boff, rd->c_bcnt,
                pi.curv_rw + rd->c_roff, pi.rho_pool,
                pi.gamma_c_pool + pi.gamma_c_off[r],
                cv0 + rd->c_roff, cvu + rd->c_roff, cvd + rd->c_roff, csd + rd->c_roff,
                rc_c + r * 3
            );
            if (r < 5U) {
                mask |= (dbits << (r * 6U)) | (vbits << (r * 6U + 3U));
            }
            total_alt_hits += (uint32_t)(__builtin_popcount(dbits) + __builtin_popcount(vbits));

            double rc_best = 0.0;
            for (int s = 0; s < 3; s++) {
                double sum_rc_s = rc_d[r * 3 + s] + rc_v[r * 3 + s] + rc_c[r * 3 + s];
                tot_scen[s] += sum_rc_s;
                if (s == 0 || sum_rc_s > rc_best) rc_best = sum_rc_s;
            }
            sbm_rc_max += rc_best;
        }

        uint32_t best_s = 0;
        double sbm_port = tot_scen[0];
        if (tot_scen[1] > sbm_port) { sbm_port = tot_scen[1]; best_s = 1; }
        if (tot_scen[2] > sbm_port) { sbm_port = tot_scen[2]; best_s = 2; }
        double rrao = h->rrao_exotic_rw * re + h->rrao_other_rw * ro;
        double total_sa = sbm_port + rrao;
        sum_sa += total_sa;
        if (p == 0 || total_sa > max_sa) max_sa = total_sa;

        double *rec_f64 = (double *)rec;
        rec_f64[0] = tot_scen[0];
        rec_f64[1] = tot_scen[1];
        rec_f64[2] = tot_scen[2];
        rec_f64[3] = sbm_port;
        rec_f64[4] = sbm_rc_max;
        rec_f64[5] = rrao;
        rec_f64[6] = total_sa;
        uint32_t *rec_u32 = (uint32_t *)(rec + 56);
        rec_u32[0] = best_s;
        rec_u32[1] = mask;

        for (uint32_t r = 0; r < h->n_rc; r++) {
            const RcDesc *rd = &pi.rc_descs[r];
            if (rd->d_rcnt > 0) {
                eval_euler_rc_simd(
                    pi.d_buckets + rd->d_boff, rd->d_bcnt,
                    pi.delta_rw + rd->d_roff, pi.rho_pool,
                    pi.gamma_d_pool + pi.gamma_d_off[r],
                    sd + rd->d_roff, (int)best_s, rc_d[r * 3 + best_s],
                    d_kb[r][best_s], d_seff[r][best_s], d_sb[r], d_alt[r][best_s],
                    tmp_ed + rd->d_roff
                );
            }
            if (rd->v_rcnt > 0) {
                eval_euler_rc_simd(
                    pi.v_buckets + rd->v_boff, rd->v_bcnt,
                    pi.vega_rw + rd->v_roff, pi.rho_pool,
                    pi.gamma_v_pool + pi.gamma_v_off[r],
                    sv + rd->v_roff, (int)best_s, rc_v[r * 3 + best_s],
                    v_kb[r][best_s], v_seff[r][best_s], v_sb[r], v_alt[r][best_s],
                    tmp_ev + rd->v_roff
                );
            }
        }
        if (p == 0) {
            memcpy(euler_d_p0, tmp_ed, (size_t)h->total_delta_rf * sizeof(double));
            memcpy(euler_v_p0, tmp_ev, (size_t)h->total_vega_rf * sizeof(double));
        }
        uint32_t k = 0;
        for (; k + 2 <= h->total_delta_rf; k += 2) {
            vst1q_f64(euler_d_mean + k, vaddq_f64(vld1q_f64(euler_d_mean + k), vld1q_f64(tmp_ed + k)));
        }
        for (; k < h->total_delta_rf; k++) euler_d_mean[k] += tmp_ed[k];
        k = 0;
        for (; k + 2 <= h->total_vega_rf; k += 2) {
            vst1q_f64(euler_v_mean + k, vaddq_f64(vld1q_f64(euler_v_mean + k), vld1q_f64(tmp_ev + k)));
        }
        for (; k < h->total_vega_rf; k++) euler_v_mean[k] += tmp_ev[k];
    }

    double inv_n = 1.0 / (double)h->n_portfolios;
    for (uint32_t k = 0; k < h->total_delta_rf; k++) euler_d_mean[k] *= inv_n;
    for (uint32_t k = 0; k < h->total_vega_rf; k++) euler_v_mean[k] *= inv_n;

    uint64_t t1 = read_cntvct();
    FrtbOutHeader *oh = (FrtbOutHeader *)out_buf;
    memcpy(oh->magic, "FRTBOUT1", 8);
    oh->version = 1U;
    oh->n_rc = h->n_rc;
    oh->n_portfolios = h->n_portfolios;
    oh->total_delta_rf = h->total_delta_rf;
    oh->total_vega_rf = h->total_vega_rf;
    oh->alt_spec_hits = total_alt_hits;
    oh->compute_ticks = t1 - t0;
    oh->cntfrq_hz = read_cntfrq();
    oh->mean_total_sa = sum_sa * inv_n;
    oh->max_total_sa = max_sa;

    if (!check_output_finiteness(out_buf, h)) {
        munmap(out_buf, out_len);
        munmap(in_buf, in_len);
        close(in_fd);
        close(out_fd);
        return 14;
    }

    rc = io_write_and_close(in_fd, out_fd, out_buf, out_len);
    munmap(out_buf, out_len);
    munmap(in_buf, in_len);
    return rc;
}

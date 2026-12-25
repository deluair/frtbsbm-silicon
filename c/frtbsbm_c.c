/* Fair Scalar C baseline for FRTB MAR21 SBM + MAR23 RRAO + Euler Attribution.
 * Compiled with: clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize
 *
 * Uses the exact same one-shot correlation pre-pack, cached WS, and symmetric
 * pre-touch as NEON-C and raw ARM64, isolating pure scalar vs NEON SIMD.
 */
#include "frtbsbm_common.h"

typedef struct {
    double *rho_tri;
    double *rho_scen;
    double *gamma_scen;
    size_t bkt_tri_off[3 * FRTB_MAX_BUCKETS_TOTAL];
    size_t rho_tot;
    size_t gamma_tot;
} PrepackedCorr;

static inline double scale_corr_low(double r) {
    double a = 2.0 * r - 1.0;
    double b = 0.75 * r;
    return a > b ? a : b;
}

static inline double scale_corr_high(double r) {
    double h = 1.25 * r;
    return h < 1.0 ? h : 1.0;
}

static void prepack_correlations(const ParsedInput *pi, uint8_t *corr_buf, PrepackedCorr *pc) {
    const FrtbHeader *h = &pi->hdr;
    pc->rho_tot = pi->rho_tot;
    pc->gamma_tot = pi->gamma_tot;
    pc->rho_tri = (double *)corr_buf;
    size_t rho_tri_bytes = pi->rho_tot * 16ULL + 64ULL;
    pc->rho_scen = (double *)(corr_buf + rho_tri_bytes);
    size_t rho_scen_bytes = pi->rho_tot * 24ULL + 64ULL;
    pc->gamma_scen = (double *)(corr_buf + rho_tri_bytes + rho_scen_bytes);

    double *rL = pc->rho_scen;
    double *rM = rL + pi->rho_tot;
    double *rH = rM + pi->rho_tot;
    for (size_t i = 0; i < pi->rho_tot; i++) {
        double r = pi->rho_pool[i];
        rL[i] = scale_corr_low(r);
        rM[i] = r;
        rH[i] = scale_corr_high(r);
    }

    double *gL = pc->gamma_scen;
    double *gM = gL + pi->gamma_tot;
    double *gH = gM + pi->gamma_tot;
    for (size_t i = 0; i < pi->gamma_tot; i++) {
        double g = pi->gamma_d_pool[i];
        gL[i] = scale_corr_low(g);
        gM[i] = g;
        gH[i] = scale_corr_high(g);
    }

    uint32_t total_bkts = h->n_delta_buckets + h->n_vega_buckets + h->n_curv_buckets;
    size_t cur = 0;
    for (uint32_t b = 0; b < total_bkts; b++) {
        pc->bkt_tri_off[b] = cur;
        uint32_t m = pi->d_buckets[b].rf_cnt;
        size_t roff = pi->d_buckets[b].rho_off;
        for (uint32_t i = 0; i < m; i++) {
            size_t row = roff + (size_t)i * m;
            for (uint32_t j = i + 1; j < m; j++) {
                pc->rho_tri[cur++] = rL[row + j];
                pc->rho_tri[cur++] = rM[row + j];
                pc->rho_tri[cur++] = rH[row + j];
            }
        }
    }
}

static void eval_delta_or_vega_rc(
    const BucketDesc *restrict buckets,
    uint32_t nb,
    uint32_t bkt_global_base,
    const double *restrict rw_base,
    const PrepackedCorr *restrict pc,
    size_t gamma_off,
    const double *restrict sens,
    double *restrict ws_cache,
    double caps_out[3],
    uint32_t *restrict alt_bits_out,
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
    uint32_t rf_off = 0;
    for (uint32_t bi = 0; bi < nb; bi++) {
        uint32_t m = buckets[bi].rf_cnt;
        double *restrict ws = ws_cache + rf_off;
        double sb = 0.0;
        if (buckets[bi].bucket_flags & BUCKET_FLAG_OTHER) {
            double abs_sum = 0.0;
            for (uint32_t k = 0; k < m; k++) {
                double w = rw_base[rf_off + k] * sens[rf_off + k];
                ws[k] = w;
                sb += w;
                abs_sum += fabs(w);
            }
            sb_save[bi] = sb;
            kb_save[0][bi] = kb_save[1][bi] = kb_save[2][bi] = abs_sum;
        } else {
            double diag = 0.0;
            for (uint32_t k = 0; k < m; k++) {
                double w = rw_base[rf_off + k] * sens[rf_off + k];
                ws[k] = w;
                sb += w;
                diag += w * w;
            }
            sb_save[bi] = sb;
            const double *restrict tri = pc->rho_tri + pc->bkt_tri_off[bkt_global_base + bi];
            double off_l = 0.0, off_m = 0.0, off_h = 0.0;
            for (uint32_t i = 0; i < m; i++) {
                double wi = ws[i];
                for (uint32_t j = i + 1; j < m; j++) {
                    double prod = wi * ws[j];
                    off_l += tri[0] * prod;
                    off_m += tri[1] * prod;
                    off_h += tri[2] * prod;
                    tri += 3;
                }
            }
            kb_save[0][bi] = safe_sqrt_pos(diag + 2.0 * off_l);
            kb_save[1][bi] = safe_sqrt_pos(diag + 2.0 * off_m);
            kb_save[2][bi] = safe_sqrt_pos(diag + 2.0 * off_h);
        }
        rf_off += m;
    }

    uint32_t alt_bits = 0;
    for (int s = 0; s < 3; s++) {
        const double *gs = pc->gamma_scen + (size_t)s * pc->gamma_tot + gamma_off;
        double diag_rc = 0.0;
        double cross_rc = 0.0;
        for (uint32_t b = 0; b < nb; b++) {
            double kb = kb_save[s][b];
            diag_rc += kb * kb;
            seff_save[s][b] = sb_save[b];
            if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) continue;
            for (uint32_t c = b + 1; c < nb; c++) {
                if (buckets[c].bucket_flags & BUCKET_FLAG_OTHER) continue;
                cross_rc += gs[(size_t)b * nb + c] * sb_save[b] * sb_save[c];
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
                    cross_alt += gs[(size_t)b * nb + c] * seff_save[s][b] * seff_save[s][c];
                }
            }
            q_rc = diag_rc + 2.0 * cross_alt;
        } else {
            used_alt_save[s] = 0;
        }
        caps_out[s] = safe_sqrt_pos(q_rc);
    }
    *alt_bits_out = alt_bits;
}

static void eval_euler_rc(
    const BucketDesc *restrict buckets,
    uint32_t nb,
    const double *restrict rw_base,
    const PrepackedCorr *restrict pc,
    size_t gamma_off,
    const double *restrict ws_cache,
    int scen,
    double cap,
    const double kb[FRTB_MAX_BUCKETS_PER_RC],
    const double seff[FRTB_MAX_BUCKETS_PER_RC],
    const double sb[FRTB_MAX_BUCKETS_PER_RC],
    uint8_t used_alt,
    double *restrict grad_out
) {
    uint32_t total_rf = 0;
    for (uint32_t b = 0; b < nb; b++) total_rf += buckets[b].rf_cnt;
    if (total_rf == 0 || cap <= 0.0) {
        for (uint32_t k = 0; k < total_rf; k++) grad_out[k] = 0.0;
        return;
    }
    const double *gs = pc->gamma_scen + (size_t)scen * pc->gamma_tot + gamma_off;
    const double *rs = pc->rho_scen + (size_t)scen * pc->rho_tot;
    double gb[FRTB_MAX_BUCKETS_PER_RC];
    for (uint32_t b = 0; b < nb; b++) {
        if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) {
            gb[b] = 0.0;
            continue;
        }
        double acc = 0.0;
        for (uint32_t c = 0; c < nb; c++) {
            if (c == b || (buckets[c].bucket_flags & BUCKET_FLAG_OTHER)) continue;
            acc += gs[(size_t)b * nb + c] * seff[c];
        }
        gb[b] = acc;
    }
    uint32_t off = 0;
    double inv_cap = 1.0 / cap;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t m = buckets[b].rf_cnt;
        const double *ws = ws_cache + off;
        if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) {
            for (uint32_t k = 0; k < m; k++) {
                double sgn = ws[k] > 0.0 ? 1.0 : (ws[k] < 0.0 ? -1.0 : 0.0);
                grad_out[off + k] = rw_base[off + k] * (kb[b] * sgn * inv_cap);
            }
        } else {
            const double *rho = rs + buckets[b].rho_off;
            int clipped = used_alt && (fabs(sb[b]) > kb[b]);
            if (clipped) {
                if (kb[b] <= 0.0) {
                    for (uint32_t k = 0; k < m; k++) grad_out[off + k] = 0.0;
                } else {
                    double sigma = sb[b] > 0.0 ? 1.0 : -1.0;
                    double scale = (1.0 + sigma * gb[b] / kb[b]) * inv_cap;
                    for (uint32_t k = 0; k < m; k++) {
                        double rws = 0.0;
                        const double *row = rho + (size_t)k * m;
                        for (uint32_t l = 0; l < m; l++) rws += row[l] * ws[l];
                        grad_out[off + k] = rw_base[off + k] * rws * scale;
                    }
                }
            } else if (kb[b] <= 0.0) {
                /* Floored intra-bucket quadratic (Q_b <= 0 -> K_b = 0): d(K_b^2)/d(WS) = 0. */
                double term = gb[b] * inv_cap;
                for (uint32_t k = 0; k < m; k++) {
                    grad_out[off + k] = rw_base[off + k] * term;
                }
            } else {
                for (uint32_t k = 0; k < m; k++) {
                    double rws = 0.0;
                    const double *row = rho + (size_t)k * m;
                    for (uint32_t l = 0; l < m; l++) rws += row[l] * ws[l];
                    grad_out[off + k] = rw_base[off + k] * (rws + gb[b]) * inv_cap;
                }
            }
        }
        off += m;
    }
}

static void eval_curv_rc(
    const BucketDesc *buckets,
    uint32_t nb,
    uint32_t bkt_global_base,
    const double *rw_up,
    const double *rw_dn,
    const PrepackedCorr *pc,
    size_t gamma_off,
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
            double u = -(vup[rf_off + k] - v0[rf_off + k] - rw_up[rf_off + k] * sdelta[rf_off + k]);
            double d = -(vdn[rf_off + k] - v0[rf_off + k] + rw_dn[rf_off + k] * sdelta[rf_off + k]);
            cu[k] = u;
            cd[k] = d;
            sum_u += u;
            sum_d += d;
            if (!(u <= 0.0)) { diag_u += u * u; pos_sum_u += u; }
            if (!(d <= 0.0)) { diag_d += d * d; pos_sum_d += d; }
        }
        if (buckets[bi].bucket_flags & BUCKET_FLAG_OTHER) {
            double ksel, ssel;
            if (!is_finite_f64(pos_sum_u) || !is_finite_f64(pos_sum_d) ||
                !is_finite_f64(sum_u) || !is_finite_f64(sum_d)) {
                ksel = NAN;
                ssel = NAN;
            } else if (pos_sum_u > pos_sum_d || (pos_sum_u == pos_sum_d && sum_u > sum_d)) {
                ksel = pos_sum_u;
                ssel = sum_u;
            } else {
                ksel = pos_sum_d;
                ssel = sum_d;
            }
            for (int s = 0; s < 3; s++) { kb[s][bi] = ksel; sb[s][bi] = ssel; }
        } else {
            const double *tri = pc->rho_tri + pc->bkt_tri_off[bkt_global_base + bi];
            double ou_l = 0.0, ou_m = 0.0, ou_h = 0.0;
            double od_l = 0.0, od_m = 0.0, od_h = 0.0;
            for (uint32_t i = 0; i < m; i++) {
                double ui = cu[i], di = cd[i];
                for (uint32_t j = i + 1; j < m; j++) {
                    double rl = tri[0], rm = tri[1], rh = tri[2];
                    tri += 3;
                    double uj = cu[j];
                    if (!(ui < 0.0 && uj < 0.0)) {
                        double p = ui * uj;
                        ou_l += rl * p; ou_m += rm * p; ou_h += rh * p;
                    }
                    double dj = cd[j];
                    if (!(di < 0.0 && dj < 0.0)) {
                        double p = di * dj;
                        od_l += rl * p; od_m += rm * p; od_h += rh * p;
                    }
                }
            }
            double qu[3] = { diag_u + 2.0 * ou_l, diag_u + 2.0 * ou_m, diag_u + 2.0 * ou_h };
            double qd[3] = { diag_d + 2.0 * od_l, diag_d + 2.0 * od_m, diag_d + 2.0 * od_h };
            for (int s = 0; s < 3; s++) {
                double ku = safe_sqrt_pos(qu[s]);
                double kd = safe_sqrt_pos(qd[s]);
                if (!is_finite_f64(ku) || !is_finite_f64(kd) ||
                    !is_finite_f64(sum_u) || !is_finite_f64(sum_d)) {
                    kb[s][bi] = NAN;
                    sb[s][bi] = NAN;
                } else if (ku > kd || (ku == kd && sum_u > sum_d)) {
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
        const double *gs = pc->gamma_scen + (size_t)s * pc->gamma_tot + gamma_off;
        double q_rc = 0.0;
        for (uint32_t b = 0; b < nb; b++) {
            q_rc += kb[s][b] * kb[s][b];
            if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) continue;
            for (uint32_t c = b + 1; c < nb; c++) {
                if (buckets[c].bucket_flags & BUCKET_FLAG_OTHER) continue;
                if (!(sb[s][b] < 0.0 && sb[s][c] < 0.0)) {
                    q_rc += 2.0 * gs[(size_t)b * nb + c] * sb[s][b] * sb[s][c];
                }
            }
        }
        caps_out[s] = safe_sqrt_pos(q_rc);
    }
}

int main(int argc, char **argv) {
    int in_fd = -1, out_fd = -1;
    struct stat in_st;
    uint8_t *in_buf = NULL;
    size_t in_len = 0;
    int rc = io_open_and_load_input(argc, argv, &in_fd, &in_st, &in_buf, &in_len);
    if (rc != 0) return rc;

    ParsedInput pi;
    rc = validate_and_parse(in_buf, in_len, &pi);
    if (rc != 0) {
        munmap(in_buf, in_len);
        close(in_fd);
        return rc;
    }

    rc = io_open_output_checked(argv[2], &in_st, &out_fd);
    if (rc != 0) {
        munmap(in_buf, in_len);
        close(in_fd);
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

    size_t corr_len = pi.rho_tot * 40ULL + pi.gamma_tot * 24ULL + 4096ULL;
    uint8_t *corr_buf = (uint8_t *)mmap(NULL, corr_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (corr_buf == MAP_FAILED) {
        munmap(out_buf, out_len);
        munmap(in_buf, in_len);
        close(in_fd);
        close(out_fd);
        return 8;
    }
    memset(corr_buf, 0, corr_len);

    size_t rec_sz = output_record_bytes(h->n_rc);
    double *euler_d_p0 = (double *)(out_buf + sizeof(FrtbOutHeader) + (size_t)h->n_portfolios * rec_sz);
    double *euler_v_p0 = euler_d_p0 + h->total_delta_rf;
    double *euler_d_mean = euler_v_p0 + h->total_vega_rf;
    double *euler_v_mean = euler_d_mean + h->total_delta_rf;
    double tmp_ed[FRTB_MAX_RF_TOTAL];
    double tmp_ev[FRTB_MAX_RF_TOTAL];
    double ws_d_cache[FRTB_MAX_RF_TOTAL];
    double ws_v_cache[FRTB_MAX_RF_TOTAL];
    PrepackedCorr pc;

    uint64_t t0 = read_cntvct();

    prepack_correlations(&pi, corr_buf, &pc);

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
            eval_delta_or_vega_rc(
                pi.d_buckets + rd->d_boff, rd->d_bcnt, rd->d_boff,
                pi.delta_rw + rd->d_roff, &pc, pi.gamma_d_off[r],
                sd + rd->d_roff, ws_d_cache + rd->d_roff, rc_d + r * 3, &dbits,
                d_kb[r], d_seff[r], d_sb[r], d_alt[r]
            );
            eval_delta_or_vega_rc(
                pi.v_buckets + rd->v_boff, rd->v_bcnt, h->n_delta_buckets + rd->v_boff,
                pi.vega_rw + rd->v_roff, &pc, pi.gd_tot + pi.gamma_v_off[r],
                sv + rd->v_roff, ws_v_cache + rd->v_roff, rc_v + r * 3, &vbits,
                v_kb[r], v_seff[r], v_sb[r], v_alt[r]
            );
            eval_curv_rc(
                pi.c_buckets + rd->c_boff, rd->c_bcnt,
                h->n_delta_buckets + h->n_vega_buckets + rd->c_boff,
                pi.curv_rw + rd->c_roff, pi.curv_rw_dn + rd->c_roff,
                &pc, pi.gd_tot + pi.gv_tot + pi.gamma_c_off[r],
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
                eval_euler_rc(
                    pi.d_buckets + rd->d_boff, rd->d_bcnt,
                    pi.delta_rw + rd->d_roff, &pc, pi.gamma_d_off[r],
                    ws_d_cache + rd->d_roff, (int)best_s, rc_d[r * 3 + best_s],
                    d_kb[r][best_s], d_seff[r][best_s], d_sb[r], d_alt[r][best_s],
                    tmp_ed + rd->d_roff
                );
            }
            if (rd->v_rcnt > 0) {
                eval_euler_rc(
                    pi.v_buckets + rd->v_boff, rd->v_bcnt,
                    pi.vega_rw + rd->v_roff, &pc, pi.gd_tot + pi.gamma_v_off[r],
                    ws_v_cache + rd->v_roff, (int)best_s, rc_v[r * 3 + best_s],
                    v_kb[r][best_s], v_seff[r][best_s], v_sb[r], v_alt[r][best_s],
                    tmp_ev + rd->v_roff
                );
            }
        }
        if (p == 0) {
            memcpy(euler_d_p0, tmp_ed, (size_t)h->total_delta_rf * sizeof(double));
            memcpy(euler_v_p0, tmp_ev, (size_t)h->total_vega_rf * sizeof(double));
        }
        for (uint32_t k = 0; k < h->total_delta_rf; k++) euler_d_mean[k] += tmp_ed[k];
        for (uint32_t k = 0; k < h->total_vega_rf; k++) euler_v_mean[k] += tmp_ev[k];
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
        munmap(corr_buf, corr_len);
        munmap(out_buf, out_len);
        munmap(in_buf, in_len);
        close(in_fd);
        close(out_fd);
        return 14;
    }

    rc = io_truncate_write_and_close(in_fd, out_fd, out_buf, out_len);
    munmap(corr_buf, corr_len);
    munmap(out_buf, out_len);
    munmap(in_buf, in_len);
    return rc;
}

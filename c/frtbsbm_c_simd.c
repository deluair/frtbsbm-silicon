/* Fair 100%-Matched NEON-C SIMD baseline for FRTB MAR21 SBM + MAR23 RRAO + Euler.
 * Compiled with: clang -O3 -mcpu=native  (strict IEEE-754; ZERO -ffast-math)
 *
 * Implements the EXACT SAME algorithm, layout, and optimizations as dist/frtbsbm_arm64:
 *  1. Symmetric pre-touched correlation scratch + one-shot NEON correlation pre-pack
 *     (pre-scaled row-major rho_scen[3], gamma_scen[3], and upper-triangle triples)
 *  2. 4-portfolio-parallel NEON float64x2_t tiling across Delta, Vega, Curvature & Euler
 *     with full `restrict` pointer qualification and standard-bucket dead-fabs elimination
 *  3. Cached L1-resident transposed ws4, sb4, and kb4[3] (zero WS recomputation in Euler)
 *  4. 2-row i-blocked 12-accumulator upper-triangle kernel + fused 4x3 NEON inter-bucket
 *     and branchless NEON curvature psi + MAR21.5(3)(a)(iii) direction selection
 *  5. Homogeneous 4-portfolio 4-row x 2-col NEON Euler fast path (+ m==1 fast path) &
 *     2-row x 4-col NEON per-lane fallback for mixed-scenario / MAR21.4(5)(b) batches
 *  6. Exact floored-bucket Euler (kb <= 0 -> d(K_b^2)/dWS = 0) & strict NaN/Inf propagation
 */
#include <arm_neon.h>
#include "frtbsbm_common.h"

typedef struct {
    double *rho_tri;
    double *rho_scen;
    double *gamma_scen;
    size_t bkt_tri_off[3 * FRTB_MAX_BUCKETS_TOTAL];
    size_t rho_tot;
    size_t gamma_tot;
} PrepackedCorr;

typedef struct {
    /* L1-resident 4-portfolio transposed slabs (identical layout to ARM64 arena) */
    double ws4_d[FRTB_MAX_RF_TOTAL][4] __attribute__((aligned(32)));
    double ws4_v[FRTB_MAX_RF_TOTAL][4] __attribute__((aligned(32)));
    double sb4_d[FRTB_MAX_BUCKETS_TOTAL][4] __attribute__((aligned(32)));
    double sb4_v[FRTB_MAX_BUCKETS_TOTAL][4] __attribute__((aligned(32)));
    double kb4_d[FRTB_MAX_BUCKETS_TOTAL][3][4] __attribute__((aligned(32)));
    double kb4_v[FRTB_MAX_BUCKETS_TOTAL][3][4] __attribute__((aligned(32)));
    double cu4[FRTB_MAX_RF_PER_BUCKET][4] __attribute__((aligned(32)));
    double cd4[FRTB_MAX_RF_PER_BUCKET][4] __attribute__((aligned(32)));
    double ckb4[3][FRTB_MAX_BUCKETS_PER_RC][4] __attribute__((aligned(32)));
    double csb4[3][FRTB_MAX_BUCKETS_PER_RC][4] __attribute__((aligned(32)));
    double gb4[FRTB_MAX_BUCKETS_PER_RC][4] __attribute__((aligned(32)));

    /* Cold MAR21.4(5)(b) save buffers (written only when q_rc < 0 triggers) */
    uint8_t d_alt[4][FRTB_MAX_RC];
    uint8_t v_alt[4][FRTB_MAX_RC];
    double d_seff_alt[4][FRTB_MAX_RC][3][FRTB_MAX_BUCKETS_PER_RC];
    double v_seff_alt[4][FRTB_MAX_RC][3][FRTB_MAX_BUCKETS_PER_RC];
} BatchScratch;

static inline float64x2_t safe_sqrt_pos_2d(float64x2_t q, float64x2_t vzero) {
    /* q - q is +0.0 for any finite q, and NaN for +Inf, -Inf, or NaN! */
    float64x2_t nan_if_inf = vsubq_f64(q, q);
    float64x2_t clamped = vmaxq_f64(q, vzero);
    return vsqrtq_f64(vaddq_f64(clamped, nan_if_inf));
}

static inline void branchless_curv_select_2d(
    float64x2_t ku, float64x2_t kd, float64x2_t su, float64x2_t sd,
    float64x2_t nan_sum, uint64x2_t sgt,
    double *restrict kb_out, double *restrict sb_out
) {
    float64x2_t poison = vaddq_f64(vaddq_f64(vsubq_f64(ku, ku), vsubq_f64(kd, kd)), nan_sum);
    uint64x2_t pick_u = vorrq_u64(vcgtq_f64(ku, kd), vandq_u64(vceqq_f64(ku, kd), sgt));
    vst1q_f64(kb_out, vaddq_f64(vbslq_f64(pick_u, ku, kd), poison));
    vst1q_f64(sb_out, vaddq_f64(vbslq_f64(pick_u, su, sd), poison));
}

static void prepack_correlations_simd(
    const ParsedInput *restrict pi,
    uint8_t *restrict corr_buf,
    PrepackedCorr *restrict pc
) {
    const FrtbHeader *h = &pi->hdr;
    pc->rho_tot = pi->rho_tot;
    pc->gamma_tot = pi->gamma_tot;
    pc->rho_tri = (double *)corr_buf;
    size_t rho_tri_bytes = pi->rho_tot * 16ULL + 64ULL;
    pc->rho_scen = (double *)(corr_buf + rho_tri_bytes);
    size_t rho_scen_bytes = pi->rho_tot * 24ULL + 64ULL;
    pc->gamma_scen = (double *)(corr_buf + rho_tri_bytes + rho_scen_bytes);

    const float64x2_t v2 = vdupq_n_f64(2.0);
    const float64x2_t v1 = vdupq_n_f64(1.0);
    const float64x2_t v075 = vdupq_n_f64(0.75);
    const float64x2_t v125 = vdupq_n_f64(1.25);

    double *restrict rL = pc->rho_scen;
    double *restrict rM = rL + pi->rho_tot;
    double *restrict rH = rM + pi->rho_tot;
    const double *restrict rho_in = pi->rho_pool;
    size_t i = 0;
    for (; i + 2 <= pi->rho_tot; i += 2) {
        float64x2_t r = vld1q_f64(rho_in + i);
        float64x2_t rl = vmaxq_f64(vsubq_f64(vmulq_f64(v2, r), v1), vmulq_f64(v075, r));
        float64x2_t rh = vminq_f64(v1, vmulq_f64(v125, r));
        vst1q_f64(rL + i, rl);
        vst1q_f64(rM + i, r);
        vst1q_f64(rH + i, rh);
    }
    for (; i < pi->rho_tot; i++) {
        double r = rho_in[i];
        double a = 2.0 * r - 1.0, b = 0.75 * r;
        rL[i] = a > b ? a : b;
        rM[i] = r;
        rH[i] = 1.25 * r < 1.0 ? 1.25 * r : 1.0;
    }

    double *restrict gL = pc->gamma_scen;
    double *restrict gM = gL + pi->gamma_tot;
    double *restrict gH = gM + pi->gamma_tot;
    const double *restrict gam_in = pi->gamma_d_pool;
    i = 0;
    for (; i + 2 <= pi->gamma_tot; i += 2) {
        float64x2_t g = vld1q_f64(gam_in + i);
        float64x2_t gl = vmaxq_f64(vsubq_f64(vmulq_f64(v2, g), v1), vmulq_f64(v075, g));
        float64x2_t gh = vminq_f64(v1, vmulq_f64(v125, g));
        vst1q_f64(gL + i, gl);
        vst1q_f64(gM + i, g);
        vst1q_f64(gH + i, gh);
    }
    for (; i < pi->gamma_tot; i++) {
        double g = gam_in[i];
        double a = 2.0 * g - 1.0, b = 0.75 * g;
        gL[i] = a > b ? a : b;
        gM[i] = g;
        gH[i] = 1.25 * g < 1.0 ? 1.25 * g : 1.0;
    }

    uint32_t total_bkts = h->n_delta_buckets + h->n_vega_buckets + h->n_curv_buckets;
    double *restrict rho_tri = pc->rho_tri;
    size_t cur = 0;
    for (uint32_t b = 0; b < total_bkts; b++) {
        pc->bkt_tri_off[b] = cur;
        uint32_t m = pi->d_buckets[b].rf_cnt;
        size_t roff = pi->d_buckets[b].rho_off;
        for (uint32_t ii = 0; ii < m; ii++) {
            size_t row = roff + (size_t)ii * m;
            for (uint32_t jj = ii + 1; jj < m; jj++) {
                rho_tri[cur++] = rL[row + jj];
                rho_tri[cur++] = rM[row + jj];
                rho_tri[cur++] = rH[row + jj];
            }
        }
    }
}

static void eval_dv4_rc_simd(
    const ParsedInput *restrict pi,
    const PrepackedCorr *restrict pc,
    BatchScratch *restrict sc,
    uint32_t r,
    int is_vega,
    uint32_t rem,
    const double *restrict lane_ptrs[4],
    uint8_t *restrict lane_recs[4],
    uint32_t *restrict lane_masks,
    uint32_t *restrict total_alt_hits,
    int *restrict batch_alt_any
) {
    const FrtbHeader *h = &pi->hdr;
    const RcDesc *rd = &pi->rc_descs[r];
    uint32_t boff = is_vega ? rd->v_boff : rd->d_boff;
    uint32_t nb = is_vega ? rd->v_bcnt : rd->d_bcnt;
    uint32_t roff = is_vega ? rd->v_roff : rd->d_roff;
    if (nb == 0) return;

    const BucketDesc *restrict buckets = (is_vega ? pi->v_buckets : pi->d_buckets) + boff;
    const double *restrict rw_base = (is_vega ? pi->vega_rw : pi->delta_rw) + roff;
    size_t gamma_off = is_vega ? (pi->gd_tot + pi->gamma_v_off[r]) : pi->gamma_d_off[r];
    uint32_t bkt_global_base = is_vega ? (h->n_delta_buckets + boff) : boff;
    size_t sens_off = is_vega ? ((size_t)h->total_delta_rf + roff) : (size_t)roff;

    double (*restrict ws4_rc)[4] = (is_vega ? sc->ws4_v : sc->ws4_d) + roff;
    double (*restrict sb4_rc)[4] = (is_vega ? sc->sb4_v : sc->sb4_d) + boff;
    double (*restrict kb4_rc)[3][4] = (is_vega ? sc->kb4_v : sc->kb4_d) + boff;

    const float64x2_t v2 = vdupq_n_f64(2.0);
    const float64x2_t v0z = vdupq_n_f64(0.0);

    /* Part 1: 4-portfolio transposed WS + fused 3-scenario intra-bucket quadratic */
    uint32_t rf_off = 0;
    for (uint32_t bi = 0; bi < nb; bi++) {
        uint32_t m = buckets[bi].rf_cnt;
        const double *restrict p0 = lane_ptrs[0] + sens_off + rf_off;
        const double *restrict p1 = lane_ptrs[1] + sens_off + rf_off;
        const double *restrict p2 = lane_ptrs[2] + sens_off + rf_off;
        const double *restrict p3 = lane_ptrs[3] + sens_off + rf_off;
        const double *restrict rwp = rw_base + rf_off;
        double (*restrict ws4)[4] = ws4_rc + rf_off;

        float64x2_t sb01 = v0z, sb23 = v0z;
        float64x2_t diag01 = v0z, diag23 = v0z;

        if (__builtin_expect(buckets[bi].bucket_flags & BUCKET_FLAG_OTHER, 0)) {
            float64x2_t abs01 = v0z, abs23 = v0z;
            for (uint32_t k = 0; k < m; k++) {
                float64x2_t rw = vdupq_n_f64(rwp[k]);
                float64x2_t a01 = vmulq_f64((float64x2_t){p0[k], p1[k]}, rw);
                float64x2_t a23 = vmulq_f64((float64x2_t){p2[k], p3[k]}, rw);
                vst1q_f64(ws4[k] + 0, a01);
                vst1q_f64(ws4[k] + 2, a23);
                sb01 = vaddq_f64(sb01, a01);
                sb23 = vaddq_f64(sb23, a23);
                abs01 = vaddq_f64(abs01, vabsq_f64(a01));
                abs23 = vaddq_f64(abs23, vabsq_f64(a23));
            }
            vst1q_f64(sb4_rc[bi] + 0, sb01);
            vst1q_f64(sb4_rc[bi] + 2, sb23);
            vst1q_f64(kb4_rc[bi][0] + 0, abs01); vst1q_f64(kb4_rc[bi][0] + 2, abs23);
            vst1q_f64(kb4_rc[bi][1] + 0, abs01); vst1q_f64(kb4_rc[bi][1] + 2, abs23);
            vst1q_f64(kb4_rc[bi][2] + 0, abs01); vst1q_f64(kb4_rc[bi][2] + 2, abs23);
            rf_off += m;
            continue;
        }

        uint32_t k = 0;
        for (; k + 2 <= m; k += 2) {
            float64x2_t rw = vld1q_f64(rwp + k);
            float64x2_t s0 = vld1q_f64(p0 + k);
            float64x2_t s1 = vld1q_f64(p1 + k);
            float64x2_t s2 = vld1q_f64(p2 + k);
            float64x2_t s3 = vld1q_f64(p3 + k);
            float64x2_t a01 = vmulq_laneq_f64(vzip1q_f64(s0, s1), rw, 0);
            float64x2_t a23 = vmulq_laneq_f64(vzip1q_f64(s2, s3), rw, 0);
            float64x2_t b01 = vmulq_laneq_f64(vzip2q_f64(s0, s1), rw, 1);
            float64x2_t b23 = vmulq_laneq_f64(vzip2q_f64(s2, s3), rw, 1);
            vst1q_f64(ws4[k] + 0, a01);
            vst1q_f64(ws4[k] + 2, a23);
            vst1q_f64(ws4[k + 1] + 0, b01);
            vst1q_f64(ws4[k + 1] + 2, b23);
            sb01 = vaddq_f64(vaddq_f64(sb01, a01), b01);
            sb23 = vaddq_f64(vaddq_f64(sb23, a23), b23);
            diag01 = vfmaq_f64(vfmaq_f64(diag01, a01, a01), b01, b01);
            diag23 = vfmaq_f64(vfmaq_f64(diag23, a23, a23), b23, b23);
        }
        for (; k < m; k++) {
            float64x2_t rw = vdupq_n_f64(rwp[k]);
            float64x2_t a01 = vmulq_f64((float64x2_t){p0[k], p1[k]}, rw);
            float64x2_t a23 = vmulq_f64((float64x2_t){p2[k], p3[k]}, rw);
            vst1q_f64(ws4[k] + 0, a01);
            vst1q_f64(ws4[k] + 2, a23);
            sb01 = vaddq_f64(sb01, a01);
            sb23 = vaddq_f64(sb23, a23);
            diag01 = vfmaq_f64(diag01, a01, a01);
            diag23 = vfmaq_f64(diag23, a23, a23);
        }
        vst1q_f64(sb4_rc[bi] + 0, sb01);
        vst1q_f64(sb4_rc[bi] + 2, sb23);

        if (m == 1U) {
            float64x2_t a01 = vabsq_f64(sb01), a23 = vabsq_f64(sb23);
            vst1q_f64(kb4_rc[bi][0] + 0, a01); vst1q_f64(kb4_rc[bi][0] + 2, a23);
            vst1q_f64(kb4_rc[bi][1] + 0, a01); vst1q_f64(kb4_rc[bi][1] + 2, a23);
            vst1q_f64(kb4_rc[bi][2] + 0, a01); vst1q_f64(kb4_rc[bi][2] + 2, a23);
        } else {
            /* 2-row i-blocked 12-accumulator upper-triangle kernel (matches ARM64) */
            const double *restrict tri = pc->rho_tri + pc->bkt_tri_off[bkt_global_base + bi];
            float64x2_t oL01 = v0z, oL23 = v0z, oM01 = v0z, oM23 = v0z, oH01 = v0z, oH23 = v0z;
            float64x2_t pL01 = v0z, pL23 = v0z, pM01 = v0z, pM23 = v0z, pH01 = v0z, pH23 = v0z;

            uint32_t i = 0;
            for (; i + 3 <= m; i += 2) {
                uint32_t rem_j = m - (i + 2);
                const double *restrict tri1 = tri + (size_t)(rem_j + 1) * 3;
                float64x2_t w0_01 = vld1q_f64(ws4[i] + 0);
                float64x2_t w0_23 = vld1q_f64(ws4[i] + 2);
                float64x2_t w1_01 = vld1q_f64(ws4[i + 1] + 0);
                float64x2_t w1_23 = vld1q_f64(ws4[i + 1] + 2);
                {
                    float64x2_t rLM = vld1q_f64(tri);
                    double rH = tri[2];
                    tri += 3;
                    float64x2_t pr01 = vmulq_f64(w0_01, w1_01);
                    float64x2_t pr23 = vmulq_f64(w0_23, w1_23);
                    oL01 = vfmaq_laneq_f64(oL01, pr01, rLM, 0); oL23 = vfmaq_laneq_f64(oL23, pr23, rLM, 0);
                    oM01 = vfmaq_laneq_f64(oM01, pr01, rLM, 1); oM23 = vfmaq_laneq_f64(oM23, pr23, rLM, 1);
                    oH01 = vfmaq_n_f64(oH01, pr01, rH);         oH23 = vfmaq_n_f64(oH23, pr23, rH);
                }
                for (uint32_t j = i + 2; j < m; j++) {
                    float64x2_t wj01 = vld1q_f64(ws4[j] + 0);
                    float64x2_t wj23 = vld1q_f64(ws4[j] + 2);
                    float64x2_t r0LM = vld1q_f64(tri);  double r0H = tri[2];  tri += 3;
                    float64x2_t r1LM = vld1q_f64(tri1); double r1H = tri1[2]; tri1 += 3;
                    float64x2_t pr0_01 = vmulq_f64(w0_01, wj01);
                    float64x2_t pr0_23 = vmulq_f64(w0_23, wj23);
                    float64x2_t pr1_01 = vmulq_f64(w1_01, wj01);
                    float64x2_t pr1_23 = vmulq_f64(w1_23, wj23);
                    oL01 = vfmaq_laneq_f64(oL01, pr0_01, r0LM, 0); oL23 = vfmaq_laneq_f64(oL23, pr0_23, r0LM, 0);
                    oM01 = vfmaq_laneq_f64(oM01, pr0_01, r0LM, 1); oM23 = vfmaq_laneq_f64(oM23, pr0_23, r0LM, 1);
                    oH01 = vfmaq_n_f64(oH01, pr0_01, r0H);         oH23 = vfmaq_n_f64(oH23, pr0_23, r0H);
                    pL01 = vfmaq_laneq_f64(pL01, pr1_01, r1LM, 0); pL23 = vfmaq_laneq_f64(pL23, pr1_23, r1LM, 0);
                    pM01 = vfmaq_laneq_f64(pM01, pr1_01, r1LM, 1); pM23 = vfmaq_laneq_f64(pM23, pr1_23, r1LM, 1);
                    pH01 = vfmaq_n_f64(pH01, pr1_01, r1H);         pH23 = vfmaq_n_f64(pH23, pr1_23, r1H);
                }
                tri = tri1;
            }
            if (i + 1 < m) {
                float64x2_t w0_01 = vld1q_f64(ws4[i] + 0);
                float64x2_t w0_23 = vld1q_f64(ws4[i] + 2);
                float64x2_t w1_01 = vld1q_f64(ws4[i + 1] + 0);
                float64x2_t w1_23 = vld1q_f64(ws4[i + 1] + 2);
                float64x2_t rLM = vld1q_f64(tri);
                double rH = tri[2];
                float64x2_t pr01 = vmulq_f64(w0_01, w1_01);
                float64x2_t pr23 = vmulq_f64(w0_23, w1_23);
                oL01 = vfmaq_laneq_f64(oL01, pr01, rLM, 0); oL23 = vfmaq_laneq_f64(oL23, pr23, rLM, 0);
                oM01 = vfmaq_laneq_f64(oM01, pr01, rLM, 1); oM23 = vfmaq_laneq_f64(oM23, pr23, rLM, 1);
                oH01 = vfmaq_n_f64(oH01, pr01, rH);         oH23 = vfmaq_n_f64(oH23, pr23, rH);
            }
            oL01 = vaddq_f64(oL01, pL01); oL23 = vaddq_f64(oL23, pL23);
            oM01 = vaddq_f64(oM01, pM01); oM23 = vaddq_f64(oM23, pM23);
            oH01 = vaddq_f64(oH01, pH01); oH23 = vaddq_f64(oH23, pH23);
            vst1q_f64(kb4_rc[bi][0] + 0, safe_sqrt_pos_2d(vfmaq_f64(diag01, oL01, v2), v0z));
            vst1q_f64(kb4_rc[bi][0] + 2, safe_sqrt_pos_2d(vfmaq_f64(diag23, oL23, v2), v0z));
            vst1q_f64(kb4_rc[bi][1] + 0, safe_sqrt_pos_2d(vfmaq_f64(diag01, oM01, v2), v0z));
            vst1q_f64(kb4_rc[bi][1] + 2, safe_sqrt_pos_2d(vfmaq_f64(diag23, oM23, v2), v0z));
            vst1q_f64(kb4_rc[bi][2] + 0, safe_sqrt_pos_2d(vfmaq_f64(diag01, oH01, v2), v0z));
            vst1q_f64(kb4_rc[bi][2] + 2, safe_sqrt_pos_2d(vfmaq_f64(diag23, oH23, v2), v0z));
        }
        rf_off += m;
    }

    /* Part 2: Fused 4-portfolio x 3-scenario NEON inter-bucket aggregation */
    uint8_t (*alt_tbl)[FRTB_MAX_RC] = is_vega ? sc->v_alt : sc->d_alt;
    for (uint32_t ln = 0; ln < 4; ln++) alt_tbl[ln][r] = 0;

    float64x2_t dL01 = v0z, dL23 = v0z;
    float64x2_t dM01 = v0z, dM23 = v0z;
    float64x2_t dH01 = v0z, dH23 = v0z;
    float64x2_t cL01 = v0z, cL23 = v0z;
    float64x2_t cM01 = v0z, cM23 = v0z;
    float64x2_t cH01 = v0z, cH23 = v0z;

    const double *restrict gL = pc->gamma_scen + gamma_off;
    const double *restrict gM = gL + pc->gamma_tot;
    const double *restrict gH = gM + pc->gamma_tot;

    for (uint32_t b = 0; b < nb; b++) {
        float64x2_t k0 = vld1q_f64(kb4_rc[b][0] + 0), k1 = vld1q_f64(kb4_rc[b][0] + 2);
        dL01 = vfmaq_f64(dL01, k0, k0); dL23 = vfmaq_f64(dL23, k1, k1);
        k0 = vld1q_f64(kb4_rc[b][1] + 0); k1 = vld1q_f64(kb4_rc[b][1] + 2);
        dM01 = vfmaq_f64(dM01, k0, k0); dM23 = vfmaq_f64(dM23, k1, k1);
        k0 = vld1q_f64(kb4_rc[b][2] + 0); k1 = vld1q_f64(kb4_rc[b][2] + 2);
        dH01 = vfmaq_f64(dH01, k0, k0); dH23 = vfmaq_f64(dH23, k1, k1);

        if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) continue;
        float64x2_t sb01 = vld1q_f64(sb4_rc[b] + 0);
        float64x2_t sb23 = vld1q_f64(sb4_rc[b] + 2);
        size_t brow = (size_t)b * nb;
        for (uint32_t c = b + 1; c < nb; c++) {
            if (buckets[c].bucket_flags & BUCKET_FLAG_OTHER) continue;
            float64x2_t sc01 = vld1q_f64(sb4_rc[c] + 0);
            float64x2_t sc23 = vld1q_f64(sb4_rc[c] + 2);
            float64x2_t p01 = vmulq_f64(sb01, sc01);
            float64x2_t p23 = vmulq_f64(sb23, sc23);
            size_t idx = brow + c;
            cL01 = vfmaq_n_f64(cL01, p01, gL[idx]);
            cL23 = vfmaq_n_f64(cL23, p23, gL[idx]);
            cM01 = vfmaq_n_f64(cM01, p01, gM[idx]);
            cM23 = vfmaq_n_f64(cM23, p23, gM[idx]);
            cH01 = vfmaq_n_f64(cH01, p01, gH[idx]);
            cH23 = vfmaq_n_f64(cH23, p23, gH[idx]);
        }
    }

    float64x2_t qL01 = vfmaq_f64(dL01, cL01, v2);
    float64x2_t qL23 = vfmaq_f64(dL23, cL23, v2);
    float64x2_t qM01 = vfmaq_f64(dM01, cM01, v2);
    float64x2_t qM23 = vfmaq_f64(dM23, cM23, v2);
    float64x2_t qH01 = vfmaq_f64(dH01, cH01, v2);
    float64x2_t qH23 = vfmaq_f64(dH23, cH23, v2);

    uint64x2_t any_neg = vorrq_u64(
        vorrq_u64(vcltzq_f64(qL01), vcltzq_f64(qL23)),
        vorrq_u64(
            vorrq_u64(vcltzq_f64(qM01), vcltzq_f64(qM23)),
            vorrq_u64(vcltzq_f64(qH01), vcltzq_f64(qH23))
        )
    );
    uint64_t neg_bits = vgetq_lane_u64(any_neg, 0) | vgetq_lane_u64(any_neg, 1);

    size_t rec_field_off = 64ULL + (is_vega ? (size_t)h->n_rc * 24ULL : 0ULL) + (size_t)r * 24ULL;

    if (__builtin_expect(neg_bits == 0, 1)) {
        double caps[3][4] __attribute__((aligned(32)));
        vst1q_f64(caps[0] + 0, safe_sqrt_pos_2d(qL01, v0z));
        vst1q_f64(caps[0] + 2, safe_sqrt_pos_2d(qL23, v0z));
        vst1q_f64(caps[1] + 0, safe_sqrt_pos_2d(qM01, v0z));
        vst1q_f64(caps[1] + 2, safe_sqrt_pos_2d(qM23, v0z));
        vst1q_f64(caps[2] + 0, safe_sqrt_pos_2d(qH01, v0z));
        vst1q_f64(caps[2] + 2, safe_sqrt_pos_2d(qH23, v0z));
        for (uint32_t ln = 0; ln < rem; ln++) {
            double *dst = (double *)(lane_recs[ln] + rec_field_off);
            dst[0] = caps[0][ln];
            dst[1] = caps[1][ln];
            dst[2] = caps[2][ln];
        }
        return;
    }

    /* Cold MAR21.4(5)(b) path */
    double q_all[3][4] __attribute__((aligned(32)));
    double d_all[3][4] __attribute__((aligned(32)));
    vst1q_f64(q_all[0] + 0, qL01); vst1q_f64(q_all[0] + 2, qL23);
    vst1q_f64(q_all[1] + 0, qM01); vst1q_f64(q_all[1] + 2, qM23);
    vst1q_f64(q_all[2] + 0, qH01); vst1q_f64(q_all[2] + 2, qH23);
    vst1q_f64(d_all[0] + 0, dL01); vst1q_f64(d_all[0] + 2, dL23);
    vst1q_f64(d_all[1] + 0, dM01); vst1q_f64(d_all[1] + 2, dM23);
    vst1q_f64(d_all[2] + 0, dH01); vst1q_f64(d_all[2] + 2, dH23);

    double (*seff_tbl)[FRTB_MAX_RC][3][FRTB_MAX_BUCKETS_PER_RC] =
        is_vega ? sc->v_seff_alt : sc->d_seff_alt;

    for (uint32_t ln = 0; ln < rem; ln++) {
        uint32_t alt_bits = 0;
        double *dst = (double *)(lane_recs[ln] + rec_field_off);
        for (int s = 0; s < 3; s++) {
            double q = q_all[s][ln];
            if (is_finite_f64(q) && q < 0.0) {
                alt_bits |= (1U << s);
                *batch_alt_any = 1;
                double *seff = seff_tbl[ln][r][s];
                for (uint32_t b = 0; b < nb; b++) {
                    double sb = sb4_rc[b][ln];
                    double kb = kb4_rc[b][s][ln];
                    if (sb > kb) sb = kb;
                    if (sb < -kb) sb = -kb;
                    seff[b] = sb;
                }
                const double *gs = pc->gamma_scen + (size_t)s * pc->gamma_tot + gamma_off;
                double cross_alt = 0.0;
                for (uint32_t b = 0; b < nb; b++) {
                    if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) continue;
                    for (uint32_t c = b + 1; c < nb; c++) {
                        if (buckets[c].bucket_flags & BUCKET_FLAG_OTHER) continue;
                        cross_alt += gs[(size_t)b * nb + c] * seff[b] * seff[c];
                    }
                }
                q = d_all[s][ln] + 2.0 * cross_alt;
            }
            dst[s] = safe_sqrt_pos(q);
        }
        if (alt_bits) {
            alt_tbl[ln][r] = (uint8_t)alt_bits;
            *total_alt_hits += (uint32_t)__builtin_popcount(alt_bits);
            if (r < 5U) {
                lane_masks[ln] |= (alt_bits << (r * 6U + (is_vega ? 3U : 0U)));
            }
        }
    }
}

static void eval_curv4_rc_simd(
    const ParsedInput *restrict pi,
    const PrepackedCorr *restrict pc,
    BatchScratch *restrict sc,
    uint32_t r,
    uint32_t rem,
    const double *restrict lane_ptrs[4],
    uint8_t *restrict lane_recs[4]
) {
    const FrtbHeader *h = &pi->hdr;
    const RcDesc *rd = &pi->rc_descs[r];
    uint32_t nb = rd->c_bcnt;
    if (nb == 0) return;

    const BucketDesc *restrict buckets = pi->c_buckets + rd->c_boff;
    const double *restrict rw_up = pi->curv_rw + rd->c_roff;
    const double *restrict rw_dn = pi->curv_rw_dn + rd->c_roff;
    size_t gamma_off = pi->gd_tot + pi->gv_tot + pi->gamma_c_off[r];
    uint32_t bkt_global_base = h->n_delta_buckets + h->n_vega_buckets + rd->c_boff;
    size_t c_base = (size_t)h->total_delta_rf + h->total_vega_rf + rd->c_roff;
    size_t c_stride = h->total_curv_rf;

    const float64x2_t v0z = vdupq_n_f64(0.0);
    const float64x2_t v2 = vdupq_n_f64(2.0);

    uint32_t rf_off = 0;
    for (uint32_t bi = 0; bi < nb; bi++) {
        uint32_t m = buckets[bi].rf_cnt;
        float64x2_t su01 = v0z, su23 = v0z;
        float64x2_t sd01 = v0z, sd23 = v0z;
        float64x2_t du01 = v0z, du23 = v0z;
        float64x2_t dd01 = v0z, dd23 = v0z;
        float64x2_t pu01 = v0z, pu23 = v0z;
        float64x2_t pd01 = v0z, pd23 = v0z;

        for (uint32_t k = 0; k < m; k++) {
            size_t off = c_base + rf_off + k;
            float64x2_t rwu = vdupq_n_f64(rw_up[rf_off + k]);
            float64x2_t rwd = vdupq_n_f64(rw_dn[rf_off + k]);

            float64x2_t v0_01 = {lane_ptrs[0][off], lane_ptrs[1][off]};
            float64x2_t v0_23 = {lane_ptrs[2][off], lane_ptrs[3][off]};
            float64x2_t vu_01 = {lane_ptrs[0][off + c_stride], lane_ptrs[1][off + c_stride]};
            float64x2_t vu_23 = {lane_ptrs[2][off + c_stride], lane_ptrs[3][off + c_stride]};
            float64x2_t vd_01 = {lane_ptrs[0][off + 2 * c_stride], lane_ptrs[1][off + 2 * c_stride]};
            float64x2_t vd_23 = {lane_ptrs[2][off + 2 * c_stride], lane_ptrs[3][off + 2 * c_stride]};
            float64x2_t s_01 = {lane_ptrs[0][off + 3 * c_stride], lane_ptrs[1][off + 3 * c_stride]};
            float64x2_t s_23 = {lane_ptrs[2][off + 3 * c_stride], lane_ptrs[3][off + 3 * c_stride]};

            float64x2_t u01 = vnegq_f64(vsubq_f64(vsubq_f64(vu_01, v0_01), vmulq_f64(rwu, s_01)));
            float64x2_t u23 = vnegq_f64(vsubq_f64(vsubq_f64(vu_23, v0_23), vmulq_f64(rwu, s_23)));
            float64x2_t d01 = vnegq_f64(vaddq_f64(vsubq_f64(vd_01, v0_01), vmulq_f64(rwd, s_01)));
            float64x2_t d23 = vnegq_f64(vaddq_f64(vsubq_f64(vd_23, v0_23), vmulq_f64(rwd, s_23)));

            vst1q_f64(sc->cu4[k] + 0, u01); vst1q_f64(sc->cu4[k] + 2, u23);
            vst1q_f64(sc->cd4[k] + 0, d01); vst1q_f64(sc->cd4[k] + 2, d23);
            su01 = vaddq_f64(su01, u01); su23 = vaddq_f64(su23, u23);
            sd01 = vaddq_f64(sd01, d01); sd23 = vaddq_f64(sd23, d23);

            float64x2_t mu01 = vmaxq_f64(u01, v0z), mu23 = vmaxq_f64(u23, v0z);
            float64x2_t md01 = vmaxq_f64(d01, v0z), md23 = vmaxq_f64(d23, v0z);
            du01 = vfmaq_f64(du01, mu01, mu01); du23 = vfmaq_f64(du23, mu23, mu23);
            dd01 = vfmaq_f64(dd01, md01, md01); dd23 = vfmaq_f64(dd23, md23, md23);
            pu01 = vaddq_f64(pu01, mu01); pu23 = vaddq_f64(pu23, mu23);
            pd01 = vaddq_f64(pd01, md01); pd23 = vaddq_f64(pd23, md23);
        }

        float64x2_t nan_sum01 = vaddq_f64(vsubq_f64(su01, su01), vsubq_f64(sd01, sd01));
        float64x2_t nan_sum23 = vaddq_f64(vsubq_f64(su23, su23), vsubq_f64(sd23, sd23));
        uint64x2_t sgt01 = vcgtq_f64(su01, sd01);
        uint64x2_t sgt23 = vcgtq_f64(su23, sd23);

        if ((buckets[bi].bucket_flags & BUCKET_FLAG_OTHER) || m == 1U) {
            double ksel[4] __attribute__((aligned(32)));
            double ssel[4] __attribute__((aligned(32)));
            branchless_curv_select_2d(pu01, pd01, su01, sd01, nan_sum01, sgt01, ksel + 0, ssel + 0);
            branchless_curv_select_2d(pu23, pd23, su23, sd23, nan_sum23, sgt23, ksel + 2, ssel + 2);
            float64x2_t k01 = vld1q_f64(ksel + 0), k23 = vld1q_f64(ksel + 2);
            float64x2_t s01 = vld1q_f64(ssel + 0), s23 = vld1q_f64(ssel + 2);
            for (int s = 0; s < 3; s++) {
                vst1q_f64(sc->ckb4[s][bi] + 0, k01); vst1q_f64(sc->ckb4[s][bi] + 2, k23);
                vst1q_f64(sc->csb4[s][bi] + 0, s01); vst1q_f64(sc->csb4[s][bi] + 2, s23);
            }
        } else {
            const double *restrict tri = pc->rho_tri + pc->bkt_tri_off[bkt_global_base + bi];
            float64x2_t ouL01 = v0z, ouL23 = v0z, ouM01 = v0z, ouM23 = v0z, ouH01 = v0z, ouH23 = v0z;
            float64x2_t odL01 = v0z, odL23 = v0z, odM01 = v0z, odM23 = v0z, odH01 = v0z, odH23 = v0z;
            for (uint32_t i = 0; i + 1 < m; i++) {
                float64x2_t ui01 = vld1q_f64(sc->cu4[i] + 0), ui23 = vld1q_f64(sc->cu4[i] + 2);
                float64x2_t di01 = vld1q_f64(sc->cd4[i] + 0), di23 = vld1q_f64(sc->cd4[i] + 2);
                uint64x2_t mui01 = vcltzq_f64(ui01), mui23 = vcltzq_f64(ui23);
                uint64x2_t mdi01 = vcltzq_f64(di01), mdi23 = vcltzq_f64(di23);
                for (uint32_t j = i + 1; j < m; j++) {
                    float64x2_t rLM = vld1q_f64(tri);
                    double rH = tri[2];
                    tri += 3;

                    float64x2_t uj01 = vld1q_f64(sc->cu4[j] + 0), uj23 = vld1q_f64(sc->cu4[j] + 2);
                    uint64x2_t bnu01 = vandq_u64(mui01, vcltzq_f64(uj01));
                    uint64x2_t bnu23 = vandq_u64(mui23, vcltzq_f64(uj23));
                    float64x2_t pu_01 = vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(vmulq_f64(ui01, uj01)), bnu01));
                    float64x2_t pu_23 = vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(vmulq_f64(ui23, uj23)), bnu23));
                    ouL01 = vfmaq_laneq_f64(ouL01, pu_01, rLM, 0); ouL23 = vfmaq_laneq_f64(ouL23, pu_23, rLM, 0);
                    ouM01 = vfmaq_laneq_f64(ouM01, pu_01, rLM, 1); ouM23 = vfmaq_laneq_f64(ouM23, pu_23, rLM, 1);
                    ouH01 = vfmaq_n_f64(ouH01, pu_01, rH);         ouH23 = vfmaq_n_f64(ouH23, pu_23, rH);

                    float64x2_t dj01 = vld1q_f64(sc->cd4[j] + 0), dj23 = vld1q_f64(sc->cd4[j] + 2);
                    uint64x2_t bnd01 = vandq_u64(mdi01, vcltzq_f64(dj01));
                    uint64x2_t bnd23 = vandq_u64(mdi23, vcltzq_f64(dj23));
                    float64x2_t pd_01 = vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(vmulq_f64(di01, dj01)), bnd01));
                    float64x2_t pd_23 = vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(vmulq_f64(di23, dj23)), bnd23));
                    odL01 = vfmaq_laneq_f64(odL01, pd_01, rLM, 0); odL23 = vfmaq_laneq_f64(odL23, pd_23, rLM, 0);
                    odM01 = vfmaq_laneq_f64(odM01, pd_01, rLM, 1); odM23 = vfmaq_laneq_f64(odM23, pd_23, rLM, 1);
                    odH01 = vfmaq_n_f64(odH01, pd_01, rH);         odH23 = vfmaq_n_f64(odH23, pd_23, rH);
                }
            }
            branchless_curv_select_2d(
                safe_sqrt_pos_2d(vfmaq_f64(du01, ouL01, v2), v0z),
                safe_sqrt_pos_2d(vfmaq_f64(dd01, odL01, v2), v0z),
                su01, sd01, nan_sum01, sgt01, sc->ckb4[0][bi] + 0, sc->csb4[0][bi] + 0
            );
            branchless_curv_select_2d(
                safe_sqrt_pos_2d(vfmaq_f64(du23, ouL23, v2), v0z),
                safe_sqrt_pos_2d(vfmaq_f64(dd23, odL23, v2), v0z),
                su23, sd23, nan_sum23, sgt23, sc->ckb4[0][bi] + 2, sc->csb4[0][bi] + 2
            );
            branchless_curv_select_2d(
                safe_sqrt_pos_2d(vfmaq_f64(du01, ouM01, v2), v0z),
                safe_sqrt_pos_2d(vfmaq_f64(dd01, odM01, v2), v0z),
                su01, sd01, nan_sum01, sgt01, sc->ckb4[1][bi] + 0, sc->csb4[1][bi] + 0
            );
            branchless_curv_select_2d(
                safe_sqrt_pos_2d(vfmaq_f64(du23, ouM23, v2), v0z),
                safe_sqrt_pos_2d(vfmaq_f64(dd23, odM23, v2), v0z),
                su23, sd23, nan_sum23, sgt23, sc->ckb4[1][bi] + 2, sc->csb4[1][bi] + 2
            );
            branchless_curv_select_2d(
                safe_sqrt_pos_2d(vfmaq_f64(du01, ouH01, v2), v0z),
                safe_sqrt_pos_2d(vfmaq_f64(dd01, odH01, v2), v0z),
                su01, sd01, nan_sum01, sgt01, sc->ckb4[2][bi] + 0, sc->csb4[2][bi] + 0
            );
            branchless_curv_select_2d(
                safe_sqrt_pos_2d(vfmaq_f64(du23, ouH23, v2), v0z),
                safe_sqrt_pos_2d(vfmaq_f64(dd23, odH23, v2), v0z),
                su23, sd23, nan_sum23, sgt23, sc->ckb4[2][bi] + 2, sc->csb4[2][bi] + 2
            );
        }
        rf_off += m;
    }

    /* Part 2: 4-portfolio-parallel NEON curvature inter-bucket */
    double caps[3][4] __attribute__((aligned(32)));
    for (int s = 0; s < 3; s++) {
        const double *restrict gs = pc->gamma_scen + (size_t)s * pc->gamma_tot + gamma_off;
        float64x2_t diag01 = v0z, diag23 = v0z;
        float64x2_t cross01 = v0z, cross23 = v0z;
        for (uint32_t b = 0; b < nb; b++) {
            float64x2_t k01 = vld1q_f64(sc->ckb4[s][b] + 0);
            float64x2_t k23 = vld1q_f64(sc->ckb4[s][b] + 2);
            diag01 = vfmaq_f64(diag01, k01, k01);
            diag23 = vfmaq_f64(diag23, k23, k23);
            if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) continue;
            float64x2_t sb01 = vld1q_f64(sc->csb4[s][b] + 0);
            float64x2_t sb23 = vld1q_f64(sc->csb4[s][b] + 2);
            uint64x2_t mb01 = vcltzq_f64(sb01), mb23 = vcltzq_f64(sb23);
            size_t brow = (size_t)b * nb;
            for (uint32_t c = b + 1; c < nb; c++) {
                if (buckets[c].bucket_flags & BUCKET_FLAG_OTHER) continue;
                float64x2_t sc01 = vld1q_f64(sc->csb4[s][c] + 0);
                float64x2_t sc23 = vld1q_f64(sc->csb4[s][c] + 2);
                uint64x2_t bn01 = vandq_u64(mb01, vcltzq_f64(sc01));
                uint64x2_t bn23 = vandq_u64(mb23, vcltzq_f64(sc23));
                float64x2_t p01 = vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(vmulq_f64(sb01, sc01)), bn01));
                float64x2_t p23 = vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(vmulq_f64(sb23, sc23)), bn23));
                double gval = gs[brow + c];
                cross01 = vfmaq_n_f64(cross01, p01, gval);
                cross23 = vfmaq_n_f64(cross23, p23, gval);
            }
        }
        vst1q_f64(caps[s] + 0, safe_sqrt_pos_2d(vfmaq_f64(diag01, cross01, v2), v0z));
        vst1q_f64(caps[s] + 2, safe_sqrt_pos_2d(vfmaq_f64(diag23, cross23, v2), v0z));
    }

    size_t curv_field_off = 64ULL + 2ULL * (size_t)h->n_rc * 24ULL + (size_t)r * 24ULL;
    for (uint32_t ln = 0; ln < rem; ln++) {
        double *dst = (double *)(lane_recs[ln] + curv_field_off);
        dst[0] = caps[0][ln];
        dst[1] = caps[1][ln];
        dst[2] = caps[2][ln];
    }
}

/* Homogeneous 4-portfolio NEON Euler fast path (4-row unrolled, matches fn_euler4_rc in ARM64). */
static void eval_euler4_rc_simd(
    const ParsedInput *restrict pi,
    const PrepackedCorr *restrict pc,
    BatchScratch *restrict sc,
    uint32_t r,
    int is_vega,
    int best_s,
    int has_p0,
    uint8_t *restrict lane_recs[4],
    double *restrict euler_p0,
    double *restrict euler_mean
) {
    const FrtbHeader *h = &pi->hdr;
    const RcDesc *rd = &pi->rc_descs[r];
    uint32_t boff = is_vega ? rd->v_boff : rd->d_boff;
    uint32_t nb = is_vega ? rd->v_bcnt : rd->d_bcnt;
    uint32_t roff = is_vega ? rd->v_roff : rd->d_roff;
    if (nb == 0) return;

    const BucketDesc *restrict buckets = (is_vega ? pi->v_buckets : pi->d_buckets) + boff;
    const double *restrict rw_base = (is_vega ? pi->vega_rw : pi->delta_rw) + roff;
    size_t gamma_off = is_vega ? (pi->gd_tot + pi->gamma_v_off[r]) : pi->gamma_d_off[r];
    const double *restrict gs = pc->gamma_scen + (size_t)best_s * pc->gamma_tot + gamma_off;
    const double *restrict rs = pc->rho_scen + (size_t)best_s * pc->rho_tot;

    const double (*restrict ws4_rc)[4] = (is_vega ? sc->ws4_v : sc->ws4_d) + roff;
    const double (*restrict sb4_rc)[4] = (is_vega ? sc->sb4_v : sc->sb4_d) + boff;
    const double (*restrict kb4_rc)[3][4] = (is_vega ? sc->kb4_v : sc->kb4_d) + boff;
    double *restrict mean_dst = euler_mean + roff;
    double *restrict p0_dst = euler_p0 + roff;

    size_t cap_off = 64ULL + (is_vega ? (size_t)h->n_rc * 24ULL : 0ULL) + (size_t)r * 24ULL + (size_t)best_s * 8ULL;
    float64x2_t cap01 = {*(const double *)(lane_recs[0] + cap_off), *(const double *)(lane_recs[1] + cap_off)};
    float64x2_t cap23 = {*(const double *)(lane_recs[2] + cap_off), *(const double *)(lane_recs[3] + cap_off)};
    float64x2_t v1 = vdupq_n_f64(1.0);
    float64x2_t v0z = vdupq_n_f64(0.0);
    uint64x2_t m01 = vcgtzq_f64(cap01);
    uint64x2_t m23 = vcgtzq_f64(cap23);
    float64x2_t inv01 = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(vdivq_f64(v1, vbslq_f64(m01, cap01, v1))), m01));
    float64x2_t inv23 = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(vdivq_f64(v1, vbslq_f64(m23, cap23, v1))), m23));

    for (uint32_t b = 0; b < nb; b++) {
        float64x2_t acc01 = v0z, acc23 = v0z;
        if (!(buckets[b].bucket_flags & BUCKET_FLAG_OTHER)) {
            size_t brow = (size_t)b * nb;
            for (uint32_t c = 0; c < nb; c++) {
                if (c == b || (buckets[c].bucket_flags & BUCKET_FLAG_OTHER)) continue;
                double g = gs[brow + c];
                acc01 = vfmaq_n_f64(acc01, vld1q_f64(sb4_rc[c] + 0), g);
                acc23 = vfmaq_n_f64(acc23, vld1q_f64(sb4_rc[c] + 2), g);
            }
        }
        vst1q_f64(sc->gb4[b] + 0, acc01);
        vst1q_f64(sc->gb4[b] + 2, acc23);
    }

    uint32_t rf_off = 0;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t m = buckets[b].rf_cnt;
        const double (*restrict ws4)[4] = ws4_rc + rf_off;
        if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) {
            float64x2_t kp01 = vmulq_f64(vld1q_f64(kb4_rc[b][best_s] + 0), inv01);
            float64x2_t kp23 = vmulq_f64(vld1q_f64(kb4_rc[b][best_s] + 2), inv23);
            float64x2_t km01 = vnegq_f64(kp01), km23 = vnegq_f64(kp23);
            for (uint32_t k = 0; k < m; k++) {
                float64x2_t w01 = vld1q_f64(ws4[k] + 0);
                float64x2_t w23 = vld1q_f64(ws4[k] + 2);
                float64x2_t g01 = vbslq_f64(vcltzq_f64(w01), km01, vbslq_f64(vcgtzq_f64(w01), kp01, v0z));
                float64x2_t g23 = vbslq_f64(vcltzq_f64(w23), km23, vbslq_f64(vcgtzq_f64(w23), kp23, v0z));
                double rw = rw_base[rf_off + k];
                g01 = vmulq_n_f64(g01, rw);
                g23 = vmulq_n_f64(g23, rw);
                if (has_p0) p0_dst[rf_off + k] = vgetq_lane_f64(g01, 0);
                mean_dst[rf_off + k] += vaddvq_f64(vaddq_f64(g01, g23));
            }
        } else {
            float64x2_t gb01 = vld1q_f64(sc->gb4[b] + 0);
            float64x2_t gb23 = vld1q_f64(sc->gb4[b] + 2);
            /* Exact floored-bucket mask: zero out R*WS for any lane where kb[b] <= 0! */
            uint64x2_t mk01 = vcgtzq_f64(vld1q_f64(kb4_rc[b][best_s] + 0));
            uint64x2_t mk23 = vcgtzq_f64(vld1q_f64(kb4_rc[b][best_s] + 2));
            if (m == 1U) {
                float64x2_t a01 = vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(vld1q_f64(ws4[0] + 0)), mk01)), gb01);
                float64x2_t a23 = vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(vld1q_f64(ws4[0] + 2)), mk23)), gb23);
                double rw = rw_base[rf_off];
                a01 = vmulq_n_f64(vmulq_f64(a01, inv01), rw);
                a23 = vmulq_n_f64(vmulq_f64(a23, inv23), rw);
                if (has_p0) p0_dst[rf_off] = vgetq_lane_f64(a01, 0);
                mean_dst[rf_off] += vaddvq_f64(vaddq_f64(a01, a23));
                rf_off += 1;
                continue;
            }
            const double *restrict rho = rs + buckets[b].rho_off;
            uint32_t k = 0;
            for (; k + 4 <= m; k += 4) {
                const double *restrict r0 = rho + (size_t)k * m;
                const double *restrict r1 = r0 + m;
                const double *restrict r2 = r1 + m;
                const double *restrict r3 = r2 + m;
                float64x2_t a0_01 = v0z, a0_23 = v0z, a1_01 = v0z, a1_23 = v0z;
                float64x2_t a2_01 = v0z, a2_23 = v0z, a3_01 = v0z, a3_23 = v0z;
                uint32_t l = 0;
                for (; l + 2 <= m; l += 2) {
                    float64x2_t wl0_01 = vld1q_f64(ws4[l] + 0);
                    float64x2_t wl0_23 = vld1q_f64(ws4[l] + 2);
                    float64x2_t wl1_01 = vld1q_f64(ws4[l + 1] + 0);
                    float64x2_t wl1_23 = vld1q_f64(ws4[l + 1] + 2);
                    float64x2_t q0 = vld1q_f64(r0 + l), q1 = vld1q_f64(r1 + l);
                    float64x2_t q2 = vld1q_f64(r2 + l), q3 = vld1q_f64(r3 + l);
                    a0_01 = vfmaq_laneq_f64(a0_01, wl0_01, q0, 0); a0_23 = vfmaq_laneq_f64(a0_23, wl0_23, q0, 0);
                    a1_01 = vfmaq_laneq_f64(a1_01, wl0_01, q1, 0); a1_23 = vfmaq_laneq_f64(a1_23, wl0_23, q1, 0);
                    a2_01 = vfmaq_laneq_f64(a2_01, wl0_01, q2, 0); a2_23 = vfmaq_laneq_f64(a2_23, wl0_23, q2, 0);
                    a3_01 = vfmaq_laneq_f64(a3_01, wl0_01, q3, 0); a3_23 = vfmaq_laneq_f64(a3_23, wl0_23, q3, 0);
                    a0_01 = vfmaq_laneq_f64(a0_01, wl1_01, q0, 1); a0_23 = vfmaq_laneq_f64(a0_23, wl1_23, q0, 1);
                    a1_01 = vfmaq_laneq_f64(a1_01, wl1_01, q1, 1); a1_23 = vfmaq_laneq_f64(a1_23, wl1_23, q1, 1);
                    a2_01 = vfmaq_laneq_f64(a2_01, wl1_01, q2, 1); a2_23 = vfmaq_laneq_f64(a2_23, wl1_23, q2, 1);
                    a3_01 = vfmaq_laneq_f64(a3_01, wl1_01, q3, 1); a3_23 = vfmaq_laneq_f64(a3_23, wl1_23, q3, 1);
                }
                if (l < m) {
                    float64x2_t wl01 = vld1q_f64(ws4[l] + 0), wl23 = vld1q_f64(ws4[l] + 2);
                    a0_01 = vfmaq_n_f64(a0_01, wl01, r0[l]); a0_23 = vfmaq_n_f64(a0_23, wl23, r0[l]);
                    a1_01 = vfmaq_n_f64(a1_01, wl01, r1[l]); a1_23 = vfmaq_n_f64(a1_23, wl23, r1[l]);
                    a2_01 = vfmaq_n_f64(a2_01, wl01, r2[l]); a2_23 = vfmaq_n_f64(a2_23, wl23, r2[l]);
                    a3_01 = vfmaq_n_f64(a3_01, wl01, r3[l]); a3_23 = vfmaq_n_f64(a3_23, wl23, r3[l]);
                }
                float64x2_t rw01 = vld1q_f64(rw_base + rf_off + k);
                float64x2_t rw23 = vld1q_f64(rw_base + rf_off + k + 2);
                a0_01 = vmulq_laneq_f64(vmulq_f64(vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a0_01), mk01)), gb01), inv01), rw01, 0);
                a0_23 = vmulq_laneq_f64(vmulq_f64(vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a0_23), mk23)), gb23), inv23), rw01, 0);
                a1_01 = vmulq_laneq_f64(vmulq_f64(vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a1_01), mk01)), gb01), inv01), rw01, 1);
                a1_23 = vmulq_laneq_f64(vmulq_f64(vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a1_23), mk23)), gb23), inv23), rw01, 1);
                a2_01 = vmulq_laneq_f64(vmulq_f64(vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a2_01), mk01)), gb01), inv01), rw23, 0);
                a2_23 = vmulq_laneq_f64(vmulq_f64(vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a2_23), mk23)), gb23), inv23), rw23, 0);
                a3_01 = vmulq_laneq_f64(vmulq_f64(vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a3_01), mk01)), gb01), inv01), rw23, 1);
                a3_23 = vmulq_laneq_f64(vmulq_f64(vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a3_23), mk23)), gb23), inv23), rw23, 1);
                if (has_p0) {
                    p0_dst[rf_off + k] = vgetq_lane_f64(a0_01, 0);
                    p0_dst[rf_off + k + 1] = vgetq_lane_f64(a1_01, 0);
                    p0_dst[rf_off + k + 2] = vgetq_lane_f64(a2_01, 0);
                    p0_dst[rf_off + k + 3] = vgetq_lane_f64(a3_01, 0);
                }
                mean_dst[rf_off + k]     += vaddvq_f64(vaddq_f64(a0_01, a0_23));
                mean_dst[rf_off + k + 1] += vaddvq_f64(vaddq_f64(a1_01, a1_23));
                mean_dst[rf_off + k + 2] += vaddvq_f64(vaddq_f64(a2_01, a2_23));
                mean_dst[rf_off + k + 3] += vaddvq_f64(vaddq_f64(a3_01, a3_23));
            }
            for (; k + 2 <= m; k += 2) {
                const double *restrict row0 = rho + (size_t)k * m;
                const double *restrict row1 = row0 + m;
                float64x2_t a0_01 = v0z, a0_23 = v0z;
                float64x2_t a1_01 = v0z, a1_23 = v0z;
                uint32_t l = 0;
                for (; l + 2 <= m; l += 2) {
                    float64x2_t wl0_01 = vld1q_f64(ws4[l] + 0);
                    float64x2_t wl0_23 = vld1q_f64(ws4[l] + 2);
                    float64x2_t wl1_01 = vld1q_f64(ws4[l + 1] + 0);
                    float64x2_t wl1_23 = vld1q_f64(ws4[l + 1] + 2);
                    float64x2_t r0 = vld1q_f64(row0 + l);
                    float64x2_t r1 = vld1q_f64(row1 + l);
                    a0_01 = vfmaq_laneq_f64(a0_01, wl0_01, r0, 0);
                    a0_23 = vfmaq_laneq_f64(a0_23, wl0_23, r0, 0);
                    a0_01 = vfmaq_laneq_f64(a0_01, wl1_01, r0, 1);
                    a0_23 = vfmaq_laneq_f64(a0_23, wl1_23, r0, 1);
                    a1_01 = vfmaq_laneq_f64(a1_01, wl0_01, r1, 0);
                    a1_23 = vfmaq_laneq_f64(a1_23, wl0_23, r1, 0);
                    a1_01 = vfmaq_laneq_f64(a1_01, wl1_01, r1, 1);
                    a1_23 = vfmaq_laneq_f64(a1_23, wl1_23, r1, 1);
                }
                if (l < m) {
                    float64x2_t wl01 = vld1q_f64(ws4[l] + 0);
                    float64x2_t wl23 = vld1q_f64(ws4[l] + 2);
                    a0_01 = vfmaq_n_f64(a0_01, wl01, row0[l]);
                    a0_23 = vfmaq_n_f64(a0_23, wl23, row0[l]);
                    a1_01 = vfmaq_n_f64(a1_01, wl01, row1[l]);
                    a1_23 = vfmaq_n_f64(a1_23, wl23, row1[l]);
                }
                a0_01 = vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a0_01), mk01)), gb01);
                a0_23 = vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a0_23), mk23)), gb23);
                a1_01 = vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a1_01), mk01)), gb01);
                a1_23 = vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a1_23), mk23)), gb23);

                float64x2_t rw = vld1q_f64(rw_base + rf_off + k);
                a0_01 = vmulq_laneq_f64(vmulq_f64(a0_01, inv01), rw, 0);
                a0_23 = vmulq_laneq_f64(vmulq_f64(a0_23, inv23), rw, 0);
                a1_01 = vmulq_laneq_f64(vmulq_f64(a1_01, inv01), rw, 1);
                a1_23 = vmulq_laneq_f64(vmulq_f64(a1_23, inv23), rw, 1);
                if (has_p0) {
                    p0_dst[rf_off + k] = vgetq_lane_f64(a0_01, 0);
                    p0_dst[rf_off + k + 1] = vgetq_lane_f64(a1_01, 0);
                }
                mean_dst[rf_off + k] += vaddvq_f64(vaddq_f64(a0_01, a0_23));
                mean_dst[rf_off + k + 1] += vaddvq_f64(vaddq_f64(a1_01, a1_23));
            }
            if (k < m) {
                const double *restrict row0 = rho + (size_t)k * m;
                float64x2_t a0_01 = v0z, a0_23 = v0z;
                for (uint32_t l = 0; l < m; l++) {
                    a0_01 = vfmaq_n_f64(a0_01, vld1q_f64(ws4[l] + 0), row0[l]);
                    a0_23 = vfmaq_n_f64(a0_23, vld1q_f64(ws4[l] + 2), row0[l]);
                }
                a0_01 = vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a0_01), mk01)), gb01);
                a0_23 = vaddq_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a0_23), mk23)), gb23);
                double rw = rw_base[rf_off + k];
                a0_01 = vmulq_n_f64(vmulq_f64(a0_01, inv01), rw);
                a0_23 = vmulq_n_f64(vmulq_f64(a0_23, inv23), rw);
                if (has_p0) p0_dst[rf_off + k] = vgetq_lane_f64(a0_01, 0);
                mean_dst[rf_off + k] += vaddvq_f64(vaddq_f64(a0_01, a0_23));
            }
        }
        rf_off += m;
    }
}

/* Per-lane NEON Euler fallback (2-row x 4-col unrolled, matches fn_euler_rc in ARM64). */
static void eval_euler_single_rc_simd(
    const ParsedInput *restrict pi,
    const PrepackedCorr *restrict pc,
    const BatchScratch *restrict sc,
    uint32_t ln,
    uint32_t r,
    int is_vega,
    int best_s,
    int is_p0,
    double cap,
    double *restrict euler_p0,
    double *restrict euler_mean
) {
    if (cap <= 0.0) return;
    const RcDesc *rd = &pi->rc_descs[r];
    uint32_t boff = is_vega ? rd->v_boff : rd->d_boff;
    uint32_t nb = is_vega ? rd->v_bcnt : rd->d_bcnt;
    uint32_t roff = is_vega ? rd->v_roff : rd->d_roff;
    if (nb == 0) return;

    const BucketDesc *restrict buckets = (is_vega ? pi->v_buckets : pi->d_buckets) + boff;
    const double *restrict rw_base = (is_vega ? pi->vega_rw : pi->delta_rw) + roff;
    size_t gamma_off = is_vega ? (pi->gd_tot + pi->gamma_v_off[r]) : pi->gamma_d_off[r];
    const double *restrict gs = pc->gamma_scen + (size_t)best_s * pc->gamma_tot + gamma_off;
    const double *restrict rs = pc->rho_scen + (size_t)best_s * pc->rho_tot;

    const double (*restrict ws4_rc)[4] = (is_vega ? sc->ws4_v : sc->ws4_d) + roff;
    const double (*restrict sb4_rc)[4] = (is_vega ? sc->sb4_v : sc->sb4_d) + boff;
    const double (*restrict kb4_rc)[3][4] = (is_vega ? sc->kb4_v : sc->kb4_d) + boff;
    uint8_t alt_bits = is_vega ? sc->v_alt[ln][r] : sc->d_alt[ln][r];
    int used_alt = (alt_bits >> best_s) & 1;

    double seff[FRTB_MAX_BUCKETS_PER_RC];
    if (used_alt) {
        const double *src = is_vega ? sc->v_seff_alt[ln][r][best_s] : sc->d_seff_alt[ln][r][best_s];
        memcpy(seff, src, (size_t)nb * sizeof(double));
    } else {
        for (uint32_t b = 0; b < nb; b++) seff[b] = sb4_rc[b][ln];
    }

    double gb[FRTB_MAX_BUCKETS_PER_RC];
    for (uint32_t b = 0; b < nb; b++) {
        if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) { gb[b] = 0.0; continue; }
        double acc = 0.0;
        size_t brow = (size_t)b * nb;
        for (uint32_t c = 0; c < nb; c++) {
            if (c == b || (buckets[c].bucket_flags & BUCKET_FLAG_OTHER)) continue;
            acc += gs[brow + c] * seff[c];
        }
        gb[b] = acc;
    }

    double *restrict mean_dst = euler_mean + roff;
    double *restrict p0_dst = euler_p0 + roff;
    double inv_cap = 1.0 / cap;
    uint32_t rf_off = 0;

    for (uint32_t b = 0; b < nb; b++) {
        uint32_t m = buckets[b].rf_cnt;
        double ws[FRTB_MAX_RF_PER_BUCKET] __attribute__((aligned(32)));
        for (uint32_t k = 0; k < m; k++) ws[k] = ws4_rc[rf_off + k][ln];
        double kb_b = kb4_rc[b][best_s][ln];
        double sb_b = sb4_rc[b][ln];

        if (buckets[b].bucket_flags & BUCKET_FLAG_OTHER) {
            for (uint32_t k = 0; k < m; k++) {
                double sgn = ws[k] > 0.0 ? 1.0 : (ws[k] < 0.0 ? -1.0 : 0.0);
                double g = rw_base[rf_off + k] * (kb_b * sgn * inv_cap);
                mean_dst[rf_off + k] += g;
                if (is_p0) p0_dst[rf_off + k] = g;
            }
        } else {
            int clipped = used_alt && (fabs(sb_b) > kb_b);
            if (clipped && kb_b <= 0.0) {
                /* 0 contribution */
            } else if (!clipped && kb_b <= 0.0) {
                /* Floored intra-bucket quadratic (Q_b <= 0 -> K_b = 0): d(K_b^2)/d(WS) = 0 */
                double term = gb[b] * inv_cap;
                for (uint32_t k = 0; k < m; k++) {
                    double g = rw_base[rf_off + k] * term;
                    mean_dst[rf_off + k] += g;
                    if (is_p0) p0_dst[rf_off + k] = g;
                }
            } else {
                double scale = inv_cap;
                double add_gb = gb[b];
                if (clipped) {
                    double sigma = sb_b > 0.0 ? 1.0 : -1.0;
                    scale = (1.0 + sigma * gb[b] / kb_b) * inv_cap;
                    add_gb = 0.0;
                }
                const double *restrict rho = rs + buckets[b].rho_off;
                uint32_t k = 0;
                for (; k + 2 <= m; k += 2) {
                    const double *restrict r0 = rho + (size_t)k * m;
                    const double *restrict r1 = r0 + m;
                    float64x2_t a00 = vdupq_n_f64(0.0), a01 = vdupq_n_f64(0.0);
                    float64x2_t a10 = vdupq_n_f64(0.0), a11 = vdupq_n_f64(0.0);
                    uint32_t l = 0;
                    for (; l + 4 <= m; l += 4) {
                        float64x2_t w0 = vld1q_f64(ws + l), w1 = vld1q_f64(ws + l + 2);
                        a00 = vfmaq_f64(a00, vld1q_f64(r0 + l), w0);
                        a01 = vfmaq_f64(a01, vld1q_f64(r0 + l + 2), w1);
                        a10 = vfmaq_f64(a10, vld1q_f64(r1 + l), w0);
                        a11 = vfmaq_f64(a11, vld1q_f64(r1 + l + 2), w1);
                    }
                    for (; l + 2 <= m; l += 2) {
                        float64x2_t w0 = vld1q_f64(ws + l);
                        a00 = vfmaq_f64(a00, vld1q_f64(r0 + l), w0);
                        a10 = vfmaq_f64(a10, vld1q_f64(r1 + l), w0);
                    }
                    double s0 = vaddvq_f64(vaddq_f64(a00, a01));
                    double s1 = vaddvq_f64(vaddq_f64(a10, a11));
                    if (l < m) { s0 += r0[l] * ws[l]; s1 += r1[l] * ws[l]; }
                    double g0 = rw_base[rf_off + k] * (s0 + add_gb) * scale;
                    double g1 = rw_base[rf_off + k + 1] * (s1 + add_gb) * scale;
                    mean_dst[rf_off + k] += g0;
                    mean_dst[rf_off + k + 1] += g1;
                    if (is_p0) {
                        p0_dst[rf_off + k] = g0;
                        p0_dst[rf_off + k + 1] = g1;
                    }
                }
                if (k < m) {
                    const double *restrict row = rho + (size_t)k * m;
                    float64x2_t vacc = vdupq_n_f64(0.0);
                    uint32_t l = 0;
                    for (; l + 2 <= m; l += 2) {
                        vacc = vfmaq_f64(vacc, vld1q_f64(row + l), vld1q_f64(ws + l));
                    }
                    double rws = vaddvq_f64(vacc);
                    for (; l < m; l++) rws += row[l] * ws[l];
                    double g = rw_base[rf_off + k] * (rws + add_gb) * scale;
                    mean_dst[rf_off + k] += g;
                    if (is_p0) p0_dst[rf_off + k] = g;
                }
            }
        }
        rf_off += m;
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

    BatchScratch *sc = (BatchScratch *)mmap(
        NULL, sizeof(BatchScratch), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0
    );
    if (sc == MAP_FAILED) {
        munmap(corr_buf, corr_len);
        munmap(out_buf, out_len);
        munmap(in_buf, in_len);
        close(in_fd);
        close(out_fd);
        return 8;
    }
    memset(sc, 0, sizeof(BatchScratch));

    size_t rec_sz = output_record_bytes(h->n_rc);
    double *euler_d_p0 = (double *)(out_buf + sizeof(FrtbOutHeader) + (size_t)h->n_portfolios * rec_sz);
    double *euler_v_p0 = euler_d_p0 + h->total_delta_rf;
    double *euler_d_mean = euler_v_p0 + h->total_vega_rf;
    double *euler_v_mean = euler_d_mean + h->total_delta_rf;
    PrepackedCorr pc;

    uint64_t t0 = read_cntvct();

    prepack_correlations_simd(&pi, corr_buf, &pc);

    uint32_t total_alt_hits = 0;
    double sum_sa = 0.0;
    double max_sa = 0.0;

    for (uint32_t p_base = 0; p_base < h->n_portfolios; p_base += 4) {
        uint32_t rem = h->n_portfolios - p_base;
        if (rem > 4U) rem = 4U;
        const double *lane_ptrs[4];
        uint8_t *lane_recs[4];
        uint32_t lane_masks[4] = {0, 0, 0, 0};
        uint32_t lane_best_s[4] = {0, 0, 0, 0};
        int batch_alt_any = 0;

        for (uint32_t ln = 0; ln < 4; ln++) {
            uint32_t idx = p_base + ln;
            if (idx >= h->n_portfolios) idx = h->n_portfolios - 1U;
            lane_ptrs[ln] = pi.port_data + (size_t)idx * pi.port_stride_f64;
            lane_recs[ln] = out_buf + sizeof(FrtbOutHeader) + (size_t)idx * rec_sz;
        }

        for (uint32_t r = 0; r < h->n_rc; r++) {
            eval_dv4_rc_simd(&pi, &pc, sc, r, 0, rem, lane_ptrs, lane_recs, lane_masks, &total_alt_hits, &batch_alt_any);
            eval_dv4_rc_simd(&pi, &pc, sc, r, 1, rem, lane_ptrs, lane_recs, lane_masks, &total_alt_hits, &batch_alt_any);
            eval_curv4_rc_simd(&pi, &pc, sc, r, rem, lane_ptrs, lane_recs);
        }

        for (uint32_t ln = 0; ln < rem; ln++) {
            uint8_t *rec = lane_recs[ln];
            const double *rc_d = (const double *)(rec + 64);
            const double *rc_v = rc_d + (size_t)h->n_rc * 3ULL;
            const double *rc_c = rc_v + (size_t)h->n_rc * 3ULL;
            double tot_scen[3] = {0.0, 0.0, 0.0};
            double sbm_rc_max = 0.0;
            for (uint32_t r = 0; r < h->n_rc; r++) {
                double s0 = rc_d[r * 3 + 0] + rc_v[r * 3 + 0] + rc_c[r * 3 + 0];
                double s1 = rc_d[r * 3 + 1] + rc_v[r * 3 + 1] + rc_c[r * 3 + 1];
                double s2 = rc_d[r * 3 + 2] + rc_v[r * 3 + 2] + rc_c[r * 3 + 2];
                tot_scen[0] += s0;
                tot_scen[1] += s1;
                tot_scen[2] += s2;
                double rb = s0;
                if (s1 > rb) rb = s1;
                if (s2 > rb) rb = s2;
                sbm_rc_max += rb;
            }
            uint32_t best_s = 0;
            double sbm_port = tot_scen[0];
            if (tot_scen[1] > sbm_port) { sbm_port = tot_scen[1]; best_s = 1; }
            if (tot_scen[2] > sbm_port) { sbm_port = tot_scen[2]; best_s = 2; }
            lane_best_s[ln] = best_s;

            double re = lane_ptrs[ln][pi.port_stride_f64 - 2];
            double ro = lane_ptrs[ln][pi.port_stride_f64 - 1];
            double rrao = h->rrao_exotic_rw * re + h->rrao_other_rw * ro;
            double total_sa = sbm_port + rrao;
            sum_sa += total_sa;
            if ((p_base + ln) == 0 || total_sa > max_sa) max_sa = total_sa;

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
            rec_u32[1] = lane_masks[ln];
        }

        if (rem == 4U && !batch_alt_any &&
            lane_best_s[0] == lane_best_s[1] &&
            lane_best_s[0] == lane_best_s[2] &&
            lane_best_s[0] == lane_best_s[3]) {
            int bs = (int)lane_best_s[0];
            int has_p0 = (p_base == 0);
            for (uint32_t r = 0; r < h->n_rc; r++) {
                eval_euler4_rc_simd(&pi, &pc, sc, r, 0, bs, has_p0, lane_recs, euler_d_p0, euler_d_mean);
                eval_euler4_rc_simd(&pi, &pc, sc, r, 1, bs, has_p0, lane_recs, euler_v_p0, euler_v_mean);
            }
        } else {
            for (uint32_t ln = 0; ln < rem; ln++) {
                int bs = (int)lane_best_s[ln];
                int is_p0 = ((p_base + ln) == 0);
                const double *rc_d = (const double *)(lane_recs[ln] + 64);
                const double *rc_v = rc_d + (size_t)h->n_rc * 3ULL;
                for (uint32_t r = 0; r < h->n_rc; r++) {
                    eval_euler_single_rc_simd(&pi, &pc, sc, ln, r, 0, bs, is_p0, rc_d[r * 3 + bs], euler_d_p0, euler_d_mean);
                    eval_euler_single_rc_simd(&pi, &pc, sc, ln, r, 1, bs, is_p0, rc_v[r * 3 + bs], euler_v_p0, euler_v_mean);
                }
            }
        }
    }

    double inv_n = 1.0 / (double)h->n_portfolios;
    float64x2_t vinv = vdupq_n_f64(inv_n);
    uint32_t tot_e = h->total_delta_rf + h->total_vega_rf;
    uint32_t k = 0;
    for (; k + 2 <= tot_e; k += 2) {
        vst1q_f64(euler_d_mean + k, vmulq_f64(vld1q_f64(euler_d_mean + k), vinv));
    }
    for (; k < tot_e; k++) euler_d_mean[k] *= inv_n;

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
        munmap(sc, sizeof(BatchScratch));
        munmap(corr_buf, corr_len);
        munmap(out_buf, out_len);
        munmap(in_buf, in_len);
        close(in_fd);
        close(out_fd);
        return 14;
    }

    rc = io_truncate_write_and_close(in_fd, out_fd, out_buf, out_len);
    munmap(sc, sizeof(BatchScratch));
    munmap(corr_buf, corr_len);
    munmap(out_buf, out_len);
    munmap(in_buf, in_len);
    return rc;
}

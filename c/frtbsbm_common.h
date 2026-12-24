#ifndef FRTBSBM_COMMON_H
#define FRTBSBM_COMMON_H

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define FRTB_MAX_FILE_BYTES (512ULL * 1024ULL * 1024ULL)
#define FRTB_MAX_RC 16U
#define FRTB_MAX_PORTFOLIOS 100000U
#define FRTB_MAX_RF_TOTAL 4096U
#define FRTB_MAX_BUCKETS_TOTAL 512U
#define FRTB_MAX_RF_PER_BUCKET 64U
#define FRTB_MAX_BUCKETS_PER_RC 64U
#define BUCKET_FLAG_OTHER 1U

typedef struct __attribute__((packed)) {
    char magic[8];
    uint32_t version;
    uint32_t n_rc;
    uint32_t n_portfolios;
    uint32_t total_delta_rf;
    uint32_t total_vega_rf;
    uint32_t total_curv_rf;
    uint32_t n_delta_buckets;
    uint32_t n_vega_buckets;
    uint32_t n_curv_buckets;
    uint32_t flags;
    double rrao_exotic_rw;
    double rrao_other_rw;
} FrtbHeader;

typedef struct __attribute__((packed)) {
    uint32_t d_boff, d_bcnt, d_roff, d_rcnt;
    uint32_t v_boff, v_bcnt, v_roff, v_rcnt;
    uint32_t c_boff, c_bcnt, c_roff, c_rcnt;
} RcDesc;

typedef struct __attribute__((packed)) {
    uint32_t rf_off;
    uint32_t rf_cnt;
    uint32_t bucket_flags;
    uint32_t rho_off;
} BucketDesc;

typedef struct __attribute__((packed)) {
    char magic[8];
    uint32_t version;
    uint32_t n_rc;
    uint32_t n_portfolios;
    uint32_t total_delta_rf;
    uint32_t total_vega_rf;
    uint32_t alt_spec_hits;
    uint64_t compute_ticks;
    uint64_t cntfrq_hz;
    double mean_total_sa;
    double max_total_sa;
} FrtbOutHeader;

typedef struct {
    FrtbHeader hdr;
    const RcDesc *rc_descs;
    const BucketDesc *d_buckets;
    const BucketDesc *v_buckets;
    const BucketDesc *c_buckets;
    const double *delta_rw;
    const double *vega_rw;
    const double *curv_rw;
    const double *curv_rw_dn;
    const double *rho_pool;
    const double *gamma_d_pool;
    const double *gamma_v_pool;
    const double *gamma_c_pool;
    const double *port_data;
    size_t port_stride_f64;
    size_t rho_tot;
    size_t gd_tot;
    size_t gv_tot;
    size_t gc_tot;
    size_t gamma_tot;
    size_t gamma_d_off[FRTB_MAX_RC];
    size_t gamma_v_off[FRTB_MAX_RC];
    size_t gamma_c_off[FRTB_MAX_RC];
} ParsedInput;

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ __volatile__("mrs %0, CNTFRQ_EL0" : "=r"(v));
    return v;
}

static inline int is_finite_f64(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u >> 52) & 0x7FFULL) != 0x7FFULL;
}

/* Strictly propagate NaN/+Inf/-Inf while flooring finite negative values at 0. */
static inline double safe_sqrt_pos(double q) {
    if (!is_finite_f64(q)) return NAN;
    return q > 0.0 ? sqrt(q) : 0.0;
}

static inline int check_all_finite(const double *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!is_finite_f64(p[i])) return 0;
    }
    return 1;
}

static inline int check_corr_matrix(const double *m, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        double d = m[(size_t)i * n + i];
        if (!is_finite_f64(d) || d != 1.0) return 0;
        for (uint32_t j = i + 1; j < n; j++) {
            double a = m[(size_t)i * n + j];
            double b = m[(size_t)j * n + i];
            if (!is_finite_f64(a) || !is_finite_f64(b)) return 0;
            if (a < -1.0 || a > 1.0 || a != b) return 0;
        }
    }
    return 1;
}

static int validate_and_parse(const uint8_t *buf, size_t len, ParsedInput *out) {
    if (len < sizeof(FrtbHeader)) return 9;
    memcpy(&out->hdr, buf, sizeof(FrtbHeader));
    const FrtbHeader *h = &out->hdr;

    if (memcmp(h->magic, "FRTBSBM1", 8) != 0 || h->version != 1U || h->flags != 0U) return 9;
    if (h->n_rc < 1U || h->n_rc > FRTB_MAX_RC) return 9;
    if (h->n_portfolios < 1U || h->n_portfolios > FRTB_MAX_PORTFOLIOS) return 9;
    if (h->total_delta_rf < 1U || h->total_delta_rf > FRTB_MAX_RF_TOTAL) return 9;
    if (h->total_vega_rf > FRTB_MAX_RF_TOTAL || h->total_curv_rf > FRTB_MAX_RF_TOTAL) return 9;
    if (h->n_delta_buckets < 1U || h->n_delta_buckets > FRTB_MAX_BUCKETS_TOTAL) return 9;
    if (h->n_vega_buckets > FRTB_MAX_BUCKETS_TOTAL || h->n_curv_buckets > FRTB_MAX_BUCKETS_TOTAL) return 9;

    if (!is_finite_f64(h->rrao_exotic_rw) || !is_finite_f64(h->rrao_other_rw)) return 12;
    if (h->rrao_exotic_rw < 0.0 || h->rrao_exotic_rw > 1.0 ||
        h->rrao_other_rw < 0.0 || h->rrao_other_rw > 1.0) return 13;

    size_t off = sizeof(FrtbHeader);
    size_t rc_bytes = (size_t)h->n_rc * sizeof(RcDesc);
    size_t total_buckets = (size_t)h->n_delta_buckets + h->n_vega_buckets + h->n_curv_buckets;
    size_t b_bytes = total_buckets * sizeof(BucketDesc);
    if (len - off < rc_bytes) return 11;
    out->rc_descs = (const RcDesc *)(buf + off);
    off += rc_bytes;
    if (len - off < b_bytes) return 11;
    out->d_buckets = (const BucketDesc *)(buf + off);
    out->v_buckets = out->d_buckets + h->n_delta_buckets;
    out->c_buckets = out->v_buckets + h->n_vega_buckets;
    off += b_bytes;

    /* Validate RC descriptors contiguity & bounds */
    uint32_t d_bo = 0, d_ro = 0, v_bo = 0, v_ro = 0, c_bo = 0, c_ro = 0;
    size_t gd_tot = 0, gv_tot = 0, gc_tot = 0;
    for (uint32_t r = 0; r < h->n_rc; r++) {
        const RcDesc *rd = &out->rc_descs[r];
        if (rd->d_boff != d_bo || rd->d_roff != d_ro ||
            rd->v_boff != v_bo || rd->v_roff != v_ro ||
            rd->c_boff != c_bo || rd->c_roff != c_ro) return 10;
        if (rd->d_bcnt > FRTB_MAX_BUCKETS_PER_RC ||
            rd->v_bcnt > FRTB_MAX_BUCKETS_PER_RC ||
            rd->c_bcnt > FRTB_MAX_BUCKETS_PER_RC) return 10;
        out->gamma_d_off[r] = gd_tot;
        out->gamma_v_off[r] = gv_tot;
        out->gamma_c_off[r] = gc_tot;
        gd_tot += (size_t)rd->d_bcnt * rd->d_bcnt;
        gv_tot += (size_t)rd->v_bcnt * rd->v_bcnt;
        gc_tot += (size_t)rd->c_bcnt * rd->c_bcnt;
        d_bo += rd->d_bcnt; d_ro += rd->d_rcnt;
        v_bo += rd->v_bcnt; v_ro += rd->v_rcnt;
        c_bo += rd->c_bcnt; c_ro += rd->c_rcnt;
    }
    if (d_bo != h->n_delta_buckets || d_ro != h->total_delta_rf ||
        v_bo != h->n_vega_buckets || v_ro != h->total_vega_rf ||
        c_bo != h->n_curv_buckets || c_ro != h->total_curv_rf) return 10;

    /* Validate bucket descriptors */
    size_t rho_tot = 0;
    const BucketDesc *b_arrays[3] = { out->d_buckets, out->v_buckets, out->c_buckets };
    uint32_t b_counts[3] = { h->n_delta_buckets, h->n_vega_buckets, h->n_curv_buckets };
    uint32_t rf_totals[3] = { h->total_delta_rf, h->total_vega_rf, h->total_curv_rf };
    for (int kind = 0; kind < 3; kind++) {
        uint32_t expected_rf = 0;
        for (uint32_t i = 0; i < b_counts[kind]; i++) {
            const BucketDesc *bd = &b_arrays[kind][i];
            if (bd->rf_off != expected_rf || bd->rf_cnt < 1U || bd->rf_cnt > FRTB_MAX_RF_PER_BUCKET) return 10;
            if ((bd->bucket_flags & ~BUCKET_FLAG_OTHER) != 0U) return 10;
            if ((size_t)bd->rho_off != rho_tot) return 10;
            expected_rf += bd->rf_cnt;
            rho_tot += (size_t)bd->rf_cnt * bd->rf_cnt;
        }
        if (expected_rf != rf_totals[kind]) return 10;
    }

    /* Check per-RC rf_cnt matches sum of its buckets */
    for (uint32_t r = 0; r < h->n_rc; r++) {
        const RcDesc *rd = &out->rc_descs[r];
        uint32_t sd = 0, sv = 0, sc = 0;
        for (uint32_t i = 0; i < rd->d_bcnt; i++) sd += out->d_buckets[rd->d_boff + i].rf_cnt;
        for (uint32_t i = 0; i < rd->v_bcnt; i++) sv += out->v_buckets[rd->v_boff + i].rf_cnt;
        for (uint32_t i = 0; i < rd->c_bcnt; i++) sc += out->c_buckets[rd->c_boff + i].rf_cnt;
        if (sd != rd->d_rcnt || sv != rd->v_rcnt || sc != rd->c_rcnt) return 10;
    }

    size_t rw_elems = (size_t)h->total_delta_rf + h->total_vega_rf + 2ULL * h->total_curv_rf;
    size_t gamma_tot = gd_tot + gv_tot + gc_tot;
    size_t port_stride = (size_t)h->total_delta_rf + h->total_vega_rf + 4ULL * h->total_curv_rf + 2ULL;
    size_t port_elems = (size_t)h->n_portfolios * port_stride;
    if (h->n_portfolios > 0 && port_elems / h->n_portfolios != port_stride) return 11;

    size_t total_f64 = rw_elems + rho_tot + gamma_tot + port_elems;
    if (total_f64 > (FRTB_MAX_FILE_BYTES / 8ULL)) return 11;
    size_t expected_len = off + total_f64 * sizeof(double);
    if (expected_len != len) return 11;

    out->delta_rw = (const double *)(buf + off);
    out->vega_rw = out->delta_rw + h->total_delta_rf;
    out->curv_rw = out->vega_rw + h->total_vega_rf;
    out->curv_rw_dn = out->curv_rw + h->total_curv_rf;
    out->rho_pool = out->curv_rw_dn + h->total_curv_rf;
    out->gamma_d_pool = out->rho_pool + rho_tot;
    out->gamma_v_pool = out->gamma_d_pool + gd_tot;
    out->gamma_c_pool = out->gamma_v_pool + gv_tot;
    out->port_data = out->gamma_c_pool + gc_tot;
    out->port_stride_f64 = port_stride;
    out->rho_tot = rho_tot;
    out->gd_tot = gd_tot;
    out->gv_tot = gv_tot;
    out->gc_tot = gc_tot;
    out->gamma_tot = gamma_tot;

    /* Finiteness check across ALL input float64s (exit 12) */
    if (!check_all_finite(out->delta_rw, total_f64)) return 12;

    /* Domain checks (exit 13) */
    for (size_t i = 0; i < rw_elems; i++) {
        if (out->delta_rw[i] < 0.0) return 13;
    }
    for (int kind = 0; kind < 3; kind++) {
        for (uint32_t i = 0; i < b_counts[kind]; i++) {
            const BucketDesc *bd = &b_arrays[kind][i];
            if (!check_corr_matrix(out->rho_pool + bd->rho_off, bd->rf_cnt)) return 13;
        }
    }
    for (uint32_t r = 0; r < h->n_rc; r++) {
        const RcDesc *rd = &out->rc_descs[r];
        if (!check_corr_matrix(out->gamma_d_pool + out->gamma_d_off[r], rd->d_bcnt)) return 13;
        if (!check_corr_matrix(out->gamma_v_pool + out->gamma_v_off[r], rd->v_bcnt)) return 13;
        if (!check_corr_matrix(out->gamma_c_pool + out->gamma_c_off[r], rd->c_bcnt)) return 13;
    }
    for (uint32_t p = 0; p < h->n_portfolios; p++) {
        const double *pr = out->port_data + (size_t)p * port_stride;
        double re = pr[port_stride - 2];
        double ro = pr[port_stride - 1];
        if (re < 0.0 || ro < 0.0) return 13;
    }
    return 0;
}

static size_t output_record_bytes(uint32_t n_rc) {
    return 7ULL * 8ULL + 2ULL * 4ULL + (size_t)n_rc * 9ULL * 8ULL;
}

static size_t output_total_bytes(const FrtbHeader *h) {
    return sizeof(FrtbOutHeader)
        + (size_t)h->n_portfolios * output_record_bytes(h->n_rc)
        + 2ULL * ((size_t)h->total_delta_rf + h->total_vega_rf) * sizeof(double);
}

static int check_output_finiteness(const uint8_t *out_buf, const FrtbHeader *h) {
    const FrtbOutHeader *oh = (const FrtbOutHeader *)out_buf;
    if (!is_finite_f64(oh->mean_total_sa) || !is_finite_f64(oh->max_total_sa)) return 0;
    size_t rec_sz = output_record_bytes(h->n_rc);
    size_t off = sizeof(FrtbOutHeader);
    for (uint32_t p = 0; p < h->n_portfolios; p++) {
        const uint8_t *rec = out_buf + off + (size_t)p * rec_sz;
        if (!check_all_finite((const double *)rec, 7)) return 0;
        if (!check_all_finite((const double *)(rec + 64), (size_t)h->n_rc * 9ULL)) return 0;
    }
    size_t e_off = off + (size_t)h->n_portfolios * rec_sz;
    size_t e_cnt = 2ULL * ((size_t)h->total_delta_rf + h->total_vega_rf);
    return check_all_finite((const double *)(out_buf + e_off), e_cnt);
}

/* Phase 1: open & read input into private buffer BEFORE touching output file. */
static inline int io_open_and_load_input(
    int argc, char **argv,
    int *in_fd_out, struct stat *in_st_out,
    uint8_t **in_buf_out, size_t *in_len_out
) {
    if (argc != 3) return 1;
    int in_fd = open(argv[1], O_RDONLY, 0);
    if (in_fd < 0) return 2;
    struct stat in_st;
    if (fstat(in_fd, &in_st) != 0 || (in_st.st_mode & S_IFMT) != S_IFREG ||
        in_st.st_size < (off_t)sizeof(FrtbHeader) || (uint64_t)in_st.st_size > FRTB_MAX_FILE_BYTES) {
        close(in_fd);
        return 3;
    }
    size_t len = (size_t)in_st.st_size;
    uint8_t *buf = (uint8_t *)mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (buf == MAP_FAILED) {
        close(in_fd);
        return 8;
    }
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(in_fd, buf + got, len - got);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            munmap(buf, len);
            close(in_fd);
            return 8;
        }
        got += (size_t)n;
    }
    *in_fd_out = in_fd;
    *in_st_out = in_st;
    *in_buf_out = buf;
    *in_len_out = len;
    return 0;
}

/* Phase 2 (after input validation): open output with NO O_TRUNC, fstat + alias guard.
 * ftruncate(out_fd, 0) is deferred until Phase 3 AFTER compute & finiteness checks pass!
 */
static inline int io_open_output_checked(
    const char *out_path, const struct stat *in_st, int *out_fd_out
) {
    int out_fd = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) return 4;
    struct stat out_st;
    if (fstat(out_fd, &out_st) != 0 || (out_st.st_mode & S_IFMT) == S_IFCHR) {
        close(out_fd);
        return 5;
    }
    if (in_st->st_dev == out_st.st_dev && in_st->st_ino == out_st.st_ino) {
        close(out_fd);
        return 6;
    }
    *out_fd_out = out_fd;
    return 0;
}

/* Phase 3 (after validated finite compute): truncate, write full output, and check close. */
static inline int io_truncate_write_and_close(
    int in_fd, int out_fd, const uint8_t *out_buf, size_t out_len
) {
    if (ftruncate(out_fd, 0) != 0) {
        close(in_fd);
        close(out_fd);
        return 7;
    }
    size_t sent = 0;
    while (sent < out_len) {
        ssize_t n = write(out_fd, out_buf + sent, out_len - sent);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            close(in_fd);
            close(out_fd);
            return 15;
        }
        sent += (size_t)n;
    }
    int r1 = close(in_fd);
    int r2 = close(out_fd);
    if (r1 != 0 || r2 != 0) return 16;
    return 0;
}

#endif

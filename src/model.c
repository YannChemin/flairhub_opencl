/*
 * MODULE:     libflairhubcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    FLAIR-HUB Swin-UperNet forward pass in OpenCL: checkpoint
 *             loading (architecture read from the tensor shapes, batch
 *             norms folded), Swin encoder, UperNet decoder and output
 *             head, with a per-kernel profile (kernel_profile option).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "progress.h"
#include "util.h"

#include "model.h"

#define ACT_NONE    0
#define ACT_GELU    1
#define ACT_RELU    2
#define LN_EPS      1e-5f
#define BN_EPS      1e-5f
#define HEAD_DIM    32
#define MAX_CLASSES 64 /* As in flairhub_kernels.cl. */

/* Budget of one bottleneck im2col chunk. */
#define COL_BYTES (256u << 20)

#define SETARG(k, i, v) ocl_setarg(m->ocl, k, i, sizeof(v), &(v), #k)

/* ---------------------------------------------------------------------
 * Kernel launches and profile. */

static double now_ms(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

/* FLOPs and compulsory bytes of the next launch, for the profile. */
#define pending_flops (m->ocl->pending_flops)
#define pending_bytes (m->ocl->pending_bytes)

/* Enqueue a kernel. With FLAIRHUBCL_PROFILE set, wait for it and
 * record event and wall time (rusticl on iris returns wrong event
 * timestamps), FLOPs and compulsory bytes. */
static void run(struct fh_model *m, cl_kernel k, int dim, const size_t *g,
                const size_t *l, const char *what)
{
    cl_event ev;
    cl_ulong t0, t1;
    double w0 = 0.0, w1;
    int i;

    if (m->ocl->profile) {
        clFinish(m->ocl->queue);
        w0 = now_ms();
    }
    ocl_check(clEnqueueNDRangeKernel(m->ocl->queue, k, dim, NULL, g, l, 0, NULL,
                                     m->ocl->profile ? &ev : NULL),
              what);
    if (!m->ocl->profile) {
        pending_flops = pending_bytes = 0.0;
        return;
    }
    clWaitForEvents(1, &ev);
    w1 = now_ms();
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0,
                            NULL);
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1,
                            NULL);
    clReleaseEvent(ev);
    {
        struct ocl_backend *o = m->ocl;

        for (i = 0; i < o->nprof && strcmp(o->prof[i].what, what) != 0; i++)
            ;
        if (i == o->nprof && o->nprof < 32)
            o->prof[o->nprof++].what = what;
        if (i < 32) {
            o->prof[i].ms += (t1 - t0) * 1e-6;
            o->prof[i].wall_ms += w1 - w0;
            o->prof[i].flops += pending_flops;
            o->prof[i].bytes += pending_bytes;
            o->prof[i].calls++;
        }
    }
    pending_flops = pending_bytes = 0.0;
}

static void run1d(struct fh_model *m, cl_kernel k, size_t n, const char *what)
{
    size_t l = 256, g = (n + l - 1) / l * l;

    run(m, k, 1, &g, m->ocl->arch == OCL_ARCH_CPU ? NULL : &l, what);
}

struct opnd {
    cl_mem buf;
    cl_long off;
    cl_int ld;
};

static struct opnd mat(cl_mem buf, long off, int ld)
{
    struct opnd o = {buf, off, ld};

    return o;
}

/* C = act(A op(B) + bias) + R, A M x K, B N x K (transb) or K x N, R in
 * C's layout (may alias C). Picks the CPU, large-tile or generic kernel
 * (see flairhub_kernels.cl). */
static void gemm(struct fh_model *m, int M, int N, int K, struct opnd A,
                 struct opnd B, int transb, struct opnd C, cl_mem bias,
                 cl_mem R, int act)
{
    cl_int cM = M, cN = N, cK = K, ct = transb, cnb1 = 1, cact = act;
    cl_long zero = 0, croff = C.off;
    cl_float calpha = 1.0f;
    size_t g[3], l[3] = {16, 16, 1};
    int big = M >= 128 && N >= 64 && K % 4 == 0 && A.ld % 4 == 0 &&
              A.off % 4 == 0 && B.ld % 4 == 0 && B.off % 4 == 0;
    int tile = big ? 128 : 64;
    int half = m->ocl->fp16w && ocl_is_half(m->ocl, B.buf);
    int cpu = m->ocl->arch == OCL_ARCH_CPU;
    cl_kernel k;
    const char *what;

    if (cpu) {
        k = transb ? (half ? m->k_gemm_t_h : m->k_gemm_t)
                   : (half ? m->k_gemm_n_h : m->k_gemm_n);
        what = transb ? "gemm_cpu_t" : "gemm_cpu_n";
    }
    else if (big) {
        k = half ? m->k_gemm_big_h : m->k_gemm_big;
        what = "gemm_big";
    }
    else {
        k = half ? m->k_gemm_h : m->k_gemm;
        what = "gemm";
    }

    SETARG(k, 0, cM);
    SETARG(k, 1, cN);
    SETARG(k, 2, cK);
    SETARG(k, 3, A.buf);
    SETARG(k, 4, A.off);
    SETARG(k, 5, A.ld);
    SETARG(k, 6, zero);
    SETARG(k, 7, zero);
    SETARG(k, 8, B.buf);
    SETARG(k, 9, B.off);
    SETARG(k, 10, B.ld);
    SETARG(k, 11, zero);
    SETARG(k, 12, zero);
    SETARG(k, 13, ct);
    SETARG(k, 14, C.buf);
    SETARG(k, 15, C.off);
    SETARG(k, 16, C.ld);
    SETARG(k, 17, zero);
    SETARG(k, 18, zero);
    SETARG(k, 19, cnb1);
    SETARG(k, 20, bias);
    SETARG(k, 21, R);
    SETARG(k, 22, croff);
    SETARG(k, 23, calpha);
    SETARG(k, 24, cact);
    pending_flops = 2.0 * M * N * K;
    pending_bytes = 4.0 * ((double)M * K + (R ? 2.0 : 1.0) * M * N) +
                    (double)K * N * (half ? 2.0 : 4.0);
    if (cpu) {
        g[0] = transb ? (size_t)(N + 3) / 4 : (size_t)(N + 7) / 8;
        g[1] = transb ? (size_t)(M + 1) / 2 : (size_t)(M + 3) / 4;
        g[2] = 1;
        run(m, k, 3, g, NULL, what);
        return;
    }
    g[0] = (size_t)((N + tile - 1) / tile) * 16;
    g[1] = (size_t)((M + tile - 1) / tile) * 16;
    g[2] = 1;
    run(m, k, 3, g, l, what);
}

/* Linear layer on token-major rows: Y = act(X W^T + b) + R. */
static void linear(struct fh_model *m, long rows, int in, int out, cl_mem X,
                   cl_mem W, cl_mem b, cl_mem Y, long yoff, int ldy, cl_mem R,
                   int act)
{
    gemm(m, (int)rows, out, in, mat(X, 0, in), mat(W, 0, in), 1,
         mat(Y, yoff, ldy), b, R, act);
}

static void layernorm(struct fh_model *m, long rows, int C, cl_mem X, cl_mem Y,
                      cl_mem g, cl_mem b)
{
    cl_kernel k = m->k_ln;

    if (m->ocl->arch == OCL_ARCH_CPU) {
        cl_int cC = C;
        cl_float ceps = LN_EPS;
        cl_long crows = rows;

        k = m->k_ln_cpu;
        SETARG(k, 0, X);
        SETARG(k, 1, Y);
        SETARG(k, 2, g);
        SETARG(k, 3, b);
        SETARG(k, 4, cC);
        SETARG(k, 5, ceps);
        SETARG(k, 6, crows);
        pending_bytes = 8.0 * rows * C;
        run1d(m, k, (size_t)rows, "layernorm_cpu");
        return;
    }
    cl_int cC = C, cact = ACT_NONE;
    cl_float ceps = LN_EPS;
    size_t ls = C >= 256 ? 256 : 64, gs = (size_t)rows * ls;

    SETARG(k, 0, X);
    SETARG(k, 1, Y);
    SETARG(k, 2, g);
    SETARG(k, 3, b);
    SETARG(k, 4, cC);
    SETARG(k, 5, ceps);
    SETARG(k, 6, cact);
    pending_bytes = 8.0 * rows * C;
    run(m, k, 1, &gs, &ls, "layernorm");
}

/* ---------------------------------------------------------------------
 * Checkpoint. */

/* The checkpoint being loaded, during fh_model_load() only. */
static __thread struct st_file *sfp;
static __thread double loaded_bytes;
#define sf (*sfp)

static const struct st_tensor *need(const char *name, int ndim,
                                    const long *shape)
{
    const struct st_tensor *t = st_find(&sf, name);
    int i;

    if (!t)
        G_fatal_code(FHCL_EMODEL, _("Checkpoint <%s> has no tensor <%s>"),
                     sf.path, name);
    if (t->ndim != ndim)
        G_fatal_code(FHCL_EMODEL,
                     _("Tensor <%s> has %d dimensions, expected %d"), name,
                     t->ndim, ndim);
    for (i = 0; i < ndim; i++)
        if (shape[i] >= 0 && t->shape[i] != shape[i])
            G_fatal_code(FHCL_EMODEL,
                         _("Tensor <%s>: dimension %d is %ld, expected %ld"),
                         name, i, t->shape[i], shape[i]);
    return t;
}

static float *read_host(const char *name, int ndim, const long *shape)
{
    const struct st_tensor *t = need(name, ndim, shape);
    size_t n = st_numel(t);
    float *h = G_malloc(n * sizeof(float));

    st_read_f32(&sf, t, 0, n, h);
    progress_bytes(t->end - t->begin);
    return h;
}

static cl_mem up(struct fh_model *m, const float *h, size_t n, const char *what)
{
    loaded_bytes += n * 4.0;
    return ocl_upload(m->ocl, h, n * sizeof(float), what);
}

/* GEMM operand B: half precision with --precision fp16. */
static cl_mem up_w(struct fh_model *m, const float *h, size_t n,
                   const char *what)
{
    loaded_bytes += n * (m->ocl->fp16w ? 2.0 : 4.0);
    return ocl_upload_weight(m->ocl, h, n, what);
}

static cl_mem load(struct fh_model *m, const char *name, int ndim,
                   const long *shape, int weight)
{
    float *h = read_host(name, ndim, shape);
    size_t n = st_numel(st_find(&sf, name));
    cl_mem b = weight ? up_w(m, h, n, name) : up(m, h, n, name);

    G_free(h);
    return b;
}

static cl_mem load1(struct fh_model *m, const char *pre, const char *name,
                    long n0)
{
    char key[512];
    long shape[1] = {n0};

    snprintf(key, sizeof(key), "%s%s", pre, name);
    return load(m, key, 1, shape, 0);
}

static cl_mem load2w(struct fh_model *m, const char *pre, const char *name,
                     long n0, long n1)
{
    char key[512];
    long shape[2] = {n0, n1};

    snprintf(key, sizeof(key), "%s%s", pre, name);
    return load(m, key, 2, shape, 1);
}

/* Conv2dReLU of smp (convolution without bias, BatchNorm2d, ReLU) as a
 * GEMM: the batch norm (eval mode) folded into the [out, K] weights and
 * a bias. With reorder, a 3 x 3 kernel [out, cin, 3, 3] is laid out
 * [out, 9, cin] to match im2col3x3_cat5. */
static void load_conv_bn(struct fh_model *m, const char *pre, long out,
                         long cin, int ksize, int reorder, cl_mem *W, cl_mem *B)
{
    char key[640];
    long sw[4] = {out, cin, ksize, ksize}, s1[1] = {out};
    long K = cin * ksize * ksize, o, i, kk;
    float *w, *g, *bt, *mu, *var, *wf, *bf;

    snprintf(key, sizeof(key), "%s0.weight", pre);
    w = read_host(key, 4, sw);
    snprintf(key, sizeof(key), "%s1.weight", pre);
    g = read_host(key, 1, s1);
    snprintf(key, sizeof(key), "%s1.bias", pre);
    bt = read_host(key, 1, s1);
    snprintf(key, sizeof(key), "%s1.running_mean", pre);
    mu = read_host(key, 1, s1);
    snprintf(key, sizeof(key), "%s1.running_var", pre);
    var = read_host(key, 1, s1);

    wf = G_malloc(out * K * sizeof(float));
    bf = G_malloc(out * sizeof(float));
    for (o = 0; o < out; o++) {
        const double s = g[o] / sqrt((double)var[o] + BN_EPS);

        bf[o] = (float)(bt[o] - mu[o] * s);
        for (i = 0; i < cin; i++)
            for (kk = 0; kk < ksize * ksize; kk++) {
                const float v =
                    (float)(w[(o * cin + i) * ksize * ksize + kk] * s);

                if (reorder)
                    wf[o * K + kk * cin + i] = v;
                else
                    wf[o * K + i * ksize * ksize + kk] = v;
            }
    }
    snprintf(key, sizeof(key), "%s0.weight", pre);
    *W = up_w(m, wf, out * K, key);
    *B = up(m, bf, out, key);
    G_free(w);
    G_free(g);
    G_free(bt);
    G_free(mu);
    G_free(var);
    G_free(wf);
    G_free(bf);
}

/* Name of the key ending with suffix, NULL if none; fatal if several
 * end with it and unique is set. */
static const char *key_ending(const char *suffix, const char *contains,
                              int unique)
{
    const char *found = NULL;
    size_t ls = strlen(suffix);
    int i;

    for (i = 0; i < sf.n; i++) {
        const char *k = sf.t[i].name;
        size_t lk = strlen(k);

        if (lk < ls || strcmp(k + lk - ls, suffix) != 0)
            continue;
        if (contains && !strstr(k, contains))
            continue;
        if (found && unique)
            G_fatal_code(FHCL_EUNSUPPORTED,
                         _("Checkpoint <%s> has several encoders (<%s> and "
                           "<%s>): multimodal models are not supported"),
                         sf.path, found, k);
        found = k;
        if (!unique)
            break;
    }
    return found;
}

static int has_key(const char *fmt, const char *a, int b, int c)
{
    char key[512];

    snprintf(key, sizeof(key), fmt, a, b, c);
    return st_find(&sf, key) != NULL;
}

static void load_encoder(struct fh_model *m)
{
    const char *pk = key_ending("patch_embed.proj.weight", "encoders.", 1);
    const struct st_tensor *t;
    char pre[256], lay[300], key[512], *p;
    const char *fmt;
    int s, b;

    if (!pk)
        G_fatal_code(FHCL_EUNSUPPORTED,
                     _("Checkpoint <%s> has no Swin encoder "
                       "(encoders.*.patch_embed.proj.weight); only "
                       "Swin-UperNet models are supported"),
                     sf.path);
    snprintf(pre, sizeof(pre), "%.*s", (int)(strlen(pk) - 23), pk);
    p = strstr(pre, "encoders.") + 9;
    snprintf(m->modality, sizeof(m->modality), "%.*s",
             (int)(strchr(p, '.') - p), p);
    for (b = 0; b < sf.n; b++)
        if (strstr(sf.t[b].name, "encoders.") &&
            !strstr(sf.t[b].name, m->modality))
            G_fatal_code(FHCL_EUNSUPPORTED,
                         _("Checkpoint <%s> has an encoder besides <%s> "
                           "(<%s>): multimodal models are not supported"),
                         sf.path, m->modality, sf.t[b].name);

    t = st_find(&sf, pk);
    if (t->ndim != 4 || t->shape[2] != 4 || t->shape[3] != 4)
        G_fatal_code(FHCL_EMODEL, _("Unexpected patch embedding <%s>"), pk);
    m->embed = (int)t->shape[0];
    m->in_ch = (int)t->shape[1];

    /* timm feature extraction names the stages layers_N (flattened) or
     * layers.N. */
    fmt = has_key("%slayers_%d.blocks.%d.norm1.weight", pre, 0, 0)
              ? "%slayers_%d.blocks.%d."
              : "%slayers.%d.blocks.%d.";
    for (s = 0; s < 4; s++) {
        struct fh_stage *st = &m->st[s];
        long C, H, ntab, w;

        snprintf(key, sizeof(key), fmt, pre, s, 0);
        strcat(key, "attn.relative_position_bias_table");
        t = st_find(&sf, key);
        if (!t)
            G_fatal_code(FHCL_EMODEL,
                         _("Checkpoint <%s> has no Swin stage %d (%s)"),
                         sf.path, s, key);
        ntab = t->shape[0];
        H = t->shape[1];
        w = (long)(sqrt((double)ntab) + 0.5);
        if (w * w != ntab || w % 2 == 0)
            G_fatal_code(FHCL_EMODEL,
                         _("Unexpected relative position table <%s>"), key);
        w = (w + 1) / 2;
        if (s == 0)
            m->window = (int)w;
        else if (w != m->window)
            G_fatal_code(FHCL_EMODEL,
                         _("Stage %d has window %ld, stage 0 has %d"), s, w,
                         m->window);
        C = (long)m->embed << s;
        st->dim = (int)C;
        st->heads = (int)H;
        if (C / H != HEAD_DIM || C % H)
            G_fatal_code(FHCL_EMODEL,
                         _("Stage %d: %ld channels over %ld heads; this "
                           "port needs %d channels per head"),
                         s, C, H, HEAD_DIM);
        for (b = 0;; b++) {
            char bk[512];

            snprintf(bk, sizeof(bk), fmt, pre, s, b);
            strcat(bk, "norm1.weight");
            if (!st_find(&sf, bk))
                break;
        }
        st->depth = b;
        if (st->depth < 1 || st->depth > FH_MAX_DEPTH)
            G_fatal_code(FHCL_EMODEL, _("Stage %d has %d blocks"), s,
                         st->depth);
    }

    {
        long sw[4] = {m->embed, m->in_ch, 4, 4};

        snprintf(key, sizeof(key), "%spatch_embed.proj.weight", pre);
        m->patch_w = load(m, key, 4, sw, 1);
        m->patch_b = load1(m, pre, "patch_embed.proj.bias", m->embed);
        m->patch_ln_w = load1(m, pre, "patch_embed.norm.weight", m->embed);
        m->patch_ln_b = load1(m, pre, "patch_embed.norm.bias", m->embed);
    }

    for (s = 0; s < 4; s++) {
        struct fh_stage *st = &m->st[s];
        const long C = st->dim;

        if (s > 0) {
            snprintf(lay, sizeof(lay), fmt, pre, s, 0);
            *strstr(lay, "blocks.") = '\0';
            strcat(lay, "downsample.");
            st->merge_ln_w = load1(m, lay, "norm.weight", 2 * C);
            st->merge_ln_b = load1(m, lay, "norm.bias", 2 * C);
            st->merge_w = load2w(m, lay, "reduction.weight", C, 2 * C);
        }
        for (b = 0; b < st->depth; b++) {
            struct fh_block *k = &st->blocks[b];
            long tshape[2] = {(2L * m->window - 1) * (2L * m->window - 1),
                              st->heads};

            snprintf(lay, sizeof(lay), fmt, pre, s, b);
            k->ln1_w = load1(m, lay, "norm1.weight", C);
            k->ln1_b = load1(m, lay, "norm1.bias", C);
            k->qkv_w = load2w(m, lay, "attn.qkv.weight", 3 * C, C);
            k->qkv_b = load1(m, lay, "attn.qkv.bias", 3 * C);
            snprintf(key, sizeof(key), "%sattn.relative_position_bias_table",
                     lay);
            k->table = load(m, key, 2, tshape, 0);
            k->proj_w = load2w(m, lay, "attn.proj.weight", C, C);
            k->proj_b = load1(m, lay, "attn.proj.bias", C);
            k->ln2_w = load1(m, lay, "norm2.weight", C);
            k->ln2_b = load1(m, lay, "norm2.bias", C);
            k->fc1_w = load2w(m, lay, "mlp.fc1.weight", 4 * C, C);
            k->fc1_b = load1(m, lay, "mlp.fc1.bias", 4 * C);
            k->fc2_w = load2w(m, lay, "mlp.fc2.weight", C, 4 * C);
            k->fc2_b = load1(m, lay, "mlp.fc2.bias", C);
        }
    }
}

static void load_decoders(struct fh_model *m)
{
    const char *suffix = "seg_model.decoder.psp.out_conv.0.weight";
    size_t ls = strlen(suffix);
    int i, j;

    for (i = 0; i < sf.n; i++) {
        const char *k = sf.t[i].name, *p;
        size_t lk = strlen(k);
        struct fh_decoder *d;
        char pre[512], key[600];
        const struct st_tensor *t;
        long C4, Cp, out;

        if (lk < ls || strcmp(k + lk - ls, suffix) != 0 ||
            !(p = strstr(k, "main_decoders.")))
            continue;
        if (m->ntasks == FH_MAX_TASKS)
            G_fatal_code(FHCL_EUNSUPPORTED,
                         _("More than %d tasks in the checkpoint"),
                         FH_MAX_TASKS);
        d = &m->dec[m->ntasks++];
        p += 14;
        snprintf(d->task, sizeof(d->task), "%.*s", (int)(strchr(p, '.') - p),
                 p);
        snprintf(pre, sizeof(pre), "%.*s", (int)(lk - ls), k);
        strcat(pre, "seg_model.");

        C4 = m->st[3].dim;
        t = st_find(&sf, k);
        out = t->shape[0];
        if (m->ntasks == 1)
            m->pyramid = (int)out;
        else if (out != m->pyramid)
            G_fatal_code(FHCL_EMODEL,
                         _("Task <%s>: pyramid of %ld channels, %d for the "
                           "first task"),
                         d->task, out, m->pyramid);
        Cp = C4 / 4;
        for (j = 0; j < 4; j++) {
            snprintf(key, sizeof(key), "%sdecoder.psp.blocks.%d.1.", pre, j);
            load_conv_bn(m, key, Cp, C4, 1, 0, &d->psp_w[j], &d->psp_b[j]);
        }
        snprintf(key, sizeof(key), "%sdecoder.psp.out_conv.", pre);
        load_conv_bn(m, key, m->pyramid, 2 * C4, 1, 0, &d->psp_out_w,
                     &d->psp_out_b);
        /* fpn_stages 0, 1, 2 take the 1/16, 1/8 and 1/4 maps; stage 3
         * (the empty 1/2 placeholder) has no weights and stage 4 (the
         * input image) is never called by smp 0.4.0's forward. */
        for (j = 0; j < 3; j++) {
            snprintf(key, sizeof(key), "%sdecoder.fpn_stages.%d.skip_conv.",
                     pre, j);
            load_conv_bn(m, key, m->pyramid, m->st[2 - j].dim, 1, 0,
                         &d->skip_w[j], &d->skip_b[j]);
        }
        snprintf(key, sizeof(key), "%sdecoder.fpn_bottleneck.0.weight", pre);
        t = st_find(&sf, key);
        if (!t || t->ndim != 4)
            G_fatal_code(FHCL_EMODEL,
                         _("Task <%s>: no UperNet bottleneck <%s>"), d->task,
                         key);
        if (t->shape[1] != 5L * m->pyramid)
            G_fatal_code(FHCL_EMODEL,
                         _("Task <%s>: bottleneck takes %ld channels, "
                           "expected %d"),
                         d->task, t->shape[1], 5 * m->pyramid);
        if (m->ntasks == 1)
            m->segch = (int)t->shape[0];
        snprintf(key, sizeof(key), "%sdecoder.fpn_bottleneck.", pre);
        load_conv_bn(m, key, m->segch, 5L * m->pyramid, 3, 1, &d->bott_w,
                     &d->bott_b);

        snprintf(key, sizeof(key), "%ssegmentation_head.0.weight", pre);
        t = st_find(&sf, key);
        if (!t || t->ndim != 4 || t->shape[1] != m->segch || t->shape[2] != 1)
            G_fatal_code(FHCL_EMODEL,
                         _("Task <%s>: unexpected segmentation head <%s>"),
                         d->task, key);
        d->ncls = (int)t->shape[0];
        if (d->ncls > MAX_CLASSES || d->ncls > 255)
            G_fatal_code(FHCL_EUNSUPPORTED,
                         _("Task <%s> has %d classes, at most %d supported"),
                         d->task, d->ncls, MAX_CLASSES);
        {
            long sh[4] = {d->ncls, m->segch, 1, 1};

            d->head_w = load(m, key, 4, sh, 1);
            d->head_b = load1(m, pre, "segmentation_head.0.bias", d->ncls);
        }
    }
    if (m->ntasks == 0) {
        if (key_ending("decoder.blocks.0.conv1.0.weight", "main_decoders.", 0))
            G_fatal_code(FHCL_EUNSUPPORTED,
                         _("Checkpoint <%s> has a UNet decoder; only "
                           "UperNet decoders are supported"),
                         sf.path);
        G_fatal_code(FHCL_EMODEL,
                     _("Checkpoint <%s> has no UperNet task decoder "
                       "(main_decoders.*.seg_model.decoder.psp)"),
                     sf.path);
    }
}

void fh_model_load(struct fh_model *m, struct ocl_backend *ocl,
                   const char *path)
{
    static const char *const kernels[] = {
        "layernorm",        "patch4_im2col",    "win_gather",
        "win_scatter_add",  "win_attn",         "win_attn_cpu",
        "patch_merge",      "adaptive_avgpool", "resize_bilinear",
        "resize_bilinear2", "im2col3x3_cat5",   "head_out",
        "layernorm_cpu",    "conv3x3_cat5"};
    cl_kernel *dst[] = {&m->k_ln,      &m->k_im2col4, &m->k_gather,
                        &m->k_scatter, &m->k_attn,    &m->k_attn_cpu,
                        &m->k_merge,   &m->k_pool,    &m->k_resize,
                        &m->k_resize2, &m->k_im2col3, &m->k_head,
                        &m->k_ln_cpu,  &m->k_conv3};
    unsigned i;
    int s;

    memset(m, 0, sizeof(*m));
    m->ocl = ocl;
    loaded_bytes = 0;
    sfp = &m->ckpt;
    st_open(&m->ckpt, path);
    m->ckpt_open = 1;
    progress_begin(PG_LOAD, sf.size / 1073741824.0);
    load_encoder(m);
    load_decoders(m);
    progress_end();
    st_close(&m->ckpt);
    m->ckpt_open = 0;
    sfp = NULL;

    m->k_gemm = ocl_kernel(ocl, "gemm");
    m->k_gemm_big = ocl_kernel(ocl, "gemm_big");
    m->k_gemm_t = ocl_kernel(ocl, "gemm_cpu_t");
    m->k_gemm_n = ocl_kernel(ocl, "gemm_cpu_n");
    if (ocl->fp16w) {
        m->k_gemm_h = ocl_kernel_h(ocl, "gemm");
        m->k_gemm_big_h = ocl_kernel_h(ocl, "gemm_big");
        m->k_gemm_t_h = ocl_kernel_h(ocl, "gemm_cpu_t");
        m->k_gemm_n_h = ocl_kernel_h(ocl, "gemm_cpu_n");
        m->k_conv3_h = ocl_kernel_h(ocl, "conv3x3_cat5");
    }
    for (i = 0; i < sizeof(kernels) / sizeof(kernels[0]); i++)
        *dst[i] = ocl_kernel(ocl, kernels[i]);

    G_message(_("Model: Swin (embed %d, depths %d-%d-%d-%d, window %d, %d "
                "input channels, modality %s) + UperNet (pyramid %d, %d), "
                "%.0f MiB on the device"),
              m->embed, m->st[0].depth, m->st[1].depth, m->st[2].depth,
              m->st[3].depth, m->window, m->in_ch, m->modality, m->pyramid,
              m->segch, loaded_bytes / 1048576.0);
    for (s = 0; s < m->ntasks; s++)
        G_message(_("Task %s: %d classes"), m->dec[s].task, m->dec[s].ncls);
}

/* ---------------------------------------------------------------------
 * Per-tile buffers. */

int fh_model_min_tile(const struct fh_model *m)
{
    int S = 32;

    while (S / 32 <= m->window)
        S += 32;
    return S;
}

/* Sizes, in floats, of the buffers for tiles of side S. */
struct sizes {
    size_t Xln, Xw, qkv, hid, f[4], cat, psp, s0, s1, P, col, bott, logits;
    int col_rows;
};

static struct sizes tile_sizes(const struct fh_model *m, int S)
{
    struct sizes z;
    int s, ws = m->window, maxcls = 0;

    memset(&z, 0, sizeof(z));
    for (s = 0; s < 4; s++) {
        const size_t h = (size_t)S >> (s + 2), C = m->st[s].dim;
        const size_t hp = (h + ws - 1) / ws * ws;

        z.f[s] = h * h * C;
        if (h * h * C > z.Xln)
            z.Xln = h * h * C;
        if (hp * hp * C > z.Xw)
            z.Xw = hp * hp * C;
        if (hp * hp * 3 * C > z.qkv)
            z.qkv = hp * hp * 3 * C;
        if (h * h * 4 * C > z.hid)
            z.hid = h * h * 4 * C;
    }
    /* The patch embedding im2col lives in hid. */
    if ((size_t)(S / 4) * (S / 4) * m->in_ch * 16 > z.hid)
        z.hid = (size_t)(S / 4) * (S / 4) * m->in_ch * 16;
    {
        const size_t h1 = S / 4, h2 = S / 8, h3 = S / 16, h4 = S / 32;
        const size_t P = m->pyramid, K = 45 * P;

        z.cat = h4 * h4 * 2 * m->st[3].dim;
        z.psp = h4 * h4 * P;
        z.s0 = h3 * h3 * P;
        z.s1 = h2 * h2 * P;
        z.P = h1 * h1 * P;
        z.col_rows = (int)(COL_BYTES / (K * 4 * h1));
        if (z.col_rows < 1)
            z.col_rows = 1;
        if ((size_t)z.col_rows > h1)
            z.col_rows = (int)h1;
        /* Only the CPU profile goes through an im2col buffer; GPUs run
         * the implicit-GEMM convolution. */
        z.col = m->ocl->arch == OCL_ARCH_CPU ? (size_t)z.col_rows * h1 * K : 1;
        z.bott = h1 * h1 * m->segch;
        for (s = 0; s < m->ntasks; s++)
            if (m->dec[s].ncls > maxcls)
                maxcls = m->dec[s].ncls;
        z.logits = h1 * h1 * maxcls;
    }
    return z;
}

double fh_model_tile_bytes(const struct fh_model *m, int S)
{
    struct sizes z = tile_sizes(m, S);

    return 4.0 * ((double)m->in_ch * S * S + z.Xln + 2.0 * z.Xw + z.qkv +
                  z.hid + z.f[0] + z.f[1] + z.f[2] + z.f[3] + z.cat + z.psp +
                  z.s0 + z.s1 + 5.0 * z.P + z.col + z.bott + z.logits);
}

/* Release the per-tile buffers. */
static void release_tile(struct fh_model *m)
{
    cl_mem *bufs[] = {&m->img,  &m->f[0],  &m->f[1], &m->f[2],  &m->f[3],
                      &m->Xln,  &m->Xw,    &m->attn, &m->qkv,   &m->hid,
                      &m->pool, &m->pconv, &m->cat,  &m->psp,   &m->s0,
                      &m->s1,   &m->P[0],  &m->P[1], &m->P[2],  &m->P[3],
                      &m->P[4], &m->col,   &m->bott, &m->logits};
    unsigned j;

    for (j = 0; j < sizeof(bufs) / sizeof(bufs[0]); j++)
        ocl_release(m->ocl, bufs[j]);
    m->S = 0;
}

void fh_model_alloc(struct fh_model *m, int S)
{
    struct sizes z;
    struct ocl_backend *ocl = m->ocl;
    cl_ulong lmem = 0;
    int s;

    if (S % 32 || S < fh_model_min_tile(m))
        G_fatal_code(FHCL_EINVAL,
                     _("Tile size %d: must be a multiple of 32 and at least "
                       "%d for window %d"),
                     S, fh_model_min_tile(m), m->window);
    if (S == m->S)
        return;
    release_tile(m);
    m->S = S;
    for (s = 0; s < 4; s++)
        m->hs[s] = S >> (s + 2);
    z = tile_sizes(m, S);
    m->col_rows = z.col_rows;
    m->img = ocl_alloc(ocl, (size_t)m->in_ch * S * S * 4, "img");
    for (s = 0; s < 4; s++)
        m->f[s] = ocl_alloc(ocl, z.f[s] * 4, "features");
    m->Xln = ocl_alloc(ocl, z.Xln * 4, "Xln");
    m->Xw = ocl_alloc(ocl, z.Xw * 4, "Xw");
    m->attn = ocl_alloc(ocl, z.Xw * 4, "attn");
    m->qkv = ocl_alloc(ocl, z.qkv * 4, "qkv");
    m->hid = ocl_alloc(ocl, z.hid * 4, "hid");
    m->pool = ocl_alloc(ocl, 36 * (size_t)m->st[3].dim * 4, "pool");
    m->pconv = ocl_alloc(ocl, 36 * (size_t)m->st[3].dim * 4, "pconv");
    m->cat = ocl_alloc(ocl, z.cat * 4, "cat");
    m->psp = ocl_alloc(ocl, z.psp * 4, "psp");
    m->s0 = ocl_alloc(ocl, z.s0 * 4, "fpn 1/16");
    m->s1 = ocl_alloc(ocl, z.s1 * 4, "fpn 1/8");
    for (s = 0; s < 5; s++)
        m->P[s] = ocl_alloc(ocl, z.P * 4, "fpn 1/4");
    m->col = ocl_alloc(ocl, z.col * 4, "bottleneck im2col");
    m->bott = ocl_alloc(ocl, z.bott * 4, "bottleneck");
    m->logits = ocl_alloc(ocl, z.logits * 4, "logits");

    clGetDeviceInfo(ocl->device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem,
                    NULL);
    m->attn_local = ocl->arch != OCL_ARCH_CPU &&
                    (cl_ulong)2 * m->window * m->window * HEAD_DIM * 4 <= lmem;
    G_verbose_message(_("Tiles of %d x %d: %.0f MiB of device buffers, window "
                        "attention %s, bottleneck %s"),
                      S, S, fh_model_tile_bytes(m, S) / 1048576.0,
                      m->attn_local ? "in local memory" : "through the cache",
                      ocl->arch == OCL_ARCH_CPU ? "through im2col"
                                                : "as an implicit GEMM");
}

/* ---------------------------------------------------------------------
 * Encoder. */

static void swin_block(struct fh_model *m, int s, int b)
{
    struct fh_stage *st = &m->st[s];
    struct fh_block *k = &st->blocks[b];
    const int H = m->hs[s], C = st->dim, heads = st->heads;
    const int ws = m->window, N = ws * ws;
    const int shift = (b % 2 == 1 && H > ws) ? ws / 2 : 0;
    const int nW = (H + ws - 1) / ws, Hp = nW * ws;
    const long T = (long)H * H, rows = (long)nW * nW * N;
    cl_mem X = m->f[s];
    cl_int cH = H, cC = C, cws = ws, cshift = shift, cnWx = nW, cHp = Hp,
           cheads = heads;
    cl_long crows = rows;
    cl_float scale = 1.0f / sqrtf((float)HEAD_DIM);
    cl_kernel kk;

    /* X += proj(attn(window(norm1(X)))). */
    layernorm(m, T, C, X, m->Xln, k->ln1_w, k->ln1_b);
    kk = m->k_gather;
    SETARG(kk, 0, m->Xln);
    SETARG(kk, 1, m->Xw);
    SETARG(kk, 2, cH);
    SETARG(kk, 3, cH);
    SETARG(kk, 4, cC);
    SETARG(kk, 5, cws);
    SETARG(kk, 6, cshift);
    SETARG(kk, 7, cnWx);
    SETARG(kk, 8, crows);
    pending_bytes = 4.0 * (T + rows) * C;
    run1d(m, kk, (size_t)rows * C / 4, "win_gather");

    linear(m, rows, C, 3 * C, m->Xw, k->qkv_w, k->qkv_b, m->qkv, 0, 3 * C, NULL,
           ACT_NONE);

    kk = m->attn_local ? m->k_attn : m->k_attn_cpu;
    SETARG(kk, 0, m->qkv);
    SETARG(kk, 1, m->attn);
    SETARG(kk, 2, k->table);
    SETARG(kk, 3, cC);
    SETARG(kk, 4, cheads);
    SETARG(kk, 5, cws);
    SETARG(kk, 6, cshift);
    SETARG(kk, 7, cHp);
    SETARG(kk, 8, cHp);
    SETARG(kk, 9, cnWx);
    SETARG(kk, 10, scale);
    pending_flops = 4.0 * rows * N * C;
    pending_bytes = 4.0 * rows * 4 * C;
    if (m->attn_local) {
        size_t l = (size_t)(N + 31) / 32 * 32;
        size_t g[2] = {(size_t)nW * nW * l, (size_t)heads};
        size_t lw[2] = {l, 1};

        ocl_setarg(m->ocl, kk, 11, (size_t)N * HEAD_DIM * 4, NULL,
                   "win_attn Ks");
        ocl_setarg(m->ocl, kk, 12, (size_t)N * HEAD_DIM * 4, NULL,
                   "win_attn Vs");
        run(m, kk, 2, g, lw, "win_attn");
    }
    else {
        size_t g[3] = {(size_t)N, (size_t)nW * nW, (size_t)heads};

        run(m, kk, 3, g, NULL, "win_attn_cpu");
    }

    linear(m, rows, C, C, m->attn, k->proj_w, k->proj_b, m->Xw, 0, C, NULL,
           ACT_NONE);

    kk = m->k_scatter;
    SETARG(kk, 0, X);
    SETARG(kk, 1, m->Xw);
    SETARG(kk, 2, cH);
    SETARG(kk, 3, cH);
    SETARG(kk, 4, cC);
    SETARG(kk, 5, cws);
    SETARG(kk, 6, cshift);
    SETARG(kk, 7, cnWx);
    pending_bytes = 12.0 * T * C;
    run1d(m, kk, (size_t)T * C / 4, "win_scatter_add");

    /* X += fc2(gelu(fc1(norm2(X)))). */
    layernorm(m, T, C, X, m->Xln, k->ln2_w, k->ln2_b);
    linear(m, T, C, 4 * C, m->Xln, k->fc1_w, k->fc1_b, m->hid, 0, 4 * C, NULL,
           ACT_GELU);
    linear(m, T, 4 * C, C, m->hid, k->fc2_w, k->fc2_b, X, 0, C, X, ACT_NONE);
}

void fh_model_encode(struct fh_model *m, const float *img)
{
    const int S = m->S, C = m->in_ch;
    const long T0 = (long)m->hs[0] * m->hs[0];
    cl_int cC = C, cS = S;
    cl_kernel k;
    int s, b;

    ocl_write(m->ocl, m->img, 0, img, (size_t)C * S * S * sizeof(float));

    /* Patch embedding: 4 x 4 convolution with stride 4, then LayerNorm. */
    k = m->k_im2col4;
    SETARG(k, 0, m->img);
    SETARG(k, 1, m->hid);
    SETARG(k, 2, cC);
    SETARG(k, 3, cS);
    pending_bytes = 8.0 * C * S * S;
    run1d(m, k, (size_t)T0 * C * 16, "patch4_im2col");
    linear(m, T0, C * 16, m->embed, m->hid, m->patch_w, m->patch_b, m->f[0], 0,
           m->embed, NULL, ACT_NONE);
    layernorm(m, T0, m->embed, m->f[0], m->f[0], m->patch_ln_w, m->patch_ln_b);

    for (s = 0; s < 4; s++) {
        if (s > 0) {
            /* Patch merging: 2 x 2 gather, LayerNorm(4C), Linear to 2C. */
            const int Hs = m->hs[s - 1], Cs = m->st[s - 1].dim;
            const long T = (long)m->hs[s] * m->hs[s];
            cl_int cH = Hs, cCs = Cs;

            k = m->k_merge;
            SETARG(k, 0, m->f[s - 1]);
            SETARG(k, 1, m->hid);
            SETARG(k, 2, cH);
            SETARG(k, 3, cH);
            SETARG(k, 4, cCs);
            pending_bytes = 8.0 * Hs * Hs * Cs;
            run1d(m, k, (size_t)T * Cs, "patch_merge");
            layernorm(m, T, 4 * Cs, m->hid, m->hid, m->st[s].merge_ln_w,
                      m->st[s].merge_ln_b);
            linear(m, T, 4 * Cs, 2 * Cs, m->hid, m->st[s].merge_w, NULL,
                   m->f[s], 0, 2 * Cs, NULL, ACT_NONE);
        }
        for (b = 0; b < m->st[s].depth; b++)
            swin_block(m, s, b);
    }
}

/* ---------------------------------------------------------------------
 * Decoder. */

static void resize(struct fh_model *m, cl_mem src, int h, cl_mem dst, int H,
                   int C, int ldd, int doff, int align)
{
    cl_kernel k = m->k_resize;
    cl_int ch = h, cH = H, cC = C, cld = ldd, coff = doff, cal = align;

    SETARG(k, 0, src);
    SETARG(k, 1, ch);
    SETARG(k, 2, ch);
    SETARG(k, 3, dst);
    SETARG(k, 4, cH);
    SETARG(k, 5, cH);
    SETARG(k, 6, cC);
    SETARG(k, 7, cld);
    SETARG(k, 8, coff);
    SETARG(k, 9, cal);
    pending_bytes = 4.0 * ((double)h * h + (double)H * H) * C;
    run1d(m, k, (size_t)H * H * C / 4, "resize_bilinear");
}

void fh_model_decode(struct fh_model *m, int t)
{
    static const int sizes[4] = {1, 2, 3, 6};
    struct fh_decoder *d = &m->dec[t];
    const int h1 = m->hs[0], h2 = m->hs[1], h3 = m->hs[2], h4 = m->hs[3];
    const int C4 = m->st[3].dim, Cp = C4 / 4, P = m->pyramid, K = 45 * P;
    const long T1 = (long)h1 * h1, T4 = (long)h4 * h4;
    cl_kernel k;
    int j, r;

    /* PSP module on the 1/32 map: [x, up(pool_s(x)) for s in 1, 2, 3, 6]
     * concatenated, then a 1 x 1 Conv2dReLU to the pyramid width. */
    resize(m, m->f[3], h4, m->cat, h4, C4, 2 * C4, 0, 0);
    for (j = 0; j < 4; j++) {
        cl_int ch = h4, cC = C4, cs = sizes[j];

        k = m->k_pool;
        SETARG(k, 0, m->f[3]);
        SETARG(k, 1, m->pool);
        SETARG(k, 2, ch);
        SETARG(k, 3, ch);
        SETARG(k, 4, cC);
        SETARG(k, 5, cs);
        pending_bytes = 4.0 * T4 * C4;
        run1d(m, k, (size_t)sizes[j] * sizes[j] * C4, "adaptive_avgpool");
        linear(m, (long)sizes[j] * sizes[j], C4, Cp, m->pool, d->psp_w[j],
               d->psp_b[j], m->pconv, 0, Cp, NULL, ACT_RELU);
        resize(m, m->pconv, sizes[j], m->cat, h4, Cp, 2 * C4, C4 + j * Cp, 0);
    }
    linear(m, T4, 2 * C4, P, m->cat, d->psp_out_w, d->psp_out_b, m->psp, 0, P,
           NULL, ACT_RELU);

    /* FPN: x = up(x) + Conv2dReLU(skip) at 1/16, 1/8 and 1/4; the 1/4
     * result is P[3]. */
    resize(m, m->psp, h4, m->s0, h3, P, P, 0, 0);
    linear(m, (long)h3 * h3, m->st[2].dim, P, m->f[2], d->skip_w[0],
           d->skip_b[0], m->s0, 0, P, m->s0, ACT_RELU);
    resize(m, m->s0, h3, m->s1, h2, P, P, 0, 0);
    linear(m, (long)h2 * h2, m->st[1].dim, P, m->f[1], d->skip_w[1],
           d->skip_b[1], m->s1, 0, P, m->s1, ACT_RELU);
    resize(m, m->s1, h2, m->P[3], h1, P, P, 0, 0);
    linear(m, T1, m->st[0].dim, P, m->f[0], d->skip_w[2], d->skip_b[2], m->P[3],
           0, P, m->P[3], ACT_RELU);

    /* All pyramid levels at 1/4. The placeholder stage resizes the 1/4
     * map to 1/2, and the 1/2 map comes back to 1/4: both in one pass. */
    resize(m, m->psp, h4, m->P[0], h1, P, P, 0, 0);
    resize(m, m->s0, h3, m->P[1], h1, P, P, 0, 0);
    resize(m, m->s1, h2, m->P[2], h1, P, P, 0, 0);
    {
        cl_int ch = h1, cH2 = 2 * h1, cC = P;

        k = m->k_resize2;
        SETARG(k, 0, m->P[3]);
        SETARG(k, 1, ch);
        SETARG(k, 2, ch);
        SETARG(k, 3, cH2);
        SETARG(k, 4, cH2);
        SETARG(k, 5, m->P[4]);
        SETARG(k, 6, ch);
        SETARG(k, 7, ch);
        SETARG(k, 8, cC);
        pending_bytes = 8.0 * T1 * P;
        run1d(m, k, (size_t)T1 * P / 4, "resize_bilinear2");
    }

    /* fpn_bottleneck: 3 x 3 Conv2dReLU over the 5 levels. GPUs run it as
     * an implicit GEMM; the CPU profile goes through an im2col buffer in
     * chunks of output rows (local-memory kernels are slow on PoCL). */
    if (m->ocl->arch != OCL_ARCH_CPU) {
        const int half = m->ocl->fp16w && ocl_is_half(m->ocl, d->bott_w);
        cl_int cCs = P, ch = h1, cN = m->segch, cact = ACT_RELU;
        size_t g[2] = {(size_t)(m->segch + 63) / 64 * 16,
                       (size_t)(T1 + 127) / 128 * 16};
        size_t l[2] = {16, 16};

        k = half ? m->k_conv3_h : m->k_conv3;
        for (j = 0; j < 5; j++)
            SETARG(k, j, m->P[j]);
        SETARG(k, 5, cCs);
        SETARG(k, 6, ch);
        SETARG(k, 7, ch);
        SETARG(k, 8, cN);
        SETARG(k, 9, d->bott_w);
        SETARG(k, 10, d->bott_b);
        SETARG(k, 11, m->bott);
        SETARG(k, 12, cact);
        pending_flops = 2.0 * T1 * m->segch * K;
        pending_bytes = 4.0 * T1 * (5.0 * P + m->segch) +
                        (double)K * m->segch * (half ? 2 : 4);
        run(m, k, 2, g, l, "conv3x3_cat5");
    }
    else
        for (r = 0; r < h1; r += m->col_rows) {
            const int nr = r + m->col_rows <= h1 ? m->col_rows : h1 - r;
            cl_int cCs = P, ch = h1, cr = r, cnr = nr;

            k = m->k_im2col3;
            for (j = 0; j < 5; j++)
                SETARG(k, j, m->P[j]);
            SETARG(k, 5, cCs);
            SETARG(k, 6, ch);
            SETARG(k, 7, ch);
            SETARG(k, 8, cr);
            SETARG(k, 9, cnr);
            SETARG(k, 10, m->col);
            pending_bytes = 8.0 * nr * h1 * K;
            run1d(m, k, (size_t)nr * h1 * K / 4, "im2col3x3_cat5");
            gemm(m, nr * h1, m->segch, K, mat(m->col, 0, K),
                 mat(d->bott_w, 0, K), 1,
                 mat(m->bott, (long)r * h1 * m->segch, m->segch), d->bott_b,
                 NULL, ACT_RELU);
        }

    /* Segmentation head 1 x 1 convolution, at 1/4 (the x4 upsampling is
     * done by fh_model_output). */
    linear(m, T1, m->segch, d->ncls, m->bott, d->head_w, d->head_b, m->logits,
           0, d->ncls, NULL, ACT_NONE);
}

void fh_model_output(struct fh_model *m, int t, int y0, int x0, int n, int mode,
                     unsigned char *out)
{
    cl_kernel k = m->k_head;
    cl_int ch = m->hs[0], cn = m->dec[t].ncls, cS = m->S, cy = y0, cx = x0,
           cnn = n, cmode = mode;
    const size_t bytes = (size_t)n * n * (mode ? m->dec[t].ncls : 1);
    cl_mem o = ocl_alloc(m->ocl, bytes, "output");

    SETARG(k, 0, m->logits);
    SETARG(k, 1, ch);
    SETARG(k, 2, ch);
    SETARG(k, 3, cn);
    SETARG(k, 4, cS);
    SETARG(k, 5, cy);
    SETARG(k, 6, cx);
    SETARG(k, 7, cnn);
    SETARG(k, 8, o);
    SETARG(k, 9, cmode);
    pending_bytes = (double)n * n * (16.0 * cn + (mode ? cn : 1));
    run1d(m, k, (size_t)n * n, "head_out");
    ocl_read(m->ocl, o, 0, out, bytes);
    ocl_release(m->ocl, &o);
}

void fh_model_dump(struct fh_model *m, const char *path)
{
    char names[4 + FH_MAX_TASKS][160];
    const char *np[4 + FH_MAX_TASKS] = {NULL};
    int nd[4 + FH_MAX_TASKS] = {0};
    long shapes[4 + FH_MAX_TASKS][ST_MAX_DIMS];
    struct st_writer w;
    int s, n = 4 + m->ntasks;
    float *h;
    size_t cnt;

    for (s = 0; s < n; s++) {
        int hh = s < 4 ? m->hs[s] : m->hs[0];

        if (s < 4)
            snprintf(names[s], sizeof(names[s]), "features.%d", s);
        else
            snprintf(names[s], sizeof(names[s]), "logits.%s",
                     m->dec[s - 4].task);
        np[s] = names[s];
        nd[s] = 3;
        shapes[s][0] = hh;
        shapes[s][1] = hh;
        shapes[s][2] = s < 4 ? m->st[s].dim : m->dec[s - 4].ncls;
    }
    st_write_begin(&w, path, n, np, nd, (const long(*)[ST_MAX_DIMS])shapes, 0,
                   NULL, NULL);
    for (s = 0; s < n; s++) {
        cnt = (size_t)shapes[s][0] * shapes[s][1] * shapes[s][2];
        h = G_malloc(cnt * sizeof(float));
        if (s >= 4)
            fh_model_decode(m, s - 4);
        ocl_read(m->ocl, s < 4 ? m->f[s] : m->logits, 0, h,
                 cnt * sizeof(float));
        st_write_f32(&w, s, 0, cnt, h);
        G_free(h);
    }
    st_write_end(&w);
}

void fh_model_free(struct fh_model *m)
{
    int s, b, j;

    for (s = 0; s < 4; s++) {
        struct fh_stage *st = &m->st[s];

        ocl_release(m->ocl, &st->merge_ln_w);
        ocl_release(m->ocl, &st->merge_ln_b);
        ocl_release(m->ocl, &st->merge_w);
        for (b = 0; b < st->depth; b++) {
            struct fh_block *k = &st->blocks[b];
            cl_mem *bufs[] = {&k->ln1_w, &k->ln1_b,  &k->qkv_w,  &k->qkv_b,
                              &k->table, &k->proj_w, &k->proj_b, &k->ln2_w,
                              &k->ln2_b, &k->fc1_w,  &k->fc1_b,  &k->fc2_w,
                              &k->fc2_b};

            for (j = 0; j < 13; j++)
                ocl_release(m->ocl, bufs[j]);
        }
    }
    for (s = 0; s < m->ntasks; s++) {
        struct fh_decoder *d = &m->dec[s];

        for (j = 0; j < 4; j++) {
            ocl_release(m->ocl, &d->psp_w[j]);
            ocl_release(m->ocl, &d->psp_b[j]);
        }
        for (j = 0; j < 3; j++) {
            ocl_release(m->ocl, &d->skip_w[j]);
            ocl_release(m->ocl, &d->skip_b[j]);
        }
        ocl_release(m->ocl, &d->psp_out_w);
        ocl_release(m->ocl, &d->psp_out_b);
        ocl_release(m->ocl, &d->bott_w);
        ocl_release(m->ocl, &d->bott_b);
        ocl_release(m->ocl, &d->head_w);
        ocl_release(m->ocl, &d->head_b);
    }
    release_tile(m);
    ocl_release(m->ocl, &m->patch_w);
    ocl_release(m->ocl, &m->patch_b);
    ocl_release(m->ocl, &m->patch_ln_w);
    ocl_release(m->ocl, &m->patch_ln_b);
    if (m->ckpt_open) {
        st_close(&m->ckpt);
        m->ckpt_open = 0;
    }
    {
        cl_kernel ks[] = {
            m->k_gemm,   m->k_gemm_big,   m->k_gemm_t,   m->k_gemm_n,
            m->k_gemm_h, m->k_gemm_big_h, m->k_gemm_t_h, m->k_gemm_n_h,
            m->k_ln,     m->k_im2col4,    m->k_gather,   m->k_scatter,
            m->k_attn,   m->k_attn_cpu,   m->k_merge,    m->k_pool,
            m->k_resize, m->k_resize2,    m->k_im2col3,  m->k_head,
            m->k_ln_cpu, m->k_conv3,      m->k_conv3_h};

        for (j = 0; j < (int)(sizeof(ks) / sizeof(ks[0])); j++)
            if (ks[j])
                clReleaseKernel(ks[j]);
    }
}

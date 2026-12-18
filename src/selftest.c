/*
 * MODULE:     libflairhubcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Validation entry points: one normalised tile from a
 *             safetensors file, and the installation self-test against
 *             golden PyTorch logits.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"
#include "models.h"
#include "safetensors.h"
#include "util.h"

#ifndef FHCL_SELFTEST_DIR
#define FHCL_SELFTEST_DIR "/usr/share/flairhubcl/selftest"
#endif

/* The internals of a loaded model (api.c). */
struct fh_model *fhcl__model_internal(fhcl_model *m);
struct fhcl_rt *fhcl__model_rt(fhcl_model *m);

/* Read tensor "x" (C, S, S) of a safetensors file. */
static float *read_x(const char *path, int in_ch, int *S)
{
    struct st_file f;
    const struct st_tensor *t;
    float *x;

    st_open(&f, path);
    t = st_find(&f, "x");
    if (!t || t->ndim != 3 || t->shape[0] != in_ch ||
        t->shape[1] != t->shape[2])
        G_fatal_code(FHCL_EINVAL,
                     _("<%s> needs a tensor \"x\" of shape (%d, S, S)"), path,
                     in_ch);
    *S = (int)t->shape[1];
    x = G_malloc(st_numel(t) * sizeof(float));
    st_read_f32(&f, t, 0, st_numel(t), x);
    st_close(&f);
    return x;
}

int fhcl_test_tile(fhcl_model *mm, const char *input, const char *output,
                   char *err, size_t errlen)
{
    struct rt_frame fr;
    struct fh_model *m;
    float *x;
    int S;

    if (!mm || !input || !output)
        return rt_error(FHCL_EINVAL, err, errlen, "Missing argument");
    m = fhcl__model_internal(mm);
    RT_ENTER(fr, fhcl__model_rt(mm)) return rt_fail(&fr, err, errlen);
    rt_stage("test tile");
    x = read_x(input, m->in_ch, &S);
    fh_model_alloc(m, S);
    fh_model_encode(m, x);
    fh_model_dump(m, output);
    G_free(x);
    progress_finish();
    rt_leave(&fr);
    return FHCL_OK;
}

/* Compare the logits of every task with the golden ones; returns 1 when
 * they pass. */
static int check_model(fhcl_model *mm, const char *golden, int fp16, FILE *out,
                       const char *repo)
{
    struct fh_model *m = fhcl__model_internal(mm);
    struct st_file f;
    float *x;
    int S, t, ok = 1;

    x = read_x(golden, m->in_ch, &S);
    fh_model_alloc(m, S);
    fh_model_encode(m, x);
    G_free(x);
    st_open(&f, golden);
    for (t = 0; t < m->ntasks; t++) {
        char key[160];
        const struct st_tensor *ref;
        const int h = m->hs[0], C = m->dec[t].ncls;
        const size_t n = (size_t)h * h * C;
        float *a, *b;
        double num = 0, den = 0, rel;
        long agree = 0;
        size_t p;
        int c;

        snprintf(key, sizeof(key), "logits.%s", m->dec[t].task);
        ref = st_find(&f, key);
        if (!ref || ref->ndim != 3 || ref->shape[0] != h ||
            ref->shape[1] != h || ref->shape[2] != C)
            G_fatal_code(FHCL_EINVAL,
                         _("<%s> has no tensor <%s> of shape (%d, %d, %d)"),
                         golden, key, h, h, C);
        a = G_malloc(n * sizeof(float));
        b = G_malloc(n * sizeof(float));
        st_read_f32(&f, ref, 0, n, b);
        fh_model_decode(m, t);
        ocl_read(m->ocl, m->logits, 0, a, n * sizeof(float));
        for (p = 0; p < n; p++) {
            num += ((double)a[p] - b[p]) * ((double)a[p] - b[p]);
            den += (double)b[p] * b[p];
        }
        for (p = 0; p < (size_t)h * h; p++) {
            int ia = 0, ib = 0;

            for (c = 1; c < C; c++) {
                if (a[p * C + c] > a[p * C + ia])
                    ia = c;
                if (b[p * C + c] > b[p * C + ib])
                    ib = c;
            }
            agree += ia == ib;
        }
        rel = den > 0 ? sqrt(num / den) : sqrt(num);
        {
            const double pc = 100.0 * agree / ((double)h * h);
            const int pass =
                rel <= (fp16 ? 2e-2 : 1e-4) && pc >= (fp16 ? 99.5 : 99.9);

            if (out)
                fprintf(out,
                        "%-40s %-22s rel L2 %.2e  agreement %8.4f %%  %s\n",
                        repo, m->dec[t].task, rel, pc, pass ? "ok" : "FAILED");
            ok &= pass;
        }
        G_free(a);
        G_free(b);
    }
    st_close(&f);
    return ok;
}

/* Run one golden file: 1 passed, 0 failed, -1 skipped (no weights). */
static int run_one(fhcl_ctx *ctx, const char *repo, const char *gpath,
                   const char *models_dir, int fp16, FILE *out)
{
    fhcl_model_options mo;
    char msg[512], weights[1024];
    struct rt_frame fr;
    fhcl_model *mm;
    int ok;

    if (fhcl_weights_status(repo, models_dir, weights, sizeof(weights)) != 1) {
        if (out)
            fprintf(out,
                    "%-40s skipped: weights not downloaded (flairhubcl "
                    "fetch %s)\n",
                    repo, repo);
        return -1;
    }
    fhcl_model_options_default(&mo);
    mo.models_dir = models_dir;
    mo.download = 0;
    mm = fhcl_model_load(ctx, repo, &mo, msg, sizeof(msg));
    if (!mm) {
        if (out)
            fprintf(out, "%-40s FAILED: %s\n", repo, msg);
        return 0;
    }
    RT_ENTER(fr, fhcl__model_rt(mm))
    {
        rt_fail(&fr, msg, sizeof(msg));
        if (out)
            fprintf(out, "%-40s FAILED: %s\n", repo, msg);
        fhcl_model_free(mm);
        return 0;
    }
    ok = check_model(mm, gpath, fp16, out, repo);
    rt_leave(&fr);
    fhcl_model_free(mm);
    return ok;
}

int fhcl_selftest(fhcl_ctx *ctx, const char *golden, const char *models_dir,
                  FILE *out, char *err, size_t errlen)
{
    const char *dir = golden && *golden ? golden
                      : getenv("FLAIRHUBCL_SELFTEST_DIR") &&
                              *getenv("FLAIRHUBCL_SELFTEST_DIR")
                          ? getenv("FLAIRHUBCL_SELFTEST_DIR")
                          : FHCL_SELFTEST_DIR;
    struct dirent *e;
    int failed = 0, ran = 0, fp16;
    DIR *d;

    if (!ctx)
        return rt_error(FHCL_EINVAL, err, errlen, "No context");
    fp16 = fhcl_ctx_precision(ctx) == FHCL_PRECISION_FP16;
    d = opendir(dir);
    if (!d)
        return rt_error(FHCL_EIO, err, errlen,
                        "No golden tiles in <%s> (FLAIRHUBCL_SELFTEST_DIR)",
                        dir);
    while ((e = readdir(d))) {
        char repo[256], gpath[1500];
        size_t l = strlen(e->d_name);
        int r;

        if (l <= 12 || strcmp(e->d_name + l - 12, ".safetensors") != 0)
            continue;
        snprintf(repo, sizeof(repo), "%.*s", (int)(l - 12), e->d_name);
        snprintf(gpath, sizeof(gpath), "%s/%s", dir, e->d_name);
        r = run_one(ctx, repo, gpath, models_dir, fp16, out);
        if (r >= 0) {
            ran++;
            failed += r == 0;
        }
    }
    closedir(d);
    if (!ran)
        return rt_error(FHCL_EOFFLINE, err, errlen,
                        "No model of the golden tiles in <%s> is downloaded",
                        dir);
    return failed;
}

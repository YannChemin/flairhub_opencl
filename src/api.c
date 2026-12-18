/*
 * MODULE:     libflairhubcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Public API of libflairhubcl (include/flairhubcl.h): device
 *             contexts, model loading and fetching, images, tile and
 *             zonal inference. Progress also goes to MetaMonitor
 *             (https://github.com/YannChemin/MetaMonitor).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cpl_conv.h>
#include <cpl_string.h>
#include <gdal.h>
#include <ogr_srs_api.h>

#include "model.h"
#include "models.h"
#include "ocl_backend.h"
#include "progress.h"
#include "util.h"
#include "zonal.h"

struct fhcl_ctx {
    struct fhcl_rt rt;
    struct ocl_backend ocl;
};

struct fhcl_model {
    fhcl_ctx *ctx;
    struct fh_model m;
    char path[1024], repo[128];
    int card;
    fhcl_input input;
    char *names[FH_MAX_TASKS][FHCL_MAX_CLASSES]; /* Set by the caller. */
    int nnames[FH_MAX_TASKS];
};

struct fhcl_image {
    GDALDatasetH ds;
    char label[1024];
    int pixel_units; /* An array without geotransform. */
};

static pthread_once_t gdal_once = PTHREAD_ONCE_INIT;

static void gdal_init(void)
{
    GDALAllRegister();
}

const char *fhcl_version(void)
{
    return FHCL_VERSION;
}

int fhcl_abi_version(void)
{
    return FHCL_ABI_VERSION;
}

const char *fhcl_status_name(int code)
{
    switch (code) {
    case FHCL_OK:
        return "FHCL_OK";
    case FHCL_EINVAL:
        return "FHCL_EINVAL";
    case FHCL_ENOMEM:
        return "FHCL_ENOMEM";
    case FHCL_EIO:
        return "FHCL_EIO";
    case FHCL_EOPENCL:
        return "FHCL_EOPENCL";
    case FHCL_EMODEL:
        return "FHCL_EMODEL";
    case FHCL_EUNSUPPORTED:
        return "FHCL_EUNSUPPORTED";
    case FHCL_ENETWORK:
        return "FHCL_ENETWORK";
    case FHCL_EOFFLINE:
        return "FHCL_EOFFLINE";
    case FHCL_ECHECKSUM:
        return "FHCL_ECHECKSUM";
    default:
        return "FHCL_ERROR";
    }
}

/* ---------------------------------------------------------------------
 * Contexts. */

void fhcl_ctx_options_default(fhcl_ctx_options *o)
{
    memset(o, 0, sizeof(*o));
    o->profile = FHCL_PROFILE_AUTO;
    o->precision = FHCL_PRECISION_FP32;
    o->metamonitor = 1;
}

const char *fhcl_profile_name(fhcl_profile p)
{
    static const char *const names[] = {"auto", "cpu", "igpu", "dgpu", "egpu"};

    return p >= FHCL_PROFILE_AUTO && p <= FHCL_PROFILE_EGPU ? names[p] : "?";
}

int fhcl_profile_parse(const char *s)
{
    int p;

    for (p = FHCL_PROFILE_AUTO; s && p <= FHCL_PROFILE_EGPU; p++)
        if (strcmp(s, fhcl_profile_name(p)) == 0)
            return p;
    return -1;
}

int fhcl_precision_parse(const char *s)
{
    if (s && strcmp(s, "fp32") == 0)
        return FHCL_PRECISION_FP32;
    if (s && strcmp(s, "fp16") == 0)
        return FHCL_PRECISION_FP16;
    return -1;
}

fhcl_ctx *fhcl_ctx_create(const fhcl_ctx_options *options, char *err,
                          size_t errlen)
{
    fhcl_ctx_options d, *opt = &d;
    fhcl_ctx *volatile ctx;
    struct rt_frame fr;
    const char *device;

    if (options)
        d = *options;
    else
        fhcl_ctx_options_default(&d);
    if (opt->profile < FHCL_PROFILE_AUTO || opt->profile > FHCL_PROFILE_EGPU ||
        (opt->precision != FHCL_PRECISION_FP32 &&
         opt->precision != FHCL_PRECISION_FP16)) {
        rt_error(FHCL_EINVAL, err, errlen, "Invalid profile or precision");
        return NULL;
    }
    ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        rt_error(FHCL_ENOMEM, err, errlen, "Out of memory");
        return NULL;
    }
    rt_init(&ctx->rt, opt->verbose, opt->log, opt->progress, opt->user,
            opt->metamonitor, opt->slot_id, opt->slot_name);
    device = opt->device && *opt->device ? opt->device
             : getenv("FLAIRHUBCL_DEVICE") && *getenv("FLAIRHUBCL_DEVICE")
                 ? getenv("FLAIRHUBCL_DEVICE")
                 : "auto";
    RT_ENTER(fr, &ctx->rt)
    {
        rt_fail(&fr, err, errlen);
        ocl_free(&ctx->ocl);
        rt_close(&ctx->rt, 1);
        free(ctx);
        return NULL;
    }
    rt_stage("OpenCL build");
    progress_begin(PG_BUILD, 1);
    ocl_init(&ctx->ocl, device, opt->platform, fhcl_profile_name(opt->profile),
             opt->precision == FHCL_PRECISION_FP16 ? "fp16" : "fp32",
             opt->kernel_profile);
    progress_finish();
    rt_leave(&fr);
    return ctx;
}

void fhcl_ctx_destroy(fhcl_ctx *ctx)
{
    if (!ctx)
        return;
    ocl_free(&ctx->ocl);
    rt_close(&ctx->rt, 0);
    free(ctx);
}

const char *fhcl_ctx_device_name(const fhcl_ctx *ctx)
{
    return ctx->ocl.device_name;
}

const char *fhcl_ctx_platform_name(const fhcl_ctx *ctx)
{
    return ctx->ocl.platform_name;
}

fhcl_profile fhcl_ctx_profile(const fhcl_ctx *ctx)
{
    return (fhcl_profile)(ctx->ocl.arch + 1);
}

const char *fhcl_ctx_profile_reason(const fhcl_ctx *ctx)
{
    return ctx->ocl.reason;
}

fhcl_precision fhcl_ctx_precision(const fhcl_ctx *ctx)
{
    return ctx->ocl.fp16w ? FHCL_PRECISION_FP16 : FHCL_PRECISION_FP32;
}

double fhcl_ctx_global_mem(const fhcl_ctx *ctx)
{
    return (double)ctx->ocl.global_mem;
}

double fhcl_ctx_max_alloc(const fhcl_ctx *ctx)
{
    return (double)ctx->ocl.max_alloc;
}

int fhcl_list_devices(FILE *out, int json)
{
    return ocl_list(out, json);
}

void fhcl_print_kernel_profile(const fhcl_ctx *ctx, FILE *out)
{
    const struct ocl_backend *o = &ctx->ocl;
    int p;

    if (!o->profile) {
        fprintf(out, "Kernel profiling is off (kernel_profile option or "
                     "FLAIRHUBCL_PROFILE_KERNELS=1).\n");
        return;
    }
    for (p = 0; p < o->nprof; p++) {
        double sec = o->prof[p].wall_ms * 1e-3;

        if (o->prof[p].flops > 0.0 && sec > 0.0)
            fprintf(out,
                    "kernel %-18s %9.1f ms (wall %9.1f ms) %6ld calls "
                    "%8.1f GFLOP/s %7.1f GB/s %6.1f FLOP/B\n",
                    o->prof[p].what, o->prof[p].ms, o->prof[p].wall_ms,
                    o->prof[p].calls, o->prof[p].flops / sec * 1e-9,
                    o->prof[p].bytes / sec * 1e-9,
                    o->prof[p].bytes > 0 ? o->prof[p].flops / o->prof[p].bytes
                                         : 0.0);
        else
            fprintf(out,
                    "kernel %-18s %9.1f ms (wall %9.1f ms) %6ld calls "
                    "%27.1f GB/s\n",
                    o->prof[p].what, o->prof[p].ms, o->prof[p].wall_ms,
                    o->prof[p].calls,
                    sec > 0 ? o->prof[p].bytes / sec * 1e-9 : 0.0);
    }
}

/* ---------------------------------------------------------------------
 * Models. */

int fhcl_models_list(const fhcl_model_entry **list)
{
    if (list)
        *list = models_known;
    return models_nknown;
}

int fhcl_offline(void)
{
    return models_offline();
}

int fhcl_default_models_dir(char *buf, size_t len)
{
    static __thread struct fhcl_rt rt;
    struct rt_frame fr;
    char *d;

    rt_init(&rt, 0, NULL, NULL, NULL, 0, NULL, NULL);
    RT_ENTER(fr, &rt) return rt_fail(&fr, buf, len);
    d = models_dir(NULL);
    rt_leave(&fr);
    if (strlen(d) >= len) {
        free(d);
        return rt_error(FHCL_EINVAL, NULL, 0, "buffer too small");
    }
    strcpy(buf, d);
    free(d);
    return FHCL_OK;
}

int fhcl_weights_status(const char *name, const char *dir, char *path,
                        size_t pathlen)
{
    static __thread struct fhcl_rt rt;
    struct rt_frame fr;
    char *repo, *d, *p, *card;
    int present;

    if (!name)
        return rt_error(FHCL_EINVAL, NULL, 0, "No model name");
    rt_init(&rt, 0, NULL, NULL, NULL, 0, NULL, NULL);
    RT_ENTER(fr, &rt) return rt_fail(&fr, NULL, 0);
    repo = models_repo(name);
    if (!repo) {
        p = G_store(name);
        present = 1;
    }
    else {
        FILE *f;

        d = models_dir(dir);
        G_asprintf(&p, "%s/%s/%s.safetensors", d, repo, repo);
        G_asprintf(&card, "%s/%s/README.md", d, repo);
        present = (f = fopen(p, "rb")) != NULL;
        if (f)
            fclose(f);
        if (present && (f = fopen(card, "rb")) != NULL)
            fclose(f);
        else
            present = 0;
        G_free(card);
        G_free(d);
        G_free(repo);
    }
    rt_leave(&fr);
    if (path && pathlen)
        snprintf(path, pathlen, "%s", p);
    G_free(p);
    return present;
}

int fhcl_fetch(const char *name, const char *dir, int verbose,
               fhcl_progress_fn progress, void *user, char *path,
               size_t pathlen, char *err, size_t errlen)
{
    static __thread struct fhcl_rt rt;
    struct rt_frame fr;
    char *d, *p, *card;

    if (!name)
        return rt_error(FHCL_EINVAL, err, errlen, "No model name");
    /* The download writes its own slot (flairhubcl-download-<repo>). */
    rt_init(&rt, verbose, NULL, progress, user, 0, NULL, NULL);
    RT_ENTER(fr, &rt) return rt_fail(&fr, err, errlen);
    rt_stage("download");
    d = models_dir(dir);
    p = models_resolve(name, d, 1, &card);
    progress_finish();
    rt_leave(&fr);
    if (path && pathlen)
        snprintf(path, pathlen, "%s", p);
    free(p);
    free(card);
    free(d);
    return FHCL_OK;
}

void fhcl_model_options_default(fhcl_model_options *o)
{
    memset(o, 0, sizeof(*o));
    o->download = 1;
}

static void check_input(const struct fhcl_model *m, const fhcl_input *in)
{
    int i;

    if (in->nch != m->m.in_ch)
        G_fatal_code(FHCL_EINVAL,
                     _("The model takes %d input channels, %d given"),
                     m->m.in_ch, in->nch);
    if (in->norm < FHCL_NORM_CUSTOM || in->norm > FHCL_NORM_WITHOUT)
        G_fatal_code(FHCL_EINVAL, _("Invalid normalisation"));
    for (i = 0; i < in->nch; i++) {
        if (in->channels[i] < 1)
            G_fatal_code(FHCL_EINVAL, _("Band numbers start at 1, not %d"),
                         in->channels[i]);
        if (in->norm == FHCL_NORM_CUSTOM && !(in->std[i] != 0.0))
            G_fatal_code(FHCL_EINVAL,
                         _("Standard deviation %d is zero or missing"), i + 1);
    }
}

fhcl_model *fhcl_model_load(fhcl_ctx *ctx, const char *name,
                            const fhcl_model_options *options, char *err,
                            size_t errlen)
{
    fhcl_model_options d, *opt = &d;
    struct fhcl_model *volatile m;
    struct rt_frame fr;
    struct model_card card;
    char *dir, *path, *card_path, *repo;

    if (!ctx || !name) {
        rt_error(FHCL_EINVAL, err, errlen, "No context or model name");
        return NULL;
    }
    if (options)
        d = *options;
    else
        fhcl_model_options_default(&d);
    m = calloc(1, sizeof(*m));
    if (!m) {
        rt_error(FHCL_ENOMEM, err, errlen, "Out of memory");
        return NULL;
    }
    m->ctx = ctx;
    RT_ENTER(fr, &ctx->rt)
    {
        rt_fail(&fr, err, errlen);
        fh_model_free(&m->m);
        free(m);
        return NULL;
    }
    rt_stage("model load");
    dir = models_dir(opt->models_dir);
    repo = models_repo(name);
    path = models_resolve(name, dir, opt->download, &card_path);
    snprintf(m->path, sizeof(m->path), "%s", path);
    snprintf(m->repo, sizeof(m->repo), "%s", repo ? repo : "");
    rt_stage("model load");
    fh_model_load(&m->m, &ctx->ocl, path);
    m->input.norm = FHCL_NORM_CUSTOM;
    if (models_read_card(card_path, &card)) {
        if (strcmp(card.modality, m->m.modality) != 0)
            G_warning(_("Model card modality %s differs from the "
                        "checkpoint's %s"),
                      card.modality, m->m.modality);
        if (card.nch == m->m.in_ch) {
            m->input.nch = card.nch;
            memcpy(m->input.channels, card.channels, sizeof(card.channels));
            if (card.nmean == card.nch && card.nstd == card.nch) {
                memcpy(m->input.mean, card.mean, sizeof(card.mean));
                memcpy(m->input.std, card.std, sizeof(card.std));
                m->card = 1;
            }
        }
        else
            G_warning(_("The model card lists %d input channels, the "
                        "encoder takes %d: ignored"),
                      card.nch, m->m.in_ch);
    }
    else
        G_warning(_("No model card with input conventions for <%s>: set the "
                    "input bands and normalisation"),
                  path);
    progress_finish();
    rt_leave(&fr);
    free(dir);
    free(path);
    free(card_path);
    free(repo);
    return m;
}

void fhcl_model_free(fhcl_model *m)
{
    int t, k;

    if (!m)
        return;
    fh_model_free(&m->m);
    for (t = 0; t < FH_MAX_TASKS; t++)
        for (k = 0; k < FHCL_MAX_CLASSES; k++)
            free(m->names[t][k]);
    free(m);
}

int fhcl_model_info_get(const fhcl_model *m, fhcl_model_info *info)
{
    int s, t;

    memset(info, 0, sizeof(*info));
    snprintf(info->path, sizeof(info->path), "%s", m->path);
    snprintf(info->repo, sizeof(info->repo), "%s", m->repo);
    snprintf(info->modality, sizeof(info->modality), "%s", m->m.modality);
    snprintf(info->encoder, sizeof(info->encoder), "swin");
    info->embed_dim = m->m.embed;
    for (s = 0; s < 4; s++) {
        info->depths[s] = m->m.st[s].depth;
        info->heads[s] = m->m.st[s].heads;
    }
    info->window = m->m.window;
    info->in_channels = m->m.in_ch;
    info->min_tile = fh_model_min_tile(&m->m);
    info->card = m->card;
    info->input = m->input;
    info->ntasks = m->m.ntasks;
    for (t = 0; t < m->m.ntasks; t++) {
        snprintf(info->task[t].name, sizeof(info->task[t].name), "%s",
                 m->m.dec[t].task);
        info->task[t].nclasses = m->m.dec[t].ncls;
    }
    return FHCL_OK;
}

const char *fhcl_model_class_name(const fhcl_model *m, int t, int c)
{
    const char *const *names;
    const unsigned *rgb;

    if (t < 0 || t >= m->m.ntasks || c < 0 || c >= m->m.dec[t].ncls)
        return "";
    if (c < m->nnames[t] && m->names[t][c])
        return m->names[t][c];
    if (models_nomenclature(m->m.dec[t].task, m->m.dec[t].ncls, &names, &rgb))
        return names[c];
    return "";
}

int fhcl_model_class_color(const fhcl_model *m, int t, int c,
                           unsigned char rgb[3])
{
    const char *const *names;
    const unsigned *col;

    rgb[0] = rgb[1] = rgb[2] = 0;
    if (t < 0 || t >= m->m.ntasks || c < 0 || c >= m->m.dec[t].ncls ||
        !models_nomenclature(m->m.dec[t].task, m->m.dec[t].ncls, &names, &col))
        return 0;
    rgb[0] = (unsigned char)(col[c] >> 16);
    rgb[1] = (unsigned char)(col[c] >> 8);
    rgb[2] = (unsigned char)col[c];
    return 1;
}

int fhcl_model_set_input(fhcl_model *m, const fhcl_input *in, char *err,
                         size_t errlen)
{
    struct rt_frame fr;

    if (!m || !in)
        return rt_error(FHCL_EINVAL, err, errlen, "No model or input");
    RT_ENTER(fr, &m->ctx->rt) return rt_fail(&fr, err, errlen);
    check_input(m, in);
    m->input = *in;
    rt_leave(&fr);
    return FHCL_OK;
}

int fhcl_model_set_class_names(fhcl_model *m, int t, int n,
                               const char *const *names, char *err,
                               size_t errlen)
{
    int k;

    if (!m || t < 0 || t >= m->m.ntasks)
        return rt_error(FHCL_EINVAL, err, errlen, "No such task %d", t);
    if (n != m->m.dec[t].ncls)
        return rt_error(FHCL_EINVAL, err, errlen,
                        "Task %s: %d class names given, the model has %d "
                        "classes",
                        m->m.dec[t].task, n, m->m.dec[t].ncls);
    for (k = 0; k < FHCL_MAX_CLASSES; k++) {
        free(m->names[t][k]);
        m->names[t][k] = NULL;
    }
    for (k = 0; k < n; k++)
        if (!(m->names[t][k] = strdup(names[k] ? names[k] : "")))
            return rt_error(FHCL_ENOMEM, err, errlen, "Out of memory");
    m->nnames[t] = n;
    return FHCL_OK;
}

/* ---------------------------------------------------------------------
 * Images. */

fhcl_image *fhcl_image_read(const char *path, char *err, size_t errlen)
{
    fhcl_image *img;

    if (!path) {
        rt_error(FHCL_EINVAL, err, errlen, "No image path");
        return NULL;
    }
    pthread_once(&gdal_once, gdal_init);
    img = calloc(1, sizeof(*img));
    if (!img) {
        rt_error(FHCL_ENOMEM, err, errlen, "Out of memory");
        return NULL;
    }
    CPLErrorReset();
    img->ds = GDALOpen(path, GA_ReadOnly);
    if (!img->ds) {
        rt_error(FHCL_EIO, err, errlen, "Unable to open <%s>: %s", path,
                 CPLGetLastErrorMsg());
        free(img);
        return NULL;
    }
    snprintf(img->label, sizeof(img->label), "%s", path);
    return img;
}

static GDALDataType gdal_type(fhcl_dtype t, size_t *size)
{
    switch (t) {
    case FHCL_DT_UINT8:
        *size = 1;
        return GDT_Byte;
    case FHCL_DT_UINT16:
        *size = 2;
        return GDT_UInt16;
    case FHCL_DT_INT16:
        *size = 2;
        return GDT_Int16;
    case FHCL_DT_UINT32:
        *size = 4;
        return GDT_UInt32;
    case FHCL_DT_INT32:
        *size = 4;
        return GDT_Int32;
    case FHCL_DT_FLOAT32:
        *size = 4;
        return GDT_Float32;
    case FHCL_DT_FLOAT64:
        *size = 8;
        return GDT_Float64;
    default:
        *size = 0;
        return GDT_Unknown;
    }
}

fhcl_image *fhcl_image_from_array(const void *data, fhcl_dtype dtype, int bands,
                                  int rows, int cols,
                                  const double *geotransform, const char *crs,
                                  char *err, size_t errlen)
{
    GDALDriverH drv;
    GDALDataType gt;
    fhcl_image *img;
    size_t esize;
    int b;

    gt = gdal_type(dtype, &esize);
    if (!data || gt == GDT_Unknown || bands < 1 || rows < 1 || cols < 1) {
        rt_error(FHCL_EINVAL, err, errlen, "Invalid array");
        return NULL;
    }
    pthread_once(&gdal_once, gdal_init);
    drv = GDALGetDriverByName("MEM");
    img = calloc(1, sizeof(*img));
    if (!drv || !img) {
        free(img);
        rt_error(FHCL_ERROR, err, errlen, "GDAL MEM driver unavailable");
        return NULL;
    }
    img->ds = GDALCreate(drv, "", cols, rows, 0, gt, NULL);
    if (!img->ds) {
        free(img);
        rt_error(FHCL_ENOMEM, err, errlen, "Unable to wrap the array");
        return NULL;
    }
    for (b = 0; b < bands; b++) {
        char ptr[64], po[32], lo[32];
        char *opts[4];

        /* The band reads the caller's memory directly. */
        snprintf(
            ptr, sizeof(ptr), "DATAPOINTER=%p",
            (void *)((const char *)data + (size_t)b * rows * cols * esize));
        snprintf(po, sizeof(po), "PIXELOFFSET=%zu", esize);
        snprintf(lo, sizeof(lo), "LINEOFFSET=%zu", (size_t)cols * esize);
        opts[0] = ptr;
        opts[1] = po;
        opts[2] = lo;
        opts[3] = NULL;
        if (GDALAddBand(img->ds, gt, opts) != CE_None) {
            GDALClose(img->ds);
            free(img);
            rt_error(FHCL_ERROR, err, errlen, "Unable to wrap band %d", b + 1);
            return NULL;
        }
    }
    if (geotransform)
        GDALSetGeoTransform(img->ds, (double *)geotransform);
    else
        img->pixel_units = 1;
    if (crs && *crs) {
        OGRSpatialReferenceH srs = OSRNewSpatialReference(NULL);
        char *wkt = NULL;

        if (OSRSetFromUserInput(srs, crs) != OGRERR_NONE ||
            OSRExportToWkt(srs, &wkt) != OGRERR_NONE) {
            OSRDestroySpatialReference(srs);
            GDALClose(img->ds);
            free(img);
            rt_error(FHCL_EINVAL, err, errlen, "Invalid CRS <%s>", crs);
            return NULL;
        }
        GDALSetProjection(img->ds, wkt);
        CPLFree(wkt);
        OSRDestroySpatialReference(srs);
    }
    snprintf(img->label, sizeof(img->label), "array %d x %d x %d", bands, rows,
             cols);
    return img;
}

int fhcl_image_size(const fhcl_image *img, int *bands, int *rows, int *cols)
{
    if (bands)
        *bands = GDALGetRasterCount(img->ds);
    if (rows)
        *rows = GDALGetRasterYSize(img->ds);
    if (cols)
        *cols = GDALGetRasterXSize(img->ds);
    return FHCL_OK;
}

void fhcl_image_free(fhcl_image *img)
{
    if (!img)
        return;
    GDALClose(img->ds);
    free(img);
}

/* ---------------------------------------------------------------------
 * Inference. */

void fhcl_result_free(fhcl_result *r)
{
    int t;

    if (!r)
        return;
    for (t = 0; t < FHCL_MAX_TASKS; t++)
        free(r->task[t].data);
    free(r);
}

static void need_input(const struct fhcl_model *m)
{
    if (m->input.nch == 0)
        G_fatal_code(FHCL_EINVAL,
                     _("No input bands: the model card gives none; set them "
                       "(fhcl_model_set_input, --channels)"));
    check_input(m, &m->input);
}

int fhcl_predict_tile(fhcl_model *m, const fhcl_image *img, int col, int row,
                      int size, fhcl_output_type type, fhcl_result **out,
                      char *err, size_t errlen)
{
    fhcl_result *volatile r = NULL;
    float *volatile x = NULL;
    struct rt_frame fr;
    double gt[6];
    int t, i;

    if (!m || !img || !out)
        return rt_error(FHCL_EINVAL, err, errlen, "Missing argument");
    *out = NULL;
    RT_ENTER(fr, &m->ctx->rt)
    {
        int code = rt_fail(&fr, err, errlen);

        free(x);
        fhcl_result_free(r);
        return code;
    }
    need_input(m);
    for (i = 0; i < m->input.nch; i++)
        if (m->input.channels[i] > GDALGetRasterCount(img->ds))
            G_fatal_code(
                FHCL_EINVAL, _("Channel %d does not exist in <%s> (%d bands)"),
                m->input.channels[i], img->label, GDALGetRasterCount(img->ds));
    fh_model_alloc(&m->m, size);
    r = G_calloc(1, sizeof(*r));
    x = G_malloc((size_t)m->m.in_ch * size * size * sizeof(float));
    rt_stage("tile");
    progress_begin(PG_TILE, (double)size * size * 1e-6);
    zonal_read_tile(img->ds, &m->input, img->label, col, row, size, x);
    fh_model_encode(&m->m, x);
    r->rows = r->cols = size;
    r->output_type = type;
    r->ntasks = m->m.ntasks;
    for (t = 0; t < m->m.ntasks; t++) {
        int nb = type == FHCL_OUTPUT_CLASS_PROB ? m->m.dec[t].ncls : 1;

        snprintf(r->task[t].name, sizeof(r->task[t].name), "%s",
                 m->m.dec[t].task);
        r->task[t].bands = nb;
        r->task[t].data = G_malloc((size_t)nb * size * size);
        fh_model_decode(&m->m, t);
        fh_model_output(&m->m, t, 0, 0, size, type == FHCL_OUTPUT_CLASS_PROB,
                        r->task[t].data);
    }
    if (GDALGetGeoTransform(img->ds, gt) == CE_None) {
        r->has_geotransform = 1;
        r->geotransform[0] = gt[0] + col * gt[1] + row * gt[2];
        r->geotransform[1] = gt[1];
        r->geotransform[2] = gt[2];
        r->geotransform[3] = gt[3] + col * gt[4] + row * gt[5];
        r->geotransform[4] = gt[4];
        r->geotransform[5] = gt[5];
    }
    progress_finish();
    rt_leave(&fr);
    free(x);
    *out = r;
    return FHCL_OK;
}

void fhcl_zonal_options_default(fhcl_zonal_options *o)
{
    memset(o, 0, sizeof(*o));
    o->tile = 2048;
    o->margin = 512;
    o->output_type = FHCL_OUTPUT_ARGMAX;
    o->cog = 1;
}

/* Output name: the option, else the input file name without extension. */
static void output_name(const char *input, const fhcl_zonal_options *o,
                        char *buf, size_t len)
{
    const char *b;
    char *dot;

    if (o->output_name && *o->output_name) {
        snprintf(buf, len, "%s", o->output_name);
        return;
    }
    b = strrchr(input, '/');
    snprintf(buf, len, "%s", b ? b + 1 : input);
    if ((dot = strrchr(buf, '.')))
        *dot = '\0';
}

/* Tasks of the job: the comma list of the options, or all. */
static void job_tasks(const struct fhcl_model *m, const fhcl_zonal_options *o,
                      struct zonal_job *job)
{
    int t;

    job->nuse = 0;
    for (t = 0; t < m->m.ntasks; t++) {
        struct zonal_task *zt;

        if (o->tasks && *o->tasks) {
            const char *p = o->tasks, *name = m->m.dec[t].task;
            size_t l = strlen(name);
            int found = 0;

            while (*p && !found) {
                const char *e = strchr(p, ',');
                size_t n = e ? (size_t)(e - p) : strlen(p);

                found = n == l && strncmp(p, name, l) == 0;
                p += n + (e != NULL);
            }
            if (!found)
                continue;
        }
        zt = &job->use[job->nuse++];
        zt->index = t;
        if (m->nnames[t]) {
            const char *const *builtin;

            zt->names = (const char *const *)m->names[t];
            zt->nnames = m->nnames[t];
            models_nomenclature(m->m.dec[t].task, m->m.dec[t].ncls, &builtin,
                                &zt->rgb);
        }
        else if (models_nomenclature(m->m.dec[t].task, m->m.dec[t].ncls,
                                     &zt->names, &zt->rgb))
            zt->nnames = m->m.dec[t].ncls;
    }
    if (job->nuse == 0)
        G_fatal_code(FHCL_EINVAL, _("None of the tasks <%s> is in the model"),
                     o->tasks);
}

int fhcl_zonal_output_path(const fhcl_model *m, const char *input_path,
                           const char *output_dir, const fhcl_zonal_options *o,
                           int t, char *buf, size_t len)
{
    char name[512];

    if (!m || !input_path || !output_dir || !o || t < 0 || t >= m->m.ntasks)
        return rt_error(FHCL_EINVAL, NULL, 0, "Invalid argument");
    output_name(input_path, o, name, sizeof(name));
    zonal_output_path(&m->m, output_dir, name, t,
                      o->output_type == FHCL_OUTPUT_CLASS_PROB, o->cog, buf,
                      len);
    return FHCL_OK;
}

/* An image smaller than the tile would be predicted inside a tile that is
 * mostly zero padding, which changes the classes (on a 560 x 404 image the
 * default 2048 px tile found a third of the water). Use the largest tile
 * that fits the image's short side instead (a multiple of 32, never below
 * the model's minimum), with the margin scaled in proportion. */
static void fit_tile(const struct fh_model *m, int W, int H, int *tile,
                     int *margin)
{
    const int side = W < H ? W : H, mt = fh_model_min_tile(m);
    int t = side / 32 * 32, mg;

    if (side >= *tile)
        return;
    if (t < mt)
        t = mt;
    if (t >= *tile)
        return;
    mg = (int)lround((double)*margin * t / *tile);
    if (2 * mg >= t)
        mg = t / 2 - 1;
    G_message(_("Image %d x %d is smaller than the %d px tile: tiles of %d "
                "px, margin %d"),
              W, H, *tile, t, mg);
    *tile = t;
    *margin = mg;
}

static int zonal(fhcl_model *m, const fhcl_image *img, const char *input_path,
                 const char *output_dir, const fhcl_zonal_options *options,
                 fhcl_result **out, char *err, size_t errlen)
{
    fhcl_zonal_options d, *o = &d;
    struct zonal_job job;
    fhcl_result *volatile r = NULL;
    GDALDatasetH volatile ds = NULL;
    struct rt_frame fr;
    char name[512];

    if (options)
        d = *options;
    else
        fhcl_zonal_options_default(&d);
    pthread_once(&gdal_once, gdal_init);
    RT_ENTER(fr, &m->ctx->rt)
    {
        int code = rt_fail(&fr, err, errlen);

        if (ds && input_path)
            GDALClose(ds);
        fhcl_result_free(r);
        return code;
    }
    need_input(m);
    if (o->output_type != FHCL_OUTPUT_ARGMAX &&
        o->output_type != FHCL_OUTPUT_CLASS_PROB)
        G_fatal_code(FHCL_EINVAL, _("Invalid output type"));
    if (o->tile < fh_model_min_tile(&m->m))
        G_fatal_code(FHCL_EINVAL,
                     _("Tile %d is below the model's minimum of "
                       "%d"),
                     o->tile, fh_model_min_tile(&m->m));
    memset(&job, 0, sizeof(job));
    if (input_path) {
        ds = GDALOpen(input_path, GA_ReadOnly);
        if (!ds)
            G_fatal_code(FHCL_EIO, _("Unable to open <%s>"), input_path);
        job.label = input_path;
        output_name(input_path, o, name, sizeof(name));
        job.output_dir = output_dir;
        job.output_name = name;
    }
    else {
        ds = img->ds;
        job.label = img->label;
        job.pixel_units = img->pixel_units;
        r = G_calloc(1, sizeof(*r));
        job.result = r;
    }
    job.ds = ds;
    job.in = &m->input;
    job.tile = o->tile;
    job.margin = o->margin;
    if (o->margin >= 0 && 2 * o->margin < o->tile)
        fit_tile(&m->m, GDALGetRasterXSize(ds), GDALGetRasterYSize(ds),
                 &job.tile, &job.margin);
    job.class_prob = o->output_type == FHCL_OUTPUT_CLASS_PROB;
    job.cog = o->cog;
    job.out_res = o->resolution;
    job_tasks(m, o, &job);
    fh_model_alloc(&m->m, job.tile);
    zonal_run(&m->m, &job);
    if (input_path)
        GDALClose(ds);
    progress_finish();
    rt_leave(&fr);
    if (out)
        *out = r;
    return FHCL_OK;
}

int fhcl_zonal_run(fhcl_model *m, const char *input_path,
                   const char *output_dir, const fhcl_zonal_options *o,
                   char *err, size_t errlen)
{
    if (!m || !input_path)
        return rt_error(FHCL_EINVAL, err, errlen, "Missing argument");
    return zonal(m, NULL, input_path, output_dir ? output_dir : ".", o, NULL,
                 err, errlen);
}

int fhcl_zonal_array(fhcl_model *m, const fhcl_image *img,
                     const fhcl_zonal_options *o, fhcl_result **out, char *err,
                     size_t errlen)
{
    if (!m || !img || !out)
        return rt_error(FHCL_EINVAL, err, errlen, "Missing argument");
    *out = NULL;
    return zonal(m, img, NULL, NULL, o, out, err, errlen);
}

int fhcl_dump_tile(fhcl_model *m, const float *x, int size, const char *path,
                   char *err, size_t errlen)
{
    struct rt_frame fr;

    if (!m || !x || !path)
        return rt_error(FHCL_EINVAL, err, errlen, "Missing argument");
    RT_ENTER(fr, &m->ctx->rt) return rt_fail(&fr, err, errlen);
    rt_stage("dump");
    fh_model_alloc(&m->m, size);
    fh_model_encode(&m->m, x);
    fh_model_dump(&m->m, path);
    progress_finish();
    rt_leave(&fr);
    return FHCL_OK;
}

/* Internals for selftest.c. */
struct fh_model *fhcl__model_internal(fhcl_model *m)
{
    return &m->m;
}

struct fhcl_rt *fhcl__model_rt(fhcl_model *m)
{
    return &m->ctx->rt;
}

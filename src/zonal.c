/*
 * MODULE:     libflairhubcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Zonal inference with GDAL: the tiling of
 *             flair_zonal_detection.slicing, boundless tile reads with
 *             normalisation, per-task GeoTIFF outputs (class index or per-
 *             class probability), nearest-neighbour resampling as
 *             scipy.ndimage.zoom(order=0), COG conversion, and MetaMonitor
 *             progress (https://github.com/YannChemin/MetaMonitor).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <cpl_conv.h>
#include <cpl_string.h>
#include <gdal.h>
#include <gdal_utils.h>

#include "progress.h"
#include "util.h"

#include "zonal.h"

struct tile {
    double x, y; /* Lower-left corner of the tile with its margin. */
    double left, bottom, right, top; /* Inner part. */
};

/* Tiles of flair_zonal_detection.slicing.generate_patches_from_reference,
 * in its order (x outer, y inner), with its clamping of the last row and
 * column and its removal of duplicate inner bounds. */
static struct tile *make_tiles(double minx, double miny, double maxx,
                               double maxy, double res, int T, int margin,
                               int *ntiles)
{
    const double size = T * res, gm = margin * res,
                 step = (T - 2.0 * margin) * res;
    const long nx = (long)ceil((maxx + gm - (minx - gm)) / step);
    const long ny = (long)ceil((maxy + gm - (miny - gm)) / step);
    struct tile *t = G_malloc((size_t)nx * ny * sizeof(*t));
    long i, j;
    int n = 0, k;

    for (i = 0; i < nx; i++)
        for (j = 0; j < ny; j++) {
            double x = minx - gm + i * step, y = miny - gm + j * step;
            struct tile c;

            /* Upstream clamps the last column to the right edge. On an
             * image narrower than the tile that pushes the inner part left
             * of the image, and no tile is written; anchor it on the left
             * edge instead (outputs are placed from the top-left, so the
             * row clamp, which keeps the top edge, is right as it is). */
            if (x + size > maxx + gm)
                x = fmax(maxx + gm - size, minx - gm);
            if (y + size > maxy + gm)
                y = maxy + gm - size;
            c.x = x;
            c.y = y;
            c.left = x + gm;
            c.right = fmin(x + size - gm, maxx);
            c.bottom = fmax(y + gm, miny);
            c.top = fmin(y + size - gm, maxy);
            for (k = 0; k < n; k++)
                if (fabs(t[k].left - c.left) < 5e-7 &&
                    fabs(t[k].bottom - c.bottom) < 5e-7 &&
                    fabs(t[k].right - c.right) < 5e-7 &&
                    fabs(t[k].top - c.top) < 5e-7)
                    break;
            if (k == n)
                t[n++] = c;
        }
    *ntiles = n;
    return t;
}

void zonal_read_tile(void *dsv, const fhcl_input *in, const char *label,
                     int col, int row, int S, float *out)
{
    GDALDatasetH ds = dsv;
    const int W = GDALGetRasterXSize(ds), H = GDALGetRasterYSize(ds);
    const int c0 = col > 0 ? col : 0, r0 = row > 0 ? row : 0;
    const int c1 = col + S < W ? col + S : W, r1 = row + S < H ? row + S : H;
    double *buf = G_malloc((size_t)S * S * sizeof(double));
    int b, y, x;

    for (b = 0; b < in->nch; b++) {
        GDALRasterBandH band = GDALGetRasterBand(ds, in->channels[b]);
        const GDALDataType dt = GDALGetRasterDataType(band);
        /* skimage img_as_float: integers over the maximum of their type,
         * floats unchanged. */
        const double imax = dt == GDT_Byte     ? 255.0
                            : dt == GDT_UInt16 ? 65535.0
                            : dt == GDT_Int16  ? 32767.0
                            : dt == GDT_UInt32 ? 4294967295.0
                            : dt == GDT_Int32  ? 2147483647.0
                                               : 1.0;
        float *o = out + (size_t)b * S * S;

        memset(buf, 0, (size_t)S * S * sizeof(double));
        if (c1 > c0 && r1 > r0 &&
            GDALRasterIO(band, GF_Read, c0, r0, c1 - c0, r1 - r0,
                         buf + (size_t)(r0 - row) * S + (c0 - col), c1 - c0,
                         r1 - r0, GDT_Float64, 0,
                         S * sizeof(double)) != CE_None)
            G_fatal_code(FHCL_EIO, _("Unable to read band %d of <%s>"),
                         in->channels[b], label);
        for (y = 0; y < S; y++)
            for (x = 0; x < S; x++) {
                double v = buf[(size_t)y * S + x];

                /* norm(): custom in float64, then float32. */
                if (in->norm == FHCL_NORM_CUSTOM)
                    v = (v - in->mean[b]) / in->std[b];
                else if (in->norm == FHCL_NORM_SCALING)
                    v /= imax;
                o[(size_t)y * S + x] = (float)v;
            }
    }
    G_free(buf);
}

/* scipy.ndimage.zoom(order=0, grid_mode=False) of an n x n uint8 plane
 * by scale: output side round(n * scale), source index
 * floor(j (n - 1) / (out - 1) + 0.5). */
static unsigned char *zoom_nearest(const unsigned char *src, int n,
                                   double scale, int *out_n)
{
    const int on = (int)lround(n * scale);
    unsigned char *dst = G_malloc((size_t)on * on);
    int *idx = G_malloc(on * sizeof(int));
    int i, j;

    for (i = 0; i < on; i++) {
        const double c = on > 1 ? (double)i * (n - 1) / (on - 1) : 0.0;
        int k = (int)floor(c + 0.5);

        idx[i] = k < n ? k : n - 1;
    }
    for (i = 0; i < on; i++)
        for (j = 0; j < on; j++)
            dst[(size_t)i * on + j] = src[(size_t)idx[i] * n + idx[j]];
    G_free(idx);
    *out_n = on;
    return dst;
}

static void set_categories(GDALRasterBandH band, const struct zonal_task *zt,
                           int ncls)
{
    char **list = NULL;
    int i;

    for (i = 0; i < ncls; i++)
        list = CSLAddString(list, zt->names && i < zt->nnames && zt->names[i]
                                      ? zt->names[i]
                                      : "");
    GDALSetRasterCategoryNames(band, list);
    CSLDestroy(list);
    if (zt->rgb) {
        GDALColorTableH ct = GDALCreateColorTable(GPI_RGB);

        for (i = 0; i < 256; i++) {
            GDALColorEntry e = {0, 0, 0, 0};

            if (i < ncls) {
                e.c1 = (short)(zt->rgb[i] >> 16);
                e.c2 = (short)((zt->rgb[i] >> 8) & 0xff);
                e.c3 = (short)(zt->rgb[i] & 0xff);
                e.c4 = 255;
            }
            GDALSetColorEntry(ct, i, &e);
        }
        GDALSetRasterColorTable(band, ct);
        GDALDestroyColorTable(ct);
    }
}

static void to_cog(const char *src, const char *dst)
{
    char *argv[] = {"-of", "COG",
                    "-co", "COMPRESS=LZW",
                    "-co", "BLOCKSIZE=512",
                    "-co", "OVERVIEW_RESAMPLING=NEAREST",
                    "-co", "BIGTIFF=IF_SAFER",
                    NULL};
    GDALTranslateOptions *o = GDALTranslateOptionsNew(argv, NULL);
    GDALDatasetH in = GDALOpen(src, GA_ReadOnly), out;
    int err = 0;

    if (!in)
        G_fatal_code(FHCL_EIO, _("Unable to reopen <%s>"), src);
    out = GDALTranslate(dst, in, o, &err);
    GDALTranslateOptionsFree(o);
    GDALClose(in);
    if (!out || err)
        G_fatal_code(FHCL_EIO, _("COG conversion of <%s> failed"), src);
    GDALClose(out);
    if (unlink(src) != 0)
        G_warning(_("Unable to remove <%s>"), src);
    {
        char *aux;

        /* Category names of the intermediate file live in a sidecar. */
        G_asprintf(&aux, "%s.aux.xml", src);
        unlink(aux);
        G_free(aux);
    }
}

void zonal_output_path(const struct fh_model *m, const char *dir,
                       const char *name, int t, int class_prob, int cog,
                       char *buf, size_t len)
{
    int dirlen = (int)strlen(dir);

    while (dirlen > 1 && dir[dirlen - 1] == '/')
        dirlen--;
    snprintf(buf, len, "%.*s/%s_%s_%s%s.tif", dirlen, dir, name, m->dec[t].task,
             class_prob ? "class-prob" : "argmax", cog ? "_COG" : "");
}

void zonal_run(struct fh_model *m, struct zonal_job *job)
{
    GDALDatasetH ds = job->ds, out[FH_MAX_TASKS] = {NULL};
    char *paths[FH_MAX_TASKS] = {NULL};
    double gt[6], res, out_res, left, top, right, bottom;
    const int T = job->tile, M = job->margin, n = T - 2 * M;
    const int to_files = job->output_dir != NULL;
    const char *label = job->label;
    int W, H, OW, OH, ntiles, i, u, rescale, georef = 1, written = 0;
    struct tile *tiles;
    float *img;
    unsigned char *pred;
    size_t maxcls = 1;
    time_t t0 = time(NULL);
    GDALDriverH drv;

    if (M < 0 || 2 * M >= T)
        G_fatal_code(FHCL_EINVAL,
                     _("Margin %d: must be at least 0 and below half the tile "
                       "(%d)"),
                     M, T);
    if (to_files && mkdir(job->output_dir, 0777) != 0 && errno != EEXIST)
        G_fatal_code(FHCL_EIO, _("Unable to create the output folder <%s>: %s"),
                     job->output_dir, strerror(errno));

    W = GDALGetRasterXSize(ds);
    H = GDALGetRasterYSize(ds);
    if (GDALGetGeoTransform(ds, gt) != CE_None) {
        if (!job->pixel_units)
            G_fatal_code(FHCL_EINVAL,
                         _("<%s> has no geotransform: the tiling works in "
                           "map units"),
                         label);
        /* An array without georeferencing: the pixel grid. */
        georef = 0;
        gt[0] = 0;
        gt[1] = 1;
        gt[2] = 0;
        gt[3] = H;
        gt[4] = 0;
        gt[5] = -1;
        if (job->out_res > 0)
            G_fatal_code(FHCL_EINVAL, _("An output resolution needs a "
                                        "georeferenced image"));
    }
    if (gt[2] != 0.0 || gt[4] != 0.0 || gt[1] <= 0.0 || gt[5] >= 0.0)
        G_fatal_code(FHCL_EINVAL,
                     _("<%s> is not north-up (rotated or flipped "
                       "geotransform)"),
                     label);
    if (fabs(gt[1] + gt[5]) > 1e-6 * gt[1])
        G_fatal_code(FHCL_EINVAL, _("<%s> has non-square pixels (%g x %g)"),
                     label, gt[1], -gt[5]);
    for (i = 0; i < job->in->nch; i++)
        if (job->in->channels[i] < 1 ||
            job->in->channels[i] > GDALGetRasterCount(ds))
            G_fatal_code(FHCL_EINVAL,
                         _("Channel %d does not exist in <%s> (%d bands)"),
                         job->in->channels[i], label, GDALGetRasterCount(ds));
    if (job->in->nch != m->in_ch)
        G_fatal_code(FHCL_EINVAL,
                     _("The model takes %d input channels, %d selected"),
                     m->in_ch, job->in->nch);
    if (job->nuse == 0)
        G_fatal_code(FHCL_EINVAL, _("No task to run"));

    /* Reference resolution rounded to 5 decimals, as upstream. */
    res = round(gt[1] * 1e5) / 1e5;
    out_res = job->out_res > 0 ? job->out_res : res;
    rescale = fabs(res - out_res) > 1e-6;
    left = gt[0];
    top = gt[3];
    right = gt[0] + W * gt[1];
    bottom = gt[3] + H * gt[5];
    if (rescale) {
        OW = (int)lround((right - left) / out_res);
        OH = (int)lround((top - bottom) / out_res);
    }
    else {
        OW = W;
        OH = H;
    }

    tiles = make_tiles(left, bottom, right, top, res, T, M, &ntiles);
    G_message(_("Input <%s>: %d x %d pixels at %g, %d tiles of %d px "
                "(margin %d), output %d x %d at %g"),
              label, W, H, res, ntiles, T, M, OW, OH, out_res);

    drv = GDALGetDriverByName(to_files ? "GTiff" : "MEM");
    if (!drv)
        G_fatal_code(FHCL_EIO, _("GDAL has no %s driver"),
                     to_files ? "GTiff" : "MEM");
    for (u = 0; u < job->nuse; u++) {
        const struct zonal_task *zt = &job->use[u];
        const int t = zt->index;
        int nb = job->class_prob ? m->dec[t].ncls : 1, b;
        char **opts = NULL;
        double ogt[6];

        if ((size_t)nb > maxcls)
            maxcls = nb;
        if (to_files) {
            char p[2048];

            zonal_output_path(m, job->output_dir, job->output_name, t,
                              job->class_prob, 0, p, sizeof(p));
            paths[t] = G_store(p);
            opts = CSLSetNameValue(opts, "COMPRESS", "LZW");
            opts = CSLSetNameValue(opts, "TILED", "YES");
            opts = CSLSetNameValue(opts, "BIGTIFF", "IF_SAFER");
        }
        else
            paths[t] = G_store(m->dec[t].task);
        out[t] = GDALCreate(drv, to_files ? paths[t] : "", OW, OH, nb, GDT_Byte,
                            opts);
        CSLDestroy(opts);
        if (!out[t])
            G_fatal_code(FHCL_EIO, _("Unable to create <%s>"), paths[t]);
        memcpy(ogt, gt, sizeof(ogt));
        if (rescale) {
            ogt[1] = out_res;
            ogt[5] = -out_res;
        }
        GDALSetGeoTransform(out[t], ogt);
        if (GDALGetProjectionRef(ds) && *GDALGetProjectionRef(ds))
            GDALSetProjection(out[t], GDALGetProjectionRef(ds));
        if (!job->class_prob)
            set_categories(GDALGetRasterBand(out[t], 1), zt, m->dec[t].ncls);
        else
            for (b = 0; b < nb; b++)
                if (zt->names && b < zt->nnames && zt->names[b])
                    GDALSetDescription(GDALGetRasterBand(out[t], b + 1),
                                       zt->names[b]);
        if (job->result)
            memcpy(job->result->geotransform, ogt, sizeof(ogt));
    }

    progress_plan(PG_TILE, ntiles * (double)T * T * 1e-6);
    if (to_files && job->cog)
        progress_plan(PG_WRITE, job->nuse * (double)OW * OH * 1e-6);

    img = G_malloc((size_t)m->in_ch * T * T * sizeof(float));
    pred = G_malloc((size_t)maxcls * n * n);
    for (i = 0; i < ntiles; i++) {
        const struct tile *tl = &tiles[i];
        /* rasterio from_bounds() on the tile box, rounded to pixels. */
        const int col = (int)lround((tl->x - gt[0]) / gt[1]);
        const int row = (int)lround((gt[3] - (tl->y + T * res)) / -gt[5]);
        char detail[96];

        snprintf(detail, sizeof(detail), "tile %d/%d", i + 1, ntiles);
        rt_stage(detail);
        progress_begin(PG_TILE, (double)T * T * 1e-6);
        zonal_read_tile(ds, job->in, label, col, row, T, img);
        fh_model_encode(m, img);
        for (u = 0; u < job->nuse; u++) {
            const int tk = job->use[u].index;
            const int nb = job->class_prob ? m->dec[tk].ncls : 1;
            unsigned char *p = pred, *z = NULL;
            int pn = n, lpx, tpx, hpx, wpx, b, r;

            fh_model_decode(m, tk);
            fh_model_output(m, tk, M, M, n, job->class_prob, pred);
            if (rescale) {
                z = G_malloc((size_t)nb * (size_t)lround(n * res / out_res) *
                             (size_t)lround(n * res / out_res));
                for (b = 0; b < nb; b++) {
                    unsigned char *zb = zoom_nearest(pred + (size_t)b * n * n,
                                                     n, res / out_res, &pn);

                    memcpy(z + (size_t)b * pn * pn, zb, (size_t)pn * pn);
                    G_free(zb);
                }
                p = z;
            }
            lpx = (int)lround((tl->left - left) / out_res);
            tpx = (int)lround((top - tl->top) / out_res);
            hpx = tpx + pn > OH ? OH - tpx : pn;
            wpx = lpx + pn > OW ? OW - lpx : pn;
            if (hpx <= 0 || wpx <= 0 || lpx < 0 || tpx < 0) {
                G_warning(_("Skipping tile %d: window out of bounds"), i + 1);
                G_free(z);
                continue;
            }
            for (b = 0; b < nb; b++)
                for (r = 0; r < hpx; r++)
                    if (GDALRasterIO(GDALGetRasterBand(out[tk], b + 1),
                                     GF_Write, lpx, tpx + r, wpx, 1,
                                     p + ((size_t)b * pn + r) * pn, wpx, 1,
                                     GDT_Byte, 0, 0) != CE_None)
                        G_fatal_code(FHCL_EIO, _("Unable to write <%s>"),
                                     paths[tk]);
            written++;
            G_free(z);
        }
        progress_end();
    }
    G_free(img);
    G_free(pred);
    G_free(tiles);
    if (written == 0)
        G_fatal_code(FHCL_EINVAL,
                     _("No tile of %d px (margin %d) overlaps <%s>: nothing "
                       "was predicted"),
                     T, M, label);

    if (job->result) {
        fhcl_result *r = job->result;

        r->rows = OH;
        r->cols = OW;
        r->has_geotransform = georef;
        r->output_type =
            job->class_prob ? FHCL_OUTPUT_CLASS_PROB : FHCL_OUTPUT_ARGMAX;
        r->ntasks = job->nuse;
        for (u = 0; u < job->nuse; u++) {
            const int t = job->use[u].index;
            const int nb = job->class_prob ? m->dec[t].ncls : 1;

            snprintf(r->task[u].name, sizeof(r->task[u].name), "%s",
                     m->dec[t].task);
            r->task[u].bands = nb;
            r->task[u].data = G_malloc((size_t)nb * OW * OH);
            if (GDALDatasetRasterIO(out[t], GF_Read, 0, 0, OW, OH,
                                    r->task[u].data, OW, OH, GDT_Byte, nb, NULL,
                                    0, 0, 0) != CE_None)
                G_fatal_code(FHCL_EIO, _("Unable to read the result of <%s>"),
                             m->dec[t].task);
        }
    }

    for (u = 0; u < job->nuse; u++) {
        const int t = job->use[u].index;

        GDALClose(out[t]);
        out[t] = NULL;
        if (to_files && job->cog) {
            char cog[2048];

            zonal_output_path(m, job->output_dir, job->output_name, t,
                              job->class_prob, 1, cog, sizeof(cog));
            progress_begin(PG_WRITE, (double)OW * OH * 1e-6);
            to_cog(paths[t], cog);
            progress_end();
            G_message(_("Wrote <%s>"), cog);
        }
        else if (to_files)
            G_message(_("Wrote <%s>"), paths[t]);
        G_free(paths[t]);
    }
    G_message(_("Inference over %d tiles done in %ld s"), ntiles,
              (long)(time(NULL) - t0));
}

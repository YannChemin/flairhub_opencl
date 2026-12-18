/*
 * MODULE:     test_api
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Tests of the libflairhubcl C API: failures returned as codes
 *             (never an exit), offline mode, two contexts in one process,
 *             array input against file input, the zonal run against its
 *             in-memory variant, and the golden-tile self-test.
 *
 * Usage: test_api MODEL IMAGE GOLDEN_DIR
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <gdal.h>

#include "flairhubcl.h"

static int failures;

#define CHECK(cond, ...)      \
    do {                      \
        if (cond)             \
            printf("ok    "); \
        else {                \
            printf("FAIL  "); \
            failures++;       \
        }                     \
        printf(__VA_ARGS__);  \
        printf("\n");         \
    } while (0)

static fhcl_ctx *make_ctx(const char *device)
{
    fhcl_ctx_options o;
    char err[512];
    fhcl_ctx *ctx;

    fhcl_ctx_options_default(&o);
    o.device = device;
    o.metamonitor = 0;
    ctx = fhcl_ctx_create(&o, err, sizeof(err));
    if (!ctx) {
        printf("FAIL  context: %s\n", err);
        exit(1);
    }
    return ctx;
}

int main(int argc, char **argv)
{
    const char *model_name, *image, *golden;
    char err[1024], path[1200], tmpdir[] = "/tmp/fhcl_test_XXXXXX";
    fhcl_ctx *ctx, *ctx2;
    fhcl_model *m, *m2;
    fhcl_model_options mo;
    fhcl_zonal_options zo;
    fhcl_model_info info;
    fhcl_image *img, *arr;
    fhcl_result *r1, *r2, *r3;
    unsigned char *pix;
    int bands, rows, cols, rc, i, t;
    long diff;

    if (argc != 4) {
        fprintf(stderr, "Usage: test_api MODEL IMAGE GOLDEN_DIR\n");
        return 2;
    }
    model_name = argv[1];
    image = argv[2];
    golden = argv[3];

    CHECK(fhcl_abi_version() == FHCL_ABI_VERSION, "ABI version %d",
          fhcl_abi_version());
    CHECK(strcmp(fhcl_version(), FHCL_VERSION) == 0, "version %s",
          fhcl_version());

    /* Failures come back as codes. */
    rc = fhcl_weights_status("LC-G_utae", NULL, path, sizeof(path));
    CHECK(rc == FHCL_EUNSUPPORTED, "unsupported model refused (%s)",
          fhcl_status_name(rc));
    setenv("FLAIRHUBCL_OFFLINE", "1", 1);
    rc = fhcl_fetch("LC-A_RGB_swinlarge-upernet", "/nonexistent/models", 0,
                    NULL, NULL, path, sizeof(path), err, sizeof(err));
    CHECK(rc == FHCL_EOFFLINE && fhcl_last_error() == FHCL_EOFFLINE,
          "offline fetch refused (%s: %s)", fhcl_status_name(rc), err);
    unsetenv("FLAIRHUBCL_OFFLINE");

    ctx = make_ctx(NULL);
    fhcl_model_options_default(&mo);
    mo.download = 0;
    m = fhcl_model_load(ctx, "/nonexistent.safetensors", &mo, err, sizeof(err));
    CHECK(!m && fhcl_last_error() == FHCL_EINVAL, "missing file refused (%s)",
          err);
    mo.models_dir = "/nonexistent/models";
    m = fhcl_model_load(ctx, model_name, &mo, err, sizeof(err));
    CHECK(!m && fhcl_last_error() == FHCL_EOFFLINE,
          "missing weights without download refused (%s)", err);
    mo.models_dir = NULL;
    m = fhcl_model_load(ctx, model_name, &mo, err, sizeof(err));
    if (!m) {
        printf("FAIL  model: %s (fetch it first)\n", err);
        return 1;
    }
    fhcl_model_info_get(m, &info);
    CHECK(info.card && info.input.nch == info.in_channels,
          "model %s: %d channels from the card, %d tasks, window %d", info.repo,
          info.input.nch, info.ntasks, info.window);
    CHECK(fhcl_model_class_name(m, 0, 0)[0] != '\0', "class 0: %s",
          fhcl_model_class_name(m, 0, 0));

    /* A bad tile size is an error, the model stays usable. */
    img = fhcl_image_read(image, err, sizeof(err));
    if (!img) {
        printf("FAIL  image: %s\n", err);
        return 1;
    }
    rc = fhcl_predict_tile(m, img, 0, 0, 100, FHCL_OUTPUT_ARGMAX, &r1, err,
                           sizeof(err));
    CHECK(rc == FHCL_EINVAL, "tile of 100 px refused (%s)", err);

    /* File and array inputs give the same tile. */
    fhcl_image_size(img, &bands, &rows, &cols);
    {
        GDALDatasetH ds = GDALOpen(image, GA_ReadOnly);
        double gt[6];

        pix = malloc((size_t)bands * rows * cols);
        if (GDALDatasetRasterIO(ds, GF_Read, 0, 0, cols, rows, pix, cols, rows,
                                GDT_Byte, bands, NULL, 0, 0, 0) != CE_None)
            return 1;
        GDALGetGeoTransform(ds, gt);
        arr = fhcl_image_from_array(pix, FHCL_DT_UINT8, bands, rows, cols, gt,
                                    "EPSG:2154", err, sizeof(err));
        GDALClose(ds);
    }
    CHECK(arr != NULL, "array image %d x %d x %d", bands, rows, cols);
    rc = fhcl_predict_tile(m, img, 100, 200, 512, FHCL_OUTPUT_CLASS_PROB, &r1,
                           err, sizeof(err));
    CHECK(rc == FHCL_OK, "predict tile from file");
    rc = fhcl_predict_tile(m, arr, 100, 200, 512, FHCL_OUTPUT_CLASS_PROB, &r2,
                           err, sizeof(err));
    CHECK(rc == FHCL_OK, "predict tile from array");
    for (t = 0, diff = 0; t < r1->ntasks; t++)
        for (i = 0; i < r1->task[t].bands * 512 * 512; i++)
            diff += r1->task[t].data[i] != r2->task[t].data[i];
    CHECK(diff == 0, "file and array tiles identical (%ld values differ)",
          diff);
    fhcl_result_free(r1);
    fhcl_result_free(r2);

    /* A second context in the same process gives the same result. */
    ctx2 = make_ctx(NULL);
    m2 = fhcl_model_load(ctx2, model_name, &mo, err, sizeof(err));
    CHECK(m2 != NULL, "second context and model");
    rc = fhcl_predict_tile(m, img, 0, 0, info.min_tile, FHCL_OUTPUT_ARGMAX, &r1,
                           err, sizeof(err));
    rc |= fhcl_predict_tile(m2, img, 0, 0, info.min_tile, FHCL_OUTPUT_ARGMAX,
                            &r2, err, sizeof(err));
    for (i = 0, diff = 0; rc == FHCL_OK && i < info.min_tile * info.min_tile;
         i++)
        diff += r1->task[0].data[i] != r2->task[0].data[i];
    CHECK(rc == FHCL_OK && diff == 0, "two contexts agree (%ld differ)", diff);
    fhcl_result_free(r1);
    fhcl_result_free(r2);
    fhcl_model_free(m2);
    fhcl_ctx_destroy(ctx2);

    /* The zonal run on a file and in memory. */
    fhcl_zonal_options_default(&zo);
    zo.tile = 512;
    zo.margin = 128;
    zo.cog = 0;
    zo.output_name = "api";
    if (!mkdtemp(tmpdir))
        return 1;
    rc = fhcl_zonal_run(m, image, tmpdir, &zo, err, sizeof(err));
    CHECK(rc == FHCL_OK, "zonal run (%s)", rc ? err : tmpdir);
    rc = fhcl_zonal_array(m, arr, &zo, &r3, err, sizeof(err));
    CHECK(rc == FHCL_OK && r3->rows == rows && r3->cols == cols,
          "zonal array %d x %d", rc ? 0 : r3->rows, rc ? 0 : r3->cols);
    fhcl_zonal_output_path(m, image, tmpdir, &zo, 0, path, sizeof(path));
    {
        GDALDatasetH ds = GDALOpen(path, GA_ReadOnly);
        unsigned char *f = malloc((size_t)rows * cols);

        if (GDALRasterIO(GDALGetRasterBand(ds, 1), GF_Read, 0, 0, cols, rows, f,
                         cols, rows, GDT_Byte, 0, 0) != CE_None)
            return 1;
        for (i = 0, diff = 0; i < rows * cols; i++)
            diff += f[i] != r3->task[0].data[i];
        CHECK(diff == 0, "zonal file and array identical (%ld differ)", diff);
        free(f);
        GDALClose(ds);
        unlink(path);
        rmdir(tmpdir);
    }
    fhcl_result_free(r3);

    /* An image smaller than the tile: the default 2048 px tile gives the
     * same map as the fitted tile asked for explicitly, and not a single
     * class (flairhubcl 0.1.0 wrote class 0 everywhere). 300 x 200 px is
     * below the 256 px minimum of window 7 in rows. */
    if (rows >= 200 && cols >= 300) {
        const int sr = 200, sc = 300;
        unsigned char *sp = malloc((size_t)bands * sr * sc);
        double gt[6] = {0};
        fhcl_image *small;
        fhcl_result *ra = NULL, *rb = NULL;
        long distinct = 0;
        int b, y;

        for (b = 0; b < bands; b++)
            for (y = 0; y < sr; y++)
                memcpy(sp + ((size_t)b * sr + y) * sc,
                       pix + ((size_t)b * rows + y) * cols, sc);
        {
            GDALDatasetH ds = GDALOpen(image, GA_ReadOnly);

            GDALGetGeoTransform(ds, gt);
            GDALClose(ds);
        }
        small = fhcl_image_from_array(sp, FHCL_DT_UINT8, bands, sr, sc, gt,
                                      "EPSG:2154", err, sizeof(err));
        fhcl_zonal_options_default(&zo);
        rc = fhcl_zonal_array(m, small, &zo, &ra, err, sizeof(err));
        zo.tile = info.min_tile;
        zo.margin = (int)(512.0 * zo.tile / 2048 + 0.5);
        rc |= fhcl_zonal_array(m, small, &zo, &rb, err, sizeof(err));
        for (i = 0, diff = 0; rc == FHCL_OK && i < sr * sc; i++) {
            diff += ra->task[0].data[i] != rb->task[0].data[i];
            distinct += ra->task[0].data[i] != ra->task[0].data[0];
        }
        CHECK(rc == FHCL_OK && ra->rows == sr && ra->cols == sc && diff == 0 &&
                  distinct > 0,
              "small image: default tile fitted (%ld differ, %ld not class "
              "%d)",
              diff, distinct, rc == FHCL_OK ? ra->task[0].data[0] : -1);
        fhcl_result_free(ra);
        fhcl_result_free(rb);
        fhcl_image_free(small);
        free(sp);
    }
    fhcl_image_free(arr);
    fhcl_image_free(img);
    free(pix);
    fhcl_model_free(m);

    /* Golden tiles. */
    rc = fhcl_selftest(ctx, golden, NULL, stdout, err, sizeof(err));
    CHECK(rc == 0, "selftest (%d failed%s%s)", rc, rc < 0 ? ": " : "",
          rc < 0 ? err : "");
    fhcl_ctx_destroy(ctx);

    printf("%s: %d failure(s)\n", failures ? "FAILED" : "passed", failures);
    return failures != 0;
}

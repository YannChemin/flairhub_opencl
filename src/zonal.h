/* SPDX-License-Identifier: Unlicense */

/* Inference over a large image, as flair_zonal_detection does: overlapping
 * tiles with a margin, the inner part of each tile written to one raster
 * per task (class index or per-class probability), optionally resampled
 * to another resolution; GeoTIFF files (optionally Cloud Optimized) or
 * arrays in memory. */

#ifndef FLAIRHUBCL_ZONAL_H
#define FLAIRHUBCL_ZONAL_H

#include <stddef.h>

#include "flairhubcl.h"
#include "model.h"

/* One task to run, with its class names and colours (may be NULL). */
struct zonal_task {
    int index; /* Decoder of the model. */
    const char *const *names;
    int nnames;
    const unsigned *rgb; /* 0xRRGGBB per class. */
};

struct zonal_job {
    void *ds;          /* GDALDatasetH of the input. */
    const char *label; /* Input name in messages. */
    int pixel_units;   /* Accept an input without geotransform. */
    const fhcl_input *in;
    int tile, margin, class_prob, cog;
    double out_res; /* 0: the input resolution. */
    int nuse;
    struct zonal_task use[FH_MAX_TASKS];
    /* GeoTIFF files <output_dir>/<output_name>_<task>_..., or, when
     * output_dir is NULL, arrays in result. */
    const char *output_dir, *output_name;
    fhcl_result *result;
};

void zonal_run(struct fh_model *m, struct zonal_job *job);

/* Path of the output of task t. */
void zonal_output_path(const struct fh_model *m, const char *dir,
                       const char *name, int t, int class_prob, int cog,
                       char *buf, size_t len);

/* Read bands of a raster into a normalised planar float tile of side S
 * whose top-left pixel is (col, row) of the raster (may lie outside:
 * boundless read filled with 0 before normalisation). */
void zonal_read_tile(void *ds, const fhcl_input *in, const char *label, int col,
                     int row, int S, float *out);

#endif /* FLAIRHUBCL_ZONAL_H */

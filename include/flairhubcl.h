/*
 * MODULE:     libflairhubcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Public C API of libflairhubcl: land-cover and crop-type
 *             mapping with the IGN FLAIR-HUB single-modality Swin-UperNet
 *             models on any OpenCL device, straight from the released
 *             .safetensors checkpoints, one tile at a time or over a whole
 *             georeferenced image (the tiling of flair_zonal_detection).
 *
 * SPDX-License-Identifier: Unlicense
 *
 * Typical use:
 *
 *     char err[512];
 *     fhcl_ctx *ctx = fhcl_ctx_create(NULL, err, sizeof(err));
 *     fhcl_model *m = fhcl_model_load(ctx, "LC-A_IR_swintiny-upernet",
 *                                     NULL, err, sizeof(err));
 *     fhcl_zonal_options zo;
 *     fhcl_zonal_options_default(&zo);
 *     fhcl_zonal_run(m, "ortho.tif", "out", &zo, err, sizeof(err));
 *     fhcl_model_free(m);
 *     fhcl_ctx_destroy(ctx);
 *
 * Every function that can fail takes an error buffer and returns NULL or
 * a negative FHCL_E* code on failure; fhcl_last_error() gives the code of
 * the last failure of the calling thread. The library never exits the
 * process, never writes to stdout, and prints on stderr only when verbose
 * output was requested and no log callback is set. Contexts are
 * independent: several may live in one process, one thread each at a
 * time. A failed call may leave host memory it had allocated unreleased;
 * after a failed fhcl_model_load() nothing needs freeing, after any other
 * failure the model stays usable.
 */

#ifndef FLAIRHUBCL_H
#define FLAIRHUBCL_H

#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The library is built with hidden visibility; this exports the API. */
#if defined(FLAIRHUBCL_BUILDING) && defined(__GNUC__)
#pragma GCC visibility push(default)
#endif

#define FHCL_VERSION_MAJOR 0
#define FHCL_VERSION_MINOR 1
#define FHCL_VERSION_PATCH 1
#define FHCL_VERSION       "0.1.1"
/* Bumped, with the SONAME, on every incompatible change of this header
 * (functions, structures, enumerations). */
#define FHCL_ABI_VERSION 0

const char *fhcl_version(void);
int fhcl_abi_version(void);

/* Status codes. */
enum {
    FHCL_OK = 0,
    FHCL_ERROR = -1,        /* Other failure. */
    FHCL_EINVAL = -2,       /* Invalid argument or option. */
    FHCL_ENOMEM = -3,       /* Host or device memory exhausted. */
    FHCL_EIO = -4,          /* File read or write. */
    FHCL_EOPENCL = -5,      /* No usable device, kernel build, enqueue. */
    FHCL_EMODEL = -6,       /* Checkpoint not readable as a FLAIR-HUB model. */
    FHCL_EUNSUPPORTED = -7, /* Model or configuration not supported. */
    FHCL_ENETWORK = -8,     /* Download failed. */
    FHCL_EOFFLINE = -9,     /* File missing, downloads disabled. */
    FHCL_ECHECKSUM = -10    /* Download does not match its size or sha256. */
};

/* Code of the last failed call of the calling thread (FHCL_OK if none). */
int fhcl_last_error(void);
/* Short name of a status code ("FHCL_EOFFLINE"). */
const char *fhcl_status_name(int code);

/* ------------------------------------------------------------------------
 * Device context. */

typedef enum {
    FHCL_PROFILE_AUTO = 0, /* From the device properties. */
    FHCL_PROFILE_CPU,      /* CPU device (PoCL): host buffers, kernels
                              without local memory. */
    FHCL_PROFILE_IGPU,     /* GPU sharing host memory: mapped transfers. */
    FHCL_PROFILE_DGPU,     /* GPU with its own memory on internal PCIe. */
    FHCL_PROFILE_EGPU      /* GPU behind a slow link (Thunderbolt,
                              PoCL-Remote): pinned staging buffer. */
} fhcl_profile;

typedef enum {
    FHCL_PRECISION_FP32 = 0, /* Weights in single precision. */
    FHCL_PRECISION_FP16      /* Weight matrices stored as half, arithmetic
                                in single precision. */
} fhcl_precision;

/* Progress of a long call (context creation, download, model load,
 * inference): fraction of the call done, 0 to 1 and never decreasing,
 * and what is being done ("tile 3/16"). */
typedef void (*fhcl_progress_fn)(void *user, double fraction,
                                 const char *stage);

/* Message levels. */
enum {
    FHCL_LOG_WARNING = 0,
    FHCL_LOG_MESSAGE = 1,
    FHCL_LOG_DETAIL = 2,
    FHCL_LOG_DEBUG = 3
};
/* Messages. When set, it receives every message up to the verbose level
 * and nothing is printed. */
typedef void (*fhcl_log_fn)(void *user, int level, const char *msg);

typedef struct {
    /* "auto" (first GPU, else first CPU device), "gpu" or "cpu"; NULL is
     * "auto", or $FLAIRHUBCL_DEVICE when set. */
    const char *device;
    /* Only platforms whose name contains this (case-insensitive), e.g.
     * "rusticl", "Intel", "Portable"; NULL or "" for any. */
    const char *platform;
    fhcl_profile profile;
    fhcl_precision precision;
    /* 0 silent, 1 messages and warnings, 2 details, 3 debugging. Printed
     * on stderr unless log is set. */
    int verbose;
    /* Per-kernel timing (also set by $FLAIRHUBCL_PROFILE_KERNELS=1):
     * kernels are waited for one by one, so runs are slower. Read it with
     * fhcl_print_kernel_profile(). */
    int kernel_profile;
    /* Report progress to MetaMonitor (default 1): a slot file per context
     * in $XDG_RUNTIME_DIR/metamonitor/slots when that folder exists, see
     * https://github.com/YannChemin/MetaMonitor. */
    int metamonitor;
    const char *slot_id;   /* NULL: "flairhubcl-<pid>". */
    const char *slot_name; /* NULL: the slot id. */
    fhcl_progress_fn progress;
    fhcl_log_fn log;
    void *user; /* Passed to progress and log. */
} fhcl_ctx_options;

typedef struct fhcl_ctx fhcl_ctx;

void fhcl_ctx_options_default(fhcl_ctx_options *o);
/* Select the device, build the kernels. o may be NULL (defaults). */
fhcl_ctx *fhcl_ctx_create(const fhcl_ctx_options *o, char *err, size_t errlen);
void fhcl_ctx_destroy(fhcl_ctx *ctx);
const char *fhcl_ctx_device_name(const fhcl_ctx *ctx);
const char *fhcl_ctx_platform_name(const fhcl_ctx *ctx);
fhcl_profile fhcl_ctx_profile(const fhcl_ctx *ctx);
/* Why the profile was chosen ("GPU sharing host memory", "forced"). */
const char *fhcl_ctx_profile_reason(const fhcl_ctx *ctx);
fhcl_precision fhcl_ctx_precision(const fhcl_ctx *ctx);
/* Device global memory and largest buffer, in bytes. */
double fhcl_ctx_global_mem(const fhcl_ctx *ctx);
double fhcl_ctx_max_alloc(const fhcl_ctx *ctx);
/* "auto", "cpu", "igpu", "dgpu", "egpu". */
const char *fhcl_profile_name(fhcl_profile p);
/* Parse the names above; -1 if unknown. */
int fhcl_profile_parse(const char *s);
/* Parse "fp32", "fp16"; -1 if unknown. */
int fhcl_precision_parse(const char *s);
/* Print the OpenCL platforms and devices with their detected profile, as
 * text or (json != 0) as a JSON array. Returns the device count. */
int fhcl_list_devices(FILE *out, int json);
/* Per-kernel time, calls, GFLOP/s, GB/s and FLOP/byte since the context
 * was created (needs kernel_profile). */
void fhcl_print_kernel_profile(const fhcl_ctx *ctx, FILE *out);

/* ------------------------------------------------------------------------
 * Models. The published checkpoints are fetched from Hugging Face
 * (huggingface.co/IGNF/<repo>) into <models dir>/<repo>/, with their model
 * card, on first use; nothing else uses the network. */

typedef struct {
    const char *repo;   /* "FLAIR-HUB_LC-A_IR_swintiny-upernet". */
    const char *inputs; /* "aerial NIR-R-G". */
    int supported;      /* Runs with this library. */
} fhcl_model_entry;

/* The published IGNF FLAIR-HUB models; returns their count. */
int fhcl_models_list(const fhcl_model_entry **list);

/* The models folder: $FLAIRHUBCL_MODELS, else $HOME/models/flair-hub.
 * Returns FHCL_OK, or FHCL_EINVAL when it does not fit in buf. */
int fhcl_default_models_dir(char *buf, size_t len);

/* Resolve a model name: an existing file is itself; else a repository
 * name, with or without "IGNF/" and "FLAIR-HUB_" ("LC-A_RGB_swinbase-
 * upernet"). dir NULL is the default folder. Returns 1 when the weights
 * are present (path set to them), 0 when they must be fetched (path set
 * to where they will go), or a negative code (unknown or unsupported
 * model). */
int fhcl_weights_status(const char *name, const char *dir, char *path,
                        size_t pathlen);

/* True when downloads are disabled ($FLAIRHUBCL_OFFLINE=1). */
int fhcl_offline(void);

/* Download a model and its card when missing: resumed from a .part file,
 * retried on dropped connections, checked against the size and sha256
 * that Hugging Face lists, then renamed into place. Progress goes to
 * progress and to the MetaMonitor slot flairhubcl-download-<repo>.
 * verbose as in fhcl_ctx_options. path (may be NULL) receives the
 * checkpoint path. */
int fhcl_fetch(const char *name, const char *dir, int verbose,
               fhcl_progress_fn progress, void *user, char *path,
               size_t pathlen, char *err, size_t errlen);

typedef struct {
    const char *models_dir; /* NULL: fhcl_default_models_dir(). */
    /* Fetch missing weights (default 1); 0, like $FLAIRHUBCL_OFFLINE=1,
     * fails with FHCL_EOFFLINE instead. */
    int download;
} fhcl_model_options;

void fhcl_model_options_default(fhcl_model_options *o);

typedef struct fhcl_model fhcl_model;

/* Load a model (fetched first when missing and allowed). Its input
 * conventions come from the model card. */
fhcl_model *fhcl_model_load(fhcl_ctx *ctx, const char *name,
                            const fhcl_model_options *o, char *err,
                            size_t errlen);
void fhcl_model_free(fhcl_model *m);

#define FHCL_MAX_CHANNELS 16
#define FHCL_MAX_TASKS    8
#define FHCL_MAX_CLASSES  64

typedef enum {
    FHCL_NORM_CUSTOM = 0, /* (value - mean) / std per band. */
    FHCL_NORM_SCALING,    /* Integers over the maximum of their type. */
    FHCL_NORM_WITHOUT     /* Values as they are. */
} fhcl_norm;

/* Input conventions: which bands of the image feed the model, and how
 * they are normalised. */
typedef struct {
    int nch;                         /* Number of bands. */
    int channels[FHCL_MAX_CHANNELS]; /* 1-based band numbers. */
    fhcl_norm norm;
    double mean[FHCL_MAX_CHANNELS], std[FHCL_MAX_CHANNELS];
} fhcl_input;

typedef struct {
    char path[1024];   /* Checkpoint file. */
    char repo[128];    /* Repository, "" for an unknown local file. */
    char modality[64]; /* Encoder input, e.g. "AERIAL_RGBI". */
    char encoder[32];  /* "swin". */
    int embed_dim;     /* 96, 128, 192. */
    int depths[4];     /* Blocks per stage. */
    int heads[4];      /* Attention heads per stage. */
    int window;        /* Attention window (7 or 12). */
    int in_channels;   /* Bands the encoder takes. */
    int min_tile;      /* Smallest tile side accepted, in pixels. */
    int card;          /* The input conventions came from the card. */
    fhcl_input input;  /* Current input conventions. */
    int ntasks;
    struct {
        char name[128]; /* "AERIAL_LABEL-COSIA". */
        int nclasses;
    } task[FHCL_MAX_TASKS];
} fhcl_model_info;

int fhcl_model_info_get(const fhcl_model *m, fhcl_model_info *info);

/* Name of class c of task t: set by fhcl_model_set_class_names(), else
 * the FLAIR-HUB nomenclature of the task (COSIA, LPIS), else "". */
const char *fhcl_model_class_name(const fhcl_model *m, int t, int c);
/* Colour of class c of task t (the FLAIR-HUB QGIS styles); returns 1 when
 * known, 0 otherwise (rgb set to black). */
int fhcl_model_class_color(const fhcl_model *m, int t, int c,
                           unsigned char rgb[3]);
/* Replace the input conventions, checked against the encoder. */
int fhcl_model_set_input(fhcl_model *m, const fhcl_input *in, char *err,
                         size_t errlen);
/* Name the n classes of task t (n must be the task's class count). */
int fhcl_model_set_class_names(fhcl_model *m, int t, int n,
                               const char *const *names, char *err,
                               size_t errlen);

/* ------------------------------------------------------------------------
 * Images. */

typedef enum {
    FHCL_DT_UINT8 = 0,
    FHCL_DT_UINT16,
    FHCL_DT_INT16,
    FHCL_DT_UINT32,
    FHCL_DT_INT32,
    FHCL_DT_FLOAT32,
    FHCL_DT_FLOAT64
} fhcl_dtype;

typedef struct fhcl_image fhcl_image;

/* Open a raster through GDAL; pixels are read tile by tile, on demand. */
fhcl_image *fhcl_image_read(const char *path, char *err, size_t errlen);
/* Wrap caller memory, band-sequential (bands, rows, cols), C order,
 * without copying: data must stay valid until fhcl_image_free().
 * geotransform (6 values, GDAL order) and crs (WKT, PROJ string or
 * "EPSG:n") may be NULL: the image is then in pixel units. */
fhcl_image *fhcl_image_from_array(const void *data, fhcl_dtype dtype, int bands,
                                  int rows, int cols,
                                  const double *geotransform, const char *crs,
                                  char *err, size_t errlen);
/* Size of an image; returns FHCL_OK. */
int fhcl_image_size(const fhcl_image *img, int *bands, int *rows, int *cols);
void fhcl_image_free(fhcl_image *img);

/* ------------------------------------------------------------------------
 * Inference. */

typedef enum {
    FHCL_OUTPUT_ARGMAX = 0, /* Class index per pixel (uint8). */
    FHCL_OUTPUT_CLASS_PROB  /* round(255 x softmax) per class (uint8). */
} fhcl_output_type;

/* Results: one uint8 array per task, (bands, rows, cols) in C order, bands
 * 1 for argmax and the class count for class_prob. Owned by the library:
 * free with fhcl_result_free(). */
typedef struct {
    int ntasks;
    int rows, cols;
    fhcl_output_type output_type;
    int has_geotransform;
    double geotransform[6];
    struct {
        char name[128];
        int bands;
        unsigned char *data;
    } task[FHCL_MAX_TASKS];
} fhcl_result;

void fhcl_result_free(fhcl_result *r);

/* Run the model on the size x size window of img whose top-left pixel is
 * (col, row); the window may extend past the image (read as zeros, as
 * upstream's boundless reads). size: a multiple of 32, at least the
 * model's min_tile. Every task is returned, for the whole window. */
int fhcl_predict_tile(fhcl_model *m, const fhcl_image *img, int col, int row,
                      int size, fhcl_output_type type, fhcl_result **out,
                      char *err, size_t errlen);

typedef struct {
    /* Tile side in pixels (default 2048), a multiple of 32. On an image
     * whose short side is smaller, the largest multiple of 32 that fits is
     * used instead (at least the model's min_tile), with the margin scaled
     * in proportion. */
    int tile;
    int margin; /* Overlap discarded on each side (default 512). */
    fhcl_output_type output_type;
    double resolution; /* Output pixel size; 0 keeps the input's. */
    int cog;           /* Cloud Optimized GeoTIFF (default 1). */
    /* Output name prefix; NULL: the input file name without extension. */
    const char *output_name;
    /* Comma-separated task names to run; NULL or "" for all. */
    const char *tasks;
} fhcl_zonal_options;

void fhcl_zonal_options_default(fhcl_zonal_options *o);

/* Path of the GeoTIFF that fhcl_zonal_run() writes for task t. */
int fhcl_zonal_output_path(const fhcl_model *m, const char *input_path,
                           const char *output_dir, const fhcl_zonal_options *o,
                           int t, char *buf, size_t len);

/* Tile the georeferenced (north-up, square pixels) image at input_path as
 * flair_zonal_detection does and write one GeoTIFF per task into
 * output_dir (created if missing): <name>_<task>_argmax[_COG].tif or
 * _class-prob[_COG].tif, with class names and colours. */
int fhcl_zonal_run(fhcl_model *m, const char *input_path,
                   const char *output_dir, const fhcl_zonal_options *o,
                   char *err, size_t errlen);

/* The same tiling on an image in memory or opened with fhcl_image_read(),
 * returning the outputs instead of writing them (cog is ignored). */
int fhcl_zonal_array(fhcl_model *m, const fhcl_image *img,
                     const fhcl_zonal_options *o, fhcl_result **out, char *err,
                     size_t errlen);

/* Validation: run the encoder and every decoder on an already normalised
 * planar tile x (in_channels, size, size) and write the four encoder
 * feature maps and the 1/4-scale logits of every task to a safetensors
 * file ("features.0".."features.3", "logits.<task>", NHWC). */
int fhcl_dump_tile(fhcl_model *m, const float *x, int size, const char *path,
                   char *err, size_t errlen);

/* The same from a safetensors file holding the tile as tensor "x" of shape
 * (in_channels, size, size), as tests/reference.py writes it. */
int fhcl_test_tile(fhcl_model *m, const char *input, const char *output,
                   char *err, size_t errlen);

/* Check the installation against golden tiles: every <repo>.safetensors
 * in golden_dir (NULL: $FLAIRHUBCL_SELFTEST_DIR, else the installed
 * share/flairhubcl/selftest) holds a normalised tile "x" and the PyTorch
 * logits "logits.<task>" (NHWC) of model <repo>. Each model
 * present in models_dir (NULL: the default; nothing is downloaded) runs
 * on ctx; the logits must match within a relative L2 error of 1e-4 (fp32
 * weights; 2e-2 with fp16) and the classes agree on 99.9 % of the pixels
 * (99.5 % with fp16). A line per model goes to out (may be NULL). Returns
 * the number of failed models, or FHCL_EOFFLINE when no model could run. */
int fhcl_selftest(fhcl_ctx *ctx, const char *golden_dir, const char *models_dir,
                  FILE *out, char *err, size_t errlen);

/* ------------------------------------------------------------------------
 * Upstream configuration (config_zonal_detection.yaml). */

typedef struct {
    char model[1024];      /* model_weights; "" when absent. */
    char input[1024];      /* input_img_path of the active modality. */
    char output_dir[1024]; /* output_path. */
    char output_name[256]; /* output_name. */
    char modality[64];     /* The single active modality. */
    int use_gpu;           /* -1 absent, else 0 or 1. */
    int tile, margin;      /* 0 / -1 when absent. */
    double resolution;     /* output_px_meters; 0 when absent. */
    int output_type;       /* -1 absent, else fhcl_output_type. */
    int cog;               /* -1 absent, else 0 or 1. */
    int has_norm;          /* normalization.type given. */
    fhcl_input input_conv; /* nch 0 when channels are absent; nmean and
                              nstd below say what was given. */
    int nmean, nstd;
    int ntasks;
    struct {
        char name[128];
        int active;
        int nnames;                    /* 0 when class_names absent. */
        char *names[FHCL_MAX_CLASSES]; /* Owned; fhcl_config_free(). */
    } task[FHCL_MAX_TASKS];
    char tasks_active[1024]; /* Comma list of the active task names. */
} fhcl_config;

/* Read the upstream zonal configuration. Refuses time-series and
 * multimodal configurations and DEM_ELEV with calc_elevation (warns that
 * write_dataframe is ignored). */
int fhcl_config_read(const char *path, fhcl_config *cfg, char *err,
                     size_t errlen);
void fhcl_config_free(fhcl_config *cfg);

#if defined(FLAIRHUBCL_BUILDING) && defined(__GNUC__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif /* FLAIRHUBCL_H */

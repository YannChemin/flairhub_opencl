/* SPDX-License-Identifier: Unlicense */

/* FLAIR-HUB checkpoints: the published model list, resolution of a model
 * name to a local file (fetched from Hugging Face on first use into the
 * models folder, $HOME/models/flair-hub by default), the input
 * conventions read from the model card, and the class nomenclatures. */

#ifndef FLAIRHUBCL_MODELS_H
#define FLAIRHUBCL_MODELS_H

#include "flairhubcl.h"

#define FH_MAX_CH FHCL_MAX_CHANNELS

/* Input conventions of a model card (README.md of the repository). */
struct model_card {
    char modality[64];
    int nch;                 /* 0 when the card gives none. */
    int channels[FH_MAX_CH]; /* 1-based band numbers. */
    int nmean, nstd;
    double mean[FH_MAX_CH], std[FH_MAX_CH];
};

extern const fhcl_model_entry models_known[];
extern const int models_nknown;

/* Folder holding the downloaded models: dir_opt, else $FLAIRHUBCL_MODELS
 * (or the older $FLAIRHUB_MODELS), else $HOME/models/flair-hub. The
 * result is allocated. */
char *models_dir(const char *dir_opt);

/* Non-zero when $FLAIRHUBCL_OFFLINE disables downloads. */
int models_offline(void);

/* Repository of a model name ("LC-A_RGB_swintiny-upernet", with or
 * without "IGNF/" or "FLAIR-HUB_"), allocated; NULL when name is an
 * existing file. Fatal (FHCL_EUNSUPPORTED) for a published model that
 * this library cannot run, and (FHCL_EINVAL) for a path that does not
 * exist. */
char *models_repo(const char *name);

/* Local checkpoint for name: an existing file is used as is; otherwise
 * the repository's files in dir/<repo>/, fetched when missing and
 * download is set (fatal FHCL_EOFFLINE otherwise). card_path receives the
 * model card path (NULL when there is none); both results are allocated. */
char *models_resolve(const char *name, const char *dir, int download,
                     char **card_path);

/* Read the input conventions of a model card; returns 0 when the file is
 * missing or holds none. */
int models_read_card(const char *path, struct model_card *card);

/* Built-in class names and colours (0xRRGGBB) of a task, from the
 * FLAIR-HUB QGIS styles; returns 0 when the task is not known. */
int models_nomenclature(const char *task, int ncls, const char *const **names,
                        const unsigned **rgb);

#endif /* FLAIRHUBCL_MODELS_H */

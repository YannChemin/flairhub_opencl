/*
 * MODULE:     libflairhubcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    FLAIR-HUB model list, checkpoint download from Hugging Face
 *             on first use (size and sha256 from the Hugging Face file
 *             listing, progress in a MetaMonitor slot,
 *             https://github.com/YannChemin/MetaMonitor), model card
 *             parsing and class nomenclatures.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "download.h"
#include "json.h"
#include "progress.h"
#include "util.h"

#include "models.h"

#define HF_BASE "https://huggingface.co"
#define HF_ORG  "IGNF"

/* Models published by IGNF (Hugging Face collection "FLAIR-HUB models").
 * Only the single-modality Swin-UperNet ones run here. */
const fhcl_model_entry models_known[] = {
    {"FLAIR-HUB_LC-A_RGB_swintiny-upernet", "aerial RGB", 1},
    {"FLAIR-HUB_LC-A_RGB_swinsmall-upernet", "aerial RGB", 1},
    {"FLAIR-HUB_LC-A_RGB_swinbase-upernet", "aerial RGB", 1},
    {"FLAIR-HUB_LC-A_RGB_swinlarge-upernet", "aerial RGB", 1},
    {"FLAIR-HUB_LC-A_IR_swintiny-upernet", "aerial NIR-R-G", 1},
    {"FLAIR-HUB_LC-A_IR_swinsmall-upernet", "aerial NIR-R-G", 1},
    {"FLAIR-HUB_LC-A_IR_swinbase-upernet", "aerial NIR-R-G", 1},
    {"FLAIR-HUB_LC-A_IR_swinlarge-upernet", "aerial NIR-R-G", 1},
    {"FLAIR-HUB_LC-B_RGB_swinbase-upernet", "aerial RGB", 1},
    {"FLAIR-HUB_LC-B_IR_swinbase-upernet", "aerial NIR-R-G", 1},
    {"FLAIR-HUB_LC-I_swinbase-upernet", "SPOT NIR-R-G", 1},
    {"FLAIR-HUB_LPIS-A_swinbase-upernet", "aerial NIR-R-G", 1},
    {"FLAIR-HUB_LC-A_IR_swinbase-unet", "UNet decoder", 0},
    {"FLAIR-HUB_LC-A_IR_convnextv2tiny-upernet", "ConvNeXt-V2 encoder", 0},
    {"FLAIR-HUB_LC-A_IR_convnextv2base-upernet", "ConvNeXt-V2 encoder", 0},
    {"FLAIR-HUB_LC-A_IR_convnextv2base-unet", "ConvNeXt-V2 encoder", 0},
    {"FLAIR-HUB_LC-D_swinbase-upernet", "multimodal (Sentinel-2 UTAE)", 0},
    {"FLAIR-HUB_LC-F_swinbase-upernet", "multimodal (UTAE)", 0},
    {"FLAIR-HUB_LC-G_utae", "Sentinel time series (UTAE)", 0},
    {"FLAIR-HUB_LC-L_swinbase-upernet", "multimodal (UTAE)", 0},
    {"FLAIR-HUB_LPIS-F_utae", "Sentinel time series (UTAE)", 0},
    {"FLAIR-HUB_LPIS-I_swinbase-upernet", "multimodal (UTAE)", 0},
    {"FLAIR-HUB_LPIS-J_swinbase-upernet", "multimodal (UTAE)", 0},
};
const int models_nknown = (int)(sizeof(models_known) / sizeof(models_known[0]));

static int is_file(const char *path)
{
    struct stat st;

    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

char *models_dir(const char *dir_opt)
{
    const char *env = getenv("FLAIRHUBCL_MODELS");
    char *d;

    if (dir_opt && *dir_opt)
        return G_store(dir_opt);
    if (!env || !*env)
        env = getenv("FLAIRHUB_MODELS");
    if (env && *env)
        return G_store(env);
    if (!getenv("HOME"))
        G_fatal_code(FHCL_EINVAL, _("HOME is not set: give the models "
                                    "folder"));
    G_asprintf(&d, "%s/models/flair-hub", getenv("HOME"));
    return d;
}

int models_offline(void)
{
    const char *e = getenv("FLAIRHUBCL_OFFLINE");

    return e && *e && strcmp(e, "0") != 0;
}

char *models_repo(const char *name)
{
    char *repo;
    size_t l;
    int i;

    if (is_file(name))
        return NULL;
    if (strchr(name, '/') && strncmp(name, "IGNF/", 5) != 0)
        G_fatal_code(FHCL_EINVAL, _("Model <%s>: no such file"), name);
    if (strncmp(name, "IGNF/", 5) == 0)
        name += 5;
    if (strncmp(name, "FLAIR-HUB_", 10) == 0)
        repo = G_store(name);
    else
        G_asprintf(&repo, "FLAIR-HUB_%s", name);
    l = strlen(repo);
    if (l > 12 && strcmp(repo + l - 12, ".safetensors") == 0)
        repo[l - 12] = '\0';
    for (i = 0; i < models_nknown && strcmp(models_known[i].repo, repo); i++)
        ;
    if (i < models_nknown && !models_known[i].supported) {
        char msg[512];

        snprintf(msg, sizeof(msg), "%s", repo);
        G_free(repo);
        G_fatal_code(FHCL_EUNSUPPORTED,
                     _("Model <%s> (%s) is not supported: this library runs "
                       "the single-modality Swin-UperNet models"),
                     msg, models_known[i].inputs);
    }
    if (i == models_nknown)
        G_warning(_("Model <%s> is not in the list of published models"), repo);
    return repo;
}

/* Size and sha256 of the files of a repository, from the Hugging Face
 * file listing. */
struct hf_file {
    long long size;
    char sha256[65];
};

static void hf_listing(const char *repo, const char *weights_name,
                       struct hf_file *weights, struct hf_file *card)
{
    char *url, *text, err[256];
    json *j;
    const json *e;

    G_asprintf(&url, "%s/api/models/%s/%s/tree/main", HF_BASE, HF_ORG, repo);
    text = download_text(url);
    j = json_parse(text, err, sizeof(err));
    G_free(text);
    if (!j || j->type != JSON_ARRAY)
        G_fatal_code(FHCL_ENETWORK,
                     _("Unexpected answer from <%s>%s%s (repository not "
                       "found?)"),
                     url, j ? "" : ": ", j ? "" : err);
    memset(weights, 0, sizeof(*weights));
    memset(card, 0, sizeof(*card));
    weights->size = card->size = -1;
    for (e = j->child; e; e = e->next) {
        const char *path = json_str(e, "path", "");
        const json *lfs = json_get(e, "lfs");

        if (strcmp(path, weights_name) == 0) {
            weights->size = (long long)json_num(e, "size", -1);
            if (lfs)
                snprintf(weights->sha256, sizeof(weights->sha256), "%s",
                         json_str(lfs, "oid", ""));
        }
        else if (strcmp(path, "README.md") == 0)
            card->size = (long long)json_num(e, "size", -1);
    }
    json_free(j);
    if (weights->size < 0)
        G_fatal_code(FHCL_ENETWORK, _("Repository %s/%s lists no file <%s>"),
                     HF_ORG, repo, weights_name);
    G_free(url);
}

char *models_resolve(const char *name, const char *dir, int download,
                     char **card_path)
{
    char *repo = models_repo(name), *path, *url, *wname;
    struct hf_file wf, cf;
    struct mm_slot slot;
    char id[300];

    *card_path = NULL;
    if (!repo) {
        /* A local file: the model card, if any, is the README.md next to
         * it (the layout of a Hugging Face clone or of the download). */
        const char *slash = strrchr(name, '/');

        if (slash)
            G_asprintf(card_path, "%.*s/README.md", (int)(slash - name), name);
        else
            *card_path = G_store("README.md");
        if (!is_file(*card_path)) {
            G_free(*card_path);
            *card_path = NULL;
        }
        return G_store(name);
    }

    G_asprintf(&wname, "%s.safetensors", repo);
    G_asprintf(&path, "%s/%s/%s", dir, repo, wname);
    G_asprintf(card_path, "%s/%s/README.md", dir, repo);
    if (is_file(path) && is_file(*card_path)) {
        G_free(wname);
        G_free(repo);
        return path;
    }
    if (!download || models_offline())
        G_fatal_code(FHCL_EOFFLINE,
                     _("The weights of %s are not in <%s/%s> and downloads "
                       "are disabled%s: fetch them first (flairhubcl fetch "
                       "%s)"),
                     repo, dir, repo,
                     models_offline() ? " (FLAIRHUBCL_OFFLINE)" : "", repo);

    hf_listing(repo, wname, &wf, &cf);
    if (!is_file(path)) {
        /* The load that follows reads as much: plan it now, so that the
         * fraction keeps rising through both stages. */
        progress_plan(PG_DOWNLOAD, wf.size / 1073741824.0);
        progress_plan(PG_LOAD, wf.size / 1073741824.0);
    }
    snprintf(id, sizeof(id), "flairhubcl-download-%s", repo);
    mm_open(&slot, id, id);
    rt_cur->extra_slot = &slot;
    if (!is_file(*card_path)) {
        G_asprintf(&url, "%s/%s/%s/resolve/main/README.md", HF_BASE, HF_ORG,
                   repo);
        download_file(url, *card_path, cf.size > 0 ? cf.size : 0, NULL, NULL);
        G_free(url);
    }
    if (!is_file(path)) {
        G_asprintf(&url, "%s/%s/%s/resolve/main/%s", HF_BASE, HF_ORG, repo,
                   wname);
        progress_begin(PG_DOWNLOAD, wf.size / 1073741824.0);
        download_file(url, path, wf.size, wf.sha256[0] ? wf.sha256 : NULL,
                      &slot);
        progress_end();
        G_free(url);
    }
    rt_cur->extra_slot = NULL;
    snprintf(slot.detail, sizeof(slot.detail), "%s", "downloaded and verified");
    mm_close(&slot, "done");
    G_free(wname);
    G_free(repo);
    return path;
}

/* Numbers of an inline list "[a, b, c]" in s; returns the count. */
static int parse_list(const char *s, double *out, int max)
{
    const char *p = strchr(s, '[');
    int n = 0;

    if (!p)
        return 0;
    p++;
    while (*p && *p != ']' && n < max) {
        char *end;
        double v = strtod(p, &end);

        if (end == p)
            break;
        out[n++] = v;
        p = end;
        while (*p == ',' || isspace((unsigned char)*p))
            p++;
    }
    return n;
}

/* Model cards end their training configuration with
 *     - Input channels:
 *         - AERIAL_RGBI : [4,1,2]
 *     - Input normalization (custom):
 *         - AERIAL_RGBI:
 *             mean: [106.59, 105.66, 111.35]
 *             std:  [39.78, 52.23, 45.62]
 * Only the first modality listed is read. */
int models_read_card(const char *path, struct model_card *card)
{
    FILE *fp;
    char buf[1024];
    int section = 0; /* 1 channels, 2 normalisation. */

    memset(card, 0, sizeof(*card));
    if (!path || !(fp = fopen(path, "r")))
        return 0;
    while (fgets(buf, sizeof(buf), fp)) {
        char *t = buf;

        while (isspace((unsigned char)*t))
            t++;
        if (strncmp(t, "- Input channels", 16) == 0) {
            section = 1;
            continue;
        }
        if (strncmp(t, "- Input normalization", 21) == 0) {
            section = 2;
            continue;
        }
        if (strncmp(t, "```", 3) == 0 ||
            (section && strncmp(t, "- ", 2) == 0 && !strchr(t, ':')))
            section = 0;
        if (section == 1 && strncmp(t, "- ", 2) == 0 && card->nch == 0) {
            double v[FH_MAX_CH];
            char *c = strchr(t, ':');
            int i, n;

            if (!c)
                continue;
            snprintf(card->modality, sizeof(card->modality), "%.*s",
                     (int)(c - t - 2), t + 2);
            {
                char *e = card->modality + strlen(card->modality);

                while (e > card->modality && isspace((unsigned char)e[-1]))
                    *--e = '\0';
            }
            n = parse_list(c, v, FH_MAX_CH);
            for (i = 0; i < n; i++)
                card->channels[i] = (int)v[i];
            card->nch = n;
        }
        else if (section == 2 && strncmp(t, "mean:", 5) == 0 && !card->nmean)
            card->nmean = parse_list(t, card->mean, FH_MAX_CH);
        else if (section == 2 && strncmp(t, "std:", 4) == 0 && !card->nstd)
            card->nstd = parse_list(t, card->std, FH_MAX_CH);
    }
    fclose(fp);
    return card->nch > 0;
}

/* Built-in nomenclatures (the QGIS styles in FLAIR-HUB color-styles), used
 * when the configuration gives no class names. */
static const char *const cosia_names[] = {"building",
                                          "greenhouse",
                                          "swimming pool",
                                          "impervious surface",
                                          "pervious surface",
                                          "bare soil",
                                          "water",
                                          "snow",
                                          "herbaceous vegetation",
                                          "agricultural land",
                                          "plowed land",
                                          "vineyard",
                                          "deciduous",
                                          "coniferous",
                                          "brushwood",
                                          "clear cut",
                                          "ligneous",
                                          "mixed",
                                          "undefined"};
static const unsigned cosia_rgb[] = {
    0xce7079, 0xb9e2d4, 0x62d0ff, 0xa6aab7, 0x987752, 0xbbb096, 0x3375a1,
    0xe9effe, 0x8cd76a, 0xdecf55, 0xd0a349, 0xb08290, 0x4c9129, 0x126421,
    0xb5c335, 0xe48e4d, 0x222222, 0x222222, 0x222222};
static const char *const lpis_names[] = {"grasses",
                                         "wheat",
                                         "barley",
                                         "maize",
                                         "other cereals",
                                         "rice",
                                         "flax/hemp/tobacco",
                                         "sunflower",
                                         "rapeseed",
                                         "other oilseed crops",
                                         "soy",
                                         "other protein crops",
                                         "fodder legumes",
                                         "beetroots",
                                         "potatoes",
                                         "other arable crops",
                                         "vineyard",
                                         "olive groves",
                                         "fruits orchards",
                                         "nut orchards",
                                         "other permanent crops",
                                         "mixed crops",
                                         "background"};
static const unsigned lpis_rgb[] = {
    0x92d050, 0xd7e600, 0xe0e000, 0xfff100, 0xffff00, 0xe8e8e8,
    0xdceaf7, 0xd29ead, 0xd29ed0, 0xffbe99, 0xffc000, 0xff9000,
    0x009999, 0x808000, 0xa7a700, 0x89896d, 0xf2cfee, 0x6f6633,
    0xac8141, 0x996633, 0x80c1d7, 0x000000, 0x000000};

int models_nomenclature(const char *task, int ncls, const char *const **names,
                        const unsigned **rgb)
{
    if (strstr(task, "COSIA") && ncls == 19) {
        *names = cosia_names;
        *rgb = cosia_rgb;
        return 1;
    }
    if (strstr(task, "LPIS") && ncls == 23) {
        *names = lpis_names;
        *rgb = lpis_rgb;
        return 1;
    }
    *names = NULL;
    *rgb = NULL;
    return 0;
}

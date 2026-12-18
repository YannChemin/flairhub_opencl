/*
 * MODULE:     libflairhubcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Reader of the upstream zonal configuration
 *             (flair_zonal_detection config_zonal_detection.yaml).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdlib.h>
#include <string.h>

#include "util.h"
#include "yamlcfg.h"

static const char *const mono_keys[] = {"AERIAL_RGBI", "AERIAL-RLT_PAN",
                                        "DEM_ELEV", "SPOT_RGBI"};
static const char *const multi_keys[] = {"SENTINEL2_TS", "SENTINEL1-ASC_TS",
                                         "SENTINEL1-DESC_TS"};

static int is_mono(const char *mod)
{
    int i;

    for (i = 0; i < 4; i++)
        if (strcmp(mod, mono_keys[i]) == 0)
            return 1;
    return 0;
}

static void copy(char *dst, size_t len, const char *src, const char *what)
{
    if (strlen(src) >= len)
        G_fatal_code(FHCL_EINVAL, _("Configuration: %s is too long"), what);
    memcpy(dst, src, strlen(src) + 1);
}

static void read_config(const char *path, fhcl_config *cfg)
{
    struct ynode *y = yaml_load(path);
    const struct ynode *inputs = yaml_get(y, "modalities.inputs"), *mod, *tasks;
    double v[FHCL_MAX_CHANNELS];
    int i, n;
    const char *s;

    if ((s = yaml_str(yaml_key(y, "output_path"))))
        copy(cfg->output_dir, sizeof(cfg->output_dir), s, "output_path");
    if ((s = yaml_str(yaml_key(y, "output_name"))))
        copy(cfg->output_name, sizeof(cfg->output_name), s, "output_name");
    if ((s = yaml_str(yaml_key(y, "output_type")))) {
        if (strcmp(s, "argmax") && strcmp(s, "class_prob"))
            G_fatal_code(FHCL_EINVAL,
                         _("Configuration: output_type <%s> is neither "
                           "argmax nor class_prob"),
                         s);
        cfg->output_type = strcmp(s, "class_prob") == 0 ? FHCL_OUTPUT_CLASS_PROB
                                                        : FHCL_OUTPUT_ARGMAX;
    }
    if (yaml_key(y, "cog_conversion"))
        cfg->cog =
            yaml_bool(yaml_key(y, "cog_conversion"), 1, "cog_conversion");
    if ((s = yaml_str(yaml_key(y, "model_weights"))))
        copy(cfg->model, sizeof(cfg->model), s, "model_weights");
    if (yaml_key(y, "use_gpu"))
        cfg->use_gpu = yaml_bool(yaml_key(y, "use_gpu"), 1, "use_gpu");
    cfg->tile = (int)yaml_num(yaml_key(y, "img_pixels_detection"), 0,
                              "img_pixels_detection");
    cfg->margin = (int)yaml_num(yaml_key(y, "margin"), -1, "margin");
    cfg->resolution =
        yaml_num(yaml_key(y, "output_px_meters"), 0, "output_px_meters");
    if (yaml_bool(yaml_key(y, "write_dataframe"), 0, "write_dataframe"))
        G_warning(_("write_dataframe is not supported: no slicing "
                    "GeoPackage is written"));

    if (!inputs || inputs->kind != Y_MAP)
        G_fatal_code(FHCL_EINVAL,
                     _("Configuration <%s> has no "
                       "modalities.inputs"),
                     path);
    for (i = 0; i < inputs->n; i++) {
        if (!yaml_bool(inputs->kids[i], 0, inputs->keys[i]))
            continue;
        if (!is_mono(inputs->keys[i])) {
            int k;

            for (k = 0; k < 3; k++)
                if (strcmp(inputs->keys[i], multi_keys[k]) == 0)
                    G_fatal_code(FHCL_EUNSUPPORTED,
                                 _("Modality %s is active: time-series "
                                   "(UTAE) models are not supported"),
                                 inputs->keys[i]);
            G_fatal_code(FHCL_EINVAL, _("Unknown modality <%s>"),
                         inputs->keys[i]);
        }
        if (cfg->modality[0])
            G_fatal_code(FHCL_EUNSUPPORTED,
                         _("Modalities %s and %s are both active: multimodal "
                           "models are not supported"),
                         cfg->modality, inputs->keys[i]);
        copy(cfg->modality, sizeof(cfg->modality), inputs->keys[i], "modality");
    }
    if (!cfg->modality[0])
        G_fatal_code(FHCL_EINVAL, _("Configuration <%s>: no active modality"),
                     path);

    mod = yaml_get(yaml_key(y, "modalities"), cfg->modality);
    if (strcmp(cfg->modality, "DEM_ELEV") == 0 &&
        yaml_bool(yaml_key(mod, "calc_elevation"), 0, "calc_elevation"))
        G_fatal_code(FHCL_EUNSUPPORTED,
                     _("DEM_ELEV with calc_elevation is not supported"));
    if ((s = yaml_str(yaml_key(mod, "input_img_path"))))
        copy(cfg->input, sizeof(cfg->input), s, "input_img_path");
    if ((n = yaml_nums(yaml_key(mod, "channels"), v, FHCL_MAX_CHANNELS,
                       "channels")) > 0) {
        cfg->input_conv.nch = n;
        for (i = 0; i < n; i++)
            cfg->input_conv.channels[i] = (int)v[i];
    }
    if ((s = yaml_str(yaml_get(mod, "normalization.type")))) {
        if (strcmp(s, "custom") == 0)
            cfg->input_conv.norm = FHCL_NORM_CUSTOM;
        else if (strcmp(s, "scaling") == 0)
            cfg->input_conv.norm = FHCL_NORM_SCALING;
        else if (strcmp(s, "without") == 0)
            cfg->input_conv.norm = FHCL_NORM_WITHOUT;
        else
            G_fatal_code(FHCL_EINVAL,
                         _("Configuration: normalization type <%s> is not "
                           "custom, scaling or without"),
                         s);
        cfg->has_norm = 1;
    }
    if ((n = yaml_nums(yaml_get(mod, "normalization.means"),
                       cfg->input_conv.mean, FHCL_MAX_CHANNELS, "means")) > 0)
        cfg->nmean = n;
    if ((n = yaml_nums(yaml_get(mod, "normalization.stds"), cfg->input_conv.std,
                       FHCL_MAX_CHANNELS, "stds")) > 0)
        cfg->nstd = n;

    tasks = yaml_key(y, "tasks");
    if (tasks && tasks->kind == Y_SEQ)
        for (i = 0; i < tasks->n && cfg->ntasks < FHCL_MAX_TASKS; i++) {
            const struct ynode *t = tasks->kids[i],
                               *names = yaml_key(t, "class_names");
            int k, ti = cfg->ntasks;

            if (!(s = yaml_str(yaml_key(t, "name"))))
                G_fatal_code(FHCL_EINVAL,
                             _("Configuration: task %d has no name"), i + 1);
            copy(cfg->task[ti].name, sizeof(cfg->task[ti].name), s, "task");
            cfg->task[ti].active =
                yaml_bool(yaml_key(t, "active"), 0, "active");
            if (names && names->kind == Y_MAP) {
                for (k = 0; k < names->n && k < FHCL_MAX_CLASSES; k++) {
                    if (atoi(names->keys[k]) != k)
                        G_fatal_code(FHCL_EINVAL,
                                     _("Configuration: class_names of task "
                                       "%s must be numbered 0, 1, ..."),
                                     cfg->task[ti].name);
                    cfg->task[ti].names[k] = G_store(
                        yaml_str(names->kids[k]) ? yaml_str(names->kids[k])
                                                 : "");
                }
                cfg->task[ti].nnames = k;
            }
            if (cfg->task[ti].active) {
                size_t l = strlen(cfg->tasks_active);

                if (l + strlen(cfg->task[ti].name) + 2 >
                    sizeof(cfg->tasks_active))
                    G_fatal_code(FHCL_EINVAL, _("Configuration: too many "
                                                "active tasks"));
                snprintf(cfg->tasks_active + l, sizeof(cfg->tasks_active) - l,
                         "%s%s", l ? "," : "", cfg->task[ti].name);
            }
            cfg->ntasks++;
        }
    yaml_free(y);
}

int fhcl_config_read(const char *path, fhcl_config *cfg, char *err,
                     size_t errlen)
{
    /* Messages (the write_dataframe warning) go to stderr. */
    static __thread struct fhcl_rt rt;
    struct rt_frame fr;

    if (!path || !cfg)
        return rt_error(FHCL_EINVAL, err, errlen, "No configuration");
    memset(cfg, 0, sizeof(*cfg));
    cfg->use_gpu = -1;
    cfg->margin = -1;
    cfg->output_type = -1;
    cfg->cog = -1;
    rt_init(&rt, 1, NULL, NULL, NULL, 0, NULL, NULL);
    RT_ENTER(fr, &rt)
    {
        int code = rt_fail(&fr, err, errlen);

        fhcl_config_free(cfg);
        return code;
    }
    read_config(path, cfg);
    rt_leave(&fr);
    return FHCL_OK;
}

void fhcl_config_free(fhcl_config *cfg)
{
    int t, k;

    if (!cfg)
        return;
    for (t = 0; t < FHCL_MAX_TASKS; t++)
        for (k = 0; k < FHCL_MAX_CLASSES; k++) {
            free(cfg->task[t].names[k]);
            cfg->task[t].names[k] = NULL;
        }
}

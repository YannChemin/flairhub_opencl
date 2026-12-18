/*
 * MODULE:     flairhubcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Command-line front end of libflairhubcl: FLAIR-HUB land-cover
 *             and crop-type inference over large georeferenced images on
 *             any OpenCL device, reading the upstream zonal configuration
 *             file; model fetching, device information and a self-test.
 *             Progress also goes to MetaMonitor
 *             (https://github.com/YannChemin/MetaMonitor).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <getopt.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "flairhubcl.h"

static int verbose = 1;
static int bar_shown;

static void usage(FILE *fp)
{
    fprintf(
        fp,
        "Usage: flairhubcl [options]            run a model over an image\n"
        "       flairhubcl info [--json]        version, devices, models\n"
        "       flairhubcl fetch MODEL...       download models\n"
        "       flairhubcl selftest [--golden DIR]  check against PyTorch\n"
        "\n"
        "FLAIR-HUB land-cover / crop-type inference over a georeferenced "
        "image\n(single-modality Swin-UperNet models) on an OpenCL device.\n"
        "\n"
        "Input and model:\n"
        "  -c, --config FILE      upstream config_zonal_detection.yaml\n"
        "  -i, --input FILE       input image (GeoTIFF or any GDAL raster)\n"
        "  -m, --model NAME|FILE  model repository, e.g. "
        "LC-A_RGB_swinbase-upernet,\n"
        "                         or a local .safetensors file\n"
        "      --models-dir DIR   models folder (default $FLAIRHUBCL_MODELS "
        "or\n"
        "                         $HOME/models/flair-hub)\n"
        "      --no-download      fail instead of fetching missing weights\n"
        "  -l, --list-models      list the published models and exit\n"
        "      --fetch            download the model and print its path\n"
        "      --channels LIST    1-based input bands, e.g. 4,1,2 (default: "
        "model card)\n"
        "      --means LIST       normalisation means (default: model card)\n"
        "      --stds LIST        normalisation standard deviations\n"
        "      --norm TYPE        custom, scaling or without (default "
        "custom)\n"
        "\n"
        "Output:\n"
        "  -o, --output DIR       output folder (default .)\n"
        "  -n, --name NAME        output name prefix (default: input file "
        "name)\n"
        "      --output-type T    argmax (class index) or class_prob\n"
        "      --resolution M     output pixel size (default: the input's)\n"
        "      --no-cog           plain GeoTIFF, no Cloud Optimized GeoTIFF\n"
        "      --tasks LIST       comma-separated tasks to run (default all)\n"
        "      --json             print a JSON summary on stdout\n"
        "\n"
        "Tiling:\n"
        "      --tile PX          tile side, a multiple of 32 (default 2048)\n"
        "      --margin PX        overlap margin per side (default 512)\n"
        "\n"
        "OpenCL:\n"
        "  -d, --device D         auto, gpu or cpu (default auto)\n"
        "      --platform NAME    only platforms whose name contains NAME\n"
        "  -f, --profile P        auto, cpu, igpu, dgpu or egpu (default "
        "auto)\n"
        "  -s, --precision P      fp32 or fp16 weight storage (default fp32)\n"
        "      --kernel-profile   time every kernel and print the table\n"
        "      --list-devices     list the OpenCL devices and exit\n"
        "\n"
        "Validation:\n"
        "      --test-input FILE  safetensors with a normalised tile \"x\" "
        "(C, S, S)\n"
        "      --dump FILE        write features and 1/4-scale logits of "
        "that tile\n"
        "\n"
        "  -q, --quiet            errors and warnings only\n"
        "  -v, --verbose          more messages\n"
        "  -V, --version          print the version\n"
        "  -h, --help             this help\n"
        "\n"
        "Environment: FLAIRHUBCL_MODELS, FLAIRHUBCL_OFFLINE=1, "
        "FLAIRHUBCL_DEVICE,\nFLAIRHUBCL_PROFILE_KERNELS=1.\n");
}

static void die(int code, const char *fmt, ...)
    __attribute__((noreturn, format(printf, 2, 3)));

static void die(int code, const char *fmt, ...)
{
    va_list ap;

    if (bar_shown)
        fputc('\n', stderr);
    fputs("ERROR: ", stderr);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    if (code < 0)
        fprintf(stderr, " [%s]", fhcl_status_name(code));
    fputc('\n', stderr);
    exit(code == FHCL_EINVAL ? 2 : 1);
}

/* Terminal progress bar, on stderr when it is a terminal. */
static void on_progress(void *user, double fraction, const char *stage)
{
    (void)user;
    if (verbose < 1 || !isatty(STDERR_FILENO))
        return;
    fprintf(stderr, "\r%4d%% %-40.40s", (int)(100 * fraction + 0.5),
            stage ? stage : "");
    bar_shown = fraction < 1.0;
    if (fraction >= 1.0)
        fputs("\r\033[K", stderr);
    fflush(stderr);
}

static void on_log(void *user, int level, const char *msg)
{
    (void)user;
    if (bar_shown) {
        fputs("\r\033[K", stderr);
        bar_shown = 0;
    }
    fprintf(stderr, "%s%s\n", level == FHCL_LOG_WARNING ? "WARNING: " : "",
            msg);
}

/* Comma-separated numbers; returns the count. */
static int parse_csv(const char *s, double *out, int max, const char *what)
{
    int n = 0;

    while (*s) {
        char *end;

        if (n == max)
            die(FHCL_EINVAL, "--%s: more than %d values", what, max);
        out[n++] = strtod(s, &end);
        if (end == s)
            die(FHCL_EINVAL, "--%s: invalid list <%s>", what, s);
        s = end;
        if (*s == ',')
            s++;
        else if (*s)
            die(FHCL_EINVAL, "--%s: invalid list", what);
    }
    return n;
}

static int parse_int(const char *s, const char *what)
{
    char *end;
    long v = strtol(s, &end, 10);

    if (end == s || *end)
        die(FHCL_EINVAL, "--%s: <%s> is not an integer", what, s);
    return (int)v;
}

static void json_str(FILE *fp, const char *s)
{
    fputc('"', fp);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\')
            fprintf(fp, "\\%c", *s);
        else if ((unsigned char)*s < 0x20)
            fprintf(fp, "\\u%04x", *s);
        else
            fputc(*s, fp);
    }
    fputc('"', fp);
}

static const char *upower_state(void)
{
    static char buf[64];
    FILE *p = popen("upower -i $(upower -e | grep -i -m1 'line_power\\|AC') "
                    "2>/dev/null | awk '/online/ {print $2}'",
                    "r");

    strcpy(buf, "unknown");
    if (p) {
        if (fgets(buf, sizeof(buf), p))
            buf[strcspn(buf, "\n")] = '\0';
        pclose(p);
        if (strcmp(buf, "yes") == 0)
            strcpy(buf, "mains");
        else if (strcmp(buf, "no") == 0)
            strcpy(buf, "battery");
        else if (!*buf)
            strcpy(buf, "unknown");
    }
    return buf;
}

/* ---------------------------------------------------------------------
 * Subcommands. */

static int cmd_info(int argc, char **argv)
{
    int json = argc > 1 && strcmp(argv[1], "--json") == 0, n, i;
    const fhcl_model_entry *list;
    fhcl_ctx_options o;
    fhcl_ctx *ctx;
    char dir[1024], path[1200], err[512];

    if (fhcl_default_models_dir(dir, sizeof(dir)) != FHCL_OK)
        snprintf(dir, sizeof(dir), "?");
    fhcl_ctx_options_default(&o);
    o.metamonitor = 0;
    ctx = fhcl_ctx_create(&o, err, sizeof(err));
    n = fhcl_models_list(&list);
    if (json) {
        printf("{\"version\": \"%s\", \"abi\": %d, \"offline\": %s, "
               "\"models_dir\": ",
               fhcl_version(), fhcl_abi_version(),
               fhcl_offline() ? "true" : "false");
        json_str(stdout, dir);
        printf(", \"devices\": ");
        fhcl_list_devices(stdout, 1);
        if (ctx) {
            printf(", \"device\": ");
            json_str(stdout, fhcl_ctx_device_name(ctx));
            printf(", \"platform\": ");
            json_str(stdout, fhcl_ctx_platform_name(ctx));
            printf(", \"profile\": \"%s\", \"profile_reason\": ",
                   fhcl_profile_name(fhcl_ctx_profile(ctx)));
            json_str(stdout, fhcl_ctx_profile_reason(ctx));
        }
        else {
            printf(", \"device\": null, \"device_error\": ");
            json_str(stdout, err);
        }
        printf(", \"models\": [");
        for (i = 0; i < n; i++) {
            int st =
                fhcl_weights_status(list[i].repo, NULL, path, sizeof(path));

            printf("%s{\"repo\": \"%s\", \"inputs\": \"%s\", "
                   "\"supported\": %s, \"weights\": %s}",
                   i ? ", " : "", list[i].repo, list[i].inputs,
                   list[i].supported ? "true" : "false",
                   st == 1 ? "true" : "false");
        }
        printf("]}\n");
    }
    else {
        printf("flairhubcl %s (ABI %d)%s\n", fhcl_version(), fhcl_abi_version(),
               fhcl_offline() ? ", offline" : "");
        printf("OpenCL devices:\n");
        fhcl_list_devices(stdout, 0);
        if (ctx)
            printf("Selected: %s [%s], profile %s (%s)\n",
                   fhcl_ctx_device_name(ctx), fhcl_ctx_platform_name(ctx),
                   fhcl_profile_name(fhcl_ctx_profile(ctx)),
                   fhcl_ctx_profile_reason(ctx));
        else
            printf("No usable device: %s\n", err);
        printf("Models folder: %s\n", dir);
        for (i = 0; i < n; i++) {
            int st =
                fhcl_weights_status(list[i].repo, NULL, path, sizeof(path));

            printf("  %-44s %-30s %-13s %s\n", list[i].repo, list[i].inputs,
                   list[i].supported ? "supported" : "not supported",
                   st == 1 ? "downloaded" : "");
        }
    }
    fhcl_ctx_destroy(ctx);
    return ctx ? 0 : 1;
}

static int cmd_fetch(int argc, char **argv)
{
    const char *dir = NULL;
    char path[1200], err[1024];
    int i, n = 0;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--models-dir") == 0 && i + 1 < argc) {
            dir = argv[++i];
            continue;
        }
        if (strcmp(argv[i], "-q") == 0) {
            verbose = 0;
            continue;
        }
        if (fhcl_fetch(argv[i], dir, verbose, on_progress, NULL, path,
                       sizeof(path), err, sizeof(err)) != FHCL_OK)
            die(fhcl_last_error(), "%s", err);
        printf("%s\n", path);
        n++;
    }
    if (!n)
        die(FHCL_EINVAL, "fetch: give at least one model");
    return 0;
}

static int cmd_selftest(int argc, char **argv)
{
    const char *golden = NULL, *dir = NULL, *device = NULL;
    fhcl_ctx_options o;
    fhcl_ctx *ctx;
    char err[1024];
    int i, r;

    fhcl_ctx_options_default(&o);
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--golden") == 0 && i + 1 < argc)
            golden = argv[++i];
        else if (strcmp(argv[i], "--models-dir") == 0 && i + 1 < argc)
            dir = argv[++i];
        else if ((strcmp(argv[i], "-d") == 0 ||
                  strcmp(argv[i], "--device") == 0) &&
                 i + 1 < argc)
            device = argv[++i];
        else if ((strcmp(argv[i], "-s") == 0 ||
                  strcmp(argv[i], "--precision") == 0) &&
                 i + 1 < argc) {
            if ((r = fhcl_precision_parse(argv[++i])) < 0)
                die(FHCL_EINVAL, "Invalid precision <%s>", argv[i]);
            o.precision = (fhcl_precision)r;
        }
        else
            die(FHCL_EINVAL, "selftest: unknown argument <%s>", argv[i]);
    }
    o.device = device;
    o.metamonitor = 0;
    ctx = fhcl_ctx_create(&o, err, sizeof(err));
    if (!ctx)
        die(fhcl_last_error(), "%s", err);
    printf("Device: %s [%s], profile %s, %s\n", fhcl_ctx_device_name(ctx),
           fhcl_ctx_platform_name(ctx),
           fhcl_profile_name(fhcl_ctx_profile(ctx)),
           fhcl_ctx_precision(ctx) == FHCL_PRECISION_FP16 ? "fp16" : "fp32");
    r = fhcl_selftest(ctx, golden, dir, stdout, err, sizeof(err));
    fhcl_ctx_destroy(ctx);
    if (r < 0)
        die(r, "%s", err);
    printf("%s\n", r ? "selftest FAILED" : "selftest passed");
    return r ? 1 : 0;
}

/* ---------------------------------------------------------------------
 * Inference. */

int main(int argc, char **argv)
{
    static const struct option opts[] = {
        {"config", required_argument, NULL, 'c'},
        {"input", required_argument, NULL, 'i'},
        {"model", required_argument, NULL, 'm'},
        {"models-dir", required_argument, NULL, 1},
        {"list-models", no_argument, NULL, 'l'},
        {"channels", required_argument, NULL, 2},
        {"means", required_argument, NULL, 3},
        {"stds", required_argument, NULL, 4},
        {"norm", required_argument, NULL, 5},
        {"output", required_argument, NULL, 'o'},
        {"name", required_argument, NULL, 'n'},
        {"output-type", required_argument, NULL, 6},
        {"resolution", required_argument, NULL, 7},
        {"no-cog", no_argument, NULL, 8},
        {"tile", required_argument, NULL, 9},
        {"margin", required_argument, NULL, 10},
        {"device", required_argument, NULL, 'd'},
        {"platform", required_argument, NULL, 11},
        {"profile", required_argument, NULL, 'f'},
        {"precision", required_argument, NULL, 's'},
        {"test-input", required_argument, NULL, 12},
        {"dump", required_argument, NULL, 13},
        {"fetch", no_argument, NULL, 14},
        {"no-download", no_argument, NULL, 15},
        {"json", no_argument, NULL, 16},
        {"kernel-profile", no_argument, NULL, 17},
        {"list-devices", no_argument, NULL, 18},
        {"tasks", required_argument, NULL, 19},
        {"quiet", no_argument, NULL, 'q'},
        {"verbose", no_argument, NULL, 'v'},
        {"version", no_argument, NULL, 'V'},
        {"help", no_argument, NULL, 'h'},
        {NULL, 0, NULL, 0}};
    fhcl_config cfg;
    fhcl_ctx_options co;
    fhcl_model_options mo;
    fhcl_zonal_options zo;
    fhcl_model_info info;
    fhcl_input in;
    fhcl_ctx *ctx;
    fhcl_model *model;
    const char *config = NULL, *model_name = NULL, *mdir = NULL,
               *test_in = NULL, *dump = NULL, *device = NULL, *platform = NULL,
               *input = NULL, *output = NULL, *name = NULL, *norm = NULL,
               *type = NULL, *tasks = NULL;
    double o_ch[FHCL_MAX_CHANNELS], o_mean[FHCL_MAX_CHANNELS],
        o_std[FHCL_MAX_CHANNELS], o_res = 0;
    int n_ch = 0, n_mean = 0, n_std = 0, o_tile = 0, o_margin = -1, o_nocog = 0,
        list = 0, fetch = 0, no_download = 0, json = 0, kprof = 0,
        profile = FHCL_PROFILE_AUTO, precision = FHCL_PRECISION_FP32,
        have_config = 0, c, i, t;
    char err[1024], slot_id[300], slot_name[300], outname[512];
    struct timespec t0, t1;

    if (argc > 1 && strcmp(argv[1], "info") == 0)
        return cmd_info(argc - 1, argv + 1);
    if (argc > 1 && strcmp(argv[1], "fetch") == 0)
        return cmd_fetch(argc - 1, argv + 1);
    if (argc > 1 && strcmp(argv[1], "selftest") == 0)
        return cmd_selftest(argc - 1, argv + 1);

    while ((c = getopt_long(argc, argv, "c:i:m:lo:n:d:f:s:qvVh", opts, NULL)) !=
           -1) {
        switch (c) {
        case 'c':
            config = optarg;
            break;
        case 'i':
            input = optarg;
            break;
        case 'm':
            model_name = optarg;
            break;
        case 1:
            mdir = optarg;
            break;
        case 'l':
            list = 1;
            break;
        case 2:
            n_ch = parse_csv(optarg, o_ch, FHCL_MAX_CHANNELS, "channels");
            break;
        case 3:
            n_mean = parse_csv(optarg, o_mean, FHCL_MAX_CHANNELS, "means");
            break;
        case 4:
            n_std = parse_csv(optarg, o_std, FHCL_MAX_CHANNELS, "stds");
            break;
        case 5:
            norm = optarg;
            break;
        case 'o':
            output = optarg;
            break;
        case 'n':
            name = optarg;
            break;
        case 6:
            type = optarg;
            break;
        case 7:
            o_res = strtod(optarg, NULL);
            if (o_res <= 0)
                die(FHCL_EINVAL, "--resolution must be positive");
            break;
        case 8:
            o_nocog = 1;
            break;
        case 9:
            o_tile = parse_int(optarg, "tile");
            break;
        case 10:
            o_margin = parse_int(optarg, "margin");
            break;
        case 'd':
            device = optarg;
            break;
        case 11:
            platform = optarg;
            break;
        case 'f':
            if ((profile = fhcl_profile_parse(optarg)) < 0)
                die(FHCL_EINVAL, "Invalid profile <%s>", optarg);
            break;
        case 's':
            if ((precision = fhcl_precision_parse(optarg)) < 0)
                die(FHCL_EINVAL, "Invalid precision <%s>", optarg);
            break;
        case 12:
            test_in = optarg;
            break;
        case 13:
            dump = optarg;
            break;
        case 14:
            fetch = 1;
            break;
        case 15:
            no_download = 1;
            break;
        case 16:
            json = 1;
            break;
        case 17:
            kprof = 1;
            break;
        case 18:
            fhcl_list_devices(stdout, 0);
            return 0;
        case 19:
            tasks = optarg;
            break;
        case 'q':
            verbose = 0;
            break;
        case 'v':
            verbose = 2;
            break;
        case 'V':
            printf("flairhubcl %s\n", fhcl_version());
            return 0;
        case 'h':
            usage(stdout);
            return 0;
        default:
            usage(stderr);
            return 2;
        }
    }
    if (optind < argc) {
        usage(stderr);
        die(FHCL_EINVAL, "Unexpected argument <%s>", argv[optind]);
    }
    if (list) {
        char *a[] = {"info", NULL};

        return cmd_info(1, a);
    }
    if (!!test_in != !!dump)
        die(FHCL_EINVAL, "--test-input and --dump go together");

    memset(&cfg, 0, sizeof(cfg));
    if (config) {
        if (fhcl_config_read(config, &cfg, err, sizeof(err)) != FHCL_OK)
            die(fhcl_last_error(), "%s", err);
        have_config = 1;
        if (!device && cfg.use_gpu == 0)
            device = "cpu"; /* -d on the command line takes precedence. */
        if (!model_name && cfg.model[0])
            model_name = cfg.model;
    }
    if (!model_name)
        die(FHCL_EINVAL, "No model: give --model (see flairhubcl info) or "
                         "model_weights in the configuration");
    if (fetch) {
        char path[1200];

        if (fhcl_fetch(model_name, mdir, verbose, on_progress, NULL, path,
                       sizeof(path), err, sizeof(err)) != FHCL_OK)
            die(fhcl_last_error(), "%s", err);
        printf("%s\n", path);
        return 0;
    }

    /* Zonal options: defaults < configuration < command line. */
    fhcl_zonal_options_default(&zo);
    if (have_config) {
        if (cfg.tile > 0)
            zo.tile = cfg.tile;
        if (cfg.margin >= 0)
            zo.margin = cfg.margin;
        if (cfg.resolution > 0)
            zo.resolution = cfg.resolution;
        if (cfg.output_type >= 0)
            zo.output_type = (fhcl_output_type)cfg.output_type;
        if (cfg.cog >= 0)
            zo.cog = cfg.cog;
        if (cfg.output_name[0])
            zo.output_name = cfg.output_name;
        if (cfg.tasks_active[0])
            zo.tasks = cfg.tasks_active;
        if (!input && cfg.input[0])
            input = cfg.input;
        if (!output && cfg.output_dir[0])
            output = cfg.output_dir;
    }
    if (o_tile)
        zo.tile = o_tile;
    if (o_margin >= 0)
        zo.margin = o_margin;
    if (o_res > 0)
        zo.resolution = o_res;
    if (o_nocog)
        zo.cog = 0;
    if (name)
        zo.output_name = name;
    if (tasks)
        zo.tasks = tasks;
    if (type) {
        if (strcmp(type, "argmax") == 0)
            zo.output_type = FHCL_OUTPUT_ARGMAX;
        else if (strcmp(type, "class_prob") == 0)
            zo.output_type = FHCL_OUTPUT_CLASS_PROB;
        else
            die(FHCL_EINVAL, "--output-type must be argmax or class_prob");
    }
    if (!output)
        output = ".";
    if (!test_in && !input)
        die(FHCL_EINVAL, "No input image: give --input or input_img_path in "
                         "the configuration");

    /* MetaMonitor slot named after the run. */
    if (test_in)
        snprintf(outname, sizeof(outname), "test");
    else if (zo.output_name)
        snprintf(outname, sizeof(outname), "%s", zo.output_name);
    else {
        const char *b = strrchr(input, '/');
        char *dot;

        snprintf(outname, sizeof(outname), "%s", b ? b + 1 : input);
        if ((dot = strrchr(outname, '.')))
            *dot = '\0';
    }
    snprintf(slot_id, sizeof(slot_id), "flairhubcl-%s", outname);
    snprintf(slot_name, sizeof(slot_name), "flairhubcl %s", outname);

    fhcl_ctx_options_default(&co);
    co.device = device;
    co.platform = platform;
    co.profile = (fhcl_profile)profile;
    co.precision = (fhcl_precision)precision;
    co.verbose = verbose;
    co.kernel_profile = kprof;
    co.slot_id = slot_id;
    co.slot_name = slot_name;
    co.progress = on_progress;
    co.log = on_log;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    ctx = fhcl_ctx_create(&co, err, sizeof(err));
    if (!ctx)
        die(fhcl_last_error(), "%s", err);

    fhcl_model_options_default(&mo);
    mo.models_dir = mdir;
    mo.download = !no_download;
    model = fhcl_model_load(ctx, model_name, &mo, err, sizeof(err));
    if (!model)
        die(fhcl_last_error(), "%s", err);
    fhcl_model_info_get(model, &info);
    if (have_config && strcmp(cfg.modality, info.modality) != 0)
        die(FHCL_EINVAL,
            "The configuration's active modality is %s, the model's encoder "
            "is %s",
            cfg.modality, info.modality);

    if (test_in) {
        if (fhcl_test_tile(model, test_in, dump, err, sizeof(err)) != FHCL_OK)
            die(fhcl_last_error(), "%s", err);
        if (verbose)
            fprintf(stderr, "Wrote <%s>\n", dump);
    }
    else {
        char bands[160] = "";

        /* Input conventions: model card < configuration < command line. */
        in = info.input;
        if (have_config) {
            if (cfg.input_conv.nch) {
                in.nch = cfg.input_conv.nch;
                memcpy(in.channels, cfg.input_conv.channels,
                       sizeof(in.channels));
            }
            if (cfg.has_norm)
                in.norm = cfg.input_conv.norm;
            if (cfg.nmean)
                memcpy(in.mean, cfg.input_conv.mean, sizeof(in.mean));
            if (cfg.nstd)
                memcpy(in.std, cfg.input_conv.std, sizeof(in.std));
            if ((cfg.nmean && cfg.nmean != in.nch) ||
                (cfg.nstd && cfg.nstd != in.nch))
                die(FHCL_EINVAL,
                    "The configuration gives %d means and %d standard "
                    "deviations for %d channels",
                    cfg.nmean, cfg.nstd, in.nch);
            for (t = 0; t < cfg.ntasks; t++) {
                int k;

                for (k = 0; k < info.ntasks; k++)
                    if (strcmp(info.task[k].name, cfg.task[t].name) == 0 &&
                        cfg.task[t].nnames &&
                        fhcl_model_set_class_names(
                            model, k, cfg.task[t].nnames,
                            (const char *const *)cfg.task[t].names, err,
                            sizeof(err)) != FHCL_OK)
                        die(FHCL_EINVAL, "%s", err);
            }
        }
        if (n_ch) {
            in.nch = n_ch;
            for (i = 0; i < n_ch; i++)
                in.channels[i] = (int)o_ch[i];
        }
        if (n_mean) {
            if (n_mean != in.nch)
                die(FHCL_EINVAL, "--means: %d values for %d channels", n_mean,
                    in.nch);
            memcpy(in.mean, o_mean, sizeof(in.mean));
        }
        if (n_std) {
            if (n_std != in.nch)
                die(FHCL_EINVAL, "--stds: %d values for %d channels", n_std,
                    in.nch);
            memcpy(in.std, o_std, sizeof(in.std));
        }
        if (norm) {
            if (strcmp(norm, "custom") == 0)
                in.norm = FHCL_NORM_CUSTOM;
            else if (strcmp(norm, "scaling") == 0)
                in.norm = FHCL_NORM_SCALING;
            else if (strcmp(norm, "without") == 0)
                in.norm = FHCL_NORM_WITHOUT;
            else
                die(FHCL_EINVAL, "--norm: custom, scaling or without");
        }
        if (in.nch == 0)
            die(FHCL_EINVAL, "No input channels: the model card gives none, "
                             "use --channels");
        if (fhcl_model_set_input(model, &in, err, sizeof(err)) != FHCL_OK)
            die(fhcl_last_error(), "%s", err);
        for (i = 0; i < in.nch; i++)
            snprintf(bands + strlen(bands), sizeof(bands) - strlen(bands),
                     "%s%d", i ? "," : "", in.channels[i]);
        if (verbose)
            fprintf(stderr, "Input bands %s, normalisation %s\n", bands,
                    in.norm == FHCL_NORM_CUSTOM    ? "custom"
                    : in.norm == FHCL_NORM_SCALING ? "scaling"
                                                   : "without");
        if (fhcl_zonal_run(model, input, output, &zo, err, sizeof(err)) !=
            FHCL_OK)
            die(fhcl_last_error(), "%s", err);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    if (kprof)
        fhcl_print_kernel_profile(ctx, stderr);
    if (json && !test_in) {
        printf("{\"version\": \"%s\", \"device\": ", fhcl_version());
        json_str(stdout, fhcl_ctx_device_name(ctx));
        printf(", \"profile\": \"%s\", \"precision\": \"%s\", "
               "\"power\": \"%s\", \"model\": ",
               fhcl_profile_name(fhcl_ctx_profile(ctx)),
               fhcl_ctx_precision(ctx) == FHCL_PRECISION_FP16 ? "fp16" : "fp32",
               upower_state());
        json_str(stdout, info.repo[0] ? info.repo : info.path);
        printf(", \"input\": ");
        json_str(stdout, input);
        printf(", \"seconds\": %.2f, \"outputs\": [",
               (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec));
        for (t = 0, i = 0; t < info.ntasks; t++) {
            char path[2048];
            int k;

            if (zo.tasks && *zo.tasks && !strstr(zo.tasks, info.task[t].name))
                continue;
            fhcl_zonal_output_path(model, input, output, &zo, t, path,
                                   sizeof(path));
            printf("%s{\"task\": ", i++ ? ", " : "");
            json_str(stdout, info.task[t].name);
            printf(", \"path\": ");
            json_str(stdout, path);
            printf(", \"output_type\": \"%s\", \"classes\": [",
                   zo.output_type == FHCL_OUTPUT_ARGMAX ? "argmax"
                                                        : "class_prob");
            for (k = 0; k < info.task[t].nclasses; k++) {
                if (k)
                    printf(", ");
                json_str(stdout, fhcl_model_class_name(model, t, k));
            }
            printf("]}");
        }
        printf("]}\n");
    }
    fhcl_model_free(model);
    fhcl_ctx_destroy(ctx);
    fhcl_config_free(&cfg);
    return 0;
}

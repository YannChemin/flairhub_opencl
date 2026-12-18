/*
 * MODULE:     libflairhubcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Per-context runtime: messages to the log callback or
 *             stderr, failures returned to the public entry point instead
 *             of exiting, memory helpers, and progress to the caller's
 *             callback and to a MetaMonitor slot
 *             (https://github.com/YannChemin/MetaMonitor).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "util.h"

__thread struct fhcl_rt *rt_cur;
static __thread struct rt_frame *rt_top;
static __thread int last_error;

/* Settings used by messages outside any call. */
static struct fhcl_rt rt_default = {.verbose = 1};

static struct fhcl_rt *cur(void)
{
    return rt_cur ? rt_cur : &rt_default;
}

static double now(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ---------------------------------------------------------------------
 * MetaMonitor slots. */

/* Copy s into a JSON string body, escaping what JSON requires. */
static void json_esc(FILE *fp, const char *s)
{
    for (; *s; s++) {
        if (*s == '"' || *s == '\\')
            fprintf(fp, "\\%c", *s);
        else if ((unsigned char)*s < 0x20)
            fputc(' ', fp);
        else
            fputc(*s, fp);
    }
}

void mm_write(struct mm_slot *s, const char *state)
{
    char tmp[1100];
    const char *dir;
    FILE *fp;

    if (!s->open)
        return;
    dir = strrchr(s->path, '/');
    snprintf(tmp, sizeof(tmp), "%.*s/.%s.tmp", (int)(dir - s->path), s->path,
             dir + 1);
    fp = fopen(tmp, "w");
    if (!fp)
        return;
    fputs("{\"name\": \"", fp);
    json_esc(fp, s->name);
    fprintf(fp, "\", \"percent\": %d, \"detail\": \"", s->percent);
    json_esc(fp, s->detail);
    fprintf(fp, "\", \"state\": \"%s\", \"pid\": %ld}\n", state,
            (long)getpid());
    if (fclose(fp) != 0 || rename(tmp, s->path) != 0)
        remove(tmp);
    s->last = now();
}

void mm_open(struct mm_slot *s, const char *id, const char *name)
{
    const char *spool = getenv("METAMONITOR_SPOOL");
    char dir[900];
    struct stat st;

    memset(s, 0, sizeof(*s));
    if (spool && *spool)
        snprintf(dir, sizeof(dir), "%s", spool);
    else if (getenv("XDG_RUNTIME_DIR"))
        snprintf(dir, sizeof(dir), "%s/metamonitor/slots",
                 getenv("XDG_RUNTIME_DIR"));
    else
        snprintf(dir, sizeof(dir), "/run/user/%ld/metamonitor/slots",
                 (long)getuid());
    /* The spool belongs to MetaMonitor: report only when it exists. */
    if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode))
        return;
    snprintf(s->path, sizeof(s->path), "%s/%s", dir, id);
    snprintf(s->name, sizeof(s->name), "%s", name);
    s->open = 1;
    mm_write(s, "running");
}

void mm_close(struct mm_slot *s, const char *state)
{
    if (!s->open)
        return;
    if (strcmp(state, "done") == 0)
        s->percent = 100;
    mm_write(s, state);
    s->open = 0;
}

/* ---------------------------------------------------------------------
 * Contexts and failures. */

void rt_init(struct fhcl_rt *rt, int verbose, fhcl_log_fn log,
             fhcl_progress_fn progress, void *user, int metamonitor,
             const char *slot_id, const char *slot_name)
{
    memset(rt, 0, sizeof(*rt));
    rt->verbose = verbose;
    rt->log = log;
    rt->progress = progress;
    rt->user = user;
    rt->metamonitor = metamonitor;
    if (slot_id && *slot_id)
        snprintf(rt->slot_id, sizeof(rt->slot_id), "%s", slot_id);
    else
        snprintf(rt->slot_id, sizeof(rt->slot_id), "flairhubcl-%ld",
                 (long)getpid());
    snprintf(rt->slot_name, sizeof(rt->slot_name), "%s",
             slot_name && *slot_name ? slot_name : rt->slot_id);
    rt->last_pm = -1;
}

void rt_close(struct fhcl_rt *rt, int failed)
{
    if (!failed)
        snprintf(rt->slot.detail, sizeof(rt->slot.detail), "done");
    mm_close(&rt->slot, failed ? "failed" : "done");
}

void rt_push(struct rt_frame *fr, struct fhcl_rt *rt)
{
    fr->prev = rt_top;
    fr->prev_rt = rt_cur;
    rt_top = fr;
    rt_cur = rt;
    /* A call reports its own progress from 0. A nested call on the same
     * runtime (a model load fetching its weights) continues the plan. */
    if (fr->prev_rt != rt) {
        progress_reset(&rt->pg);
        rt->last_pm = -1;
        rt->stage[0] = '\0';
    }
}

void rt_leave(struct rt_frame *fr)
{
    struct fhcl_rt *rt = rt_cur;

    rt_top = fr->prev;
    rt_cur = fr->prev_rt;
    /* Between calls the slot of a context is idle, at 100 %. */
    if (rt && rt != rt_cur && rt->slot.open) {
        if (rt->progress && rt->last_pm < 1000)
            rt->progress(rt->user, 1.0, rt->stage);
        rt->slot.percent = 100;
        snprintf(rt->slot.detail, sizeof(rt->slot.detail), "idle");
        mm_write(&rt->slot, "idle");
    }
}

int rt_fail(struct rt_frame *fr, char *err, size_t errlen)
{
    struct fhcl_rt *rt = rt_cur;
    int code = rt->code ? rt->code : FHCL_ERROR;

    rt_top = fr->prev;
    rt_cur = fr->prev_rt;
    if (err && errlen)
        snprintf(err, errlen, "%s", rt->err);
    last_error = code;
    rt->code = 0;
    return code;
}

int rt_error(int code, char *err, size_t errlen, const char *fmt, ...)
{
    va_list ap;

    if (err && errlen) {
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
    last_error = code;
    return code;
}

int fhcl_last_error(void)
{
    return last_error;
}

/* ---------------------------------------------------------------------
 * Messages. */

static void vlog(int level, const char *prefix, const char *fmt, va_list ap)
{
    struct fhcl_rt *rt = cur();
    char msg[2048];

    /* Warnings show from level 1, like messages. */
    if ((level == FHCL_LOG_WARNING ? 1 : level) > rt->verbose)
        return;
    vsnprintf(msg, sizeof(msg), fmt, ap);
    if (rt->log)
        rt->log(rt->user, level, msg);
    else
        fprintf(stderr, "%s%s\n", prefix, msg);
}

static void vfatal(int code, const char *fmt, va_list ap)
{
    struct fhcl_rt *rt = cur();

    vsnprintf(rt->err, sizeof(rt->err), fmt, ap);
    rt->code = code;
    if (rt->slot.open) {
        snprintf(rt->slot.detail, sizeof(rt->slot.detail), "%s", rt->err);
        mm_write(&rt->slot, "failed");
    }
    if (rt->extra_slot && rt->extra_slot->open) {
        snprintf(rt->extra_slot->detail, sizeof(rt->extra_slot->detail), "%s",
                 rt->err);
        mm_close(rt->extra_slot, "failed");
        rt->extra_slot = NULL;
    }
    if (!rt_top) {
        /* An internal error outside any public call. */
        fprintf(stderr, "libflairhubcl: %s\n", rt->err);
        abort();
    }
    longjmp(rt_top->jb, 1);
}

void G_fatal_error(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vfatal(FHCL_ERROR, fmt, ap);
    va_end(ap);
    abort();
}

void G_fatal_code(int code, const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vfatal(code, fmt, ap);
    va_end(ap);
    abort();
}

void G_warning(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vlog(FHCL_LOG_WARNING, "WARNING: ", fmt, ap);
    va_end(ap);
}

void G_message(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vlog(FHCL_LOG_MESSAGE, "", fmt, ap);
    va_end(ap);
}

void G_verbose_message(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vlog(FHCL_LOG_DETAIL, "", fmt, ap);
    va_end(ap);
}

/* ---------------------------------------------------------------------
 * Memory. */

void *G_malloc(size_t n)
{
    void *p = malloc(n ? n : 1);

    if (!p)
        G_fatal_code(FHCL_ENOMEM, _("Out of memory (%zu bytes)"), n);
    return p;
}

void *G_calloc(size_t m, size_t n)
{
    void *p = calloc(m ? m : 1, n ? n : 1);

    if (!p)
        G_fatal_code(FHCL_ENOMEM, _("Out of memory (%zu x %zu bytes)"), m, n);
    return p;
}

void *G_realloc(void *p, size_t n)
{
    void *q = realloc(p, n ? n : 1);

    if (!q)
        G_fatal_code(FHCL_ENOMEM, _("Out of memory (%zu bytes)"), n);
    return q;
}

void G_free(void *p)
{
    free(p);
}

char *G_store(const char *s)
{
    char *p = strdup(s ? s : "");

    if (!p)
        G_fatal_code(FHCL_ENOMEM, _("Out of memory"));
    return p;
}

int G_asprintf(char **out, const char *fmt, ...)
{
    va_list ap;
    int n;

    va_start(ap, fmt);
    n = vasprintf(out, fmt, ap);
    va_end(ap);
    if (n < 0)
        G_fatal_code(FHCL_ENOMEM, _("Out of memory"));
    return n;
}

/* ---------------------------------------------------------------------
 * Progress. */

void rt_stage(const char *stage)
{
    struct fhcl_rt *rt = rt_cur;

    if (!rt)
        return;
    snprintf(rt->stage, sizeof(rt->stage), "%s", stage);
    snprintf(rt->slot.detail, sizeof(rt->slot.detail), "%s", stage);
}

void rt_report(double fraction)
{
    struct fhcl_rt *rt = rt_cur;
    int pm;

    if (!rt)
        return;
    pm = fraction >= 1.0 ? 1000 : (int)(1000 * fraction);
    if (pm <= rt->last_pm)
        return;
    rt->last_pm = pm;
    if (rt->progress && (pm == 1000 || now() - rt->last_cb >= 0.1)) {
        rt->progress(rt->user, pm / 1000.0, rt->stage);
        rt->last_cb = now();
    }
    if (rt->metamonitor && !rt->slot.open) {
        mm_open(&rt->slot, rt->slot_id, rt->slot_name);
        snprintf(rt->slot.detail, sizeof(rt->slot.detail), "%s", rt->stage);
        /* Do not retry a missing spool at every report. */
        if (!rt->slot.open)
            rt->metamonitor = 0;
    }
    if (rt->slot.open) {
        rt->slot.percent = pm / 10;
        if (pm == 1000 || now() - rt->slot.last >= 1.0)
            mm_write(&rt->slot, "running");
    }
}

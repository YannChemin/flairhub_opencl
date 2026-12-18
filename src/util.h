/* SPDX-License-Identifier: Unlicense */

/* Per-context runtime of libflairhubcl: messages, errors, memory helpers
 * and progress, behind the GRASS GIS-style names the sources were written
 * with (G_fatal_error, G_message, G_malloc, ...).
 *
 * The library never exits: every public entry point pushes a frame with
 * RT_ENTER, and G_fatal_error() records the message and jumps back to it,
 * which returns the error to the caller. The context in use is held per
 * thread, so several contexts can live in one process. Progress goes to
 * the caller's callback and to a MetaMonitor slot
 * (https://github.com/YannChemin/MetaMonitor). */

#ifndef FLAIRHUBCL_UTIL_H
#define FLAIRHUBCL_UTIL_H

#include <setjmp.h>
#include <stddef.h>

#include "flairhubcl.h"
#include "progress.h"

#define _(s) (s)

/* MetaMonitor slot: one JSON file in the spool, replaced atomically. */
struct mm_slot {
    char path[1024];
    char name[128];
    char detail[256];
    double last; /* Time of the last write. */
    int percent;
    int open;
};

struct fhcl_rt {
    int verbose;
    fhcl_log_fn log;
    fhcl_progress_fn progress;
    void *user;
    int metamonitor;
    char slot_id[256], slot_name[128];
    struct mm_slot slot;
    struct mm_slot *extra_slot; /* A download's slot, marked failed too. */
    struct pg_state pg;         /* Progress plan of the current call. */
    char stage[256];            /* Current stage, passed to the callback. */
    double last_cb;             /* Time of the last callback. */
    int last_pm;                /* Last fraction reported, per mille. */
    char err[1024];             /* Message of the last failure. */
    int code;
};

struct rt_frame {
    jmp_buf jb;
    struct rt_frame *prev;
    struct fhcl_rt *prev_rt;
};

/* Runtime of the calling thread's current call (NULL outside one). */
extern __thread struct fhcl_rt *rt_cur;

void rt_init(struct fhcl_rt *rt, int verbose, fhcl_log_fn log,
             fhcl_progress_fn progress, void *user, int metamonitor,
             const char *slot_id, const char *slot_name);
/* Mark the slot done or failed and close it. */
void rt_close(struct fhcl_rt *rt, int failed);

/* Enter a public call on rt:
 *     struct rt_frame fr;
 *     RT_ENTER(fr, rt) return rt_fail(&fr, err, errlen);
 *     ...
 *     rt_leave(&fr);
 * Locals changed after RT_ENTER and used in the failure branch must be
 * volatile. */
#define RT_ENTER(fr, rt)  \
    rt_push(&(fr), (rt)); \
    if (setjmp((fr).jb))
void rt_push(struct rt_frame *fr, struct fhcl_rt *rt);
void rt_leave(struct rt_frame *fr);
/* After a jump: leave the frame, copy the message, return its code. */
int rt_fail(struct rt_frame *fr, char *err, size_t errlen);
/* Record a failure detected before any frame was pushed. */
int rt_error(int code, char *err, size_t errlen, const char *fmt, ...)
    __attribute__((format(printf, 4, 5)));

void G_fatal_error(const char *fmt, ...)
    __attribute__((noreturn, format(printf, 1, 2)));
/* G_fatal_error with a status code (FHCL_E*; the default is FHCL_ERROR). */
void G_fatal_code(int code, const char *fmt, ...)
    __attribute__((noreturn, format(printf, 2, 3)));
void G_warning(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void G_message(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void G_verbose_message(const char *fmt, ...)
    __attribute__((format(printf, 1, 2)));
#define G_debug(level, ...) ((void)0)

void *G_malloc(size_t n);
void *G_calloc(size_t m, size_t n);
void *G_realloc(void *p, size_t n);
void G_free(void *p);
char *G_store(const char *s);
int G_asprintf(char **out, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));

/* Report a fraction of the current call (progress.c calls it). */
void rt_report(double fraction);
/* Name the current stage ("tile 3/16"). */
void rt_stage(const char *stage);

/* A MetaMonitor slot of its own (downloads): open, update, close. */
void mm_open(struct mm_slot *s, const char *id, const char *name);
void mm_write(struct mm_slot *s, const char *state);
void mm_close(struct mm_slot *s, const char *state);

#endif /* FLAIRHUBCL_UTIL_H */

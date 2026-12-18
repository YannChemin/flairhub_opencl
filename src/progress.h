/* SPDX-License-Identifier: Unlicense */

/* Progress of one public call, from its first stage to its last, as a
 * single rising fraction for the caller's callback and the MetaMonitor
 * slot (https://github.com/YannChemin/MetaMonitor). Every stage plans its
 * work up front in units whose cost in seconds is estimated, then
 * measured. */

#ifndef FLAIRHUBCL_PROGRESS_H
#define FLAIRHUBCL_PROGRESS_H

#include <stddef.h>

enum progress_kind {
    PG_DOWNLOAD, /* Checkpoint download, in GiB. */
    PG_LOAD,     /* Checkpoint tensors, in GiB. */
    PG_BUILD,    /* OpenCL program build. */
    PG_TILE,     /* Read, forward pass and write, per million pixels. */
    PG_WRITE,    /* Cloud Optimized GeoTIFF conversion, per million
                  * output pixels. */
    PG_NKINDS
};

struct pg_state {
    double planned[PG_NKINDS], done[PG_NKINDS], seconds[PG_NKINDS];
    int cur;          /* Open kind, or -1. */
    double cur_units; /* Units of the open stage. */
    double frac;      /* Fraction of the open stage done. */
    double t0;        /* Start time of the open stage. */
    double load_total, load_read;
};

/* Start an empty plan (at the start of every public call). */
void progress_reset(struct pg_state *pg);

/* Add units of work of one kind to the call's plan. */
void progress_plan(enum progress_kind k, double units);

/* Start units of work of one kind (planned or not), advance through them
 * with progress_part(), and close them with progress_end(). */
void progress_begin(enum progress_kind k, double units);
void progress_part(double done, double total);
void progress_end(void);

/* Bytes read from the checkpoint, advancing an open PG_LOAD stage. */
void progress_bytes(size_t n);

/* Report 100 %. */
void progress_finish(void);

#endif /* FLAIRHUBCL_PROGRESS_H */

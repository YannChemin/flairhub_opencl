/* SPDX-License-Identifier: Unlicense */

#ifndef FLAIRHUBCL_SAFETENSORS_H
#define FLAIRHUBCL_SAFETENSORS_H

#include <stddef.h>
#include <stdio.h>

#define ST_MAX_DIMS 8

struct st_tensor {
    char *name;
    char dtype[8]; /* F32, F16, BF16, F64, ... */
    int ndim;
    long shape[ST_MAX_DIMS];
    size_t begin, end; /* Byte range in the data section. */
};

struct st_file {
    char *path;
    unsigned char *map; /* Whole file, memory-mapped read-only. */
    size_t size;
    size_t data; /* Offset of the data section. */
    int n;
    struct st_tensor *t;
};

/* Map a safetensors file and parse its header. Fatal on any format error,
 * including a tensor whose byte range does not match its dtype and shape
 * or lies outside the file. */
void st_open(struct st_file *f, const char *path);
void st_close(struct st_file *f);

/* Tensor by name, NULL when absent. */
const struct st_tensor *st_find(const struct st_file *f, const char *name);

/* Number of elements of a tensor. */
size_t st_numel(const struct st_tensor *t);

/* Convert count elements of t, from element first on, to float32 in dst.
 * F32, F16, BF16 and F64 are read; any other dtype is fatal. */
void st_read_f32(const struct st_file *f, const struct st_tensor *t,
                 size_t first, size_t count, float *dst);

/* Writer of float32 tensors whose shapes are known before the data: the
 * header goes first, then every tensor is filled piece by piece with
 * st_write_f32(), in any order. */
struct st_writer {
    FILE *fp;
    char *path;
    int n;
    size_t data;    /* File offset of the data section. */
    size_t *offset; /* Byte offset of each tensor in the data section. */
    size_t *numel;
};

/* Create path with n float32 tensors names[i] of ndim[i] dimensions
 * shapes[i], and string metadata (nmeta key/value pairs, may be 0). */
void st_write_begin(struct st_writer *w, const char *path, int n,
                    const char *const *names, const int *ndim,
                    const long (*shapes)[ST_MAX_DIMS], int nmeta,
                    const char *const *keys, const char *const *values);

/* Write count floats into tensor i from element first on. */
void st_write_f32(struct st_writer *w, int i, size_t first, size_t count,
                  const float *src);

/* Flush and close; fatal when the file could not be written. */
void st_write_end(struct st_writer *w);

#endif /* FLAIRHUBCL_SAFETENSORS_H */

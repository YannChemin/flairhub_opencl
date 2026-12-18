/*
 * MODULE:     libflairhubcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Reader and writer for the safetensors format: an 8-byte
 *             little-endian header length, a JSON header mapping tensor
 *             names to {"dtype", "shape", "data_offsets"} (plus an optional
 *             "__metadata__" object of strings), then the raw little-endian
 *             tensor data.
 *
 * SPDX-License-Identifier: Unlicense
 */

#define _FILE_OFFSET_BITS 64

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "safetensors.h"
#include "util.h"

/* Recursive-descent parser for the subset of JSON that safetensors
 * headers use. Anything else is a format error. */
struct parser {
    const char *start, *s, *end, *path;
};

static void perr(const struct parser *p, const char *what)
{
    G_fatal_code(FHCL_EMODEL, _("Safetensors header of <%s>: %s at byte %ld"),
                 p->path, what, (long)(p->s - p->start));
}

static void skip_ws(struct parser *p)
{
    while (p->s < p->end && isspace((unsigned char)*p->s))
        p->s++;
}

static int peek(struct parser *p, char c)
{
    skip_ws(p);
    return p->s < p->end && *p->s == c;
}

static void expect(struct parser *p, char c)
{
    char what[32];

    if (!peek(p, c)) {
        snprintf(what, sizeof(what), "expected '%c'", c);
        perr(p, what);
    }
    p->s++;
}

static char *parse_string(struct parser *p)
{
    const char *start;
    char *out, *o;

    expect(p, '"');
    start = p->s;
    while (p->s < p->end && *p->s != '"') {
        if (*p->s == '\\')
            p->s++;
        p->s++;
    }
    if (p->s >= p->end)
        perr(p, "unterminated string");
    out = o = G_malloc((size_t)(p->s - start) + 1);
    for (; start < p->s; start++) {
        if (*start == '\\') {
            start++;
            switch (*start) {
            case 'n':
                *o++ = '\n';
                break;
            case 't':
                *o++ = '\t';
                break;
            case 'u': /* Non-ASCII escapes: keep a placeholder. */
                *o++ = '?';
                start += 4;
                break;
            default:
                *o++ = *start;
            }
        }
        else
            *o++ = *start;
    }
    *o = '\0';
    p->s++;
    return out;
}

static long long parse_int(struct parser *p)
{
    char *e;
    long long v;

    skip_ws(p);
    errno = 0;
    v = strtoll(p->s, &e, 10);
    if (e == p->s || errno || e > p->end || v < 0)
        perr(p, "expected a non-negative integer");
    p->s = e;
    return v;
}

static int parse_int_array(struct parser *p, long long *v, int max)
{
    int n = 0;

    expect(p, '[');
    if (peek(p, ']')) {
        p->s++;
        return 0;
    }
    for (;;) {
        if (n == max)
            perr(p, "too many dimensions");
        v[n++] = parse_int(p);
        if (peek(p, ',')) {
            p->s++;
            continue;
        }
        expect(p, ']');
        return n;
    }
}

/* Skip the "__metadata__" object (string values only). */
static void skip_metadata(struct parser *p)
{
    expect(p, '{');
    if (peek(p, '}')) {
        p->s++;
        return;
    }
    for (;;) {
        G_free(parse_string(p));
        expect(p, ':');
        G_free(parse_string(p));
        if (peek(p, ',')) {
            p->s++;
            continue;
        }
        expect(p, '}');
        return;
    }
}

static void parse_tensor(struct parser *p, struct st_tensor *t)
{
    int have_dtype = 0, have_shape = 0, have_off = 0;

    expect(p, '{');
    for (;;) {
        char *key = parse_string(p);

        expect(p, ':');
        if (strcmp(key, "dtype") == 0) {
            char *d = parse_string(p);

            if (strlen(d) >= sizeof(t->dtype))
                perr(p, "unknown dtype");
            strcpy(t->dtype, d);
            G_free(d);
            have_dtype = 1;
        }
        else if (strcmp(key, "shape") == 0) {
            long long v[ST_MAX_DIMS];
            int i;

            t->ndim = parse_int_array(p, v, ST_MAX_DIMS);
            for (i = 0; i < t->ndim; i++)
                t->shape[i] = (long)v[i];
            have_shape = 1;
        }
        else if (strcmp(key, "data_offsets") == 0) {
            long long v[2];

            if (parse_int_array(p, v, 2) != 2 || v[1] < v[0])
                perr(p, "bad data_offsets");
            t->begin = (size_t)v[0];
            t->end = (size_t)v[1];
            have_off = 1;
        }
        else
            perr(p, "unexpected tensor field");
        G_free(key);
        if (peek(p, ',')) {
            p->s++;
            continue;
        }
        expect(p, '}');
        break;
    }
    if (!have_dtype || !have_shape || !have_off)
        perr(p, "incomplete tensor entry");
}

static size_t dtype_size(const char *d)
{
    if (!strcmp(d, "F64") || !strcmp(d, "I64") || !strcmp(d, "U64"))
        return 8;
    if (!strcmp(d, "F32") || !strcmp(d, "I32") || !strcmp(d, "U32"))
        return 4;
    if (!strcmp(d, "F16") || !strcmp(d, "BF16") || !strcmp(d, "I16") ||
        !strcmp(d, "U16"))
        return 2;
    if (!strcmp(d, "I8") || !strcmp(d, "U8") || !strcmp(d, "BOOL") ||
        !strcmp(d, "F8_E4M3") || !strcmp(d, "F8_E5M2"))
        return 1;
    return 0;
}

size_t st_numel(const struct st_tensor *t)
{
    size_t n = 1;
    int i;

    for (i = 0; i < t->ndim; i++)
        n *= (size_t)t->shape[i];
    return n;
}

void st_open(struct st_file *f, const char *path)
{
    struct parser p;
    struct stat st;
    uint64_t hlen;
    int fd, cap = 16, i;

    memset(f, 0, sizeof(*f));
    f->path = G_store(path);
    fd = open(path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st) != 0)
        G_fatal_code(FHCL_EIO, _("Cannot open <%s>: %s"), path,
                     strerror(errno));
    f->size = (size_t)st.st_size;
    if (f->size < 10)
        G_fatal_code(FHCL_EMODEL,
                     _("<%s> is too small to be a safetensors file"), path);
    f->map = mmap(NULL, f->size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (f->map == MAP_FAILED)
        G_fatal_code(FHCL_EIO, _("Cannot map <%s>: %s"), path, strerror(errno));

    memcpy(&hlen, f->map, 8); /* Little-endian hosts only. */
    if (hlen < 2 || hlen > f->size - 8)
        G_fatal_code(FHCL_EMODEL,
                     _("<%s> is not a safetensors file (header length %llu)"),
                     path, (unsigned long long)hlen);
    f->data = 8 + (size_t)hlen;

    p.start = p.s = (const char *)f->map + 8;
    p.end = p.s + hlen;
    p.path = path;
    f->t = G_malloc(cap * sizeof(*f->t));
    expect(&p, '{');
    if (peek(&p, '}'))
        p.s++;
    else
        for (;;) {
            char *name = parse_string(&p);

            expect(&p, ':');
            if (strcmp(name, "__metadata__") == 0) {
                skip_metadata(&p);
                G_free(name);
            }
            else {
                struct st_tensor *t;

                if (f->n == cap)
                    f->t = G_realloc(f->t, (cap *= 2) * sizeof(*f->t));
                t = &f->t[f->n++];
                memset(t, 0, sizeof(*t));
                t->name = name;
                parse_tensor(&p, t);
            }
            if (peek(&p, ',')) {
                p.s++;
                continue;
            }
            expect(&p, '}');
            break;
        }

    for (i = 0; i < f->n; i++) {
        const struct st_tensor *t = &f->t[i];
        size_t es = dtype_size(t->dtype);

        if (es && (t->end - t->begin) != st_numel(t) * es)
            G_fatal_code(FHCL_EMODEL,
                         _("Tensor <%s> of <%s>: %zu bytes for %zu elements "
                           "of %s"),
                         t->name, path, t->end - t->begin, st_numel(t),
                         t->dtype);
        if (f->data + t->end > f->size)
            G_fatal_code(FHCL_EMODEL,
                         _("Tensor <%s> lies beyond the end of <%s>"), t->name,
                         path);
    }
}

void st_close(struct st_file *f)
{
    int i;

    if (f->map && f->map != MAP_FAILED)
        munmap(f->map, f->size);
    for (i = 0; i < f->n; i++)
        G_free(f->t[i].name);
    G_free(f->t);
    G_free(f->path);
    memset(f, 0, sizeof(*f));
}

const struct st_tensor *st_find(const struct st_file *f, const char *name)
{
    int i;

    for (i = 0; i < f->n; i++)
        if (strcmp(f->t[i].name, name) == 0)
            return &f->t[i];
    return NULL;
}

static float half_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f,
             m = h & 0x3ff, bits;
    float out;

    if (e == 0) {
        /* Zero or subnormal: m * 2^-24. */
        out = (float)m * (1.0f / 16777216.0f);
        return sign ? -out : out;
    }
    if (e == 31)
        bits = sign | 0x7f800000u | (m << 13);
    else
        bits = sign | ((e + 112) << 23) | (m << 13);
    memcpy(&out, &bits, 4);
    return out;
}

void st_read_f32(const struct st_file *f, const struct st_tensor *t,
                 size_t first, size_t count, float *dst)
{
    const unsigned char *src = f->map + f->data + t->begin;
    size_t i;

    if (first + count > st_numel(t))
        G_fatal_code(FHCL_EMODEL, _("Read past the end of tensor <%s>"),
                     t->name);
    if (!strcmp(t->dtype, "F32"))
        memcpy(dst, src + first * 4, count * 4);
    else if (!strcmp(t->dtype, "F64"))
        for (i = 0; i < count; i++) {
            double v;

            memcpy(&v, src + (first + i) * 8, 8);
            dst[i] = (float)v;
        }
    else if (!strcmp(t->dtype, "F16"))
        for (i = 0; i < count; i++) {
            uint16_t h;

            memcpy(&h, src + (first + i) * 2, 2);
            dst[i] = half_to_float(h);
        }
    else if (!strcmp(t->dtype, "BF16"))
        for (i = 0; i < count; i++) {
            uint16_t h;
            uint32_t b;

            memcpy(&h, src + (first + i) * 2, 2);
            b = (uint32_t)h << 16;
            memcpy(&dst[i], &b, 4);
        }
    else
        G_fatal_code(FHCL_EMODEL,
                     _("Tensor <%s> of <%s> has dtype %s; F32, F16, BF16 "
                       "or F64 expected"),
                     t->name, f->path, t->dtype);
}

static void put_json_string(FILE *fp, const char *s)
{
    fputc('"', fp);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\')
            fprintf(fp, "\\%c", *s);
        else if ((unsigned char)*s < 0x20)
            fprintf(fp, "\\u%04x", (unsigned char)*s);
        else
            fputc(*s, fp);
    }
    fputc('"', fp);
}

void st_write_begin(struct st_writer *w, const char *path, int n,
                    const char *const *names, const int *ndim,
                    const long (*shapes)[ST_MAX_DIMS], int nmeta,
                    const char *const *keys, const char *const *values)
{
    char *hdr = NULL;
    size_t hsz = 0, off = 0;
    FILE *mem;
    uint64_t hlen;
    int i, d;

    memset(w, 0, sizeof(*w));
    w->path = G_store(path);
    w->n = n;
    w->offset = G_malloc(n * sizeof(size_t));
    w->numel = G_malloc(n * sizeof(size_t));

    mem = open_memstream(&hdr, &hsz);
    if (!mem)
        G_fatal_code(FHCL_ENOMEM, _("Out of memory"));
    fputc('{', mem);
    if (nmeta > 0) {
        fputs("\"__metadata__\":{", mem);
        for (i = 0; i < nmeta; i++) {
            if (i)
                fputc(',', mem);
            put_json_string(mem, keys[i]);
            fputc(':', mem);
            put_json_string(mem, values[i]);
        }
        fputc('}', mem);
    }
    for (i = 0; i < n; i++) {
        size_t ne = 1;

        for (d = 0; d < ndim[i]; d++)
            ne *= (size_t)shapes[i][d];
        w->offset[i] = off;
        w->numel[i] = ne;
        if (i || nmeta > 0)
            fputc(',', mem);
        put_json_string(mem, names[i]);
        fputs(":{\"dtype\":\"F32\",\"shape\":[", mem);
        for (d = 0; d < ndim[i]; d++)
            fprintf(mem, d ? ",%ld" : "%ld", shapes[i][d]);
        fprintf(mem, "],\"data_offsets\":[%zu,%zu]}", off, off + ne * 4);
        off += ne * 4;
    }
    fputc('}', mem);
    /* Pad with spaces so that the data section starts 8-byte aligned. */
    while ((ftell(mem) + 8) % 8)
        fputc(' ', mem);
    fclose(mem);

    w->fp = fopen(path, "wb");
    if (!w->fp)
        G_fatal_code(FHCL_EIO, _("Cannot create <%s>: %s"), path,
                     strerror(errno));
    hlen = hsz;
    if (fwrite(&hlen, 8, 1, w->fp) != 1 || fwrite(hdr, 1, hsz, w->fp) != hsz)
        G_fatal_code(FHCL_EIO, _("Cannot write <%s>: %s"), path,
                     strerror(errno));
    w->data = 8 + hsz;
    free(hdr);
    /* Size the file now: a tensor not filled in reads back as zeros. */
    if (ftruncate(fileno(w->fp), (off_t)(w->data + off)) != 0)
        G_fatal_code(FHCL_EIO, _("Cannot size <%s>: %s"), path,
                     strerror(errno));
}

void st_write_f32(struct st_writer *w, int i, size_t first, size_t count,
                  const float *src)
{
    if (i < 0 || i >= w->n || first + count > w->numel[i])
        G_fatal_code(FHCL_EMODEL, _("Write past the end of tensor %d of <%s>"),
                     i, w->path);
    if (fseeko(w->fp, (off_t)(w->data + w->offset[i] + first * 4), SEEK_SET) !=
            0 ||
        fwrite(src, 4, count, w->fp) != count)
        G_fatal_code(FHCL_EIO, _("Cannot write <%s>: %s"), w->path,
                     strerror(errno));
}

void st_write_end(struct st_writer *w)
{
    if (fclose(w->fp) != 0)
        G_fatal_code(FHCL_EIO, _("Cannot write <%s>: %s"), w->path,
                     strerror(errno));
    G_free(w->offset);
    G_free(w->numel);
    G_free(w->path);
    memset(w, 0, sizeof(*w));
}

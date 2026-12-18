/* SPDX-License-Identifier: Unlicense */

/* SHA-256 (FIPS 180-4), to check downloads against the LFS object id that
 * Hugging Face lists for each file. */

#ifndef FLAIRHUBCL_SHA256_H
#define FLAIRHUBCL_SHA256_H

#include <stddef.h>
#include <stdint.h>

struct sha256 {
    uint32_t h[8];
    uint64_t len; /* Bytes hashed. */
    unsigned char buf[64];
    size_t nbuf;
};

void sha256_init(struct sha256 *s);
void sha256_update(struct sha256 *s, const void *data, size_t n);
/* Lower-case hexadecimal digest, 64 characters and a NUL. */
void sha256_hex(struct sha256 *s, char out[65]);

/* Digest of a file; returns 0, or -1 when it cannot be read. progress
 * (may be NULL) is called with the bytes hashed so far. */
int sha256_file(const char *path, char out[65],
                void (*progress)(double done, double total));

#endif /* FLAIRHUBCL_SHA256_H */

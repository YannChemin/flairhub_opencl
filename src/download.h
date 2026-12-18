/* SPDX-License-Identifier: Unlicense */

#ifndef FLAIRHUBCL_DOWNLOAD_H
#define FLAIRHUBCL_DOWNLOAD_H

#include "util.h"

/* Download url to path unless path already exists. The file is written to
 * path.part (resumed with an HTTP Range request if an earlier download was
 * interrupted), retried on dropped connections and server errors, checked
 * against size (0: unknown) and sha256 (NULL: none), and renamed into
 * place; concurrent processes fetching the same file wait for each other.
 * Missing parent folders are created. Progress advances an open
 * PG_DOWNLOAD stage and the slot (may be NULL). Fatal on failure:
 * FHCL_ENETWORK, FHCL_ECHECKSUM or FHCL_EIO. */
void download_file(const char *url, const char *path, long long size,
                   const char *sha256, struct mm_slot *slot);

/* GET a small text document (an API answer) into an allocated string.
 * Fatal (FHCL_ENETWORK) on failure. */
char *download_text(const char *url);

#endif /* FLAIRHUBCL_DOWNLOAD_H */

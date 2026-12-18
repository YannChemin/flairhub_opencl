/*
 * MODULE:     libflairhubcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Download of missing checkpoints with libcurl: resumable
 *             (.part file and HTTP Range), retried, checked against size
 *             and sha256, atomic and safe against concurrent runs, with
 *             progress in a MetaMonitor slot
 *             (https://github.com/YannChemin/MetaMonitor).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <curl/curl.h>

#include "sha256.h"
#include "util.h"

#include "download.h"

#define ATTEMPTS 6

static pthread_once_t curl_once = PTHREAD_ONCE_INIT;

static void curl_init(void)
{
    curl_global_init(CURL_GLOBAL_DEFAULT);
}

static long long file_size(const char *path)
{
    struct stat st;

    return stat(path, &st) == 0 && S_ISREG(st.st_mode) ? (long long)st.st_size
                                                       : -1;
}

/* mkdir -p of the folder holding path. */
static void make_parent(const char *path)
{
    char *dir = G_store(path), *p;

    if ((p = strrchr(dir, '/')))
        *p = '\0';
    else {
        G_free(dir);
        return;
    }
    for (p = dir + 1; *p; p++) {
        if (*p != '/')
            continue;
        *p = '\0';
        if (mkdir(dir, 0777) != 0 && errno != EEXIST)
            G_fatal_code(FHCL_EIO, _("Unable to create folder <%s>: %s"), dir,
                         strerror(errno));
        *p = '/';
    }
    if (mkdir(dir, 0777) != 0 && errno != EEXIST)
        G_fatal_code(FHCL_EIO, _("Unable to create folder <%s>: %s"), dir,
                     strerror(errno));
    G_free(dir);
}

struct xfer {
    long long offset, total; /* Bytes already on disk, expected size. */
    struct mm_slot *slot;
};

static double now(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int on_progress(void *data, curl_off_t dltotal, curl_off_t dlnow,
                       curl_off_t ultotal, curl_off_t ulnow)
{
    const struct xfer *x = data;
    long long total = x->total ? x->total : x->offset + dltotal;
    double done = (double)(x->offset + dlnow);

    (void)ultotal;
    (void)ulnow;
    if (total <= 0)
        return 0;
    progress_part(done, (double)total);
    if (x->slot && x->slot->open && now() - x->slot->last >= 1.0) {
        x->slot->percent = (int)(100.0 * done / total);
        snprintf(x->slot->detail, sizeof(x->slot->detail), "%.0f / %.0f MiB",
                 done / 1048576.0, total / 1048576.0);
        mm_write(x->slot, "running");
    }
    return 0;
}

/* Transfer errors worth another attempt. */
static int transient(CURLcode rc, long http)
{
    switch (rc) {
    case CURLE_COULDNT_RESOLVE_HOST:
    case CURLE_COULDNT_CONNECT:
    case CURLE_OPERATION_TIMEDOUT:
    case CURLE_PARTIAL_FILE:
    case CURLE_RECV_ERROR:
    case CURLE_SEND_ERROR:
    case CURLE_GOT_NOTHING:
    case CURLE_SSL_CONNECT_ERROR:
    case CURLE_HTTP2:
    case CURLE_HTTP2_STREAM:
        return 1;
    case CURLE_HTTP_RETURNED_ERROR:
        return http == 429 || http >= 500;
    default:
        return 0;
    }
}

static void common_opts(CURL *curl, const char *url, char *err)
{
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, err);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "flairhubcl/" FHCL_VERSION);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    /* Give up on a stalled transfer: below 1 KiB/s for a minute. */
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
}

struct membuf {
    char *p;
    size_t n;
};

static size_t on_text(char *data, size_t size, size_t nmemb, void *user)
{
    struct membuf *b = user;
    size_t n = size * nmemb;

    if (b->n + n > (16u << 20))
        return 0; /* An API answer is small; refuse anything else. */
    b->p = G_realloc(b->p, b->n + n + 1);
    memcpy(b->p + b->n, data, n);
    b->n += n;
    b->p[b->n] = '\0';
    return n;
}

char *download_text(const char *url)
{
    char err[CURL_ERROR_SIZE];
    CURLcode rc = CURLE_OK;
    long http = 0;
    int attempt;

    pthread_once(&curl_once, curl_init);
    for (attempt = 1; attempt <= ATTEMPTS; attempt++) {
        struct membuf b = {NULL, 0};
        CURL *curl = curl_easy_init();

        if (!curl)
            G_fatal_code(FHCL_ENETWORK, _("Unable to initialize libcurl"));
        err[0] = '\0';
        common_opts(curl, url, err);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, on_text);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &b);
        rc = curl_easy_perform(curl);
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http);
        curl_easy_cleanup(curl);
        if (rc == CURLE_OK)
            return b.p ? b.p : G_store("");
        G_free(b.p);
        if (!transient(rc, http) || attempt == ATTEMPTS)
            break;
        G_warning(_("Request to <%s> failed (%s), retrying in %d s..."), url,
                  err[0] ? err : curl_easy_strerror(rc), 1 << attempt);
        sleep(1u << attempt);
    }
    G_fatal_code(FHCL_ENETWORK, _("Request to <%s> failed: %s"), url,
                 err[0] ? err : curl_easy_strerror(rc));
}

void download_file(const char *url, const char *path, long long size,
                   const char *sha256, struct mm_slot *slot)
{
    char *part, *lock, err[CURL_ERROR_SIZE], digest[65];
    CURLcode rc = CURLE_OK;
    long http = 0;
    long long have;
    int lfd, attempt;

    if (file_size(path) >= 0)
        return;
    pthread_once(&curl_once, curl_init);
    make_parent(path);
    G_asprintf(&part, "%s.part", path);
    G_asprintf(&lock, "%s.lock", path);

    lfd = open(lock, O_RDWR | O_CREAT, 0666);
    if (lfd < 0)
        G_fatal_code(FHCL_EIO, _("Unable to write in the folder of <%s>: %s"),
                     path, strerror(errno));
    if (flock(lfd, LOCK_EX | LOCK_NB) != 0) {
        G_message(_("Waiting for another process downloading <%s>..."), path);
        if (flock(lfd, LOCK_EX) != 0) {
            close(lfd);
            G_fatal_code(FHCL_EIO, _("Unable to lock <%s>: %s"), lock,
                         strerror(errno));
        }
    }
    /* Another process may have completed it meanwhile. */
    if (file_size(path) >= 0) {
        close(lfd);
        G_free(part);
        G_free(lock);
        return;
    }

    for (attempt = 1; attempt <= ATTEMPTS; attempt++) {
        struct xfer x;
        CURL *curl;
        FILE *fp;

        have = file_size(part);
        if (have < 0 || (size && have > size))
            have = 0;
        if (size && have == size)
            break; /* Complete already: only the check is left. */
        fp = fopen(part, have ? "ab" : "wb");
        if (!fp) {
            close(lfd);
            G_fatal_code(FHCL_EIO, _("Unable to write <%s>: %s"), part,
                         strerror(errno));
        }
        if (have)
            G_message(_("Resuming the download of <%s> at %lld MiB..."), url,
                      have >> 20);
        else if (size)
            G_message(_("Downloading <%s> (%lld MiB) to <%s>..."), url,
                      size >> 20, path);
        else
            G_message(_("Downloading <%s> to <%s>..."), url, path);

        curl = curl_easy_init();
        if (!curl) {
            fclose(fp);
            close(lfd);
            G_fatal_code(FHCL_ENETWORK, _("Unable to initialize libcurl"));
        }
        x.offset = have;
        x.total = size;
        x.slot = slot;
        err[0] = '\0';
        common_opts(curl, url, err);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, fp);
        curl_easy_setopt(curl, CURLOPT_RESUME_FROM_LARGE, (curl_off_t)have);
        curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, on_progress);
        curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &x);
        rc = curl_easy_perform(curl);
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http);
        curl_easy_cleanup(curl);
        if (fclose(fp) != 0 && rc == CURLE_OK) {
            close(lfd);
            G_fatal_code(FHCL_EIO, _("Unable to write <%s>: %s"), part,
                         strerror(errno));
        }
        if (rc == CURLE_RANGE_ERROR || (rc != CURLE_OK && http == 416)) {
            /* The server cannot resume: start over. */
            unlink(part);
            continue;
        }
        if (rc == CURLE_OK)
            break;
        if (!transient(rc, http) || attempt == ATTEMPTS)
            break;
        G_warning(_("Download of <%s> interrupted (%s), resuming in %d s..."),
                  url, err[0] ? err : curl_easy_strerror(rc), 1 << attempt);
        sleep(1u << attempt);
    }
    if (rc != CURLE_OK) {
        close(lfd);
        unlink(lock);
        G_fatal_code(FHCL_ENETWORK,
                     _("Download of <%s> failed: %s (partial file kept in "
                       "<%s>, the next attempt resumes it)"),
                     url, err[0] ? err : curl_easy_strerror(rc), part);
    }

    have = file_size(part);
    if (size && have != size) {
        unlink(part);
        close(lfd);
        unlink(lock);
        G_fatal_code(FHCL_ECHECKSUM,
                     _("Download of <%s> has %lld bytes instead of %lld; "
                       "removed"),
                     url, have, size);
    }
    if (sha256 && *sha256) {
        if (slot && slot->open) {
            snprintf(slot->detail, sizeof(slot->detail), "checking sha256");
            mm_write(slot, "running");
        }
        if (sha256_file(part, digest, NULL) != 0) {
            close(lfd);
            G_fatal_code(FHCL_EIO, _("Unable to read <%s>"), part);
        }
        if (strcmp(digest, sha256) != 0) {
            unlink(part);
            close(lfd);
            unlink(lock);
            G_fatal_code(FHCL_ECHECKSUM,
                         _("Download of <%s> has sha256 %s instead of %s; "
                           "removed"),
                         url, digest, sha256);
        }
        G_verbose_message(_("sha256 of <%s> verified"), path);
    }
    if (rename(part, path) != 0) {
        close(lfd);
        G_fatal_code(FHCL_EIO, _("Unable to rename <%s> to <%s>: %s"), part,
                     path, strerror(errno));
    }
    unlink(lock);
    close(lfd);
    G_message(_("Saved <%s>"), path);
    G_free(part);
    G_free(lock);
}

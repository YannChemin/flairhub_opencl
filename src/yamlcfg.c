/*
 * MODULE:     libflairhubcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Reader for the YAML subset of the FLAIR-HUB configuration
 *             files, so that the upstream config_zonal_detection.yaml runs
 *             unchanged without a YAML library.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util.h"

#include "yamlcfg.h"

struct line {
    int indent, no; /* Indentation, 1-based line number. */
    char *text;     /* Content without indentation or comment. */
};

static __thread struct line *lines;
static __thread int nlines;
static __thread const char *cur_path;

static void syntax(int no, const char *msg)
{
    G_fatal_code(FHCL_EINVAL, _("%s, line %d: %s"), cur_path, no, msg);
}

/* Drop a comment (a # at the start or after a blank, outside quotes)
 * and trailing blanks. */
static void strip_comment(char *s)
{
    char q = 0;
    char *p, *e;

    for (p = s; *p; p++) {
        if (q) {
            if (*p == q)
                q = 0;
        }
        else if (*p == '\'' || *p == '"')
            q = *p;
        else if (*p == '#' && (p == s || isspace((unsigned char)p[-1]))) {
            *p = '\0';
            break;
        }
    }
    e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1]))
        *--e = '\0';
}

static char *trim(char *s)
{
    char *e;

    while (isspace((unsigned char)*s))
        s++;
    e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1]))
        *--e = '\0';
    return s;
}

static struct ynode *new_node(enum ynode_kind kind)
{
    struct ynode *n = G_calloc(1, sizeof(*n));

    n->kind = kind;
    return n;
}

static void add_kid(struct ynode *n, const char *key, struct ynode *kid)
{
    n->keys = G_realloc(n->keys, (n->n + 1) * sizeof(char *));
    n->kids = G_realloc(n->kids, (n->n + 1) * sizeof(struct ynode *));
    n->keys[n->n] = key ? G_store(key) : NULL;
    n->kids[n->n++] = kid;
}

/* Scalar from text: quotes removed; an inline [a, b] list becomes a
 * sequence of scalars. */
static struct ynode *scalar(char *t, int no)
{
    struct ynode *n;
    size_t len;

    t = trim(t);
    len = strlen(t);
    if (*t == '[') {
        char *p, *tok;

        if (t[len - 1] != ']')
            syntax(no, _("unterminated inline list"));
        t[len - 1] = '\0';
        n = new_node(Y_SEQ);
        p = t + 1;
        if (*trim(p) == '\0')
            return n;
        while ((tok = strsep(&p, ",")) != NULL)
            add_kid(n, NULL, scalar(tok, no));
        return n;
    }
    if (*t == '{' || *t == '&' || *t == '*' || *t == '|' || *t == '>')
        syntax(no, _("unsupported YAML construct"));
    n = new_node(Y_SCALAR);
    if (len >= 2 && (*t == '\'' || *t == '"') && t[len - 1] == *t) {
        t[len - 1] = '\0';
        t++;
    }
    n->str = G_store(t);
    return n;
}

/* Position of the ':' separating a key, or NULL (a colon followed by a
 * blank or the end of the text, outside quotes and brackets). */
static char *key_colon(char *t)
{
    char q = 0;
    int depth = 0;

    for (; *t; t++) {
        if (q) {
            if (*t == q)
                q = 0;
            continue;
        }
        if (*t == '\'' || *t == '"')
            q = *t;
        else if (*t == '[')
            depth++;
        else if (*t == ']')
            depth--;
        else if (*t == ':' && depth == 0 &&
                 (t[1] == '\0' || isspace((unsigned char)t[1])))
            return t;
    }
    return NULL;
}

static struct ynode *parse_block(int *i, int indent);

/* Value of "key:" whose text after the colon is rest: inline scalar, or
 * the block of deeper-indented lines that follows (a sequence may sit
 * at the key's own indentation, as YAML allows). */
static struct ynode *parse_value(int *i, int key_indent, char *rest, int no)
{
    rest = trim(rest);
    if (*rest)
        return scalar(rest, no);
    if (*i < nlines && (lines[*i].indent > key_indent ||
                        (lines[*i].indent == key_indent &&
                         strncmp(lines[*i].text, "- ", 2) == 0)))
        return parse_block(i, lines[*i].indent);
    return scalar(rest, no);
}

/* Mapping or sequence made of the lines at exactly this indentation. */
static struct ynode *parse_block(int *i, int indent)
{
    int seq = strcmp(lines[*i].text, "-") == 0 ||
              strncmp(lines[*i].text, "- ", 2) == 0;
    struct ynode *n = new_node(seq ? Y_SEQ : Y_MAP);

    while (*i < nlines && lines[*i].indent >= indent) {
        struct line *l = &lines[*i];
        char *t = l->text, *c;

        if (l->indent > indent)
            syntax(l->no, _("unexpected indentation"));
        if (seq) {
            int item_indent;

            if (t[0] != '-')
                break;
            t = t[1] ? t + 2 : t + 1;
            item_indent = indent + 2 + (int)(strspn(t, " "));
            t = trim(t);
            (*i)++;
            if (*t == '\0') {
                add_kid(n, NULL,
                        *i < nlines && lines[*i].indent > indent
                            ? parse_block(i, lines[*i].indent)
                            : scalar(t, l->no));
                continue;
            }
            if ((c = key_colon(t)) != NULL) {
                /* "- key: value" opens a mapping whose further keys sit at
                 * the indentation of the first key. */
                struct ynode *map = new_node(Y_MAP);

                *c = '\0';
                add_kid(map, trim(t),
                        parse_value(i, item_indent, c + 1, l->no));
                while (*i < nlines && lines[*i].indent == item_indent &&
                       lines[*i].text[0] != '-') {
                    struct line *k = &lines[*i];
                    char *kc = key_colon(k->text);

                    if (!kc)
                        syntax(k->no, _("expected \"key: value\""));
                    *kc = '\0';
                    (*i)++;
                    add_kid(map, trim(k->text),
                            parse_value(i, item_indent, kc + 1, k->no));
                }
                add_kid(n, NULL, map);
            }
            else
                add_kid(n, NULL, scalar(t, l->no));
        }
        else {
            if (t[0] == '-' && (t[1] == ' ' || t[1] == '\0'))
                syntax(l->no, _("sequence item inside a mapping"));
            if ((c = key_colon(t)) == NULL)
                syntax(l->no, _("expected \"key: value\""));
            *c = '\0';
            (*i)++;
            add_kid(n, trim(t), parse_value(i, indent, c + 1, l->no));
        }
    }
    return n;
}

struct ynode *yaml_load(const char *path)
{
    FILE *fp = fopen(path, "r");
    char buf[4096];
    struct ynode *root;
    int no = 0, i = 0;

    if (!fp)
        G_fatal_code(FHCL_EIO, _("Unable to open configuration <%s>"), path);
    cur_path = path;
    nlines = 0;
    lines = NULL;
    while (fgets(buf, sizeof(buf), fp)) {
        char *p = buf;
        int ind = 0;

        no++;
        buf[strcspn(buf, "\r\n")] = '\0';
        while (*p == ' ') {
            p++;
            ind++;
        }
        if (*p == '\t')
            syntax(no, _("tab indentation is not allowed in YAML"));
        strip_comment(p);
        if (*p == '\0' || strcmp(p, "---") == 0)
            continue;
        lines = G_realloc(lines, (nlines + 1) * sizeof(*lines));
        lines[nlines].indent = ind;
        lines[nlines].no = no;
        lines[nlines++].text = G_store(p);
    }
    fclose(fp);
    if (nlines == 0)
        G_fatal_code(FHCL_EINVAL, _("Configuration <%s> is empty"), path);
    root = parse_block(&i, lines[0].indent);
    if (i < nlines)
        syntax(lines[i].no, _("unexpected dedent"));
    for (i = 0; i < nlines; i++)
        G_free(lines[i].text);
    G_free(lines);
    return root;
}

void yaml_free(struct ynode *n)
{
    int i;

    if (!n)
        return;
    for (i = 0; i < n->n; i++) {
        G_free(n->keys[i]);
        yaml_free(n->kids[i]);
    }
    G_free(n->keys);
    G_free(n->kids);
    G_free(n->str);
    G_free(n);
}

const struct ynode *yaml_key(const struct ynode *map, const char *key)
{
    int i;

    if (!map || map->kind != Y_MAP)
        return NULL;
    for (i = 0; i < map->n; i++)
        if (strcmp(map->keys[i], key) == 0)
            return map->kids[i];
    return NULL;
}

const struct ynode *yaml_get(const struct ynode *root, const char *path)
{
    char buf[512], *p = buf, *tok;
    const struct ynode *n = root;

    snprintf(buf, sizeof(buf), "%s", path);
    while (n && (tok = strsep(&p, ".")) != NULL)
        n = yaml_key(n, tok);
    return n;
}

const char *yaml_str(const struct ynode *n)
{
    if (!n || n->kind != Y_SCALAR || !*n->str)
        return NULL;
    return n->str;
}

int yaml_bool(const struct ynode *n, int def, const char *what)
{
    const char *s = yaml_str(n);

    if (!s)
        return def;
    if (!strcasecmp(s, "true") || !strcasecmp(s, "yes") || !strcmp(s, "1"))
        return 1;
    if (!strcasecmp(s, "false") || !strcasecmp(s, "no") || !strcmp(s, "0"))
        return 0;
    G_fatal_code(FHCL_EINVAL,
                 _("Configuration: <%s> must be True or False, not <%s>"), what,
                 s);
}

double yaml_num(const struct ynode *n, double def, const char *what)
{
    const char *s = yaml_str(n);
    char *end;
    double v;

    if (!s)
        return def;
    v = strtod(s, &end);
    if (end == s || *end)
        G_fatal_code(FHCL_EINVAL,
                     _("Configuration: <%s> must be a number, not <%s>"), what,
                     s);
    return v;
}

int yaml_nums(const struct ynode *n, double *out, int max, const char *what)
{
    int i;

    if (!n || (n->kind == Y_SCALAR && !*n->str))
        return -1;
    if (n->kind != Y_SEQ)
        G_fatal_code(FHCL_EINVAL, _("Configuration: <%s> must be a list"),
                     what);
    if (n->n > max)
        G_fatal_code(FHCL_EINVAL,
                     _("Configuration: <%s> has more than %d values"), what,
                     max);
    for (i = 0; i < n->n; i++)
        out[i] = yaml_num(n->kids[i], 0, what);
    return n->n;
}

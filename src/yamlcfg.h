/* SPDX-License-Identifier: Unlicense */

/* Reader for the YAML subset of FLAIR-HUB configuration files
 * (config_zonal_detection.yaml): block mappings and sequences by
 * indentation, "- key: value" sequence items, inline [a, b] lists, plain
 * and quoted scalars, comments. Anchors, multi-line scalars and flow
 * mappings are refused. */

#ifndef FLAIRHUBCL_YAMLCFG_H
#define FLAIRHUBCL_YAMLCFG_H

enum ynode_kind { Y_SCALAR, Y_MAP, Y_SEQ };

struct ynode {
    enum ynode_kind kind;
    char *str;           /* Y_SCALAR value ("" when empty). */
    int n;               /* Children of a map or sequence. */
    char **keys;         /* Y_MAP keys. */
    struct ynode **kids; /* Values / items. */
};

/* Parse a file; fatal on a syntax error, with its line number. */
struct ynode *yaml_load(const char *path);
void yaml_free(struct ynode *n);

/* Node at a dotted path of map keys ("modalities.inputs.AERIAL_RGBI"),
 * NULL when absent. Keys containing dots cannot be addressed. */
const struct ynode *yaml_get(const struct ynode *root, const char *path);

/* Child of a map by key, NULL when absent. */
const struct ynode *yaml_key(const struct ynode *map, const char *key);

/* Scalar accessors: NULL / def when the node is absent or empty; fatal
 * when it is not of the expected form (what names it in the message). */
const char *yaml_str(const struct ynode *n);
int yaml_bool(const struct ynode *n, int def, const char *what);
double yaml_num(const struct ynode *n, double def, const char *what);

/* Numbers of a sequence into out (at most max); returns the count, -1
 * when the node is absent or empty. */
int yaml_nums(const struct ynode *n, double *out, int max, const char *what);

#endif /* FLAIRHUBCL_YAMLCFG_H */

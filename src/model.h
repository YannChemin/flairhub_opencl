/* SPDX-License-Identifier: Unlicense */

/* FLAIR-HUB single-modality Swin-UperNet: timm Swin Transformer encoder
 * (features_only, four stages) and segmentation_models_pytorch 0.4.0
 * UperNet decoder with a 1 x 1 segmentation head, as built by
 * FLAIR_HUB_Model for one mono-temporal modality (the FusionHandler is
 * then the identity). The architecture is read from the checkpoint. */

#ifndef FLAIRHUBCL_MODEL_H
#define FLAIRHUBCL_MODEL_H

#include "ocl_backend.h"
#include "safetensors.h"

#define FH_MAX_DEPTH 32
#define FH_MAX_TASKS 8

struct fh_block {
    cl_mem ln1_w, ln1_b, qkv_w, qkv_b, table, proj_w, proj_b;
    cl_mem ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b;
};

struct fh_stage {
    int dim, depth, heads;
    cl_mem merge_ln_w, merge_ln_b, merge_w; /* Stages 1-3. */
    struct fh_block blocks[FH_MAX_DEPTH];
};

/* UperNet decoder of one task, batch norms folded into the convolutions. */
struct fh_decoder {
    char task[128];
    int ncls;
    cl_mem psp_w[4], psp_b[4], psp_out_w, psp_out_b;
    cl_mem skip_w[3], skip_b[3]; /* For the 1/16, 1/8 and 1/4 maps. */
    cl_mem bott_w, bott_b; /* 3 x 3, columns reordered (im2col3x3_cat5). */
    cl_mem head_w, head_b;
};

struct fh_model {
    struct ocl_backend *ocl;
    struct st_file ckpt; /* Open during fh_model_load() only. */
    int ckpt_open;
    char modality[64]; /* Encoder key, e.g. AERIAL_RGBI. */
    int in_ch, embed, window, pyramid, segch;
    struct fh_stage st[4];
    cl_mem patch_w, patch_b, patch_ln_w, patch_ln_b;
    int ntasks;
    struct fh_decoder dec[FH_MAX_TASKS];

    /* Per-tile state (fh_model_alloc). */
    int S;       /* Tile side in pixels. */
    int hs[4];   /* Side of the stage maps: S/4 ... S/32. */
    cl_mem img;  /* (in_ch, S, S) normalised input. */
    cl_mem f[4]; /* Encoder features, NHWC. */
    cl_mem Xln, Xw, qkv, attn, hid;
    cl_mem pool, pconv, cat, psp, s0, s1, P[5], col, bott, logits;
    int col_rows;   /* Output rows per bottleneck im2col chunk (cpu). */
    int attn_local; /* win_attn with local memory (else win_attn_cpu). */

    cl_kernel k_gemm, k_gemm_big, k_gemm_t, k_gemm_n;
    cl_kernel k_gemm_h, k_gemm_big_h, k_gemm_t_h, k_gemm_n_h;
    cl_kernel k_ln, k_im2col4, k_gather, k_scatter, k_attn, k_attn_cpu;
    cl_kernel k_merge, k_pool, k_resize, k_resize2, k_im2col3, k_head;
    cl_kernel k_ln_cpu, k_conv3, k_conv3_h;
};

/* Read the checkpoint and upload the weights. Fatal when it is not a
 * single-modality Swin-UperNet FLAIR-HUB model. */
void fh_model_load(struct fh_model *m, struct ocl_backend *ocl,
                   const char *path);

/* Smallest tile side accepted by the model: a multiple of 32 whose
 * 1/32 map is larger than the window (timm would otherwise shrink the
 * window and drop the shift, which this port does not reproduce). */
int fh_model_min_tile(const struct fh_model *m);

/* Device memory needed for tiles of side S, in bytes. */
double fh_model_tile_bytes(const struct fh_model *m, int S);

/* Allocate the per-tile buffers for tiles of side S (kept when S is the
 * current side, replaced otherwise). */
void fh_model_alloc(struct fh_model *m, int S);

/* Encoder forward pass on a normalised planar tile (in_ch, S, S). */
void fh_model_encode(struct fh_model *m, const float *img);

/* Decoder and segmentation head of task t, leaving the logits at 1/4
 * scale in m->logits. */
void fh_model_decode(struct fh_model *m, int t);

/* Upsample the logits of the last decoded task to the tile and convert
 * the n x n square at (y0, x0): mode 0 class index (n * n bytes), mode 1
 * round(255 * softmax) per class (ncls * n * n bytes, planar). */
void fh_model_output(struct fh_model *m, int t, int y0, int x0, int n, int mode,
                     unsigned char *out);

/* Write the encoder features and the 1/4-scale logits of every task of
 * the current tile to a safetensors file (validation against PyTorch). */
void fh_model_dump(struct fh_model *m, const char *path);

void fh_model_free(struct fh_model *m);

#endif /* FLAIRHUBCL_MODEL_H */

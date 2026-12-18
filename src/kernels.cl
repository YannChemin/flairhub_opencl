/*
 * MODULE:     libflairhubcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    OpenCL kernels for FLAIR-HUB Swin-UperNet inference: GEMMs,
 *             layer norm, the Swin patch embedding, shifted window
 *             partition and attention, patch merging, and the UperNet
 *             pooling, resizing, 3 x 3 convolution and output head.
 *             Embedded into the library at build time
 *             (cmake/embed_kernels.cmake).
 *
 * SPDX-License-Identifier: Unlicense
 */

/* Tensor layout convention: activations are token-major (row = pixel of
 * the feature map in row-major order, column = channel), i.e. NHWC for
 * one tile. Every nn.Linear and every 1 x 1 convolution is then a plain
 * row-major GEMM against the PyTorch [out, in] weight matrix. */

#define ACT_NONE 0
#define ACT_GELU 1
#define ACT_RELU 2

/* Storage of GEMM operand B. Built with -DFH_BHALF
 * (-s fp16), the weight matrices are IEEE half read with
 * vload_half, which is core OpenCL and needs no cl_khr_fp16; the
 * arithmetic stays float. */
#ifdef FH_BHALF
#define BTYPE     half
#define LDB(p, i) vload_half(0, (p) + (i))
#define LDB4(p)   vload_half4(0, (p))
#define LDB8(p)   vload_half8(0, (p))
#else
#define BTYPE     float
#define LDB(p, i) ((p)[i])
#define LDB4(p)   vload4(0, (p))
#define LDB8(p)   vload8(0, (p))
#endif

float gelu_erf(float x)
{
    return 0.5f * x * (1.0f + erf(x * 0.70710678118654752f));
}

float apply_act(float v, int act)
{
    if (act == ACT_GELU)
        return gelu_erf(v);
    if (act == ACT_RELU)
        return fmax(v, 0.0f);
    return v;
}

/* Batched GEMM: C = act(alpha * A * op(B) + bias) + R.
 *
 * A is M x K row-major (lda). With transb != 0, B is stored N x K (the
 * PyTorch Linear weight layout, B(k, n) = B[n * ldb + k]); otherwise B
 * is K x N (B(k, n) = B[k * ldb + n]). Batch index b = get_group_id(2)
 * is split into (b / nb1, b % nb1), each part with its own element
 * stride per operand; a stride of 0 shares an operand across that batch
 * axis. Element offsets aoff/boff/coff/roff select sub-matrices of the
 * buffers. R, when used, has C's layout and may alias C for in-place
 * residual updates.
 *
 * Generic version: 64 x 64 output tile per work-group of 16 x 16 items,
 * each item computing a 4 x 4 register block. */
__kernel __attribute__((reqd_work_group_size(16, 16, 1))) void
gemm(const int M, const int N, const int K, __global const float *A,
     const long aoff, const int lda, const long sa0, const long sa1,
     __global const BTYPE *B, const long boff, const int ldb, const long sb0,
     const long sb1, const int transb, __global float *C, const long coff,
     const int ldc, const long sc0, const long sc1, const int nb1,
     __global const float *bias, __global const float *R, const long roff,
     const float alpha, const int act)
{
    __local float As[16][65];
    __local float Bs[16][65];
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * 16 + tx;
    const int n0 = get_group_id(0) * 64, m0 = get_group_id(1) * 64;
    const int b = get_group_id(2);
    const long b0 = b / nb1, b1 = b % nb1;
    float acc[4][4];
    int i, j, k, l;

    A += aoff + b0 * sa0 + b1 * sa1;
    B += boff + b0 * sb0 + b1 * sb1;
    C += coff + b0 * sc0 + b1 * sc1;
    if (R)
        R += roff + b0 * sc0 + b1 * sc1;

    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        for (l = 0; l < 4; l++) {
            const int idx = tid + l * 256;
            const int r = idx >> 4, c = idx & 15;
            const int gm = m0 + r, gk = k0 + c;

            As[c][r] = (gm < M && gk < K) ? A[(long)gm * lda + gk] : 0.0f;
            if (transb) {
                const int gn = n0 + r;

                Bs[c][r] =
                    (gn < N && gk < K) ? LDB(B, (long)gn * ldb + gk) : 0.0f;
            }
            else {
                const int kk = idx >> 6, nn = idx & 63;
                const int gk2 = k0 + kk, gn = n0 + nn;

                Bs[kk][nn] =
                    (gn < N && gk2 < K) ? LDB(B, (long)gk2 * ldb + gn) : 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (k = 0; k < 16; k++) {
            float a[4], bb[4];

            for (i = 0; i < 4; i++)
                a[i] = As[k][ty + 16 * i];
            for (j = 0; j < 4; j++)
                bb[j] = Bs[k][tx + 16 * j];
            for (i = 0; i < 4; i++)
                for (j = 0; j < 4; j++)
                    acc[i][j] = mad(a[i], bb[j], acc[i][j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (i = 0; i < 4; i++) {
        const int m = m0 + ty + 16 * i;

        if (m >= M)
            continue;
        for (j = 0; j < 4; j++) {
            const int n = n0 + tx + 16 * j;
            float v;

            if (n >= N)
                continue;
            v = alpha * acc[i][j];
            if (bias)
                v += bias[n];
            v = apply_act(v, act);
            if (R)
                v += R[(long)m * ldc + n];
            C[(long)m * ldc + n] = v;
        }
    }
}

/* Epilogue of gemm_big: one row of an 8 x 8 register block. */
void store_row8(__global float *C, __global const float *R,
                __global const float *bias, const int m, const int n,
                const int M, const int N, const int ldc, const float alpha,
                const int act, const float4 lo, const float4 hi)
{
    const float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};

    if (m >= M)
        return;
    for (int j = 0; j < 8; j++) {
        float x;

        if (n + j >= N)
            return;
        x = alpha * v[j];
        if (bias)
            x += bias[n + j];
        x = apply_act(x, act);
        if (R)
            x += R[(long)m * ldc + n + j];
        C[(long)m * ldc + n + j] = x;
    }
}

/* Rank-1 update of the 8 x 8 block row r from A column value s. */
#define ROW_FMA(r, s)                        \
    c##r##0 = mad((float4)(s), b0, c##r##0); \
    c##r##1 = mad((float4)(s), b1, c##r##1)

/* Same contract as gemm, for large, 16-byte aligned operands: 128 x 128
 * output tile per 16 x 16 work-group, 8 x 8 register block per item
 * held in explicit float4 accumulators (private arrays of that size end
 * up in scratch memory with Mesa, costing a factor of 70), float4 loads.
 * Requires K, lda, ldb and all A/B offsets and batch strides to be
 * multiples of 4 (checked by the host). */
__kernel __attribute__((reqd_work_group_size(16, 16, 1))) void
gemm_big(const int M, const int N, const int K, __global const float *A,
         const long aoff, const int lda, const long sa0, const long sa1,
         __global const BTYPE *B, const long boff, const int ldb,
         const long sb0, const long sb1, const int transb, __global float *C,
         const long coff, const int ldc, const long sc0, const long sc1,
         const int nb1, __global const float *bias, __global const float *R,
         const long roff, const float alpha, const int act)
{
    __local float As[16][132];
    __local float Bs[16][132];
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * 16 + tx;
    const int n0 = get_group_id(0) * 128, m0 = get_group_id(1) * 128;
    const int b = get_group_id(2);
    const long bb0 = b / nb1, bb1 = b % nb1;
    float4 c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    float4 c20 = 0.0f, c21 = 0.0f, c30 = 0.0f, c31 = 0.0f;
    float4 c40 = 0.0f, c41 = 0.0f, c50 = 0.0f, c51 = 0.0f;
    float4 c60 = 0.0f, c61 = 0.0f, c70 = 0.0f, c71 = 0.0f;

    A += aoff + bb0 * sa0 + bb1 * sa1;
    B += boff + bb0 * sb0 + bb1 * sb1;
    C += coff + bb0 * sc0 + bb1 * sc1;
    if (R)
        R += roff + bb0 * sc0 + bb1 * sc1;

    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int l = 0; l < 2; l++) {
            const int idx = tid + l * 256;
            const int r = idx >> 2, kq = (idx & 3) * 4;
            const int gm = m0 + r, gk = k0 + kq;
            float4 v = 0.0f;

            if (gm < M && gk < K)
                v = vload4(0, A + (long)gm * lda + gk);
            As[kq][r] = v.x;
            As[kq + 1][r] = v.y;
            As[kq + 2][r] = v.z;
            As[kq + 3][r] = v.w;

            if (transb) {
                const int gn = n0 + r;

                v = 0.0f;
                if (gn < N && gk < K)
                    v = LDB4(B + (long)gn * ldb + gk);
                Bs[kq][r] = v.x;
                Bs[kq + 1][r] = v.y;
                Bs[kq + 2][r] = v.z;
                Bs[kq + 3][r] = v.w;
            }
            else {
                const int kk = idx >> 5, nq = (idx & 31) * 4;
                const int gk2 = k0 + kk, gn = n0 + nq;

                v = 0.0f;
                if (gk2 < K) {
                    __global const BTYPE *bp = B + (long)gk2 * ldb + gn;

                    if (gn + 3 < N)
                        v = LDB4(bp);
                    else {
                        if (gn < N)
                            v.x = LDB(bp, 0);
                        if (gn + 1 < N)
                            v.y = LDB(bp, 1);
                        if (gn + 2 < N)
                            v.z = LDB(bp, 2);
                    }
                }
                vstore4(v, 0, &Bs[kk][nq]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < 16; k++) {
            const float4 a0 = vload4(0, &As[k][ty * 8]);
            const float4 a1 = vload4(0, &As[k][ty * 8 + 4]);
            const float4 b0 = vload4(0, &Bs[k][tx * 8]);
            const float4 b1 = vload4(0, &Bs[k][tx * 8 + 4]);

            ROW_FMA(0, a0.x);
            ROW_FMA(1, a0.y);
            ROW_FMA(2, a0.z);
            ROW_FMA(3, a0.w);
            ROW_FMA(4, a1.x);
            ROW_FMA(5, a1.y);
            ROW_FMA(6, a1.z);
            ROW_FMA(7, a1.w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    store_row8(C, R, bias, m0 + ty * 8 + 0, n0 + tx * 8, M, N, ldc, alpha, act,
               c00, c01);
    store_row8(C, R, bias, m0 + ty * 8 + 1, n0 + tx * 8, M, N, ldc, alpha, act,
               c10, c11);
    store_row8(C, R, bias, m0 + ty * 8 + 2, n0 + tx * 8, M, N, ldc, alpha, act,
               c20, c21);
    store_row8(C, R, bias, m0 + ty * 8 + 3, n0 + tx * 8, M, N, ldc, alpha, act,
               c30, c31);
    store_row8(C, R, bias, m0 + ty * 8 + 4, n0 + tx * 8, M, N, ldc, alpha, act,
               c40, c41);
    store_row8(C, R, bias, m0 + ty * 8 + 5, n0 + tx * 8, M, N, ldc, alpha, act,
               c50, c51);
    store_row8(C, R, bias, m0 + ty * 8 + 6, n0 + tx * 8, M, N, ldc, alpha, act,
               c60, c61);
    store_row8(C, R, bias, m0 + ty * 8 + 7, n0 + tx * 8, M, N, ldc, alpha, act,
               c70, c71);
}

/* Epilogue shared by the CPU GEMMs: one output element. */
void store_one(__global float *C, __global const float *R,
               __global const float *bias, const int m, const int n,
               const int ldc, const float alpha, const int act, const float v)
{
    float x = alpha * v;

    if (bias)
        x += bias[n];
    x = apply_act(x, act);
    if (R)
        x += R[(long)m * ldc + n];
    C[(long)m * ldc + n] = x;
}

float hsum8(const float8 v)
{
    const float4 s = v.lo + v.hi;

    return s.x + s.y + s.z + s.w;
}

/* CPU GEMMs (-f cpu), same contract as gemm. No local memory and no
 * barriers, which PoCL turns into slow scalar loops: each work-item owns
 * a register block and streams the contiguous axis with float8 loads.
 *
 * transb != 0 (B stored N x K, the Linear weight layout): work-item
 * (n / 4, m / 2) computes 2 x 4 outputs, dot products along K. */
__kernel void
gemm_cpu_t(const int M, const int N, const int K, __global const float *A,
           const long aoff, const int lda, const long sa0, const long sa1,
           __global const BTYPE *B, const long boff, const int ldb,
           const long sb0, const long sb1, const int transb, __global float *C,
           const long coff, const int ldc, const long sc0, const long sc1,
           const int nb1, __global const float *bias, __global const float *R,
           const long roff, const float alpha, const int act)
{
    const int n0 = get_global_id(0) * 4, m0 = get_global_id(1) * 2;
    const int b = get_global_id(2);
    const long bb0 = b / nb1, bb1 = b % nb1;
    float8 s[2][4];
    float t[2][4];
    int i, j, k;

    if (m0 >= M || n0 >= N)
        return;
    A += aoff + bb0 * sa0 + bb1 * sa1;
    B += boff + bb0 * sb0 + bb1 * sb1;
    C += coff + bb0 * sc0 + bb1 * sc1;
    if (R)
        R += roff + bb0 * sc0 + bb1 * sc1;

    for (i = 0; i < 2; i++)
        for (j = 0; j < 4; j++)
            s[i][j] = 0.0f;
    if (m0 + 1 < M && n0 + 3 < N && (lda % 8 == 0) && (ldb % 8 == 0)) {
        for (k = 0; k + 8 <= K; k += 8) {
            const float8 a0 = vload8(0, A + (long)m0 * lda + k);
            const float8 a1 = vload8(0, A + (long)(m0 + 1) * lda + k);

            for (j = 0; j < 4; j++) {
                const float8 bv = LDB8(B + (long)(n0 + j) * ldb + k);

                s[0][j] = mad(a0, bv, s[0][j]);
                s[1][j] = mad(a1, bv, s[1][j]);
            }
        }
    }
    else
        k = 0;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 4; j++) {
            const int m = m0 + i, n = n0 + j;
            float v = hsum8(s[i][j]);
            int kk;

            if (m >= M || n >= N)
                continue;
            for (kk = k; kk < K; kk++)
                v = mad(A[(long)m * lda + kk], LDB(B, (long)n * ldb + kk), v);
            t[i][j] = v;
            store_one(C, R, bias, m, n, ldc, alpha, act, t[i][j]);
        }
}

/* transb == 0 (B stored K x N): work-item (n / 8, m / 4) computes 4 x 8
 * outputs, one float8 row of B per step of K. */
__kernel void
gemm_cpu_n(const int M, const int N, const int K, __global const float *A,
           const long aoff, const int lda, const long sa0, const long sa1,
           __global const BTYPE *B, const long boff, const int ldb,
           const long sb0, const long sb1, const int transb, __global float *C,
           const long coff, const int ldc, const long sc0, const long sc1,
           const int nb1, __global const float *bias, __global const float *R,
           const long roff, const float alpha, const int act)
{
    const int n0 = get_global_id(0) * 8, m0 = get_global_id(1) * 4;
    const int b = get_global_id(2);
    const long bb0 = b / nb1, bb1 = b % nb1;
    float8 c[4];
    int i, j, k;

    if (m0 >= M || n0 >= N)
        return;
    A += aoff + bb0 * sa0 + bb1 * sa1;
    B += boff + bb0 * sb0 + bb1 * sb1;
    C += coff + bb0 * sc0 + bb1 * sc1;
    if (R)
        R += roff + bb0 * sc0 + bb1 * sc1;

    for (i = 0; i < 4; i++)
        c[i] = 0.0f;
    if (n0 + 7 < N && (ldb % 8 == 0) && (n0 % 8 == 0)) {
        for (k = 0; k < K; k++) {
            const float8 bv = LDB8(B + (long)k * ldb + n0);

            for (i = 0; i < 4; i++)
                if (m0 + i < M)
                    c[i] = mad((float8)(A[(long)(m0 + i) * lda + k]), bv, c[i]);
        }
        for (i = 0; i < 4 && m0 + i < M; i++) {
            const float v[8] = {c[i].s0, c[i].s1, c[i].s2, c[i].s3,
                                c[i].s4, c[i].s5, c[i].s6, c[i].s7};

            for (j = 0; j < 8; j++)
                store_one(C, R, bias, m0 + i, n0 + j, ldc, alpha, act, v[j]);
        }
        return;
    }
    for (i = 0; i < 4 && m0 + i < M; i++)
        for (j = 0; j < 8 && n0 + j < N; j++) {
            float v = 0.0f;

            for (k = 0; k < K; k++)
                v = mad(A[(long)(m0 + i) * lda + k],
                        LDB(B, (long)k * ldb + n0 + j), v);
            store_one(C, R, bias, m0 + i, n0 + j, ldc, alpha, act, v);
        }
}

/* 3 x 3, padding 1 convolution over the channel concatenation of five
 * NHWC maps s0..s4 (H, W, Cs), as an implicit GEMM (no im2col buffer):
 * C (H * W, N) = act(A W^T + bias), A(t, k) the im2col element of token t
 * and column k = ((ky * 3 + kx) * 5 + map) * Cs + c, W the [N, 45 Cs]
 * weights reordered to that column order. 128 x 64 output tile per
 * 16 x 16 work-group, 8 x 4 register block per item; four consecutive
 * columns share map and pixel (Cs is a multiple of 4), so A loads stay
 * float4. */
__kernel __attribute__((reqd_work_group_size(16, 16, 1))) void
conv3x3_cat5(__global const float *s0, __global const float *s1,
             __global const float *s2, __global const float *s3,
             __global const float *s4, const int Cs, const int H, const int W,
             const int N, __global const BTYPE *B, __global const float *bias,
             __global float *C, const int act)
{
    __local float As[16][132];
    __local float Bs[16][68];
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * 16 + tx;
    const int n0 = get_group_id(0) * 64, m0 = get_group_id(1) * 128;
    const int M = H * W, K = 45 * Cs;
    float4 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float4 c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int l = 0; l < 2; l++) {
            const int idx = tid + l * 256;
            const int r = idx >> 2, kq = (idx & 3) * 4;
            const int gm = m0 + r, gk = k0 + kq;
            float4 v = 0.0f;

            if (gm < M && gk < K) {
                const int kk = gk / (5 * Cs), rem = gk % (5 * Cs);
                const int map = rem / Cs, c = rem % Cs;
                const int y = gm / W + kk / 3 - 1, x = gm % W + kk % 3 - 1;

                if (y >= 0 && y < H && x >= 0 && x < W) {
                    __global const float *sp = map == 0   ? s0
                                               : map == 1 ? s1
                                               : map == 2 ? s2
                                               : map == 3 ? s3
                                                          : s4;

                    v = vload4(0, sp + ((long)y * W + x) * Cs + c);
                }
            }
            As[kq][r] = v.x;
            As[kq + 1][r] = v.y;
            As[kq + 2][r] = v.z;
            As[kq + 3][r] = v.w;
        }
        {
            const int r = tid >> 2, kq = (tid & 3) * 4;
            const int gn = n0 + r, gk = k0 + kq;
            float4 v = 0.0f;

            if (gn < N && gk < K)
                v = LDB4(B + (long)gn * K + gk);
            Bs[kq][r] = v.x;
            Bs[kq + 1][r] = v.y;
            Bs[kq + 2][r] = v.z;
            Bs[kq + 3][r] = v.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < 16; k++) {
            const float4 a0 = vload4(0, &As[k][ty * 8]);
            const float4 a1 = vload4(0, &As[k][ty * 8 + 4]);
            const float4 b = vload4(0, &Bs[k][tx * 4]);

            c0 = mad((float4)(a0.x), b, c0);
            c1 = mad((float4)(a0.y), b, c1);
            c2 = mad((float4)(a0.z), b, c2);
            c3 = mad((float4)(a0.w), b, c3);
            c4 = mad((float4)(a1.x), b, c4);
            c5 = mad((float4)(a1.y), b, c5);
            c6 = mad((float4)(a1.z), b, c6);
            c7 = mad((float4)(a1.w), b, c7);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    {
        const float4 acc[8] = {c0, c1, c2, c3, c4, c5, c6, c7};

        for (int i = 0; i < 8; i++) {
            const int m = m0 + ty * 8 + i;
            const float v[4] = {acc[i].x, acc[i].y, acc[i].z, acc[i].w};

            if (m >= M)
                break;
            for (int j = 0; j < 4; j++) {
                const int n = n0 + tx * 4 + j;

                if (n < N)
                    C[(long)m * N + n] = apply_act(v[j] + bias[n], act);
            }
        }
    }
}

/* The other kernels are not needed in the half-precision GEMM program. */
#ifndef FH_GEMM_ONLY

/* Sum and max of val over a work-group of n items (power of two). */
float wg_sum(float val, __local float *scratch, const int n)
{
    const int lid = get_local_id(0);

    scratch[lid] = val;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = n / 2; s > 0; s >>= 1) {
        if (lid < s)
            scratch[lid] += scratch[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    val = scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return val;
}

float wg_max(float val, __local float *scratch, const int n)
{
    const int lid = get_local_id(0);

    scratch[lid] = val;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = n / 2; s > 0; s >>= 1) {
        if (lid < s)
            scratch[lid] = fmax(scratch[lid], scratch[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    val = scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return val;
}

/* Row-wise LayerNorm over C channels, Y may alias X. Also the
 * GroupNorm(1, C) of the patch embedding: with a single group over the
 * channel axis of a token-major matrix the two are the same operation.
 * The work-group size (256 for the 768- and 3072-channel rows) is the
 * local size chosen by the host. */
__kernel void layernorm(__global const float *X, __global float *Y,
                        __global const float *g, __global const float *bt,
                        const int C, const float eps, const int act)
{
    __local float scratch[256];
    const int lid = get_local_id(0), n = get_local_size(0);
    const long row = get_group_id(0);
    __global const float *x = X + row * C;
    __global float *y = Y + row * C;
    float s = 0.0f, mean, var;
    int c;

    for (c = lid; c < C; c += n)
        s += x[c];
    mean = wg_sum(s, scratch, n) / C;
    s = 0.0f;
    for (c = lid; c < C; c += n) {
        const float d = x[c] - mean;

        s += d * d;
    }
    var = wg_sum(s, scratch, n) / C;
    s = rsqrt(var + eps);
    for (c = lid; c < C; c += n)
        y[c] = apply_act((x[c] - mean) * s * g[c] + bt[c], act);
}

/* CPU version of layernorm: one work-item per row, two passes, no
 * local memory or barrier (PoCL runs work-group reductions slowly). */
__kernel void layernorm_cpu(__global const float *X, __global float *Y,
                            __global const float *g, __global const float *bt,
                            const int C, const float eps, const long rows)
{
    const long row = get_global_id(0);
    __global const float *x = X + row * C;
    __global float *y = Y + row * C;
    float s = 0.0f, mean, var;
    int c;

    if (row >= rows)
        return;
    for (c = 0; c < C; c++)
        s += x[c];
    mean = s / C;
    s = 0.0f;
    for (c = 0; c < C; c++) {
        const float d = x[c] - mean;

        s += d * d;
    }
    var = s / C;
    s = rsqrt(var + eps);
    for (c = 0; c < C; c++)
        y[c] = (x[c] - mean) * s * g[c] + bt[c];
}

/* Swin patch embedding (4 x 4 convolution, stride 4) as im2col: planar
 * image (C, S, S) -> col (T, C * 16), T = (S / 4)^2 tokens in row-major
 * order, column c * 16 + ky * 4 + kx (the [E, C, 4, 4] weight layout).
 * One work-item per output element. */
__kernel void patch4_im2col(__global const float *img, __global float *col,
                            const int C, const int S)
{
    const int g = S / 4, K = C * 16;
    const long i = get_global_id(0);
    long t;
    int k, c, ky, kx, ty, tx;

    if (i >= (long)g * g * K)
        return;
    t = i / K;
    k = (int)(i % K);
    c = k / 16;
    ky = (k / 4) % 4;
    kx = k % 4;
    ty = (int)(t / g);
    tx = (int)(t % g);
    col[i] = img[((long)c * S + ty * 4 + ky) * S + tx * 4 + kx];
}

/* Shifted-window partition (timm SwinTransformerBlock._attn): the
 * token grid X (H, W, C) is rolled by -shift on both axes, padded with
 * zero tokens at the bottom and right up to (nWy * ws, nWx * ws), and cut
 * into ws x ws windows. Xw is (nWy * nWx * ws * ws, C), windows in
 * row-major order, tokens row-major inside a window. One work-item per
 * float4 (C is a multiple of 4). */
__kernel void win_gather(__global const float *X, __global float *Xw,
                         const int H, const int W, const int C, const int ws,
                         const int shift, const int nWx, const long nrows)
{
    const int C4 = C >> 2, N = ws * ws;
    const long i = get_global_id(0);
    long row, w;
    int c4, p, hp, wp;
    float4 v = 0.0f;

    if (i >= nrows * C4)
        return;
    row = i / C4;
    c4 = (int)(i % C4);
    w = row / N;
    p = (int)(row % N);
    hp = (int)(w / nWx) * ws + p / ws;
    wp = (int)(w % nWx) * ws + p % ws;
    if (hp < H && wp < W) {
        int h = hp + shift, x = wp + shift;

        if (h >= H)
            h -= H;
        if (x >= W)
            x -= W;
        v = vload4(c4, X + ((long)h * W + x) * C);
    }
    vstore4(v, c4, Xw + row * C);
}

/* Reverse of win_gather plus the residual: X[t] += Yw[window position
 * of t], the padded positions dropped and the roll undone. One
 * work-item per float4 of X. */
__kernel void win_scatter_add(__global float *X, __global const float *Yw,
                              const int H, const int W, const int C,
                              const int ws, const int shift, const int nWx)
{
    const int C4 = C >> 2;
    const long i = get_global_id(0);
    long t, row;
    int c4, h, x, hs, xs;

    if (i >= (long)H * W * C4)
        return;
    t = i / C4;
    c4 = (int)(i % C4);
    h = (int)(t / W);
    x = (int)(t % W);
    hs = h - shift;
    xs = x - shift;
    if (hs < 0)
        hs += H;
    if (xs < 0)
        xs += W;
    row = ((long)(hs / ws) * nWx + xs / ws) * (ws * ws) + (hs % ws) * ws +
          xs % ws;
    vstore4(vload4(c4, X + t * C) + vload4(c4, Yw + row * C), c4, X + t * C);
}

/* Region of a padded-grid coordinate for the shifted-window mask (timm
 * get_attn_mask slices (0, -ws), (-ws, -shift), (-shift, None) of the
 * padded size P). */
int win_region(const int p, const int P, const int ws, const int shift)
{
    return p < P - ws ? 0 : (p < P - shift ? 1 : 2);
}

#define HD 32 /* Channels per head: 32 in every Swin variant. */

/* Window multi-head self-attention with relative position bias and, for
 * shifted blocks, the -100 region mask. QKV is (rows, 3 C) laid out
 * [q | k | v], each [head][HD] (timm reshape(B_, N, 3, heads, -1)); O is
 * (rows, C) with channel head * HD + d. table is the
 * ((2 ws - 1)^2, heads) relative position bias table. Softmax is
 * computed online (running max and sum), in float.
 *
 * GPU version: one work-group per (window, head), one work-item per
 * query; the window's keys and values of that head are staged in local
 * memory (Ks, Vs: N * HD floats each). */
__kernel void win_attn(__global const float *QKV, __global float *O,
                       __global const float *table, const int C,
                       const int heads, const int ws, const int shift,
                       const int Hp, const int Wp, const int nWx,
                       const float scale, __local float *Ks, __local float *Vs)
{
    const int N = ws * ws, C3 = 3 * C, T2 = 2 * ws - 1;
    const long w = get_group_id(0);
    const int hh = get_group_id(1);
    const int lid = get_local_id(0), L = get_local_size(0);
    __global const float *base = QKV + w * N * C3;
    float4 q[HD / 4], acc[HD / 4];
    float m = -INFINITY, l = 0.0f;
    int idx, j, d, py, px, wy, wx, rq = 0;

    for (idx = lid; idx < N * (HD / 4); idx += L) {
        const int jj = idx / (HD / 4), d4 = idx % (HD / 4);

        vstore4(vload4(d4, base + (long)jj * C3 + C + hh * HD), idx, Ks);
        vstore4(vload4(d4, base + (long)jj * C3 + 2 * C + hh * HD), idx, Vs);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid >= N)
        return;

    for (d = 0; d < HD / 4; d++) {
        q[d] = vload4(d, base + (long)lid * C3 + hh * HD) * scale;
        acc[d] = 0.0f;
    }
    py = lid / ws;
    px = lid % ws;
    wy = (int)(w / nWx) * ws;
    wx = (int)(w % nWx) * ws;
    if (shift)
        rq = win_region(wy + py, Hp, ws, shift) * 3 +
             win_region(wx + px, Wp, ws, shift);

    for (j = 0; j < N; j++) {
        const int qy = j / ws, qx = j % ws;
        float4 s4 = 0.0f;
        float s, e;

        for (d = 0; d < HD / 4; d++)
            s4 = mad(q[d], vload4(j * (HD / 4) + d, Ks), s4);
        s = s4.x + s4.y + s4.z + s4.w +
            table[((py - qy + ws - 1) * T2 + (px - qx + ws - 1)) * heads + hh];
        if (shift && win_region(wy + qy, Hp, ws, shift) * 3 +
                             win_region(wx + qx, Wp, ws, shift) !=
                         rq)
            s -= 100.0f;
        if (s > m) {
            const float c = exp(m - s);

            l *= c;
            for (d = 0; d < HD / 4; d++)
                acc[d] *= c;
            m = s;
        }
        e = exp(s - m);
        l += e;
        for (d = 0; d < HD / 4; d++)
            acc[d] = mad((float4)(e), vload4(j * (HD / 4) + d, Vs), acc[d]);
    }
    l = 1.0f / l;
    for (d = 0; d < HD / 4; d++)
        vstore4(acc[d] * l, d, O + (w * N + lid) * C + hh * HD);
}

/* CPU version of win_attn (no local memory, no barrier): one work-item
 * per (query, window, head), keys and values read through the cache. */
__kernel void win_attn_cpu(__global const float *QKV, __global float *O,
                           __global const float *table, const int C,
                           const int heads, const int ws, const int shift,
                           const int Hp, const int Wp, const int nWx,
                           const float scale)
{
    const int N = ws * ws, C3 = 3 * C, T2 = 2 * ws - 1;
    const int lid = get_global_id(0);
    const long w = get_global_id(1);
    const int hh = get_global_id(2);
    __global const float *base = QKV + w * N * C3;
    float4 q[HD / 4], acc[HD / 4];
    float m = -INFINITY, l = 0.0f;
    int j, d, py, px, wy, wx, rq = 0;

    if (lid >= N)
        return;
    for (d = 0; d < HD / 4; d++) {
        q[d] = vload4(d, base + (long)lid * C3 + hh * HD) * scale;
        acc[d] = 0.0f;
    }
    py = lid / ws;
    px = lid % ws;
    wy = (int)(w / nWx) * ws;
    wx = (int)(w % nWx) * ws;
    if (shift)
        rq = win_region(wy + py, Hp, ws, shift) * 3 +
             win_region(wx + px, Wp, ws, shift);

    for (j = 0; j < N; j++) {
        const int qy = j / ws, qx = j % ws;
        __global const float *kp = base + (long)j * C3 + C + hh * HD;
        __global const float *vp = kp + C;
        float4 s4 = 0.0f;
        float s, e;

        for (d = 0; d < HD / 4; d++)
            s4 = mad(q[d], vload4(d, kp), s4);
        s = s4.x + s4.y + s4.z + s4.w +
            table[((py - qy + ws - 1) * T2 + (px - qx + ws - 1)) * heads + hh];
        if (shift && win_region(wy + qy, Hp, ws, shift) * 3 +
                             win_region(wx + qx, Wp, ws, shift) !=
                         rq)
            s -= 100.0f;
        if (s > m) {
            const float c = exp(m - s);

            l *= c;
            for (d = 0; d < HD / 4; d++)
                acc[d] *= c;
            m = s;
        }
        e = exp(s - m);
        l += e;
        for (d = 0; d < HD / 4; d++)
            acc[d] = mad((float4)(e), vload4(d, vp), acc[d]);
    }
    l = 1.0f / l;
    for (d = 0; d < HD / 4; d++)
        vstore4(acc[d] * l, d, O + (w * N + lid) * C + hh * HD);
}

/* Swin patch merging gather (timm PatchMerging): X (H, W, C) -> Y
 * (H/2 * W/2, 4 C), the 2 x 2 neighbours concatenated in the order
 * (0,0), (1,0), (0,1), (1,1) as (dy, dx). H and W are even. One
 * work-item per float4 of Y. */
__kernel void patch_merge(__global const float *X, __global float *Y,
                          const int H, const int W, const int C)
{
    const int W2 = W / 2;
    const long i = get_global_id(0);
    long row;
    int k, q, c, oy, ox;

    if (i >= (long)(H / 2) * W2 * C)
        return;
    row = i / C; /* 4 C floats = C float4 per output row. */
    k = (int)(i % C) * 4;
    q = k / C;
    c = k % C;
    oy = (int)(row / W2);
    ox = (int)(row % W2);
    vstore4(
        vload4(0,
               X + ((long)(2 * oy + (q & 1)) * W + 2 * ox + (q >> 1)) * C + c),
        0, Y + row * 4 * C + k);
}

/* AdaptiveAvgPool2d(s) on X (H, W, C) -> P (s * s, C), with PyTorch's
 * bins [floor(i H / s), ceil((i + 1) H / s)). One work-item per output
 * element. */
__kernel void adaptive_avgpool(__global const float *X, __global float *P,
                               const int H, const int W, const int C,
                               const int s)
{
    const long i = get_global_id(0);
    int c, oy, ox, y0, y1, x0, x1, y, x;
    float sum = 0.0f;

    if (i >= (long)s * s * C)
        return;
    c = (int)(i % C);
    ox = (int)((i / C) % s);
    oy = (int)(i / C / s);
    y0 = oy * H / s;
    y1 = ((oy + 1) * H + s - 1) / s;
    x0 = ox * W / s;
    x1 = ((ox + 1) * W + s - 1) / s;
    for (y = y0; y < y1; y++)
        for (x = x0; x < x1; x++)
            sum += X[((long)y * W + x) * C + c];
    P[i] = sum / (float)((y1 - y0) * (x1 - x0));
}

/* Source coordinate of PyTorch's bilinear interpolation along one axis
 * (upsample_bilinear2d): integer index i0, next index offset i1p (0 at
 * the border) and weight lam of the next sample. */
void src_coord(const int d, const int in, const int out, const int align,
               int *i0, int *i1p, float *lam)
{
    float src;

    if (align) {
        const float scale = out > 1 ? (float)(in - 1) / (float)(out - 1) : 0.0f;

        src = scale * d;
    }
    else {
        const float scale = (float)in / (float)out;

        src = scale * (d + 0.5f) - 0.5f;
        if (src < 0.0f)
            src = 0.0f;
    }
    *i0 = (int)src;
    *i1p = *i0 < in - 1 ? 1 : 0;
    *lam = src - *i0;
}

/* Bilinear sample of float4 channel group c4 of an NHWC map (h, w, C). */
float4 bilerp4(__global const float *src, const int w, const int C,
               const int c4, const int y0, const int y1p, const float ly,
               const int x0, const int x1p, const float lx)
{
    const float4 a = vload4(c4, src + ((long)y0 * w + x0) * C);
    const float4 b = vload4(c4, src + ((long)y0 * w + x0 + x1p) * C);
    const float4 c = vload4(c4, src + ((long)(y0 + y1p) * w + x0) * C);
    const float4 d = vload4(c4, src + ((long)(y0 + y1p) * w + x0 + x1p) * C);

    return (1.0f - ly) * ((1.0f - lx) * a + lx * b) +
           ly * ((1.0f - lx) * c + lx * d);
}

/* F.interpolate(mode="bilinear") of src (h, w, C) to (H, W, C), written
 * into dst columns [doff, doff + C) of rows of ldd floats (a channel
 * slice of a concatenation). C, ldd and doff are multiples of 4. One
 * work-item per float4. */
__kernel void resize_bilinear(__global const float *src, const int h,
                              const int w, __global float *dst, const int H,
                              const int W, const int C, const int ldd,
                              const int doff, const int align)
{
    const int C4 = C >> 2;
    const long i = get_global_id(0);
    int c4, y, x, y0, y1p, x0, x1p;
    float ly, lx;
    long t;

    if (i >= (long)H * W * C4)
        return;
    t = i / C4;
    c4 = (int)(i % C4);
    y = (int)(t / W);
    x = (int)(t % W);
    src_coord(y, h, H, align, &y0, &y1p, &ly);
    src_coord(x, w, W, align, &x0, &x1p, &lx);
    vstore4(bilerp4(src, w, C, c4, y0, y1p, ly, x0, x1p, lx), c4,
            dst + t * ldd + doff);
}

/* Two chained F.interpolate(align_corners=False) calls without the
 * intermediate map: src (h, w, C) -> (H2, W2) -> dst (H, W, C). Used for
 * the UperNet stage at 1/2 scale, which is resized to 1/4 straight
 * after. One work-item per float4 of dst. */
__kernel void resize_bilinear2(__global const float *src, const int h,
                               const int w, const int H2, const int W2,
                               __global float *dst, const int H, const int W,
                               const int C)
{
    const int C4 = C >> 2;
    const long i = get_global_id(0);
    int c4, y, x, my0, my1p, mx0, mx1p, k;
    float mly, mlx;
    float4 v[4];
    long t;

    if (i >= (long)H * W * C4)
        return;
    t = i / C4;
    c4 = (int)(i % C4);
    y = (int)(t / W);
    x = (int)(t % W);
    src_coord(y, H2, H, 0, &my0, &my1p, &mly);
    src_coord(x, W2, W, 0, &mx0, &mx1p, &mlx);
    for (k = 0; k < 4; k++) {
        const int my = my0 + (k >> 1) * my1p, mx = mx0 + (k & 1) * mx1p;
        int y0, y1p, x0, x1p;
        float ly, lx;

        src_coord(my, h, H2, 0, &y0, &y1p, &ly);
        src_coord(mx, w, W2, 0, &x0, &x1p, &lx);
        v[k] = bilerp4(src, w, C, c4, y0, y1p, ly, x0, x1p, lx);
    }
    vstore4((1.0f - mly) * ((1.0f - mlx) * v[0] + mlx * v[1]) +
                mly * ((1.0f - mlx) * v[2] + mlx * v[3]),
            c4, dst + t * C);
}

/* im2col of a 3 x 3, padding 1 convolution over the channel
 * concatenation of five NHWC maps s0..s4 of (H, W, Cs) each, for output
 * rows [row0, row0 + nrows): col (nrows * W, 9 * 5 * Cs), column order
 * ((ky * 3 + kx) * 5 + map) * Cs + c (the host reorders the weights to
 * match). Cs is a multiple of 4. One work-item per float4. */
__kernel void im2col3x3_cat5(__global const float *s0, __global const float *s1,
                             __global const float *s2, __global const float *s3,
                             __global const float *s4, const int Cs,
                             const int H, const int W, const int row0,
                             const int nrows, __global float *col)
{
    const int K4 = 45 * Cs / 4;
    const long i = get_global_id(0);
    int k, kk, rem, map, c, y, x;
    float4 v = 0.0f;
    long t;

    if (i >= (long)nrows * W * K4)
        return;
    t = i / K4;
    k = (int)(i % K4) * 4;
    kk = k / (5 * Cs);
    rem = k % (5 * Cs);
    map = rem / Cs;
    c = rem % Cs;
    y = row0 + (int)(t / W) + kk / 3 - 1;
    x = (int)(t % W) + kk % 3 - 1;
    if (y >= 0 && y < H && x >= 0 && x < W) {
        __global const float *s = map == 0   ? s0
                                  : map == 1 ? s1
                                  : map == 2 ? s2
                                  : map == 3 ? s3
                                             : s4;

        v = vload4(0, s + ((long)y * W + x) * Cs + c);
    }
    vstore4(v, 0, col + t * (45 * Cs) + k);
}

#define MAX_CLASSES 64

/* Segmentation head output for the inner part of a tile: the logits
 * (h, w, ncls) at 1/4 scale are upsampled x4 (UpsamplingBilinear2d,
 * align_corners=True) to the S x S tile, and the n x n square starting at
 * (y0, x0) is turned into uint8: the class index (mode 0, first maximum
 * as numpy.argmax) or round(255 * softmax) per class, planar (mode 1).
 * One work-item per output pixel. */
__kernel void head_out(__global const float *Lg, const int h, const int w,
                       const int ncls, const int S, const int y0, const int x0,
                       const int n, __global uchar *out, const int mode)
{
    const long i = get_global_id(0);
    float v[MAX_CLASSES];
    int k, oy, ox, sy0, sy1p, sx0, sx1p, best = 0;
    float ly, lx, m;

    if (i >= (long)n * n)
        return;
    oy = (int)(i / n);
    ox = (int)(i % n);
    src_coord(y0 + oy, h, S, 1, &sy0, &sy1p, &ly);
    src_coord(x0 + ox, w, S, 1, &sx0, &sx1p, &lx);
    for (k = 0; k < ncls; k++) {
        const float a = Lg[((long)sy0 * w + sx0) * ncls + k];
        const float b = Lg[((long)sy0 * w + sx0 + sx1p) * ncls + k];
        const float c = Lg[((long)(sy0 + sy1p) * w + sx0) * ncls + k];
        const float d = Lg[((long)(sy0 + sy1p) * w + sx0 + sx1p) * ncls + k];

        v[k] = (1.0f - ly) * ((1.0f - lx) * a + lx * b) +
               ly * ((1.0f - lx) * c + lx * d);
        if (v[k] > v[best])
            best = k;
    }
    if (mode == 0) {
        out[i] = (uchar)best;
        return;
    }
    m = v[best];
    {
        float sum = 0.0f;

        for (k = 0; k < ncls; k++) {
            v[k] = exp(v[k] - m);
            sum += v[k];
        }
        sum = 255.0f / sum;
        for (k = 0; k < ncls; k++)
            out[(long)k * n * n + i] = (uchar)rint(v[k] * sum);
    }
}

#endif /* FH_GEMM_ONLY */

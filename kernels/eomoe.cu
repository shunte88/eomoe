// eomoe CUDA kernels. Every kernel is a plain extern "C" __global__ taking only pointers
// and plain values, loaded by name from the fatbin (see src/gpu.rs), so an all-Rust
// (rust-cuda) module exporting the same names can replace this file.
// Numerics mirror the CPU reference (src/cpu.rs, src/quant.rs): f32 activations,
// weights dequantized on the fly from ggml blocks.

#include <stdint.h>
#include <cuda_fp16.h>

__device__ __forceinline__ float ld_f16(const uint8_t* p) {
    return __half2float(__ushort_as_half((unsigned short)(p[0] | (p[1] << 8))));
}

// Sum across the block (blockDim.x a multiple of 32, <= 1024); result valid in all threads.
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();  // part[] may still be read by a previous call
    if ((threadIdx.x & 31) == 0) part[w] = v;
    __syncthreads();
    v = (threadIdx.x < nw) ? part[threadIdx.x] : 0.0f;
    if (w == 0)
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (threadIdx.x == 0) part[0] = v;
    __syncthreads();
    return part[0];
}

// y[t][r] = sum_i W[r][i] * x[t][i] for f32 W. grid (n_rows, T), block multiple of 32.
extern "C" __global__ void mm_f32(const uint8_t* w, unsigned long long row_bytes, int k,
                                  const float* x, float* y, int n_rows) {
    const int r = blockIdx.x, t = blockIdx.y;
    const float* row = (const float*)(w + (size_t)r * row_bytes);
    const float* xt = x + (size_t)t * k;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) acc += row[i] * xt[i];
    acc = block_sum(acc);
    if (threadIdx.x == 0) y[(size_t)t * n_rows + r] = acc;
}

// Prefill f32 matmul (routers): 64 rows x 64 tokens per block, k steps of 16 staged in shared
// memory, 4 x 4 outputs per thread, plain f32 FMAs. Requires k % 16 == 0 (checked on the host).
// grid (ceil(n_rows / 64), ceil(T / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256) gemm_f32(const uint8_t* w, unsigned long long row_bytes, int k,
                                                           const float* x, float* y, int n_rows, int T) {
    __shared__ float ws[16][68], xs[16][68];
    const int r0 = blockIdx.x * 64, t0 = blockIdx.y * 64, tid = threadIdx.x;
    const int tr = (tid & 15) * 4, tt = (tid >> 4) * 4, lr = tid >> 2, kq = (tid & 3) * 4;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < k; k0 += 16) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f), u = v;
        if (r0 + lr < n_rows) v = *(const float4*)((const float*)(w + (size_t)(r0 + lr) * row_bytes) + k0 + kq);
        if (t0 + lr < T) u = *(const float4*)(x + (size_t)(t0 + lr) * k + k0 + kq);
        __syncthreads();  // the previous step's tiles are consumed
        ws[kq][lr] = v.x; ws[kq + 1][lr] = v.y; ws[kq + 2][lr] = v.z; ws[kq + 3][lr] = v.w;
        xs[kq][lr] = u.x; xs[kq + 1][lr] = u.y; xs[kq + 2][lr] = u.z; xs[kq + 3][lr] = u.w;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            const float4 a = *(const float4*)&ws[kk][tr], b = *(const float4*)&xs[kk][tt];
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += av[i] * bv[j];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (r0 + tr + i < n_rows && t0 + tt + j < T) y[(size_t)(t0 + tt + j) * n_rows + r0 + tr + i] = acc[i][j];
}

__device__ __forceinline__ float ld_bf16(const uint16_t* p, size_t i) {
    return __uint_as_float((unsigned)p[i] << 16);
}

// mm_f32 for bf16 W (qwen4exp's hyper-connection mixes and ssm_beta_alpha).
extern "C" __global__ void mm_bf16(const uint8_t* w, unsigned long long row_bytes, int k,
                                   const float* x, float* y, int n_rows) {
    const int r = blockIdx.x, t = blockIdx.y;
    const uint16_t* row = (const uint16_t*)(w + (size_t)r * row_bytes);
    const float* xt = x + (size_t)t * k;
    float acc = 0.0f;
    if ((((size_t)row | (size_t)xt) & 15) == 0 && (k & 7) == 0) {
        // 8 weights per 16-byte load (scalar: 13.8 us for the 80 KB 4-row hc injects).
        for (int i = threadIdx.x; i < k / 8; i += blockDim.x) {
            const uint4 q = ((const uint4*)row)[i];
            const float4 a = ((const float4*)xt)[2 * i], c = ((const float4*)xt)[2 * i + 1];
            acc += __uint_as_float(q.x << 16) * a.x + __uint_as_float(q.x & 0xffff0000u) * a.y + __uint_as_float(q.y << 16) * a.z +
                   __uint_as_float(q.y & 0xffff0000u) * a.w + __uint_as_float(q.z << 16) * c.x + __uint_as_float(q.z & 0xffff0000u) * c.y +
                   __uint_as_float(q.w << 16) * c.z + __uint_as_float(q.w & 0xffff0000u) * c.w;
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) acc += ld_bf16(row, i) * xt[i];
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0) y[(size_t)t * n_rows + r] = acc;
}

// gemm_f32 for bf16 W: the same tiles, 4 weights per thread from one 8-byte load.
extern "C" __global__ void __launch_bounds__(256) gemm_bf16(const uint8_t* w, unsigned long long row_bytes, int k,
                                                            const float* x, float* y, int n_rows, int T) {
    __shared__ float ws[16][68], xs[16][68];
    const int r0 = blockIdx.x * 64, t0 = blockIdx.y * 64, tid = threadIdx.x;
    const int tr = (tid & 15) * 4, tt = (tid >> 4) * 4, lr = tid >> 2, kq = (tid & 3) * 4;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < k; k0 += 16) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f), u = v;
        if (r0 + lr < n_rows) {
            const uint2 q = *(const uint2*)((const uint16_t*)(w + (size_t)(r0 + lr) * row_bytes) + k0 + kq);
            v = make_float4(__uint_as_float(q.x << 16), __uint_as_float(q.x & 0xffff0000u), __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xffff0000u));
        }
        if (t0 + lr < T) u = *(const float4*)(x + (size_t)(t0 + lr) * k + k0 + kq);
        __syncthreads();
        ws[kq][lr] = v.x; ws[kq + 1][lr] = v.y; ws[kq + 2][lr] = v.z; ws[kq + 3][lr] = v.w;
        xs[kq][lr] = u.x; xs[kq + 1][lr] = u.y; xs[kq + 2][lr] = u.z; xs[kq + 3][lr] = u.w;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            const float4 a = *(const float4*)&ws[kk][tr], b = *(const float4*)&xs[kk][tt];
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += av[i] * bv[j];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (r0 + tr + i < n_rows && t0 + tt + j < T) y[(size_t)(t0 + tt + j) * n_rows + r0 + tr + i] = acc[i][j];
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// mm_bf16 with one warp per row, 8 rows per block: for short rows (qwen4exp's hc ups, 8192 x
// low), where a block per row leaves most threads idle. Needs 16-byte rows and k % 8 == 0.
extern "C" __global__ void __launch_bounds__(256) mm_bf16_w(const uint8_t* w, unsigned long long row_bytes, int k,
                                                            const float* x, float* y, int n_rows) {
    const int r = blockIdx.x * 8 + threadIdx.x / 32, t = blockIdx.y, lane = threadIdx.x & 31;
    if (r >= n_rows) return;
    const uint4* row = (const uint4*)(w + (size_t)r * row_bytes);
    const float4* xt = (const float4*)(x + (size_t)t * k);
    float acc = 0.0f;
    for (int i = lane; i < k / 8; i += 32) {
        const uint4 q = row[i];
        const float4 a = xt[2 * i], c = xt[2 * i + 1];
        acc += __uint_as_float(q.x << 16) * a.x + __uint_as_float(q.x & 0xffff0000u) * a.y + __uint_as_float(q.y << 16) * a.z +
               __uint_as_float(q.y & 0xffff0000u) * a.w + __uint_as_float(q.z << 16) * c.x + __uint_as_float(q.z & 0xffff0000u) * c.y +
               __uint_as_float(q.w << 16) * c.z + __uint_as_float(q.w & 0xffff0000u) * c.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t)t * n_rows + r] = acc;
}

// Quantized matvec: one warp per row, MM_ROWS rows per block; grid (ceil(n_rows/MM_ROWS), T),
// block 32 * MM_ROWS. Each lane decodes 8 elements of every 256-element super-block.
#define MM_ROWS 4

// Each dot computes TT tokens at once (x[j] = xt + j*k, j < n): the weights of a super-block
// are decoded once and reused across the tile. Per token the arithmetic is identical for
// every TT, so tiled and untiled launches give bit-identical results.

// Q4_K: 144 bytes: d f16, dmin f16, scales[12] (6-bit s/m pairs), qs[128]. A warp takes two
// super-blocks per step: lane l works on super-block sb + l/16, chunk c = (l/4)%4 (elements
// 64c..64c+63), quarter h = l%4: one 8-byte load of qs bytes 32c+8h..+7, whose low nibbles are
// elements 64c+8h..+7 (scale 2c) and high nibbles 64c+32+8h..+7 (scale 2c+1). The header is one
// 16-byte load. dot_q4_k and the multi-row dot_q4_k_r share these helpers, so per (row, token)
// the arithmetic matches bit for bit (MTP verify must agree with plain decode).
struct Q4kLane { uint2 q; float d1, m1, d2, m2; };
struct Q4kRaw { uint4 hd; uint2 q; };  // the lane's raw loads (header, 8 qs bytes)
__device__ __forceinline__ Q4kRaw q4k_ld(const uint8_t* b, int c, int h) {
    return {*(const uint4*)b, *(const uint2*)(b + 16 + 32 * c + 8 * h)};
}
__device__ __forceinline__ Q4kLane q4k_dec(const Q4kRaw& R, int c) {
    const uint4 hd = R.hd;
    const uint2 q = R.q;
    const int sh = 16 * (c & 1);  // scale indices 2c and 2c + 1: bytes 0-1 or 2-3 of their word
    const unsigned y = hd.y >> sh, z = hd.z >> sh, w = hd.w >> sh;
    int s1, m1, s2, m2;
    if (c < 2) {
        s1 = y & 63, s2 = (y >> 8) & 63, m1 = z & 63, m2 = (z >> 8) & 63;
    } else {
        s1 = (w & 0xF) | (((y >> 6) & 3) << 4), s2 = ((w >> 8) & 0xF) | (((y >> 14) & 3) << 4);
        m1 = ((w >> 4) & 0xF) | (((z >> 6) & 3) << 4), m2 = ((w >> 12) & 0xF) | (((z >> 14) & 3) << 4);
    }
    const float d = __half2float(__ushort_as_half((unsigned short)hd.x));
    const float dm = __half2float(__ushort_as_half((unsigned short)(hd.x >> 16)));
    return {q, d * s1, dm * m1, d * s2, dm * m2};
}
__device__ __forceinline__ Q4kLane q4k_lane(const uint8_t* b, int c, int h) { return q4k_dec(q4k_ld(b, c, h), c); }
// (float)v for v < 2^23 without I2F (a slow conversion unit): 2^23 + v is exact, then subtract.
__device__ __forceinline__ float u2f(unsigned v) { return __int_as_float(0x4B000000u | v) - 8388608.0f; }
// The lane's 16 weights, dequantized once and reused by every token: wf[0..8) the low run,
// wf[8..16) the high run.
__device__ __forceinline__ void q4k_unpack(const Q4kLane& L, float* wf) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned v = (i < 4 ? L.q.x : L.q.y) >> (8 * (i % 4));
        wf[i] = fmaf(L.d1, u2f(v & 0xF), -L.m1), wf[8 + i] = fmaf(L.d2, u2f((v >> 4) & 0xF), -L.m2);
    }
}
// x: the lane's low run (its high run is at x + 32). One FMA per weight and token.
__device__ __forceinline__ float q4k_dot(const float* wf, const float* x) {
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const float4 xl = *(const float4*)(x + 4 * i), xh = *(const float4*)(x + 32 + 4 * i);
        const float *l = wf + 4 * i, *hh = wf + 8 + 4 * i;
        s = fmaf(l[0], xl.x, s), s = fmaf(l[1], xl.y, s), s = fmaf(l[2], xl.z, s), s = fmaf(l[3], xl.w, s);
        s = fmaf(hh[0], xh.x, s), s = fmaf(hh[1], xh.y, s), s = fmaf(hh[2], xh.z, s), s = fmaf(hh[3], xh.w, s);
    }
    return s;
}
template <int TT>
__device__ __forceinline__ void dot_q4_k(const uint8_t* row, const float* xt, int k, int lane, int n, float* out) {
    const int c = (lane >> 2) & 3, h = lane & 3, xo = 64 * c + 8 * h;
    float acc[TT];
#pragma unroll
    for (int j = 0; j < TT; j++) acc[j] = 0.0f;
    for (int sb = lane >> 4; sb < k / 256; sb += 2) {
        const Q4kLane L = q4k_lane(row + sb * 144, c, h);
        float wf[16];
        q4k_unpack(L, wf);
#pragma unroll
        for (int j = 0; j < TT; j++)
            if (j < n) {
                const float* xj = xt + (size_t)j * k + sb * 256 + xo;
                acc[j] += q4k_dot(wf, xj);
            }
    }
#pragma unroll
    for (int j = 0; j < TT; j++) out[j] = warp_sum(acc[j]);
}

// Q5_K (bailingmoe3's attn_output / output): 176 bytes, Q4_K's header and lane split, then qh[32]
// (byte l, bit 2c / 2c + 1: +16 on element l of chunk c's low / high run) and qs[128] at 48.
template <int TT>
__device__ __forceinline__ void dot_q5_k(const uint8_t* row, const float* xt, int k, int lane, int n, float* out) {
    const int c = (lane >> 2) & 3, h = lane & 3, xo = 64 * c + 8 * h;
    float acc[TT];
#pragma unroll
    for (int j = 0; j < TT; j++) acc[j] = 0.0f;
    for (int sb = lane >> 4; sb < k / 256; sb += 2) {
        const uint8_t* b = row + sb * 176;
        const Q4kLane L = q4k_dec({*(const uint4*)b, *(const uint2*)(b + 48 + 32 * c + 8 * h)}, c);
        const uint2 qh = *(const uint2*)(b + 16 + 8 * h);
        float wf[16];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const unsigned v = (i < 4 ? L.q.x : L.q.y) >> (8 * (i % 4)), hb = (i < 4 ? qh.x : qh.y) >> (8 * (i % 4) + 2 * c);
            wf[i] = fmaf(L.d1, u2f((v & 0xF) | (hb & 1) << 4), -L.m1), wf[8 + i] = fmaf(L.d2, u2f(((v >> 4) & 0xF) | (hb & 2) << 3), -L.m2);
        }
#pragma unroll
        for (int j = 0; j < TT; j++)
            if (j < n) acc[j] += q4k_dot(wf, xt + (size_t)j * k + sb * 256 + xo);
    }
#pragma unroll
    for (int j = 0; j < TT; j++) out[j] = warp_sum(acc[j]);
}

// Q6_K: 210 bytes: ql[128], qh[64], scales[16] i8, d f16 at 208. A warp takes two super-blocks
// per step: lane l works on half h2 = (l >> 3) & 1 of super-block sb + (l >> 4), elements
// i = 4(l & 7)..+3 of each 32-element quadrant, so three word loads give 16 weights (per-lane
// byte loads were issue-bound at ~300 GB/s). 210 is even, not a multiple of 4: 2-byte loads.
__device__ __forceinline__ unsigned ld_u32_a2(const uint8_t* p) {
    const unsigned short* q = (const unsigned short*)p;
    return q[0] | ((unsigned)q[1] << 16);
}
// w[4q + j] = weight of element 128 h2 + 32q + i + j.
__device__ __forceinline__ void q6_k_w16(const uint8_t* b, int h2, int i, float* w) {
    const float d = ld_f16(b + 208);
    const unsigned qa = ld_u32_a2(b + 64 * h2 + i), qc = ld_u32_a2(b + 64 * h2 + 32 + i);
    const unsigned qh = ld_u32_a2(b + 128 + 32 * h2 + i);
    const int8_t* sc = (const int8_t*)(b + 192 + 8 * h2) + (i >> 4);
    const float d0 = d * sc[0], d1 = d * sc[2], d2 = d * sc[4], d3 = d * sc[6];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const unsigned a = qa >> (8 * j), c = qc >> (8 * j), h = qh >> (8 * j);
        w[j] = d0 * (float)((int)((a & 0xF) | ((h & 3) << 4)) - 32);
        w[4 + j] = d1 * (float)((int)((c & 0xF) | (((h >> 2) & 3) << 4)) - 32);
        w[8 + j] = d2 * (float)((int)(((a >> 4) & 0xF) | (((h >> 4) & 3) << 4)) - 32);
        w[12 + j] = d3 * (float)((int)(((c >> 4) & 0xF) | (((h >> 6) & 3) << 4)) - 32);
    }
}
__device__ __forceinline__ float dot16(const float* w, const float* x) {
    const float4 x0 = *(const float4*)x, x1 = *(const float4*)(x + 32), x2 = *(const float4*)(x + 64), x3 = *(const float4*)(x + 96);
    return w[0] * x0.x + w[1] * x0.y + w[2] * x0.z + w[3] * x0.w + w[4] * x1.x + w[5] * x1.y + w[6] * x1.z + w[7] * x1.w +
           w[8] * x2.x + w[9] * x2.y + w[10] * x2.z + w[11] * x2.w + w[12] * x3.x + w[13] * x3.y + w[14] * x3.z + w[15] * x3.w;
}
template <int TT>
__device__ __forceinline__ void dot_q6_k(const uint8_t* row, const float* xt, int k, int l, int n, float* out) {
    float acc[TT];
#pragma unroll
    for (int j = 0; j < TT; j++) acc[j] = 0.0f;
    const int h2 = (l >> 3) & 1, i = 4 * (l & 7);
    for (int sb = l >> 4; sb < k / 256; sb += 2) {
        float w[16];
        q6_k_w16(row + sb * 210, h2, i, w);
#pragma unroll
        for (int j = 0; j < TT; j++)
            if (j < n) acc[j] += dot16(w, xt + (size_t)j * k + sb * 256 + 128 * h2 + i);
    }
#pragma unroll
    for (int j = 0; j < TT; j++) out[j] = warp_sum(acc[j]);
}

// Q8_0: 34 bytes: d f16, qs[32] i8. Lane l takes elements 8(l%4)..+7 of blocks l/4, l/4 + 8, ...
// (8 blocks per warp step, so a warp keeps several 272-byte loads in flight; qs is 2-byte aligned).
template <int TT>
__device__ __forceinline__ void dot_q8_0(const uint8_t* row, const float* xt, int k, int l, int n, float* out) {
    float acc[TT];
#pragma unroll
    for (int j = 0; j < TT; j++) acc[j] = 0.0f;
    const int e = 8 * (l & 3);
#pragma unroll 4
    for (int b = l >> 2; b < k / 32; b += 8) {
        const uint8_t* blk = row + b * 34;
        const float d = ld_f16(blk);
        const unsigned short* p = (const unsigned short*)(blk + 2 + e);
        float w[8];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const unsigned short u = p[i];
            w[2 * i] = d * (float)(int8_t)(u & 0xFF);
            w[2 * i + 1] = d * (float)(int8_t)(u >> 8);
        }
#pragma unroll
        for (int j = 0; j < TT; j++) {
            if (j < n) {
                const float* xj = xt + (size_t)j * k + b * 32 + e;
                const float4 a = *(const float4*)xj, c = *(const float4*)(xj + 4);
                acc[j] += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * c.x + w[5] * c.y + w[6] * c.z + w[7] * c.w;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < TT; j++) out[j] = warp_sum(acc[j]);
}

// Q4_0: 18 bytes: d f16, qs[16]: element j = (qs[j] & 15) - 8, element j + 16 = qs[j] >> 4 - 8.
// Lane l takes half h = l%2 of block l/2, l/2 + 16, ...: qs bytes 8h..8h+7, i.e. elements
// 8h..8h+7 (low nibbles) and 16+8h..+7 (high), so a warp covers 16 blocks per step.
template <int TT>
__device__ __forceinline__ void dot_q4_0(const uint8_t* row, const float* xt, int k, int l, int n, float* out) {
    float acc[TT];
#pragma unroll
    for (int j = 0; j < TT; j++) acc[j] = 0.0f;
    const int h = l & 1;
#pragma unroll 2
    for (int b = l >> 1; b < k / 32; b += 16) {
        const uint8_t* blk = row + b * 18;
        const float d = ld_f16(blk);
        const unsigned short* p = (const unsigned short*)(blk + 2 + 8 * h);
        float w[16];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const unsigned u = p[i];
            w[2 * i] = d * (float)((int)(u & 15) - 8);
            w[2 * i + 1] = d * (float)((int)((u >> 8) & 15) - 8);
            w[8 + 2 * i] = d * (float)((int)((u >> 4) & 15) - 8);
            w[8 + 2 * i + 1] = d * (float)((int)((u >> 12) & 15) - 8);
        }
#pragma unroll
        for (int j = 0; j < TT; j++) {
            if (j < n) {
                const float* xj = xt + (size_t)j * k + b * 32 + 8 * h;
                const float4 a = *(const float4*)xj, c = *(const float4*)(xj + 4);
                const float4 e = *(const float4*)(xj + 16), f = *(const float4*)(xj + 20);
                acc[j] += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * c.x + w[5] * c.y + w[6] * c.z + w[7] * c.w
                        + w[8] * e.x + w[9] * e.y + w[10] * e.z + w[11] * e.w + w[12] * f.x + w[13] * f.y + w[14] * f.z + w[15] * f.w;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < TT; j++) out[j] = warp_sum(acc[j]);
}

// Q2_0 (Bonsai ternary): 18 bytes: d f16, qs[16]: element j = ((qs[j / 4] >> 2 (j % 4)) & 3) - 1.
// Lane l takes half h = l%2 of block l/2, l/2 + 16, ...: qs bytes 8h..8h+7, elements 32h..32h+31.
template <int TT>
__device__ __forceinline__ void dot_q2_0(const uint8_t* row, const float* xt, int k, int l, int n, float* out) {
    float acc[TT];
#pragma unroll
    for (int j = 0; j < TT; j++) acc[j] = 0.0f;
    const int h = l & 1;
#pragma unroll 2
    for (int b = l >> 1; b < k / 64; b += 16) {
        const uint8_t* blk = row + b * 18;
        const float d = ld_f16(blk);
        const unsigned short* p = (const unsigned short*)(blk + 2 + 8 * h);
        float w[32];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const unsigned u = p[i];
#pragma unroll
            for (int c = 0; c < 8; c++) w[8 * i + c] = d * (float)((int)((u >> (2 * c)) & 3) - 1);
        }
#pragma unroll
        for (int j = 0; j < TT; j++) {
            if (j >= n) break;
            const float4* xp = (const float4*)(xt + (size_t)j * k + b * 64 + 32 * h);
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const float4 x = xp[c];
                acc[j] += w[4 * c] * x.x + w[4 * c + 1] * x.y + w[4 * c + 2] * x.z + w[4 * c + 3] * x.w;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < TT; j++) out[j] = warp_sum(acc[j]);
}

// 16 bytes from any p as 4 words: 4 or 5 aligned 32-bit loads, never past p + 16.
__device__ __forceinline__ void ld16_a1(const uint8_t* p, unsigned* v) {
    const unsigned* a = (const unsigned*)((size_t)p & ~(size_t)3);
    const int sh = 8 * ((size_t)p & 3);
    const unsigned w[5] = {a[0], a[1], a[2], a[3], sh ? a[4] : 0u};
#pragma unroll
    for (int l = 0; l < 4; l++) v[l] = __funnelshift_r(w[l], w[l + 1], sh);
}

// Doubled e2m1 nibble (0 1 2 3 4 6 8 12, sign bit 3), as dot_mxfp4.
__device__ __forceinline__ float e2m1x2(unsigned q) {
    const int m = q & 7, v = m < 4 ? m : m < 6 ? 2 * m - 4 : 4 * m - 16;
    return (float)(q & 8 ? -v : v);
}

// MXFP4: 17 bytes: e8m0 scale, qs[16] e2m1 nibbles (low: elements 0..15, high: 16..31). Lane l
// takes whole blocks l, l + 32, ...: the 16 quant bytes in one ld16_a1 and x in float4s (byte
// loads per element were the cost). Values are doubled e2m1 (0 1 2 3 4 6 8 12, sign bit 3) times
// half the e8m0 scale, 2^(e - 128), as ggml.
template <int TT>
__device__ __forceinline__ void dot_mxfp4(const uint8_t* row, const float* xt, int k, int l, int n, float* out) {
    float acc[TT];
#pragma unroll
    for (int j = 0; j < TT; j++) acc[j] = 0.0f;
    for (int b = l; b < k / 32; b += 32) {
        const uint8_t* blk = row + b * 17;
        const unsigned e = blk[0];
        const float d = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
        unsigned v[4];
        ld16_a1(blk + 1, v);
        float w[32];
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const unsigned u = v[i >> 2] >> (8 * (i & 3));
            w[i] = d * e2m1x2(u & 15);
            w[i + 16] = d * e2m1x2((u >> 4) & 15);
        }
#pragma unroll
        for (int j = 0; j < TT; j++) {
            if (j >= n) break;
            const float4* xp = (const float4*)(xt + (size_t)j * k + b * 32);
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const float4 x = xp[c];
                acc[j] += w[4 * c] * x.x + w[4 * c + 1] * x.y + w[4 * c + 2] * x.z + w[4 * c + 3] * x.w;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < TT; j++) out[j] = warp_sum(acc[j]);
}

// NVFP4 (ggml type 40): 36 bytes per 64: four UE4M3 scales (sub-blocks of 16), then 32 nibble
// bytes, sub-block s's 8 bytes: low nibble -> element 16s + j, high -> 16s + j + 8. Values are
// doubled e2m1 times half the UE4M3 scale, as quant.rs. Lane l takes whole blocks l, l + 32, ...
__device__ __forceinline__ float ue4m3_half(unsigned x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const unsigned e = (x >> 3) & 15;
    const float m = (float)(x & 7);
    return 0.5f * (e == 0 ? m * exp2f(-9.0f) : (1.0f + m / 8.0f) * exp2f((float)e - 7.0f));
}
template <int TT>
__device__ __forceinline__ void dot_nvfp4(const uint8_t* row, const float* xt, int k, int l, int n, float* out) {
    float acc[TT];
#pragma unroll
    for (int j = 0; j < TT; j++) acc[j] = 0.0f;
    for (int b = l; b < k / 64; b += 32) {
        const unsigned* blk = (const unsigned*)(row + b * 36);
        const unsigned sc = blk[0];
#pragma unroll
        for (int s = 0; s < 4; s++) {
            const float d = ue4m3_half((sc >> (8 * s)) & 255);
            const unsigned q0 = blk[1 + 2 * s], q1 = blk[2 + 2 * s];
            float w[16];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const unsigned u = (j < 4 ? q0 : q1) >> (8 * (j & 3));
                w[j] = d * e2m1x2(u & 15);
                w[j + 8] = d * e2m1x2((u >> 4) & 15);
            }
#pragma unroll
            for (int j = 0; j < TT; j++) {
                if (j >= n) break;
                const float4* xp = (const float4*)(xt + (size_t)j * k + b * 64 + 16 * s);
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const float4 x = xp[c];
                    acc[j] += w[4 * c] * x.x + w[4 * c + 1] * x.y + w[4 * c + 2] * x.z + w[4 * c + 3] * x.w;
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < TT; j++) out[j] = warp_sum(acc[j]);
}

// ggml iq2s_grid: 10-bit index -> 8 magnitudes (bytes of 0x08 / 0x19 / 0x2b).
// IQ3_S grid (ggml iq3s_grid): 4 magnitudes per entry.
static __device__ const uint32_t IQ3S_GRID[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};
static __device__ const unsigned long long IQ2S_GRID[1024] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull, 0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x080808080819192bull,
    0x0808080808192b19ull, 0x08080808082b0808ull, 0x08080808082b082bull, 0x08080808082b1919ull, 0x08080808082b2b08ull, 0x0808080819080819ull, 0x0808080819081908ull, 0x080808081908192bull,
    0x0808080819082b19ull, 0x0808080819190808ull, 0x080808081919082bull, 0x0808080819191919ull, 0x0808080819192b08ull, 0x08080808192b0819ull, 0x08080808192b1908ull, 0x08080808192b192bull,
    0x08080808192b2b19ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b081919ull, 0x080808082b082b08ull, 0x080808082b190819ull, 0x080808082b191908ull, 0x080808082b2b0808ull,
    0x080808082b2b1919ull, 0x080808082b2b2b2bull, 0x0808081908080819ull, 0x0808081908081908ull, 0x080808190808192bull, 0x0808081908082b19ull, 0x0808081908190808ull, 0x080808190819082bull,
    0x0808081908191919ull, 0x0808081908192b08ull, 0x08080819082b0819ull, 0x08080819082b1908ull, 0x0808081919080808ull, 0x080808191908082bull, 0x0808081919081919ull, 0x0808081919082b08ull,
    0x0808081919190819ull, 0x0808081919191908ull, 0x080808191919192bull, 0x0808081919192b19ull, 0x08080819192b0808ull, 0x08080819192b1919ull, 0x08080819192b2b08ull, 0x080808192b080819ull,
    0x080808192b081908ull, 0x080808192b190808ull, 0x080808192b19082bull, 0x080808192b191919ull, 0x080808192b2b0819ull, 0x080808192b2b1908ull, 0x0808082b08080808ull, 0x0808082b0808082bull,
    0x0808082b08081919ull, 0x0808082b08082b08ull, 0x0808082b08190819ull, 0x0808082b08191908ull, 0x0808082b082b0808ull, 0x0808082b082b2b2bull, 0x0808082b19080819ull, 0x0808082b19081908ull,
    0x0808082b1908192bull, 0x0808082b19082b19ull, 0x0808082b19190808ull, 0x0808082b19191919ull, 0x0808082b2b080808ull, 0x0808082b2b081919ull, 0x0808082b2b082b2bull, 0x0808082b2b191908ull,
    0x0808082b2b2b082bull, 0x0808190808080819ull, 0x0808190808081908ull, 0x080819080808192bull, 0x0808190808082b19ull, 0x0808190808190808ull, 0x080819080819082bull, 0x0808190808191919ull,
    0x0808190808192b08ull, 0x08081908082b0819ull, 0x08081908082b1908ull, 0x08081908082b192bull, 0x08081908082b2b19ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819081919ull,
    0x0808190819082b08ull, 0x0808190819082b2bull, 0x0808190819190819ull, 0x0808190819191908ull, 0x080819081919192bull, 0x0808190819192b19ull, 0x08081908192b0808ull, 0x08081908192b082bull,
    0x08081908192b1919ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b08192bull, 0x080819082b082b19ull, 0x080819082b190808ull, 0x080819082b191919ull, 0x080819082b192b08ull,
    0x080819082b2b0819ull, 0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull, 0x0808191908081919ull, 0x0808191908082b08ull, 0x0808191908082b2bull, 0x0808191908190819ull,
    0x0808191908191908ull, 0x080819190819192bull, 0x0808191908192b19ull, 0x08081919082b0808ull, 0x08081919082b1919ull, 0x08081919082b2b08ull, 0x0808191919080819ull, 0x0808191919081908ull,
    0x080819191908192bull, 0x0808191919082b19ull, 0x0808191919190808ull, 0x080819191919082bull, 0x0808191919191919ull, 0x0808191919192b08ull, 0x08081919192b0819ull, 0x08081919192b1908ull,
    0x080819192b080808ull, 0x080819192b08082bull, 0x080819192b081919ull, 0x080819192b082b08ull, 0x080819192b190819ull, 0x080819192b191908ull, 0x080819192b2b0808ull, 0x0808192b08080819ull,
    0x0808192b08081908ull, 0x0808192b0808192bull, 0x0808192b08082b19ull, 0x0808192b08190808ull, 0x0808192b08191919ull, 0x0808192b19080808ull, 0x0808192b19081919ull, 0x0808192b19082b08ull,
    0x0808192b19190819ull, 0x0808192b19191908ull, 0x0808192b192b0808ull, 0x0808192b2b080819ull, 0x0808192b2b081908ull, 0x0808192b2b190808ull, 0x08082b0808080808ull, 0x08082b080808082bull,
    0x08082b0808081919ull, 0x08082b0808082b08ull, 0x08082b0808190819ull, 0x08082b0808191908ull, 0x08082b080819192bull, 0x08082b0808192b19ull, 0x08082b08082b0808ull, 0x08082b08082b1919ull,
    0x08082b08082b2b2bull, 0x08082b0819080819ull, 0x08082b0819081908ull, 0x08082b081908192bull, 0x08082b0819082b19ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b0819191919ull,
    0x08082b0819192b08ull, 0x08082b08192b0819ull, 0x08082b08192b1908ull, 0x08082b082b080808ull, 0x08082b082b081919ull, 0x08082b082b191908ull, 0x08082b082b2b2b2bull, 0x08082b1908080819ull,
    0x08082b1908081908ull, 0x08082b1908190808ull, 0x08082b190819082bull, 0x08082b1908191919ull, 0x08082b1908192b08ull, 0x08082b19082b0819ull, 0x08082b1919080808ull, 0x08082b1919081919ull,
    0x08082b1919082b08ull, 0x08082b1919190819ull, 0x08082b1919191908ull, 0x08082b19192b0808ull, 0x08082b192b080819ull, 0x08082b192b190808ull, 0x08082b2b08080808ull, 0x08082b2b08190819ull,
    0x08082b2b08191908ull, 0x08082b2b082b082bull, 0x08082b2b082b2b08ull, 0x08082b2b082b2b2bull, 0x08082b2b19190808ull, 0x08082b2b2b192b19ull, 0x0819080808080819ull, 0x0819080808081908ull,
    0x081908080808192bull, 0x0819080808082b19ull, 0x0819080808190808ull, 0x081908080819082bull, 0x0819080808191919ull, 0x0819080808192b08ull, 0x08190808082b0819ull, 0x08190808082b1908ull,
    0x08190808082b192bull, 0x0819080819080808ull, 0x081908081908082bull, 0x0819080819081919ull, 0x0819080819082b08ull, 0x0819080819190819ull, 0x0819080819191908ull, 0x081908081919192bull,
    0x0819080819192b19ull, 0x08190808192b0808ull, 0x08190808192b082bull, 0x08190808192b1919ull, 0x08190808192b2b08ull, 0x081908082b080819ull, 0x081908082b081908ull, 0x081908082b08192bull,
    0x081908082b190808ull, 0x081908082b191919ull, 0x081908082b192b08ull, 0x081908082b2b0819ull, 0x081908082b2b1908ull, 0x0819081908080808ull, 0x081908190808082bull, 0x0819081908081919ull,
    0x0819081908082b08ull, 0x0819081908082b2bull, 0x0819081908190819ull, 0x0819081908191908ull, 0x081908190819192bull, 0x0819081908192b19ull, 0x08190819082b0808ull, 0x08190819082b082bull,
    0x08190819082b1919ull, 0x08190819082b2b08ull, 0x0819081919080819ull, 0x0819081919081908ull, 0x081908191908192bull, 0x0819081919082b19ull, 0x0819081919190808ull, 0x081908191919082bull,
    0x0819081919191919ull, 0x0819081919192b08ull, 0x08190819192b0819ull, 0x08190819192b1908ull, 0x081908192b080808ull, 0x081908192b08082bull, 0x081908192b081919ull, 0x081908192b082b08ull,
    0x081908192b190819ull, 0x081908192b191908ull, 0x0819082b08080819ull, 0x0819082b08081908ull, 0x0819082b08082b19ull, 0x0819082b08190808ull, 0x0819082b08191919ull, 0x0819082b082b0819ull,
    0x0819082b082b1908ull, 0x0819082b19080808ull, 0x0819082b19081919ull, 0x0819082b19190819ull, 0x0819082b19191908ull, 0x0819082b2b080819ull, 0x0819082b2b081908ull, 0x0819082b2b190808ull,
    0x0819190808080808ull, 0x081919080808082bull, 0x0819190808081919ull, 0x0819190808082b08ull, 0x0819190808190819ull, 0x0819190808191908ull, 0x081919080819192bull, 0x0819190808192b19ull,
    0x08191908082b0808ull, 0x08191908082b1919ull, 0x08191908082b2b08ull, 0x0819190819080819ull, 0x0819190819081908ull, 0x081919081908192bull, 0x0819190819082b19ull, 0x0819190819190808ull,
    0x081919081919082bull, 0x0819190819191919ull, 0x0819190819192b08ull, 0x08191908192b0819ull, 0x08191908192b1908ull, 0x081919082b080808ull, 0x081919082b08082bull, 0x081919082b081919ull,
    0x081919082b082b08ull, 0x081919082b190819ull, 0x081919082b191908ull, 0x081919082b2b0808ull, 0x0819191908080819ull, 0x0819191908081908ull, 0x081919190808192bull, 0x0819191908082b19ull,
    0x0819191908190808ull, 0x081919190819082bull, 0x0819191908191919ull, 0x0819191908192b08ull, 0x08191919082b0819ull, 0x08191919082b1908ull, 0x0819191919080808ull, 0x081919191908082bull,
    0x0819191919081919ull, 0x0819191919082b08ull, 0x0819191919190819ull, 0x0819191919191908ull, 0x08191919192b0808ull, 0x081919192b080819ull, 0x081919192b081908ull, 0x081919192b190808ull,
    0x0819192b08080808ull, 0x0819192b08081919ull, 0x0819192b08082b08ull, 0x0819192b08190819ull, 0x0819192b08191908ull, 0x0819192b082b0808ull, 0x0819192b19080819ull, 0x0819192b19081908ull,
    0x0819192b19190808ull, 0x0819192b2b080808ull, 0x0819192b2b2b2b2bull, 0x08192b0808080819ull, 0x08192b0808081908ull, 0x08192b080808192bull, 0x08192b0808082b19ull, 0x08192b0808190808ull,
    0x08192b0808191919ull, 0x08192b0808192b08ull, 0x08192b08082b0819ull, 0x08192b0819080808ull, 0x08192b081908082bull, 0x08192b0819081919ull, 0x08192b0819082b08ull, 0x08192b0819190819ull,
    0x08192b0819191908ull, 0x08192b08192b0808ull, 0x08192b082b080819ull, 0x08192b082b081908ull, 0x08192b1908080808ull, 0x08192b190808082bull, 0x08192b1908081919ull, 0x08192b1908082b08ull,
    0x08192b1908190819ull, 0x08192b1908191908ull, 0x08192b19082b0808ull, 0x08192b1919080819ull, 0x08192b1919081908ull, 0x08192b1919190808ull, 0x08192b19192b2b19ull, 0x08192b192b2b082bull,
    0x08192b2b08081908ull, 0x08192b2b08190808ull, 0x08192b2b19080808ull, 0x08192b2b1919192bull, 0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808081919ull, 0x082b080808082b08ull,
    0x082b080808190819ull, 0x082b080808191908ull, 0x082b08080819192bull, 0x082b080808192b19ull, 0x082b0808082b0808ull, 0x082b0808082b1919ull, 0x082b0808082b2b2bull, 0x082b080819080819ull,
    0x082b080819081908ull, 0x082b080819190808ull, 0x082b08081919082bull, 0x082b080819191919ull, 0x082b0808192b1908ull, 0x082b08082b080808ull, 0x082b08082b082b2bull, 0x082b08082b191908ull,
    0x082b08082b2b2b2bull, 0x082b081908080819ull, 0x082b081908081908ull, 0x082b081908190808ull, 0x082b08190819082bull, 0x082b081908191919ull, 0x082b0819082b0819ull, 0x082b081919080808ull,
    0x082b08191908082bull, 0x082b081919081919ull, 0x082b081919190819ull, 0x082b081919191908ull, 0x082b0819192b0808ull, 0x082b08192b080819ull, 0x082b08192b081908ull, 0x082b08192b190808ull,
    0x082b082b08080808ull, 0x082b082b08082b2bull, 0x082b082b082b082bull, 0x082b082b082b2b08ull, 0x082b082b082b2b2bull, 0x082b082b19081908ull, 0x082b082b19190808ull, 0x082b082b2b082b08ull,
    0x082b082b2b082b2bull, 0x082b082b2b2b2b08ull, 0x082b190808080819ull, 0x082b190808081908ull, 0x082b19080808192bull, 0x082b190808082b19ull, 0x082b190808190808ull, 0x082b190808191919ull,
    0x082b190808192b08ull, 0x082b1908082b0819ull, 0x082b1908082b1908ull, 0x082b190819080808ull, 0x082b19081908082bull, 0x082b190819081919ull, 0x082b190819082b08ull, 0x082b190819190819ull,
    0x082b190819191908ull, 0x082b1908192b0808ull, 0x082b19082b080819ull, 0x082b19082b081908ull, 0x082b19082b190808ull, 0x082b191908080808ull, 0x082b191908081919ull, 0x082b191908082b08ull,
    0x082b191908190819ull, 0x082b191908191908ull, 0x082b1919082b0808ull, 0x082b191919080819ull, 0x082b191919081908ull, 0x082b191919190808ull, 0x082b1919192b192bull, 0x082b19192b080808ull,
    0x082b192b08080819ull, 0x082b192b08081908ull, 0x082b192b08190808ull, 0x082b192b19080808ull, 0x082b192b19192b19ull, 0x082b2b0808080808ull, 0x082b2b0808081919ull, 0x082b2b0808190819ull,
    0x082b2b0808191908ull, 0x082b2b0819080819ull, 0x082b2b0819081908ull, 0x082b2b0819190808ull, 0x082b2b082b082b2bull, 0x082b2b082b2b2b2bull, 0x082b2b1908080819ull, 0x082b2b1908081908ull,
    0x082b2b1908190808ull, 0x082b2b192b191919ull, 0x082b2b2b08082b2bull, 0x082b2b2b082b082bull, 0x082b2b2b192b1908ull, 0x082b2b2b2b082b08ull, 0x082b2b2b2b082b2bull, 0x1908080808080819ull,
    0x1908080808081908ull, 0x190808080808192bull, 0x1908080808082b19ull, 0x1908080808190808ull, 0x190808080819082bull, 0x1908080808191919ull, 0x1908080808192b08ull, 0x1908080808192b2bull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x19080808082b192bull, 0x1908080819080808ull, 0x190808081908082bull, 0x1908080819081919ull, 0x1908080819082b08ull, 0x1908080819082b2bull,
    0x1908080819190819ull, 0x1908080819191908ull, 0x190808081919192bull, 0x1908080819192b19ull, 0x19080808192b0808ull, 0x19080808192b082bull, 0x19080808192b1919ull, 0x190808082b080819ull,
    0x190808082b081908ull, 0x190808082b190808ull, 0x190808082b191919ull, 0x190808082b192b08ull, 0x190808082b2b0819ull, 0x190808082b2b1908ull, 0x1908081908080808ull, 0x190808190808082bull,
    0x1908081908081919ull, 0x1908081908082b08ull, 0x1908081908190819ull, 0x1908081908191908ull, 0x190808190819192bull, 0x1908081908192b19ull, 0x19080819082b0808ull, 0x19080819082b082bull,
    0x19080819082b1919ull, 0x1908081919080819ull, 0x1908081919081908ull, 0x190808191908192bull, 0x1908081919082b19ull, 0x1908081919190808ull, 0x190808191919082bull, 0x1908081919191919ull,
    0x1908081919192b08ull, 0x19080819192b0819ull, 0x19080819192b1908ull, 0x190808192b080808ull, 0x190808192b08082bull, 0x190808192b081919ull, 0x190808192b082b08ull, 0x190808192b190819ull,
    0x190808192b191908ull, 0x190808192b2b0808ull, 0x1908082b08080819ull, 0x1908082b08081908ull, 0x1908082b08190808ull, 0x1908082b0819082bull, 0x1908082b08191919ull, 0x1908082b08192b08ull,
    0x1908082b082b1908ull, 0x1908082b19080808ull, 0x1908082b19081919ull, 0x1908082b19082b08ull, 0x1908082b19190819ull, 0x1908082b19191908ull, 0x1908082b192b0808ull, 0x1908082b2b080819ull,
    0x1908082b2b081908ull, 0x1908190808080808ull, 0x190819080808082bull, 0x1908190808081919ull, 0x1908190808082b08ull, 0x1908190808082b2bull, 0x1908190808190819ull, 0x1908190808191908ull,
    0x190819080819192bull, 0x1908190808192b19ull, 0x19081908082b0808ull, 0x19081908082b082bull, 0x19081908082b1919ull, 0x19081908082b2b08ull, 0x1908190819080819ull, 0x1908190819081908ull,
    0x190819081908192bull, 0x1908190819082b19ull, 0x1908190819190808ull, 0x190819081919082bull, 0x1908190819191919ull, 0x1908190819192b08ull, 0x19081908192b0819ull, 0x19081908192b1908ull,
    0x190819082b080808ull, 0x190819082b08082bull, 0x190819082b081919ull, 0x190819082b082b08ull, 0x190819082b190819ull, 0x190819082b191908ull, 0x190819082b2b0808ull, 0x1908191908080819ull,
    0x1908191908081908ull, 0x190819190808192bull, 0x1908191908082b19ull, 0x1908191908190808ull, 0x190819190819082bull, 0x1908191908191919ull, 0x1908191908192b08ull, 0x19081919082b0819ull,
    0x19081919082b1908ull, 0x1908191919080808ull, 0x190819191908082bull, 0x1908191919081919ull, 0x1908191919082b08ull, 0x1908191919190819ull, 0x1908191919191908ull, 0x19081919192b0808ull,
    0x19081919192b2b2bull, 0x190819192b080819ull, 0x190819192b081908ull, 0x190819192b190808ull, 0x1908192b08080808ull, 0x1908192b0808082bull, 0x1908192b08081919ull, 0x1908192b08082b08ull,
    0x1908192b08190819ull, 0x1908192b08191908ull, 0x1908192b082b0808ull, 0x1908192b19080819ull, 0x1908192b19081908ull, 0x1908192b19190808ull, 0x1908192b2b080808ull, 0x1908192b2b2b1919ull,
    0x19082b0808080819ull, 0x19082b0808081908ull, 0x19082b0808082b19ull, 0x19082b0808190808ull, 0x19082b080819082bull, 0x19082b0808191919ull, 0x19082b0808192b08ull, 0x19082b08082b0819ull,
    0x19082b08082b1908ull, 0x19082b0819080808ull, 0x19082b081908082bull, 0x19082b0819081919ull, 0x19082b0819082b08ull, 0x19082b0819190819ull, 0x19082b0819191908ull, 0x19082b08192b0808ull,
    0x19082b082b081908ull, 0x19082b082b190808ull, 0x19082b1908080808ull, 0x19082b190808082bull, 0x19082b1908081919ull, 0x19082b1908082b08ull, 0x19082b1908190819ull, 0x19082b1908191908ull,
    0x19082b19082b0808ull, 0x19082b1919080819ull, 0x19082b1919081908ull, 0x19082b1919190808ull, 0x19082b192b080808ull, 0x19082b192b19192bull, 0x19082b2b08080819ull, 0x19082b2b08081908ull,
    0x19082b2b08190808ull, 0x19082b2b19080808ull, 0x1919080808080808ull, 0x191908080808082bull, 0x1919080808081919ull, 0x1919080808082b08ull, 0x1919080808190819ull, 0x1919080808191908ull,
    0x191908080819192bull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x19190808082b082bull, 0x19190808082b1919ull, 0x19190808082b2b08ull, 0x1919080819080819ull, 0x1919080819081908ull,
    0x191908081908192bull, 0x1919080819082b19ull, 0x1919080819190808ull, 0x191908081919082bull, 0x1919080819191919ull, 0x1919080819192b08ull, 0x19190808192b0819ull, 0x19190808192b1908ull,
    0x191908082b080808ull, 0x191908082b08082bull, 0x191908082b081919ull, 0x191908082b082b08ull, 0x191908082b190819ull, 0x191908082b191908ull, 0x1919081908080819ull, 0x1919081908081908ull,
    0x191908190808192bull, 0x1919081908082b19ull, 0x1919081908190808ull, 0x191908190819082bull, 0x1919081908191919ull, 0x1919081908192b08ull, 0x19190819082b0819ull, 0x19190819082b1908ull,
    0x1919081919080808ull, 0x191908191908082bull, 0x1919081919081919ull, 0x1919081919082b08ull, 0x1919081919190819ull, 0x1919081919191908ull, 0x19190819192b0808ull, 0x191908192b080819ull,
    0x191908192b081908ull, 0x191908192b190808ull, 0x1919082b08080808ull, 0x1919082b08081919ull, 0x1919082b08082b08ull, 0x1919082b08190819ull, 0x1919082b08191908ull, 0x1919082b082b0808ull,
    0x1919082b19080819ull, 0x1919082b19081908ull, 0x1919082b19190808ull, 0x1919082b192b2b19ull, 0x1919082b2b080808ull, 0x1919190808080819ull, 0x1919190808081908ull, 0x191919080808192bull,
    0x1919190808082b19ull, 0x1919190808190808ull, 0x191919080819082bull, 0x1919190808191919ull, 0x1919190808192b08ull, 0x19191908082b0819ull, 0x19191908082b1908ull, 0x1919190819080808ull,
    0x191919081908082bull, 0x1919190819081919ull, 0x1919190819082b08ull, 0x1919190819190819ull, 0x1919190819191908ull, 0x19191908192b0808ull, 0x191919082b080819ull, 0x191919082b081908ull,
    0x191919082b190808ull, 0x1919191908080808ull, 0x191919190808082bull, 0x1919191908081919ull, 0x1919191908082b08ull, 0x1919191908190819ull, 0x1919191908191908ull, 0x19191919082b0808ull,
    0x1919191919080819ull, 0x1919191919081908ull, 0x1919191919190808ull, 0x191919192b080808ull, 0x1919192b08080819ull, 0x1919192b08081908ull, 0x1919192b08190808ull, 0x1919192b082b192bull,
    0x1919192b19080808ull, 0x19192b0808080808ull, 0x19192b080808082bull, 0x19192b0808081919ull, 0x19192b0808082b08ull, 0x19192b0808190819ull, 0x19192b0808191908ull, 0x19192b08082b0808ull,
    0x19192b0819080819ull, 0x19192b0819081908ull, 0x19192b0819190808ull, 0x19192b0819192b2bull, 0x19192b082b080808ull, 0x19192b1908080819ull, 0x19192b1908081908ull, 0x19192b1908190808ull,
    0x19192b1919080808ull, 0x19192b2b08080808ull, 0x19192b2b08192b19ull, 0x19192b2b2b081919ull, 0x19192b2b2b2b2b08ull, 0x192b080808080819ull, 0x192b080808081908ull, 0x192b08080808192bull,
    0x192b080808190808ull, 0x192b08080819082bull, 0x192b080808191919ull, 0x192b080808192b08ull, 0x192b0808082b0819ull, 0x192b0808082b1908ull, 0x192b080819080808ull, 0x192b080819081919ull,
    0x192b080819082b08ull, 0x192b080819190819ull, 0x192b080819191908ull, 0x192b0808192b0808ull, 0x192b08082b081908ull, 0x192b08082b190808ull, 0x192b081908080808ull, 0x192b08190808082bull,
    0x192b081908081919ull, 0x192b081908082b08ull, 0x192b081908190819ull, 0x192b081908191908ull, 0x192b0819082b0808ull, 0x192b081919080819ull, 0x192b081919081908ull, 0x192b081919190808ull,
    0x192b08192b080808ull, 0x192b08192b192b19ull, 0x192b082b08081908ull, 0x192b082b08190808ull, 0x192b082b19080808ull, 0x192b082b1919192bull, 0x192b082b2b2b0819ull, 0x192b190808080808ull,
    0x192b190808081919ull, 0x192b190808082b08ull, 0x192b190808190819ull, 0x192b190808191908ull, 0x192b1908082b0808ull, 0x192b190819080819ull, 0x192b190819081908ull, 0x192b190819190808ull,
    0x192b19082b080808ull, 0x192b191908080819ull, 0x192b191908081908ull, 0x192b191908190808ull, 0x192b191919080808ull, 0x192b191919082b2bull, 0x192b1919192b2b08ull, 0x192b19192b19082bull,
    0x192b192b08080808ull, 0x192b192b2b191908ull, 0x192b2b0808080819ull, 0x192b2b0808081908ull, 0x192b2b0808190808ull, 0x192b2b08192b1919ull, 0x192b2b082b192b08ull, 0x192b2b1908080808ull,
    0x192b2b19082b2b2bull, 0x192b2b2b1908082bull, 0x192b2b2b2b2b0819ull, 0x2b08080808080808ull, 0x2b0808080808082bull, 0x2b08080808081919ull, 0x2b08080808082b08ull, 0x2b08080808190819ull,
    0x2b08080808191908ull, 0x2b08080808192b19ull, 0x2b080808082b0808ull, 0x2b080808082b1919ull, 0x2b08080819080819ull, 0x2b08080819081908ull, 0x2b08080819190808ull, 0x2b0808081919082bull,
    0x2b08080819191919ull, 0x2b08080819192b08ull, 0x2b080808192b0819ull, 0x2b0808082b080808ull, 0x2b0808082b081919ull, 0x2b0808082b190819ull, 0x2b0808082b191908ull, 0x2b08081908080819ull,
    0x2b08081908081908ull, 0x2b08081908082b19ull, 0x2b08081908190808ull, 0x2b0808190819082bull, 0x2b08081908191919ull, 0x2b08081908192b08ull, 0x2b080819082b0819ull, 0x2b080819082b1908ull,
    0x2b08081919080808ull, 0x2b0808191908082bull, 0x2b08081919081919ull, 0x2b08081919082b08ull, 0x2b08081919190819ull, 0x2b08081919191908ull, 0x2b0808192b080819ull, 0x2b0808192b081908ull,
    0x2b0808192b190808ull, 0x2b0808192b2b2b19ull, 0x2b08082b08080808ull, 0x2b08082b08081919ull, 0x2b08082b08082b2bull, 0x2b08082b08190819ull, 0x2b08082b08191908ull, 0x2b08082b19080819ull,
    0x2b08082b19081908ull, 0x2b08082b19190808ull, 0x2b08190808080819ull, 0x2b08190808081908ull, 0x2b0819080808192bull, 0x2b08190808082b19ull, 0x2b08190808190808ull, 0x2b0819080819082bull,
    0x2b08190808191919ull, 0x2b08190808192b08ull, 0x2b081908082b0819ull, 0x2b08190819080808ull, 0x2b0819081908082bull, 0x2b08190819081919ull, 0x2b08190819082b08ull, 0x2b08190819190819ull,
    0x2b08190819191908ull, 0x2b081908192b0808ull, 0x2b0819082b080819ull, 0x2b0819082b081908ull, 0x2b0819082b190808ull, 0x2b08191908080808ull, 0x2b0819190808082bull, 0x2b08191908081919ull,
    0x2b08191908082b08ull, 0x2b08191908190819ull, 0x2b08191908191908ull, 0x2b081919082b0808ull, 0x2b08191919080819ull, 0x2b08191919081908ull, 0x2b08191919190808ull, 0x2b0819192b080808ull,
    0x2b0819192b082b2bull, 0x2b08192b08080819ull, 0x2b08192b08081908ull, 0x2b08192b08190808ull, 0x2b08192b082b2b19ull, 0x2b08192b19080808ull, 0x2b082b0808080808ull, 0x2b082b0808081919ull,
    0x2b082b0808190819ull, 0x2b082b0808191908ull, 0x2b082b0819080819ull, 0x2b082b0819081908ull, 0x2b082b0819190808ull, 0x2b082b082b2b082bull, 0x2b082b1908080819ull, 0x2b082b1908081908ull,
    0x2b082b1919080808ull, 0x2b082b19192b1919ull, 0x2b082b2b082b082bull, 0x2b082b2b19192b08ull, 0x2b082b2b19192b2bull, 0x2b082b2b2b08082bull, 0x2b082b2b2b2b082bull, 0x2b19080808080819ull,
    0x2b19080808081908ull, 0x2b19080808082b19ull, 0x2b19080808190808ull, 0x2b1908080819082bull, 0x2b19080808191919ull, 0x2b19080808192b08ull, 0x2b190808082b1908ull, 0x2b19080819080808ull,
    0x2b1908081908082bull, 0x2b19080819081919ull, 0x2b19080819082b08ull, 0x2b19080819190819ull, 0x2b19080819191908ull, 0x2b190808192b0808ull, 0x2b1908082b080819ull, 0x2b1908082b081908ull,
    0x2b1908082b190808ull, 0x2b19081908080808ull, 0x2b19081908081919ull, 0x2b19081908190819ull, 0x2b19081908191908ull, 0x2b19081919080819ull, 0x2b19081919081908ull, 0x2b19081919190808ull,
    0x2b19081919192b2bull, 0x2b19082b08080819ull, 0x2b19082b08081908ull, 0x2b19082b08190808ull, 0x2b19082b19080808ull, 0x2b19082b2b2b192bull, 0x2b19190808080808ull, 0x2b1919080808082bull,
    0x2b19190808081919ull, 0x2b19190808082b08ull, 0x2b19190808190819ull, 0x2b19190808191908ull, 0x2b191908082b0808ull, 0x2b19190819080819ull, 0x2b19190819081908ull, 0x2b19190819190808ull,
    0x2b1919082b080808ull, 0x2b1919082b19192bull, 0x2b19191908080819ull, 0x2b19191908081908ull, 0x2b19191908190808ull, 0x2b19191919080808ull, 0x2b1919192b192b08ull, 0x2b1919192b2b0819ull,
    0x2b19192b08080808ull, 0x2b19192b1908192bull, 0x2b19192b192b1908ull, 0x2b192b0808080819ull, 0x2b192b0808081908ull, 0x2b192b0808190808ull, 0x2b192b08082b192bull, 0x2b192b0819080808ull,
    0x2b192b082b2b2b19ull, 0x2b192b1908080808ull, 0x2b192b1919082b19ull, 0x2b192b191919082bull, 0x2b192b2b2b190808ull, 0x2b2b080808080808ull, 0x2b2b080808081919ull, 0x2b2b080808082b2bull,
    0x2b2b080808191908ull, 0x2b2b0808082b082bull, 0x2b2b0808082b2b2bull, 0x2b2b080819080819ull, 0x2b2b080819081908ull, 0x2b2b080819190808ull, 0x2b2b08082b2b082bull, 0x2b2b08082b2b2b2bull,
    0x2b2b081919080808ull, 0x2b2b0819192b1919ull, 0x2b2b082b0808082bull, 0x2b2b082b08082b2bull, 0x2b2b082b082b082bull, 0x2b2b082b082b2b08ull, 0x2b2b082b082b2b2bull, 0x2b2b082b2b08082bull,
    0x2b2b082b2b082b08ull, 0x2b2b082b2b082b2bull, 0x2b2b082b2b2b2b08ull, 0x2b2b190808080819ull, 0x2b2b190808081908ull, 0x2b2b190808190808ull, 0x2b2b190819080808ull, 0x2b2b19082b082b19ull,
    0x2b2b19082b2b1908ull, 0x2b2b191908080808ull, 0x2b2b191908192b19ull, 0x2b2b192b19190819ull, 0x2b2b2b0808082b2bull, 0x2b2b2b08082b2b08ull, 0x2b2b2b082b2b082bull, 0x2b2b2b1919191908ull,
    0x2b2b2b192b08192bull, 0x2b2b2b2b08082b08ull, 0x2b2b2b2b08082b2bull, 0x2b2b2b2b082b0808ull, 0x2b2b2b2b082b082bull, 0x2b2b2b2b082b2b08ull, 0x2b2b2b2b2b082b08ull, 0x2b2b2b2b2b2b2b2bull,
};
// IQ2_XXS (ggml type 16): 66 bytes per 256: f16 d, then per 32 elements two u32: aux0's bytes
// index iq2xxs_grid (8 magnitudes each), aux1 holds four 7-bit sign fields (the 8th sign makes
// the count even) and a 4-bit scale: d * (0.5 + (aux1 >> 28)) / 4. Blocks are only 2-aligned
// (odd superblock counts per row), so u16 loads. Lane l takes groups of 32: l, l + 32, ...
static __device__ const unsigned long long IQ2XXS_GRID[256] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull, 0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x08080808082b0808ull,
    0x08080808082b082bull, 0x08080808082b2b08ull, 0x08080808082b2b2bull, 0x0808080819080819ull, 0x0808080819081908ull, 0x0808080819190808ull, 0x0808080819192b08ull, 0x08080808192b0819ull,
    0x08080808192b1908ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b082b2bull, 0x080808082b2b082bull, 0x0808081908080819ull, 0x0808081908081908ull, 0x0808081908190808ull,
    0x0808081908191919ull, 0x0808081919080808ull, 0x080808192b081908ull, 0x080808192b192b08ull, 0x0808082b08080808ull, 0x0808082b0808082bull, 0x0808082b082b082bull, 0x0808082b2b08082bull,
    0x0808190808080819ull, 0x0808190808081908ull, 0x0808190808190808ull, 0x08081908082b0819ull, 0x08081908082b1908ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819082b08ull,
    0x08081908192b0808ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b190808ull, 0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull, 0x0808191908082b08ull,
    0x08081919082b0808ull, 0x080819191908192bull, 0x08081919192b2b19ull, 0x080819192b080808ull, 0x080819192b190819ull, 0x0808192b08082b19ull, 0x0808192b08190808ull, 0x0808192b19080808ull,
    0x0808192b2b081908ull, 0x0808192b2b2b1908ull, 0x08082b0808080808ull, 0x08082b0808081919ull, 0x08082b0808082b08ull, 0x08082b0808191908ull, 0x08082b08082b2b08ull, 0x08082b0819080819ull,
    0x08082b0819081908ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b082b082b08ull, 0x08082b1908081908ull, 0x08082b1919080808ull, 0x08082b2b0808082bull, 0x08082b2b08191908ull,
    0x0819080808080819ull, 0x0819080808081908ull, 0x0819080808190808ull, 0x08190808082b0819ull, 0x0819080819080808ull, 0x08190808192b0808ull, 0x081908082b081908ull, 0x081908082b190808ull,
    0x081908082b191919ull, 0x0819081908080808ull, 0x0819081908082b08ull, 0x08190819082b0808ull, 0x0819081919190808ull, 0x0819081919192b2bull, 0x081908192b080808ull, 0x0819082b082b1908ull,
    0x0819082b19081919ull, 0x0819190808080808ull, 0x0819190808082b08ull, 0x08191908082b0808ull, 0x08191908082b1919ull, 0x0819190819082b19ull, 0x081919082b080808ull, 0x0819191908192b08ull,
    0x08191919192b082bull, 0x0819192b08080808ull, 0x0819192b0819192bull, 0x08192b0808080819ull, 0x08192b0808081908ull, 0x08192b0808190808ull, 0x08192b0819080808ull, 0x08192b082b080819ull,
    0x08192b1908080808ull, 0x08192b1908081919ull, 0x08192b192b2b0808ull, 0x08192b2b19190819ull, 0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808082b2bull, 0x082b080819081908ull,
    0x082b0808192b0819ull, 0x082b08082b080808ull, 0x082b08082b08082bull, 0x082b0819082b2b19ull, 0x082b081919082b08ull, 0x082b082b08080808ull, 0x082b082b0808082bull, 0x082b190808080819ull,
    0x082b190808081908ull, 0x082b190808190808ull, 0x082b190819080808ull, 0x082b19081919192bull, 0x082b191908080808ull, 0x082b191919080819ull, 0x082b1919192b1908ull, 0x082b192b2b190808ull,
    0x082b2b0808082b08ull, 0x082b2b08082b0808ull, 0x082b2b082b191908ull, 0x082b2b2b19081908ull, 0x1908080808080819ull, 0x1908080808081908ull, 0x1908080808190808ull, 0x1908080808192b08ull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x1908080819080808ull, 0x1908080819082b08ull, 0x190808081919192bull, 0x19080808192b0808ull, 0x190808082b080819ull, 0x190808082b081908ull,
    0x190808082b190808ull, 0x1908081908080808ull, 0x19080819082b0808ull, 0x19080819192b0819ull, 0x190808192b080808ull, 0x190808192b081919ull, 0x1908082b08080819ull, 0x1908082b08190808ull,
    0x1908082b19082b08ull, 0x1908082b1919192bull, 0x1908082b192b2b08ull, 0x1908190808080808ull, 0x1908190808082b08ull, 0x19081908082b0808ull, 0x190819082b080808ull, 0x190819082b192b19ull,
    0x190819190819082bull, 0x19081919082b1908ull, 0x1908192b08080808ull, 0x19082b0808080819ull, 0x19082b0808081908ull, 0x19082b0808190808ull, 0x19082b0819080808ull, 0x19082b0819081919ull,
    0x19082b1908080808ull, 0x19082b1919192b08ull, 0x19082b19192b0819ull, 0x19082b192b08082bull, 0x19082b2b19081919ull, 0x19082b2b2b190808ull, 0x1919080808080808ull, 0x1919080808082b08ull,
    0x1919080808190819ull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x191908082b080808ull, 0x191908082b082b08ull, 0x1919081908081908ull, 0x191908191908082bull, 0x191908192b2b1908ull,
    0x1919082b2b190819ull, 0x191919082b190808ull, 0x191919082b19082bull, 0x1919191908082b2bull, 0x1919192b08080819ull, 0x1919192b19191908ull, 0x19192b0808080808ull, 0x19192b0808190819ull,
    0x19192b0808192b19ull, 0x19192b08192b1908ull, 0x19192b1919080808ull, 0x19192b2b08082b08ull, 0x192b080808081908ull, 0x192b080808190808ull, 0x192b080819080808ull, 0x192b0808192b2b08ull,
    0x192b081908080808ull, 0x192b081919191919ull, 0x192b082b08192b08ull, 0x192b082b192b0808ull, 0x192b190808080808ull, 0x192b190808081919ull, 0x192b191908190808ull, 0x192b19190819082bull,
    0x192b19192b081908ull, 0x192b2b081908082bull, 0x2b08080808080808ull, 0x2b0808080808082bull, 0x2b08080808082b2bull, 0x2b08080819080819ull, 0x2b0808082b08082bull, 0x2b08081908081908ull,
    0x2b08081908192b08ull, 0x2b08081919080808ull, 0x2b08082b08190819ull, 0x2b08190808080819ull, 0x2b08190808081908ull, 0x2b08190808190808ull, 0x2b08190808191919ull, 0x2b08190819080808ull,
    0x2b081908192b0808ull, 0x2b08191908080808ull, 0x2b0819191908192bull, 0x2b0819192b191908ull, 0x2b08192b08082b19ull, 0x2b08192b19080808ull, 0x2b08192b192b0808ull, 0x2b082b080808082bull,
    0x2b082b1908081908ull, 0x2b082b2b08190819ull, 0x2b19080808081908ull, 0x2b19080808190808ull, 0x2b190808082b1908ull, 0x2b19080819080808ull, 0x2b1908082b2b0819ull, 0x2b1908190819192bull,
    0x2b1908192b080808ull, 0x2b19082b19081919ull, 0x2b19190808080808ull, 0x2b191908082b082bull, 0x2b19190819081908ull, 0x2b19191919190819ull, 0x2b192b082b080819ull, 0x2b192b19082b0808ull,
    0x2b2b08080808082bull, 0x2b2b080819190808ull, 0x2b2b08082b081919ull, 0x2b2b081908082b19ull, 0x2b2b082b08080808ull, 0x2b2b190808192b08ull, 0x2b2b2b0819190808ull, 0x2b2b2b1908081908ull,
};

template <int TT>
__device__ __forceinline__ void dot_iq2_xxs(const uint8_t* row, const float* xt, int k, int l, int n, float* out) {
    float acc[TT];
#pragma unroll
    for (int j = 0; j < TT; j++) acc[j] = 0.0f;
    for (int g = l; g < k / 32; g += 32) {
        const uint8_t* blk = row + (g >> 3) * 66;
        const unsigned short* q = (const unsigned short*)(blk + 2 + 8 * (g & 7));
        const unsigned a0 = q[0] | ((unsigned)q[1] << 16), a1 = q[2] | ((unsigned)q[3] << 16);
        const float db = ld_f16(blk) * (0.5f + (float)(a1 >> 28)) * 0.25f;
        float w[32];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const unsigned long long gr = IQ2XXS_GRID[(a0 >> (8 * i)) & 255];
            const unsigned s7 = (a1 >> (7 * i)) & 127, sg = s7 | ((__popc(s7) & 1) << 7);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float v = db * (float)((gr >> (8 * j)) & 255);
                w[8 * i + j] = (sg >> j) & 1 ? -v : v;
            }
        }
#pragma unroll
        for (int j = 0; j < TT; j++) {
            if (j >= n) break;
            const float4* xp = (const float4*)(xt + (size_t)j * k + g * 32);
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const float4 x = xp[c];
                acc[j] += w[4 * c] * x.x + w[4 * c + 1] * x.y + w[4 * c + 2] * x.z + w[4 * c + 3] * x.w;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < TT; j++) out[j] = warp_sum(acc[j]);
}

// mm_X: y[t][r] = W[r] . x[t], one weight matrix. grid (ceil(n_rows / MM_ROWS), ceil(T / TT)).
// mm_X_ids: the weights of token t start at wp[t] + off (grouped experts: one launch per
// projection for all the experts of a layer, each gathered row reading its own expert).
// A tile whose tokens straddle two experts falls back to one token at a time.
// _t8 variants tile 8 tokens (prefill); _t4 4 (MTP verify: fewer registers than _t8's 8
// accumulators); the plain ones take one token per grid row (decode).
template <int TT, void (*DOT)(const uint8_t*, const float*, int, int, int, float*)>
__device__ __forceinline__ void mm_tile(const uint8_t* w, unsigned long long row_bytes, int k,
                                        const float* x, float* y, int n_rows, int T) {
    const int r = blockIdx.x * MM_ROWS + (threadIdx.x >> 5), t0 = blockIdx.y * TT;
    if (r >= n_rows) return;
    float acc[TT];
    const int n = min(TT, T - t0);
    DOT(w + (size_t)r * row_bytes, x + (size_t)t0 * k, k, threadIdx.x & 31, n, acc);
    if ((threadIdx.x & 31) == 0)
        for (int j = 0; j < n; j++) y[(size_t)(t0 + j) * n_rows + r] = acc[j];
}
template <int TT, void (*DOT1)(const uint8_t*, const float*, int, int, int, float*),
          void (*DOT)(const uint8_t*, const float*, int, int, int, float*)>
__device__ __forceinline__ void mm_tile_ids(const unsigned long long* wp, unsigned long long off,
                                            unsigned long long row_bytes, int k, const float* x,
                                            float* y, int n_rows, int T) {
    const int r = blockIdx.x * MM_ROWS + (threadIdx.x >> 5), t0 = blockIdx.y * TT;
    if (r >= n_rows) return;
    const int n = min(TT, T - t0);
    bool same = true;
    for (int j = 1; j < n; j++) same &= wp[t0 + j] == wp[t0];
    float acc[TT];
    if (same) {
        DOT((const uint8_t*)(wp[t0] + off) + (size_t)r * row_bytes, x + (size_t)t0 * k, k, threadIdx.x & 31, n, acc);
    } else {
        for (int j = 0; j < n; j++)
            DOT1((const uint8_t*)(wp[t0 + j] + off) + (size_t)r * row_bytes, x + (size_t)(t0 + j) * k, k,
                 threadIdx.x & 31, 1, acc + j);
    }
    if ((threadIdx.x & 31) == 0)
        for (int j = 0; j < n; j++) y[(size_t)(t0 + j) * n_rows + r] = acc[j];
}
#define MM_QUANT(name, TT, sfx)                                                                    \
    extern "C" __global__ void mm_##name##sfx(const uint8_t* w, unsigned long long row_bytes, int k, \
                                              const float* x, float* y, int n_rows, int T) {        \
        mm_tile<TT, dot_##name<TT>>(w, row_bytes, k, x, y, n_rows, T);                             \
    }                                                                                              \
    extern "C" __global__ void mm_##name##_ids##sfx(const unsigned long long* wp, unsigned long long off, \
                                                    unsigned long long row_bytes, int k, const float* x, \
                                                    float* y, int n_rows, int T) {                 \
        mm_tile_ids<TT, dot_##name<1>, dot_##name<TT>>(wp, off, row_bytes, k, x, y, n_rows, T);    \
    }
MM_QUANT(q4_k, 1, )
MM_QUANT(q6_k, 1, )
MM_QUANT(q4_k, 8, _t8)
MM_QUANT(q6_k, 8, _t8)
MM_QUANT(q5_k, 1, )
MM_QUANT(q5_k, 8, _t8)
MM_QUANT(q8_0, 1, )
MM_QUANT(q8_0, 8, _t8)
MM_QUANT(q4_0, 8, _t8)
MM_QUANT(q2_0, 8, _t8)
MM_QUANT(mxfp4, 1, )
MM_QUANT(mxfp4, 8, _t8)
MM_QUANT(nvfp4, 1, )
MM_QUANT(nvfp4, 8, _t8)
MM_QUANT(iq2_xxs, 1, )
MM_QUANT(iq2_xxs, 8, _t8)

// _t4 (MTP verify): one warp takes Q4R / Q6R rows, so each x load (4 tokens) feeds
// several weight rows: one row per warp re-read ~28 bytes of x per weight byte and ran at ~160
// GB/s. Per (row, token) the arithmetic is dot_q4_k's / dot_q6_k's, so results stay bit-identical.
#define Q4R 4  // dot_q4_k_r rows per warp (1: 131 us, 2: 85, 4: 71 on 5120 x 5120, pipelined)
#define Q6R 4  // dot_q6_k_r rows per warp
template <int TT>
__device__ __forceinline__ void dot_q4_k_r(const uint8_t* w, unsigned long long rb, const float* xt, int k, int lane, int n, int nr, float* out) {
    const int c = (lane >> 2) & 3, h = lane & 3, xo = 64 * c + 8 * h;
    float acc[Q4R][TT];
#pragma unroll
    for (int r = 0; r < Q4R; r++)
#pragma unroll
        for (int j = 0; j < TT; j++) acc[r][j] = 0.0f;
    // Rows clamped, not skipped: every row's loads issue together. The next step's weights load
    // during this one's math (latency-bound without: ~45% of DRAM bandwidth, nothing saturated).
    const int nsb = k / 256;
    Q4kRaw R[Q4R];
    if ((lane >> 4) < nsb)
#pragma unroll
        for (int r = 0; r < Q4R; r++) R[r] = q4k_ld(w + min(r, nr - 1) * rb + (lane >> 4) * 144, c, h);
    for (int sb = lane >> 4; sb < nsb; sb += 2) {
        Q4kRaw N[Q4R];
        if (sb + 2 < nsb)
#pragma unroll
            for (int r = 0; r < Q4R; r++) N[r] = q4k_ld(w + min(r, nr - 1) * rb + (sb + 2) * 144, c, h);
        float wf[Q4R][16];
#pragma unroll
        for (int r = 0; r < Q4R; r++) q4k_unpack(q4k_dec(R[r], c), wf[r]);
#pragma unroll
        for (int r = 0; r < Q4R; r++) R[r] = N[r];
#pragma unroll
        for (int j = 0; j < TT; j++)  // token outer: its 32 x values load once for all rows
            if (j < n) {
                const float* xj = xt + (size_t)j * k + sb * 256 + xo;
#pragma unroll
                for (int r = 0; r < Q4R; r++) acc[r][j] += q4k_dot(wf[r], xj);
            }
    }
#pragma unroll
    for (int r = 0; r < Q4R; r++)
#pragma unroll
        for (int j = 0; j < TT; j++) out[r * TT + j] = warp_sum(acc[r][j]);
}
template <int TT>
__device__ __forceinline__ void dot_q6_k_r(const uint8_t* w, unsigned long long rb, const float* xt, int k, int l, int n, int nr, float* out) {
    float acc[Q6R][TT];
#pragma unroll
    for (int r = 0; r < Q6R; r++)
#pragma unroll
        for (int j = 0; j < TT; j++) acc[r][j] = 0.0f;
    const int h2 = (l >> 3) & 1, i = 4 * (l & 7);
    for (int sb = l >> 4; sb < k / 256; sb += 2) {
        float wv[Q6R][16];
#pragma unroll
        for (int r = 0; r < Q6R; r++) q6_k_w16(w + min(r, nr - 1) * rb + sb * 210, h2, i, wv[r]);
#pragma unroll
        for (int j = 0; j < TT; j++)  // token outer, as dot_q4_k_r
            if (j < n) {
                const float* xj = xt + (size_t)j * k + sb * 256 + 128 * h2 + i;
#pragma unroll
                for (int r = 0; r < Q6R; r++) acc[r][j] += dot16(wv[r], xj);
            }
    }
#pragma unroll
    for (int r = 0; r < Q6R; r++)
#pragma unroll
        for (int j = 0; j < TT; j++) out[r * TT + j] = warp_sum(acc[r][j]);
}
template <int TT, int MVR, void (*DOT)(const uint8_t*, unsigned long long, const float*, int, int, int, int, float*)>
__device__ __forceinline__ void mm_tile_r(const uint8_t* w, unsigned long long row_bytes, int k,
                                          const float* x, float* y, int n_rows, int T) {
    const int r0 = (blockIdx.x * MM_ROWS + (threadIdx.x >> 5)) * MVR, t0 = blockIdx.y * TT;
    if (r0 >= n_rows) return;
    const int n = min(TT, T - t0), nr = min(MVR, n_rows - r0);
    float acc[MVR * TT];
    DOT(w + (size_t)r0 * row_bytes, row_bytes, x + (size_t)t0 * k, k, threadIdx.x & 31, n, nr, acc);
    if ((threadIdx.x & 31) == 0)
        for (int r = 0; r < nr; r++)
            for (int j = 0; j < n; j++) y[(size_t)(t0 + j) * n_rows + r0 + r] = acc[r * TT + j];
}
extern "C" __global__ void mm_q4_k_t4(const uint8_t* w, unsigned long long rb, int k, const float* x, float* y, int n_rows, int T) {
    mm_tile_r<4, Q4R, dot_q4_k_r<4>>(w, rb, k, x, y, n_rows, T);
}
extern "C" __global__ void mm_q6_k_t4(const uint8_t* w, unsigned long long rb, int k, const float* x, float* y, int n_rows, int T) {
    mm_tile_r<4, Q6R, dot_q6_k_r<4>>(w, rb, k, x, y, n_rows, T);
}

// Q8_0 decode, few long rows (hc_down: 320 x 10240): one block per row, k split over the block
// (a warp per row was 320 warps, under one wave: ~210 GB/s). Grid (n_rows), block 256.
// One token only (T must be 1); x is read as float4, so it must be 16-byte aligned.
extern "C" __global__ void mm_q8_0_wide(const uint8_t* w, unsigned long long rb, int k, const float* x, float* y, int n_rows, int T) {
    const uint8_t* row = w + (size_t)blockIdx.x * rb;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < k / 8; c += blockDim.x) {
        const uint8_t* blk = row + (c >> 2) * 34;
        const float d = ld_f16(blk);
        const unsigned short* p = (const unsigned short*)(blk + 2 + 8 * (c & 3));
        const float4 a = *(const float4*)(x + 8 * c), b = *(const float4*)(x + 8 * c + 4);
        const unsigned short u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3];
        acc += d * ((float)(int8_t)(u0 & 0xFF) * a.x + (float)(int8_t)(u0 >> 8) * a.y + (float)(int8_t)(u1 & 0xFF) * a.z +
                    (float)(int8_t)(u1 >> 8) * a.w + (float)(int8_t)(u2 & 0xFF) * b.x + (float)(int8_t)(u2 >> 8) * b.y +
                    (float)(int8_t)(u3 & 0xFF) * b.z + (float)(int8_t)(u3 >> 8) * b.w);
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0) y[blockIdx.x] = acc;
}

// Q2_0 decode: each warp does Q2R rows so every x element it reads feeds Q2R weights (the 2-bit
// weights are a 16th of x's bytes). Lane takes 32-element chunk c (half c & 1 of block c >> 1) of
// a warp step of 32 chunks; weights for the next step load during this one's math.
#define Q2R 4
// x is int8 (quant_x8 qb 1, as llama.cpp's MMVQ q8_1): a float version was issue-bound (~4
// instructions per weight, 335 GB/s; this one: Bonsai decode 21.2 -> 23 tok/s). (w >> 2j) & 0x03030303 puts codes j, j+4, j+8, j+12 of
// a word in its bytes; x's words are 4x4 byte-transposed to match, so one dp4a takes 4 weights.
// Both levels of x (qh + ql / 254; qh alone missed the Bonsai decode floor, 0.0209 > 0.0197):
// with X = 254 qh + ql, sum (q - 1) x = d/254 (sum q X - sum X), sum X by dp4a with ones.
// No shared memory: lane l reads only its own chunks' x (32 B each). Grid (n_rows / 16, T), block 128.
__device__ __forceinline__ void tr4x4(uint4 a, uint32_t* t) {
    const uint32_t l01 = __byte_perm(a.x, a.y, 0x5140), h01 = __byte_perm(a.x, a.y, 0x7362);
    const uint32_t l23 = __byte_perm(a.z, a.w, 0x5140), h23 = __byte_perm(a.z, a.w, 0x7362);
    t[0] = __byte_perm(l01, l23, 0x5410);
    t[1] = __byte_perm(l01, l23, 0x7632);
    t[2] = __byte_perm(h01, h23, 0x5410);
    t[3] = __byte_perm(h01, h23, 0x7632);
}
__device__ __forceinline__ void q2_0_rows8(const uint8_t* w0, unsigned long long row_bytes, int k, const uint32_t* x8,
                                           const float* xsc, int xs, float* y, int n_rows) {
    const int r = (blockIdx.x * MM_ROWS + (threadIdx.x >> 5)) * Q2R;
    if (r >= n_rows) return;
    const int nr = min(Q2R, n_rows - r), l = threadIdx.x & 31, nch = k / 32;
    const uint8_t* w = w0 + (size_t)r * row_bytes;
    float acc[Q2R] = {};
    uint2 cur[Q2R];
    unsigned short dc[Q2R];
    auto ld = [&](int c, uint2* q, unsigned short* d) {
#pragma unroll
        for (int i = 0; i < Q2R; i++) {
            const uint8_t* blk = w + min(i, nr - 1) * row_bytes + (c >> 1) * 18;
            const unsigned short* p = (const unsigned short*)(blk + 2 + 8 * (c & 1));
            q[i].x = p[0] | (unsigned)p[1] << 16;
            q[i].y = p[2] | (unsigned)p[3] << 16;
            d[i] = *(const unsigned short*)blk;
        }
    };
    if (l < nch) ld(l, cur, dc);
    for (int c = l; c < nch; c += 32) {
        uint2 nx[Q2R];
        unsigned short dn[Q2R];
        if (c + 32 < nch) ld(c + 32, nx, dn);
        const uint4* xp = (const uint4*)(x8 + (size_t)c * 16);
        const uint4 a[4] = {xp[0], xp[1], xp[2], xp[3]};
        uint32_t t[8], u[8];  // qh, ql transposed
        tr4x4(a[0], t);
        tr4x4(a[1], t + 4);
        tr4x4(a[2], u);
        tr4x4(a[3], u + 4);
        int sh = 0, sl = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            sh = __dp4a((int)t[j], 0x01010101, sh);
            sl = __dp4a((int)u[j], 0x01010101, sl);
        }
        const float dx = xsc[(size_t)c * xs];
        const int sx = 254 * sh + sl;
#pragma unroll
        for (int i = 0; i < Q2R; i++) {
            int h = 0, lo = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int w0 = (int)((cur[i].x >> 2 * j) & 0x03030303u), w1 = (int)((cur[i].y >> 2 * j) & 0x03030303u);
                h = __dp4a(w0, (int)t[j], h);
                h = __dp4a(w1, (int)t[4 + j], h);
                lo = __dp4a(w0, (int)u[j], lo);
                lo = __dp4a(w1, (int)u[4 + j], lo);
            }
            acc[i] += __half2float(__ushort_as_half(dc[i])) * dx * (float)(254 * h + lo - sx);
        }
#pragma unroll
        for (int i = 0; i < Q2R; i++) {
            cur[i] = nx[i];
            dc[i] = dn[i];
        }
    }
#pragma unroll
    for (int i = 0; i < Q2R; i++) acc[i] = warp_sum(acc[i]);
    if (l == 0)
        for (int i = 0; i < nr; i++) y[r + i] = acc[i];
}
// x8: quant_x8(x, k, T, qb 1); token t = blockIdx.y. Scales (d / 254) after the T rows, token-minor.
extern "C" __global__ void mm8_q2_0(const uint8_t* w, unsigned long long row_bytes, int k, const uint32_t* x8, float* y, int n_rows, int T) {
    const int t = blockIdx.y;
    const float* sc = (const float*)(x8 + (size_t)T * k / 2) + t;
    q2_0_rows8(w, row_bytes, k, x8 + (size_t)t * k / 2, sc, T, y + (size_t)t * n_rows, n_rows);
}
extern "C" __global__ void mm8_q2_0_ids(const unsigned long long* wp, unsigned long long off, unsigned long long row_bytes, int k,
                                        const uint32_t* x8, float* y, int n_rows, int T) {
    const int t = blockIdx.y;
    const float* sc = (const float*)(x8 + (size_t)T * k / 2) + t;
    q2_0_rows8((const uint8_t*)(wp[t] + off), row_bytes, k, x8 + (size_t)t * k / 2, sc, T, y + (size_t)t * n_rows, n_rows);
}

// IQ2_XXS / NVFP4 decode on int8 x (quant_x8 qb 1, both levels: X = 254 qh + ql): the float
// dots read 4 bytes of x per weight against 0.26 / 0.56 bytes of weights (Bolt decode: shared
// experts ~40 GB/s, Mamba projections ~170 GB/s). Each warp does I8R rows so every x chunk it
// loads feeds I8R rows; lane l takes 32-element chunks l, l + 32, ... grid (ceil(n_rows / 16), T), block 128.
#define I8R 4
// One chunk of one row: sum over its 32 elements of w * X, times the weight scale(s).
__device__ __forceinline__ float i8c_iq2_xxs(const uint8_t* row, int c, const uint32_t* t, const uint32_t* u) {
    const uint8_t* blk = row + (c >> 3) * 66;
    const unsigned short* q = (const unsigned short*)(blk + 2 + 8 * (c & 7));
    const unsigned a0 = q[0] | ((unsigned)q[1] << 16), a1 = q[2] | ((unsigned)q[3] << 16);
    int h = 0, lo = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const unsigned long long gr = IQ2XXS_GRID[(a0 >> (8 * i)) & 255];
        const unsigned s7 = (a1 >> (7 * i)) & 127, sg = (s7 | ((__popc(s7) & 1) << 7)) * 0x01010101u;
        // Byte masks of the negated elements; (g ^ m) - m negates those bytes.
        const unsigned m0 = __vcmpne4(sg & 0x08040201u, 0), m1 = __vcmpne4(sg & 0x80402010u, 0);
        const int w0 = (int)__vsub4((unsigned)gr ^ m0, m0), w1 = (int)__vsub4((unsigned)(gr >> 32) ^ m1, m1);
        h = __dp4a(w0, (int)t[2 * i], h);
        h = __dp4a(w1, (int)t[2 * i + 1], h);
        lo = __dp4a(w0, (int)u[2 * i], lo);
        lo = __dp4a(w1, (int)u[2 * i + 1], lo);
    }
    return ld_f16(blk) * (0.5f + (float)(a1 >> 28)) * 0.25f * (float)(254 * h + lo);
}
// The 8 nibbles of q through a 16-entry int8 table (llama.cpp's get_int_from_table_16):
// .x = the low nibbles' values of bytes 0..3, .y = the high nibbles'.
__device__ __forceinline__ int2 nib_lut(unsigned q, unsigned t0, unsigned t1, unsigned t2, unsigned t3) {
    const unsigned sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    unsigned tmp[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const unsigned lo = __byte_perm(t0, t1, q >> (16 * i)), hi = __byte_perm(t2, t3, q >> (16 * i));
        tmp[i] = __byte_perm(lo, hi, sel >> (16 * i));
    }
    return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420), (int)__byte_perm(tmp[0], tmp[1], 0x7531));
}
// NVFP4: doubled e2m1 {0, 1, 2, 3, 4, 6, 8, 12} with the sign bit, one sum per 16 (its scale).
__device__ __forceinline__ float i8c_nvfp4(const uint8_t* row, int c, const uint32_t* t, const uint32_t* u) {
    const unsigned* blk = (const unsigned*)(row + (c >> 1) * 36);
    const unsigned sc = blk[0] >> (16 * (c & 1));
    float r = 0.0f;
#pragma unroll
    for (int s = 0; s < 2; s++) {
        const unsigned* q = blk + 1 + 2 * (2 * (c & 1) + s);
        const int2 a = nib_lut(q[0], 0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu);
        const int2 b = nib_lut(q[1], 0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu);
        const int ws[4] = {a.x, b.x, a.y, b.y};  // elements 0-3, 4-7, 8-11, 12-15 of the 16
        int h = 0, lo = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            h = __dp4a(ws[j], (int)t[4 * s + j], h);
            lo = __dp4a(ws[j], (int)u[4 * s + j], lo);
        }
        r += ue4m3_half((sc >> (8 * s)) & 255) * (float)(254 * h + lo);
    }
    return r;
}
// Signed bytes of the 8-element grid entry gr: sign bits sg (bit j: element j) applied.
__device__ __forceinline__ int2 grid_signed(unsigned long long gr, unsigned sg) {
    const unsigned s4 = sg * 0x01010101u, m0 = __vcmpne4(s4 & 0x08040201u, 0), m1 = __vcmpne4(s4 & 0x80402010u, 0);
    return make_int2((int)__vsub4((unsigned)gr ^ m0, m0), (int)__vsub4((unsigned)(gr >> 32) ^ m1, m1));
}
// IQ2_S (82-byte blocks of 256): per 8 elements a 10-bit grid index (qs | 2 qh bits), an explicit
// sign byte, and a 4-bit scale per 16: d (0.5 + s) / 4.
__device__ __forceinline__ float i8c_iq2_s(const uint8_t* row, int c, const uint32_t* t, const uint32_t* u) {
    const uint8_t* blk = row + (c >> 3) * 82;
    const int ib = c & 7;
    const unsigned qs = blk[2 + 4 * ib] | blk[3 + 4 * ib] << 8 | blk[4 + 4 * ib] << 16 | (unsigned)blk[5 + 4 * ib] << 24;
    const unsigned sg = blk[34 + 4 * ib] | blk[35 + 4 * ib] << 8 | blk[36 + 4 * ib] << 16 | (unsigned)blk[37 + 4 * ib] << 24;
    const unsigned qh = blk[66 + ib], sc = blk[74 + ib];
    float r = 0.0f;
#pragma unroll
    for (int half = 0; half < 2; half++) {
        int h = 0, lo = 0;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int i = 2 * half + j;
            const int2 w = grid_signed(IQ2S_GRID[((qs >> (8 * i)) & 255) | ((qh << (8 - 2 * i)) & 0x300)], (sg >> (8 * i)) & 255);
            h = __dp4a(w.x, (int)t[2 * i], h);
            h = __dp4a(w.y, (int)t[2 * i + 1], h);
            lo = __dp4a(w.x, (int)u[2 * i], lo);
            lo = __dp4a(w.y, (int)u[2 * i + 1], lo);
        }
        r += (0.5f + (float)((sc >> (4 * half)) & 15)) * (float)(254 * h + lo);
    }
    return ld_f16(blk) * 0.25f * r;
}
// IQ3_S (110-byte blocks of 256): per 4 elements a 9-bit grid index (qs | a qh bit), an explicit
// sign byte per 8, and a 4-bit scale per 32: d (1 + 2 s).
__device__ __forceinline__ int2 iq3s_pair(const uint8_t* qs, unsigned qh, unsigned sg, int l) {
    const unsigned long long g = IQ3S_GRID[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)] |
                                 (unsigned long long)IQ3S_GRID[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)] << 32;
    return grid_signed(g, sg);
}
__device__ __forceinline__ float i8c_iq3_s(const uint8_t* row, int c, const uint32_t* t, const uint32_t* u) {
    const uint8_t* blk = row + (c >> 3) * 110;
    const int ib = c & 7;
    const unsigned qh = blk[66 + ib];
    int h = 0, lo = 0;
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const int2 w = iq3s_pair(blk + 2 + 8 * ib, qh, blk[74 + 4 * ib + l], l);
        h = __dp4a(w.x, (int)t[2 * l], h);
        h = __dp4a(w.y, (int)t[2 * l + 1], h);
        lo = __dp4a(w.x, (int)u[2 * l], lo);
        lo = __dp4a(w.y, (int)u[2 * l + 1], lo);
    }
    return ld_f16(blk) * (float)(1 + 2 * ((blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15)) * (float)(254 * h + lo);
}
// IQ4_NL (18-byte blocks of 32): nibbles (byte j: element j low, j + 16 high) into kvalues_iq4nl.
__device__ __forceinline__ float i8c_iq4_nl(const uint8_t* row, int c, const uint32_t* t, const uint32_t* u) {
    const uint8_t* blk = row + (size_t)c * 18;
    const unsigned short* q = (const unsigned short*)(blk + 2);
    int h = 0, lo = 0;
#pragma unroll
    for (int w = 0; w < 4; w++) {
        const int2 a = nib_lut(q[2 * w] | (unsigned)q[2 * w + 1] << 16, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
        h = __dp4a(a.x, (int)t[w], h);
        h = __dp4a(a.y, (int)t[w + 4], h);
        lo = __dp4a(a.x, (int)u[w], lo);
        lo = __dp4a(a.y, (int)u[w + 4], lo);
    }
    return ld_f16(blk) * (float)(254 * h + lo);
}
// Q5_0 (22-byte blocks of 32): d, qh (bit j: element j's 5th bit), nibbles as IQ4_NL; q - 16.
__device__ __forceinline__ float i8c_q5_0(const uint8_t* row, int c, const uint32_t* t, const uint32_t* u) {
    const uint8_t* blk = row + (size_t)c * 22;
    const unsigned short* p = (const unsigned short*)(blk + 2);
    const unsigned qh = p[0] | (unsigned)p[1] << 16;
    int h = 0, lo = 0;
#pragma unroll
    for (int w = 0; w < 4; w++) {
        const unsigned q = p[2 + 2 * w] | (unsigned)p[3 + 2 * w] << 16;
        // 4 bits of qh -> bit 4 of each byte.
        const unsigned b0 = (((qh >> (4 * w)) & 15) * 0x00204081u & 0x01010101u) << 4, b1 = (((qh >> (16 + 4 * w)) & 15) * 0x00204081u & 0x01010101u) << 4;
        const int w0 = (int)__vsub4((q & 0x0F0F0F0Fu) | b0, 0x10101010u), w1 = (int)__vsub4(((q >> 4) & 0x0F0F0F0Fu) | b1, 0x10101010u);
        h = __dp4a(w0, (int)t[w], h);
        h = __dp4a(w1, (int)t[w + 4], h);
        lo = __dp4a(w0, (int)u[w], lo);
        lo = __dp4a(w1, (int)u[w + 4], lo);
    }
    return ld_f16(blk) * (float)(254 * h + lo);
}
template <float (*CH)(const uint8_t*, int, const uint32_t*, const uint32_t*)>
__device__ __forceinline__ void rows_i8(const uint8_t* w0, unsigned long long row_bytes, int k, const uint32_t* x8, const float* xsc,
                                        int xs, float* y, int n_rows) {
    const int r = (blockIdx.x * MM_ROWS + (threadIdx.x >> 5)) * I8R;
    if (r >= n_rows) return;
    const int nr = min(I8R, n_rows - r), l = threadIdx.x & 31;
    const uint8_t* w = w0 + (size_t)r * row_bytes;
    float acc[I8R] = {};
    for (int c = l; c < k / 32; c += 32) {
        const uint4* xp = (const uint4*)(x8 + (size_t)c * 16);
        const uint4 a0 = xp[0], a1 = xp[1], b0 = xp[2], b1 = xp[3];
        const uint32_t t[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, u[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        const float dx = xsc[(size_t)c * xs];
#pragma unroll
        for (int i = 0; i < I8R; i++) acc[i] += dx * CH(w + min(i, nr - 1) * row_bytes, c, t, u);
    }
#pragma unroll
    for (int i = 0; i < I8R; i++) acc[i] = warp_sum(acc[i]);
    if (l == 0)
        for (int i = 0; i < nr; i++) y[r + i] = acc[i];
}
#define MM8_I8(name)                                                                                   \
    extern "C" __global__ void mm8_##name(const uint8_t* w, unsigned long long row_bytes, int k, const uint32_t* x8, float* y, \
                                          int n_rows, int T) {                                         \
        const int t = blockIdx.y;                                                                      \
        rows_i8<i8c_##name>(w, row_bytes, k, x8 + (size_t)t * k / 2, (const float*)(x8 + (size_t)T * k / 2) + t, T, \
                            y + (size_t)t * n_rows, n_rows);                                           \
    }
MM8_I8(iq2_xxs)
MM8_I8(nvfp4)
MM8_I8(iq2_s)  // bailingmoe3's KDA gates (dense)
MM8_I8(q5_0)   // Nemotron 3 Nano (nemotron_gpu.rs) dense projections
// Experts by row on int8 x: row t's weights at wp[t] + off, one (token, expert) row per grid row
// (Bolt hot experts in decode: IQ2_XXS; Flash-Next: IQ2_S / IQ4_NL / Q5_0).
#define MM8_I8_IDS(name)                                                                               \
    extern "C" __global__ void mm8_##name##_ids(const unsigned long long* wp, unsigned long long off, unsigned long long row_bytes, \
                                                int k, const uint32_t* x8, float* y, int n_rows, int T) { \
        const int t = blockIdx.y;                                                                      \
        rows_i8<i8c_##name>((const uint8_t*)(wp[t] + off), row_bytes, k, x8 + (size_t)t * k / 2,      \
                            (const float*)(x8 + (size_t)T * k / 2) + t, T, y + (size_t)t * n_rows, n_rows); \
    }
MM8_I8_IDS(iq2_s)
MM8_I8_IDS(iq3_s)  // bailingmoe3's early / late down projections
MM8_I8_IDS(iq4_nl)
MM8_I8_IDS(q5_0)
MM8_I8_IDS(iq2_xxs)

// Q4_0 decode (one token per grid row): each warp does Q40R rows, so every x float4 it loads
// feeds Q40R blocks, and the 4x unrolled block loop keeps more loads in flight. Per row the lane
// split and the summation order are dot_q4_0's, so results are bit-identical to it. gemma4
// shapes: 1.3-1.45x (q 4096 x 2816: 25.5 -> 17.6 us, ~375 GB/s). grid (ceil(n_rows /
// (MM_ROWS * Q40R)), T), block 32 * MM_ROWS.
#define Q40R 2
__device__ __forceinline__ void rows_q4_0(const uint8_t* w, unsigned long long rb, int k, const float* x, float* y, int nr) {
    const int l = threadIdx.x & 31, h = l & 1;
    float acc[Q40R] = {};
#pragma unroll 4
    for (int b = l >> 1; b < k / 32; b += 16) {
        const float* xj = x + b * 32 + 8 * h;
        const float4 a = *(const float4*)xj, c = *(const float4*)(xj + 4);
        const float4 e = *(const float4*)(xj + 16), f = *(const float4*)(xj + 20);
#pragma unroll
        for (int r = 0; r < Q40R; r++) {
            const uint8_t* blk = w + (size_t)min(r, nr - 1) * rb + b * 18;  // clamped, not skipped
            const float d = ld_f16(blk);
            const unsigned short* p = (const unsigned short*)(blk + 2 + 8 * h);
            float v[16];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const unsigned u = p[i];
                v[2 * i] = d * (float)((int)(u & 15) - 8);
                v[2 * i + 1] = d * (float)((int)((u >> 8) & 15) - 8);
                v[8 + 2 * i] = d * (float)((int)((u >> 4) & 15) - 8);
                v[8 + 2 * i + 1] = d * (float)((int)((u >> 12) & 15) - 8);
            }
            acc[r] += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w
                    + v[8] * e.x + v[9] * e.y + v[10] * e.z + v[11] * e.w + v[12] * f.x + v[13] * f.y + v[14] * f.z + v[15] * f.w;
        }
    }
#pragma unroll
    for (int r = 0; r < Q40R; r++) acc[r] = warp_sum(acc[r]);
    if (l == 0)
        for (int r = 0; r < nr; r++) y[r] = acc[r];
}
extern "C" __global__ void mm_q4_0(const uint8_t* w, unsigned long long rb, int k, const float* x, float* y, int n_rows, int T) {
    const int r = (blockIdx.x * MM_ROWS + (threadIdx.x >> 5)) * Q40R, t = blockIdx.y;
    if (r >= n_rows) return;
    rows_q4_0(w + (size_t)r * rb, rb, k, x + (size_t)t * k, y + (size_t)t * n_rows + r, min(Q40R, n_rows - r));
}
extern "C" __global__ void mm_q4_0_ids(const unsigned long long* wp, unsigned long long off, unsigned long long rb, int k,
                                       const float* x, float* y, int n_rows, int T) {
    const int r = (blockIdx.x * MM_ROWS + (threadIdx.x >> 5)) * Q40R, t = blockIdx.y;
    if (r >= n_rows) return;
    rows_q4_0((const uint8_t*)(wp[t] + off) + (size_t)r * rb, rb, k, x + (size_t)t * k, y + (size_t)t * n_rows + r, min(Q40R, n_rows - r));
}

// MXFP4 expert decode (one token per grid row): each warp does MXR rows of one expert so every x
// float4 it loads feeds MXR blocks (x traffic was ~7.5x the 17-byte weight blocks). Lanes take
// whole blocks as dot_mxfp4. grid (ceil(n_rows / (MM_ROWS * MXR)), T), block 32 * MM_ROWS.
#define MXR 2
extern "C" __global__ void mm_mxfp4_ids_r2(const unsigned long long* wp, unsigned long long off,
                                           unsigned long long row_bytes, int k, const float* x,
                                           float* y, int n_rows, int T) {
    const int r = (blockIdx.x * MM_ROWS + (threadIdx.x >> 5)) * MXR, t = blockIdx.y, l = threadIdx.x & 31;
    if (r >= n_rows) return;
    const uint8_t* w = (const uint8_t*)(wp[t] + off) + (size_t)r * row_bytes;
    const float* xt = x + (size_t)t * k;
    float acc[MXR] = {};
    for (int b = l; b < k / 32; b += 32) {
        float xf[32];
#pragma unroll
        for (int c = 0; c < 8; c++) ((float4*)xf)[c] = ((const float4*)(xt + b * 32))[c];
#pragma unroll
        for (int i = 0; i < MXR; i++) {
            const uint8_t* blk = w + min(i, n_rows - 1 - r) * row_bytes + b * 17;
            const unsigned e = blk[0];
            unsigned v[4];
            ld16_a1(blk + 1, v);
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const unsigned u = v[j >> 2] >> (8 * (j & 3));
                s += e2m1x2(u & 15) * xf[j] + e2m1x2((u >> 4) & 15) * xf[j + 16];
            }
            acc[i] += __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23) * s;
        }
    }
#pragma unroll
    for (int i = 0; i < MXR; i++) acc[i] = warp_sum(acc[i]);
    if (l == 0)
        for (int i = 0; i < MXR && r + i < n_rows; i++) y[(size_t)t * n_rows + r + i] = acc[i];
}

// Per-head matvec (MLA: q_nope through attn_k_b, the latent output through attn_v_b): head h's
// weights are the n_rows rows at w + h * w_hs; y[t * y_ts + h * y_hs + r] = W_h[r] . (the k
// floats at x + t * x_ts + h * x_hs). grid (ceil(n_rows / MM_ROWS), T, heads), block 32 * MM_ROWS.
// Decode only; prefill uses gemm_heads_* (GEMM_QUANT).
template <void (*DOT)(const uint8_t*, const float*, int, int, int, float*)>
__device__ __forceinline__ void mm_heads_tile(const uint8_t* w, unsigned long long row_bytes, unsigned long long w_hs,
                                              int k, const float* x, int x_ts, int x_hs, float* y, int y_ts,
                                              int y_hs, int n_rows) {
    const int r = blockIdx.x * MM_ROWS + (threadIdx.x >> 5), t = blockIdx.y, h = blockIdx.z;
    if (r >= n_rows) return;
    float acc;
    DOT(w + h * w_hs + (size_t)r * row_bytes, x + (size_t)t * x_ts + (size_t)h * x_hs, k, threadIdx.x & 31, 1, &acc);
    if ((threadIdx.x & 31) == 0) y[(size_t)t * y_ts + (size_t)h * y_hs + r] = acc;
}
#define MM_HEADS(name)                                                                              \
    extern "C" __global__ void mm_heads_##name(const uint8_t* w, unsigned long long row_bytes,     \
                                               unsigned long long w_hs, int k, const float* x, int x_ts, \
                                               int x_hs, float* y, int y_ts, int y_hs, int n_rows) { \
        mm_heads_tile<dot_##name<1>>(w, row_bytes, w_hs, k, x, x_ts, x_hs, y, y_ts, y_hs, n_rows);  \
    }
MM_HEADS(q4_k)
MM_HEADS(q6_k)
MM_HEADS(q8_0)

// ---- Prefill GEMM: y[t][r] = W[r] . x[t] for many tokens, on tensor cores (mma.sync m16n8k16,
// f16 in, f32 accumulate), MMQ-style. Block: 128 rows x NT tokens (GB_T = 128 dense, GB_TI = 64
// experts), 4 warps; warp w owns rows 32w..32w+31 x all NT tokens (2 x NT/8 mma tiles). K advances one 32-element sub-block per
// step: thread i unpacks row r0+i's quants as exact f16 integers plus per-16 scale and min; the
// block splits x[t0..][k0..k0+31] into f16 hi + lo and sums each 16. Per 16 of K: p = q.x (two
// mmas), acc += sc * p - mn * sum(x), in f32. Weights are exact, activations ~f32. Row strides of
// 40 halves keep the fragment loads bank-conflict free.
// sm_75 (Turing) has no k16 f16 mma: two k8 ones, k 0-7 (a0, a1, b0) then k 8-15 (a2, a3, b1),
// into a zeroed partial added to c once. Chaining them on c rounds at c's scale twice per 16
// (Bonsai gate mean 0.0205 > floor 0.0197).
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#pragma unroll
    for (int i = 0; i < 4; i++) c[i] += d[i];
#endif
}
__device__ __forceinline__ void split_h2(float x, float y, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(x, y);
    const float2 hf = __half22float2(h);
    const __half2 l = __floats2half2_rn(x - hf.x, y - hf.y);
    hi = *(const uint32_t*)&h;
    lo = *(const uint32_t*)&l;
}
#define GB_R 128
#define GB_T 128  // tokens per tile: dense projections
#define GB_TI 64  // expert (_ids) GEMM tile

// Sub-block j (elements 32j..32j+31) of a quantized row as exact small integers q[l] (f16) and
// per-16 scales: element 32j + l = sc[l / 16] * q[l] - mn[l / 16].
__device__ __forceinline__ uint32_t h2u(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t*)&h;
}
template <bool Q5>
__device__ __forceinline__ void qk_dec(uint4 hd, uint4 u0, uint4 u1, uint4 h0, uint4 h1, int is, uint32_t* q, float* sc, float* mn);
__device__ __forceinline__ void cp16(void* s, const void* g, int n);
__device__ __forceinline__ void cp_commit();
__device__ __forceinline__ void cp_wait();
// Q5_K: Q4_K's header and nibbles (at 48, after qh[32]); qh byte l bit j: +16 on element l.
template <bool Q5>
__device__ __forceinline__ void qdeq32_qk(const uint8_t* row, int j, uint32_t* q, float* sc, float* mn) {
    const uint8_t* b = row + (j >> 3) * (Q5 ? 176 : 144);
    const int is = j & 7;
    // 16-byte loads: Q4_K / Q5_K blocks are 144 / 176 bytes, so qs is 16-aligned (rows are block multiples).
    const uint8_t* qs = b + (Q5 ? 48 : 16) + 32 * (is >> 1);
    uint4 h0 = {}, h1 = {};
    if (Q5) h0 = *(const uint4*)(b + 16), h1 = *(const uint4*)(b + 32);
    qk_dec<Q5>(*(const uint4*)b, *(const uint4*)qs, *(const uint4*)(qs + 16), h0, h1, is, q, sc, mn);
}
// Sub-block is of a Q4_K / Q5_K block from its 16-byte header (d, dmin, scales[12]; byte i of
// scales is sb(i)), its 32 nibble bytes u0 | u1 and (Q5) qh h0 | h1.
template <bool Q5>
__device__ __forceinline__ void qk_dec(uint4 hd, uint4 u0, uint4 u1, uint4 h0, uint4 h1, int is, uint32_t* q, float* sc, float* mn) {
    const auto sb = [&](int i) { return (int)(((i < 4 ? hd.y : i < 8 ? hd.z : hd.w) >> 8 * (i & 3)) & 0xFF); };
    int sv, mv;
    if (is < 4) { sv = sb(is) & 63; mv = sb(is + 4) & 63; }
    else { sv = (sb(is + 4) & 0xF) | ((sb(is - 4) >> 6) << 4); mv = (sb(is + 4) >> 4) | ((sb(is) >> 6) << 4); }
    const __half2 dm = *(const __half2*)&hd.x;
    sc[0] = sc[1] = __low2float(dm) * sv;
    mn[0] = mn[1] = __high2float(dm) * mv;
    const int sh = (is & 1) * 4;
    const unsigned w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    const unsigned hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned v = (w[i] >> sh) & 0x0F0F0F0Fu | (Q5 ? ((hw[i] >> is) & 0x01010101u) << 4 : 0);
        q[2 * i] = h2u(v & 0xFF, (v >> 8) & 0xFF);
        q[2 * i + 1] = h2u((v >> 16) & 0xFF, (v >> 24) & 0xFF);
    }
}
__device__ __forceinline__ void qdeq32_q4_k(const uint8_t* row, int j, uint32_t* q, float* sc, float* mn) { qdeq32_qk<false>(row, j, q, sc, mn); }
__device__ __forceinline__ void qdeq32_q5_k(const uint8_t* row, int j, uint32_t* q, float* sc, float* mn) { qdeq32_qk<true>(row, j, q, sc, mn); }

// 32 bytes from a 2-aligned p as 8 words, in 8 or 9 aligned 32-bit loads (not 16 16-bit ones).
__device__ __forceinline__ void ld32_a2(const uint8_t* p, unsigned* v) {
    if ((size_t)p & 2) {
        unsigned w[9];
#pragma unroll
        for (int l = 0; l < 9; l++) w[l] = *(const unsigned*)(p - 2 + 4 * l);
#pragma unroll
        for (int l = 0; l < 8; l++) v[l] = __funnelshift_r(w[l], w[l + 1], 16);
    } else {
#pragma unroll
        for (int l = 0; l < 8; l++) v[l] = *(const unsigned*)(p + 4 * l);
    }
}

// MXFP4: chunk j is block j (17 bytes, see dot_mxfp4); doubled e2m1 is exact in f16.
__device__ __forceinline__ void qdeq32_mxfp4(const uint8_t* row, int j, uint32_t* q, float* sc, float* mn) {
    const uint8_t* b = row + j * 17;
    const unsigned e = b[0];
    sc[0] = sc[1] = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
    mn[0] = mn[1] = 0.0f;
    unsigned v[4];
    ld16_a1(b + 1, v);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned u = v[i >> 1] >> (16 * (i & 1));  // qs[2i], qs[2i + 1]
        q[i] = h2u(e2m1x2(u & 15), e2m1x2((u >> 8) & 15));
        q[i + 8] = h2u(e2m1x2((u >> 4) & 15), e2m1x2((u >> 12) & 15));
    }
}

// Q8_0: chunk j is block j (34 bytes: f16 d, int8 qs[32]), 2-byte aligned; int8 is exact in f16.
__device__ __forceinline__ void qdeq32_q8_0(const uint8_t* row, int j, uint32_t* q, float* sc, float* mn) {
    const uint8_t* b = row + j * 34;
    sc[0] = sc[1] = ld_f16(b);
    mn[0] = mn[1] = 0.0f;
    // Bias trick: f16 bits 0x64XX are 1024 + XX exactly, and XX = q ^ 0x80 = q + 128, so q = that - 1152.
    unsigned qv[8];
    ld32_a2(b + 2, qv);
    const __half2 bias = __float2half2_rn(1152.0f);
#pragma unroll
    for (int l = 0; l < 8; l++) {
        const unsigned v = qv[l] ^ 0x80808080u;
        unsigned lo = __byte_perm(v, 0x64646464u, 0x4140), hi = __byte_perm(v, 0x64646464u, 0x4342);
        const __half2 a0 = __hsub2(*(const __half2*)&lo, bias), a1 = __hsub2(*(const __half2*)&hi, bias);
        q[2 * l] = *(const uint32_t*)&a0;
        q[2 * l + 1] = *(const uint32_t*)&a1;
    }
}

// Q4_0: chunk j is block j (18 bytes: f16 d, qs[16]), 2-byte aligned; q - 8 in [-8, 7].
__device__ __forceinline__ void qdeq32_q4_0(const uint8_t* row, int j, uint32_t* q, float* sc, float* mn) {
    const uint8_t* b = row + j * 18;
    sc[0] = sc[1] = ld_f16(b);
    mn[0] = mn[1] = 0.0f;
    unsigned v[4];
    ld16_a1(b + 2, v);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned u = v[i >> 1] >> (16 * (i & 1));  // qs[2i], qs[2i + 1]
        q[i] = h2u((int)(u & 15) - 8, (int)((u >> 8) & 15) - 8);
        q[i + 8] = h2u((int)((u >> 4) & 15) - 8, (int)((u >> 12) & 15) - 8);
    }
}

// Q6_K: chunk j of a super-block is quadrant qd = j%4 of half n = (j/4)%2; q - 32 in [-32, 31].
__device__ __forceinline__ void qdeq32_q6_k(const uint8_t* row, int j, uint32_t* q, float* sc, float* mn) {
    const uint8_t* b = row + (j >> 3) * 210;
    const int n = (j >> 2) & 1, qd = j & 3;
    const uint8_t* ql = b + 64 * n + 32 * (qd & 1);
    const uint8_t* qh = b + 128 + 32 * n;
    const int8_t* s = (const int8_t*)(b + 192 + 8 * n) + 2 * qd;
    const float d = ld_f16(b + 208);
    sc[0] = d * s[0];
    sc[1] = d * s[1];
    mn[0] = mn[1] = 0.0f;
    const int sl = (qd >> 1) * 4, sh = 2 * qd;
    // Q6_K blocks are 210 bytes: 2- but not 4-aligned.
    unsigned lv[8], hv[8];
    ld32_a2(ql, lv);
    ld32_a2(qh, hv);
#pragma unroll
    for (int l = 0; l < 32; l += 4) {
        const unsigned lo = lv[l / 4] >> sl, hi = hv[l / 4] >> sh;
        int v[4];
#pragma unroll
        for (int c = 0; c < 4; c++) v[c] = (int)(((lo >> 8 * c) & 0xF) | (((hi >> 8 * c) & 3) << 4)) - 32;
        q[l / 2] = h2u(v[0], v[1]);
        q[l / 2 + 1] = h2u(v[2], v[3]);
    }
}

#define GB_KS 40
// LO false: x in f16 alone (gemm_nvfp4). wraw (Q4_K, WN 1): [GB_R][3] smem, where each thread's
// row's raw words for step j + 1 land by cp.async during step j (it alone reads them: no barrier).
template <void (*DEQ)(const uint8_t*, int, uint32_t*, float*, float*), bool PER32, int NT, int WN, bool LO = true>
__device__ __forceinline__ void gemm_tile(const uint8_t* w, unsigned long long row_bytes, int k, const float* x, int xst,
                                          int n_rows, int r0, int t0, int ts, int te, float (*acc)[(NT / 8 / WN)][4],
                                          __half (*wq)[GB_KS], float (*wsc)[2], float (*wmn)[2],
                                          __half (*xh)[GB_KS], __half (*xl)[GB_KS], float (*xs)[2], uint4 (*wraw)[3] = nullptr) {
    // Accumulates tokens [t0+ts, t0+te) of the tile (others get +0) using weights w; token t's x
    // row starts at x + t * xst. 128 * WN
    // threads: warp w owns rows 32(w%4).. and tokens NT/WN * (w/4)... WN 2: threads 0..127 decode
    // one weight row each while 128..255 stage x; WN 1: every thread does both.
    const int tid = threadIdx.x, lane = tid & 31, wr = ((tid >> 5) & 3) * 32, tn = (tid >> 7) * (NT / WN);
    const int g = lane >> 2, tq = lane & 3;
    const uint8_t* wrow = w + (size_t)(r0 + tid) * row_bytes;
    const int live = r0 + tid < n_rows ? 16 : 0;
    const auto fetch = [&](int j, uint4* d) {  // step j's header and nibbles (Q4_K)
        const uint8_t* b = wrow + (j >> 3) * 144;
        cp16(d, live ? b : w, live);
        cp16(d + 1, live ? b + 16 + 32 * ((j & 7) >> 1) : w, live);
        cp16(d + 2, live ? b + 32 + 32 * ((j & 7) >> 1) : w, live);
        cp_commit();
    };
    if (wraw) fetch(0, wraw[tid]);
    for (int j = 0; j < k / 32; j++) {
        __syncthreads();
        if (WN == 1 || tid < GB_R) {
            uint32_t q[16] = {};
            float sc2[2] = {0.0f, 0.0f}, mn2[2] = {0.0f, 0.0f};
            if (wraw) {
                cp_wait();
                const uint4 d0 = wraw[tid][0], d1 = wraw[tid][1], d2 = wraw[tid][2];
                if (j + 1 < k / 32) fetch(j + 1, wraw[tid]);
                if (live) qk_dec<false>(d0, d1, d2, {}, {}, j & 7, q, sc2, mn2);
            } else if (r0 + tid < n_rows) DEQ(wrow, j, q, sc2, mn2);
#pragma unroll
            for (int l = 0; l < 16; l += 4) *(uint4*)&wq[tid][2 * l] = make_uint4(q[l], q[l + 1], q[l + 2], q[l + 3]);
            wsc[tid][0] = sc2[0]; wsc[tid][1] = sc2[1];
            wmn[tid][0] = mn2[0]; wmn[tid][1] = mn2[1];
        }
        // x: 4 lanes per (token, 16-half); each loads 4 floats, splits hi/lo, sums the half.
        if (WN == 1 || tid >= GB_R)
        for (int i = tid & 127; i < 8 * NT; i += 128) {
            const int t = i >> 3, l = 4 * (i & 7);
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t >= ts && t < te) v = *(const float4*)&x[(size_t)(t0 + t) * xst + 32 * j + l];
            if constexpr (!LO) {  // no mins (NVFP4, Q8_0): no lo half, no sums
                *(__half2*)&xh[t][l] = __floats2half2_rn(v.x, v.y);
                *(__half2*)&xh[t][l + 2] = __floats2half2_rn(v.z, v.w);
                continue;
            }
            split_h2(v.x, v.y, *(uint32_t*)&xh[t][l], *(uint32_t*)&xl[t][l]);
            split_h2(v.z, v.w, *(uint32_t*)&xh[t][l + 2], *(uint32_t*)&xl[t][l + 2]);
            float sum = (v.x + v.y) + (v.z + v.w);
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            if ((i & 3) == 0) xs[t][(i >> 2) & 1] = sum;
        }
        __syncthreads();
        // Prefetch step j+1 into L1 so its loads overlap this step's mmas.
        if (j + 1 < k / 32) {
            if (!wraw && (WN == 1 || tid < GB_R) && r0 + (tid & 127) < n_rows)
                asm volatile("prefetch.global.L1 [%0];" ::"l"(w + (size_t)(r0 + (tid & 127)) * row_bytes + (size_t)(j + 1) * row_bytes / (k / 32)));
            if ((WN == 1 || tid >= GB_R) && (tid & 127) >= ts && (tid & 127) < te && (tid & 127) < NT)
                asm volatile("prefetch.global.L1 [%0];" ::"l"(x + (size_t)(t0 + (tid & 127)) * xst + 32 * (j + 1)));
        }
        // Q4_K's scale covers all 32 (PER32: one fold per 32); Q6_K's changes every 16.
        uint32_t a[2][2][4];
        float sc[2][2][2], mn[2][2][2];
#pragma unroll
        for (int hk = 0; hk < 2; hk++)
#pragma unroll
            for (int m = 0; m < 2; m++) {
                const int r = wr + 16 * m + g, kk = 16 * hk + 2 * tq;
                a[hk][m][0] = *(const uint32_t*)&wq[r][kk];
                a[hk][m][1] = *(const uint32_t*)&wq[r + 8][kk];
                a[hk][m][2] = *(const uint32_t*)&wq[r][kk + 8];
                a[hk][m][3] = *(const uint32_t*)&wq[r + 8][kk + 8];
                sc[hk][m][0] = wsc[r][hk]; sc[hk][m][1] = wsc[r + 8][hk];
                mn[hk][m][0] = wmn[r][hk]; mn[hk][m][1] = wmn[r + 8][hk];
            }
#pragma unroll
        for (int n = 0; n < (NT / 8 / WN); n++) {
            if (tn + 8 * n + 8 <= ts || tn + 8 * n >= te) continue;  // no token of this run
            const int t = tn + 8 * n + g, tc = tn + 8 * n + 2 * tq;
            uint32_t h[2][2], lo[2][2];
            float xsum[2][2];
#pragma unroll
            for (int hk = 0; hk < 2; hk++) {
                const int kk = 16 * hk + 2 * tq;
                h[hk][0] = *(const uint32_t*)&xh[t][kk]; h[hk][1] = *(const uint32_t*)&xh[t][kk + 8];
                lo[hk][0] = *(const uint32_t*)&xl[t][kk]; lo[hk][1] = *(const uint32_t*)&xl[t][kk + 8];
                xsum[hk][0] = xs[tc][hk]; xsum[hk][1] = xs[tc + 1][hk];
            }
#pragma unroll
            for (int m = 0; m < 2; m++) {
                float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int hk = 0; hk < 2; hk++) {
                    if constexpr (LO) mma16816(p, a[hk][m], lo[hk][0], lo[hk][1]);
                    mma16816(p, a[hk][m], h[hk][0], h[hk][1]);
                    if (!LO && (!PER32 || hk == 1)) {
                        acc[m][n][0] += sc[hk][m][0] * p[0];
                        acc[m][n][1] += sc[hk][m][0] * p[1];
                        acc[m][n][2] += sc[hk][m][1] * p[2];
                        acc[m][n][3] += sc[hk][m][1] * p[3];
                        p[0] = p[1] = p[2] = p[3] = 0.0f;
                    } else if (!PER32 || hk == 1) {
                        const float s0 = PER32 ? xsum[0][0] + xsum[1][0] : xsum[hk][0];
                        const float s1 = PER32 ? xsum[0][1] + xsum[1][1] : xsum[hk][1];
                        acc[m][n][0] += sc[hk][m][0] * p[0] - mn[hk][m][0] * s0;
                        acc[m][n][1] += sc[hk][m][0] * p[1] - mn[hk][m][0] * s1;
                        acc[m][n][2] += sc[hk][m][1] * p[2] - mn[hk][m][1] * s0;
                        acc[m][n][3] += sc[hk][m][1] * p[3] - mn[hk][m][1] * s1;
                        p[0] = p[1] = p[2] = p[3] = 0.0f;
                    }
                }
            }
        }
    }
}

template <int NT, int WN>
__device__ __forceinline__ void gemm_store(float* y, int yst, int n_rows, int r0, int t0, int T, float (*acc)[(NT / 8 / WN)][4]) {
    const int lane = threadIdx.x & 31, wr = ((threadIdx.x >> 5) & 3) * 32, g = lane >> 2, tq = lane & 3;
    const int tn = (threadIdx.x >> 7) * (NT / WN);
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int n = 0; n < (NT / 8 / WN); n++)
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const int row = r0 + wr + 16 * m + g + 8 * (c >> 1), t = t0 + tn + 8 * n + 2 * tq + (c & 1);
                if (row < n_rows && t < T) y[(size_t)t * yst + row] = acc[m][n][c];
            }
}

// grid (ceil(n_rows / 128), ceil(T / GB_T)) (_ids: ceil(T / GB_TI)), block 256 (_ids: 128).
// NVFP4: chunk j is half j & 1 of block j >> 1 (36 bytes, 4-aligned; see dot_nvfp4): sub-blocks
// 2h, 2h + 1 with their UE4M3 scales; doubled e2m1 is exact in f16.
__device__ __forceinline__ void qdeq32_nvfp4(const uint8_t* row, int j, uint32_t* q, float* sc, float* mn) {
    const unsigned* b = (const unsigned*)(row + (j >> 1) * 36);
    const unsigned s = b[0] >> (16 * (j & 1));
    sc[0] = ue4m3_half(s & 255);
    sc[1] = ue4m3_half((s >> 8) & 255);
    mn[0] = mn[1] = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const unsigned* w = b + 1 + 2 * (2 * (j & 1) + h);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const unsigned u = w[i >> 1] >> (16 * (i & 1));  // bytes 2i, 2i + 1 of the sub-block
            q[8 * h + i] = h2u(e2m1x2(u & 15), e2m1x2((u >> 8) & 15));
            q[8 * h + 4 + i] = h2u(e2m1x2((u >> 4) & 15), e2m1x2((u >> 12) & 15));
        }
    }
}
// PIPE_x: the _ids kernel streams the weights by cp.async (gemm_tile's wraw).
#define PIPE_q4_k 1
#define PIPE_q6_k 0
#define PIPE_q5_k 0
#define PIPE_q8_0 0
#define PIPE_q4_0 0
#define GEMM_QUANT(name, per32)                                                                          \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name(const uint8_t* w, unsigned long long row_bytes, int k,  \
                                           const float* x, float* y, int n_rows, int T) {          \
        __shared__ __align__(16) __half wq[GB_R][GB_KS], xh[GB_T][GB_KS], xl[GB_T][GB_KS];                   \
        __shared__ float wsc[GB_R][2], wmn[GB_R][2], xs[GB_T][2];                                  \
        const int r0 = blockIdx.x * GB_R, t0 = blockIdx.y * GB_T;                                  \
        float acc[2][GB_T / 16][4] = {};                                                                \
        gemm_tile<qdeq32_##name, per32, GB_T, 2>(w, row_bytes, k, x, k, n_rows, r0, t0, 0, min(GB_T, T - t0), acc, wq, wsc, wmn, xh, xl, xs); \
        gemm_store<GB_T, 2>(y, n_rows, n_rows, r0, t0, T, acc);                                                     \
    }                                                                                              \
    /* Per-head weights (MLA absorption), as mm_heads: grid z = head h. */                        \
    extern "C" __global__ void __launch_bounds__(256) gemm_heads_##name(const uint8_t* w, unsigned long long row_bytes, \
                                           unsigned long long w_hs, int k, const float* x, int x_ts, int x_hs, \
                                           float* y, int y_ts, int y_hs, int n_rows, int T) {      \
        __shared__ __align__(16) __half wq[GB_R][GB_KS], xh[GB_T][GB_KS], xl[GB_T][GB_KS];                   \
        __shared__ float wsc[GB_R][2], wmn[GB_R][2], xs[GB_T][2];                                  \
        const int r0 = blockIdx.x * GB_R, t0 = blockIdx.y * GB_T, h = blockIdx.z;                   \
        float acc[2][GB_T / 16][4] = {};                                                                \
        gemm_tile<qdeq32_##name, per32, GB_T, 2>(w + h * w_hs, row_bytes, k, x + (size_t)h * x_hs, x_ts, n_rows, r0, t0, 0, min(GB_T, T - t0), acc, wq, wsc, wmn, xh, xl, xs); \
        gemm_store<GB_T, 2>(y + (size_t)h * y_hs, y_ts, n_rows, r0, t0, T, acc);                                \
    }                                                                                              \
    /* Gathered rows grouped by expert: each run of equal wp in the tile is one pass. */           \
    extern "C" __global__ void __launch_bounds__(128) gemm_##name##_ids(const unsigned long long* wp, unsigned long long off, \
                                                 unsigned long long row_bytes, int k, const float* x, \
                                                 float* y, int n_rows, int T) {                    \
        __shared__ __align__(16) __half wq[GB_R][GB_KS], xh[GB_TI][GB_KS], xl[GB_TI][GB_KS];                   \
        __shared__ float wsc[GB_R][2], wmn[GB_R][2], xs[GB_TI][2];                                  \
        __shared__ uint4 wraw[PIPE_##name ? GB_R : 1][3];                                          \
        const int r0 = blockIdx.x * GB_R, t0 = blockIdx.y * GB_TI, n = min(GB_TI, T - t0);           \
        float acc[2][GB_TI / 8][4] = {};                                                                 \
        for (int s = 0; s < n;) {                                                                  \
            int e = s + 1;                                                                         \
            while (e < n && wp[t0 + e] == wp[t0 + s]) e++;                                         \
            gemm_tile<qdeq32_##name, per32, GB_TI, 1>((const uint8_t*)(wp[t0 + s] + off), row_bytes, k, x, k, n_rows, r0, t0, s, e, acc, wq, wsc, wmn, xh, xl, xs, PIPE_##name ? wraw : nullptr); \
            s = e;                                                                                 \
        }                                                                                          \
        gemm_store<GB_TI, 1>(y, n_rows, n_rows, r0, t0, T, acc);                                                     \
    }
GEMM_QUANT(q4_k, true)
GEMM_QUANT(q6_k, false)
GEMM_QUANT(q5_k, true)
GEMM_QUANT(q8_0, true)
GEMM_QUANT(q4_0, true)
// Bolt's Mamba projections (nemotron_gpu.rs): as gemm_X with x in f16 alone (no lo half: half the
// mmas; 668 -> 770 tok/s prefill, gate mean 0.1220 -> 0.1246 vs floor 0.1494).
extern "C" __global__ void __launch_bounds__(256) gemm_nvfp4(const uint8_t* w, unsigned long long row_bytes, int k,
                                                             const float* x, float* y, int n_rows, int T) {
    __shared__ __align__(16) __half wq[GB_R][GB_KS], xh[GB_T][GB_KS], xl[GB_T][GB_KS];
    __shared__ float wsc[GB_R][2], wmn[GB_R][2], xs[GB_T][2];
    const int r0 = blockIdx.x * GB_R, t0 = blockIdx.y * GB_T;
    float acc[2][GB_T / 16][4] = {};
    gemm_tile<qdeq32_nvfp4, false, GB_T, 2, false>(w, row_bytes, k, x, k, n_rows, r0, t0, 0, min(GB_T, T - t0), acc, wq, wsc, wmn, xh, xl, xs);
    gemm_store<GB_T, 2>(y, n_rows, n_rows, r0, t0, T, acc);
}

// Bolt's Q8_0 linears (nemotron_gpu.rs): as gemm_q8_0 with x in f16 alone, like gemm_nvfp4 above.
extern "C" __global__ void __launch_bounds__(256) gemm_q8_0_h(const uint8_t* w, unsigned long long row_bytes, int k,
                                                              const float* x, float* y, int n_rows, int T) {
    __shared__ __align__(16) __half wq[GB_R][GB_KS], xh[GB_T][GB_KS], xl[GB_T][GB_KS];
    __shared__ float wsc[GB_R][2], wmn[GB_R][2], xs[GB_T][2];
    const int r0 = blockIdx.x * GB_R, t0 = blockIdx.y * GB_T;
    float acc[2][GB_T / 16][4] = {};
    gemm_tile<qdeq32_q8_0, true, GB_T, 2, false>(w, row_bytes, k, x, k, n_rows, r0, t0, 0, min(GB_T, T - t0), acc, wq, wsc, wmn, xh, xl, xs);
    gemm_store<GB_T, 2>(y, n_rows, n_rows, r0, t0, T, acc);
}

// Prism Hadamard fold (src/hadamard.rs): y[t][f] = (H . (D . x'))[f] per block of bs features, H
// normalized Sylvester, D = signs, x' = x (or, with hd > 0, ssm_out's tiled DeltaNet heads
// [hd, nk, rep] read in grouped order [hd, rep, nk]). grid (k / bs, T), block bs (<= 1024).
// In place (y == x) only without the permutation.
extern "C" __global__ void hadamard_fwd(const float* x, float* y, int k, const float* signs, int hd, int nk, int rep) {
    __shared__ float s[1024];
    const int bs = blockDim.x, i = threadIdx.x, f = blockIdx.x * bs + i;
    const size_t t = (size_t)blockIdx.y * k;
    int src = f;
    if (hd > 0) {
        const int d = f % hd, r = (f / hd) % rep, n = f / (hd * rep);
        src = d + hd * (n + nk * r);
    }
    s[i] = x[t + src] * signs[f];
    for (int h = 1; h < bs; h *= 2) {
        __syncthreads();
        float a = 0.0f, c = 0.0f;
        const bool lo = !(i & h);
        if (lo) { a = s[i]; c = s[i + h]; }
        __syncthreads();
        if (lo) { s[i] = a + c; s[i + h] = a - c; }
    }
    __syncthreads();
    y[t + f] = s[i] * rsqrtf((float)bs);
}

// hadamard_fwd for bs 1024 (Bonsai's): 128 threads of 8, the same stages in the same order with
// no block barrier inside a stage. Thread i holds 8i..8i+7 for h 1..4 (registers) and h 8..128
// (lane shuffles), then, after one shared transpose, c, c+256, c+512, c+768 (c = i, i + 128) for
// h 256, 512. grid (k / 1024, T), block 128.
// LD(f, v) fills v[0..8) with elements f..f+7 of the block's row (before the signs); ST(f, v)
// takes output element f (all lanes together: a warp's 32 lanes hold 32 consecutive f).
template <class LD, class ST>
__device__ __forceinline__ void hadamard1024_impl(LD ld, ST st, const float* signs) {
    __shared__ float s[1024];
    const int i = threadIdx.x, lane = i & 31, b0 = blockIdx.x * 1024;
    float v[8];
    ld(b0 + 8 * i, v);
#pragma unroll
    for (int e = 0; e < 8; e++) v[e] *= signs[b0 + 8 * i + e];
#pragma unroll
    for (int h = 1; h < 8; h *= 2)
#pragma unroll
        for (int e = 0; e < 8; e++)
            if (!(e & h)) { const float a = v[e], c = v[e + h]; v[e] = a + c; v[e + h] = a - c; }
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const bool lo = !(lane & d);
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const float o = __shfl_xor_sync(0xffffffffu, v[e], d);
            v[e] = lo ? v[e] + o : o - v[e];
        }
    }
#pragma unroll
    for (int e = 0; e < 8; e++) s[8 * i + e] = v[e];
    __syncthreads();
#pragma unroll
    for (int c2 = 0; c2 < 2; c2++) {
        const int c = i + 128 * c2;
        float w[4];
#pragma unroll
        for (int m = 0; m < 4; m++) w[m] = s[c + 256 * m];
#pragma unroll
        for (int h = 1; h < 4; h *= 2)
#pragma unroll
            for (int m = 0; m < 4; m++)
                if (!(m & h)) { const float a = w[m], cc = w[m + h]; w[m] = a + cc; w[m + h] = a - cc; }
#pragma unroll
        for (int m = 0; m < 4; m++) st(b0 + c + 256 * m, w[m] * rsqrtf(1024.0f));
    }
}
extern "C" __global__ void __launch_bounds__(128) hadamard_fwd1024(const float* x, float* y, int k, const float* signs, int hd, int nk, int rep) {
    const float* xt = x + (size_t)blockIdx.y * k;
    float* yt = y + (size_t)blockIdx.y * k;
    hadamard1024_impl([&](int f0, float* v) {
        if (hd == 0) {
            const float4 a = *(const float4*)(xt + f0), b = *(const float4*)(xt + f0 + 4);
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
            return;
        }
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int f = f0 + e, d = f % hd, r = (f / hd) % rep, n = f / (hd * rep);
            v[e] = xt[d + hd * (n + nk * r)];
        }
    }, [&](int f, float o) { yt[f] = o; }, signs);
}
// swiglu (same expression) feeding hadamard_fwd1024 (hd 0) in one pass: y[t] = H D silu(g) u for
// rows t of [gate | up] (2 * ff wide). grid (ff / 1024, T), block 128.
__device__ __forceinline__ void swiglu8(const float* row, int ff, int f0, float* v) {
    const float4 g4[2] = {*(const float4*)(row + f0), *(const float4*)(row + f0 + 4)};
    const float4 u4[2] = {*(const float4*)(row + ff + f0), *(const float4*)(row + ff + f0 + 4)};
    const float* g = (const float*)g4;
    const float* u = (const float*)u4;
#pragma unroll
    for (int e = 0; e < 8; e++) v[e] = g[e] / (1.0f + expf(-g[e])) * u[e];
}
extern "C" __global__ void __launch_bounds__(128) swiglu_hadamard1024(const float* gu, float* y, int ff, const float* signs) {
    const float* row = gu + (size_t)blockIdx.y * 2 * ff;
    float* yt = y + (size_t)blockIdx.y * ff;
    hadamard1024_impl([&](int f0, float* v) { swiglu8(row, ff, f0, v); }, [&](int f, float o) { yt[f] = o; }, signs);
}
// swiglu_hadamard1024 straight into the one-level int8 GEMM input (gemm8_*_l1 without MIN, T rows):
// quant_x8 qb 1's qh bytes and scales, same expressions (amax is a max: any order). Not its ql
// words nor x sums, which that GEMM never reads.
extern "C" __global__ void __launch_bounds__(128) swiglu_hadamard1024_q8(const float* gu, uint32_t* x8, int ff, const float* signs, int T) {
    const int t = blockIdx.y, lane = threadIdx.x & 31;
    const float* row = gu + (size_t)t * 2 * ff;
    hadamard1024_impl([&](int f0, float* v) { swiglu8(row, ff, f0, v); }, [&](int f, float x) {
        float am = fabsf(x);
#pragma unroll
        for (int o = 1; o < 32; o *= 2) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float d = am / 127.0f, id = am > 0.0f ? 127.0f / am : 0.0f;
        const int j = f >> 5;
        ((uint8_t*)(x8 + ((size_t)t * ff / 32 + j) * 16))[lane] = (uint8_t)((int)rintf(x * id) & 0xFF);
        if (lane == 0) ((float*)(x8 + (size_t)T * ff / 2))[(size_t)j * T + t] = d * (1.0f / 254.0f);
    }, signs);
}

// ---- int8 prefill GEMM (MXFP4, Q2_0: weights exact in int8), MMQ-style but with two-level x:
// per token per 32, x = (254 qh + ql) * d / 254 with d = amax / 127 (qh = rint(x / d), ql the
// residual in units of d / 254), ~16 bits against the block's amax (one level was 13x the f32
// error of f16 hi+lo on gpt-oss). Per 16 rows x 8 tokens x 32: p = W.qh (mma.m16n8k32 s8),
// p *= 254, p += W.ql, acc += p * (weight scale * d / 254). Same block / warp layout as gemm_tile.
// sm_75: m8n8k16 s8 (rows g of a0 / b, c0 c1) per 8-row half; integer, so bit-identical.
__device__ __forceinline__ void mma8816s8(int& c0, int& c1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}
// The k32 mma's halves: a0, a1 / b0 are its k 0-15 fragments, a2, a3 / b1 its k 16-31 ones.
__device__ __forceinline__ void mma16816s8(int* c, uint32_t a0, uint32_t a1, uint32_t b) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
#else
    mma8816s8(c[0], c[1], a0, b);
    mma8816s8(c[2], c[3], a1, b);
#endif
}
__device__ __forceinline__ void mma16832s8(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    mma16816s8(c, a[0], a[1], b0);
    mma16816s8(c, a[2], a[3], b1);
#endif
}
// 4 e2m1 nibbles (one per byte, 0..15) -> 4 doubled-e2m1 int8.
__device__ __forceinline__ uint32_t e2m1x2_s8x4(uint32_t b) {
    const uint32_t s = b & 0x07070707u;
    const uint32_t sel = (s & 0xF) | ((s >> 4) & 0xF0) | ((s >> 8) & 0xF00) | ((s >> 12) & 0xF000);
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);  // 0 1 2 3 4 6 8 12
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);  // 0 -1 -2 -3 -4 -6 -8 -12
    const uint32_t m = ((b >> 3) & 0x01010101u) * 0xFF;
    return (pos & ~m) | (neg & m);
}
// The int8 GEMM's weights, loaded a step ahead (gemm_tile_i8): q8blk_X gives sub-block j's
// block, ld_blk20 loads the 5 aligned words over its first 17-18 bytes, q8dec_X decodes the
// block's bytes (w[i] = bytes 4i..4i+3) into 32 int8 (8 words, element 4c + i in byte i of word c)
// and the scale. Every word read holds a byte of the block, so none leaves the allocation.
__device__ __forceinline__ void ld_blk20(const uint8_t* p, uint32_t* raw, int* sh) {
    const uint32_t* a = (const uint32_t*)((size_t)p & ~(size_t)3);
#pragma unroll
    for (int i = 0; i < 5; i++) raw[i] = a[i];
    *sh = 8 * ((size_t)p & 3);
}
__device__ __forceinline__ const uint8_t* q8blk_mxfp4(const uint8_t* row, int j) { return row + j * 17; }
__device__ __forceinline__ void q8dec_mxfp4(const uint32_t* w, int, uint32_t* q, float* sc, float*) {
    const unsigned e = w[0] & 0xFF;
    *sc = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const uint32_t v = __funnelshift_r(w[c], w[c + 1], 8);
        q[c] = e2m1x2_s8x4(v & 0x0F0F0F0Fu);
        q[c + 4] = e2m1x2_s8x4((v >> 4) & 0x0F0F0F0Fu);
    }
}
// Q2_0: 64 ternary codes per 18-byte block (f16 d, 2 bits each, low bits first, code - 1);
// sub-block j is half j & 1 of block j >> 1, and its byte c holds elements 4c..4c+3.
__device__ __forceinline__ const uint8_t* q8blk_q2_0(const uint8_t* row, int j) { return row + (j >> 1) * 18; }
__device__ __forceinline__ void q8dec_q2_0(const uint32_t* w, int j, uint32_t* q, float* sc, float*) {
    *sc = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xFFFF)));
    const unsigned long long qs = (j & 1) ? (w[2] >> 16) | ((unsigned long long)w[3] << 16) | ((unsigned long long)w[4] << 48)
                                          : (w[0] >> 16) | ((unsigned long long)w[1] << 16) | ((unsigned long long)w[2] << 48);
#pragma unroll
    for (int c = 0; c < 8; c++) {
        const uint32_t x = (uint32_t)(qs >> (8 * c)) & 0xFF;
        q[c] = __vsub4((x & 3) | ((x << 6) & 0x300) | ((x << 12) & 0x30000) | ((x << 18) & 0x3000000), 0x01010101u);
    }
}
// Raw word i of sub-block j's load, from its aligned BLK: the first RW words by default.
__device__ __forceinline__ int woff_lin(int, int i) { return i; }
// IQ2_XXS: 66-byte blocks (f16 d, then per sub-block of 32 four grid-index bytes and a word of
// 4 x 7 sign bits + a 4-bit scale); rows may be only 2-byte aligned. Raw words: the block's
// first (d), then the 3 aligned words over sub-block j's 8 bytes, block words 2s..2s+2 once
// shifted. Every one holds a byte of the block.
__device__ __forceinline__ const uint8_t* q8blk_iq2_xxs(const uint8_t* row, int j) { return row + (j >> 3) * 66; }
__device__ __forceinline__ int woff_iq2_xxs(int j, int i) { return i == 0 ? 0 : 2 * (j & 7) + i - 1; }
__device__ __forceinline__ void q8dec_iq2_xxs(const uint32_t* w, int, uint32_t* q, float* sc, float*) {
    const uint32_t a0 = __funnelshift_r(w[1], w[2], 16), a1 = __funnelshift_r(w[2], w[3], 16);
    *sc = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xFFFF))) * (0.5f + (float)(a1 >> 28)) * 0.25f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const unsigned long long gr = IQ2XXS_GRID[(a0 >> (8 * i)) & 255];
        const unsigned s7 = (a1 >> (7 * i)) & 127, sg = (s7 | ((__popc(s7) & 1) << 7)) * 0x01010101u;
        const unsigned m0 = __vcmpne4(sg & 0x08040201u, 0), m1 = __vcmpne4(sg & 0x80402010u, 0);
        q[2 * i] = __vsub4((unsigned)gr ^ m0, m0);
        q[2 * i + 1] = __vsub4((unsigned)(gr >> 32) ^ m1, m1);
    }
}
// IQ4_NL (18-byte blocks of 32, 2-byte aligned rows): d, then byte b = element b (low nibble) and
// b + 16 (high) through kvalues_iq4nl. Raw words 0-4 (woff_lin) span the block.
__device__ __forceinline__ const uint8_t* q8blk_iq4_nl(const uint8_t* row, int j) { return row + j * 18; }
__device__ __forceinline__ void q8dec_iq4_nl(const uint32_t* w, int, uint32_t* q, float* sc, float*) {
    *sc = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xFFFF)));
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const int2 v = nib_lut(__funnelshift_r(w[c], w[c + 1], 16), 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
        q[c] = (uint32_t)v.x;
        q[c + 4] = (uint32_t)v.y;
    }
}
// Q5_0 (22-byte blocks of 32): d, qh (bit b: element b's 5th bit), nibbles as IQ4_NL; q - 16.
// Raw words 0-5 (woff_lin).
__device__ __forceinline__ const uint8_t* q8blk_q5_0(const uint8_t* row, int j) { return row + j * 22; }
__device__ __forceinline__ void q8dec_q5_0(const uint32_t* w, int, uint32_t* q, float* sc, float*) {
    *sc = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xFFFF)));
    const uint32_t qh = __funnelshift_r(w[0], w[1], 16);
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const uint32_t v = __funnelshift_r(w[1 + c], w[2 + c], 16);
        const uint32_t b0 = (((qh >> (4 * c)) & 15) * 0x00204081u & 0x01010101u) << 4, b1 = (((qh >> (16 + 4 * c)) & 15) * 0x00204081u & 0x01010101u) << 4;
        q[c] = __vsub4((v & 0x0F0F0F0Fu) | b0, 0x10101010u);
        q[c + 4] = __vsub4(((v >> 4) & 0x0F0F0F0Fu) | b1, 0x10101010u);
    }
}
// Q8_0 (34-byte blocks of 32, 2-byte aligned rows): f16 d, then byte b = element b. Raw words
// 0-8 (woff_lin) span the block.
__device__ __forceinline__ const uint8_t* q8blk_q8_0(const uint8_t* row, int j) { return row + j * 34; }
__device__ __forceinline__ void q8dec_q8_0(const uint32_t* w, int, uint32_t* q, float* sc, float*) {
    *sc = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xFFFF)));
#pragma unroll
    for (int c = 0; c < 8; c++) q[c] = __funnelshift_r(w[c], w[c + 1], 16);
}
// IQ2_S (82-byte blocks of 256, 2-byte aligned rows; S16: a scale per 16, the second in *mn):
// sub-block s = j & 7 needs d (byte 0), qs 2+4s..5+4s, signs 34+4s..37+4s, qh 66+s, scales 74+s.
// Raw words (pairs so the funnel shift has the next word): 0 | s, s+1 | 8+s, 9+s | qh word, +1 |
// scales word, +1 (the +1 capped at word 20, the block's last: only needed when the byte is a
// word's byte 2 or 3, never there).
__device__ __forceinline__ const uint8_t* q8blk_iq2_s(const uint8_t* row, int j) { return row + (j >> 3) * 82; }
__device__ __forceinline__ int woff_iq2_s(int j, int i) {
    const int s = j & 7, qw = (66 + s) >> 2, sw = (74 + s) >> 2;
    const int o[9] = {0, s, s + 1, 8 + s, 9 + s, qw, min(qw + 1, 20), sw, min(sw + 1, 20)};
    return o[i];
}
__device__ __forceinline__ void q8dec_iq2_s(const uint32_t* w, int j, uint32_t* q, float* sc, float* sc_hi) {
    const int s = j & 7;
    const uint32_t qs = __funnelshift_r(w[1], w[2], 16), sg = __funnelshift_r(w[3], w[4], 16);
    const uint32_t qh = (w[5] >> (8 * ((66 + s) & 3))) & 255, scb = (w[7] >> (8 * ((74 + s) & 3))) & 255;
    const float d = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xFFFF))) * 0.25f;
    *sc = d * (0.5f + (float)(scb & 15));
    *sc_hi = d * (0.5f + (float)(scb >> 4));
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int2 v = grid_signed(IQ2S_GRID[((qs >> (8 * i)) & 255) | ((qh << (8 - 2 * i)) & 0x300)], (sg >> (8 * i)) & 255);
        q[2 * i] = (uint32_t)v.x;
        q[2 * i + 1] = (uint32_t)v.y;
    }
}
// IQ3_S (110-byte blocks, 2-byte aligned rows): sub-block s = j & 7 needs d (byte 0), qs 2+8s..9+8s,
// qh 66+s, signs 74+4s..77+4s, scale byte 106+s/2. Raw words: 0 | 2s, 2s+1, 2s+2 | 18+s, 19+s |
// qh word, +1 | scale word, +1 (capped at 27, the block's last: only bytes 108-109 read there).
__device__ __forceinline__ const uint8_t* q8blk_iq3_s(const uint8_t* row, int j) { return row + (j >> 3) * 110; }
__device__ __forceinline__ int woff_iq3_s(int j, int i) {
    const int s = j & 7, qw = (66 + s) >> 2, sw = (106 + (s >> 1)) >> 2;
    const int o[10] = {0, 2 * s, 2 * s + 1, 2 * s + 2, 18 + s, 19 + s, qw, qw + 1, sw, min(sw + 1, 27)};
    return o[i];
}
__device__ __forceinline__ void q8dec_iq3_s(const uint32_t* w, int j, uint32_t* q, float* sc, float*) {
    const int s = j & 7;
    const uint32_t qb[2] = {__funnelshift_r(w[1], w[2], 16), __funnelshift_r(w[2], w[3], 16)}, sg = __funnelshift_r(w[4], w[5], 16);
    const uint32_t qh = (w[6] >> (8 * ((66 + s) & 3))) & 255, scb = (w[8] >> (8 * ((106 + (s >> 1)) & 3))) & 255;
    *sc = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xFFFF))) * (float)(1 + 2 * ((scb >> (4 * (s & 1))) & 15));
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint32_t b = qb[l >> 1] >> (16 * (l & 1));
        const unsigned long long g = IQ3S_GRID[(b & 255) | ((qh << (8 - 2 * l)) & 256)] |
                                     (unsigned long long)IQ3S_GRID[((b >> 8) & 255) | ((qh << (7 - 2 * l)) & 256)] << 32;
        const int2 v = grid_signed(g, (sg >> (8 * l)) & 255);
        q[2 * l] = (uint32_t)v.x;
        q[2 * l + 1] = (uint32_t)v.y;
    }
}
// Q4_K (MIN): 144-byte superblocks of 8 sub-blocks; words 0-3 = f16 d, dmin + the 12 scale
// bytes, words 4-11 = the 32 qs bytes of sub-block j's pair (low nibbles = even sub-block).
// w = d * sc * q - dmin * m: q 0..15 as int8, *sc = d * sc, *mn = dmin * m.
__device__ __forceinline__ const uint8_t* q8blk_q4_k(const uint8_t* row, int j) { return row + (j >> 3) * 144; }
__device__ __forceinline__ int woff_q4_k(int j, int i) { return i < 4 ? i : 4 * ((j >> 1) & 3) * 2 + i; }
__device__ __forceinline__ void q8dec_q4_k(const uint32_t* w, int j, uint32_t* q, float* sc, float* mn) {
    const int s = j & 7;
    auto by = [&](int i) { return (int)((w[1 + (i >> 2)] >> (8 * (i & 3))) & 0xFF); };
    const int s6 = s < 4 ? by(s) & 63 : (by(s + 4) & 0xF) | ((by(s - 4) >> 6) << 4);
    const int m6 = s < 4 ? by(s + 4) & 63 : (by(s + 4) >> 4) | ((by(s) >> 6) << 4);
    *sc = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xFFFF))) * s6;
    *mn = __half2float(__ushort_as_half((unsigned short)(w[0] >> 16))) * m6;
#pragma unroll
    for (int c = 0; c < 8; c++) q[c] = (w[4 + c] >> (4 * (s & 1))) & 0x0F0F0F0Fu;
}
// Q6_K (210-byte blocks, 2-byte aligned; S16: a scale per 16, the second in *sc_hi): sub-block
// s = j & 7 (half h = s / 4, quarter c = s % 4) is ql 64h+32(c&1).. (nibble c / 2), qh 128+32h..
// (bits 2c), int8 scales 192+8h+2c and +1, f16 d at 208. Raw words (each with the next, for the
// funnel shift): ql 0-8, qh 9-17, scales 18-19, d 20-21 (capped at word 52, the block's last).
__device__ __forceinline__ const uint8_t* q8blk_q6_k(const uint8_t* row, int j) { return row + (j >> 3) * 210; }
__device__ __forceinline__ int woff_q6_k(int j, int i) {
    const int s = j & 7, h = s >> 2, c = s & 3, qlw = 16 * h + 8 * (c & 1), sw = 48 + 2 * h + (c >> 1);
    return i < 9 ? qlw + i : i < 18 ? 32 + 8 * h + i - 9 : i < 20 ? sw + i - 18 : 52;
}
__device__ __forceinline__ void q8dec_q6_k(const uint32_t* w, int j, uint32_t* q, float* sc, float* sc_hi) {
    const int c = j & 3;
    const float d = __half2float(__ushort_as_half((unsigned short)(w[20] & 0xFFFF)));
    const uint32_t s2 = w[18] >> (16 * (c & 1));
    *sc = d * (float)(int8_t)(s2 & 0xFF);
    *sc_hi = d * (float)(int8_t)((s2 >> 8) & 0xFF);
#pragma unroll
    for (int u = 0; u < 8; u++)
        q[u] = __vsub4(((w[u] >> (4 * (c >> 1))) & 0x0F0F0F0Fu) | (((w[9 + u] >> (2 * c)) & 0x03030303u) << 4), 0x20202020u);
}
// 4 8x8 b16 matrices from shared; lane i gives the row address of matrix i / 8, row i % 8.
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
// n (16 or 0: zero fill) bytes global -> shared, async (cp.async; land at cp_wait).
// sm_75 has no cp.async: plain loads, landed at once (the callers' __syncthreads still order them).
__device__ __forceinline__ void cp16(void* s, const void* g, int n) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"((unsigned)__cvta_generic_to_shared(s)), "l"(g), "r"(n));
#else
    *(uint4*)s = n ? *(const uint4*)g : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void cp4(void* s, const void* g, int n) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"((unsigned)__cvta_generic_to_shared(s)), "l"(g), "r"(n));
#else
    *(uint32_t*)s = n ? *(const uint32_t*)g : 0u;
#endif
}
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
#else
__device__ __forceinline__ void cp_wait() {}
__device__ __forceinline__ void cp_commit() {}
__device__ __forceinline__ void cp_wait1() {}
#endif
// gemm_f32 for few output tiles (Bonsai's 96-row ssm_alpha + beta: 64 x 64 tiles leave 8 blocks
// waiting on loads): 32 rows x 16 tokens per block, 4 x 2 outputs per thread, k steps of 64 in a
// 3-stage cp.async pipeline. Same k-ascending FMA chain per output: bit-identical to gemm_f32.
// Requires k % 64 == 0. grid (ceil(n_rows / 32), ceil(T / 16)), block 64.
extern "C" __global__ void __launch_bounds__(64) gemm_f32_s(const uint8_t* w, unsigned long long row_bytes, int k,
                                                           const float* x, float* y, int n_rows, int T) {
    constexpr int KS = 64, ST = 3;
    __shared__ float ws[ST][KS][36], xs[ST][KS][20];
    const int r0 = blockIdx.x * 32, t0 = blockIdx.y * 16, tid = threadIdx.x;
    const int tr = (tid & 7) * 4, tt = (tid >> 3) * 2, nk = k / KS;
    auto issue = [&](int s) {
        if (s < nk) {
            const int k0 = s * KS, b = s % ST;
            for (int e = tid; e < 32 * KS; e += 64) {
                const int rr = e / KS, kk = e % KS, r = min(r0 + rr, n_rows - 1);
                cp4(&ws[b][kk][rr], (const float*)(w + (size_t)r * row_bytes) + k0 + kk, r0 + rr < n_rows ? 4 : 0);
            }
            for (int e = tid; e < 16 * KS; e += 64) {
                const int rr = e / KS, kk = e % KS, t = min(t0 + rr, T - 1);
                cp4(&xs[b][kk][rr], x + (size_t)t * k + k0 + kk, t0 + rr < T ? 4 : 0);
            }
        }
        cp_commit();
    };
    float acc[4][2] = {};
    for (int s = 0; s < ST - 1; s++) issue(s);
    for (int s = 0; s < nk; s++) {
        cp_wait1();
        __syncthreads();  // stage s landed for all; stage s - 1 consumed by all
        issue(s + ST - 1);
        const int b = s % ST;
#pragma unroll 8
        for (int kk = 0; kk < KS; kk++) {
            const float4 a = *(const float4*)&ws[b][kk][tr];
            const float2 x2 = *(const float2*)&xs[b][kk][tt];
            const float av[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
            for (int i = 0; i < 4; i++) { acc[i][0] += av[i] * x2.x; acc[i][1] += av[i] * x2.y; }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 2; j++)
            if (r0 + tr + i < n_rows && t0 + tt + j < T) y[(size_t)(t0 + tt + j) * n_rows + r0 + tr + i] = acc[i][j];
}

// The int8 GEMM's shared memory (dynamic, gemm8_smem bytes): two buffers each of decoded weights
// wq[GB_R][KS], x qh / ql xq, xr[NT][KS], raw weight words wraw[GB_R][5], scales wsc[GB_R], xd[NT].
// KS = 8 KB + 4 words: KB sub-blocks of 8 + 4 pad keeps the ldmatrix rows conflict free.
#define G8_KSB(KB) (8 * (KB) + 4)
#define G8_SMEM(NT, KB) (2 * 4 * ((GB_R + 2 * (NT)) * G8_KSB(KB) + 5 * GB_R + GB_R + (NT)))
// L1: xr holds only the x scales [2][KB][NT] and there is no xd, so two blocks fit an SM.
#define G8_SMEM_L1(NT, KB) (2 * 4 * ((GB_R + (NT)) * G8_KSB(KB) + (KB) * (NT) + 5 * GB_R + GB_R))
// L1 + MIN: x scales and sums [2][KB][NT] each, RW raw words, a scale and a min per sub-block.
#define G8_SMEM_M(NT, KB, RW) (2 * 4 * ((GB_R + 2 * (NT)) * G8_KSB(KB) + (KB) * (NT) + (RW) * GB_R + 2 * (KB) * GB_R + (NT)))
#define G8_SMEM_L1M(NT, KB, RW) (2 * 4 * ((GB_R + (NT)) * G8_KSB(KB) + 2 * (KB) * (NT) + (RW) * GB_R + 2 * (KB) * GB_R))
// A step covers KB sub-blocks of 32 (one weight block of BLK when KB = 2: both halves share the
// window and scale, and the x scale is per 32 KB, quant_x8's qb). Step j + 1's weights (cp.async
// raw words, decoded a step later) and x (cp.async) fill one buffer while step j's mmas read the
// other, so a step costs one barrier; the int sums of a step's KB sub-blocks share one epilogue.
// L1: x's qh only (one level, as llama.cpp's q8_1 MMQ): half the x loads and mmas.
// MIN (L1 only): a scale and a min per sub-block; the min term is - min * (x's sum per 32,
// quant_x8's qb 1 sums). RW raw words per row and step, word i at WOFF(sub-block, i).
template <const uint8_t* (*BLK)(const uint8_t*, int), void (*DEC)(const uint32_t*, int, uint32_t*, float*, float*), int NT, int WN, int KB, bool L1 = false,
          bool MIN = false, int RW = 5, int (*WOFF)(int, int) = woff_lin, bool S16 = false, bool FC = true>
__device__ __forceinline__ void gemm_tile_i8(const uint8_t* w, unsigned long long row_bytes, int k, const uint32_t* xq8, const float* xd8,
                                             int n_rows, int T, int r0, int t0, int ts, int te, float (*acc)[(NT / 8 / WN)][4], uint8_t* sm) {
    constexpr int KS = G8_KSB(KB);
    uint32_t (*wq)[KS] = (uint32_t (*)[KS])sm;
    uint32_t (*xq)[KS] = wq + 2 * GB_R;
    uint32_t (*xr)[KS] = xq + 2 * NT;
    // MIN: x's sums per 32 [2][KB][NT] after the x scales (L1) or the ql (two levels).
    float* xsum = (float*)xr + (L1 ? 2 * KB * NT : 2 * NT * KS);
    uint32_t (*wraw)[RW] = (uint32_t (*)[RW])(xsum + (MIN ? 2 * KB * NT : 0));
    float* wsc = (float*)(wraw + 2 * GB_R);
    float* wmn = wsc + 2 * (MIN ? KB : 1) * GB_R;  // MIN: [2][KB][GB_R], as wsc
    float* xd = wmn + (MIN ? 2 * KB * GB_R : S16 ? 2 * GB_R : 0);  // not under L1; S16: wmn = the k 16-31 scales
    const int tid = threadIdx.x, lane = tid & 31, wr = ((tid >> 5) & 3) * 32, tn = (tid >> 7) * (NT / WN);
    const int g = lane >> 2, tq = lane & 3;
        const bool wme = WN == 1 || tid < GB_R, wrole = wme && r0 + (tid & 127) < n_rows;
    const int nk = k / (32 * KB);
    const uint8_t* wrow = w + (size_t)(r0 + (tid & 127)) * row_bytes;
    // Weights: each thread's row's 5 aligned words over step j's block into its own raw slot.
    auto ldw = [&](int j) {
        if (!wrole) return;
        const uint32_t* a = (const uint32_t*)((size_t)BLK(wrow, KB * j) & ~(size_t)3);
#pragma unroll
        for (int i = 0; i < RW; i++) cp4(&wraw[(j & 1) * GB_R + tid][i], a + WOFF(KB * j, i), 4);
    };
    // x: a token's step is 4 KB contiguous 16-byte chunks (qh, qh, ql, ql per 32), spread
    // over all threads in token order so 4 KB lanes read one token's run (coalesced).
    auto ldx = [&](int j, int b) {
#pragma unroll
        for (int i = 0; i < NT * 4 * KB / (128 * WN); i++) {
            const int q = tid + i * 128 * WN, tok = q / (4 * KB), ci = q % (4 * KB), part = ci & 3;
            if (L1 && part >= 2) continue;
            const bool ok = tok >= ts && tok < te;
            const uint32_t* p = xq8 + ((size_t)(t0 + tok) * (k / 32) + KB * j) * 16 + 4 * ci;
            cp16(&(part < 2 ? xq : xr)[b * NT + tok][8 * (ci >> 2) + 4 * (part & 1)], p, ok ? 16 : 0);
        }
        if constexpr (L1) {  // a scale per 32 (quant_x8 qb 1), in the unused xr: [buffer][KB][NT]
#pragma unroll
            for (int kk = 0; kk < KB; kk++)
                if (tid < NT) cp4((float*)xr + (b * KB + kk) * NT + tid, xd8 + (size_t)(KB * j + kk) * T + t0 + tid, tid >= ts && tid < te ? 4 : 0);
        } else if (tid < NT) cp4(&xd[b * NT + tid], xd8 + (size_t)j * T + t0 + tid, tid >= ts && tid < te ? 4 : 0);
        if constexpr (MIN) {  // the sums follow quant_x8's k / 32 / qb scales (qb 1 under L1, else KB)
#pragma unroll
            for (int kk = 0; kk < KB; kk++)
                if (tid < NT) cp4(xsum + (b * KB + kk) * NT + tid, xd8 + (size_t)(k / (L1 ? 32 : 32 * KB) + KB * j + kk) * T + t0 + tid, tid >= ts && tid < te ? 4 : 0);
        }
    };
    auto stw = [&](int j, int b) {
        if (!wme) return;
        uint32_t q[8 * KB] = {};
        float sc[KB] = {}, mn[KB] = {};
        if (wrole) {
            const int sh = 8 * ((size_t)BLK(wrow, KB * j) & 3);
            uint32_t raw[RW], bw[RW];
#pragma unroll
            for (int i = 0; i < RW; i++) raw[i] = wraw[(j & 1) * GB_R + tid][i];
#pragma unroll
            for (int i = 0; i < RW - 1; i++) bw[i] = __funnelshift_r(raw[i], raw[i + 1], sh);
            bw[RW - 1] = raw[RW - 1] >> sh;
#pragma unroll
            for (int kk = 0; kk < KB; kk++) DEC(bw, KB * j + kk, q + 8 * kk, &sc[MIN ? kk : 0], &mn[kk]);
        }
#pragma unroll
        for (int i = 0; i < 2 * KB; i++) *(uint4*)&wq[b * GB_R + tid][4 * i] = make_uint4(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]);
        if constexpr (MIN) {
#pragma unroll
            for (int kk = 0; kk < KB; kk++) {
                wsc[(b * KB + kk) * GB_R + tid] = sc[kk];
                wmn[(b * KB + kk) * GB_R + tid] = mn[kk];
            }
        } else {
            wsc[b * GB_R + tid] = sc[0];
            if constexpr (S16) wmn[b * GB_R + tid] = mn[0];
        }
    };
    ldw(0);
    ldx(0, 0);
    cp_wait();
    stw(0, 0);
    if (nk > 1) ldw(1);
    cp_wait();
    __syncthreads();
    const int lr = lane & 7, lw = ((lane >> 4) & 1) * 4, l8 = ((lane >> 3) & 1);
    for (int j = 0; j < nk; j++) {
        const int c = j & 1;
        if (j + 1 < nk) {
            ldx(j + 1, c ^ 1);
            stw(j + 1, c ^ 1);
            if (j + 2 < nk) ldw(j + 2);
        }
        // Fragments by ldmatrix (one per 16 x 32 weight tile / per 8 tokens' qh + ql).
        uint32_t a[KB][2][4];
        float sc[2][2];
#pragma unroll
        for (int m = 0; m < 2; m++) {
            const int r = c * GB_R + wr + 16 * m + g;
#pragma unroll
            for (int kk = 0; kk < KB; kk++) ldsm4(a[kk][m], &wq[c * GB_R + wr + 16 * m + lr + l8 * 8][8 * kk + lw]);
            if constexpr (!MIN) { sc[m][0] = wsc[r]; sc[m][1] = wsc[r + 8]; }
        }
#pragma unroll
        for (int n = 0; n < (NT / 8 / WN); n++) {
            // _ids: skip other experts' tokens. Dense: tokens past T are zero x and never stored, and
            // a branch-free loop lets the next mmas overlap this epilogue.
            if (WN == 1 && (tn + 8 * n + 8 <= ts || tn + 8 * n >= te)) continue;
            uint32_t bx[KB][4];
            const int t = c * NT + tn + 8 * n + lr;
            if constexpr (L1 && KB == 1) {
                ldsm4(bx[0], &xq[t][l8 * 4]);  // qh only: matrices 2, 3 repeat 0, 1
            } else if constexpr (L1) {
                static_assert(KB == 2, "L1 loads both sub-blocks' qh in one ldmatrix");
                uint32_t r[4];
                ldsm4(r, &xq[t][8 * (lane >> 4) + l8 * 4]);
                bx[0][0] = r[0]; bx[0][1] = r[1]; bx[1][0] = r[2]; bx[1][1] = r[3];
            } else {
#pragma unroll
                for (int kk = 0; kk < KB; kk++) ldsm4(bx[kk], lane < 16 ? &xq[t][8 * kk + l8 * 4] : &xr[t][8 * kk + l8 * 4]);
            }
            if constexpr (MIN && L1) {
                static_assert(KB == 2, "MIN epilogue: two sub-blocks per step");
                const float* xl = (const float*)xr + c * KB * NT + tn + 8 * n + 2 * tq;
                const float* xs = xsum + c * KB * NT + tn + 8 * n + 2 * tq;
                const float a0 = 254.0f * xl[0], a1 = 254.0f * xl[1], b0 = 254.0f * xl[NT], b1 = 254.0f * xl[NT + 1];
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    const int r = wr + 16 * m + g, w0 = c * KB * GB_R + r, w1 = w0 + GB_R;
                    int p[4] = {0, 0, 0, 0}, q[4] = {0, 0, 0, 0};
                    mma16832s8(p, a[0][m], bx[0][0], bx[0][1]);
                    mma16832s8(q, a[1][m], bx[1][0], bx[1][1]);
#pragma unroll
                    for (int h = 0; h < 2; h++) {  // rows g, g + 8
                        const float s0 = wsc[w0 + 8 * h], s1 = wsc[w1 + 8 * h], m0 = wmn[w0 + 8 * h], m1 = wmn[w1 + 8 * h];
                        if constexpr (!FC) {  // Gemma 4 31B: the older rounding (the chain puts it over its floor)
                            acc[m][n][2 * h] += s0 * a0 * (float)p[2 * h] + s1 * b0 * (float)q[2 * h] - m0 * xs[0] - m1 * xs[NT];
                            acc[m][n][2 * h + 1] += s0 * a1 * (float)p[2 * h + 1] + s1 * b1 * (float)q[2 * h + 1] - m0 * xs[1] - m1 * xs[NT + 1];
                            continue;
                        }
                        // One fma chain per output: ~8 fp ops, not ~9.5 (Qwen3-14B gemm 2.92 -> 2.62 s per 4.8K prefill).
                        float& u = acc[m][n][2 * h];
                        u = fmaf(-m1, xs[NT], fmaf(-m0, xs[0], fmaf(s1 * b0, (float)q[2 * h], fmaf(s0 * a0, (float)p[2 * h], u))));
                        float& v = acc[m][n][2 * h + 1];
                        v = fmaf(-m1, xs[NT + 1], fmaf(-m0, xs[1], fmaf(s1 * b1, (float)q[2 * h + 1], fmaf(s0 * a1, (float)p[2 * h + 1], v))));
                    }
                }
                continue;
            }
            if constexpr (L1 && S16) {  // one level, a scale per 16: the k32 mma as its two k16 halves
                static_assert(KB == 1 && !MIN, "L1 S16: one sub-block per step");
                const float* xl = (const float*)xr + c * NT + tn + 8 * n + 2 * tq;
                const float a0 = 254.0f * xl[0], a1 = 254.0f * xl[1];
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    const int r = c * GB_R + wr + 16 * m + g;
                    int p[4] = {0, 0, 0, 0}, q[4] = {0, 0, 0, 0};
                    mma16816s8(p, a[0][m][0], a[0][m][1], bx[0][0]);
                    mma16816s8(q, a[0][m][2], a[0][m][3], bx[0][1]);
                    const float h0 = wmn[r], h1 = wmn[r + 8];
                    acc[m][n][0] += a0 * (sc[m][0] * (float)p[0] + h0 * (float)q[0]);
                    acc[m][n][1] += a1 * (sc[m][0] * (float)p[1] + h0 * (float)q[1]);
                    acc[m][n][2] += a0 * (sc[m][1] * (float)p[2] + h1 * (float)q[2]);
                    acc[m][n][3] += a1 * (sc[m][1] * (float)p[3] + h1 * (float)q[3]);
                }
                continue;
            } else if constexpr (L1) {
                const float* xl = (const float*)xr + c * KB * NT + tn + 8 * n + 2 * tq;
                const float a0 = 254.0f * xl[0], a1 = 254.0f * xl[1], b0 = 254.0f * xl[NT], b1 = 254.0f * xl[NT + 1];
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    int p[4] = {0, 0, 0, 0}, q[4] = {0, 0, 0, 0};
                    mma16832s8(p, a[0][m], bx[0][0], bx[0][1]);
                    mma16832s8(q, a[1][m], bx[1][0], bx[1][1]);
                    acc[m][n][0] += sc[m][0] * (a0 * (float)p[0] + b0 * (float)q[0]);
                    acc[m][n][1] += sc[m][0] * (a1 * (float)p[1] + b1 * (float)q[1]);
                    acc[m][n][2] += sc[m][1] * (a0 * (float)p[2] + b0 * (float)q[2]);
                    acc[m][n][3] += sc[m][1] * (a1 * (float)p[3] + b1 * (float)q[3]);
                }
                continue;
            }
            const int tc = c * NT + tn + 8 * n + 2 * tq;
            const float d0 = xd[tc], d1 = xd[tc + 1];
            if constexpr (MIN && !L1) {  // per sub-block scale and min: one qh + ql sum per kk
                const float* xs = xsum + c * KB * NT + tn + 8 * n + 2 * tq;
#pragma unroll
                for (int m = 0; m < 2; m++) {
#pragma unroll
                    for (int kk = 0; kk < KB; kk++) {
                        int p[4] = {0, 0, 0, 0};
                        mma16832s8(p, a[kk][m], bx[kk][0], bx[kk][1]);
#pragma unroll
                        for (int q = 0; q < 4; q++) p[q] *= 254;
                        mma16832s8(p, a[kk][m], bx[kk][2], bx[kk][3]);
                        const int w = (c * KB + kk) * GB_R + wr + 16 * m + g;
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const float s = wsc[w + 8 * h], mm = wmn[w + 8 * h];
                            acc[m][n][2 * h] += s * d0 * (float)p[2 * h] - mm * xs[kk * NT];
                            acc[m][n][2 * h + 1] += s * d1 * (float)p[2 * h + 1] - mm * xs[kk * NT + 1];
                        }
                    }
                }
                continue;
            }
            if constexpr (S16 && !L1) {  // a scale per 16: the k32 mma as its two k16 halves
                static_assert(KB == 1 && !MIN, "S16: one sub-block per step");
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    const int r = c * GB_R + wr + 16 * m + g;
                    int p[4] = {0, 0, 0, 0}, q[4] = {0, 0, 0, 0};
                    mma16816s8(p, a[0][m][0], a[0][m][1], bx[0][0]);
                    mma16816s8(q, a[0][m][2], a[0][m][3], bx[0][1]);
#pragma unroll
                    for (int i = 0; i < 4; i++) { p[i] *= 254; q[i] *= 254; }
                    mma16816s8(p, a[0][m][0], a[0][m][1], bx[0][2]);
                    mma16816s8(q, a[0][m][2], a[0][m][3], bx[0][3]);
                    const float h0 = wmn[r], h1 = wmn[r + 8];
                    acc[m][n][0] += d0 * (sc[m][0] * (float)p[0] + h0 * (float)q[0]);
                    acc[m][n][1] += d1 * (sc[m][0] * (float)p[1] + h0 * (float)q[1]);
                    acc[m][n][2] += d0 * (sc[m][1] * (float)p[2] + h1 * (float)q[2]);
                    acc[m][n][3] += d1 * (sc[m][1] * (float)p[3] + h1 * (float)q[3]);
                }
                continue;
            }
#pragma unroll
            for (int m = 0; m < 2; m++) {
                int p[4] = {0, 0, 0, 0};
#pragma unroll
                for (int kk = 0; kk < KB; kk++) mma16832s8(p, a[kk][m], bx[kk][0], bx[kk][1]);
#pragma unroll
                for (int q = 0; q < 4; q++) p[q] *= 254;
#pragma unroll
                for (int kk = 0; kk < KB; kk++) mma16832s8(p, a[kk][m], bx[kk][2], bx[kk][3]);
                acc[m][n][0] += sc[m][0] * d0 * (float)p[0];
                acc[m][n][1] += sc[m][0] * d1 * (float)p[1];
                acc[m][n][2] += sc[m][1] * d0 * (float)p[2];
                acc[m][n][3] += sc[m][1] * d1 * (float)p[3];
            }
        }
        cp_wait();
        __syncthreads();
    }
}
// T rows of k floats -> the int8 GEMM's two-level x (x8): per row per 32, 16 words (8 of qh, 8
// of ql, element 4c + i in byte i of word c), then the scales d / 254 after the T rows, one per
// 32 qb elements (qb = 1 or 2: the GEMM's KB), token-minor ([k / 32 qb][T]). grid (k / 256, T), block 64: 8 lanes per 32, 4 floats each.
extern "C" __global__ void quant_x8(const float* x, uint32_t* x8, int k, int T, int qb) {
    const int t = blockIdx.y, j = blockIdx.x * 8 + (threadIdx.x >> 3), l = threadIdx.x & 7;
    if (32 * j >= k) return;  // whole 8-lane groups (16 for qb 2: k is a multiple of 64)
    const unsigned live = __activemask();  // the shuffles stay within groups, which exit whole
    const float4 v = *(const float4*)&x[(size_t)t * k + 32 * j + 4 * l];
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor_sync(live, am, 1));
    am = fmaxf(am, __shfl_xor_sync(live, am, 2));
    am = fmaxf(am, __shfl_xor_sync(live, am, 4));
    if (qb == 2) am = fmaxf(am, __shfl_xor_sync(live, am, 8));
    const float d = am / 127.0f, id = am > 0.0f ? 127.0f / am : 0.0f;
    const float f[4] = {v.x * id, v.y * id, v.z * id, v.w * id};
    uint32_t hq = 0, lq = 0;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const float h = rintf(f[c]);
        hq |= (uint32_t)((int)h & 0xFF) << 8 * c;
        lq |= (uint32_t)(__float2int_rn((f[c] - h) * 254.0f) & 0xFF) << 8 * c;
    }
    uint32_t* o = x8 + ((size_t)t * k / 32 + j) * 16;
    o[l] = hq;
    o[8 + l] = lq;
    if (l == 0 && j % qb == 0) ((float*)(x8 + (size_t)T * k / 2))[(size_t)(j / qb) * T + t] = d * (1.0f / 254.0f);
    // And x's sums per 32 (gemm_tile_i8 MIN) after the scales: of qh (qb 1: the one-level GEMM)
    // or of qh + ql / 254 (qb 2: two levels), as the GEMM sees x.
    float hs = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const float h = rintf(f[c]);
        hs += h + (qb == 1 ? 0.0f : (float)__float2int_rn((f[c] - h) * 254.0f) * (1.0f / 254.0f));
    }
    hs += __shfl_xor_sync(live, hs, 1);
    hs += __shfl_xor_sync(live, hs, 2);
    hs += __shfl_xor_sync(live, hs, 4);
    if (l == 0) ((float*)(x8 + (size_t)T * k / 2))[(size_t)(k / 32 / qb + j) * T + t] = d * hs;
}
// gemm8_X / gemm8_X_ids: as gemm_X / gemm_X_ids (same grids and blocks; gemm8_X's rows of y are
// yst floats apart), x pre-quantized by
// quant_x8 (qb = KB), G8_SMEM(GB_T or GB_TI, KB) bytes of dynamic shared memory.
#define GEMM_I8(name, KB, L1, sfx) GEMM_I8W(name, KB, L1, sfx, 5, woff_lin)
#define GEMM_I8W(name, KB, L1, sfx, RW, WOFF) GEMM_I8X(name, KB, L1, sfx, RW, WOFF, false)
#define GEMM_I8X(name, KB, L1, sfx, RW, WOFF, S16)                                                         \
    extern "C" __global__ void __launch_bounds__(256) gemm8_##name##sfx(const uint8_t* w, unsigned long long row_bytes, int k, \
                                                                   const uint32_t* x8, float* y, int n_rows, int T, int yst) { \
        extern __shared__ __align__(16) uint8_t g8sm[];                                            \
        const int r0 = blockIdx.x * GB_R, t0 = blockIdx.y * GB_T;                                  \
        float acc[2][GB_T / 16][4] = {};                                                           \
        gemm_tile_i8<q8blk_##name, q8dec_##name, GB_T, 2, KB, L1, false, RW, WOFF, S16>(w, row_bytes, k, x8, (const float*)(x8 + (size_t)T * k / 2), n_rows, T, r0, t0, 0, min(GB_T, T - t0), acc, g8sm); \
        gemm_store<GB_T, 2>(y, yst, n_rows, r0, t0, T, acc);                                       \
    }                                                                                              \
    extern "C" __global__ void __launch_bounds__(128) gemm8_##name##sfx##_ids(const unsigned long long* wp, unsigned long long off, \
                                                                         unsigned long long row_bytes, int k, const uint32_t* x8, \
                                                                         float* y, int n_rows, int T) { \
        extern __shared__ __align__(16) uint8_t g8sm[];                                            \
        const int r0 = blockIdx.x * GB_R, t0 = blockIdx.y * GB_TI, n = min(GB_TI, T - t0);         \
        float acc[2][GB_TI / 8][4] = {};                                                           \
        for (int s = 0; s < n;) {                                                                  \
            int e = s + 1;                                                                         \
            while (e < n && wp[t0 + e] == wp[t0 + s]) e++;                                         \
            gemm_tile_i8<q8blk_##name, q8dec_##name, GB_TI, 1, KB, L1, false, RW, WOFF, S16>((const uint8_t*)(wp[t0 + s] + off), row_bytes, k, x8, (const float*)(x8 + (size_t)T * k / 2), n_rows, T, r0, t0, s, e, acc, g8sm); \
            s = e;                                                                                 \
        }                                                                                          \
        gemm_store<GB_TI, 1>(y, n_rows, n_rows, r0, t0, T, acc);                                   \
    }
GEMM_I8(mxfp4, 1, false, )
GEMM_I8(q2_0, 2, false, )
GEMM_I8(q2_0, 2, true, _l1)  // the dense FFN's (gpu.rs mm_ids `one`)
GEMM_I8W(iq2_xxs, 1, false, , 4, woff_iq2_xxs)  // Bolt (nemotron_gpu.rs): routed + shared experts
// Flash-Next experts (gpu.rs mm_ids at GEMM_MIN+ tokens per expert); smem gpu.rs g8_smem_rw.
GEMM_I8W(iq4_nl, 1, false, , 5, woff_lin)
GEMM_I8W(q5_0, 1, false, , 6, woff_lin)
// The dense Q8_0 projections (Qwen4 attention / DeltaNet / shared expert), replacing the f16 hi + lo gemm_q8_0.
GEMM_I8W(q8_0, 1, false, , 9, woff_lin)
GEMM_I8X(iq2_s, 1, false, , 9, woff_iq2_s, true)
GEMM_I8X(iq3_s, 1, false, , 10, woff_iq3_s, false)
// Q6_K (the dense FFN's ffn_down in Q4_K_M files, attn_v): x at two levels.
GEMM_I8X(q6_k, 1, false, , 22, woff_q6_k, true)
// Q4_K at two levels with mins (G8_SMEM_M(GB_T, 2, 12) bytes): x from quant_x8 qb 2.
extern "C" __global__ void __launch_bounds__(256) gemm8_q4_k(const uint8_t* w, unsigned long long row_bytes, int k,
                                                           const uint32_t* x8, float* y, int n_rows, int T) {
    extern __shared__ __align__(16) uint8_t g8sm[];
    const int r0 = blockIdx.x * GB_R, t0 = blockIdx.y * GB_T;
    float acc[2][GB_T / 16][4] = {};
    gemm_tile_i8<q8blk_q4_k, q8dec_q4_k, GB_T, 2, 2, false, true, 12, woff_q4_k>(w, row_bytes, k, x8, (const float*)(x8 + (size_t)T * k / 2), n_rows, T, r0, t0, 0, min(GB_T, T - t0), acc, g8sm);
    gemm_store<GB_T, 2>(y, n_rows, n_rows, r0, t0, T, acc);
}
// Q4_K at one level with mins (G8_SMEM_L1M(GB_T, 2, 12) bytes of dynamic shared memory); _g: FC off (Gemma).
#define GEMM8_Q4K_L1(name, FC)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256) name(const uint8_t* w, unsigned long long row_bytes, int k,          \
                                                          const uint32_t* x8, float* y, int n_rows, int T) {               \
        extern __shared__ __align__(16) uint8_t g8sm[];                                                                   \
        const int r0 = blockIdx.x * GB_R, t0 = blockIdx.y * GB_T;                                                         \
        float acc[2][GB_T / 16][4] = {};                                                                                  \
        gemm_tile_i8<q8blk_q4_k, q8dec_q4_k, GB_T, 2, 2, true, true, 12, woff_q4_k, false, FC>(                            \
            w, row_bytes, k, x8, (const float*)(x8 + (size_t)T * k / 2), n_rows, T, r0, t0, 0, min(GB_T, T - t0), acc, g8sm); \
        gemm_store<GB_T, 2>(y, n_rows, n_rows, r0, t0, T, acc);                                                           \
    }
GEMM8_Q4K_L1(gemm8_q4_k_l1, true)
GEMM8_Q4K_L1(gemm8_q4_k_l1_g, false)
// Opt-in (gpu.rs int8_experts): the Q4_K experts on int8 tensor cores with x at one level, as
// llama.cpp's MMQ and Strata's fused prompt kernels take it. G8_SMEM_L1M(GB_TI, 2, 12) bytes; x from quant_x8 qb 1.
extern "C" __global__ void __launch_bounds__(128) gemm8_q4_k_l1_ids(const unsigned long long* wp, unsigned long long off,
                                                                   unsigned long long row_bytes, int k, const uint32_t* x8,
                                                                   float* y, int n_rows, int T) {
    extern __shared__ __align__(16) uint8_t g8sm[];
    const int r0 = blockIdx.x * GB_R, t0 = blockIdx.y * GB_TI, n = min(GB_TI, T - t0);
    float acc[2][GB_TI / 8][4] = {};
    for (int s = 0; s < n;) {
        int e = s + 1;
        while (e < n && wp[t0 + e] == wp[t0 + s]) e++;
        gemm_tile_i8<q8blk_q4_k, q8dec_q4_k, GB_TI, 1, 2, true, true, 12, woff_q4_k, false, true>(
            (const uint8_t*)(wp[t0 + s] + off), row_bytes, k, x8, (const float*)(x8 + (size_t)T * k / 2), n_rows, T, r0, t0, s, e, acc, g8sm);
        s = e;
    }
    gemm_store<GB_TI, 1>(y, n_rows, n_rows, r0, t0, T, acc);
}

// Q6_K at one level (the dense FFN), 256 tokens per tile, block 512 (~62 KB, gpu.rs G8_SMEM_Q6K_L1_T256): x from quant_x8 qb 1.
extern "C" __global__ void __launch_bounds__(512) gemm8_q6_k_l1_t256(const uint8_t* w, unsigned long long row_bytes, int k,
                                                                     const uint32_t* x8, float* y, int n_rows, int T) {
    extern __shared__ __align__(16) uint8_t g8sm[];
    const int r0 = blockIdx.x * GB_R, t0 = blockIdx.y * 256;
    float acc[2][256 / 32][4] = {};
    gemm_tile_i8<q8blk_q6_k, q8dec_q6_k, 256, 4, 1, true, false, 22, woff_q6_k, true>(w, row_bytes, k, x8, (const float*)(x8 + (size_t)T * k / 2), n_rows, T, r0, t0, 0, min(256, T - t0), acc, g8sm);
    gemm_store<256, 4>(y, n_rows, n_rows, r0, t0, T, acc);
}
// gemm8_q4_k_l1 at 256 tokens per tile, block 512 (G8_SMEM_L1M(256, 2, 12), ~86 KB): the weights decode once per 256 tokens.
// Up to two more matrices of the same k and x (n2 / n3 rows, 0 = none) in the same grid: blocks past the first
// matrix's rows take the next one (q / k / v: k's 8 blocks fill q's last wave). Each output's sums are unchanged.
#define GEMM8_Q4K_L1_T256(name, FC)                                                                                        \
    extern "C" __global__ void __launch_bounds__(512) name(const uint8_t* w, unsigned long long row_bytes, int k,          \
                                                          const uint32_t* x8, float* y, int n_rows, int T,                 \
                                                          const uint8_t* w2, unsigned long long rb2, float* y2, int n2,    \
                                                          const uint8_t* w3, unsigned long long rb3, float* y3, int n3) {  \
        extern __shared__ __align__(16) uint8_t g8sm[];                                                                   \
        int bx = blockIdx.x;                                                                                              \
        if (bx >= (n_rows + GB_R - 1) / GB_R) {                                                                           \
            bx -= (n_rows + GB_R - 1) / GB_R;                                                                             \
            if (bx < (n2 + GB_R - 1) / GB_R) { w = w2; row_bytes = rb2; y = y2; n_rows = n2; }                            \
            else { bx -= (n2 + GB_R - 1) / GB_R; w = w3; row_bytes = rb3; y = y3; n_rows = n3; }                          \
        }                                                                                                                 \
        const int r0 = bx * GB_R, t0 = blockIdx.y * 256;                                                                  \
        float acc[2][256 / 32][4] = {};                                                                                   \
        gemm_tile_i8<q8blk_q4_k, q8dec_q4_k, 256, 4, 2, true, true, 12, woff_q4_k, false, FC>(                             \
            w, row_bytes, k, x8, (const float*)(x8 + (size_t)T * k / 2), n_rows, T, r0, t0, 0, min(256, T - t0), acc, g8sm); \
        gemm_store<256, 4>(y, n_rows, n_rows, r0, t0, T, acc);                                                            \
    }
GEMM8_Q4K_L1_T256(gemm8_q4_k_l1_t256, true)
GEMM8_Q4K_L1_T256(gemm8_q4_k_l1_t256_g, false)

// Under ~81 KB of shared memory per block (att_dec_smem(512); sm_75 has 64 KB): the dense
// GEMMs past it (gemm8_q4_k, gemm8_q2_0) at GB_TI tokens per tile, the _ids layout (block
// 128). Same per-output sums.
#define GEMM8_T64(name, KB, MIN, RW, WOFF)                                                           \
    extern "C" __global__ void __launch_bounds__(128) gemm8_##name##_t64(const uint8_t* w, unsigned long long row_bytes, int k, \
                                                                     const uint32_t* x8, float* y, int n_rows, int T, int yst) { \
        extern __shared__ __align__(16) uint8_t g8sm[];                                            \
        const int r0 = blockIdx.x * GB_R, t0 = blockIdx.y * GB_TI;                                 \
        float acc[2][GB_TI / 8][4] = {};                                                           \
        gemm_tile_i8<q8blk_##name, q8dec_##name, GB_TI, 1, KB, false, MIN, RW, WOFF>(w, row_bytes, k, x8, (const float*)(x8 + (size_t)T * k / 2), n_rows, T, r0, t0, 0, min(GB_TI, T - t0), acc, g8sm); \
        gemm_store<GB_TI, 1>(y, yst, n_rows, r0, t0, T, acc);                                      \
    }
GEMM8_T64(q4_k, 2, true, 12, woff_q4_k)
GEMM8_T64(q2_0, 2, false, 5, woff_lin)

// Row-wise RMSNorm, y may alias x. grid rows.
__device__ __forceinline__ void rmsnorm_row(float* yr, const float* xr, const float* w, int n, float eps) {
    // Four strided elements per step, loaded before use (latency; y may alias x), summed in the
    // same order as one at a time (out-of-range lanes add 0).
    const int b = blockDim.x;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += 4 * b) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) v[j] = i + j * b < n ? xr[i + j * b] : 0.0f;
#pragma unroll
        for (int j = 0; j < 4; j++) ss = __fmaf_rn(v[j], v[j], ss);  // as the one-at-a-time loop contracted
    }
    const float s = 1.0f / sqrtf(block_sum(ss) / n + eps);
    for (int i = threadIdx.x; i < n; i += 4 * b) {
        float v[4], g[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            v[j] = i + j * b < n ? xr[i + j * b] : 0.0f;
            g[j] = i + j * b < n ? w[i + j * b] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (i + j * b < n) yr[i + j * b] = v[j] * s * g[j];
    }
}
extern "C" __global__ void rmsnorm(float* y, const float* x, const float* w, int n, float eps) {
    rmsnorm_row(y + (size_t)blockIdx.x * n, x + (size_t)blockIdx.x * n, w, n, eps);
}
// The first n of rows `stride` apart (MLA: the latent half of each kv_a row).
extern "C" __global__ void rmsnorm_strided(float* y, const float* x, const float* w, int n, int stride, float eps) {
    rmsnorm_row(y + (size_t)blockIdx.x * stride, x + (size_t)blockIdx.x * stride, w, n, eps);
}

// NORM rope (adjacent pairs (2i, 2i+1), theta_i = pos * base^(-2i/d)) of d-wide row pieces: row r
// reads src + r * s_stride, writes dst + r * d_stride (may alias); pos = pos0 + r / rows_per_tok.
// grid rows, block d / 2.
extern "C" __global__ void rope_norm(float* dst, int d_stride, const float* src, int s_stride,
                                     int rows_per_tok, int pos0, float base, int d) {
    const int r = blockIdx.x, i = threadIdx.x;
    const float* sp = src + (size_t)r * s_stride;
    float* dp = dst + (size_t)r * d_stride;
    const float th = (float)(pos0 + r / rows_per_tok) * powf(base, -2.0f * i / d);
    const float sn = sinf(th), cs = cosf(th), a = sp[2 * i], b = sp[2 * i + 1];
    dp[2 * i] = a * cs - b * sn;
    dp[2 * i + 1] = a * sn + b * cs;
}

// Per-head RMSNorm (q_norm/k_norm; none if w is null) then NEOX rope in place. v is
// T x heads x hd, grid T * heads, block hd. Pairs (i, i + hd/2), pos = pos0 + t, theta_i =
// pos * freq[i] (YaRN table) or pos * base^(-2i/hd) if freq is null; cos/sin times mscale.
// Only the first n_rot dims are roped (pairs (i, i + n_rot/2)); the rest pass through.
extern "C" __global__ void qk_norm_rope(float* v, const float* w, int heads, int hd, int pos0,
                                        float eps, float base, const float* freq, float mscale, int n_rot) {
    __shared__ float s[1024];
    float* hv = v + (size_t)blockIdx.x * hd;
    const int i = threadIdx.x;
    const float a = hv[i];
    const float sc = 1.0f / sqrtf(block_sum(a * a) / hd + eps);
    s[i] = w ? a * sc * w[i] : a;
    __syncthreads();
    if (i >= n_rot) { hv[i] = s[i]; return; }  // partial rope (qwen35: the first 64 of 256)
    const int half = n_rot / 2;
    const float pos = (float)(pos0 + blockIdx.x / heads);
    const int j = i < half ? i : i - half;
    const float th = pos * (freq ? freq[j] : powf(base, -2.0f * j / n_rot));
    const float sn = sinf(th) * mscale, cs = cosf(th) * mscale;
    hv[i] = i < half ? s[i] * cs - s[i + half] * sn : s[i - half] * sn + s[i] * cs;
}

// Causal GQA attention with online softmax. q: T x nh x hd, caches: n_ctx x nkv x hd,
// out: T x nh x hd. grid (nh, T), block 32 * ATT_WARPS; hd a multiple of 32, <= 512.
// Token t sees positions [0, n_past + t], or the last `window` of them if window > 0. With
// sinks (one logit per head, or null) the sink joins the softmax denominator, no value row.
// Each warp takes positions w, w + nw, ... with its own
// softmax state (lane owns dims lane + 32d), then the warps merge.
// The caches are f16 (llama.cpp's default KV type), so 32K ctx costs what 16K did in f32.
// ponytail: K/V re-read per query head (no GQA sharing); tile for long contexts.
#define ATT_WARPS 8
// Paged KV: a sequence's position p lives at slot pt[p / KV_PAGE] * KV_PAGE + p % KV_PAGE of the
// layer's K / V pool (pages shared by all sequences; tiles never straddle a page).
#define KV_PAGE 256
__device__ __forceinline__ size_t kv_slot(const int* pt, int p) {
    return (size_t)pt[p / KV_PAGE] * KV_PAGE + p % KV_PAGE;
}
// QSA block mask (qwen4exp, qsa_select below; null: dense): query row t sees position p only if
// sel[t * selw + p / QSA_KP].
#define QSA_KP 4
__device__ __forceinline__ bool qsa_vis(const uint8_t* sr, int p) { return !sr || sr[p / QSA_KP]; }
// KV row formats (`--kv-type`), one row = one position's kvd = nkv * hd values:
// KQ 16: f16. KQ 8: kvd int8 then kvd / 32 f16 scales. KQ 4: kvd / 2 bytes (element e in byte
// e / 2, low nibble first, stored as q + 8) then kvd / 32 f16 scales. Both symmetric per 32
// values, scale = amax / 127 (q8) or amax / 7 (q4), as llama.cpp's q8_0 / q4_0 (q4 without -8).
template <int KQ>
__device__ __forceinline__ size_t kv_row_bytes(int kvd) {
    return KQ == 16 ? 2 * (size_t)kvd : KQ == 8 ? kvd + kvd / 16 : kvd / 2 + kvd / 16;
}
// Values e..e+7 (e % 8 == 0) of a q8 / q4 row, still packed: kv_fetch8 loads, kv_deq8 unpacks
// (split so attention_tc can have a tile's loads in flight while it computes the last one).
struct kv_raw8 { uint2 v; __half s; };
template <int KQ>
__device__ __forceinline__ kv_raw8 kv_fetch8(const char* row, int kvd, int e) {
    const __half s = *(const __half*)(row + (KQ == 8 ? kvd : kvd / 2) + e / 32 * 2);
    if constexpr (KQ == 8) return {*(const uint2*)(row + e), s};
    else return {make_uint2(*(const uint32_t*)(row + e / 2), 0), s};
}
// The 8 values as 4 half2 (one uint4).
template <int KQ>
__device__ __forceinline__ uint4 kv_deq8(kv_raw8 r8) {
    const float sc = __half2float(r8.s);
    float f[8];
    if constexpr (KQ == 8) {
        const int8_t* b = (const int8_t*)&r8.v;
        for (int i = 0; i < 8; i++) f[i] = b[i] * sc;
    } else {
        for (int i = 0; i < 8; i++) f[i] = ((int)((r8.v.x >> (4 * i)) & 15) - 8) * sc;
    }
    uint4 r;
    __half2* h = (__half2*)&r;
    for (int i = 0; i < 4; i++) h[i] = __floats2half2_rn(f[2 * i], f[2 * i + 1]);
    return r;
}
template <int KQ>
__device__ __forceinline__ uint4 kv_load8(const char* row, int kvd, int e) {
    if constexpr (KQ == 16) return *(const uint4*)(row + 2 * (size_t)e);
    else return kv_deq8<KQ>(kv_fetch8<KQ>(row, kvd, e));
}
template <int KQ>
__device__ __forceinline__ float kv_at(const char* row, int kvd, int e) {
    if constexpr (KQ == 16) return __half2float(((const __half*)row)[e]);
    const float sc = __half2float(*(const __half*)(row + (KQ == 8 ? kvd : kvd / 2) + e / 32 * 2));
    if constexpr (KQ == 8) return ((const int8_t*)row)[e] * sc;
    return ((int)(((const uint8_t*)row)[e / 2] >> (4 * (e & 1)) & 15) - 8) * sc;
}
template <int KQ>
__device__ __forceinline__ void attention_impl(const float* q, const char* kc, const char* vc, const int* pt, float* out,
                                     int nh, int nkv, int hd, int n_past, float scale,
                                     const float* sinks, int window) {
    __shared__ float sm[ATT_WARPS], sl[ATT_WARPS], sacc[ATT_WARPS][512];
    const int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int hk = h / (nh / nkv), nd = hd / 32;
    const float* qp = q + ((size_t)t * nh + h) * hd;
    float qv[16], acc[16];
    for (int d = 0; d < nd; d++) { qv[d] = qp[lane + 32 * d]; acc[d] = 0.0f; }
    const int n_ctx = n_past + t + 1, p0 = window > 0 ? max(0, n_ctx - window) : 0;
    float m = -INFINITY, l = 0.0f;
    for (int p = p0 + w; p < n_ctx; p += ATT_WARPS) {
        const size_t rb = kv_slot(pt, p) * kv_row_bytes<KQ>(nkv * hd);
        const char *kr = kc + rb, *vr = vc + rb;
        float s = 0.0f;
        for (int d = 0; d < nd; d++) s += qv[d] * kv_at<KQ>(kr, nkv * hd, hk * hd + lane + 32 * d);
        s = warp_sum(s) * scale;
        const float mn = fmaxf(m, s);
        const float c = expf(m - mn), e = expf(s - mn);
        l = l * c + e;
        for (int d = 0; d < nd; d++) acc[d] = acc[d] * c + e * kv_at<KQ>(vr, nkv * hd, hk * hd + lane + 32 * d);
        m = mn;
    }
    if (lane == 0) { sm[w] = m; sl[w] = l; }
    for (int d = 0; d < nd; d++) sacc[w][lane + 32 * d] = acc[d];
    __syncthreads();
    if (w != 0) return;
    float M = sinks ? sinks[h] : -INFINITY;
    for (int i = 0; i < ATT_WARPS; i++) M = fmaxf(M, sm[i]);
    float L = sinks ? expf(sinks[h] - M) : 0.0f;
    for (int i = 0; i < ATT_WARPS; i++) L += sl[i] * expf(sm[i] - M);
    for (int d = 0; d < nd; d++) {
        float o = 0.0f;
        for (int i = 0; i < ATT_WARPS; i++) o += sacc[i][lane + 32 * d] * expf(sm[i] - M);
        out[((size_t)t * nh + h) * hd + lane + 32 * d] = o / L;
    }
}

// Decode attention (T <= 4), flash style. A block owns one KV head and 8 query rows: the G =
// nh/nkv heads sharing it, for 8/G consecutive tokens. Tiles of FA_KT positions of K and V are
// staged once in shared memory for all rows (GQA sharing). Warp w owns row w (one token's G = 8
// heads keep all 8 warps busy); scores: lane j = position j of the tile; output: lane owns dims
// 4*lane..+3. R rows per warp is kept as a constant: the loops are written for R > 1.
// Requires hd 128 (attention_dec), 256, 512 or 64 (attention_decN) and 8 % G == 0
// (checked on the host). window and sinks as attention_tc below.
// grid (nkv, ceil(T*G/8), S), block 256.
// Split-K (decode): with S > 1, block z covers its S-th of the positions and writes its softmax
// state (m, l, unnormalized acc[hd]) to part[(z * T * nh + row) * (hd + 2)]; attn_merge combines.
#define FA_KT 32
template <int HD, int KQ>
__device__ __forceinline__ void attention_dec_impl(const float* q, const char* kc, const char* vc, const int* pt, float* out,
                                                   int nh, int nkv, int n_past, int T, float scale, float* part,
                                                   const float* sinks, int window, const uint8_t* sel, int selw) {
    constexpr int R = 1, NR = 8 * R, D4 = HD / 32, C8 = HD / 8;  // dims per lane, uint4 per row
    // Dynamic shared memory (att_dec_smem): hd 512 needs ~81 KB, over the 48 KB static limit.
    extern __shared__ __align__(16) char dsm[];
    float(*sq)[HD] = (float(*)[HD])dsm;
    __half2(*sk)[HD / 2 + 1] = (__half2(*)[HD / 2 + 1])(dsm + NR * HD * 4);  // padded: lane j reads row j conflict-free
    __half2(*sv)[HD / 2] = (__half2(*)[HD / 2])(dsm + NR * HD * 4 + FA_KT * (HD / 2 + 1) * 4);
    float(*sp)[FA_KT] = (float(*)[FA_KT])(dsm + NR * HD * 4 + FA_KT * (HD / 2 + 1) * 4 + FA_KT * HD * 2);
    const int G = nh / nkv, QT = NR / G, hk = blockIdx.x, t0 = blockIdx.y * QT;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < NR * HD; i += 256) {
        const int r = i / HD, d = i % HD, t = min(t0 + r / G, T - 1);
        sq[r][d] = q[((size_t)t * nh + hk * G + r % G) * HD + d];
    }
    int tr[R];
    const uint8_t* sr[R];
    float m[R], l[R], acc[R][D4];
    for (int i = 0; i < R; i++) {
        tr[i] = n_past + min(t0 + (R * w + i) / G, T - 1);  // last visible position
        sr[i] = sel ? sel + (size_t)(tr[i] - n_past) * selw : nullptr;
        m[i] = -INFINITY; l[i] = 0.0f;
        for (int d = 0; d < D4; d++) acc[i][d] = 0.0f;
    }
    const int n_pos = n_past + min(t0 + QT, T);
    const int lo = window > 0 ? max(0, n_past + t0 + 1 - window) / FA_KT * FA_KT : 0;
    const int span = (n_pos - lo + FA_KT * gridDim.z - 1) / (FA_KT * gridDim.z) * FA_KT;
    const int pb = lo + blockIdx.z * span, pe = min(n_pos, pb + span);
    const bool live = R * w < QT * G && t0 + R * w / G < T;  // warp has at least one real row
    for (int p0 = pb; p0 < pe; p0 += FA_KT) {
        __syncthreads();  // previous tile fully consumed (and sq written, first time)
        for (int i = threadIdx.x; i < FA_KT * C8; i += 256) {  // C8 x 8 halves per row
            const int j = i / C8, c = i % C8, p = p0 + j;
            uint4 kv4 = make_uint4(0, 0, 0, 0), vv4 = make_uint4(0, 0, 0, 0);
            if (p < pe) {
                const size_t rb = kv_slot(pt, p) * kv_row_bytes<KQ>(nkv * HD);
                kv4 = kv_load8<KQ>(kc + rb, nkv * HD, hk * HD + 8 * c);
                vv4 = kv_load8<KQ>(vc + rb, nkv * HD, hk * HD + 8 * c);
            }
            const __half2* k2 = (const __half2*)&kv4;
            for (int e = 0; e < 4; e++) sk[j][4 * c + e] = k2[e];
            *(uint4*)&sv[j][4 * c] = vv4;
        }
        __syncthreads();
        if (!live) continue;
        float s[R] = {};
        for (int d2 = 0; d2 < HD / 2; d2++) {
            const float2 kf = __half22float2(sk[lane][d2]);
            for (int i = 0; i < R; i++) {
                const float2 qf = *(const float2*)&sq[R * w + i][2 * d2];
                s[i] += qf.x * kf.x + qf.y * kf.y;
            }
        }
        const int p = p0 + lane;
        for (int i = 0; i < R; i++) {
            const float si = p <= tr[i] && (window <= 0 || p > tr[i] - window) && qsa_vis(sr[i], p) ? s[i] * scale : -INFINITY;
            float mt = si;
            for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffff, mt, o));
            const float mn = fmaxf(m[i], mt);  // -inf only if no position seen yet (split-K)
            const float c = mn == -INFINITY ? 1.0f : expf(m[i] - mn), e = si == -INFINITY ? 0.0f : expf(si - mn);
            l[i] = l[i] * c + warp_sum(e);
            m[i] = mn;
            for (int d = 0; d < D4; d++) acc[i][d] *= c;
            sp[R * w + i][lane] = e;
        }
        __syncwarp();
        for (int j = 0; j < FA_KT; j++) {
            for (int i = 0; i < R; i++) {
                const float e = sp[R * w + i][j];
#pragma unroll
                for (int d = 0; d < D4; d += 2) {
                    const float2 v = __half22float2(sv[j][D4 / 2 * lane + d / 2]);
                    acc[i][d] += e * v.x; acc[i][d + 1] += e * v.y;
                }
            }
        }
    }
    for (int i = 0; i < R; i++) {
        const int r = R * w + i, t = t0 + r / G;
        if (r >= QT * G || t >= T) continue;  // padding row (G not dividing NR)
        const size_t row = (size_t)t * nh + hk * G + r % G;
        if (sinks && blockIdx.z == 0) {  // as attention_tc: folded into split 0 only
            const float sk = sinks[hk * G + r % G], mn = fmaxf(m[i], sk), c = m[i] == -INFINITY ? 0.0f : expf(m[i] - mn);
            l[i] = l[i] * c + expf(sk - mn);
            m[i] = mn;
            for (int d = 0; d < D4; d++) acc[i][d] *= c;
        }
        if (gridDim.z > 1) {
            float* pp = part + ((size_t)blockIdx.z * T * nh + row) * (HD + 2);
            if (lane == 0) { pp[0] = m[i]; pp[1] = l[i]; }
            for (int d = 0; d < D4; d++) pp[2 + D4 * lane + d] = acc[i][d];
            continue;
        }
        for (int d = 0; d < D4; d++) out[row * HD + D4 * lane + d] = acc[i][d] / l[i];
    }
}
#define ATT_DEC(NAME, HD, KQ)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) NAME(const float* q, const char* kc, const char* vc, const int* pt,  \
                                                           float* out, int nh, int nkv, int n_past, int T, float scale,    \
                                                           float* part, const float* sinks, int window,                    \
                                                           const uint8_t* sel, int selw) {                                 \
        attention_dec_impl<HD, KQ>(q, kc, vc, pt, out, nh, nkv, n_past, T, scale, part, sinks, window, sel, selw);       \
    }
ATT_DEC(attention_dec, 128, 16) ATT_DEC(attention_dec256, 256, 16) ATT_DEC(attention_dec64, 64, 16)
ATT_DEC(attention_dec_q8, 128, 8) ATT_DEC(attention_dec256_q8, 256, 8) ATT_DEC(attention_dec64_q8, 64, 8)
ATT_DEC(attention_dec_q4, 128, 4) ATT_DEC(attention_dec256_q4, 256, 4) ATT_DEC(attention_dec64_q4, 64, 4)
ATT_DEC(attention_dec512, 512, 16) ATT_DEC(attention_dec512_q8, 512, 8) ATT_DEC(attention_dec512_q4, 512, 4)


// Tensor-core attention (prefill), FlashAttention-2 layout with mma.sync m16n8k16 (f16 in, f32
// accumulate). A block owns one KV head and 64 query rows (64/G tokens x the G heads sharing it);
// warp w owns rows 16w..16w+15. K and V tiles of KT positions come into shared memory by cp.async
// (V row-major; its B fragments via ldmatrix.trans). The online softmax runs on the accumulator
// registers: thread (g = lane/4, tq = lane%4) holds rows g and g+8, columns 8n + 2tq + {0,1}.
// P is fed as f16 hi + lo (two mmas): ~f32 accuracy; K and V are exact f16. Q: hi + lo when LO
// (HD 64, 128 and the _hl 256 variants), else plain f16 as llama.cpp's FA. Plain Q costs Qwen4 a
// top-20 |dlogprob| of 0.12 vs its f32 reference (hi + lo: 1e-4, no slower), so it takes _hl; the
// other HD 256 models (gemma4, qwen35) track their llama.cpp oracle closer with plain Q, and their
// gates sit at its floor. K tiles of 64 (HD 64, 128) or 32 (HD 256).
// G <= 64: a block holds 64 / G tokens, rows past (64 / G) * G are padding. window > 0: position p is visible from t only if p > t - window (tiles
// wholly before the block's first visible position are skipped). sinks (may be null): per-head
// logit added to the softmax denominator, folded into split 0's state.
// grid (nkv, ceil(T*G/64), S), block 128. Split-K as above, partials (m, l, acc[HD]) HD + 2 apart.
// 2 transposed 8x8 b16 matrices from shared (B fragments of a row-major [k][n] tile); lanes 0-15
// give the row addresses.
__device__ __forceinline__ void ldsm2t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
template <int HD, int KT, int KQ, bool LO, int CH = 1>
__device__ __forceinline__ void attention_tc_impl(const float* q, const char* kc, const char* vc, const int* pt, float* out,
                                                  int nh, int nkv, int n_past, int T, float scale, float* part,
                                                  const float* sinks, int window, const uint8_t* sel, int selw) {
    // CH > 1 (HD 512): block x = hk * CH + ch owns output columns ch * HO.. (o would not fit the
    // registers whole), and Q is read (f32, split hi + lo) from global each tile instead of
    // held in registers. Plain f16 Q misses gemma4's long-prompt gate floor at HD 512.
    constexpr int NK = HD / 16, HO = HD / CH, NO = HO / 8, NS = KT / 8;
    constexpr bool QS = CH > 1;
    static_assert(!QS || LO, "global Q is hi + lo");
    __shared__ __align__(16) __half sk[KT][HD + 8];
    __shared__ __align__(16) __half sv[KT][HO + 8];
    const int G = nh / nkv, QT = 64 / G, hk = blockIdx.x / CH, cb = blockIdx.x % CH * HO, t0 = blockIdx.y * QT;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, tq = lane & 3;
    const int rr[2] = {16 * w + g, 16 * w + g + 8};
    int tr[2];
    const float* qp[2];
    const uint8_t* sr[2];
    for (int i = 0; i < 2; i++) {
        const int t = min(t0 + rr[i] / G, T - 1);
        tr[i] = n_past + t;  // last visible position
        sr[i] = sel ? sel + (size_t)t * selw : nullptr;
        qp[i] = q + ((size_t)t * nh + hk * G + rr[i] % G) * HD;
    }
    uint32_t qh[QS ? 1 : NK][4], ql[LO && !QS ? NK : 1][4];
#pragma unroll
    for (int kk = 0; kk < (QS ? 0 : NK); kk++) {
        const int c = 16 * kk + 2 * tq;
        if constexpr (LO) {
            split_h2(qp[0][c], qp[0][c + 1], qh[kk][0], ql[kk][0]);
            split_h2(qp[1][c], qp[1][c + 1], qh[kk][1], ql[kk][1]);
            split_h2(qp[0][c + 8], qp[0][c + 9], qh[kk][2], ql[kk][2]);
            split_h2(qp[1][c + 8], qp[1][c + 9], qh[kk][3], ql[kk][3]);
        } else {
            qh[kk][0] = h2u(qp[0][c], qp[0][c + 1]);
            qh[kk][1] = h2u(qp[1][c], qp[1][c + 1]);
            qh[kk][2] = h2u(qp[0][c + 8], qp[0][c + 9]);
            qh[kk][3] = h2u(qp[1][c + 8], qp[1][c + 9]);
        }
    }
    float o[NO][4];
#pragma unroll
    for (int n = 0; n < NO; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    const int n_pos = n_past + min(t0 + QT, T);
    const int lo = window > 0 ? max(0, n_past + t0 + 1 - window) / KT * KT : 0;
    const int span = (n_pos - lo + KT * gridDim.z - 1) / (KT * gridDim.z) * KT;
    const int pb = lo + blockIdx.z * span, pe = min(n_pos, pb + span);
    // q8 / q4: tile p0 + KT is fetched into registers (rk, rv) while tile p0 computes.
    constexpr int NL = KT * (HD / 8) / 128;
    static_assert(KT * (HD / 8) % 128 == 0 && KV_PAGE % KT == 0, "whole tile loads");
    const size_t rbytes = kv_row_bytes<KQ>(nkv * HD);
    kv_raw8 rk[KQ == 16 ? 1 : NL], rv[KQ == 16 ? 1 : NL];
    // A tile never straddles a page (p0 % KT == 0, KT | KV_PAGE): one page lookup per tile.
    auto fetch = [&](int p0) {
        const size_t s0 = kv_slot(pt, p0);
#pragma unroll
        for (int k = 0; k < NL; k++) {
            const int i = threadIdx.x + 128 * k, j = i / (HD / 8), c = i % (HD / 8);
            const size_t rb = (s0 + min(j, pe - 1 - p0)) * rbytes;
            rk[k] = kv_fetch8<KQ>(kc + rb, nkv * HD, hk * HD + 8 * c);
            if (8 * c < HO) rv[k] = kv_fetch8<KQ>(vc + rb, nkv * HD, hk * HD + cb + 8 * c);
        }
    };
    if constexpr (KQ != 16) if (pb < pe) fetch(pb);
    for (int p0 = pb; p0 < pe; p0 += KT) {
        __syncthreads();  // previous tile consumed
        size_t s0 = 0;  // f16: this tile's page (q8 / q4: fetch looked it up)
        if constexpr (KQ == 16) s0 = kv_slot(pt, p0);
#pragma unroll
        for (int k = 0; k < NL; k++) {
            const int i = threadIdx.x + 128 * k, j = i / (HD / 8), c = i % (HD / 8), p = p0 + j;
            if constexpr (KQ == 16) {
                const size_t rb = (s0 + min(j, pe - 1 - p0)) * rbytes;
                cp16(&sk[j][8 * c], kc + rb + 2 * (hk * HD + 8 * c), p < pe ? 16 : 0);
                if (8 * c < HO) cp16(&sv[j][8 * c], vc + rb + 2 * (hk * HD + cb + 8 * c), p < pe ? 16 : 0);
            } else {  // zeros past pe, as cp16's zero fill
                const uint4 z = make_uint4(0, 0, 0, 0);
                *(uint4*)&sk[j][8 * c] = p < pe ? kv_deq8<KQ>(rk[k]) : z;
                if (8 * c < HO) *(uint4*)&sv[j][8 * c] = p < pe ? kv_deq8<KQ>(rv[k]) : z;
            }
        }
        if constexpr (KQ != 16) if (p0 + KT < pe) fetch(p0 + KT);
        cp_wait();
        __syncthreads();
        float sc[NS][4];
        if constexpr (QS) {  // same per-score mma order as below: kk ascending, hi then lo
#pragma unroll
            for (int n = 0; n < NS; n++) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
#pragma unroll 4
            for (int kk = 0; kk < NK; kk++) {
                const int c = 16 * kk + 2 * tq;
                const float2 x0 = *(const float2*)(qp[0] + c), x1 = *(const float2*)(qp[1] + c);
                const float2 x2 = *(const float2*)(qp[0] + c + 8), x3 = *(const float2*)(qp[1] + c + 8);
                uint32_t ah[4], al[4];
                split_h2(x0.x, x0.y, ah[0], al[0]);
                split_h2(x1.x, x1.y, ah[1], al[1]);
                split_h2(x2.x, x2.y, ah[2], al[2]);
                split_h2(x3.x, x3.y, ah[3], al[3]);
#pragma unroll
                for (int n = 0; n < NS; n++) {
                    const __half* kr = &sk[8 * n + g][c];
                    const uint32_t b0 = *(const uint32_t*)kr, b1 = *(const uint32_t*)(kr + 8);
                    mma16816(sc[n], ah, b0, b1);
                    mma16816(sc[n], al, b0, b1);
                }
            }
        } else {  // kk outer: NS independent accumulators between dependent mmas
#pragma unroll
            for (int n = 0; n < NS; n++) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < NK; kk++) {
                uint32_t b[NS][2];
#pragma unroll
                for (int n = 0; n < NS; n++) {
                    const __half* kr = &sk[8 * n + g][16 * kk + 2 * tq];
                    b[n][0] = *(const uint32_t*)kr;
                    b[n][1] = *(const uint32_t*)(kr + 8);
                    mma16816(sc[n], qh[kk], b[n][0], b[n][1]);
                }
                if constexpr (LO)
#pragma unroll
                    for (int n = 0; n < NS; n++) mma16816(sc[n], ql[kk], b[n][0], b[n][1]);
            }
        }
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < NS; n++)
            for (int e = 0; e < 4; e++) {
                const int r = e >> 1, p = p0 + 8 * n + 2 * tq + (e & 1);
                const float v = p <= tr[r] && (window <= 0 || p > tr[r] - window) && qsa_vis(sr[r], p) ? sc[n][e] * scale : -INFINITY;
                sc[n][e] = v;
                mx[r] = fmaxf(mx[r], v);
            }
        float c[2], sum[2] = {0.0f, 0.0f};
        for (int r = 0; r < 2; r++) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 2));
            const float mn = fmaxf(m[r], mx[r]);  // -inf only if no position seen yet
            c[r] = mn == -INFINITY ? 1.0f : expf(m[r] - mn);
            m[r] = mn;
        }
#pragma unroll
        for (int n = 0; n < NS; n++)
            for (int e = 0; e < 4; e++) {
                const int r = e >> 1;
                const float v = sc[n][e] == -INFINITY ? 0.0f : expf(sc[n][e] - m[r]);
                sc[n][e] = v;
                sum[r] += v;
            }
        for (int r = 0; r < 2; r++) {
            sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 1);
            sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 2);
            l[r] = l[r] * c[r] + sum[r];
        }
#pragma unroll
        for (int n = 0; n < NO; n++) { o[n][0] *= c[0]; o[n][1] *= c[0]; o[n][2] *= c[1]; o[n][3] *= c[1]; }
#pragma unroll
        for (int kk = 0; kk < KT / 16; kk++) {
            uint32_t ph[4], pl[4];
            split_h2(sc[2 * kk][0], sc[2 * kk][1], ph[0], pl[0]);
            split_h2(sc[2 * kk][2], sc[2 * kk][3], ph[1], pl[1]);
            split_h2(sc[2 * kk + 1][0], sc[2 * kk + 1][1], ph[2], pl[2]);
            split_h2(sc[2 * kk + 1][2], sc[2 * kk + 1][3], ph[3], pl[3]);
#pragma unroll
            for (int n0 = 0; n0 < NO; n0 += 4) {  // 4 accumulators between dependent mmas
                uint32_t b[4][2];  // V^T fragments of columns 8n..
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    ldsm2t(b[n], &sv[16 * kk + (lane & 15)][8 * (n0 + n)]);
                    mma16816(o[n0 + n], ph, b[n][0], b[n][1]);
                }
#pragma unroll
                for (int n = 0; n < 4; n++) mma16816(o[n0 + n], pl, b[n][0], b[n][1]);
            }
        }
    }
    for (int i = 0; i < 2; i++) {
        const int r = rr[i], t = t0 + r / G;
        if (r >= QT * G || t >= T) continue;  // padding row (G not dividing 64)
        const size_t row = (size_t)t * nh + hk * G + r % G;
        if (sinks && blockIdx.z == 0) {
            const float sk = sinks[hk * G + r % G], mn = fmaxf(m[i], sk), c = m[i] == -INFINITY ? 0.0f : expf(m[i] - mn);
            l[i] = l[i] * c + expf(sk - mn);
            m[i] = mn;
            for (int n = 0; n < NO; n++) { o[n][2 * i] *= c; o[n][2 * i + 1] *= c; }
        }
        if (gridDim.z > 1) {
            float* pp = part + ((size_t)blockIdx.z * T * nh + row) * (HD + 2);
            if (tq == 0) { pp[0] = m[i]; pp[1] = l[i]; }
            for (int n = 0; n < NO; n++) { pp[2 + cb + 8 * n + 2 * tq] = o[n][2 * i]; pp[3 + cb + 8 * n + 2 * tq] = o[n][2 * i + 1]; }
            continue;
        }
        for (int n = 0; n < NO; n++)
            *(float2*)(out + row * HD + cb + 8 * n + 2 * tq) = make_float2(o[n][2 * i] / l[i], o[n][2 * i + 1] / l[i]);
    }
}
#define ATT_TC(NAME, HD, KT, KQ, LO)                                                                                 \
    extern "C" __global__ void __launch_bounds__(128) NAME(const float* q, const char* kc, const char* vc, const int* pt,  \
                                                           float* out, int nh, int nkv, int n_past, int T, float scale,    \
                                                           float* part, const float* sinks, int window,                    \
                                                           const uint8_t* sel, int selw) {                                 \
        attention_tc_impl<HD, KT, KQ, LO>(q, kc, vc, pt, out, nh, nkv, n_past, T, scale, part, sinks, window, sel, selw);   \
    }
ATT_TC(attention_tc, 128, 64, 16, true) ATT_TC(attention_tc64, 64, 64, 16, true) ATT_TC(attention_tc256, 256, 32, 16, false)
ATT_TC(attention_tc_q8, 128, 64, 8, true) ATT_TC(attention_tc64_q8, 64, 64, 8, true) ATT_TC(attention_tc256_q8, 256, 32, 8, false)
ATT_TC(attention_tc_q4, 128, 64, 4, true) ATT_TC(attention_tc64_q4, 64, 64, 4, true) ATT_TC(attention_tc256_q4, 256, 32, 4, false)
// HD 512 (gemma4 global layers): 2 column halves, K and half-V tiles of 16 (25 KB shared).
#define ATT_TC512(NAME, KQ)                                                                                          \
    extern "C" __global__ void __launch_bounds__(128) NAME(const float* q, const char* kc, const char* vc, const int* pt,  \
                                                           float* out, int nh, int nkv, int n_past, int T, float scale,    \
                                                           float* part, const float* sinks, int window,                    \
                                                           const uint8_t* sel, int selw) {                                 \
        attention_tc_impl<512, 16, KQ, true, 2>(q, kc, vc, pt, out, nh, nkv, n_past, T, scale, part, sinks, window, sel, selw); \
    }
ATT_TC512(attention_tc512, 16) ATT_TC512(attention_tc512_q8, 8) ATT_TC512(attention_tc512_q4, 4)
ATT_TC(attention_tc256_hl, 256, 32, 16, true) ATT_TC(attention_tc256_hl_q8, 256, 32, 8, true) ATT_TC(attention_tc256_hl_q4, 256, 32, 4, true)
#define ATT_GEN(NAME, KQ)                                                                                          \
    extern "C" __global__ void NAME(const float* q, const char* kc, const char* vc, const int* pt, float* out, int nh, \
                                    int nkv, int hd, int n_past, float scale, const float* sinks, int window) {        \
        attention_impl<KQ>(q, kc, vc, pt, out, nh, nkv, hd, n_past, scale, sinks, window);                          \
    }
ATT_GEN(attention, 16) ATT_GEN(attention_q8, 8) ATT_GEN(attention_q4, 4)

// QSA indexer (qwen4exp, docs/research/qwen4-arch.md 1.9). Its cache shares the KV slots: slot
// s holds [raw key | pooled key], dim f16 each; block b's pooled key sits in the slot of its last
// position b * QSA_KP + QSA_KP - 1, so paging and rewinds carry over unchanged.
// Raw keys k (T x dim) of positions pos0.. into the cache. grid T, block dim.
extern "C" __global__ void qsa_store(__half* c, const float* k, const int* pt, int pos0, int dim) {
    c[kv_slot(pt, pos0 + blockIdx.x) * 2 * dim + threadIdx.x] = __float2half_rn(k[(size_t)blockIdx.x * dim + threadIdx.x]);
}
// Pooled keys of blocks b0 + blockIdx.x: rmsnorm(mean of the block's raw keys) * w, roped at its
// first position as qk_norm_rope. block dim.
extern "C" __global__ void qsa_pool(__half* c, const float* w, const int* pt, int b0, int dim, float eps,
                                    float base, const float* freq, float mscale, int n_rot) {
    __shared__ float s[1024];
    const int b = b0 + blockIdx.x, i = threadIdx.x;
    float a = 0.0f;
    for (int j = 0; j < QSA_KP; j++) a += __half2float(c[kv_slot(pt, b * QSA_KP + j) * 2 * dim + i]);
    a /= QSA_KP;
    const float sc = 1.0f / sqrtf(block_sum(a * a) / dim + eps);
    s[i] = a * sc * w[i];
    __syncthreads();
    float r = s[i];
    if (i < n_rot) {
        const int half = n_rot / 2, j = i < half ? i : i - half;
        const float th = (float)(b * QSA_KP) * (freq ? freq[j] : powf(base, -2.0f * j / n_rot));
        const float sn = sinf(th) * mscale, cs = cosf(th) * mscale;
        r = i < half ? s[i] * cs - s[i + half] * sn : s[i - half] * sn + s[i] * cs;
    }
    c[kv_slot(pt, b * QSA_KP + QSA_KP - 1) * 2 * dim + dim + i] = __float2half_rn(r);
}
// sc[t * w + b] = sum over the H heads of relu(q[t, h] . pooled[b]) * scale, for the complete
// blocks b < (n_past + t + 1) / QSA_KP. q: T x H x dim. grid (ceil(blocks / 8), T), block 256 (a
// warp per block).
extern "C" __global__ void qsa_score(float* sc, const float* q, const __half* c, const int* pt, int n_past,
                                     int H, int dim, int w, float scale) {
    const int t = blockIdx.y, lane = threadIdx.x & 31, b = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= (n_past + t + 1) / QSA_KP) return;
    const __half* k = c + kv_slot(pt, b * QSA_KP + QSA_KP - 1) * 2 * dim + dim;
    float s = 0.0f;
    for (int h = 0; h < H; h++) {
        const float* qh = q + ((size_t)t * H + h) * dim;
        float d = 0.0f;
        for (int i = lane; i < dim; i += 32) d += qh[i] * __half2float(k[i]);
        s += fmaxf(warp_sum(d), 0.0f) * scale;
    }
    if (lane == 0) sc[(size_t)t * w + b] = s;
}
// Row t's block mask sel[t * w + b]: with nc = (n_past + t + 1) / QSA_KP complete blocks, every
// one while nc <= top, else the top highest scores (ties to the lowest b); blocks >= nc (the
// tail, and the future the causal mask hides) always. grid T, block 256.
extern "C" __global__ void qsa_select(uint8_t* sel, const float* sc, int n_past, int w, int top) {
    __shared__ int pre[257];
    const int t = blockIdx.x, nc = (n_past + t + 1) / QSA_KP;
    uint8_t* st = sel + (size_t)t * w;
    const float* s = sc + (size_t)t * w;
    for (int b = nc + threadIdx.x; b < w; b += 256) st[b] = 1;
    if (nc <= top) {
        for (int b = threadIdx.x; b < nc; b += 256) st[b] = 1;
        return;
    }
    // Scores are >= 0, so their bits order as unsigned: the top-th largest, bit by bit.
    unsigned thr = 0;
    for (int bit = 31; bit >= 0; bit--) {
        const unsigned cand = thr | (1u << bit);
        float n = 0.0f;
        for (int b = threadIdx.x; b < nc; b += 256) n += __float_as_uint(s[b]) >= cand;
        if (block_sum(n) >= top) thr = cand;
    }
    // Everything above thr, then the lowest-index ties: thread i owns a contiguous chunk.
    const int ch = (nc + 255) / 256, lo = min(nc, threadIdx.x * ch), hi = min(nc, lo + ch);
    int gt = 0, eq = 0;
    for (int b = lo; b < hi; b++) {
        const unsigned v = __float_as_uint(s[b]);
        gt += v > thr;
        eq += v == thr;
    }
    const int need = top - (int)block_sum((float)gt);
    pre[threadIdx.x + 1] = eq;
    __syncthreads();
    if (threadIdx.x == 0) {
        pre[0] = 0;
        for (int i = 1; i <= 256; i++) pre[i] += pre[i - 1];
    }
    __syncthreads();
    int rank = pre[threadIdx.x];
    for (int b = lo; b < hi; b++) {
        const unsigned v = __float_as_uint(s[b]);
        st[b] = v > thr || (v == thr && rank++ < need);
    }
}

// Combine split-K partials (m, l, acc[hd]) of attention_dec / attention_tc / attention_mla.
// grid T * nh, block hd.
extern "C" __global__ void attn_merge(const float* part, float* out, int rows, int S) {
    const int r = blockIdx.x, d = threadIdx.x, hd = blockDim.x;
    float M = -INFINITY;
    for (int z = 0; z < S; z++) M = fmaxf(M, part[((size_t)z * rows + r) * (hd + 2)]);
    float L = 0.0f, o = 0.0f;
    for (int z = 0; z < S; z++) {
        const float* pp = part + ((size_t)z * rows + r) * (hd + 2);
        if (pp[1] == 0.0f) continue;  // split saw no visible position
        const float c = expf(pp[0] - M);
        L += pp[1] * c;
        o += pp[2 + d] * c;
    }
    out[(size_t)r * hd + d] = o / L;
}

// MLA attention (GLM, src/glm.rs) over the shared latent cache: one f16 row of MLA_ROW per
// position (latent | k_pe); V is its first MLA_LAT. q: T x nh x MLA_ROW (absorbed q_nope | roped
// q_pe), out: T x nh x MLA_LAT. grid (T, S, G), block 32 * nh / G: warp w is head z * nh / G + w, every head reads the
// same staged tile of MLA_KT cache rows. Lane owns dims lane + 32d. Split z covers positions
// [z * per, (z + 1) * per) of the n_past + t + 1 visible; with S > 1 it writes (m, l, acc) to
// part[((z * T + t) * nh + h) * (MLA_LAT + 2)] for attn_merge.
// Decode only (n <= 4); prefill uses attention_mla_tc below.
#define MLA_ROW 576
#define MLA_LAT 512
#define MLA_KT 16
extern "C" __global__ void attention_mla(const float* q, const __half* kc, const int* pt, float* out,
                                         int nh, int n_past, int T, float scale, int per, float* part) {
    __shared__ __align__(16) __half ks[MLA_KT][MLA_ROW];
    // grid z: head groups of blockDim / 32 (bailingmoe3's 32 heads would need 1024 threads).
    const int t = blockIdx.x, z = blockIdx.y, h = blockIdx.z * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int p0 = z * per, p1 = min(n_past + t + 1, p0 + per);
    const float* qp = q + ((size_t)t * nh + h) * MLA_ROW;
    float qv[MLA_ROW / 32], acc[MLA_LAT / 32];
#pragma unroll
    for (int d = 0; d < MLA_ROW / 32; d++) qv[d] = qp[lane + 32 * d];
#pragma unroll
    for (int d = 0; d < MLA_LAT / 32; d++) acc[d] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (int b = p0; b < p1; b += MLA_KT) {
        const int n = min(MLA_KT, p1 - b);
        __syncthreads();
        for (int i = threadIdx.x; i < n * (MLA_ROW / 8); i += blockDim.x) {
            const int j = i / (MLA_ROW / 8), c = i % (MLA_ROW / 8);
            ((uint4*)ks[j])[c] = ((const uint4*)(kc + kv_slot(pt, b + j) * MLA_ROW))[c];
        }
        __syncthreads();
        for (int j = 0; j < n; j++) {
            float s = 0.0f;
#pragma unroll
            for (int d = 0; d < MLA_ROW / 32; d++) s += qv[d] * __half2float(ks[j][lane + 32 * d]);
            s = warp_sum(s) * scale;
            const float mn = fmaxf(m, s), c = expf(m - mn), e = expf(s - mn);
            l = l * c + e;
#pragma unroll
            for (int d = 0; d < MLA_LAT / 32; d++) acc[d] = acc[d] * c + e * __half2float(ks[j][lane + 32 * d]);
            m = mn;
        }
    }
    const size_t row = (size_t)t * nh + h;
    if (gridDim.y == 1) {
#pragma unroll
        for (int d = 0; d < MLA_LAT / 32; d++) out[row * MLA_LAT + lane + 32 * d] = acc[d] / l;
    } else {
        float* pp = part + ((size_t)z * T * nh + row) * (MLA_LAT + 2);
        if (lane == 0) { pp[0] = m; pp[1] = l; }
#pragma unroll
        for (int d = 0; d < MLA_LAT / 32; d++) pp[2 + lane + 32 * d] = acc[d];
    }
}


// Tensor-core MLA attention (prefill). The T * nh query rows (row r = token r / nh, head r % nh)
// all share the single latent K/V, so a block takes MLA_RB = 48 consecutive rows. 12 warps: warp w
// owns row group rg = w % 3 (rows 16rg..+15) and quarter kq = w / 3, which is both its slice of the
// 576 score dims (QK partial scores summed through shared memory) and of the 512 V dims (PV).
// Tiles of MLA_TK positions are staged once per block as rows of MLA_ROW halves; V fragments come
// straight from them with ldmatrix.trans. Q is f16 hi + lo (the score dims need it), P plain f16 in
// [0, 1] as llama.cpp's FA (the PV mmas are half the kernel's time); 12 warps leave 170 registers, so Q and the accumulator fit unspilled.
// No split-K: decode keeps attention_mla. grid ceil(T * nh / MLA_RB), block 384.
#define MLA_TK 16
#define MLA_RB 48
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
extern "C" __global__ void __launch_bounds__(384) attention_mla_tc(const float* q, const __half* kc, const int* pt, float* out,
                                                                   int nh, int n_past, int T, float scale) {
    constexpr int QK = MLA_ROW / 4 / 16, NO = MLA_LAT / 4 / 8, NS = MLA_TK / 8;
    __shared__ __align__(16) __half sk[MLA_TK][MLA_ROW + 8];
    __shared__ float sp[3][4][16][MLA_TK + 1];
    const int rows = T * nh, r0 = blockIdx.x * MLA_RB;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, tq = lane & 3, rg = w % 3, kq = w / 3;
    int tr[2];
    uint32_t qh[QK][4], ql[QK][4];
    {
        const float* qp[2];
        for (int i = 0; i < 2; i++) {
            const int r = min(r0 + 16 * rg + g + 8 * i, rows - 1);
            tr[i] = n_past + r / nh;  // last visible position
            qp[i] = q + (size_t)r * MLA_ROW + MLA_ROW / 4 * kq;
        }
#pragma unroll
        for (int kk = 0; kk < QK; kk++) {
            const int c = 16 * kk + 2 * tq;
            split_h2(qp[0][c], qp[0][c + 1], qh[kk][0], ql[kk][0]);
            split_h2(qp[1][c], qp[1][c + 1], qh[kk][1], ql[kk][1]);
            split_h2(qp[0][c + 8], qp[0][c + 9], qh[kk][2], ql[kk][2]);
            split_h2(qp[1][c + 8], qp[1][c + 9], qh[kk][3], ql[kk][3]);
        }
    }
    float o[NO][4];
#pragma unroll
    for (int n = 0; n < NO; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    const int n_pos = n_past + (min(r0 + MLA_RB - 1, rows - 1)) / nh + 1;
    // The next tile's loads are issued into registers before this tile's math (MLA_LD per thread).
    constexpr int MLA_LD = MLA_TK * (MLA_ROW / 8) / 384;
    uint4 nx[MLA_LD];
    auto fetch = [&](int p0) {
#pragma unroll
        for (int u = 0; u < MLA_LD; u++) {
            const int i = threadIdx.x + 384 * u, j = i / (MLA_ROW / 8), c = i % (MLA_ROW / 8), p = p0 + j;
            nx[u] = p < n_pos ? ((const uint4*)(kc + kv_slot(pt, p) * MLA_ROW))[c] : make_uint4(0, 0, 0, 0);
        }
    };
    fetch(0);
    for (int p0 = 0; p0 < n_pos; p0 += MLA_TK) {
        __syncthreads();  // previous tile and scores consumed
#pragma unroll
        for (int u = 0; u < MLA_LD; u++) {
            const int i = threadIdx.x + 384 * u;
            *(uint4*)&sk[i / (MLA_ROW / 8)][8 * (i % (MLA_ROW / 8))] = nx[u];
        }
        __syncthreads();
        if (p0 + MLA_TK < n_pos) fetch(p0 + MLA_TK);
        float sc[NS][4];
#pragma unroll
        for (int n = 0; n < NS; n++) {
            sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < QK; kk++) {
                const __half* kr = &sk[8 * n + g][MLA_ROW / 4 * kq + 16 * kk + 2 * tq];
                mma16816(sc[n], qh[kk], *(const uint32_t*)kr, *(const uint32_t*)(kr + 8));
                mma16816(sc[n], ql[kk], *(const uint32_t*)kr, *(const uint32_t*)(kr + 8));
            }
            for (int e = 0; e < 4; e++) sp[rg][kq][g + 8 * (e >> 1)][8 * n + 2 * tq + (e & 1)] = sc[n][e];
        }
        __syncthreads();
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < NS; n++)
            for (int e = 0; e < 4; e++) {
                const int r = e >> 1, j = 8 * n + 2 * tq + (e & 1), p = p0 + j;
                float s = 0.0f;
                for (int k = 0; k < 4; k++) s += sp[rg][k][g + 8 * r][j];
                const float v = p <= tr[r] ? s * scale : -INFINITY;
                sc[n][e] = v;
                mx[r] = fmaxf(mx[r], v);
            }
        float c[2], sum[2] = {0.0f, 0.0f};
        for (int r = 0; r < 2; r++) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 2));
            const float mn = fmaxf(m[r], mx[r]);
            c[r] = mn == -INFINITY ? 1.0f : expf(m[r] - mn);
            m[r] = mn;
        }
#pragma unroll
        for (int n = 0; n < NS; n++)
            for (int e = 0; e < 4; e++) {
                const int r = e >> 1;
                const float v = sc[n][e] == -INFINITY ? 0.0f : expf(sc[n][e] - m[r]);
                sc[n][e] = v;
                sum[r] += v;
            }
        for (int r = 0; r < 2; r++) {
            sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 1);
            sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 2);
            l[r] = l[r] * c[r] + sum[r];
        }
#pragma unroll
        for (int n = 0; n < NO; n++) { o[n][0] *= c[0]; o[n][1] *= c[0]; o[n][2] *= c[1]; o[n][3] *= c[1]; }
#pragma unroll
        for (int kk = 0; kk < MLA_TK / 16; kk++) {
            const uint32_t ph[4] = {h2u(sc[2 * kk][0], sc[2 * kk][1]), h2u(sc[2 * kk][2], sc[2 * kk][3]),
                                    h2u(sc[2 * kk + 1][0], sc[2 * kk + 1][1]), h2u(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
            // ldmatrix.trans: lanes 0-7 / 8-15 address positions 0-7 / 8-15 of dims d..d+7,
            // lanes 16-31 the same for d+8..d+15: b0, b1 of two adjacent n tiles.
            const __half* vb = &sk[16 * kk + (lane & 15)][MLA_LAT / 4 * kq + 8 * (lane >> 4)];
#pragma unroll
            for (int n = 0; n < NO; n += 2) {
                uint32_t b[4];
                ldsm_x4_t(b, vb + 8 * n);
                mma16816(o[n], ph, b[0], b[1]);
                mma16816(o[n + 1], ph, b[2], b[3]);
            }
        }
    }
    for (int i = 0; i < 2; i++) {
        const int r = r0 + 16 * rg + g + 8 * i;
        if (r >= rows) continue;
        for (int n = 0; n < NO; n++)
            *(float2*)(out + (size_t)r * MLA_LAT + MLA_LAT / 4 * kq + 8 * n + 2 * tq) = make_float2(o[n][2 * i] / l[i], o[n][2 * i + 1] / l[i]);
    }
}
// KV cache store: dst[i] = (f16) src[i].
extern "C" __global__ void store_f16(__half* dst, const float* src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}
// Quantized KV store (formats at kv_row_bytes): rows of kvd floats into consecutive rows of dst.
// One warp per 32-value block. grid ceil(rows * kvd / 256), block 256.
template <int KQ>
__device__ __forceinline__ void store_kq(char* dst, const float* src, int rows, int kvd) {
    const int lane = threadIdx.x & 31, b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, nb = kvd / 32;
    if (b >= rows * nb) return;
    const int r = b / nb, e = b % nb * 32 + lane;
    const float x = src[(size_t)r * kvd + e];
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float qmax = KQ == 8 ? 127.0f : 7.0f, sc = a / qmax, inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    const int qv = max(-(int)qmax, min((int)qmax, __float2int_rn(x * inv)));
    char* row = dst + (size_t)r * kv_row_bytes<KQ>(kvd);
    if constexpr (KQ == 8) {
        row[e] = (char)qv;
    } else {
        const int hi = __shfl_down_sync(0xffffffff, qv, 1);
        if ((lane & 1) == 0) row[e / 2] = (char)((qv + 8) | ((hi + 8) << 4));
    }
    if (lane == 0) *(__half*)(row + (KQ == 8 ? kvd : kvd / 2) + e / 32 * 2) = __float2half(sc);
}
extern "C" __global__ void store_q8(char* dst, const float* src, int rows, int kvd) { store_kq<8>(dst, src, rows, kvd); }
extern "C" __global__ void store_q4(char* dst, const float* src, int rows, int kvd) { store_kq<4>(dst, src, rows, kvd); }

extern "C" __global__ void add_inplace(float* x, const float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// dst[j] = src[idx[j]] for rows of length n. grid rows.
extern "C" __global__ void gather_rows(float* dst, const float* src, const int* idx, int n) {
    const float* s = src + (size_t)idx[blockIdx.x] * n;
    float* d = dst + (size_t)blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) d[i] = s[i];
}

// dst[j][0..n) = src[j][0..n) for rows of dst width dw. grid rows.
extern "C" __global__ void copy_cols(float* dst, int dw, const float* src, int n) {
    const float* s = src + (size_t)blockIdx.x * n;
    float* d = dst + (size_t)blockIdx.x * dw;
    for (int i = threadIdx.x; i < n; i += blockDim.x) d[i] = s[i];
}

// out[j][i] = silu(gu[j][i]) * gu[j][ff + i] for n rows of [gate | up] (2 * ff wide).
extern "C" __global__ void swiglu(float* out, const float* gu, int ff, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * ff) return;
    const int j = i / ff, c = i % ff;
    const float g = gu[(size_t)j * 2 * ff + c], u = gu[(size_t)j * 2 * ff + ff + c];
    out[i] = g / (1.0f + expf(-g)) * u;
}

// bailingmoe3's late layers: out = min(silu(g), l) * clamp(u, -l, l).
extern "C" __global__ void swiglu_clamp(float* out, const float* gu, int ff, int n, float l) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * ff) return;
    const int j = i / ff, c = i % ff;
    const float g = gu[(size_t)j * 2 * ff + c], u = gu[(size_t)j * 2 * ff + ff + c];
    out[i] = fminf(g / (1.0f + expf(-g)), l) * fminf(fmaxf(u, -l), l);
}

// gemma4: out = gelu(g) * u, ggml_gelu's tanh form.
extern "C" __global__ void geglu(float* out, const float* gu, int ff, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * ff) return;
    const int j = i / ff, c = i % ff;
    const float g = gu[(size_t)j * 2 * ff + c], u = gu[(size_t)j * 2 * ff + ff + c];
    out[i] = 0.5f * g * (1.0f + tanhf(0.79788456080286535588f * g * (1.0f + 0.044715f * g * g))) * u;
}

// x = (x + y) * s (gemma4's layer_output_scale).
extern "C" __global__ void add_scale(float* x, const float* y, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (x[i] + y[i]) * s;
}

// gpt-oss clamped SwiGLU: g = min(g, 7), u = clamp(u, -7, 7), out = g * sigmoid(1.702 g) * (u + 1).
extern "C" __global__ void swiglu_oai(float* out, const float* gu, int ff, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * ff) return;
    const int j = i / ff, c = i % ff;
    const float g = fminf(gu[(size_t)j * 2 * ff + c], 7.0f);
    const float u = fminf(fmaxf(gu[(size_t)j * 2 * ff + ff + c], -7.0f), 7.0f);
    out[i] = g / (1.0f + expf(-1.702f * g)) * (u + 1.0f);
}

// y[i] += b[i % n_cols] for n elements (rows of n_cols).
extern "C" __global__ void add_bias(float* y, const float* b, int n_cols, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += b[i % n_cols];
}

// Gathered expert rows: y[j][c] += the n_cols f32 at wp[j] + off (the bias in the expert's slot).
// grid rows.
extern "C" __global__ void bias_ids(float* y, const unsigned long long* wp, unsigned long long off, int n_cols) {
    const float* b = (const float*)(wp[blockIdx.x] + off);
    float* yr = y + (size_t)blockIdx.x * n_cols;
    for (int c = threadIdx.x; c < n_cols; c += blockDim.x) yr[c] += b[c];
}

// x[t] += sum_{j in off[t]..off[t+1]} w[j] * d[rows[j]]: one token per block (CSR lists, in
// expert order). Called once per expert wave; a token with no rows in the wave gets += 0.
extern "C" __global__ void moe_combine(float* x, const float* d, const int* off, const int* rows,
                                       const float* w, int n) {
    const int t = blockIdx.x, j0 = off[t], j1 = off[t + 1];
    if (j0 == j1) return; // no rows in this pass: x += 0 would read and write the row for nothing
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = 0.0f;
        for (int j = j0; j < j1; j++) acc += w[j] * d[(size_t)rows[j] * n + i];
        x[(size_t)t * n + i] += acc;
    }
}

// ---- qwen35moe (Gated DeltaNet + gated attention; src/qwen35.rs is the reference) ----

// Causal depthwise conv + SiLU over n tokens of one sequence. in: n rows `in_stride` apart (the
// first ch floats of each are the raw qkv); state: the previous kc - 1 raw rows, [k][ch]; w: [ch][kc].
// out: n x ch. grid ch / 256, block 256, one channel per thread.
// persist 0: leave the state as it was (MTP verify rows, replayed once accepted).
extern "C" __global__ void ssm_conv(float* out, const float* in, int in_stride, float* state,
                                    const float* w, int ch, int n, int kc, int persist) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float hist[8], wc[8];
    for (int k = 0; k < kc; k++) wc[k] = w[c * kc + k];
    for (int k = 0; k < kc - 1; k++) hist[k] = state[k * ch + c];
    for (int t = 0; t < n; t++) {
        const float x = in[(size_t)t * in_stride + c];
        float s = x * wc[kc - 1];
        for (int k = 0; k < kc - 1; k++) s += hist[k] * wc[k];
        out[(size_t)t * ch + c] = s / (1.0f + expf(-s));
        for (int k = 0; k < kc - 2; k++) hist[k] = hist[k + 1];
        hist[kc - 2] = x;
    }
    if (persist)
        for (int k = 0; k < kc - 1; k++) state[k * ch + c] = hist[k];
}

// ssm_conv for prefill (n >= 5; same arithmetic and order, bit-identical): one thread per (token,
// channel) instead of one per channel walking all n tokens, so a 256-token chunk fills the GPU.
// Leaves the state alone; ssm_conv_state shifts it afterwards (blocks here still read it).
// grid (ch / 256, n), block 256.
extern "C" __global__ void ssm_conv_t(float* out, const float* in, int in_stride, const float* state,
                                      const float* w, int ch, int kc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch) return;
    const float* wc = w + c * kc;
    float s = in[(size_t)t * in_stride + c] * wc[kc - 1];
    for (int k = 0; k < kc - 1; k++) {
        const int tk = t - (kc - 1) + k;
        s += (tk >= 0 ? in[(size_t)tk * in_stride + c] : state[(tk + kc - 1) * ch + c]) * wc[k];
    }
    out[(size_t)t * ch + c] = s / (1.0f + expf(-s));
}

// The conv state after n raw rows: the last kc - 1 rows of [state; in]. grid ch / 256, block 256.
extern "C" __global__ void ssm_conv_state(const float* in, int in_stride, float* state, int ch, int n, int kc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    for (int k = 0; k < kc - 1; k++) {  // reads row k + n, ahead of the writes when n < kc - 1
        const int tk = n - (kc - 1) + k;
        state[k * ch + c] = tk >= 0 ? in[(size_t)tk * in_stride + c] : state[(k + n) * ch + c];
    }
}

// x / sqrt(sum x^2 + eps) of the first `heads` d-wide pieces of rows `stride` apart.
// grid n * heads, block d.
extern "C" __global__ void l2norm_heads(float* x, int stride, int heads, int d, float eps) {
    float* r = x + (size_t)(blockIdx.x / heads) * stride + (blockIdx.x % heads) * d;
    const float v = r[threadIdx.x];
    r[threadIdx.x] = v / sqrtf(block_sum(v * v) + eps);
}

// Gated delta rule over n tokens of one sequence. c: conv rows (ch wide) [q (nk x 128) | k | v
// (nv x 128)], q/k L2-normed; raw beta / alpha at dn + t * dn_stride + {beta_off, alpha_off} + h.
// state: nv x 128 x 128, row j of head h = S[:, j] (ggml's transposed layout). Each warp owns
// GD_R rows j (lane owns i = lane + 32 m): S[:, j] *= exp(g); d = (v[j] - S[:, j].k) beta;
// S[:, j] += d k; out[t][h][j] = S[:, j].q / sqrt(128). Rows are independent, so a warp never
// syncs; its rows share the q / k loads and the gate math, and their chains interleave.
// V head h reads k head h % nk, or h / rep when rep > 0 (qwen3next's grouped heads).
// grid (128 / (4 GD_R), nv), block 128.
#define GD_R 8
extern "C" __global__ void gated_delta(const float* c, int ch, const float* dn, int dn_stride,
                                       int beta_off, int alpha_off, const float* dt, const float* a,
                                       float* state, float* out, int out_stride, int nk, int nv, int n, int rep, int persist, float kda) {
    const int lane = threadIdx.x & 31, j0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * GD_R, h = blockIdx.y, kh = rep ? h / rep : h % nk;
    float* rows = state + ((size_t)h * 128 + j0) * 128;
    float m[GD_R][4];
#pragma unroll
    for (int r = 0; r < GD_R; r++)
#pragma unroll
        for (int i = 0; i < 4; i++) m[r][i] = rows[r * 128 + lane + 32 * i];
    // Token t + 1's inputs load while token t computes (the loop is latency-bound).
    float nkv[4], nqv[4], nvv[GD_R], nal, nbe, nal4[4], dtc[4];
    auto load = [&](int t) {
        const float* ct = c + (size_t)t * ch;
        const float *q = ct + kh * 128, *k = ct + (nk + kh) * 128, *v = ct + (2 * nk + h) * 128 + j0;
#pragma unroll
        for (int i = 0; i < 4; i++) { nkv[i] = k[lane + 32 * i]; nqv[i] = q[lane + 32 * i]; }
#pragma unroll
        for (int r = 0; r < GD_R; r++) nvv[r] = v[r];
        const float* dr = dn + (size_t)t * dn_stride;
        nal = dr[alpha_off + h];
        nbe = dr[beta_off + h];
        if (kda != 0.0f)
#pragma unroll
            for (int i = 0; i < 4; i++) nal4[i] = dr[alpha_off + h * 128 + lane + 32 * i];
    };
    // KDA (kda = the gate's lower bound): alpha and dt per channel, the decay per key element i.
    const float dth = kda != 0.0f ? 0.0f : dt[h], ah = a[h];
    if (kda != 0.0f)
#pragma unroll
        for (int i = 0; i < 4; i++) dtc[i] = dt[h * 128 + lane + 32 * i];
    if (n > 0) load(0);
    for (int t = 0; t < n; t++) {
        float kv[4], qv[4], v[GD_R], s[GD_R] = {};
#pragma unroll
        for (int i = 0; i < 4; i++) { kv[i] = nkv[i]; qv[i] = nqv[i]; }
#pragma unroll
        for (int r = 0; r < GD_R; r++) v[r] = nvv[r];
        const float x = nal + dth;
        const float decay = expf((x > 20.0f ? x : log1pf(expf(x))) * ah);
        float dec[4];
#pragma unroll
        for (int i = 0; i < 4; i++) dec[i] = kda != 0.0f ? expf(kda / (1.0f + expf(-(nal4[i] + dtc[i]) * ah))) : decay;
        const float b = 1.0f / (1.0f + expf(-nbe));
        if (t + 1 < n) load(t + 1);
#pragma unroll
        for (int r = 0; r < GD_R; r++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                m[r][i] *= dec[i];
                s[r] += m[r][i] * kv[i];
            }
#pragma unroll
        for (int r = 0; r < GD_R; r++) s[r] = warp_sum(s[r]);
        float o[GD_R] = {};
#pragma unroll
        for (int r = 0; r < GD_R; r++) {
            const float d = (v[r] - s[r]) * b;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                m[r][i] += d * kv[i];
                o[r] += m[r][i] * qv[i];
            }
        }
#pragma unroll
        for (int r = 0; r < GD_R; r++) o[r] = warp_sum(o[r]);
        if (lane < GD_R) {
            float ol = o[0];
#pragma unroll
            for (int r = 1; r < GD_R; r++) ol = lane == r ? o[r] : ol;
            out[(size_t)t * out_stride + h * 128 + j0 + lane] = ol * 0.08838834764831845f;  // 1/sqrt(128)
        }
    }
    if (!persist) return;
#pragma unroll
    for (int r = 0; r < GD_R; r++)
#pragma unroll
        for (int i = 0; i < 4; i++) rows[r * 128 + lane + 32 * i] = m[r][i];
}

// gated_delta for prefill (n >= 5; same arguments, bit-identical results). The loop above waits on
// global loads; here the block's q, k, v and gates come through shared memory in GDT_T-token
// chunks, double-buffered with cp.async. Lanes go in groups of 8 per 4 rows: lane class l owns
// gated_delta's lanes L = l + 8 b (b < 4), so warp_sum's xor 16 and 8 run in registers in the
// same order and xor 4, 2, 1 are shuffles; k / q loads are shared by the thread's 4 rows. q / k
// sit permuted at l * GDT_LS + 4 b + mm. Bonsai's 5K-token prefill: 537 -> ~260 ms.
// grid (2, nv), block 128, dynamic smem 2 * GDT_T * (2 * GDT_KS + 68) * 4 bytes.
#define GDT_T 8
#define GDT_LS 20
#define GDT_KS (8 * GDT_LS)
extern "C" __global__ void __launch_bounds__(128) gated_delta_t(const float* c, int ch, const float* dn, int dn_stride,
                                                                      int beta_off, int alpha_off, const float* dt, const float* a,
                                                                      float* state, float* out, int out_stride, int nk, int nv, int n, int rep, int persist, float kda) {
    // KDA: + per-channel decays at DEC, permuted as q / k (dynamic smem 2 * T * (3 KS + 68) floats).
    constexpr int T = GDT_T, R = 4, COLS = 64, DEC = T * (2 * GDT_KS + COLS + 4);
    const int BUF = DEC + (kda != 0.0f ? T * GDT_KS : 0);
    extern __shared__ float4 sm4[];
    float* sm = (float*)sm4;
    const int tid = threadIdx.x, lane = tid & 31, l = lane & 7, rg = lane >> 3;
    const int jl0 = ((tid >> 5) * 4 + rg) * R, j0 = blockIdx.x * COLS, h = blockIdx.y, kh = rep ? h / rep : h % nk;
    float4 m[R][4];  // m[r][b] = row j0 + jl0 + r, elements l + 8 b + 32 {0, 1, 2, 3}
#pragma unroll
    for (int r = 0; r < R; r++) {
        const float* row = state + ((size_t)h * 128 + j0 + jl0 + r) * 128 + l;
#pragma unroll
        for (int b = 0; b < 4; b++) m[r][b] = make_float4(row[8 * b], row[8 * b + 32], row[8 * b + 64], row[8 * b + 96]);
    }
    const float dth = dt[h], ah = a[h];
    auto issue = [&](int ci) {
        float* bf = sm + (ci & 1) * BUF;
        const int t0 = ci * T;
        for (int x = tid; x < T * 256; x += 128) {
            const int which = x / (T * 128), r = x % (T * 128), tt = r >> 7, i = r & 127, t = min(t0 + tt, n - 1);
            const int p = (i & 7) * GDT_LS + 4 * ((i & 31) >> 3) + (i >> 5);
            cp4(bf + which * T * GDT_KS + tt * GDT_KS + p, c + (size_t)t * ch + (which ? nk + kh : kh) * 128 + i, t0 + tt < n ? 4 : 0);
        }
        for (int x = tid; x < T * COLS / 4; x += 128) {
            const int tt = x / (COLS / 4), c4 = x % (COLS / 4), t = min(t0 + tt, n - 1);
            cp16(bf + 2 * GDT_KS * T + tt * COLS + c4 * 4, c + (size_t)t * ch + (2 * nk + h) * 128 + j0 + c4 * 4, t0 + tt < n ? 16 : 0);
        }
        if (tid < 2 * T) {
            const int tt = tid % T, t = min(t0 + tt, n - 1);
            cp4(bf + (2 * GDT_KS + COLS) * T + tid, dn + (size_t)t * dn_stride + (tid < T ? alpha_off : beta_off) + h, t0 + tt < n ? 4 : 0);
        }
        if (kda != 0.0f)
            for (int x = tid; x < T * 128; x += 128) {
                const int tt = x >> 7, i = x & 127, t = min(t0 + tt, n - 1);
                cp4(bf + DEC + tt * GDT_KS + (i & 7) * GDT_LS + 4 * ((i & 31) >> 3) + (i >> 5), dn + (size_t)t * dn_stride + alpha_off + h * 128 + i, t0 + tt < n ? 4 : 0);
            }
        cp_commit();
    };
    const int nch = (n + T - 1) / T;
    if (nch > 0) issue(0);
    for (int ci = 0; ci < nch; ci++) {
        if (ci + 1 < nch) issue(ci + 1);
        else cp_commit();
        cp_wait1();
        __syncthreads();
        float* bf = sm + (ci & 1) * BUF;
        float* gt = bf + (2 * GDT_KS + COLS) * T;
        if (kda != 0.0f)  // gated_delta's KDA decay, same expression
            for (int x = tid; x < T * 128; x += 128) {
                const int tt = x >> 7, i = x & 127;
                float* d = bf + DEC + tt * GDT_KS + (i & 7) * GDT_LS + 4 * ((i & 31) >> 3) + (i >> 5);
                *d = expf(kda / (1.0f + expf(-(*d + dt[h * 128 + i]) * ah)));
            }
        if (tid < T) {  // gated_delta's gate math, same expressions
            const float x = gt[tid] + dth;
            const float decay = expf((x > 20.0f ? x : log1pf(expf(x))) * ah);
            const float bb = 1.0f / (1.0f + expf(-gt[T + tid]));
            gt[tid] = decay;
            gt[T + tid] = bb;
        }
        __syncthreads();
        const int tn = min(T, n - ci * T);
        for (int tt = 0; tt < tn; tt++) {
            float4 k4[4], q4[4];
#pragma unroll
            for (int b = 0; b < 4; b++) {
                k4[b] = *(const float4*)(bf + T * GDT_KS + tt * GDT_KS + l * GDT_LS + 4 * b);
                q4[b] = *(const float4*)(bf + tt * GDT_KS + l * GDT_LS + 4 * b);
            }
            const float decay = gt[tt], bb = gt[T + tt];
            float4 d4[4];
#pragma unroll
            for (int b = 0; b < 4; b++)
                d4[b] = kda != 0.0f ? *(const float4*)(bf + DEC + tt * GDT_KS + l * GDT_LS + 4 * b) : make_float4(decay, decay, decay, decay);
            float s[R];
#pragma unroll
            for (int r = 0; r < R; r++) {
                float p[4];
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    m[r][b].x *= d4[b].x; m[r][b].y *= d4[b].y; m[r][b].z *= d4[b].z; m[r][b].w *= d4[b].w;
                    float x = 0.0f;
                    x += m[r][b].x * k4[b].x; x += m[r][b].y * k4[b].y; x += m[r][b].z * k4[b].z; x += m[r][b].w * k4[b].w;
                    p[b] = x;
                }
                s[r] = (p[0] + p[2]) + (p[1] + p[3]);
            }
#pragma unroll
            for (int o = 4; o; o >>= 1)
#pragma unroll
                for (int r = 0; r < R; r++) s[r] += __shfl_xor_sync(0xffffffff, s[r], o);
            float ov[R];
#pragma unroll
            for (int r = 0; r < R; r++) {
                const float d = (bf[2 * GDT_KS * T + tt * COLS + jl0 + r] - s[r]) * bb;
                float p[4];
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    m[r][b].x += d * k4[b].x; m[r][b].y += d * k4[b].y; m[r][b].z += d * k4[b].z; m[r][b].w += d * k4[b].w;
                    float x = 0.0f;
                    x += m[r][b].x * q4[b].x; x += m[r][b].y * q4[b].y; x += m[r][b].z * q4[b].z; x += m[r][b].w * q4[b].w;
                    p[b] = x;
                }
                ov[r] = (p[0] + p[2]) + (p[1] + p[3]);
            }
#pragma unroll
            for (int o = 4; o; o >>= 1)
#pragma unroll
                for (int r = 0; r < R; r++) ov[r] += __shfl_xor_sync(0xffffffff, ov[r], o);
            if (l < R) {
                float o = ov[0];
#pragma unroll
                for (int r = 1; r < R; r++) o = l == r ? ov[r] : o;
                out[(size_t)(ci * T + tt) * out_stride + h * 128 + j0 + jl0 + l] = o * 0.08838834764831845f;  // 1/sqrt(128)
            }
        }
        __syncthreads();
    }
    if (!persist) return;
#pragma unroll
    for (int r = 0; r < R; r++) {
        float* row = state + ((size_t)h * 128 + j0 + jl0 + r) * 128 + l;
#pragma unroll
        for (int b = 0; b < 4; b++) { row[8 * b] = m[r][b].x; row[8 * b + 32] = m[r][b].y; row[8 * b + 64] = m[r][b].z; row[8 * b + 96] = m[r][b].w; }
    }
}

// x (rows of heads x d) = rmsnorm(x, w) * silu(z) (sig: sigmoid(z), qwen4exp) per d-wide head;
// z rows `z_stride` apart. grid n * heads, block d.
extern "C" __global__ void gated_rmsnorm(float* x, const float* z, int z_stride, const float* w,
                                         int heads, int d, float eps, int sig) {
    float* r = x + (size_t)blockIdx.x * d;
    const float zv = z[(size_t)(blockIdx.x / heads) * z_stride + (blockIdx.x % heads) * d + threadIdx.x];
    const float v = r[threadIdx.x];
    const float sc = 1.0f / sqrtf(block_sum(v * v) / d + eps);
    // silu keeps its original association: qwen35 gates sit at their floor.
    r[threadIdx.x] = sig ? v * sc * w[threadIdx.x] / (1.0f + expf(-zv)) : v * sc * w[threadIdx.x] * zv / (1.0f + expf(-zv));
}

// src rows of heads x [q (hd) | gate (hd)] -> q and gate, each heads x hd. grid n * heads, block hd.
extern "C" __global__ void split_qgate(float* q, float* gate, const float* src, int hd) {
    const size_t b = blockIdx.x, i = threadIdx.x;
    q[b * hd + i] = src[b * 2 * hd + i];
    gate[b * hd + i] = src[b * 2 * hd + hd + i];
}

extern "C" __global__ void mul_sigmoid(float* x, const float* g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] /= 1.0f + expf(-g[i]);
}

// x (rows of d-wide heads) *= sigmoid(g[head]): bailingmoe3's MLA output gate.
extern "C" __global__ void mul_sigmoid_heads(float* x, const float* g, int d, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] /= 1.0f + expf(-g[i / d]);
}

// Shared-expert gate: o row *= sigmoid(sg . h row). grid n, block 256.
extern "C" __global__ void sigmoid_dot_scale(float* o, const float* h, const float* sg, int e) {
    float* orow = o + (size_t)blockIdx.x * e;
    const float* hrow = h + (size_t)blockIdx.x * e;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) acc += hrow[i] * sg[i];
    const float s = 1.0f / (1.0f + expf(-block_sum(acc)));
    for (int i = threadIdx.x; i < e; i += blockDim.x) orow[i] *= s;
}

// ---- nemotron_h (Nemotron 3.5 Bolt): Mamba-2 layers, relu² FFNs (src/nemotron_gpu.rs) ----

// x *= s. grid ceil(n / 256), block 256.
extern "C" __global__ void scale_inplace(float* x, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// relu(x)^2 in place. grid ceil(n / 256), block 256.
extern "C" __global__ void relu2(float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float v = fmaxf(x[i], 0.0f); x[i] = v * v; }
}

// Mamba-2 causal depthwise conv (kc taps) + bias + SiLU over n tokens of one sequence, as ssm_conv
// plus the bias: in rows `in_stride` apart (ch floats each), state [kc - 1][ch] raw rows, w
// [ch][kc]. out: n x ch. grid ceil(ch / 256), block 256, one channel per thread.
extern "C" __global__ void mamba_conv(float* out, const float* in, int in_stride, float* state,
                                      const float* w, const float* b, int ch, int n, int kc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float hist[8], wc[8];
    for (int k = 0; k < kc; k++) wc[k] = w[c * kc + k];
    for (int k = 0; k < kc - 1; k++) hist[k] = state[k * ch + c];
    const float bc = b[c];
    for (int t = 0; t < n; t++) {
        const float x = in[(size_t)t * in_stride + c];
        float s = bc;
        for (int k = 0; k < kc - 1; k++) s += wc[k] * hist[k];
        s += wc[kc - 1] * x;
        out[(size_t)t * ch + c] = s / (1.0f + expf(-s));
        for (int k = 0; k < kc - 2; k++) hist[k] = hist[k + 1];
        hist[kc - 2] = x;
    }
    for (int k = 0; k < kc - 1; k++) state[k * ch + c] = hist[k];
}

// Mamba-2 selective scan (llama.cpp ssm_scan, d_state 128), n tokens: one warp per (head h,
// channel i) row, lane holding state j = lane + 32 m (m < 4). c: conv output rows [x | B | C]
// (ch wide); dt: raw dt rows `dt_stride` apart; s: state [nh * hd][128]. y = C.s + D x.
// grid ceil(nh * hd / 8), block 256.
extern "C" __global__ void mamba_scan(float* y, const float* c, int ch, const float* dt, int dt_stride,
                                      const float* dt_b, const float* A, const float* D, float* s,
                                      int nh, int hd, int ng, int n) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int di = nh * hd;
    if (row >= di) return;
    const int h = row / hd, g = h / (nh / ng);
    float st[4];
    float* sp = s + (size_t)row * 128;
#pragma unroll
    for (int m = 0; m < 4; m++) st[m] = sp[lane + 32 * m];
    const float a = A[h], dd = D[h], db = dt_b[h];
    for (int t = 0; t < n; t++) {
        const float* ct = c + (size_t)t * ch;
        const float v = dt[(size_t)t * dt_stride + h] + db;
        const float spv = v > 20.0f ? v : log1pf(expf(v));
        const float da = expf(spv * a), x = ct[row], xdt = x * spv;
        const float* B = ct + di + g * 128;
        const float* C = ct + di + ng * 128 + g * 128;
        float acc = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int j = lane + 32 * m;
            st[m] = st[m] * da + B[j] * xdt;
            acc += st[m] * C[j];
        }
        acc = warp_sum(acc);
        if (lane == 0) y[(size_t)t * di + row] = acc + x * dd;
    }
#pragma unroll
    for (int m = 0; m < 4; m++) sp[lane + 32 * m] = st[m];
}

// mamba_scan for prefill: 32-token tiles. Lane l computes token t0 + l's softplus dt, decay and
// x dt (broadcast by shuffle); each lane keeps its partial C.s for all 32 tokens, and one
// transpose butterfly (31 shuffles, not 5 per token) leaves token t0 + l's sum on lane l.
// Same arguments and grid as mamba_scan.
extern "C" __global__ void mamba_scan32(float* y, const float* c, int ch, const float* dt, int dt_stride,
                                        const float* dt_b, const float* A, const float* D, float* s,
                                        int nh, int hd, int ng, int n) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int di = nh * hd;
    if (row >= di) return;
    const int h = row / hd, g = h / (nh / ng);
    float st[4];
    float* sp = s + (size_t)row * 128;
#pragma unroll
    for (int m = 0; m < 4; m++) st[m] = sp[lane + 32 * m];
    const float a = A[h], dd = D[h], db = dt_b[h];
    for (int t0 = 0; t0 < n; t0 += 32) {
        const int tl = t0 + lane;
        // Past n: decay 1, input 0, so the state holds (branch-free tile, loads clamped to n - 1).
        float da_l = 1.0f, xdt_l = 0.0f, x_l = 0.0f;
        if (tl < n) {
            const float v = dt[(size_t)tl * dt_stride + h] + db;
            const float spv = v > 20.0f ? v : log1pf(expf(v));
            x_l = c[(size_t)tl * ch + row];
            da_l = expf(spv * a);
            xdt_l = x_l * spv;
        }
        float part[32];
#pragma unroll
        for (int k = 0; k < 32; k++) {
            const float da = __shfl_sync(0xffffffffu, da_l, k), xdt = __shfl_sync(0xffffffffu, xdt_l, k);
            const float* ct = c + (size_t)min(t0 + k, n - 1) * ch;
            const float* B = ct + di + g * 128;
            const float* C = ct + di + ng * 128 + g * 128;
            part[k] = 0.0f;
#pragma unroll
            for (int m = 0; m < 4; m++) {
                const int j = lane + 32 * m;
                st[m] = st[m] * da + B[j] * xdt;
                part[k] += st[m] * C[j];
            }
        }
#pragma unroll
        for (int w = 16; w >= 1; w >>= 1) {
            const bool up = lane & w;
#pragma unroll
            for (int i = 0; i < w; i++) {
                const float send = up ? part[i] : part[i + w], keep = up ? part[i + w] : part[i];
                part[i] = keep + __shfl_xor_sync(0xffffffffu, send, w);
            }
        }
        if (tl < n) y[(size_t)tl * di + row] = part[0] + x_l * dd;
    }
#pragma unroll
    for (int m = 0; m < 4; m++) sp[lane + 32 * m] = st[m];
}

// y *= silu(z), then RMS norm over each group of gs times w. y rows di wide, z rows z_stride
// apart. grid (n * di / gs), block 256.
extern "C" __global__ void mamba_gate_norm(float* y, const float* z, int z_stride, const float* w,
                                           int di, int gs, float eps) {
    const int gi = blockIdx.x, t = gi / (di / gs), o = gi % (di / gs) * gs;
    float* yr = y + (size_t)t * di + o;
    const float* zr = z + (size_t)t * z_stride + o;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < gs; i += blockDim.x) {
        const float v = yr[i] * (zr[i] / (1.0f + expf(-zr[i])));
        yr[i] = v;
        ss += v * v;
    }
    const float r = rsqrtf(block_sum(ss) / gs + eps);
    for (int i = threadIdx.x; i < gs; i += blockDim.x) yr[i] = yr[i] * r * w[o + i];
}

// ---- qwen4exp (Qwen4): 4 hyper-connection streams per token, the PLE engram ----

// Per-stream RMS norm: row r of the T x 4 rows of n takes gamma w[(r % 4) * n ..]. grid T * 4.
extern "C" __global__ void rmsnorm_hc(float* y, const float* x, const float* w, int n, float eps) {
    const size_t r = blockIdx.x;
    rmsnorm_row(y + r * n, x + r * n, w + (r & 3) * n, n, eps);
}

// Mix rows li (T x ld, ld = low [+ 4 inject]), all / 4: lo = silu(li[..low]), inj = li[low..].
// grid T, block 256.
// split: the 4 inject rows were written to inj by their own matmul (li holds the low rows alone).
extern "C" __global__ void hc_lo(float* lo, float* inj, const float* li, int ld, int low, int split) {
    const size_t t = blockIdx.x;
    for (int i = threadIdx.x; i < ld; i += blockDim.x) {
        const float v = li[t * ld + i] / 4.0f;
        if (i < low) lo[t * low + i] = v / (1.0f + expf(-v));
        else inj[t * 4 + i - low] = v;
    }
    if (split && threadIdx.x < 4) inj[t * 4 + threadIdx.x] /= 4.0f;
}

// Block input h[t] = sum_s xn[t][s] * sigmoid(g[t][s]) / 4. grid (ceil(n / 256), T), block 256.
extern "C" __global__ void hc_gate(float* h, const float* xn, const float* g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t t = blockIdx.y;
    float acc = 0.0f;
    for (int s = 0; s < 4; s++) {
        const size_t j = (t * 4 + s) * n + i;
        acc += xn[j] / (1.0f + expf(-g[j])) / 4.0f;
    }
    h[t * n + i] = acc;
}

// x[t][s] += 2 sigmoid(inj[t][s]) o[t]. grid (ceil(n / 256), T * 4), block 256.
extern "C" __global__ void hc_combine(float* x, const float* o, const float* inj, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t r = blockIdx.y;
    x[r * n + i] += 2.0f / (1.0f + expf(-inj[r])) * o[(r >> 2) * n + i];
}

// Engram gate per (token, stream) row r: s = key[r] . query[r] / sqrt(n),
// out[r] = value[r / 4] * sigmoid(sign(s) sqrt(max(|s|, 1e-6))). grid T * 4, block 256.
extern "C" __global__ void ple_gate(float* out, const float* key, const float* query, const float* value, int n) {
    const size_t r = blockIdx.x;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) acc += key[r * n + i] * query[r * n + i];
    const float s = block_sum(acc) / sqrtf((float)n);
    const float sg = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
    const float g = 1.0f / (1.0f + expf(-sg * sqrtf(fmaxf(fabsf(s), 1e-6f))));
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[r * n + i] = value[(r >> 2) * n + i] * g;
}

// Engram conv over buf = [state (hist = (kern - 1) * dil rows) | nrm (rows)], ch channels:
// x[t][c] += gated[t][c] + silu(sum_k w[c * kern + k] * buf[t + k * dil][c]). grid (ceil(ch / 256), rows).
extern "C" __global__ void ple_conv(float* x, const float* gated, const float* nrm, const float* state,
                                    const float* w, int ch, int kern, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int t = blockIdx.y, hist = (kern - 1) * dil;
    float v = 0.0f;
    for (int k = 0; k < kern; k++) {
        const int j = t + k * dil;
        v += w[c * kern + k] * (j < hist ? state[(size_t)j * ch + c] : nrm[(size_t)(j - hist) * ch + c]);
    }
    const size_t o = (size_t)t * ch + c;
    x[o] += gated[o] + v / (1.0f + expf(-v));
}

// state = the last hist rows of [state | nrm (rows)], in place. grid ceil(ch / 256), block 256.
extern "C" __global__ void ple_conv_state(float* state, const float* nrm, int ch, int rows, int hist) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    for (int j = 0; j < hist; j++) {
        const int src = j + rows;
        state[(size_t)j * ch + c] = src < hist ? state[(size_t)src * ch + c] : nrm[(size_t)(src - hist) * ch + c];
    }
}

// Fuego CUDA Graph + __dp4a 4-bit Dynamic MoE Inference Engine
// Captures ALL 40 layers (Conv + GQA Attention + Dense + 38x Indirect 4-Expert MoE + LM Head + Argmax)
// into a SINGLE cudaGraphExec_t -> eliminates 300+ WDDM kernel launches & 38x sync stalls!

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define EXPORT extern "C" __declspec(dllexport)
#define FSEEK64 _fseeki64
#else
#define EXPORT extern "C"
#define FSEEK64 fseeko
#endif

static const int GROUP_SIZE = 32;
static const int MAX_LAYERS = 64;
static const int MAX_EXPERTS = 128;
static const int MAX_SLOTS = 1536;
static const int MAX_RAM_SLOTS = 2432;
static const int MAX_BATCH = 6;

struct ExpertDevicePtrs {
    uint8_t* w1_p; half* w1_s;
    uint8_t* w2_p; half* w2_s;
    uint8_t* w3_p; half* w3_s;
};

// Group-32 Q8 activation quantization: 1 warp (32 threads) = 1 group of 32 floats!
// Zero cross-lane pair shuffling needed for max, 1 float per thread -> higher precision & faster!
__device__ __forceinline__ void quantize_x_to_smem_q8(
    const float* __restrict__ x,
    int32_t* __restrict__ s_xq,
    float* __restrict__ s_xs,
    int in_f
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    int n_groups = in_f >> 5; // in_f / 32

    for (int g = warp_id; g < n_groups; g += n_warps) {
        float v = x[(g << 5) + lane];
        float mx = fabsf(v);
        for (int off = 16; off > 0; off >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
        float xs = (mx > 1e-8f) ? (mx / 127.0f) : 0.0f;
        float inv = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
        if (lane == 0) s_xs[g] = xs;

        uint32_t q = (uint8_t)(int8_t)__float2int_rn(v * inv);
        // Pack 4 consecutive lanes into 1 int32 via warp shuffles
        uint32_t q1 = __shfl_down_sync(0xffffffff, q, 1);
        uint32_t q2 = __shfl_down_sync(0xffffffff, q, 2);
        uint32_t q3 = __shfl_down_sync(0xffffffff, q, 3);
        if ((lane & 3) == 0) {
            s_xq[(g << 3) + (lane >> 2)] = (int32_t)(q | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void quantize_x_to_smem_q8_g64(
    const float* __restrict__ x,
    int32_t* __restrict__ s_xq,
    float* __restrict__ s_xs,
    float* __restrict__ s_xsum,
    int in_f
) {
    int n_groups = in_f >> 6;
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, num_warps = blockDim.x >> 5;
    int8_t* s_xb = reinterpret_cast<int8_t*>(s_xq);
    for (int g = warp_id; g < n_groups; g += num_warps) {
        const float* gx = x + (g << 6);
        float v0 = gx[lane], v1 = gx[lane + 32];
        float amax = fmaxf(fabsf(v0), fabsf(v1));
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        float xs = (amax < 1e-12f) ? 1e-12f : (amax / 127.0f);
        float inv = 127.0f / ((amax < 1e-12f) ? 1e-12f : amax);
        int q0 = __float2int_rn(v0 * inv), q1 = __float2int_rn(v1 * inv);
        int32_t sum_q = q0 + q1;
        for (int off = 16; off > 0; off >>= 1)
            sum_q += __shfl_xor_sync(0xffffffff, sum_q, off);
        if (lane == 0) { s_xs[g] = xs; s_xsum[g] = (float)sum_q * xs; }
        int i0 = lane, i1 = lane + 32;
        int p0 = (i0 & ~15) + ((i0 & 3) << 2) + ((i0 >> 2) & 3);
        int p1 = (i1 & ~15) + ((i1 & 3) << 2) + ((i1 >> 2) & 3);
        s_xb[(g << 6) + p0] = (int8_t)q0;
        s_xb[(g << 6) + p1] = (int8_t)q1;
    }
    __syncthreads();
}

__global__ void rmsnorm_kernel(float* __restrict__ out, const float* __restrict__ x,
                               const half* __restrict__ w, int dim, float eps) {
    __shared__ float s_sum[32];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        ss += __shfl_down_sync(0xffffffff, ss, offset);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        int nwarps = blockDim.x >> 5;
        float val = (tid < nwarps) ? s_sum[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            val += __shfl_down_sync(0xffffffff, val, offset);
        if (tid == 0) s_sum[0] = rsqrtf(val / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = s_sum[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        out[i] = x[i] * inv_rms * __half2float(w[i]);
    }
}

template <int ADD_SCALED, int MAX_IN>
__global__ void dp4a_q4_gemv_kernel(
    float* __restrict__ y,
    const float* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const half* __restrict__ scales,
    int out_f,
    int in_f,
    float alpha
) {
    __shared__ int32_t s_xq[MAX_IN / 4];
    __shared__ float   s_xs[MAX_IN / 32];
    quantize_x_to_smem_q8(x, s_xq, s_xs, in_f);

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= out_f) return;

    int half_in = in_f >> 1;
    int n_groups = in_f >> 5;
    const uint4* row_p128 = reinterpret_cast<const uint4*>(packed + (size_t)row * half_in);
    const half* row_s = scales + (size_t)row * n_groups;

    float acc = 0.0f;
    int n_u128 = half_in >> 4;
    for (int idx = lane; idx < n_u128; idx += 32) {
        uint4 p4 = __ldg(&row_p128[idx]);
        float s = __half2float(__ldg(&row_s[idx])) * s_xs[idx];
        const int32_t* xq = s_xq + (idx << 3);

        uint32_t words[4] = {p4.x, p4.y, p4.z, p4.w};
        int32_t idot = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t pw = words[w];
            idot = __dp4a((int32_t)__vsub4(pw & 0x0F0F0F0Fu, 0x08080808u), xq[w * 2], idot);
            idot = __dp4a((int32_t)__vsub4((pw >> 4) & 0x0F0F0F0Fu, 0x08080808u), xq[w * 2 + 1], idot);
        }
        acc = fmaf((float)idot, s, acc);
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, offset);

    if (lane == 0) {
        if (ADD_SCALED) y[row] += acc * alpha;
        else y[row] = acc;
    }
}

// Fused QKV projection in ONE kernel launch (replaces 3 separate q/k/v GEMV launches + 2 Q8 quantizations)
__global__ void dp4a_qkv_fused_kernel(
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    const float* __restrict__ x,
    const uint8_t* __restrict__ qp, const half* __restrict__ qs,
    const uint8_t* __restrict__ kp, const half* __restrict__ ks,
    const uint8_t* __restrict__ vp, const half* __restrict__ vs,
    int q_out_f, int kv_out_f, int in_f
) {
    __shared__ int32_t s_xq[2048 / 4];
    __shared__ float   s_xs[2048 / 32];
    quantize_x_to_smem_q8(x, s_xq, s_xs, in_f);

    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int grow = blockIdx.x * (blockDim.x >> 5) + warp_id;
    int total_rows = q_out_f + 2 * kv_out_f;
    if (grow >= total_rows) return;

    const uint8_t* p; const half* s_ptr; float* y; int row;
    if (grow < q_out_f) {
        row = grow; p = qp; s_ptr = qs; y = q_out;
    } else if (grow < q_out_f + kv_out_f) {
        row = grow - q_out_f; p = kp; s_ptr = ks; y = k_out;
    } else {
        row = grow - q_out_f - kv_out_f; p = vp; s_ptr = vs; y = v_out;
    }

    int half_in = in_f >> 1, n_groups = in_f >> 5, n_u128 = half_in >> 4;
    const uint4* row_p128 = reinterpret_cast<const uint4*>(p + (size_t)row * half_in);
    const half* row_s = s_ptr + (size_t)row * n_groups;

    float acc = 0.0f;
    for (int idx = lane; idx < n_u128; idx += 32) {
        uint4 p4 = __ldg(&row_p128[idx]);
        float sc = __half2float(__ldg(&row_s[idx])) * s_xs[idx];
        const int32_t* xq = s_xq + (idx << 3);
        uint32_t words[4] = {p4.x, p4.y, p4.z, p4.w};
        int32_t idot = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t pw = words[w];
            idot = __dp4a((int32_t)__vsub4(pw & 0x0F0F0F0Fu, 0x08080808u), xq[w * 2], idot);
            idot = __dp4a((int32_t)__vsub4((pw >> 4) & 0x0F0F0F0Fu, 0x08080808u), xq[w * 2 + 1], idot);
        }
        acc = fmaf((float)idot, sc, acc);
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    if (lane == 0) y[row] = acc;
}

__global__ void dp4a_dense_up_gate_silu_kernel(
    float* __restrict__ h_out,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w1_p, const half* __restrict__ w1_s,
    const uint8_t* __restrict__ w3_p, const half* __restrict__ w3_s,
    int out_f, int in_f
) {
    __shared__ int32_t s_xq[2048 / 4];
    __shared__ float   s_xs[2048 / 32];
    quantize_x_to_smem_q8(x, s_xq, s_xs, in_f);

    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= out_f) return;

    int half_in = in_f >> 1, n_groups = in_f >> 5, n_u128 = half_in >> 4;
    const uint4* r1_p = reinterpret_cast<const uint4*>(w1_p + (size_t)row * half_in);
    const half*  r1_s = w1_s + (size_t)row * n_groups;
    const uint4* r3_p = reinterpret_cast<const uint4*>(w3_p + (size_t)row * half_in);
    const half*  r3_s = w3_s + (size_t)row * n_groups;

    float acc1 = 0.0f, acc3 = 0.0f;
    for (int idx = lane; idx < n_u128; idx += 32) {
        uint4 a4 = __ldg(&r1_p[idx]), b4 = __ldg(&r3_p[idx]);
        float xs = s_xs[idx];
        float sa = __half2float(__ldg(&r1_s[idx])) * xs, sb = __half2float(__ldg(&r3_s[idx])) * xs;
        const int32_t* xq = s_xq + (idx << 3);
        uint32_t wa[4] = {a4.x, a4.y, a4.z, a4.w}, wb[4] = {b4.x, b4.y, b4.z, b4.w};
        int32_t d1 = 0, d3 = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t pa = wa[w], pb = wb[w];
            int32_t x0 = xq[w * 2], x1 = xq[w * 2 + 1];
            d1 = __dp4a((int32_t)__vsub4(pa & 0x0F0F0F0Fu, 0x08080808u), x0, d1);
            d1 = __dp4a((int32_t)__vsub4((pa >> 4) & 0x0F0F0F0Fu, 0x08080808u), x1, d1);
            d3 = __dp4a((int32_t)__vsub4(pb & 0x0F0F0F0Fu, 0x08080808u), x0, d3);
            d3 = __dp4a((int32_t)__vsub4((pb >> 4) & 0x0F0F0F0Fu, 0x08080808u), x1, d3);
        }
        acc1 = fmaf((float)d1, sa, acc1); acc3 = fmaf((float)d3, sb, acc3);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc1 += __shfl_down_sync(0xffffffff, acc1, offset);
        acc3 += __shfl_down_sync(0xffffffff, acc3, offset);
    }
    if (lane == 0) h_out[row] = (acc1 / (1.0f + expf(-acc1))) * acc3;
}

__global__ void dp4a_4experts_up_gate_silu_indirect_kernel(
    float* __restrict__ h_mid,
    const float* __restrict__ x,
    const ExpertDevicePtrs* __restrict__ layer_ptrs,
    const int* __restrict__ d_topk_idx,
    int out_f, int in_f
) {
    __shared__ int32_t s_xq[2048 / 4];
    __shared__ float   s_xs[2048 / 32];
    quantize_x_to_smem_q8(x, s_xq, s_xs, in_f);

    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int global_row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    int exp_k = global_row / out_f, row = global_row - exp_k * out_f;
    if (exp_k >= 4) return;
    int eid = d_topk_idx[exp_k];
    if (eid < 0) return;
    ExpertDevicePtrs ep = layer_ptrs[eid];
    if (!ep.w1_p) return;

    int half_in = in_f >> 1, n_groups = in_f >> 5, n_u128 = half_in >> 4;
    const uint4* r1_p = reinterpret_cast<const uint4*>(ep.w1_p + (size_t)row * half_in);
    const half*  r1_s = ep.w1_s + (size_t)row * n_groups;
    const uint4* r3_p = reinterpret_cast<const uint4*>(ep.w3_p + (size_t)row * half_in);
    const half*  r3_s = ep.w3_s + (size_t)row * n_groups;

    float acc1 = 0.0f, acc3 = 0.0f;
    for (int idx = lane; idx < n_u128; idx += 32) {
        uint4 a4 = __ldg(&r1_p[idx]), b4 = __ldg(&r3_p[idx]);
        float xs = s_xs[idx];
        float sa = __half2float(__ldg(&r1_s[idx])) * xs, sb = __half2float(__ldg(&r3_s[idx])) * xs;
        const int32_t* xq = s_xq + (idx << 3);
        uint32_t wa[4] = {a4.x, a4.y, a4.z, a4.w}, wb[4] = {b4.x, b4.y, b4.z, b4.w};
        int32_t d1 = 0, d3 = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t pa = wa[w], pb = wb[w];
            int32_t x0 = xq[w * 2], x1 = xq[w * 2 + 1];
            d1 = __dp4a((int32_t)__vsub4(pa & 0x0F0F0F0Fu, 0x08080808u), x0, d1);
            d1 = __dp4a((int32_t)__vsub4((pa >> 4) & 0x0F0F0F0Fu, 0x08080808u), x1, d1);
            d3 = __dp4a((int32_t)__vsub4(pb & 0x0F0F0F0Fu, 0x08080808u), x0, d3);
            d3 = __dp4a((int32_t)__vsub4((pb >> 4) & 0x0F0F0F0Fu, 0x08080808u), x1, d3);
        }
        acc1 = fmaf((float)d1, sa, acc1); acc3 = fmaf((float)d3, sb, acc3);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc1 += __shfl_down_sync(0xffffffff, acc1, offset);
        acc3 += __shfl_down_sync(0xffffffff, acc3, offset);
    }
    if (lane == 0) h_mid[exp_k * out_f + row] = (acc1 / (1.0f + expf(-acc1))) * acc3;
}

__global__ void dp4a_4experts_down_add_indirect_kernel(
    float* __restrict__ y,
    const float* __restrict__ h_mid,
    const ExpertDevicePtrs* __restrict__ layer_ptrs,
    const int* __restrict__ d_topk_idx,
    const float* __restrict__ d_alphas,
    int out_f, int in_f
) {
    __shared__ int32_t s_xq[4 * 1536 / 4];
    __shared__ float   s_xs[4 * 1536 / 32];
    quantize_x_to_smem_q8(h_mid, s_xq, s_xs, 4 * in_f);

    int tid = threadIdx.x;
    int subwarp_id = tid >> 4;
    int lane16 = tid & 15;
    int row = blockIdx.x * (blockDim.x >> 4) + subwarp_id;
    bool active_row = (row < out_f);

    int half_in = in_f >> 1, n_groups = in_f >> 5, n_u128 = half_in >> 4;
    float total = 0.0f;
    for (int k = 0; k < 4; ++k) {
        int eid = d_topk_idx[k];
        if (eid < 0) continue;
        ExpertDevicePtrs ep = layer_ptrs[eid];
        if (!ep.w2_p) continue;
        float alpha = d_alphas[k];
        const uint4* row_p = reinterpret_cast<const uint4*>(ep.w2_p + (size_t)row * half_in);
        const half*  row_s = ep.w2_s + (size_t)row * n_groups;
        const int32_t* xq_base = s_xq + k * (in_f >> 2);
        const float*   xs_base = s_xs + k * n_groups;

        float acc = 0.0f;
        if (active_row) {
            for (int idx = lane16; idx < n_u128; idx += 16) {
                float xs = xs_base[idx];
                if (xs <= 1e-6f) continue;
                uint4 p4 = __ldg(&row_p[idx]);
                float s = __half2float(__ldg(&row_s[idx])) * xs;
                const int32_t* xq = xq_base + (idx << 3);
                uint32_t words[4] = {p4.x, p4.y, p4.z, p4.w};
                int32_t idot = 0;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t pw = words[w];
                    idot = __dp4a((int32_t)__vsub4(pw & 0x0F0F0F0Fu, 0x08080808u), xq[w * 2], idot);
                    idot = __dp4a((int32_t)__vsub4((pw >> 4) & 0x0F0F0F0Fu, 0x08080808u), xq[w * 2 + 1], idot);
                }
                acc = fmaf((float)idot, s, acc);
            }
        }
        for (int offset = 8; offset > 0; offset >>= 1)
            acc += __shfl_down_sync(0xffffffff, acc, offset, 16);
        if (active_row && lane16 == 0) total += alpha * acc;
    }
    if (active_row && lane16 == 0) y[row] += total;
}

__global__ void dp4a_batch_unique_up_gate_silu_kernel(
    float* __restrict__ h_mid_batch,
    const float* __restrict__ x_batch,
    const ExpertDevicePtrs* __restrict__ layer_ptrs,
    const int* __restrict__ unique_eids,
    const int* __restrict__ b_topk_idx,
    int n_unique, int K, int out_f, int in_f
) {
    __shared__ int32_t s_xq[MAX_BATCH * (2048 / 4)];
    __shared__ float   s_xs[MAX_BATCH * (2048 / 32)];
    for (int t = 0; t < K; ++t) {
        quantize_x_to_smem_q8(x_batch + t * in_f, s_xq + t * (in_f >> 2), s_xs + t * (in_f >> 5), in_f);
    }

    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int global_row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    int u = global_row / out_f, row = global_row - u * out_f;
    if (u >= n_unique) return;
    int eid = unique_eids[u];
    ExpertDevicePtrs ep = layer_ptrs[eid];
    if (!ep.w1_p) return;

    int half_in = in_f >> 1, n_groups = in_f >> 5, n_u128 = half_in >> 4;
    const uint4* r1_p = reinterpret_cast<const uint4*>(ep.w1_p + (size_t)row * half_in);
    const half*  r1_s = ep.w1_s + (size_t)row * n_groups;
    const uint4* r3_p = reinterpret_cast<const uint4*>(ep.w3_p + (size_t)row * half_in);
    const half*  r3_s = ep.w3_s + (size_t)row * n_groups;

    float acc1[MAX_BATCH] = {0}, acc3[MAX_BATCH] = {0};
    for (int idx = lane; idx < n_u128; idx += 32) {
        uint4 a4 = __ldg(&r1_p[idx]), b4 = __ldg(&r3_p[idx]);
        float r1s = __half2float(__ldg(&r1_s[idx])), r3s = __half2float(__ldg(&r3_s[idx]));
        uint32_t wa[4] = {a4.x, a4.y, a4.z, a4.w}, wb[4] = {b4.x, b4.y, b4.z, b4.w};
        for (int t = 0; t < K; ++t) {
            float xs = s_xs[t * n_groups + idx];
            const int32_t* xq = s_xq + t * (in_f >> 2) + (idx << 3);
            int32_t d1 = 0, d3 = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t pa = wa[w], pb = wb[w];
                int32_t x0 = xq[w * 2], x1 = xq[w * 2 + 1];
                d1 = __dp4a((int32_t)__vsub4(pa & 0x0F0F0F0Fu, 0x08080808u), x0, d1);
                d1 = __dp4a((int32_t)__vsub4((pa >> 4) & 0x0F0F0F0Fu, 0x08080808u), x1, d1);
                d3 = __dp4a((int32_t)__vsub4(pb & 0x0F0F0F0Fu, 0x08080808u), x0, d3);
                d3 = __dp4a((int32_t)__vsub4((pb >> 4) & 0x0F0F0F0Fu, 0x08080808u), x1, d3);
            }
            acc1[t] = fmaf((float)d1, r1s * xs, acc1[t]);
            acc3[t] = fmaf((float)d3, r3s * xs, acc3[t]);
        }
    }
    for (int t = 0; t < K; ++t) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc1[t] += __shfl_down_sync(0xffffffff, acc1[t], offset);
            acc3[t] += __shfl_down_sync(0xffffffff, acc3[t], offset);
        }
        if (lane == 0) {
            float v = (acc1[t] / (1.0f + expf(-acc1[t]))) * acc3[t];
            for (int k = 0; k < 4; ++k) {
                if (b_topk_idx[t * 4 + k] == eid) {
                    h_mid_batch[(t * 4 + k) * out_f + row] = v;
                }
            }
        }
    }
}

__global__ void dp4a_batch_unique_down_add_kernel(
    float* __restrict__ y_batch,
    const float* __restrict__ h_mid_batch,
    const ExpertDevicePtrs* __restrict__ layer_ptrs,
    const int* __restrict__ unique_eids,
    const int* __restrict__ b_topk_idx,
    const float* __restrict__ b_alphas,
    int n_unique, int K, int out_f, int in_f
) {
    __shared__ int32_t s_xq[MAX_BATCH * 4 * (1536 / 4)];
    __shared__ float   s_xs[MAX_BATCH * 4 * (1536 / 32)];
    for (int t = 0; t < K; ++t) {
        quantize_x_to_smem_q8(h_mid_batch + t * 4 * in_f, s_xq + t * 4 * (in_f >> 2), s_xs + t * 4 * (in_f >> 5), 4 * in_f);
    }

    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= out_f) return;

    int half_in = in_f >> 1, n_groups = in_f >> 5, n_u128 = half_in >> 4;
    float total[MAX_BATCH] = {0};
    for (int u = 0; u < n_unique; ++u) {
        int eid = unique_eids[u];
        ExpertDevicePtrs ep = layer_ptrs[eid];
        if (!ep.w2_p) continue;
        const uint4* row_p = reinterpret_cast<const uint4*>(ep.w2_p + (size_t)row * half_in);
        const half*  row_s = ep.w2_s + (size_t)row * n_groups;

        for (int t = 0; t < K; ++t) {
            int match_k = -1;
            for (int k = 0; k < 4; ++k) if (b_topk_idx[t * 4 + k] == eid) { match_k = k; break; }
            if (match_k < 0) continue;
            float alpha = b_alphas[t * 4 + match_k];
            const int32_t* xq_base = s_xq + (t * 4 + match_k) * (in_f >> 2);
            const float*   xs_base = s_xs + (t * 4 + match_k) * n_groups;
            float acc = 0.0f;
            for (int idx = lane; idx < n_u128; idx += 32) {
                float xs = xs_base[idx];
                if (xs <= 1e-6f) continue;
                uint4 p4 = __ldg(&row_p[idx]);
                float s = __half2float(__ldg(&row_s[idx])) * xs;
                const int32_t* xq = xq_base + (idx << 3);
                uint32_t words[4] = {p4.x, p4.y, p4.z, p4.w};
                int32_t idot = 0;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t pw = words[w];
                    idot = __dp4a((int32_t)__vsub4(pw & 0x0F0F0F0Fu, 0x08080808u), xq[w * 2], idot);
                    idot = __dp4a((int32_t)__vsub4((pw >> 4) & 0x0F0F0F0Fu, 0x08080808u), xq[w * 2 + 1], idot);
                }
                acc = fmaf((float)idot, s, acc);
            }
            for (int offset = 16; offset > 0; offset >>= 1)
                acc += __shfl_down_sync(0xffffffff, acc, offset);
            if (lane == 0) total[t] += alpha * acc;
        }
    }
    if (lane == 0) {
        for (int t = 0; t < K; ++t) y_batch[t * out_f + row] += total[t];
    }
}

__global__ void dp4a_4experts_up_gate_silu_q2_kernel(
    float* __restrict__ h_mid,
    const float* __restrict__ x,
    const ExpertDevicePtrs* __restrict__ layer_ptrs,
    const int* __restrict__ d_topk_idx,
    int out_f, int in_f
) {
    __shared__ int32_t s_xq[2048 / 4];
    __shared__ float   s_xs[2048 / 64];
    __shared__ float   s_xsum[2048 / 64];
    quantize_x_to_smem_q8_g64(x, s_xq, s_xs, s_xsum, in_f);

    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int global_row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    int exp_k = global_row / out_f, row = global_row - exp_k * out_f;
    if (exp_k >= 4) return;
    int eid = d_topk_idx[exp_k];
    if (eid < 0) return;
    ExpertDevicePtrs ep = layer_ptrs[eid];
    if (!ep.w1_p) return;

    int q_in = in_f >> 2, n_groups = in_f >> 6;
    const uint4* r1_p = reinterpret_cast<const uint4*>(ep.w1_p + (size_t)row * q_in);
    const half2* r1_sm = reinterpret_cast<const half2*>(ep.w1_s) + (size_t)row * n_groups;
    const uint4* r3_p = reinterpret_cast<const uint4*>(ep.w3_p + (size_t)row * q_in);
    const half2* r3_sm = reinterpret_cast<const half2*>(ep.w3_s) + (size_t)row * n_groups;

    float acc1 = 0.0f, acc3 = 0.0f;
    for (int idx = lane; idx < n_groups; idx += 32) {
        uint4 a4 = __ldg(&r1_p[idx]), b4 = __ldg(&r3_p[idx]);
        half2 sma = __ldg(&r1_sm[idx]), smb = __ldg(&r3_sm[idx]);
        float xs = s_xs[idx], xsum = s_xsum[idx];
        float sa = __half2float(sma.x) * xs, ma = __half2float(sma.y) * xsum;
        float sb = __half2float(smb.x) * xs, mb = __half2float(smb.y) * xsum;
        const int32_t* xq = s_xq + (idx << 4);
        uint32_t wa[4] = {a4.x, a4.y, a4.z, a4.w}, wb[4] = {b4.x, b4.y, b4.z, b4.w};
        int32_t d1 = 0, d3 = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t pa = wa[w], pb = wb[w];
            int32_t x0 = xq[w * 4 + 0], x1 = xq[w * 4 + 1], x2 = xq[w * 4 + 2], x3 = xq[w * 4 + 3];
            d1 = __dp4a((int32_t)(pa & 0x03030303u), x0, d1);
            d1 = __dp4a((int32_t)((pa >> 2) & 0x03030303u), x1, d1);
            d1 = __dp4a((int32_t)((pa >> 4) & 0x03030303u), x2, d1);
            d1 = __dp4a((int32_t)((pa >> 6) & 0x03030303u), x3, d1);
            d3 = __dp4a((int32_t)(pb & 0x03030303u), x0, d3);
            d3 = __dp4a((int32_t)((pb >> 2) & 0x03030303u), x1, d3);
            d3 = __dp4a((int32_t)((pb >> 4) & 0x03030303u), x2, d3);
            d3 = __dp4a((int32_t)((pb >> 6) & 0x03030303u), x3, d3);
        }
        acc1 = fmaf((float)d1, sa, acc1 + ma);
        acc3 = fmaf((float)d3, sb, acc3 + mb);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc1 += __shfl_down_sync(0xffffffff, acc1, offset);
        acc3 += __shfl_down_sync(0xffffffff, acc3, offset);
    }
    if (lane == 0) h_mid[exp_k * out_f + row] = (acc1 / (1.0f + expf(-acc1))) * acc3;
}

__global__ void dp4a_4experts_down_add_q2_kernel(
    float* __restrict__ y,
    const float* __restrict__ h_mid,
    const ExpertDevicePtrs* __restrict__ layer_ptrs,
    const int* __restrict__ d_topk_idx,
    const float* __restrict__ d_alphas,
    int out_f, int in_f
) {
    __shared__ int32_t s_xq[4 * 1536 / 4];
    __shared__ float   s_xs[4 * 1536 / 64];
    __shared__ float   s_xsum[4 * 1536 / 64];
    quantize_x_to_smem_q8_g64(h_mid, s_xq, s_xs, s_xsum, 4 * in_f);

    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= out_f) return;

    int q_in = in_f >> 2, n_groups = in_f >> 6;
    float total = 0.0f;
    for (int k = 0; k < 4; ++k) {
        int eid = d_topk_idx[k];
        if (eid < 0) return;
        ExpertDevicePtrs ep = layer_ptrs[eid];
        if (!ep.w2_p) return;
        float alpha = d_alphas[k];
        const uint4* row_p = reinterpret_cast<const uint4*>(ep.w2_p + (size_t)row * q_in);
        const half2* row_sm = reinterpret_cast<const half2*>(ep.w2_s) + (size_t)row * n_groups;
        const int32_t* xq_base = s_xq + k * (in_f >> 2);
        const float* xs_base = s_xs + k * n_groups;
        const float* xsum_base = s_xsum + k * n_groups;

        float acc = 0.0f;
        for (int idx = lane; idx < n_groups; idx += 32) {
            uint4 p4 = __ldg(&row_p[idx]);
            half2 sm = __ldg(&row_sm[idx]);
            float sc = __half2float(sm.x) * xs_base[idx];
            float mn = __half2float(sm.y) * xsum_base[idx];
            const int32_t* xq = xq_base + (idx << 4);
            uint32_t words[4] = {p4.x, p4.y, p4.z, p4.w};
            int32_t idot = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t pw = words[w];
                idot = __dp4a((int32_t)(pw & 0x03030303u), xq[w * 4 + 0], idot);
                idot = __dp4a((int32_t)((pw >> 2) & 0x03030303u), xq[w * 4 + 1], idot);
                idot = __dp4a((int32_t)((pw >> 4) & 0x03030303u), xq[w * 4 + 2], idot);
                idot = __dp4a((int32_t)((pw >> 6) & 0x03030303u), xq[w * 4 + 3], idot);
            }
            acc = fmaf((float)idot, sc, acc + mn);
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            acc += __shfl_down_sync(0xffffffff, acc, offset);
        if (lane == 0) total += alpha * acc;
    }
    if (lane == 0) y[row] += total;
}

__global__ void q4_embed_indirect_kernel(float* __restrict__ out, const uint8_t* __restrict__ packed,
                                         const half* __restrict__ scales, const int* __restrict__ d_token_id, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n_u32 = dim >> 3;
    if (i >= n_u32) return;
    int token_id = *d_token_id;
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(packed + (size_t)token_id * (dim >> 1));
    uint32_t pw = p32[i];
    float s = __half2float(scales[(size_t)token_id * (dim >> 5) + (i >> 2)]);
    int base = i << 3;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t b = (pw >> (j * 8)) & 0xFF;
        out[base + j]     = (float)((int)(b & 0xF) - 8) * s;
        out[base + 4 + j] = (float)((int)((b >> 4) & 0xF) - 8) * s;
    }
}

__global__ void shortconv_step_kernel(float* __restrict__ y, const float* __restrict__ bcx,
                                      float* __restrict__ state, const half* __restrict__ conv_w, int dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float bx = bcx[d] * bcx[2 * dim + d];
    float c = bcx[dim + d];
    float* st = state + d * 3;
    float s0 = st[1], s1 = st[2], s2 = bx;
    st[0] = s0; st[1] = s1; st[2] = s2;
    const half* cw = conv_w + d * 3;
    y[d] = c * (s0 * __half2float(cw[0]) + s1 * __half2float(cw[1]) + s2 * __half2float(cw[2]));
}

__global__ void qk_norm_rope_kv_indirect_kernel(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    const half* __restrict__ q_nw, const half* __restrict__ k_nw,
    int8_t* __restrict__ k_cache, int8_t* __restrict__ v_cache,
    half* __restrict__ k_scales, half* __restrict__ v_scales,
    int num_heads, int num_kv_heads, int head_dim, const int* __restrict__ d_pos, float rope_theta, float eps
) {
    int h = blockIdx.x, tid = threadIdx.x;
    if (tid >= head_dim) return;
    int pos = *d_pos;
    int is_q = (h < num_heads), kv_h = h - num_heads;
    float* vec = is_q ? (q + h * head_dim) : (k + kv_h * head_dim);
    const half* nw = is_q ? q_nw : k_nw;

    __shared__ float smem[64];
    __shared__ float s_abs_k[64];
    __shared__ float s_abs_v[64];
    float val = vec[tid];
    smem[tid] = val * val;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) { if (tid < s) smem[tid] += smem[tid + s]; __syncthreads(); }
    float inv_rms = rsqrtf(smem[0] / (float)head_dim + eps);
    smem[tid] = val * inv_rms * __half2float(nw[tid]);
    __syncthreads();

    int half_d = head_dim >> 1, pair_idx = (tid < half_d) ? tid : (tid - half_d);
    float angle = (float)pos * powf(rope_theta, -2.0f * (float)pair_idx / (float)head_dim);
    float cos_a = cosf(angle), sin_a = sinf(angle);
    float out_val = (tid < half_d) ? (smem[tid] * cos_a - smem[tid + half_d] * sin_a)
                                   : (smem[tid] * cos_a + smem[tid - half_d] * sin_a);
    if (is_q) {
        vec[tid] = out_val;
    } else {
        float v_val = v[kv_h * head_dim + tid];
        s_abs_k[tid] = fabsf(out_val);
        s_abs_v[tid] = fabsf(v_val);
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (tid < s) {
                s_abs_k[tid] = fmaxf(s_abs_k[tid], s_abs_k[tid + s]);
                s_abs_v[tid] = fmaxf(s_abs_v[tid], s_abs_v[tid + s]);
            }
            __syncthreads();
        }
        float ks = (s_abs_k[0] > 1e-8f) ? (s_abs_k[0] / 127.0f) : 1.0f;
        float vs = (s_abs_v[0] > 1e-8f) ? (s_abs_v[0] / 127.0f) : 1.0f;
        size_t sc_idx = (size_t)pos * num_kv_heads + kv_h;
        if (tid == 0) {
            k_scales[sc_idx] = __float2half(ks);
            v_scales[sc_idx] = __float2half(vs);
        }
        size_t cache_idx = sc_idx * head_dim + tid;
        k_cache[cache_idx] = (int8_t)__float2int_rn(out_val / ks);
        v_cache[cache_idx] = (int8_t)__float2int_rn(v_val / vs);
    }
}

__global__ void gqa_attention_indirect_kernel(
    float* __restrict__ out, const float* __restrict__ q,
    const int8_t* __restrict__ k_cache, const int8_t* __restrict__ v_cache,
    const half* __restrict__ k_scales, const half* __restrict__ v_scales,
    int num_heads, int num_kv_heads, int head_dim, const int* __restrict__ d_pos
) {
    int qh = blockIdx.x, kvh = qh / (num_heads / num_kv_heads), tid = threadIdx.x;
    if (tid >= head_dim) return;
    int seq_len = (*d_pos) + 1;
    const float q_val = q[qh * head_dim + tid], scale = rsqrtf((float)head_dim);
    __shared__ float s_dot[64];
    float m_max = -1e30f, l_sum = 0.0f, acc = 0.0f;
    size_t kv_stride = (size_t)num_kv_heads * head_dim, kv_head_off = (size_t)kvh * head_dim + tid;

    for (int t = 0; t < seq_len; ++t) {
        size_t sc_idx = (size_t)t * num_kv_heads + kvh;
        size_t idx = (size_t)t * kv_stride + kv_head_off;
        float ks = __half2float(k_scales[sc_idx]);
        float vs = __half2float(v_scales[sc_idx]);
        s_dot[tid] = q_val * ((float)k_cache[idx] * ks);
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) { if (tid < s) s_dot[tid] += s_dot[tid + s]; __syncthreads(); }
        float score = s_dot[0] * scale;
        float new_max = fmaxf(m_max, score);
        float exp_old = expf(m_max - new_max), exp_cur = expf(score - new_max);
        l_sum = l_sum * exp_old + exp_cur;
        acc = acc * exp_old + exp_cur * ((float)v_cache[idx] * vs);
        m_max = new_max;
        __syncthreads();
    }
    out[qh * head_dim + tid] = acc / (l_sum + 1e-12f);
}

__global__ void moe_router_top4_kernel(
    const float* __restrict__ x, const half* __restrict__ gate_w, const float* __restrict__ bias,
    int* __restrict__ out_idx, float* __restrict__ out_w,
    const ExpertDevicePtrs* __restrict__ layer_ptrs, int* __restrict__ out_miss_flag,
    const int* __restrict__ d_resident_only,
    int num_experts, int hidden_size, float scaling_factor
) {
    __shared__ float s_x[2048], s_score[128], s_choice[128];
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) s_x[i] = x[i];
    __syncthreads();

    int warps_per_block = blockDim.x >> 5, warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int e = warp_id; e < num_experts; e += warps_per_block) {
        const half2* w2 = reinterpret_cast<const half2*>(gate_w + (size_t)e * hidden_size);
        float acc = 0.0f;
        int half_h = hidden_size >> 1;
        for (int i = lane; i < half_h; i += 32) {
            float2 wf = __half22float2(__ldg(&w2[i]));
            acc = fmaf(wf.x, s_x[2 * i], acc); acc = fmaf(wf.y, s_x[2 * i + 1], acc);
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) {
            float sig = 1.0f / (1.0f + expf(-acc));
            s_score[e] = sig; s_choice[e] = sig + (bias ? bias[e] : 0.0f);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int used[128];
        int res_cnt = 0;
        for (int i = 0; i < num_experts; ++i) {
            used[i] = 0;
            if (layer_ptrs[i].w1_p != NULL) res_cnt++;
        }
        int bonus_pct = d_resident_only ? *d_resident_only : 0;
        float bonus = (res_cnt >= 4 && bonus_pct > 0) ? ((float)bonus_pct * 0.01f) : 0.0f;
        float sum_w = 0.0f;
        int any_miss = 0;
        for (int k = 0; k < 4; ++k) {
            int best_i = 0; float best_v = -1e30f;
            for (int i = 0; i < num_experts; ++i) {
                float cand = s_choice[i] + ((layer_ptrs[i].w1_p != NULL) ? bonus : 0.0f);
                if (!used[i] && cand > best_v) {
                    best_v = cand; best_i = i;
                }
            }
            used[best_i] = 1;
            out_idx[k] = best_i;
            out_w[k] = s_score[best_i];
            sum_w += s_score[best_i];
            if (!layer_ptrs[best_i].w1_p) any_miss = 1;
        }
        *out_miss_flag = any_miss;
        float inv = scaling_factor / (sum_w + 1e-20f);
        for (int k = 0; k < 4; ++k) out_w[k] *= inv;
    }
}

__global__ void argmax_stage1_kernel(const float* __restrict__ logits, float* __restrict__ blk_max, int* __restrict__ blk_idx, int n) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    int tid = threadIdx.x;
    float best_v = -1e30f; int best_i = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v; s_idx[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) { s_val[tid] = s_val[tid + s]; s_idx[tid] = s_idx[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) { blk_max[blockIdx.x] = s_val[0]; blk_idx[blockIdx.x] = s_idx[0]; }
}

__global__ void argmax_stage2_kernel(const float* __restrict__ blk_max, const int* __restrict__ blk_idx, int* __restrict__ out_tok, int n_blk) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    int tid = threadIdx.x;
    s_val[tid] = (tid < n_blk) ? blk_max[tid] : -1e30f;
    s_idx[tid] = (tid < n_blk) ? blk_idx[tid] : 0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) { s_val[tid] = s_val[tid + s]; s_idx[tid] = s_idx[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) *out_tok = s_idx[0];
}

// ============================================================================
// HOST ENGINE & CUDA GRAPH CAPTURE
// ============================================================================

struct Q4Matrix { uint8_t* packed; half* scales; int out_f, in_f; };
struct LayerWeights {
    int layer_type, is_moe;
    half *op_norm, *ffn_norm;
    Q4Matrix conv_in_proj, conv_out_proj;
    half* conv_weight;
    Q4Matrix q_proj, k_proj, v_proj, out_proj;
    half *q_norm, *k_norm;
    Q4Matrix dense_w1, dense_w2, dense_w3;
    half* gate_w;
    float* expert_bias;
};
struct ExpertGPUSlot { uint8_t *w1_p, *w2_p, *w3_p; half *w1_s, *w2_s, *w3_s; };
struct CoreHeader {
    int32_t magic, hidden_size, vocab_size, num_layers, num_dense, dense_inter, moe_inter, num_experts, num_heads, num_kv_heads;
    float norm_eps, rope_theta, routed_scaling;
    int32_t layer_types[64];
};

struct Lfm2CudaEngine {
    int hidden_size, vocab_size, num_layers, num_dense, dense_inter, moe_inter, num_experts, num_heads, num_kv_heads, head_dim;
    int max_seq_len, cur_pos;
    float norm_eps, rope_theta, routed_scaling;

    Q4Matrix embed;
    half* final_norm;
    LayerWeights layers[MAX_LAYERS];
    void* core_gpu_arena;
    size_t core_gpu_bytes;

    float* conv_states[MAX_LAYERS];
    float* conv_states_bak[MAX_LAYERS];
    int8_t* k_caches[MAX_LAYERS];
    int8_t* v_caches[MAX_LAYERS];
    half* k_scales[MAX_LAYERS];
    half* v_scales[MAX_LAYERS];

    float *d_x, *d_norm, *d_bcx, *d_conv_y, *d_q, *d_k, *d_v, *d_attn, *d_ffn_h1, *d_moe_mid, *d_logits;
    float *d_blk_max; int *d_blk_idx, *d_argmax_tok; int *h_argmax_tok;
    int *d_token_id, *d_pos, *d_resident_only;
    int *d_topk_idx, *d_slot_ids, *d_miss_flags;
    float *d_topk_w;
    int *h_topk_idx, *h_miss_flags;

    float *conv_states_hist[MAX_BATCH][MAX_LAYERS];
    float *d_bx, *d_bnorm, *d_bmoe_mid, *d_bh1;
    int *d_b_tok, *d_b_pos, *d_b_topk_idx, *d_b_unique_eids, *d_b_n_unique, *d_b_out;
    float *d_b_topk_w;
    int *h_b_topk_idx, *h_b_unique_eids, *h_b_out;
    int max_cached_experts, cached_count, use_q2;
    size_t expert_bytes, w1_p_bytes, w1_s_bytes, w2_p_bytes, w2_s_bytes, w3_p_bytes, w3_s_bytes;
    uint8_t *expert_gpu_pool, *h_expert_stage;
    ExpertGPUSlot slots[MAX_SLOTS];
    ExpertDevicePtrs* d_slot_ptrs;
    ExpertDevicePtrs* d_expert_ptrs;
    int* d_slot_of;
    int slot_of[MAX_LAYERS][MAX_EXPERTS], slot_layer[MAX_SLOTS], slot_exp[MAX_SLOTS], lru_prev[MAX_SLOTS], lru_next[MAX_SLOTS];
    int lru_head, lru_tail;

    FILE* layer_files[MAX_LAYERS];
    uint8_t* ram_pool;
    uint8_t* ram_pool_dev;
    int max_ram_experts, ram_cached_count, ram_lru_head, ram_lru_tail;
    int ram_slot_of[MAX_LAYERS][MAX_EXPERTS], ram_slot_layer[MAX_RAM_SLOTS], ram_slot_exp[MAX_RAM_SLOTS], ram_lru_prev[MAX_RAM_SLOTS], ram_lru_next[MAX_RAM_SLOTS];
    uint32_t exp_hits[MAX_LAYERS][MAX_EXPERTS];
    uint64_t stat_hits, stat_misses, stat_evictions, stat_disk_bytes;
    cudaStream_t stream;
    cudaGraphExec_t graph_body;
    cudaGraphExec_t graph_logits;
};

static inline void lru_move_to_front(Lfm2CudaEngine* e, int s) {
    if (e->lru_head == s) return;
    int p = e->lru_prev[s], n = e->lru_next[s];
    if (p != -1) e->lru_next[p] = n;
    if (n != -1) e->lru_prev[n] = p;
    if (e->lru_tail == s) e->lru_tail = p;
    e->lru_prev[s] = -1; e->lru_next[s] = e->lru_head;
    if (e->lru_head != -1) e->lru_prev[e->lru_head] = s;
    e->lru_head = s;
    if (e->lru_tail == -1) e->lru_tail = s;
}

static void make_expert_ptrs(Lfm2CudaEngine* e, uint8_t* base, ExpertDevicePtrs* out) {
    out->w1_p = base; base += e->w1_p_bytes; out->w1_s = (half*)base; base += e->w1_s_bytes;
    out->w2_p = base; base += e->w2_p_bytes; out->w2_s = (half*)base; base += e->w2_s_bytes;
    out->w3_p = base; base += e->w3_p_bytes; out->w3_s = (half*)base;
}

static inline void ram_lru_move_to_front(Lfm2CudaEngine* e, int s) {
    if (e->ram_lru_head == s) return;
    int p = e->ram_lru_prev[s], n = e->ram_lru_next[s];
    if (p != -1) e->ram_lru_next[p] = n;
    if (n != -1) e->ram_lru_prev[n] = p;
    if (e->ram_lru_tail == s) e->ram_lru_tail = p;
    e->ram_lru_prev[s] = -1; e->ram_lru_next[s] = e->ram_lru_head;
    if (e->ram_lru_head != -1) e->ram_lru_prev[e->ram_lru_head] = s;
    e->ram_lru_head = s;
    if (e->ram_lru_tail == -1) e->ram_lru_tail = s;
}

static int pick_vram_victim(Lfm2CudaEngine* e) {
    int best_s = e->lru_tail;
    uint32_t best_score = 0xFFFFFFFFu;
    int cur = e->lru_tail;
    for (int step = 0; step < 24 && cur != -1; ++step) {
        int ol = e->slot_layer[cur], oe = e->slot_exp[cur];
        uint32_t sc = e->exp_hits[ol][oe];
        if (sc < best_score) {
            best_score = sc;
            best_s = cur;
            if (sc <= 1) break;
        }
        cur = e->lru_prev[cur];
    }
    return best_s;
}

static ExpertGPUSlot* get_expert_slot(Lfm2CudaEngine* e, int layer_idx, int exp_idx, int stage_k = 0) {
    int s = e->slot_of[layer_idx][exp_idx];
    if (s != -1) { e->stat_hits++; lru_move_to_front(e, s); return &e->slots[s]; }
    e->stat_misses++;

    if (e->cached_count < e->max_cached_experts) {
        s = e->cached_count++;
        e->lru_prev[s] = -1; e->lru_next[s] = e->lru_head;
        if (e->lru_head != -1) e->lru_prev[e->lru_head] = s;
        e->lru_head = s;
        if (e->lru_tail == -1) e->lru_tail = s;
    } else {
        s = pick_vram_victim(e);
        int old_l = e->slot_layer[s], old_e = e->slot_exp[s];
        e->slot_of[old_l][old_e] = -1;
        ExpertDevicePtrs zero_ep = {0};
        cudaMemcpyAsync(&e->d_expert_ptrs[old_l * MAX_EXPERTS + old_e], &zero_ep, sizeof(ExpertDevicePtrs), cudaMemcpyHostToDevice, e->stream);
        e->stat_evictions++;
        lru_move_to_front(e, s);
    }

    e->slot_layer[s] = layer_idx; e->slot_exp[s] = exp_idx; e->slot_of[layer_idx][exp_idx] = s;
    uint8_t* stage_ptr = e->h_expert_stage + (size_t)(stage_k & 3) * e->expert_bytes;

    if (e->ram_pool && e->max_ram_experts > 0) {
        int rs = e->ram_slot_of[layer_idx][exp_idx];
        if (rs == -1) {
            if (e->ram_cached_count < e->max_ram_experts) {
                rs = e->ram_cached_count++;
                e->ram_lru_prev[rs] = -1; e->ram_lru_next[rs] = e->ram_lru_head;
                if (e->ram_lru_head != -1) e->ram_lru_prev[e->ram_lru_head] = rs;
                e->ram_lru_head = rs;
                if (e->ram_lru_tail == -1) e->ram_lru_tail = rs;
            } else {
                rs = e->ram_lru_tail;
                e->ram_slot_of[e->ram_slot_layer[rs]][e->ram_slot_exp[rs]] = -1;
                ram_lru_move_to_front(e, rs);
            }
            e->ram_slot_layer[rs] = layer_idx; e->ram_slot_exp[rs] = exp_idx; e->ram_slot_of[layer_idx][exp_idx] = rs;
            FILE* f = e->layer_files[layer_idx];
            FSEEK64(f, (int64_t)exp_idx * (int64_t)e->expert_bytes, SEEK_SET);
            size_t rd = fread(e->ram_pool + (size_t)rs * e->expert_bytes, 1, e->expert_bytes, f);
            (void)rd;
            e->stat_disk_bytes += e->expert_bytes;
        } else {
            ram_lru_move_to_front(e, rs);
        }
        memcpy(stage_ptr, e->ram_pool + (size_t)rs * e->expert_bytes, e->expert_bytes);
    } else {
        FILE* f = e->layer_files[layer_idx];
        FSEEK64(f, (int64_t)exp_idx * (int64_t)e->expert_bytes, SEEK_SET);
        size_t rd = fread(stage_ptr, 1, e->expert_bytes, f);
        (void)rd;
        e->stat_disk_bytes += e->expert_bytes;
    }

    uint8_t* vram_base = e->expert_gpu_pool + (size_t)s * e->expert_bytes;
    cudaMemcpyAsync(vram_base, stage_ptr, e->expert_bytes, cudaMemcpyHostToDevice, e->stream);
    ExpertDevicePtrs ep;
    make_expert_ptrs(e, vram_base, &ep);
    cudaMemcpyAsync(&e->d_expert_ptrs[layer_idx * MAX_EXPERTS + exp_idx], &ep, sizeof(ExpertDevicePtrs), cudaMemcpyHostToDevice, e->stream);
    return &e->slots[s];
}

static void maybe_promote_hot_experts(Lfm2CudaEngine* e, int do_promote, int pos) {
    int promoted = 0;
    for (int i = e->num_dense; i < e->num_layers; ++i) {
        for (int k = 0; k < 4; ++k) {
            int exp_idx = e->h_topk_idx[i * 4 + k];
            e->exp_hits[i][exp_idx]++;
            int cur_s = e->slot_of[i][exp_idx];
            if (cur_s != -1) {
                lru_move_to_front(e, cur_s);
                continue;
            }
            if (!do_promote || promoted >= 2 || e->cached_count < e->max_cached_experts || !e->ram_pool) continue;
            int rs = e->ram_slot_of[i][exp_idx];
            if (rs == -1) continue;
            int vic = pick_vram_victim(e);
            int old_l = e->slot_layer[vic], old_e = e->slot_exp[vic];
            if (e->exp_hits[i][exp_idx] > e->exp_hits[old_l][old_e] + 2) {
                e->slot_of[old_l][old_e] = -1;
                ExpertDevicePtrs zero_ep = {0};
                cudaMemcpyAsync(&e->d_expert_ptrs[old_l * MAX_EXPERTS + old_e], &zero_ep, sizeof(ExpertDevicePtrs), cudaMemcpyHostToDevice, e->stream);
                e->stat_evictions++;
                lru_move_to_front(e, vic);
                e->slot_layer[vic] = i; e->slot_exp[vic] = exp_idx; e->slot_of[i][exp_idx] = vic;
                ram_lru_move_to_front(e, rs);
                uint8_t* stage_ptr = e->h_expert_stage + (size_t)(promoted & 3) * e->expert_bytes;
                memcpy(stage_ptr, e->ram_pool + (size_t)rs * e->expert_bytes, e->expert_bytes);
                uint8_t* vram_base = e->expert_gpu_pool + (size_t)vic * e->expert_bytes;
                cudaMemcpyAsync(vram_base, stage_ptr, e->expert_bytes, cudaMemcpyHostToDevice, e->stream);
                ExpertDevicePtrs ep;
                make_expert_ptrs(e, vram_base, &ep);
                cudaMemcpyAsync(&e->d_expert_ptrs[i * MAX_EXPERTS + exp_idx], &ep, sizeof(ExpertDevicePtrs), cudaMemcpyHostToDevice, e->stream);
                promoted++;
            }
        }
    }
    if ((pos & 255) == 255) {
        for (int i = e->num_dense; i < e->num_layers; ++i) {
            for (int ex = 0; ex < e->num_experts; ++ex) {
                e->exp_hits[i][ex] >>= 1;
            }
        }
    }
}

static inline void launch_gemv(Lfm2CudaEngine* e, float* y, const float* x, const Q4Matrix* m, int add_scaled, float alpha) {
    const int WARPS_PER_BLOCK = 8;
    int threads = WARPS_PER_BLOCK * 32;
    int blocks = (m->out_f + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    if (m->in_f <= 2048) {
        if (add_scaled) dp4a_q4_gemv_kernel<1, 2048><<<blocks, threads, 0, e->stream>>>(y, x, m->packed, m->scales, m->out_f, m->in_f, alpha);
        else dp4a_q4_gemv_kernel<0, 2048><<<blocks, threads, 0, e->stream>>>(y, x, m->packed, m->scales, m->out_f, m->in_f, 1.0f);
    } else {
        if (add_scaled) dp4a_q4_gemv_kernel<1, 11776><<<blocks, threads, 0, e->stream>>>(y, x, m->packed, m->scales, m->out_f, m->in_f, alpha);
        else dp4a_q4_gemv_kernel<0, 11776><<<blocks, threads, 0, e->stream>>>(y, x, m->packed, m->scales, m->out_f, m->in_f, 1.0f);
    }
}

static void record_layer_prefix(Lfm2CudaEngine* e, int i) {
    int H = e->hidden_size;
    const LayerWeights* lw = &e->layers[i];
    rmsnorm_kernel<<<1, 256, 0, e->stream>>>(e->d_norm, e->d_x, lw->op_norm, H, e->norm_eps);
    if (lw->layer_type == 0) {
        launch_gemv(e, e->d_bcx, e->d_norm, &lw->conv_in_proj, 0, 1.0f);
        shortconv_step_kernel<<<(H + 255) / 256, 256, 0, e->stream>>>(e->d_conv_y, e->d_bcx, e->conv_states[i], lw->conv_weight, H);
        launch_gemv(e, e->d_x, e->d_conv_y, &lw->conv_out_proj, 1, 1.0f);
    } else {
        int kv_dim = e->num_kv_heads * e->head_dim;
        dp4a_qkv_fused_kernel<<<(H + 2 * kv_dim + 7) / 8, 256, 0, e->stream>>>(
            e->d_q, e->d_k, e->d_v, e->d_norm,
            lw->q_proj.packed, lw->q_proj.scales,
            lw->k_proj.packed, lw->k_proj.scales,
            lw->v_proj.packed, lw->v_proj.scales,
            H, kv_dim, H);
        qk_norm_rope_kv_indirect_kernel<<<e->num_heads + e->num_kv_heads, e->head_dim, 0, e->stream>>>(
            e->d_q, e->d_k, e->d_v, lw->q_norm, lw->k_norm,
            e->k_caches[i], e->v_caches[i], e->k_scales[i], e->v_scales[i],
            e->num_heads, e->num_kv_heads, e->head_dim, e->d_pos, e->rope_theta, e->norm_eps);
        gqa_attention_indirect_kernel<<<e->num_heads, e->head_dim, 0, e->stream>>>(
            e->d_attn, e->d_q, e->k_caches[i], e->v_caches[i], e->k_scales[i], e->v_scales[i],
            e->num_heads, e->num_kv_heads, e->head_dim, e->d_pos);
        launch_gemv(e, e->d_x, e->d_attn, &lw->out_proj, 1, 1.0f);
    }
    rmsnorm_kernel<<<1, 256, 0, e->stream>>>(e->d_norm, e->d_x, lw->ffn_norm, H, e->norm_eps);
}

static void record_body_ops(Lfm2CudaEngine* e) {
    int H = e->hidden_size, M = e->moe_inter;
    q4_embed_indirect_kernel<<<(H / 8 + 255) / 256, 256, 0, e->stream>>>(e->d_x, e->embed.packed, e->embed.scales, e->d_token_id, H);
    for (int i = 0; i < e->num_layers; ++i) {
        const LayerWeights* lw = &e->layers[i];
        record_layer_prefix(e, i);
        if (!lw->is_moe) {
            dp4a_dense_up_gate_silu_kernel<<<(e->dense_inter + 7) / 8, 256, 0, e->stream>>>(
                e->d_ffn_h1, e->d_norm, lw->dense_w1.packed, lw->dense_w1.scales, lw->dense_w3.packed, lw->dense_w3.scales, e->dense_inter, H);
            launch_gemv(e, e->d_x, e->d_ffn_h1, &lw->dense_w2, 1, 1.0f);
        } else {
            int* l_idx = e->d_topk_idx + i * 4;
            float* l_w = e->d_topk_w + i * 4;
            ExpertDevicePtrs* l_ptrs = e->d_expert_ptrs + i * MAX_EXPERTS;
            moe_router_top4_kernel<<<1, 256, 0, e->stream>>>(
                e->d_norm, lw->gate_w, lw->expert_bias, l_idx, l_w,
                l_ptrs, e->d_miss_flags + i, e->d_resident_only, e->num_experts, H, e->routed_scaling);
            if (e->use_q2) {
                dp4a_4experts_up_gate_silu_q2_kernel<<<(4 * M + 7) / 8, 256, 0, e->stream>>>(
                    e->d_moe_mid, e->d_norm, l_ptrs, l_idx, M, H);
                dp4a_4experts_down_add_q2_kernel<<<(H + 7) / 8, 256, 0, e->stream>>>(
                    e->d_x, e->d_moe_mid, l_ptrs, l_idx, l_w, H, M);
            } else {
                dp4a_4experts_up_gate_silu_indirect_kernel<<<(4 * M + 7) / 8, 256, 0, e->stream>>>(
                    e->d_moe_mid, e->d_norm, l_ptrs, l_idx, M, H);
                dp4a_4experts_down_add_indirect_kernel<<<(H + 15) / 16, 256, 0, e->stream>>>(
                    e->d_x, e->d_moe_mid, l_ptrs, l_idx, l_w, H, M);
            }
        }
    }
}

static void run_body_on_miss(Lfm2CudaEngine* e) {
    int H = e->hidden_size, M = e->moe_inter;
    for (int i = 0; i < e->num_layers; ++i)
        if (e->conv_states[i]) cudaMemcpyAsync(e->conv_states[i], e->conv_states_bak[i], H * 3 * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
    q4_embed_indirect_kernel<<<(H / 8 + 255) / 256, 256, 0, e->stream>>>(e->d_x, e->embed.packed, e->embed.scales, e->d_token_id, H);
    for (int i = 0; i < e->num_layers; ++i) {
        const LayerWeights* lw = &e->layers[i];
        record_layer_prefix(e, i);
        if (!lw->is_moe) {
            dp4a_dense_up_gate_silu_kernel<<<(e->dense_inter + 7) / 8, 256, 0, e->stream>>>(
                e->d_ffn_h1, e->d_norm, lw->dense_w1.packed, lw->dense_w1.scales, lw->dense_w3.packed, lw->dense_w3.scales, e->dense_inter, H);
            launch_gemv(e, e->d_x, e->d_ffn_h1, &lw->dense_w2, 1, 1.0f);
        } else {
            int* l_idx = e->d_topk_idx + i * 4;
            float* l_w = e->d_topk_w + i * 4;
            ExpertDevicePtrs* l_ptrs = e->d_expert_ptrs + i * MAX_EXPERTS;
            moe_router_top4_kernel<<<1, 256, 0, e->stream>>>(
                e->d_norm, lw->gate_w, lw->expert_bias, l_idx, l_w,
                l_ptrs, e->d_miss_flags + i, e->d_resident_only, e->num_experts, H, e->routed_scaling);
            cudaMemcpyAsync(e->h_miss_flags + i, e->d_miss_flags + i, sizeof(int), cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
            if (e->h_miss_flags[i]) {
                cudaMemcpyAsync(e->h_topk_idx + i * 4, l_idx, 4 * sizeof(int), cudaMemcpyDeviceToHost, e->stream);
                cudaStreamSynchronize(e->stream);
                for (int k = 0; k < 4; ++k) get_expert_slot(e, i, e->h_topk_idx[i * 4 + k], k);
            }
            if (e->use_q2) {
                dp4a_4experts_up_gate_silu_q2_kernel<<<(4 * M + 7) / 8, 256, 0, e->stream>>>(
                    e->d_moe_mid, e->d_norm, l_ptrs, l_idx, M, H);
                dp4a_4experts_down_add_q2_kernel<<<(H + 7) / 8, 256, 0, e->stream>>>(
                    e->d_x, e->d_moe_mid, l_ptrs, l_idx, l_w, H, M);
            } else {
                dp4a_4experts_up_gate_silu_indirect_kernel<<<(4 * M + 7) / 8, 256, 0, e->stream>>>(
                    e->d_moe_mid, e->d_norm, l_ptrs, l_idx, M, H);
                dp4a_4experts_down_add_indirect_kernel<<<(H + 15) / 16, 256, 0, e->stream>>>(
                    e->d_x, e->d_moe_mid, l_ptrs, l_idx, l_w, H, M);
            }
        }
    }
}

static void capture_graphs(Lfm2CudaEngine* e) {
    cudaGraph_t g1, g2;
    cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeGlobal);
    record_body_ops(e);
    cudaStreamEndCapture(e->stream, &g1);
    cudaGraphInstantiate(&e->graph_body, g1, NULL, NULL, 0);
    cudaGraphDestroy(g1);

    cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeGlobal);
    rmsnorm_kernel<<<1, 256, 0, e->stream>>>(e->d_norm, e->d_x, e->final_norm, e->hidden_size, e->norm_eps);
    launch_gemv(e, e->d_logits, e->d_norm, &e->embed, 0, 1.0f);
    argmax_stage1_kernel<<<128, 256, 0, e->stream>>>(e->d_logits, e->d_blk_max, e->d_blk_idx, e->vocab_size);
    argmax_stage2_kernel<<<1, 256, 0, e->stream>>>(e->d_blk_max, e->d_blk_idx, e->d_argmax_tok, 128);
    cudaStreamEndCapture(e->stream, &g2);
    cudaGraphInstantiate(&e->graph_logits, g2, NULL, NULL, 0);
    cudaGraphDestroy(g2);
}

static uint8_t* alloc_arena(uint8_t** ptr, size_t nbytes) {
    size_t aligned = (nbytes + 255) & ~((size_t)255);
    uint8_t* res = *ptr; *ptr += aligned; return res;
}
static void read_q4_to_gpu(FILE* f, uint8_t** gpu_ptr, uint8_t** tmp, size_t* tmp_cap, Q4Matrix* m, int out_f, int in_f) {
    m->out_f = out_f; m->in_f = in_f;
    size_t p_bytes = (size_t)out_f * (in_f / 2), s_bytes = (size_t)out_f * (in_f / GROUP_SIZE) * sizeof(half);
    m->packed = alloc_arena(gpu_ptr, p_bytes);
    m->scales = reinterpret_cast<half*>(alloc_arena(gpu_ptr, s_bytes));
    if (*tmp_cap < p_bytes) { free(*tmp); *tmp = (uint8_t*)malloc(p_bytes); *tmp_cap = p_bytes; }
    fread(*tmp, 1, p_bytes, f); cudaMemcpy(m->packed, *tmp, p_bytes, cudaMemcpyHostToDevice);
    fread(*tmp, 1, s_bytes, f); cudaMemcpy(m->scales, *tmp, s_bytes, cudaMemcpyHostToDevice);
}
static void* read_raw_to_gpu(FILE* f, uint8_t** gpu_ptr, uint8_t** tmp, size_t* tmp_cap, size_t nbytes) {
    uint8_t* dst = alloc_arena(gpu_ptr, nbytes);
    if (*tmp_cap < nbytes) { free(*tmp); *tmp = (uint8_t*)malloc(nbytes); *tmp_cap = nbytes; }
    fread(*tmp, 1, nbytes, f); cudaMemcpy(dst, *tmp, nbytes, cudaMemcpyHostToDevice); return dst;
}
static size_t q4_sz(int r, int c) {
    return (((size_t)r * (c / 2) + 255) & ~((size_t)255)) + (((size_t)r * (c / GROUP_SIZE) * 2 + 255) & ~((size_t)255));
}
static size_t raw_sz(size_t b) { return (b + 255) & ~((size_t)255); }

EXPORT void* lfm2_create_ex(const char* store_dir, int max_cached_experts, int max_seq_len, int max_ram_mb) {
    char core_path[1024];
    snprintf(core_path, sizeof(core_path), "%s/core_q4.bin", store_dir);
    FILE* f = fopen(core_path, "rb");
    if (!f) { snprintf(core_path, sizeof(core_path), "%s/core_nf4.bin", store_dir); f = fopen(core_path, "rb"); }
    if (!f) return NULL;
    CoreHeader hdr;
    if (fread(&hdr, sizeof(CoreHeader), 1, f) != 1 || hdr.magic != 0x4C464D34) { fclose(f); return NULL; }

    Lfm2CudaEngine* e = (Lfm2CudaEngine*)calloc(1, sizeof(Lfm2CudaEngine));
    e->hidden_size = hdr.hidden_size; e->vocab_size = hdr.vocab_size; e->num_layers = hdr.num_layers;
    e->num_dense = hdr.num_dense; e->dense_inter = hdr.dense_inter; e->moe_inter = hdr.moe_inter;
    e->num_experts = hdr.num_experts; e->num_heads = hdr.num_heads; e->num_kv_heads = hdr.num_kv_heads;
    e->head_dim = hdr.hidden_size / hdr.num_heads; e->norm_eps = hdr.norm_eps;
    e->rope_theta = hdr.rope_theta; e->routed_scaling = hdr.routed_scaling;
    e->max_cached_experts = (max_cached_experts > MAX_SLOTS) ? MAX_SLOTS : max_cached_experts;
    e->max_seq_len = max_seq_len; e->lru_head = -1; e->lru_tail = -1;
    e->max_ram_experts = 0; e->ram_lru_head = -1; e->ram_lru_tail = -1;
    for (int l = 0; l < MAX_LAYERS; ++l) for (int x = 0; x < MAX_EXPERTS; ++x) { e->slot_of[l][x] = -1; e->ram_slot_of[l][x] = -1; }
    cudaStreamCreate(&e->stream);

    int H = e->hidden_size, KV = e->num_kv_heads * e->head_dim;
    size_t total_core = q4_sz(e->vocab_size, H) + raw_sz(H * 2);
    for (int i = 0; i < e->num_layers; ++i) {
        total_core += raw_sz(H * 2) * 2;
        if (hdr.layer_types[i] == 0) total_core += q4_sz(3 * H, H) + raw_sz(H * 3 * 2) + q4_sz(H, H);
        else total_core += q4_sz(H, H) + q4_sz(KV, H) * 2 + q4_sz(H, H) + raw_sz(e->head_dim * 2) * 2;
        if (i < e->num_dense) total_core += q4_sz(e->dense_inter, H) * 2 + q4_sz(H, e->dense_inter);
        else total_core += raw_sz((size_t)e->num_experts * H * 2) + raw_sz((size_t)e->num_experts * 4);
    }
    e->core_gpu_bytes = total_core;
    if (cudaMalloc(&e->core_gpu_arena, total_core) != cudaSuccess) { fclose(f); free(e); return NULL; }

    uint8_t* ptr = (uint8_t*)e->core_gpu_arena; uint8_t* tmp = NULL; size_t tmp_cap = 0;
    read_q4_to_gpu(f, &ptr, &tmp, &tmp_cap, &e->embed, e->vocab_size, H);
    e->final_norm = (half*)read_raw_to_gpu(f, &ptr, &tmp, &tmp_cap, H * sizeof(half));
    for (int i = 0; i < e->num_layers; ++i) {
        LayerWeights* lw = &e->layers[i];
        lw->layer_type = hdr.layer_types[i]; lw->is_moe = (i >= e->num_dense) ? 1 : 0;
        lw->op_norm = (half*)read_raw_to_gpu(f, &ptr, &tmp, &tmp_cap, H * sizeof(half));
        lw->ffn_norm = (half*)read_raw_to_gpu(f, &ptr, &tmp, &tmp_cap, H * sizeof(half));
        if (lw->layer_type == 0) {
            read_q4_to_gpu(f, &ptr, &tmp, &tmp_cap, &lw->conv_in_proj, 3 * H, H);
            lw->conv_weight = (half*)read_raw_to_gpu(f, &ptr, &tmp, &tmp_cap, H * 3 * sizeof(half));
            read_q4_to_gpu(f, &ptr, &tmp, &tmp_cap, &lw->conv_out_proj, H, H);
            cudaMalloc(&e->conv_states[i], H * 3 * sizeof(float));
            cudaMalloc(&e->conv_states_bak[i], H * 3 * sizeof(float));
            for (int b = 0; b < MAX_BATCH; ++b) cudaMalloc(&e->conv_states_hist[b][i], H * 3 * sizeof(float));
            cudaMemset(e->conv_states[i], 0, H * 3 * sizeof(float));
        } else {
            read_q4_to_gpu(f, &ptr, &tmp, &tmp_cap, &lw->q_proj, H, H);
            read_q4_to_gpu(f, &ptr, &tmp, &tmp_cap, &lw->k_proj, KV, H);
            read_q4_to_gpu(f, &ptr, &tmp, &tmp_cap, &lw->v_proj, KV, H);
            read_q4_to_gpu(f, &ptr, &tmp, &tmp_cap, &lw->out_proj, H, H);
            lw->q_norm = (half*)read_raw_to_gpu(f, &ptr, &tmp, &tmp_cap, e->head_dim * sizeof(half));
            lw->k_norm = (half*)read_raw_to_gpu(f, &ptr, &tmp, &tmp_cap, e->head_dim * sizeof(half));
            size_t kv_bytes = (size_t)max_seq_len * KV * sizeof(int8_t);
            size_t sc_bytes = (size_t)max_seq_len * e->num_kv_heads * sizeof(half);
            cudaMalloc(&e->k_caches[i], kv_bytes); cudaMalloc(&e->v_caches[i], kv_bytes);
            cudaMalloc(&e->k_scales[i], sc_bytes); cudaMalloc(&e->v_scales[i], sc_bytes);
        }
        if (!lw->is_moe) {
            read_q4_to_gpu(f, &ptr, &tmp, &tmp_cap, &lw->dense_w1, e->dense_inter, H);
            read_q4_to_gpu(f, &ptr, &tmp, &tmp_cap, &lw->dense_w2, H, e->dense_inter);
            read_q4_to_gpu(f, &ptr, &tmp, &tmp_cap, &lw->dense_w3, e->dense_inter, H);
        } else {
            lw->gate_w = (half*)read_raw_to_gpu(f, &ptr, &tmp, &tmp_cap, (size_t)e->num_experts * H * sizeof(half));
            lw->expert_bias = (float*)read_raw_to_gpu(f, &ptr, &tmp, &tmp_cap, (size_t)e->num_experts * sizeof(float));
            char lbuf[1024];
            snprintf(lbuf, sizeof(lbuf), "%s/experts_q2/layer_%02d.bin", store_dir, i);
            e->layer_files[i] = fopen(lbuf, "rb");
            if (e->layer_files[i]) { e->use_q2 = 1; }
            if (!e->layer_files[i]) { snprintf(lbuf, sizeof(lbuf), "%s/experts_q4/layer_%02d.bin", store_dir, i); e->layer_files[i] = fopen(lbuf, "rb"); }
            if (!e->layer_files[i]) { snprintf(lbuf, sizeof(lbuf), "%s/experts_nf4/layer_%02d.bin", store_dir, i); e->layer_files[i] = fopen(lbuf, "rb"); }
            if (!e->layer_files[i]) { snprintf(lbuf, sizeof(lbuf), "%s/experts_nf4/shared_test.bin", store_dir); e->layer_files[i] = fopen(lbuf, "rb"); }
        }
    }
    free(tmp); fclose(f);

    cudaMalloc(&e->d_x, H * sizeof(float)); cudaMalloc(&e->d_norm, H * sizeof(float));
    cudaMalloc(&e->d_bx, MAX_BATCH * H * sizeof(float)); cudaMalloc(&e->d_bnorm, MAX_BATCH * H * sizeof(float));
    cudaMalloc(&e->d_bmoe_mid, MAX_BATCH * 4 * e->moe_inter * sizeof(float));
    cudaMalloc(&e->d_b_tok, MAX_BATCH * sizeof(int)); cudaMalloc(&e->d_b_pos, MAX_BATCH * sizeof(int));
    cudaMalloc(&e->d_b_topk_idx, MAX_BATCH * 4 * sizeof(int)); cudaMalloc(&e->d_b_topk_w, MAX_BATCH * 4 * sizeof(float));
    cudaMalloc(&e->d_b_unique_eids, MAX_BATCH * 4 * sizeof(int)); cudaMalloc(&e->d_b_out, MAX_BATCH * sizeof(int));
    cudaMallocHost(&e->h_b_topk_idx, MAX_BATCH * 4 * sizeof(int));
    cudaMallocHost(&e->h_b_unique_eids, MAX_BATCH * 4 * sizeof(int));
    cudaMallocHost(&e->h_b_out, MAX_BATCH * sizeof(int));
    cudaMalloc(&e->d_bcx, 3 * H * sizeof(float)); cudaMalloc(&e->d_conv_y, H * sizeof(float));
    cudaMalloc(&e->d_q, H * sizeof(float)); cudaMalloc(&e->d_k, KV * sizeof(float)); cudaMalloc(&e->d_v, KV * sizeof(float));
    cudaMalloc(&e->d_attn, H * sizeof(float)); cudaMalloc(&e->d_ffn_h1, e->dense_inter * sizeof(float));
    cudaMalloc(&e->d_moe_mid, 4 * e->moe_inter * sizeof(float)); cudaMalloc(&e->d_logits, e->vocab_size * sizeof(float));
    cudaMalloc(&e->d_blk_max, 256 * sizeof(float)); cudaMalloc(&e->d_blk_idx, 256 * sizeof(int));
    cudaMalloc(&e->d_argmax_tok, sizeof(int)); cudaMallocHost(&e->h_argmax_tok, sizeof(int));
    cudaMalloc(&e->d_token_id, sizeof(int)); cudaMalloc(&e->d_pos, sizeof(int));
    cudaMalloc(&e->d_resident_only, sizeof(int)); cudaMemset(e->d_resident_only, 0, sizeof(int));
    cudaMalloc(&e->d_topk_idx, MAX_LAYERS * 4 * sizeof(int)); cudaMalloc(&e->d_topk_w, MAX_LAYERS * 4 * sizeof(float));
    cudaMalloc(&e->d_slot_ids, MAX_LAYERS * 4 * sizeof(int)); cudaMalloc(&e->d_miss_flags, MAX_LAYERS * sizeof(int));
    cudaMemset(e->d_miss_flags, 0, MAX_LAYERS * sizeof(int));
    cudaMallocHost(&e->h_topk_idx, MAX_LAYERS * 4 * sizeof(int)); cudaMallocHost(&e->h_miss_flags, MAX_LAYERS * sizeof(int));
    cudaMalloc(&e->d_slot_of, MAX_LAYERS * MAX_EXPERTS * sizeof(int));
    cudaMemset(e->d_slot_of, 0xFF, MAX_LAYERS * MAX_EXPERTS * sizeof(int));
    cudaMalloc(&e->d_slot_ptrs, MAX_SLOTS * sizeof(ExpertDevicePtrs));
    cudaMalloc(&e->d_expert_ptrs, MAX_LAYERS * MAX_EXPERTS * sizeof(ExpertDevicePtrs));
    cudaMemset(e->d_expert_ptrs, 0, MAX_LAYERS * MAX_EXPERTS * sizeof(ExpertDevicePtrs));

    int M = e->moe_inter;
    if (e->use_q2) {
        e->w1_p_bytes = (size_t)M * (H / 4); e->w1_s_bytes = (size_t)M * (H / 64) * 4;
        e->w2_p_bytes = (size_t)H * (M / 4); e->w2_s_bytes = (size_t)H * (M / 64) * 4;
        if (e->max_cached_experts <= 640) e->max_cached_experts = 1040;
        e->max_ram_experts = MAX_RAM_SLOTS;
    } else {
        e->w1_p_bytes = (size_t)M * (H / 2); e->w1_s_bytes = (size_t)M * (H / GROUP_SIZE) * sizeof(half);
        e->w2_p_bytes = (size_t)H * (M / 2); e->w2_s_bytes = (size_t)H * (M / GROUP_SIZE) * sizeof(half);
    }
    e->w3_p_bytes = e->w1_p_bytes; e->w3_s_bytes = e->w1_s_bytes;
    e->expert_bytes = e->w1_p_bytes + e->w1_s_bytes + e->w2_p_bytes + e->w2_s_bytes + e->w3_p_bytes + e->w3_s_bytes;

    size_t pool_bytes = (size_t)e->max_cached_experts * e->expert_bytes;
    if (cudaMalloc(&e->expert_gpu_pool, pool_bytes) != cudaSuccess) return NULL;
    cudaMallocHost(&e->h_expert_stage, 4 * e->expert_bytes);
    e->ram_pool = NULL; e->ram_pool_dev = NULL;
    if (max_ram_mb > 0) {
        size_t target_bytes = (size_t)max_ram_mb * 1048576ULL;
        int fit = (int)(target_bytes / e->expert_bytes);
        if (fit > MAX_RAM_SLOTS) fit = MAX_RAM_SLOTS;
        if (fit > 0) {
            e->ram_pool = (uint8_t*)malloc((size_t)fit * e->expert_bytes);
            if (e->ram_pool) e->max_ram_experts = fit;
        }
    }

    ExpertDevicePtrs host_ptrs[MAX_SLOTS];
    for (int s = 0; s < e->max_cached_experts; ++s) {
        uint8_t* base = e->expert_gpu_pool + (size_t)s * e->expert_bytes;
        ExpertGPUSlot* sl = &e->slots[s];
        sl->w1_p = base; base += e->w1_p_bytes; sl->w1_s = (half*)base; base += e->w1_s_bytes;
        sl->w2_p = base; base += e->w2_p_bytes; sl->w2_s = (half*)base; base += e->w2_s_bytes;
        sl->w3_p = base; base += e->w3_p_bytes; sl->w3_s = (half*)base;
        host_ptrs[s] = {sl->w1_p, sl->w1_s, sl->w2_p, sl->w2_s, sl->w3_p, sl->w3_s};
    }
    cudaMemcpy(e->d_slot_ptrs, host_ptrs, (size_t)e->max_cached_experts * sizeof(ExpertDevicePtrs), cudaMemcpyHostToDevice);

    capture_graphs(e);
    return e;
}

EXPORT void* lfm2_create(const char* store_dir, int max_cached_experts, int max_seq_len) {
    return lfm2_create_ex(store_dir, max_cached_experts, max_seq_len, 4096);
}

EXPORT void lfm2_set_task_lock(void* handle, int lock) {
    Lfm2CudaEngine* e = (Lfm2CudaEngine*)handle;
    if (!e) return;
    cudaMemcpyAsync(e->d_resident_only, &lock, sizeof(int), cudaMemcpyHostToDevice, e->stream);
    cudaStreamSynchronize(e->stream);
}

EXPORT void lfm2_reset_state(void* handle) {
    Lfm2CudaEngine* e = (Lfm2CudaEngine*)handle;
    if (!e) return;
    e->cur_pos = 0;
    for (int i = 0; i < e->num_layers; ++i)
        if (e->conv_states[i]) cudaMemsetAsync(e->conv_states[i], 0, e->hidden_size * 3 * sizeof(float), e->stream);
    cudaStreamSynchronize(e->stream);
}

EXPORT int lfm2_forward_token(void* handle, int token_id, int compute_logits, float* host_logits_out) {
    Lfm2CudaEngine* e = (Lfm2CudaEngine*)handle;
    if (!e) return -1;
    int H = e->hidden_size, pos = e->cur_pos;

    cudaMemcpyAsync(e->d_token_id, &token_id, sizeof(int), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, e->stream);

    // Backup conv states in case of a rare cache miss
    for (int i = 0; i < e->num_layers; ++i) {
        if (e->conv_states[i]) cudaMemcpyAsync(e->conv_states_bak[i], e->conv_states[i], H * 3 * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
    }

    // SINGLE CUDA Graph launch for ALL 40 layers!
    cudaGraphLaunch(e->graph_body, e->stream);
    cudaMemcpyAsync(e->h_miss_flags, e->d_miss_flags, e->num_layers * sizeof(int), cudaMemcpyDeviceToHost, e->stream);
    cudaStreamSynchronize(e->stream);

    int any_miss = 0;
    for (int i = e->num_dense; i < e->num_layers; ++i) { if (e->h_miss_flags[i]) { any_miss = 1; break; } }

    if (any_miss) {
        run_body_on_miss(e);
    } else {
        e->stat_hits += (uint64_t)(e->num_layers - e->num_dense) * 4;
    }

    e->cur_pos = pos + 1;

    if (compute_logits) {
        cudaMemcpyAsync(e->h_topk_idx, e->d_topk_idx, e->num_layers * 4 * sizeof(int), cudaMemcpyDeviceToHost, e->stream);
        cudaGraphLaunch(e->graph_logits, e->stream);
        if (host_logits_out) {
            cudaMemcpyAsync(host_logits_out, e->d_logits, e->vocab_size * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
            maybe_promote_hot_experts(e, (pos & 3) == 0, pos);
        } else {
            cudaMemcpyAsync(e->h_argmax_tok, e->d_argmax_tok, sizeof(int), cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
            maybe_promote_hot_experts(e, (pos & 3) == 0, pos);
            return *e->h_argmax_tok;
        }
    }
    return 0;
}

EXPORT int lfm2_verify_batch(void* handle, const int* tokens, int K, int* out_argmax) {
    Lfm2CudaEngine* e = (Lfm2CudaEngine*)handle;
    if (!e || K <= 0 || K > MAX_BATCH) return -1;
    int H = e->hidden_size, M = e->moe_inter, base_pos = e->cur_pos;

    for (int t = 0; t < K; ++t) {
        int tid = tokens[t];
        cudaMemcpyAsync(e->d_token_id, &tid, sizeof(int), cudaMemcpyHostToDevice, e->stream);
        q4_embed_indirect_kernel<<<(H / 8 + 255) / 256, 256, 0, e->stream>>>(
            e->d_bx + t * H, e->embed.packed, e->embed.scales, e->d_token_id, H);
    }

    for (int i = 0; i < e->num_layers; ++i) {
        const LayerWeights* lw = &e->layers[i];
        for (int t = 0; t < K; ++t) {
            float* xt = e->d_bx + t * H;
            float* nt = e->d_bnorm + t * H;
            rmsnorm_kernel<<<1, 256, 0, e->stream>>>(nt, xt, lw->op_norm, H, e->norm_eps);
            if (lw->layer_type == 0) {
                launch_gemv(e, e->d_bcx, nt, &lw->conv_in_proj, 0, 1.0f);
                shortconv_step_kernel<<<(H + 255) / 256, 256, 0, e->stream>>>(e->d_conv_y, e->d_bcx, e->conv_states[i], lw->conv_weight, H);
                cudaMemcpyAsync(e->conv_states_hist[t][i], e->conv_states[i], H * 3 * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                launch_gemv(e, xt, e->d_conv_y, &lw->conv_out_proj, 1, 1.0f);
            } else {
                int kv_dim = e->num_kv_heads * e->head_dim;
                int p_t = base_pos + t;
                cudaMemcpyAsync(e->d_pos, &p_t, sizeof(int), cudaMemcpyHostToDevice, e->stream);
                dp4a_qkv_fused_kernel<<<(H + 2 * kv_dim + 7) / 8, 256, 0, e->stream>>>(
                    e->d_q, e->d_k, e->d_v, nt,
                    lw->q_proj.packed, lw->q_proj.scales, lw->k_proj.packed, lw->k_proj.scales, lw->v_proj.packed, lw->v_proj.scales, H, kv_dim, H);
                qk_norm_rope_kv_indirect_kernel<<<e->num_heads + e->num_kv_heads, e->head_dim, 0, e->stream>>>(
                    e->d_q, e->d_k, e->d_v, lw->q_norm, lw->k_norm,
                    e->k_caches[i], e->v_caches[i], e->k_scales[i], e->v_scales[i],
                    e->num_heads, e->num_kv_heads, e->head_dim, e->d_pos, e->rope_theta, e->norm_eps);
                gqa_attention_indirect_kernel<<<e->num_heads, e->head_dim, 0, e->stream>>>(
                    e->d_attn, e->d_q, e->k_caches[i], e->v_caches[i], e->k_scales[i], e->v_scales[i],
                    e->num_heads, e->num_kv_heads, e->head_dim, e->d_pos);
                launch_gemv(e, xt, e->d_attn, &lw->out_proj, 1, 1.0f);
            }
            rmsnorm_kernel<<<1, 256, 0, e->stream>>>(nt, xt, lw->ffn_norm, H, e->norm_eps);
        }

        if (!lw->is_moe) {
            for (int t = 0; t < K; ++t) {
                dp4a_dense_up_gate_silu_kernel<<<(e->dense_inter + 7) / 8, 256, 0, e->stream>>>(
                    e->d_ffn_h1, e->d_bnorm + t * H, lw->dense_w1.packed, lw->dense_w1.scales, lw->dense_w3.packed, lw->dense_w3.scales, e->dense_inter, H);
                launch_gemv(e, e->d_bx + t * H, e->d_ffn_h1, &lw->dense_w2, 1, 1.0f);
            }
        } else {
            ExpertDevicePtrs* l_ptrs = e->d_expert_ptrs + i * MAX_EXPERTS;
            for (int t = 0; t < K; ++t) {
                moe_router_top4_kernel<<<1, 256, 0, e->stream>>>(
                    e->d_bnorm + t * H, lw->gate_w, lw->expert_bias,
                    e->d_b_topk_idx + t * 4, e->d_b_topk_w + t * 4,
                    l_ptrs, e->d_miss_flags + i, NULL, e->num_experts, H, e->routed_scaling);
            }
            cudaMemcpyAsync(e->h_b_topk_idx, e->d_b_topk_idx, K * 4 * sizeof(int), cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
            int n_unique = 0;
            for (int m = 0; m < K * 4; ++m) {
                int eid = e->h_b_topk_idx[m];
                int seen = 0;
                for (int u = 0; u < n_unique; ++u) if (e->h_b_unique_eids[u] == eid) { seen = 1; break; }
                if (!seen) {
                    e->h_b_unique_eids[n_unique++] = eid;
                    if (e->slot_of[i][eid] == -1 && e->ram_slot_of[i][eid] == -1) {
                        get_expert_slot(e, i, eid);
                    }
                }
            }
            cudaMemcpyAsync(e->d_b_unique_eids, e->h_b_unique_eids, n_unique * sizeof(int), cudaMemcpyHostToDevice, e->stream);
            dp4a_batch_unique_up_gate_silu_kernel<<<(n_unique * M + 7) / 8, 256, 0, e->stream>>>(
                e->d_bmoe_mid, e->d_bnorm, l_ptrs, e->d_b_unique_eids, e->d_b_topk_idx, n_unique, K, M, H);
            dp4a_batch_unique_down_add_kernel<<<(H + 7) / 8, 256, 0, e->stream>>>(
                e->d_bx, e->d_bmoe_mid, l_ptrs, e->d_b_unique_eids, e->d_b_topk_idx, e->d_b_topk_w, n_unique, K, H, M);
        }
    }

    for (int t = 0; t < K; ++t) {
        rmsnorm_kernel<<<1, 256, 0, e->stream>>>(e->d_norm, e->d_bx + t * H, e->final_norm, H, e->norm_eps);
        launch_gemv(e, e->d_logits, e->d_norm, &e->embed, 0, 1.0f);
        argmax_stage1_kernel<<<128, 256, 0, e->stream>>>(e->d_logits, e->d_blk_max, e->d_blk_idx, e->vocab_size);
        argmax_stage2_kernel<<<1, 256, 0, e->stream>>>(e->d_blk_max, e->d_blk_idx, e->d_b_out + t, 128);
    }
    cudaMemcpyAsync(out_argmax, e->d_b_out, K * sizeof(int), cudaMemcpyDeviceToHost, e->stream);
    cudaStreamSynchronize(e->stream);
    return 0;
}

EXPORT void lfm2_commit_batch(void* handle, int base_pos, int accepted_count) {
    Lfm2CudaEngine* e = (Lfm2CudaEngine*)handle;
    if (!e || accepted_count <= 0 || accepted_count > MAX_BATCH) return;
    int H = e->hidden_size;
    int idx = accepted_count - 1;
    for (int i = 0; i < e->num_layers; ++i) {
        if (e->conv_states[i]) {
            cudaMemcpyAsync(e->conv_states[i], e->conv_states_hist[idx][i], H * 3 * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
        }
    }
    cudaStreamSynchronize(e->stream);
    e->cur_pos = base_pos + accepted_count;
}

struct EngineStats {
    uint64_t hits, misses, evictions, disk_bytes;
    int32_t cached_experts, max_cached_experts;
    double core_vram_mb, pool_vram_mb;
};

EXPORT void lfm2_get_stats(void* handle, EngineStats* out) {
    Lfm2CudaEngine* e = (Lfm2CudaEngine*)handle;
    if (!e || !out) return;
    out->hits = e->stat_hits; out->misses = e->stat_misses;
    out->evictions = e->stat_evictions; out->disk_bytes = e->stat_disk_bytes;
    out->cached_experts = e->cached_count; out->max_cached_experts = e->max_cached_experts;
    out->core_vram_mb = (double)e->core_gpu_bytes / 1048576.0;
    out->pool_vram_mb = ((double)e->max_cached_experts * e->expert_bytes) / 1048576.0;
}

EXPORT void lfm2_destroy(void* handle) {
    Lfm2CudaEngine* e = (Lfm2CudaEngine*)handle;
    if (!e) return;
    cudaStreamSynchronize(e->stream);
    if (e->graph_body) cudaGraphExecDestroy(e->graph_body);
    if (e->graph_logits) cudaGraphExecDestroy(e->graph_logits);
    for (int i = 0; i < e->num_layers; ++i) {
        if (e->layer_files[i]) fclose(e->layer_files[i]);
        if (e->conv_states[i]) cudaFree(e->conv_states[i]);
        if (e->conv_states_bak[i]) cudaFree(e->conv_states_bak[i]);
        for (int b = 0; b < MAX_BATCH; ++b) if (e->conv_states_hist[b][i]) cudaFree(e->conv_states_hist[b][i]);
        if (e->k_caches[i]) cudaFree(e->k_caches[i]);
        if (e->v_caches[i]) cudaFree(e->v_caches[i]);
        if (e->k_scales[i]) cudaFree(e->k_scales[i]);
        if (e->v_scales[i]) cudaFree(e->v_scales[i]);
    }
    if (e->ram_pool) free(e->ram_pool);
    if (e->core_gpu_arena) cudaFree(e->core_gpu_arena);
    if (e->expert_gpu_pool) cudaFree(e->expert_gpu_pool);
    if (e->h_expert_stage) cudaFreeHost(e->h_expert_stage);
    cudaFree(e->d_x); cudaFree(e->d_norm); cudaFree(e->d_bcx); cudaFree(e->d_conv_y);
    cudaFree(e->d_bx); cudaFree(e->d_bnorm); cudaFree(e->d_bmoe_mid);
    cudaFree(e->d_b_tok); cudaFree(e->d_b_pos); cudaFree(e->d_b_topk_idx); cudaFree(e->d_b_topk_w);
    cudaFree(e->d_b_unique_eids); cudaFree(e->d_b_out);
    cudaFreeHost(e->h_b_topk_idx); cudaFreeHost(e->h_b_unique_eids); cudaFreeHost(e->h_b_out);
    cudaFree(e->d_q); cudaFree(e->d_k); cudaFree(e->d_v); cudaFree(e->d_attn);
    cudaFree(e->d_ffn_h1); cudaFree(e->d_moe_mid); cudaFree(e->d_logits);
    cudaFree(e->d_blk_max); cudaFree(e->d_blk_idx); cudaFree(e->d_argmax_tok);
    cudaFree(e->d_token_id); cudaFree(e->d_pos); cudaFree(e->d_resident_only);
    cudaFree(e->d_topk_idx); cudaFree(e->d_topk_w); cudaFree(e->d_slot_ids); cudaFree(e->d_miss_flags);
    cudaFree(e->d_slot_ptrs); cudaFree(e->d_expert_ptrs); cudaFree(e->d_slot_of);
    cudaFreeHost(e->h_argmax_tok); cudaFreeHost(e->h_topk_idx); cudaFreeHost(e->h_miss_flags);
    cudaStreamDestroy(e->stream);
    free(e);
}

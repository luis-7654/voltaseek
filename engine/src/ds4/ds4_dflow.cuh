// src/ds4/ds4_dflow.cuh - decode flow on the device (see ds4_dflow.hpp): the second GPU of a tensor-parallel pair pulls
// the experts the host picked for it out of their pinned RAM copies into its staging slots, then writes the plan its
// expert kernels run on.  The host only writes flags: a GPU call from the host while the device waits on it could
// block in the driver with the threads that enqueue the layers (as ds4_pcie.cuh).  Included by ds4_model.cu and the
// device test alone.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "ds4_dflow.hpp"
#include "ds4_pcie.cuh"   // (pull_clock, pull_nap, raw_launch)

namespace maya::ds4::dflow {

constexpr int kFlagWords = 4;   // device: [0] the pull's experts, [1] the copy's blocks done

struct Fetch {
    const Pull* pull;                 // host-mapped
    unsigned seq;
    const unsigned long long* plan;   // this GPU's plan of the half [T][8], 0: an expert not in its VRAM
    const int* ids;                   // this GPU's picks of the half [T][8]
    int T, k;
    unsigned* flags;                  // device [kFlagWords]
    uint8_t* slots;                   // device [n_slots][stride]
    size_t stride;
    int n_slots;
    Mats m;
    unsigned long long* plan2;        // out [T][8]: a streamed entry's slot, else 0
    int* row;                         // out [T]: 1 when a token has a streamed entry
};

// One block, so nothing else of the GPU waits with it: until the host's pull for this half is there, then how many
// experts stream (flags[0]), the streamed entries' slots and the rows they cover.  A half whose picks are all in VRAM
// waits for nothing: the host may answer it late, and it has nothing to stream.
__global__ void __launch_bounds__(kEnt) flow_plan_kernel(const Fetch a) {
    __shared__ int s_n, s_exp[kMaxSlots];
    const int tid = threadIdx.x, ne = a.T * 8;
    volatile const Pull* vp = a.pull;
    if (tid == 0) {
        bool need = false;
        for (int e = 0; e < ne; ++e) need = need || ((e & 7) < a.k && a.plan[e] == 0ull);
        int n = 0;
        if (need) {
            while (vp->seq != a.seq) pcie::pull_nap();
            __threadfence_system();
            ((volatile Pull*) a.pull)->t_beg = pcie::pull_clock();
            n = vp->n;
        }
        s_n = n < 0 ? 0 : n > a.n_slots ? a.n_slots : n;
        for (int j = 0; j < s_n; ++j) s_exp[j] = vp->exp[j];
        a.flags[0] = (unsigned) s_n;
        a.flags[1] = 0u;
    }
    __syncthreads();
    const int n = s_n;
    if (tid < ne) {   // (kEnt threads: a thread an entry)
        unsigned long long slot = 0ull;
        if ((tid & 7) < a.k && a.plan[tid] == 0ull)
            for (int j = 0; j < n; ++j)
                if (a.ids[tid] == s_exp[j]) slot = (unsigned long long) (a.slots + (size_t) j * a.stride);
        a.plan2[tid] = slot;
    }
    __syncthreads();
    if (tid < a.T) {
        int any = 0;
        for (int i = 0; i < 8; ++i) any |= a.plan2[tid * 8 + i] != 0ull;
        a.row[tid] = any;
    }
}

// grid: up to one block a multiprocessor, after flow_plan_kernel on the same stream.  Each streamed expert's pieces -
// its three matrices' rows, a run a NUMA part - from pinned memory into its slot; the last block stores the pull's done.
__global__ void __launch_bounds__(256) flow_copy_kernel(const Fetch a) {
    __shared__ unsigned long long s_src[kMaxSlots][kSegs];
    const int tid = threadIdx.x, n = (int) a.flags[0];
    if (n <= 0) return;
    volatile const Pull* vp = a.pull;
    for (int i = tid; i < n * kSegs; i += blockDim.x) s_src[i / kSegs][i % kSegs] = vp->src[i / kSegs][i % kSegs];
    __syncthreads();
    for (int i = 0; i < n; ++i)
        for (int r = 0; r < 3; ++r)
            for (int X = 0; X < a.m.parts; ++X) {
                const uint4* src = (const uint4*) s_src[i][r * kMaxParts + X];
                uint4* dst = (uint4*) (a.slots + (size_t) i * a.stride + a.m.tr[r] + (size_t) X * a.m.nb[r]);
                const size_t n16 = (size_t) (a.m.nb[r] / 16);
                for (size_t j = (size_t) blockIdx.x * blockDim.x + tid; j < n16; j += (size_t) gridDim.x * blockDim.x)
                    dst[j] = src[j];
            }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&a.flags[1], 1u) == gridDim.x - 1) {
            ((volatile Pull*) a.pull)->t_end = pcie::pull_clock();
            __threadfence_system();
            ((volatile Pull*) a.pull)->done = a.seq;
            __threadfence_system();
        }
    }
}

/// (the late flow, ds4_model.cu) the streamed experts' sum out[T][dim] and its rows into a host-mapped answer both GPUs
/// read a layer later: the rows that have one, then their flags, then - in a launch of its own, so every store before
/// it is done - seq
__global__ void __launch_bounds__(256) flow_answer_kernel(const float* out, const int* row, int dim, float* part,
                                                          size_t stride, int* cpu) {
    const int t = blockIdx.y, i = threadIdx.x;
    if (i == 0 && blockIdx.x == 0) *(volatile int*) (cpu + t) = row[t];
    if (row[t] == 0) return;
    const float4* s = (const float4*) (out + (size_t) t * dim);
    float4* o = (float4*) (part + (size_t) t * stride);
    for (int q = blockIdx.x * blockDim.x + i; q < dim / 4; q += gridDim.x * blockDim.x) o[q] = s[q];
    __threadfence_system();
}
__global__ void flow_seq_kernel(unsigned* p, unsigned seq) {
    __threadfence_system();
    *(volatile unsigned*) p = seq;
    __threadfence_system();
}
inline void answer(const float* out, const int* row, int T, int dim, float* part, size_t stride, int* cpu,
                   unsigned* p, unsigned seq, cudaStream_t s) {
    raw_launch(flow_answer_kernel, dim3((unsigned) std::max(1, (dim / 4 + 255) / 256), (unsigned) T), dim3(256), (size_t) 0,
               s, out, row, dim, part, stride, cpu);
    raw_launch(flow_seq_kernel, dim3(1), dim3(1), (size_t) 0, s, p, seq);
}

/// The half's pull: its plan and rows once the host's part is there, then its experts in the slots
inline void fetch(const Fetch& a, int blocks, cudaStream_t s) {
    raw_launch(flow_plan_kernel, dim3(1), dim3((unsigned) kEnt), (size_t) 0, s, a);
    raw_launch(flow_copy_kernel, dim3((unsigned) std::max(1, blocks)), dim3(256), (size_t) 0, s, a);
}

}  // namespace maya::ds4::dflow

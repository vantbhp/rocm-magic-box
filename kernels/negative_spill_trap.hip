// SPDX-License-Identifier: Apache-2.0
// Intentional Negative Spill Trap Kernel for Gate-1 ISA-02 Self-Verification.
//
// This kernel MUST fail static ISA auditing with ISA-02 on BOTH gfx942 and gfx950:
//   - private_segment_fixed_size >= 1024 bytes
//   - scratch_load_* / scratch_store_* emitted in AMDGCN disassembly
// Runtime-indexed scratch_arr[256] + #pragma nounroll + asm volatile barrier
// prevent LLVM -O3 from promoting to VGPRs or dead-store-eliminating the array.

#include <hip/hip_runtime.h>

#include <cstdint>

extern "C" __global__ __launch_bounds__(64, 1) void negative_spill_trap(
    const float* __restrict__ data_in,
    const uint32_t* __restrict__ idx_in,
    float* __restrict__ out,
    uint32_t n
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) {
        return;
    }

    float scratch_arr[256];
    const uint32_t seed_idx = idx_in[tid] & 255u;

#pragma nounroll
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint32_t src = (tid + i + seed_idx) % n;
        scratch_arr[(i ^ seed_idx) & 255u] = data_in[src] * 1.0001f + static_cast<float>(i);
    }

    float acc = 0.0f;
#pragma nounroll
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint32_t lookup = (idx_in[(tid + i) % n] + i) & 255u;
        acc += scratch_arr[lookup];
    }

    asm volatile("" : "+v"(acc) : : "memory");
    out[tid] = acc;
}

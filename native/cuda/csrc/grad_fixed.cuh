// Order-independent gradient scatter, shared by tiny_nedo_cuda.cu and tiny_nedo_batched_cuda.cu.
//
// Every scattered contribution c is added as round(c * 2^32) to a 64-bit two's-complement
// accumulator per vertex component, with one integer atomicAdd. Integer addition is exact and
// associative, so the sum does not depend on the order in which threads arrive, and runs are
// bit-reproducible. The vertex-gradient kernel writes the vertex's own term as a float and
// clears its accumulator; a resolve kernel, after every scatter, adds the accumulator to that
// term. This is the scheme of the WebGPU, Vulkan and Metal backends (wrong-nebula/tinyNeDO#12,
// conformance/DETERMINISTIC_SCATTER.md section 2): they build the same 64-bit value from two
// u32 words with an explicit carry, which CUDA does not need.
//
// Layout: 4 words per vertex: x, y, z, flags. A contribution of 2^24 or more in magnitude, or
// one that is not finite, sets the flags word instead, and the resolve makes that vertex's
// gradient NaN, as a float sum would have been. The extension is built with --use_fast_math,
// so non-finite values are recognised from their exponent bits, not by comparison.
#pragma once

#include <cstdint>

constexpr float GRAD_FIX_LIMIT = 16777216.0f;  // 2^24

__device__ __forceinline__ void grad_fix_add(unsigned long long* acc, uint32_t v, uint32_t k, float c) {
    if (c == 0.0f) return;
    float m = fabsf(c);
    if ((__float_as_uint(c) & 0x7f800000u) == 0x7f800000u || !(m < GRAD_FIX_LIMIT)) {
        atomicOr(&acc[v * 4u + 3u], 1ull);
        return;
    }
    // m * 2^32 is exact in double (a float has 24 significant bits) and below 2^56; the
    // conversion rounds half to even, as roundEven / rint / round do on the other backends.
    long long q = __double2ll_rn(static_cast<double>(m) * 4294967296.0);
    if (c < 0.0f) q = -q;
    atomicAdd(&acc[v * 4u + k], static_cast<unsigned long long>(q));
}

__device__ __forceinline__ void grad_fix_add3(unsigned long long* acc, uint32_t v, float3 g) {
    grad_fix_add(acc, v, 0u, g.x);
    grad_fix_add(acc, v, 1u, g.y);
    grad_fix_add(acc, v, 2u, g.z);
}

// The same conversion as grad_fix_to_f32 in shaders/physics_grad.wgsl: the magnitude's high
// word plus its low word times 2^-32 (the product is exact), then the sign.
__device__ __forceinline__ float grad_fix_to_f32(unsigned long long w) {
    bool neg = (w >> 63) != 0ull;
    unsigned long long a = neg ? 0ull - w : w;
    float r = __uint2float_rn(static_cast<uint32_t>(a >> 32)) +
              __uint2float_rn(static_cast<uint32_t>(a)) * (1.0f / 4294967296.0f);
    return neg ? -r : r;
}

// Vertex i's float term g plus its accumulator, or NaN in xyz if the flag is set.
__device__ __forceinline__ float4 grad_fix_resolve(float4 g, const unsigned long long* acc, uint32_t i) {
    const unsigned long long* a = acc + i * 4u;
    if (a[3] != 0ull) {
        float nan = __uint_as_float(0x7fc00000u);
        return make_float4(nan, nan, nan, g.w);
    }
    return make_float4(g.x + grad_fix_to_f32(a[0]), g.y + grad_fix_to_f32(a[1]),
                       g.z + grad_fix_to_f32(a[2]), g.w);
}

__device__ __forceinline__ void grad_fix_clear(unsigned long long* acc, uint32_t i) {
    unsigned long long* a = acc + i * 4u;
    a[0] = 0ull;
    a[1] = 0ull;
    a[2] = 0ull;
    a[3] = 0ull;
}

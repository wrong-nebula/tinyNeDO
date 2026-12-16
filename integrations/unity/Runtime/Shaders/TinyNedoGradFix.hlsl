// tinyNeDO for Unity: reading the gradient's fixed-point scatter sum (physics_grad.wgsl's grad_resolve).
// Shared by TinyNedoPhysics.compute (grad_resolve) and TinyNedoNet.compute (nedo_reduce, which folds the
// resolve in). Declare RWStructuredBuffer<uint> grad_acc before including it.

#ifndef TINYNEDO_GRAD_FIX
#define TINYNEDO_GRAD_FIX

float grad_fix_to_f32(uint hi, uint lo) {
    bool neg = (hi & 0x80000000u) != 0u;
    uint h = hi;
    uint l = lo;
    if (neg) {
        h = ~hi + (lo == 0u ? 1u : 0u);
        l = 0u - lo;
    }
    float r = (float)h + (float)l * (1.0 / 4294967296.0);
    return neg ? -r : r;
}

// Vertex i's gradient: the vertex term gv plus the scatter sum, NaN if an add overflowed (grad_resolve).
// The sum's words are then cleared for the next iteration's adds (the WGSL clears them in
// vertex_grad_sdf, which runs in the same dispatch as the adds here: see grad_all).
float4 grad_take_resolved(uint i, float4 gv) {
    uint a = i * 8u;
    uint flags = grad_acc[a + 3u];
    float nan_v = asfloat(0x7fc00000u | (flags & 0u));
    [unroll] for (uint c = 0u; c < 3u; c++) {
        float s = grad_fix_to_f32(grad_acc[a + 4u + c], grad_acc[a + c]);
        float g = gv[c] + s;
        gv[c] = flags != 0u ? nan_v : g;
    }
    [unroll] for (uint w = 0u; w < 8u; w++) { grad_acc[a + w] = 0u; }
    return gv;
}

#endif

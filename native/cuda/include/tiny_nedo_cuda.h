#pragma once
#include <cstdint>
#include <cuda_runtime.h>

struct TinyNedoCudaCapsule {
    float ax, ay, az, radius;
    float bx, by, bz, _pad0;
    float vx, vy, vz, _pad1;
};

struct TinyNedoCudaStepParams {
    uint32_t substeps = 2;
    uint32_t iterations = 8;
    float dt = 1.0f / 60.0f;
    float gravity = 9.81f;
    float damping = 0.3f;
    float mu = 30.0f;
    float ka = 30.0f;
    float warp_scale = 1.0f;
    float weft_scale = 1.0f;
    float wind[3] = {0.0f, 0.0f, 0.0f};
    float wind_drag = 0.0f;
    float wind_lift = 0.35f;
    float floor_y = 0.0f;
    float contact_r = 0.012f;
    float contact_k = 1.8e4f;
    float sdf_k = 5.0e4f;
    float friction = 0.35f;
    float query_radius = 0.036f;
    float sphere_pos[4] = {0.0f, -10.0f, 0.0f, 0.0f};
    float sphere_vel[3] = {0.0f, 0.0f, 0.0f};
    int use_wmma = 1;       // 1 = FP16 Tensor Core wmma, 0 = scalar SRAM
    int use_cuda_graph = 1; // 1 = replay captured CUDA Graph
};

struct TinyNedoCudaBuffers {
    uint32_t num_verts = 0;
    uint32_t num_faces = 0;
    uint32_t num_hinges = 0;
    uint32_t num_tets = 0;
    uint32_t num_clusters = 0;
    uint32_t num_supers = 0;            // Tiny-NeDO v3 level-2 super-clusters; 0 = v2 (no level 2)
    uint32_t reduce_parts = 0;
    uint32_t active_capsules = 0;
    uint32_t has_pin_targets = 0;

    // Device pointers (owned by solver or PyTorch tensors)
    void* d_weights_f16 = nullptr;      // [11272] (v2) or [13384] (v3) __half; v3 appends the level-2 weights
    uint32_t* d_faces = nullptr;        // [F*4]
    float* d_face_dm = nullptr;         // [F*4]
    float* d_face_area = nullptr;       // [F]
    uint32_t* d_hinges = nullptr;       // [H*4]
    float* d_hinge_w = nullptr;         // [H]
    uint32_t* d_tets = nullptr;         // [T*4]
    float* d_tet_dm = nullptr;          // [T*12]
    float* d_tet_mat = nullptr;         // [T*4]
    uint32_t* d_csr_row = nullptr;      // [N+1]
    uint32_t* d_csr_nbr = nullptr;      // [nnz]
    uint32_t* d_cluster_id = nullptr;   // [N]
    float* d_cluster_inv = nullptr;     // [C]
    uint32_t* d_coarse_row = nullptr;   // [C+1]
    uint32_t* d_coarse_nbr = nullptr;   // [c_nnz]
    uint32_t* d_super_id = nullptr;     // [C] (v3 only, like the four below)
    float* d_super_inv = nullptr;       // [S]
    uint32_t* d_super_row = nullptr;    // [S+1]
    uint32_t* d_super_nbr = nullptr;    // [s_nnz]

    float* d_pos_curr = nullptr;        // [N*4]
    float* d_vel_curr = nullptr;        // [N*4]
    float* d_inertial = nullptr;        // [N*4]
    float* d_candidate = nullptr;       // [N*4]
    float* d_pred_disp = nullptr;       // [N*4]
    float* d_grad = nullptr;            // [N*4]
    unsigned long long* d_grad_acc = nullptr;  // [N*4] fixed-point scatter accumulator (csrc/grad_fixed.cuh)
    float* d_raw_grad = nullptr;        // [N*4]
    float* d_last_grad = nullptr;       // [N*4]
    float* d_last_update = nullptr;     // [N*4]
    float* d_log_scale = nullptr;       // [8] (curr vec4 + next vec4)
    float* d_update_out = nullptr;      // [N*4]
    float* d_pin_targets = nullptr;     // [N*4]

    float* d_reduce_stats = nullptr;    // [reduce_parts * 4]
    float* d_h0 = nullptr;              // [N*32]
    float* d_v = nullptr;               // [N*32]
    float* d_dir = nullptr;             // [N*4]
    int32_t* d_pool_acc = nullptr;      // [32]
    int32_t* d_coarse_acc = nullptr;    // [C*32]
    float* d_coarse_h = nullptr;        // [C*32]
    float* d_coarse_out = nullptr;      // [C*32]
    uint32_t* d_frac_u32 = nullptr;     // [N]
    int32_t* d_super_acc = nullptr;     // [S*32] (v3 only, like the two below)
    float* d_super_h = nullptr;         // [S*32]
    float* d_super_out = nullptr;       // [S*32]
};

void tinynedo_cuda_upload_capsules(const TinyNedoCudaCapsule* caps, uint32_t count, cudaStream_t stream);

void tinynedo_cuda_forward_launch(
    const TinyNedoCudaBuffers& b,
    int use_wmma,
    cudaStream_t stream
);

void tinynedo_cuda_step_launch(
    const TinyNedoCudaBuffers& b,
    const TinyNedoCudaStepParams& p,
    cudaStream_t stream
);

// The physics gradient alone (inertia + gravity + colliders, cloth, tets; no network) at
// d_candidate, written to d_grad, for one substep of `p` (dt = p.dt / p.substeps). The caller
// fills d_pos_curr, d_inertial and d_candidate first. Mirrors tinynedo_metal_eval_grad_only.
void tinynedo_cuda_eval_grad_launch(
    const TinyNedoCudaBuffers& b,
    const TinyNedoCudaStepParams& p,
    cudaStream_t stream
);

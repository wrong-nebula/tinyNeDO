#pragma once
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TinyNedoVulkanSolver TinyNedoVulkanSolver;

enum TinyNedoVulkanMode {
    TINYNEDO_VK_MODE_AUTO        = -1, // Fastest correct backend measured for this solver
    TINYNEDO_VK_MODE_REPO_GLSL450 = 0, // Existing repo GLSL 450 Stage-3 (unpackHalf2x16 + barrier pool)
    TINYNEDO_VK_MODE_SCALAR_F16   = 1, // Optimized Non-CoopMat Vulkan (FP16 SRAM + subgroupAdd)
    TINYNEDO_VK_MODE_COOPMAT      = 2, // VK_KHR_cooperative_matrix, 16- or 32-lane subgroups
    TINYNEDO_VK_MODE_COOPMAT_XMX  = TINYNEDO_VK_MODE_COOPMAT, // Compatibility alias
    TINYNEDO_VK_MODE_COOPMAT2     = 3, // VK_NV_cooperative_matrix2 flexible dimensions
    TINYNEDO_VK_MODE_COUNT        = 4,
};

enum TinyNedoVulkanMatrixFeatures {
    TINYNEDO_VK_MATRIX_COOPMAT = 1,
    TINYNEDO_VK_MATRIX_COOPMAT2 = 2,
    TINYNEDO_VK_MATRIX_SUBGROUP32 = 4, // Preserve the queried shader layout on shared devices
};

// Query supported shader configurations, not just extension names.
int tinynedo_vulkan_matrix_features(void* vk_instance, void* vk_physical_device);

typedef struct TinyNedoVulkanMeshDesc {
    uint32_t num_verts;
    uint32_t num_faces;
    uint32_t num_hinges;
    uint32_t num_clusters;

    const float* positions;         // [N * 4] xyz, mass
    const float* pinned;            // [N]
    const uint32_t* faces;          // [F * 4]
    const float* face_dm_inv;       // [F * 4]
    const float* face_area;         // [F]
    const uint32_t* hinges;         // [H * 4] (opp0, opp1, lo, hi)
    const float* hinge_weight;      // [H]
    const uint32_t* csr_row_ptr;    // [N + 1]
    const uint32_t* csr_neighbors;  // [csr_nnz]
    uint32_t csr_nnz;
    const uint32_t* cluster_id;     // [N]
    const float* cluster_inv_size;  // [C]
    const uint32_t* coarse_row_ptr; // [C + 1]
    const uint32_t* coarse_neighbors;// [coarse_nnz]
    uint32_t coarse_nnz;

    // Optional volumetric tetrahedra (for Jelly / Trampoline / soft solids)
    uint32_t num_tets;
    const uint32_t* tets;           // [T * 4]
    const float* tet_dm_inv;        // [T * 12] (3 vec4 rows per tet)
    const float* tet_mat;           // [T * 4]  (vol, mu, lam, 0)

    // Optional Level-3 Super-Cluster hierarchy (for Tiny-NeDO v3 3-level V-cycle)
    uint32_t num_supers;
    const uint32_t* super_id;       // [C]
    const float* super_inv_size;    // [S]
    const uint32_t* super_row_ptr;  // [S + 1]
    const uint32_t* super_neighbors;// [super_nnz]
    uint32_t super_nnz;

    // Optional surface edges & immutable rest_pos (xyz, layer_id) for VT/EE contact & pinch-pull
    uint32_t num_edges;
    const uint32_t* edges;          // [E * 2]
    const float* rest_pos;          // [N * 4] (if NULL, defaults to positions.xyz, layer=0)
    float rest_excl_r2;             // Rest-distance^2 exclusion for same-layer VT/EE (0 => 0.0025)

    // Optional GPU 2-way coupled rigid bodies (5 vec4s = 20 floats per body)
    uint32_t num_rigid_bodies;
    const float* rigid_bodies;      // [num_rigid_bodies * 20]

    // Optional 64^3 rgba16float 3D Voxel SDF (nx, ny, nz, signed_dist)
    uint32_t voxel_sdf_res;         // 0 => disabled
    const uint16_t* voxel_sdf_f16;  // [res^3 * 4]
    float voxel_sdf_bmin[3];
    float voxel_sdf_bmax[3];

    // Optional Elastic Rods / Hair strands
    uint32_t num_rod_segs;
    const uint32_t* rod_segs;       // [num_rod_segs * 2]
    const float* rod_seg_meta;      // [num_rod_segs * 4]
    uint32_t num_rod_bends;
    const uint32_t* rod_bends;      // [num_rod_bends * 4]
    const float* rod_bend_meta;     // [num_rod_bends * 4]
    uint32_t num_strands;
    uint32_t nodes_per_strand;
} TinyNedoVulkanMeshDesc;

typedef struct TinyNedoVulkanCapsule {
    float p0[3], r;
    float p1[3], _pad;
    float vel[3], _pad2;
} TinyNedoVulkanCapsule;

typedef struct TinyNedoVulkanStepParams {
    uint32_t substeps;
    uint32_t iterations;
    float dt;
    float gravity;
    float damping;
    float mu;
    float ka;
    float warp_scale;
    float weft_scale;
    float wind[3];
    float wind_drag;
    float wind_lift;
    float floor_y;
    float contact_r;
    float contact_k;
    float sdf_k;
    float friction;
    float friction_eps;             // 0 => default 0.01
    float query_radius;
    float sphere_pos[4];            // xyz, r
    float sphere_vel[3];            // linear velocity OR angular velocity if sphere_is_spin != 0
    int sphere_is_spin;             // 1 => sphere_vel is angular omega
    float box_pos[4];               // xyz, active (>0.5)
    float box_half[3];              // half extents
    float box_rot0[3];              // local X axis
    float box_rot1[3];              // local Y axis
    float box_rot2[3];              // local Z axis
    float box_vel[3];               // ABD box linear velocity (for contact friction)
    float pull_target[4];           // xyz, stiffness (w <= 0 disables)
    uint32_t pull_vertex;           // vertex index (0xFFFFFFFF disables)
    float pull_radius;              // Gaussian pinch-pull radius (0 => single vertex)
    int ee_enabled;                 // 1 => enable EE self-contact & Planar-DAT EE truncation
    int mode;                       // TinyNedoVulkanMode

    // Optional full-parity extensions (zero-init disables all)
    int enable_tear;
    int enable_plastic;
    float yield_thresh;
    float yield_rate;
    float tear_thresh;
    float min_dm_scale;
    int use_pin_targets;            // 1 => prepare_step reads pin_targets buffer
    int use_voxel_sdf;              // 1 => dispatch 3D Voxel SDF grad & project
    int use_rigid_bodies;           // 1 => dispatch 2-way GPU rigid body coupling
    int use_rods;                   // 1 => dispatch elastic rod stretch/bend/drag
    float rod_wind_drag;            // strand cross-wind drag coeff
} TinyNedoVulkanStepParams;

TinyNedoVulkanSolver* tinynedo_vulkan_create(
    const TinyNedoVulkanMeshDesc* mesh,
    const char* weights_f16_path,
    const char* spv_dir
);

// The matrix_features flags must describe features enabled on the shared device.
TinyNedoVulkanSolver* tinynedo_vulkan_create_with_device(
    void* vk_physical_device,
    void* vk_device,
    void* vk_queue,
    uint32_t queue_family_index,
    int matrix_features,
    const TinyNedoVulkanMeshDesc* mesh,
    const char* weights_f16_path,
    const char* spv_dir
);

void tinynedo_vulkan_destroy(TinyNedoVulkanSolver* s);

const char* tinynedo_vulkan_device_name(const TinyNedoVulkanSolver* s);
/* Driver name and version (e.g. "llvmpipe Mesa 25.2.8"); empty when the solver was created on a caller-owned device. */
const char* tinynedo_vulkan_driver_info(const TinyNedoVulkanSolver* s);
int tinynedo_vulkan_has_coopmat(const TinyNedoVulkanSolver* s);
int tinynedo_vulkan_has_coopmat2(const TinyNedoVulkanSolver* s);
int tinynedo_vulkan_preferred_mode(const TinyNedoVulkanSolver* s);
// Resolved vertices per cooperative-matrix update workgroup. Non-matrix paths ignore this setting.
uint32_t tinynedo_vulkan_update_vertices(const TinyNedoVulkanSolver* s);
const char* tinynedo_vulkan_mode_name(int mode);

// Returns the VkBuffer handle (as uint64_t) for pos_curr [N * vec4] for zero-readback rendering.
uint64_t tinynedo_vulkan_get_pos_buffer(const TinyNedoVulkanSolver* s);
uint64_t tinynedo_vulkan_get_face_area_buffer(const TinyNedoVulkanSolver* s);
uint64_t tinynedo_vulkan_get_rigid_body_buffer(const TinyNedoVulkanSolver* s);
uint64_t tinynedo_vulkan_get_ribbon_pos_buffer(const TinyNedoVulkanSolver* s);
uint64_t tinynedo_vulkan_get_ribbon_norm_buffer(const TinyNedoVulkanSolver* s);

// Explicit synchronous readback of pos_curr [N * 4], valid until the next call or solver destruction.
// Normal simulation and rendering do not read positions back to the CPU.
const float* tinynedo_vulkan_get_pos_ptr(const TinyNedoVulkanSolver* s);

typedef struct TinyNedoVulkanMemoryInfo {
    uint64_t device_local_bytes; // Storage buffer capacities, excluding allocation padding/images/staging/uniforms.
    uint64_t mapped_storage_bytes; // Zero in device mode; uniforms/staging are not included.
} TinyNedoVulkanMemoryInfo;

// TINYNEDO_VK_MEMORY=auto|device|mapped selects storage policy before solver creation.
void tinynedo_vulkan_memory_info(const TinyNedoVulkanSolver* s, TinyNedoVulkanMemoryInfo* info);

// Reset simulation state back to initial positions and zero velocities.
void tinynedo_vulkan_reset(TinyNedoVulkanSolver* s, const float* positions, const float* pinned);
void tinynedo_vulkan_reset_rigid_bodies(TinyNedoVulkanSolver* s, const float* rigid_bodies, uint32_t count);
void tinynedo_vulkan_reset_faces_and_hinges(
    TinyNedoVulkanSolver* s,
    const uint32_t* faces,
    const float* face_dm_inv,
    const float* face_area,
    const float* hinge_weight
);
void tinynedo_vulkan_set_pin_targets(TinyNedoVulkanSolver* s, const float* targets, uint32_t count);
void tinynedo_vulkan_build_rod_ribbons(TinyNedoVulkanSolver* s, const float cam_pos[3], float half_width);

void tinynedo_vulkan_set_capsules(
    TinyNedoVulkanSolver* s,
    const TinyNedoVulkanCapsule* caps,
    uint32_t count
);

typedef struct TinyNedoVulkanProfile {
    double total_ms;
    double prepare_pred_ms;
    double broadphase_ms;
    double vgrad_ms;
    double cloth_tet_rod_ms;
    double contact_grad_ms;
    double nedo_reduce_ms;
    double nedo_encode_ms;
    double nedo_coarse_ms;
    double nedo_super_ms;
    double nedo_update_ms;
    double nedo_finish_ms;
    double dat_accept_ms;
    double finish_step_ms;
} TinyNedoVulkanProfile;

// Self-contact broadphase statistics since the solver was made, per pair type (EE all zeros
// until the first step with EE enabled makes its structures).
typedef struct TinyNedoVulkanPairStats {
    uint32_t capacity;        // pairs the buffer holds
    uint32_t max_total;       // the largest pair total a broadphase needed
    uint32_t overflows;       // broadphases whose total exceeded the capacity (pairs were dropped)
    uint32_t broadphases;     // broadphases run
    float max_half_extent;    // the largest element half-extent seen
    float half_extent_limit;  // diagnostic threshold only; cell sizing uses the full half-extent
    uint32_t over_limit;      // broadphases with an element above the diagnostic threshold
} TinyNedoVulkanPairStats;

typedef struct TinyNedoVulkanBroadphaseStats {
    uint32_t table_size;      // hash table buckets
    uint64_t bytes;           // GPU memory of the broadphase's buffers
    TinyNedoVulkanPairStats vt;
    TinyNedoVulkanPairStats ee;
} TinyNedoVulkanBroadphaseStats;

// Waits for the queue, then reads the broadphase statistics.
void tinynedo_vulkan_read_broadphase_stats(TinyNedoVulkanSolver* s, TinyNedoVulkanBroadphaseStats* out);

// Enlarges each pair buffer that overflowed or whose largest total passed 3/4 of its capacity,
// to twice that total (up to the device's limit). A full buffer drops the same pairs in every
// run, but it drops them. Call it between scenes: the step at which a larger buffer takes effect
// changes the results. Returns 1 if it enlarged a buffer.
int tinynedo_vulkan_grow_broadphase(TinyNedoVulkanSolver* s);

// Returns GPU timestamp elapsed time in milliseconds (and optionally wall-clock ms).
double tinynedo_vulkan_step(
    TinyNedoVulkanSolver* s,
    const TinyNedoVulkanStepParams* params,
    double* out_wall_ms
);

// Enqueue one complete step without waiting for it. One step may be in flight per solver;
// subsequent steps, mutations and readbacks wait before reusing its resources.
// Shared-device callers must synchronize external readers before modifying solver buffers.
// Rendering on the same queue needs a compute-write -> shader-read dependency.
void tinynedo_vulkan_step_async(
    TinyNedoVulkanSolver* s,
    const TinyNedoVulkanStepParams* params
);

// Wait for pending solver work and retrieve the latest async/synchronous step's GPU time.
// Returns zero before the first step. Does not wait for external rendering submissions.
double tinynedo_vulkan_wait_step(TinyNedoVulkanSolver* s);

// Runs one step with per-pass GPU timestamps for profiling.
void tinynedo_vulkan_profile_step(
    TinyNedoVulkanSolver* s,
    const TinyNedoVulkanStepParams* params,
    TinyNedoVulkanProfile* out_prof
);

// Pure 1-iteration neural V-cycle forward pass. Returns GPU timestamp ms.
double tinynedo_vulkan_forward_only(
    TinyNedoVulkanSolver* s,
    const float* grad_in,      // [N * 4]
    const float* last_grad,    // [N * 4]
    const float* last_update,  // [N * 4]
    const float* log_scale_in, // [3]
    int mode,                  // TinyNedoVulkanMode
    float* update_out,         // [N * 4] optional
    float* log_scale_out,      // [3] optional
    double* out_wall_ms
);

// Diagnostic: evaluate total physics gradient at current candidate=pos_curr (gravity=0 optional via params).
void tinynedo_vulkan_eval_grad_only(
    TinyNedoVulkanSolver* s,
    const TinyNedoVulkanStepParams* params,
    float* grad_out // [N * 4]
);

#ifdef __cplusplus
}
#endif

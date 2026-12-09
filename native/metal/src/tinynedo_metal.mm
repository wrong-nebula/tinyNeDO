#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "tinynedo_metal.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct alignas(16) MetalSimParams {
    uint32_t num_verts, num_faces, num_hinges, num_edges;
    float dt, gravity, damping, mu;
    float bulk, stretch_slope, contact_r, contact_k;
    float friction, friction_eps, query_radius, curv_thresh;
    float pull_target[4];
    uint32_t pull_vertex, max_vt_pairs;
    float rest_excl_r2;
    uint32_t hash_table_mask;
    float sphere_pos[4];
    float sphere_vel[4];
    float box_pos[4];
    float box_half[4];
    float box_rot0[4];
    float box_rot1[4];
    float box_rot2[4];
    uint32_t ee_params[4];
    float wind_vec[4];
    float aniso_params[4];
};

struct alignas(16) MetalCapsuleSet {
    uint32_t count, _p0, _p1, _p2;
    TinyNedoMetalCapsule caps[32];
};

struct alignas(16) MetalTetParams {
    uint32_t num_tets, _p0, _p1, _p2;
};

struct alignas(16) MetalNedoUniforms {
    uint32_t num_verts, num_reduce_parts, num_clusters, _pad0;
};

struct alignas(16) MetalSuperParams {
    uint32_t num_clusters, num_supers, _p0, _p1;
};

struct alignas(16) MetalDatParams {
    uint32_t num_verts, num_faces;
    float dt, gamma, safe_radius, sphere_r, floor_y;
    uint32_t num_capsules;
    float sphere_pos[4];
    float box_pos[4];
    float box_half[4];
    float box_rot0[4];
    float box_rot1[4];
    float box_rot2[4];
};

id<MTLBuffer> makeBuf(id<MTLDevice> dev, const void* data, size_t bytes) {
    size_t sz = bytes < 16 ? 16 : ((bytes + 15) & ~size_t(15));
    id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (data && bytes > 0) {
        std::memcpy([b contents], data, bytes);
    } else {
        std::memset([b contents], 0, sz);
    }
    return b;
}

id<MTLComputePipelineState> makePipe(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    NSString* ns = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:ns];
    if (!fn) {
        std::fprintf(stderr, "[tinyNeDO Metal] Missing kernel function: %s\n", name);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        std::fprintf(stderr, "[tinyNeDO Metal] Pipeline error (%s): %s\n", name,
                     [[err localizedDescription] UTF8String]);
    }
    return pso;
}

} // namespace

struct TinyNedoMetalSolver {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    std::string device_name;

    uint32_t num_verts = 0;
    uint32_t num_faces = 0;
    uint32_t num_hinges = 0;
    uint32_t num_edges = 0;
    uint32_t num_tets = 0;
    uint32_t num_clusters = 0;
    uint32_t num_supers = 0;
    bool is_v3 = false;
    uint32_t reduce_parts = 0;
    float rest_excl_r2 = 0.0064f;
    uint32_t active_capsules = 0;
    uint32_t has_pin_targets = 0;

    // Pipelines
    id<MTLComputePipelineState> pPrepare, pVertexGrad, pElasticGrad, pTetElastic, pGradResolve;
    id<MTLComputePipelineState> pNedoReduce, pNedoEncode, pNedoRestrict, pNedoCoarse1;
    id<MTLComputePipelineState> pSuperClear, pSuperRestrict, pSuperHop1, pSuperHop2, pSuperProlong;
    id<MTLComputePipelineState> pNedoCoarse2, pNedoProlong, pNedoUpdateScalar, pNedoUpdateMMA, pNedoFinish;
    id<MTLComputePipelineState> pDatInit, pDatApplyPred, pDatApply, pDatCommitScale, pFinishStep;

    // Buffers
    id<MTLBuffer> simBuf, tetBuf, nedoBuf, superBuf, datBuf, capBuf, pinTargetsBuf;
    id<MTLBuffer> weightsBuf, facesBuf, dmBuf, areaBuf, hingesBuf, hingeWBuf;
    id<MTLBuffer> tetsBuf, tetDmBuf, tetMatBuf;
    id<MTLBuffer> csrRowBuf, csrNbrBuf, clusterIdBuf, clusterInvBuf, coarseRowBuf, coarseNbrBuf;
    id<MTLBuffer> superIdBuf, superInvBuf, superRowBuf, superNbrBuf;
    id<MTLBuffer> posCurrBuf, velCurrBuf, inertialBuf, candidateBuf, predDispBuf;
    id<MTLBuffer> gradAccBuf; // fixed-point scatter accumulator, 8 words per vertex
    id<MTLBuffer> gradBuf, rawGradBuf, lastGradBuf, lastUpdateBuf, logScaleBuf, updateOutBuf;
    id<MTLBuffer> reduceStatsBuf, h0Buf, vBuf, dirBuf, poolAccBuf, coarseAccBuf, coarseHBuf, coarseOutBuf;
    id<MTLBuffer> superAccBuf, superHBuf, superOutBuf;
    id<MTLBuffer> fracU32Buf;
};

static void dispatch1D(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                       uint32_t groups, uint32_t tg_size = 64) {
    if (groups == 0) return;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
}

extern "C" {

TinyNedoMetalSolver* tinynedo_metal_create(
    const TinyNedoMetalMeshDesc* mesh,
    const char* weights_f16_path,
    const char* msl_shader_path
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "[tinyNeDO Metal] No Metal device found.\n");
            return nullptr;
        }
        NSString* shaderPath = [NSString stringWithUTF8String:msl_shader_path];
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:shaderPath encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            std::fprintf(stderr, "[tinyNeDO Metal] Cannot read %s: %s\n", msl_shader_path,
                         [[err localizedDescription] UTF8String]);
            return nullptr;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "[tinyNeDO Metal] Shader compile error:\n%s\n",
                         [[err localizedDescription] UTF8String]);
            return nullptr;
        }

        FILE* fp = std::fopen(weights_f16_path, "rb");
        if (!fp) {
            std::fprintf(stderr, "[tinyNeDO Metal] Cannot open weights: %s\n", weights_f16_path);
            return nullptr;
        }
        std::fseek(fp, 0, SEEK_END);
        long wsize = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        std::vector<uint8_t> wbytes(static_cast<size_t>(wsize));
        if (std::fread(wbytes.data(), 1, wbytes.size(), fp) != wbytes.size()) {
            std::fclose(fp);
            return nullptr;
        }
        std::fclose(fp);

        auto* s = new TinyNedoMetalSolver();
        s->device = dev;
        s->queue = [dev newCommandQueue];
        s->library = lib;
        s->device_name = [[dev name] UTF8String];

        s->num_verts = mesh->num_verts;
        s->num_faces = mesh->num_faces;
        s->num_hinges = mesh->num_hinges;
        s->num_edges = mesh->num_edges;
        s->num_tets = mesh->num_tets;
        s->num_clusters = mesh->num_clusters;
        s->num_supers = mesh->num_supers;
        s->is_v3 = (wbytes.size() == 13384u * 2u) && (mesh->num_supers > 0u) && (mesh->super_id != nullptr);
        s->reduce_parts = (mesh->num_verts + 63u) / 64u;
        s->rest_excl_r2 = mesh->rest_excl_r2 > 0.0f ? mesh->rest_excl_r2 : 0.0064f;

        s->pPrepare = makePipe(dev, lib, "prepare_step");
        s->pVertexGrad = makePipe(dev, lib, "vertex_grad_sdf");
        s->pElasticGrad = makePipe(dev, lib, "cloth_elastic_grad");
        s->pTetElastic = makePipe(dev, lib, "tet_elastic_grad");
        s->pGradResolve = makePipe(dev, lib, "grad_resolve");
        s->pNedoReduce = makePipe(dev, lib, "nedo_reduce");
        s->pNedoEncode = makePipe(dev, lib, "nedo_encode");
        s->pNedoRestrict = makePipe(dev, lib, "nedo_restrict");
        s->pNedoCoarse1 = makePipe(dev, lib, "nedo_coarse1");
        s->pSuperClear = makePipe(dev, lib, "super_clear");
        s->pSuperRestrict = makePipe(dev, lib, "super_restrict");
        s->pSuperHop1 = makePipe(dev, lib, "super_hop1");
        s->pSuperHop2 = makePipe(dev, lib, "super_hop2");
        s->pSuperProlong = makePipe(dev, lib, "super_prolong");
        s->pNedoCoarse2 = makePipe(dev, lib, "nedo_coarse2");
        s->pNedoProlong = makePipe(dev, lib, "nedo_prolong");
        s->pNedoUpdateScalar = makePipe(dev, lib, "nedo_update_scalar");
        s->pNedoUpdateMMA = makePipe(dev, lib, "nedo_update_mma");
        s->pNedoFinish = makePipe(dev, lib, "nedo_finish");
        s->pDatInit = makePipe(dev, lib, "dat_init");
        s->pDatApplyPred = makePipe(dev, lib, "dat_apply_pred");
        s->pDatApply = makePipe(dev, lib, "dat_apply_and_accept");
        s->pDatCommitScale = makePipe(dev, lib, "dat_commit_scale");
        s->pFinishStep = makePipe(dev, lib, "finish_step");

        uint32_t N = s->num_verts, F = s->num_faces, H = s->num_hinges, T = s->num_tets, C = s->num_clusters;
        s->simBuf = makeBuf(dev, nullptr, sizeof(MetalSimParams));
        MetalTetParams tp{T, 0, 0, 0};
        s->tetBuf = makeBuf(dev, &tp, sizeof(tp));
        MetalNedoUniforms nu{N, s->reduce_parts, C, 0};
        s->nedoBuf = makeBuf(dev, &nu, sizeof(nu));
        s->datBuf = makeBuf(dev, nullptr, sizeof(MetalDatParams));
        s->capBuf = makeBuf(dev, nullptr, sizeof(MetalCapsuleSet));
        s->pinTargetsBuf = makeBuf(dev, nullptr, size_t(N) * 16);

        s->weightsBuf = makeBuf(dev, wbytes.data(), wbytes.size());
        s->facesBuf = makeBuf(dev, F ? mesh->faces : nullptr, size_t(F ? F : 1) * 16);
        s->dmBuf = makeBuf(dev, F ? mesh->face_dm_inv : nullptr, size_t(F ? F : 1) * 16);
        s->areaBuf = makeBuf(dev, F ? mesh->face_area : nullptr, size_t(F ? F : 1) * 4);
        s->hingesBuf = makeBuf(dev, H ? mesh->hinges : nullptr, size_t(H ? H : 1) * 16);
        s->hingeWBuf = makeBuf(dev, H ? mesh->hinge_weight : nullptr, size_t(H ? H : 1) * 4);
        s->tetsBuf = makeBuf(dev, T ? mesh->tets : nullptr, size_t(T ? T : 1) * 16);
        s->tetDmBuf = makeBuf(dev, T ? mesh->tet_dm_inv : nullptr, size_t(T ? T : 1) * 48);
        s->tetMatBuf = makeBuf(dev, T ? mesh->tet_mat : nullptr, size_t(T ? T : 1) * 16);
        s->csrRowBuf = makeBuf(dev, mesh->csr_row_ptr, size_t(N + 1) * 4);
        s->csrNbrBuf = makeBuf(dev, mesh->csr_neighbors, size_t(mesh->csr_nnz) * 4);
        s->clusterIdBuf = makeBuf(dev, mesh->cluster_id, size_t(N) * 4);
        s->clusterInvBuf = makeBuf(dev, mesh->cluster_inv_size, size_t(C) * 4);
        s->coarseRowBuf = makeBuf(dev, mesh->coarse_row_ptr, size_t(C + 1) * 4);
        s->coarseNbrBuf = makeBuf(dev, mesh->coarse_neighbors, size_t(mesh->coarse_nnz) * 4);

        std::vector<float> velInit(size_t(N) * 4, 0.0f);
        for (uint32_t i = 0; i < N; ++i) velInit[i * 4 + 3] = mesh->pinned[i];
        float initLS = std::log(1.0e-4f);
        float lsInit[8] = {initLS, initLS, initLS, 0.0f, initLS, initLS, initLS, 0.0f};

        s->posCurrBuf = makeBuf(dev, mesh->positions, size_t(N) * 16);
        s->velCurrBuf = makeBuf(dev, velInit.data(), size_t(N) * 16);
        s->inertialBuf = makeBuf(dev, mesh->positions, size_t(N) * 16);
        s->candidateBuf = makeBuf(dev, mesh->positions, size_t(N) * 16);
        s->predDispBuf = makeBuf(dev, nullptr, size_t(N) * 16);
        s->gradBuf = makeBuf(dev, nullptr, size_t(N) * 16);
        s->gradAccBuf = makeBuf(dev, nullptr, size_t(N) * 32);
        s->rawGradBuf = makeBuf(dev, nullptr, size_t(N) * 16);
        s->lastGradBuf = makeBuf(dev, nullptr, size_t(N) * 16);
        s->lastUpdateBuf = makeBuf(dev, nullptr, size_t(N) * 16);
        s->logScaleBuf = makeBuf(dev, lsInit, sizeof(lsInit));
        s->updateOutBuf = makeBuf(dev, nullptr, size_t(N) * 16);

        s->reduceStatsBuf = makeBuf(dev, nullptr, size_t(s->reduce_parts) * 16);
        s->h0Buf = makeBuf(dev, nullptr, size_t(N) * 32 * 4);
        s->vBuf = makeBuf(dev, nullptr, size_t(N) * 32 * 4);
        s->dirBuf = makeBuf(dev, nullptr, size_t(N) * 16);
        s->poolAccBuf = makeBuf(dev, nullptr, 32 * 4);
        s->coarseAccBuf = makeBuf(dev, nullptr, size_t(C) * 32 * 4);
        s->coarseHBuf = makeBuf(dev, nullptr, size_t(C) * 32 * 4);
        s->coarseOutBuf = makeBuf(dev, nullptr, size_t(C) * 32 * 4);
        uint32_t S2 = s->is_v3 ? s->num_supers : 1u;
        MetalSuperParams sp_init{C, s->num_supers, 0, 0};
        s->superBuf = makeBuf(dev, &sp_init, sizeof(sp_init));
        s->superIdBuf = makeBuf(dev, s->is_v3 ? mesh->super_id : nullptr, size_t(C) * 4);
        s->superInvBuf = makeBuf(dev, s->is_v3 ? mesh->super_inv_size : nullptr, size_t(S2) * 4);
        s->superRowBuf = makeBuf(dev, s->is_v3 ? mesh->super_row_ptr : nullptr, size_t(S2 + 1) * 4);
        s->superNbrBuf = makeBuf(dev, s->is_v3 ? mesh->super_neighbors : nullptr, size_t(s->is_v3 && mesh->super_nnz ? mesh->super_nnz : 1) * 4);
        s->superAccBuf = makeBuf(dev, nullptr, size_t(S2) * 32 * 4);
        s->superHBuf = makeBuf(dev, nullptr, size_t(S2) * 32 * 4);
        s->superOutBuf = makeBuf(dev, nullptr, size_t(S2) * 32 * 4);
        s->fracU32Buf = makeBuf(dev, nullptr, size_t(N) * 4);
        return s;
    }
}

void tinynedo_metal_destroy(TinyNedoMetalSolver* solver) {
    @autoreleasepool { delete solver; }
}

const char* tinynedo_metal_device_name(const TinyNedoMetalSolver* solver) {
    return solver ? solver->device_name.c_str() : "none";
}

void tinynedo_metal_set_capsules(
    TinyNedoMetalSolver* s, const TinyNedoMetalCapsule* capsules, uint32_t count
) {
    uint32_t n = count > 32 ? 32 : count;
    s->active_capsules = n;
    auto* cs = static_cast<MetalCapsuleSet*>([s->capBuf contents]);
    std::memset(cs, 0, sizeof(MetalCapsuleSet));
    cs->count = n;
    if (n > 0) std::memcpy(cs->caps, capsules, n * sizeof(TinyNedoMetalCapsule));
}

void tinynedo_metal_set_pin_targets(TinyNedoMetalSolver* s, const float* pin_targets_xyzw) {
    s->has_pin_targets = 1;
    std::memcpy([s->pinTargetsBuf contents], pin_targets_xyzw, size_t(s->num_verts) * 16);
}

static void encodeNedoForward(TinyNedoMetalSolver* s, id<MTLComputeCommandEncoder> enc, int use_mma) {
    uint32_t wgV = (s->num_verts + 63u) / 64u;
    uint32_t wgC = (s->num_clusters + 63u) / 64u;

    // 1. Reduce
    [enc setBuffer:s->nedoBuf offset:0 atIndex:0];
    [enc setBuffer:s->gradBuf offset:0 atIndex:1];
    [enc setBuffer:s->rawGradBuf offset:0 atIndex:2];
    [enc setBuffer:s->reduceStatsBuf offset:0 atIndex:3];
    [enc setBuffer:s->poolAccBuf offset:0 atIndex:4];
    [enc setBuffer:s->coarseAccBuf offset:0 atIndex:5];
    dispatch1D(enc, s->pNedoReduce, wgV);

    // 2. Encode
    [enc setBuffer:s->nedoBuf offset:0 atIndex:0];
    [enc setBuffer:s->weightsBuf offset:0 atIndex:1];
    [enc setBuffer:s->rawGradBuf offset:0 atIndex:2];
    [enc setBuffer:s->lastGradBuf offset:0 atIndex:3];
    [enc setBuffer:s->lastUpdateBuf offset:0 atIndex:4];
    [enc setBuffer:s->logScaleBuf offset:0 atIndex:5];
    [enc setBuffer:s->reduceStatsBuf offset:0 atIndex:6];
    [enc setBuffer:s->h0Buf offset:0 atIndex:7];
    [enc setBuffer:s->vBuf offset:0 atIndex:8];
    dispatch1D(enc, s->pNedoEncode, wgV);

    // 2b. Restrict
    [enc setBuffer:s->nedoBuf offset:0 atIndex:0];
    [enc setBuffer:s->clusterIdBuf offset:0 atIndex:1];
    [enc setBuffer:s->vBuf offset:0 atIndex:2];
    [enc setBuffer:s->coarseAccBuf offset:0 atIndex:3];
    dispatch1D(enc, s->pNedoRestrict, wgV);

    // 2c. Coarse 1
    [enc setBuffer:s->nedoBuf offset:0 atIndex:0];
    [enc setBuffer:s->weightsBuf offset:0 atIndex:1];
    [enc setBuffer:s->clusterInvBuf offset:0 atIndex:2];
    [enc setBuffer:s->coarseRowBuf offset:0 atIndex:3];
    [enc setBuffer:s->coarseNbrBuf offset:0 atIndex:4];
    [enc setBuffer:s->coarseAccBuf offset:0 atIndex:5];
    [enc setBuffer:s->coarseHBuf offset:0 atIndex:6];
    dispatch1D(enc, s->pNedoCoarse1, wgC);

    // 2c-v3. Level-2 Ultra-Coarse Super-Cluster V-Cycle (when 26.8 KB v3 weights loaded)
    if (s->is_v3) {
        uint32_t wgS2 = (s->num_supers + 63u) / 64u;
        uint32_t wgS2W = (s->num_supers * 32u + 63u) / 64u;
        [enc setBuffer:s->superBuf offset:0 atIndex:0];
        [enc setBuffer:s->superAccBuf offset:0 atIndex:1];
        dispatch1D(enc, s->pSuperClear, wgS2W);

        [enc setBuffer:s->superBuf offset:0 atIndex:0];
        [enc setBuffer:s->superIdBuf offset:0 atIndex:1];
        [enc setBuffer:s->coarseHBuf offset:0 atIndex:2];
        [enc setBuffer:s->superAccBuf offset:0 atIndex:3];
        dispatch1D(enc, s->pSuperRestrict, wgC);

        [enc setBuffer:s->superBuf offset:0 atIndex:0];
        [enc setBuffer:s->weightsBuf offset:0 atIndex:1];
        [enc setBuffer:s->superInvBuf offset:0 atIndex:2];
        [enc setBuffer:s->superRowBuf offset:0 atIndex:3];
        [enc setBuffer:s->superNbrBuf offset:0 atIndex:4];
        [enc setBuffer:s->superAccBuf offset:0 atIndex:5];
        [enc setBuffer:s->superHBuf offset:0 atIndex:6];
        dispatch1D(enc, s->pSuperHop1, wgS2);

        [enc setBuffer:s->superBuf offset:0 atIndex:0];
        [enc setBuffer:s->weightsBuf offset:0 atIndex:1];
        [enc setBuffer:s->superRowBuf offset:0 atIndex:2];
        [enc setBuffer:s->superNbrBuf offset:0 atIndex:3];
        [enc setBuffer:s->superHBuf offset:0 atIndex:4];
        [enc setBuffer:s->superOutBuf offset:0 atIndex:5];
        dispatch1D(enc, s->pSuperHop2, wgS2);

        [enc setBuffer:s->superBuf offset:0 atIndex:0];
        [enc setBuffer:s->superIdBuf offset:0 atIndex:1];
        [enc setBuffer:s->coarseHBuf offset:0 atIndex:2];
        [enc setBuffer:s->superOutBuf offset:0 atIndex:3];
        dispatch1D(enc, s->pSuperProlong, wgC);
    }

    // 2d. Coarse 2
    [enc setBuffer:s->nedoBuf offset:0 atIndex:0];
    [enc setBuffer:s->weightsBuf offset:0 atIndex:1];
    [enc setBuffer:s->coarseRowBuf offset:0 atIndex:2];
    [enc setBuffer:s->coarseNbrBuf offset:0 atIndex:3];
    [enc setBuffer:s->coarseHBuf offset:0 atIndex:4];
    [enc setBuffer:s->coarseOutBuf offset:0 atIndex:5];
    dispatch1D(enc, s->pNedoCoarse2, wgC);

    // 2e. Prolong
    [enc setBuffer:s->nedoBuf offset:0 atIndex:0];
    [enc setBuffer:s->clusterIdBuf offset:0 atIndex:1];
    [enc setBuffer:s->h0Buf offset:0 atIndex:2];
    [enc setBuffer:s->coarseOutBuf offset:0 atIndex:3];
    dispatch1D(enc, s->pNedoProlong, wgV);

    // 3. Stage 3 Update (Hardware simdgroup_matrix MMA or Scalar SRAM)
    [enc setBuffer:s->nedoBuf offset:0 atIndex:0];
    [enc setBuffer:s->weightsBuf offset:0 atIndex:1];
    [enc setBuffer:s->csrRowBuf offset:0 atIndex:2];
    [enc setBuffer:s->csrNbrBuf offset:0 atIndex:3];
    [enc setBuffer:s->h0Buf offset:0 atIndex:4];
    [enc setBuffer:s->vBuf offset:0 atIndex:5];
    [enc setBuffer:s->dirBuf offset:0 atIndex:6];
    [enc setBuffer:s->poolAccBuf offset:0 atIndex:7];
    if (use_mma) {
        dispatch1D(enc, s->pNedoUpdateMMA, wgV, 32);
    } else {
        dispatch1D(enc, s->pNedoUpdateScalar, wgV, 64);
    }

    // 4. Finish
    [enc setBuffer:s->nedoBuf offset:0 atIndex:0];
    [enc setBuffer:s->weightsBuf offset:0 atIndex:1];
    [enc setBuffer:s->rawGradBuf offset:0 atIndex:2];
    [enc setBuffer:s->logScaleBuf offset:0 atIndex:3];
    [enc setBuffer:s->updateOutBuf offset:0 atIndex:4];
    [enc setBuffer:s->dirBuf offset:0 atIndex:5];
    [enc setBuffer:s->poolAccBuf offset:0 atIndex:6];
    dispatch1D(enc, s->pNedoFinish, wgV);
}

double tinynedo_metal_forward_only(
    TinyNedoMetalSolver* s,
    const float* grad_xyzw,
    const float* last_grad_xyzw,
    const float* last_update_xyzw,
    const float log_scale_xyz[3],
    int use_mma,
    float* out_update_xyzw,
    float out_next_log_scale_xyz[3]
) {
    @autoreleasepool {
        std::memcpy([s->gradBuf contents], grad_xyzw, size_t(s->num_verts) * 16);
        std::memcpy([s->lastGradBuf contents], last_grad_xyzw, size_t(s->num_verts) * 16);
        std::memcpy([s->lastUpdateBuf contents], last_update_xyzw, size_t(s->num_verts) * 16);
        auto* ls = static_cast<float*>([s->logScaleBuf contents]);
        ls[0] = log_scale_xyz[0]; ls[1] = log_scale_xyz[1]; ls[2] = log_scale_xyz[2]; ls[3] = 0.0f;

        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encodeNedoForward(s, enc, use_mma);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        double gpuMs = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        if (out_update_xyzw) {
            std::memcpy(out_update_xyzw, [s->updateOutBuf contents], size_t(s->num_verts) * 16);
        }
        if (out_next_log_scale_xyz) {
            out_next_log_scale_xyz[0] = ls[4];
            out_next_log_scale_xyz[1] = ls[5];
            out_next_log_scale_xyz[2] = ls[6];
        }
        return gpuMs;
    }
}

// Sim + DAT uniforms for one substep of length `dt` (shared by step and eval_grad_only).
static void fillStepUniforms(TinyNedoMetalSolver* s, const TinyNedoMetalStepParams* p, float dt) {
    float bulk = p->mu + p->ka;
    float slope = (bulk * (1.0e-10f - 1.0f) - p->mu) / 2.0e-10f;

    auto* sim = static_cast<MetalSimParams*>([s->simBuf contents]);
    std::memset(sim, 0, sizeof(MetalSimParams));
    sim->num_verts = s->num_verts;
    sim->num_faces = s->num_faces;
    sim->num_hinges = s->num_hinges;
    sim->num_edges = s->num_edges;
    sim->dt = dt;
    sim->gravity = p->gravity;
    sim->damping = p->damping;
    sim->mu = p->mu;
    sim->bulk = bulk;
    sim->stretch_slope = slope;
    sim->contact_r = p->contact_r;
    sim->contact_k = p->contact_k;
    sim->friction = p->friction;
    sim->friction_eps = 0.01f;
    sim->query_radius = p->query_radius;
    sim->rest_excl_r2 = s->rest_excl_r2;
    sim->sphere_pos[0] = p->sphere_pos[0]; sim->sphere_pos[1] = p->sphere_pos[1];
    sim->sphere_pos[2] = p->sphere_pos[2]; sim->sphere_pos[3] = p->sphere_pos[3];
    sim->sphere_vel[0] = p->sphere_vel[0]; sim->sphere_vel[1] = p->sphere_vel[1];
    sim->sphere_vel[2] = p->sphere_vel[2]; sim->sphere_vel[3] = p->sdf_k;
    sim->ee_params[1] = p->enable_ee ? 1u : 0u;
    sim->ee_params[2] = s->active_capsules;
    sim->ee_params[3] = s->has_pin_targets;
    sim->wind_vec[0] = p->wind[0]; sim->wind_vec[1] = p->wind[1];
    sim->wind_vec[2] = p->wind[2]; sim->wind_vec[3] = p->wind_drag;
    sim->aniso_params[0] = p->warp_scale > 0.0f ? p->warp_scale : 1.0f;
    sim->aniso_params[1] = p->weft_scale > 0.0f ? p->weft_scale : 1.0f;
    sim->aniso_params[2] = p->wind_lift;
    sim->aniso_params[3] = p->floor_y;

    auto* dat = static_cast<MetalDatParams*>([s->datBuf contents]);
    std::memset(dat, 0, sizeof(MetalDatParams));
    dat->num_verts = s->num_verts;
    dat->num_faces = s->num_faces;
    dat->dt = dt;
    dat->gamma = 0.85f;
    dat->safe_radius = p->query_radius * 0.45f;
    dat->sphere_r = p->sphere_pos[3];
    dat->floor_y = p->floor_y;
    dat->num_capsules = s->active_capsules;
    dat->sphere_pos[0] = p->sphere_pos[0]; dat->sphere_pos[1] = p->sphere_pos[1];
    dat->sphere_pos[2] = p->sphere_pos[2];
}

// The physics gradient at `candidate`: inertia + gravity + colliders, cloth elasticity, tets
// (the scatters in fixed point, then grad_resolve).
static void encodePhysicsGradient(TinyNedoMetalSolver* s, id<MTLComputeCommandEncoder> enc) {
    uint32_t wgV = (s->num_verts + 63u) / 64u;
    uint32_t wgEl = ((s->num_faces > s->num_hinges ? s->num_faces : s->num_hinges) + 63u) / 64u;
    uint32_t wgT = (s->num_tets + 63u) / 64u;

    [enc setBuffer:s->simBuf offset:0 atIndex:0];
    [enc setBuffer:s->posCurrBuf offset:0 atIndex:1];
    [enc setBuffer:s->velCurrBuf offset:0 atIndex:2];
    [enc setBuffer:s->inertialBuf offset:0 atIndex:3];
    [enc setBuffer:s->candidateBuf offset:0 atIndex:4];
    [enc setBuffer:s->gradBuf offset:0 atIndex:5];
    [enc setBuffer:s->capBuf offset:0 atIndex:6];
    [enc setBuffer:s->gradAccBuf offset:0 atIndex:7];
    dispatch1D(enc, s->pVertexGrad, wgV);

    if (s->num_faces > 0 || s->num_hinges > 0) {
        [enc setBuffer:s->simBuf offset:0 atIndex:0];
        [enc setBuffer:s->facesBuf offset:0 atIndex:1];
        [enc setBuffer:s->dmBuf offset:0 atIndex:2];
        [enc setBuffer:s->areaBuf offset:0 atIndex:3];
        [enc setBuffer:s->hingesBuf offset:0 atIndex:4];
        [enc setBuffer:s->hingeWBuf offset:0 atIndex:5];
        [enc setBuffer:s->velCurrBuf offset:0 atIndex:6];
        [enc setBuffer:s->candidateBuf offset:0 atIndex:7];
        [enc setBuffer:s->gradAccBuf offset:0 atIndex:8];
        dispatch1D(enc, s->pElasticGrad, wgEl);
    }

    if (s->num_tets > 0) {
        [enc setBuffer:s->tetBuf offset:0 atIndex:0];
        [enc setBuffer:s->tetsBuf offset:0 atIndex:1];
        [enc setBuffer:s->tetDmBuf offset:0 atIndex:2];
        [enc setBuffer:s->tetMatBuf offset:0 atIndex:3];
        [enc setBuffer:s->candidateBuf offset:0 atIndex:4];
        [enc setBuffer:s->gradAccBuf offset:0 atIndex:5];
        dispatch1D(enc, s->pTetElastic, wgT);
    }

    // The scatters above add into the fixed-point accumulator; this adds it to the vertex terms.
    [enc setBuffer:s->simBuf offset:0 atIndex:0];
    [enc setBuffer:s->gradBuf offset:0 atIndex:5];
    [enc setBuffer:s->gradAccBuf offset:0 atIndex:7];
    dispatch1D(enc, s->pGradResolve, wgV);
}

void tinynedo_metal_eval_grad_only(
    TinyNedoMetalSolver* s,
    const TinyNedoMetalStepParams* p,
    const float* positions_xyzw,
    float* out_grad_xyzw
) {
    @autoreleasepool {
        uint32_t substeps = p->substeps ? p->substeps : 2;
        fillStepUniforms(s, p, p->dt / float(substeps));
        size_t bytes = size_t(s->num_verts) * 16;
        std::memcpy([s->posCurrBuf contents], positions_xyzw, bytes);
        std::memcpy([s->candidateBuf contents], positions_xyzw, bytes);
        std::memcpy([s->inertialBuf contents], positions_xyzw, bytes);

        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encodePhysicsGradient(s, enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (out_grad_xyzw) std::memcpy(out_grad_xyzw, [s->gradBuf contents], bytes);
    }
}

double tinynedo_metal_step(TinyNedoMetalSolver* s, const TinyNedoMetalStepParams* p) {
    @autoreleasepool {
        uint32_t substeps = p->substeps ? p->substeps : 2;
        uint32_t iterations = p->iterations ? p->iterations : 8;
        float dt = p->dt / float(substeps);

        fillStepUniforms(s, p, dt);

        uint32_t wgV = (s->num_verts + 63u) / 64u;

        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        for (uint32_t sub = 0; sub < substeps; ++sub) {
            [enc setBuffer:s->simBuf offset:0 atIndex:0];
            [enc setBuffer:s->posCurrBuf offset:0 atIndex:1];
            [enc setBuffer:s->velCurrBuf offset:0 atIndex:2];
            [enc setBuffer:s->inertialBuf offset:0 atIndex:3];
            [enc setBuffer:s->candidateBuf offset:0 atIndex:4];
            [enc setBuffer:s->predDispBuf offset:0 atIndex:5];
            [enc setBuffer:s->capBuf offset:0 atIndex:6];
            [enc setBuffer:s->pinTargetsBuf offset:0 atIndex:7];
            dispatch1D(enc, s->pPrepare, wgV);

            [enc setBuffer:s->datBuf offset:0 atIndex:0];
            [enc setBuffer:s->fracU32Buf offset:0 atIndex:1];
            dispatch1D(enc, s->pDatInit, wgV);

            [enc setBuffer:s->datBuf offset:0 atIndex:0];
            [enc setBuffer:s->capBuf offset:0 atIndex:1];
            [enc setBuffer:s->posCurrBuf offset:0 atIndex:2];
            [enc setBuffer:s->velCurrBuf offset:0 atIndex:3];
            [enc setBuffer:s->candidateBuf offset:0 atIndex:4];
            [enc setBuffer:s->predDispBuf offset:0 atIndex:5];
            [enc setBuffer:s->fracU32Buf offset:0 atIndex:6];
            dispatch1D(enc, s->pDatApplyPred, wgV);

            for (uint32_t it = 0; it < iterations; ++it) {
                encodePhysicsGradient(s, enc);

                encodeNedoForward(s, enc, p->use_mma);

                [enc setBuffer:s->datBuf offset:0 atIndex:0];
                [enc setBuffer:s->fracU32Buf offset:0 atIndex:1];
                dispatch1D(enc, s->pDatInit, wgV);

                [enc setBuffer:s->datBuf offset:0 atIndex:0];
                [enc setBuffer:s->capBuf offset:0 atIndex:1];
                [enc setBuffer:s->posCurrBuf offset:0 atIndex:2];
                [enc setBuffer:s->velCurrBuf offset:0 atIndex:3];
                [enc setBuffer:s->candidateBuf offset:0 atIndex:4];
                [enc setBuffer:s->updateOutBuf offset:0 atIndex:5];
                [enc setBuffer:s->rawGradBuf offset:0 atIndex:6];
                [enc setBuffer:s->lastGradBuf offset:0 atIndex:7];
                [enc setBuffer:s->lastUpdateBuf offset:0 atIndex:8];
                [enc setBuffer:s->fracU32Buf offset:0 atIndex:9];
                dispatch1D(enc, s->pDatApply, wgV);

                [enc setBuffer:s->logScaleBuf offset:0 atIndex:0];
                dispatch1D(enc, s->pDatCommitScale, 1, 1);
            }

            [enc setBuffer:s->datBuf offset:0 atIndex:0];
            [enc setBuffer:s->posCurrBuf offset:0 atIndex:1];
            [enc setBuffer:s->velCurrBuf offset:0 atIndex:2];
            [enc setBuffer:s->candidateBuf offset:0 atIndex:3];
            dispatch1D(enc, s->pFinishStep, wgV);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
    }
}

const float* tinynedo_metal_positions_ptr(const TinyNedoMetalSolver* s) {
    return static_cast<const float*>([s->posCurrBuf contents]);
}

} // extern "C"

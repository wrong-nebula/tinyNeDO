#include "tinynedo_vulkan.h"
#include "tinynedo_app_paths.h"
#include "tinynedo_scenes.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

static double elapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

int main(int argc, char** argv) {
    std::string sceneId = "sphere3", weights = TINYNEDO_DEFAULT_WEIGHTS;
    std::string shaders = TINYNEDO_DEFAULT_SPV_DIR, jsonPath, snapshotPath;
    uint32_t warmup = 12, frames = 12, samples = 3;
    int mode = TINYNEDO_VK_MODE_AUTO;
    bool async = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help") {
            std::printf("bench_scenes_vulkan [--scene sphere3] [--weights FILE] [--spv DIR]\n"
                        "  [--warmup 12] [--frames 12] [--samples 3] [--mode -1] [--async]\n"
                        "  [--json FILE] [--snapshot FILE]\n"
                        "Modes: -1 Auto, 0 Repo GLSL, 1 Scalar FP16, 2 CoopMat, 3 CoopMat2.\n"
                        "Uses preset physics with fixed colliders/pins (no demo animation or rendering).\n");
            return 0;
        }
        if (arg == "--async") { async = true; continue; }
        if (i + 1 == argc) {
            std::fprintf(stderr, "Missing value for %s\n", argv[i]);
            return 1;
        }
        std::string value = argv[++i];
        if (arg == "--scene") sceneId = value;
        else if (arg == "--weights") weights = value;
        else if (arg == "--spv") shaders = value;
        else if (arg == "--json") jsonPath = value;
        else if (arg == "--snapshot") snapshotPath = value;
        else if (arg == "--warmup" || arg == "--frames" || arg == "--samples" || arg == "--mode") {
            char* end = nullptr;
            long n = std::strtol(value.c_str(), &end, 10);
            long min = arg == "--warmup" ? 0 : (arg == "--mode" ? -1 : 1);
            long max = arg == "--mode" ? TINYNEDO_VK_MODE_COUNT - 1 : (arg == "--samples" ? 15 : 600);
            if (*end || end == value.c_str() || n < min || n > max) {
                std::fprintf(stderr, "Invalid %s: %s\n", arg.c_str(), value.c_str());
                return 1;
            }
            if (arg == "--warmup") warmup = uint32_t(n);
            else if (arg == "--frames") frames = uint32_t(n);
            else if (arg == "--samples") samples = uint32_t(n);
            else mode = int(n);
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return 1;
        }
    }

    auto scene = tn_scene::buildPresetScene(sceneId);
    if (!scene.N || scene.id != sceneId) {
        std::fprintf(stderr, "Unknown or empty scene: %s\n", sceneId.c_str());
        return 1;
    }
    auto mesh = scene.toMeshDesc();
    auto* solver = tinynedo_vulkan_create(&mesh, weights.c_str(), shaders.c_str());
    if (!solver) return 1;
    if ((mode == TINYNEDO_VK_MODE_COOPMAT && !tinynedo_vulkan_has_coopmat(solver)) ||
        (mode == TINYNEDO_VK_MODE_COOPMAT2 && !tinynedo_vulkan_has_coopmat2(solver))) {
        std::fprintf(stderr, "Requested matrix backend is unavailable.\n");
        tinynedo_vulkan_destroy(solver);
        return 1;
    }
    tinynedo_vulkan_set_capsules(solver, scene.capsules.data(), uint32_t(scene.capsules.size()));
    TinyNedoVulkanStepParams p{};
    p.substeps = scene.defaultSubsteps; p.iterations = scene.defaultIters;
    p.dt = 1.0f / 60.0f; p.gravity = 9.81f;
    p.damping = scene.damping; p.mu = scene.mu; p.ka = scene.ka;
    p.warp_scale = p.weft_scale = 1.0f;
    p.floor_y = scene.floorY;
    p.contact_r = scene.contactR; p.contact_k = scene.contactK; p.sdf_k = scene.sdfK;
    p.friction = scene.friction; p.friction_eps = 0.01f; p.query_radius = scene.queryRadius;
    p.sphere_pos[0] = scene.sphere.x; p.sphere_pos[1] = scene.sphere.y;
    p.sphere_pos[2] = scene.sphere.z; p.sphere_pos[3] = scene.sphere.r;
    p.sphere_is_spin = scene.sphere.spin ? 1 : 0;
    p.sphere_vel[1] = scene.sphere.spin ? 2.6f : 0.0f;
    p.box_pos[0] = scene.box.x; p.box_pos[1] = scene.box.y; p.box_pos[2] = scene.box.z;
    p.box_pos[3] = scene.box.active ? 1.0f : 0.0f;
    p.box_half[0] = scene.box.hx; p.box_half[1] = scene.box.hy; p.box_half[2] = scene.box.hz;
    tn_scene::Vec3 r0, r1, r2;
    tn_scene::eulerBasis(scene.box.pitch, scene.box.yaw, scene.box.roll, r0, r1, r2);
    p.box_rot0[0] = r0.x; p.box_rot0[1] = r0.y; p.box_rot0[2] = r0.z;
    p.box_rot1[0] = r1.x; p.box_rot1[1] = r1.y; p.box_rot1[2] = r1.z;
    p.box_rot2[0] = r2.x; p.box_rot2[1] = r2.y; p.box_rot2[2] = r2.z;
    std::copy(scene.defaultWind, scene.defaultWind + 3, p.wind);
    p.wind_drag = scene.defaultWindDrag;
    p.pull_vertex = UINT32_MAX;
    p.ee_enabled = scene.defaultEE ? 1 : 0; p.mode = mode;
    p.enable_tear = scene.enableTear ? 1 : 0; p.enable_plastic = scene.enablePlastic ? 1 : 0;
    p.yield_thresh = scene.yieldThresh; p.yield_rate = scene.yieldRate;
    p.tear_thresh = scene.tearThresh; p.min_dm_scale = scene.minDmScale;
    p.use_voxel_sdf = scene.voxelSdfRes > 0 ? 1 : 0;
    p.use_rigid_bodies = scene.hasGpuRigid ? 1 : 0;
    p.use_rods = scene.hasRods ? 1 : 0; p.rod_wind_drag = scene.rodWindDrag;

    std::ofstream snapshot;
    if (!snapshotPath.empty()) {
        snapshot.open(snapshotPath, std::ios::binary);
        if (!snapshot) {
            std::fprintf(stderr, "Cannot write snapshot: %s\n", snapshotPath.c_str());
            tinynedo_vulkan_destroy(solver);
            return 1;
        }
    }
    std::vector<double> gpuBatches, wallBatches, callBatches;
    bool finite = true;
    for (uint32_t sample = 0; sample < samples; ++sample) {
        tinynedo_vulkan_reset(solver, scene.positions.data(), scene.pinned.data());
        tinynedo_vulkan_reset_faces_and_hinges(solver, scene.faces.data(), scene.faceDmInv.data(),
            scene.faceArea.data(), scene.hingeWeight.data());
        if (scene.hasGpuRigid)
            tinynedo_vulkan_reset_rigid_bodies(solver, scene.rigidBodies.data(), uint32_t(scene.rigidBodies.size() / 20));
        for (uint32_t i = 0; i < warmup; ++i) tinynedo_vulkan_step(solver, &p, nullptr);
        double gpuSum = 0.0;
        double callSum = 0.0;
        auto start = Clock::now();
        for (uint32_t i = 0; i < frames; ++i) {
            auto callStart = Clock::now();
            if (async) tinynedo_vulkan_step_async(solver, &p);
            else gpuSum += tinynedo_vulkan_step(solver, &p, nullptr);
            callSum += elapsedMs(callStart);
            if (async) gpuSum += tinynedo_vulkan_wait_step(solver);
        }
        wallBatches.push_back(elapsedMs(start) / frames);
        gpuBatches.push_back(gpuSum / frames);
        callBatches.push_back(callSum / frames);
        const float* positions = tinynedo_vulkan_get_pos_ptr(solver);
        for (size_t i = 0; i < scene.positions.size(); ++i) finite &= std::isfinite(positions[i]);
        if (snapshot.is_open())
            snapshot.write(reinterpret_cast<const char*>(positions), scene.positions.size() * sizeof(float));
        std::printf("sample=%u gpu=%.6fms wall=%.6fms call=%.6fms\n",
            sample, gpuBatches.back(), wallBatches.back(), callBatches.back());
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    TinyNedoVulkanMemoryInfo memory{};
    tinynedo_vulkan_memory_info(solver, &memory);
    std::string device = tinynedo_vulkan_device_name(solver);
    std::string backend = tinynedo_vulkan_mode_name(mode == TINYNEDO_VK_MODE_AUTO ?
        tinynedo_vulkan_preferred_mode(solver) : mode);
    tinynedo_vulkan_destroy(solver);
    if (snapshot.is_open()) snapshot.flush();
    if (!finite || (snapshot.is_open() && !snapshot.good())) {
        std::fprintf(stderr, "Non-finite positions or failed snapshot write.\n");
        return 1;
    }
    std::printf("SCENE %s N=%u backend=%s gpu=%.6fms wall=%.6fms\n",
        sceneId.c_str(), scene.N, backend.c_str(), median(gpuBatches), median(wallBatches));
    if (!jsonPath.empty()) {
        std::ofstream json(jsonPath);
        const char* datInit = std::getenv("TINYNEDO_VK_DAT_INIT");
        const char* updateVerts = std::getenv("TINYNEDO_VK_UPDATE_VERTS");
        json << "{\n  \"scene\": \"" << sceneId << "\", \"device\": \"" << device
             << "\", \"backend\": \"" << backend << "\",\n  \"vertices\": " << scene.N
             << ", \"substeps\": " << p.substeps << ", \"iterations\": " << p.iterations
             << ", \"warmup\": " << warmup << ", \"frames\": " << frames << ", \"samples\": " << samples
             << ",\n  \"device_local_bytes\": " << memory.device_local_bytes
             << ", \"mapped_storage_bytes\": " << memory.mapped_storage_bytes
             << ",\n  \"async\": " << (async ? "true" : "false")
             << ", \"dat_init\": \"" << (datInit ? datInit : "separate")
             << "\", \"update_vertices\": " << (updateVerts ? updateVerts : "32")
             << ", \"gpu_ms\": " << median(gpuBatches) << ", \"wall_ms\": " << median(wallBatches)
             << ", \"step_call_ms\": " << median(callBatches)
             << ",\n  \"gpu_samples_ms\": [";
        for (size_t i = 0; i < gpuBatches.size(); ++i) {
            if (i) json << ", ";
            json << gpuBatches[i];
        }
        json << "]\n}\n";
        json.flush();
        if (!json.good()) {
            std::fprintf(stderr, "Cannot write benchmark JSON: %s\n", jsonPath.c_str());
            return 1;
        }
    }
    return 0;
}

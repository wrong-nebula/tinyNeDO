#include "tinynedo_vulkan.h"
#include "tinynedo_app_paths.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <vector>

struct GridCloth {
    std::vector<float> pos, pinned, face_dm, face_area, hinge_w, cluster_inv;
    std::vector<uint32_t> faces, hinges, csr_row, csr_nbr, cluster_id, coarse_row, coarse_nbr;
    TinyNedoVulkanMeshDesc desc{};
};

static GridCloth buildGrid(uint32_t nx, uint32_t ny, float w = 1.0f, float h = 1.0f) {
    GridCloth g;
    uint32_t N = nx * ny;
    float dx = w / float(nx - 1), dy = h / float(ny - 1);
    float area = 0.5f * dx * dy;
    float density = 0.28f;
    float kb = 1.2e-4f;

    g.pos.resize(N * 4, 0.0f);
    g.pinned.resize(N, 0.0f);

    for (uint32_t j = 0; j < ny; ++j) {
        for (uint32_t i = 0; i < nx; ++i) {
            uint32_t idx = j * nx + i;
            float x = (float(i) / float(nx - 1) - 0.5f) * w;
            float y = 1.2f - (float(j) / float(ny - 1)) * h;
            g.pos[idx * 4 + 0] = x; g.pos[idx * 4 + 1] = y; g.pos[idx * 4 + 2] = 0.0f;
            g.pos[idx * 4 + 3] = density * dx * dy;
            g.pinned[idx] = (j == 0 && (i == 0 || i == nx - 1)) ? 1.0f : 0.0f;
        }
    }

    std::vector<std::set<uint32_t>> adj(N);
    for (uint32_t j = 0; j < ny - 1; ++j) {
        for (uint32_t i = 0; i < nx - 1; ++i) {
            uint32_t a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
            auto addTri = [&](uint32_t i0, uint32_t i1, uint32_t i2) {
                g.faces.insert(g.faces.end(), {i0, i1, i2, 0u});
                g.face_area.push_back(area);
                float ax = g.pos[i1 * 4] - g.pos[i0 * 4], ay = g.pos[i1 * 4 + 1] - g.pos[i0 * 4 + 1];
                float bx = g.pos[i2 * 4] - g.pos[i0 * 4], by = g.pos[i2 * 4 + 1] - g.pos[i0 * 4 + 1];
                float l1 = std::hypot(ax, ay);
                float u1x = ax / l1, u1y = ay / l1;
                float proj = bx * u1x + by * u1y;
                float hh = std::hypot(bx - proj * u1x, by - proj * u1y);
                g.face_dm.insert(g.face_dm.end(), {1.0f / l1, 0.0f, -proj / (l1 * hh), 1.0f / hh});
                adj[i0].insert({i1, i2}); adj[i1].insert({i0, i2}); adj[i2].insert({i0, i1});
            };
            addTri(a, c, b);
            addTri(b, c, d);
            g.hinges.insert(g.hinges.end(), {a, d, c, b});
            g.hinge_w.push_back(kb * 3.0f * (dx * dx + dy * dy) / (2.0f * area));
            if (i + 1 < nx - 1) {
                g.hinges.insert(g.hinges.end(), {c, b + 1 + nx, b, d});
                g.hinge_w.push_back(kb * 3.0f * (dy * dy) / (2.0f * area));
            }
            if (j + 1 < ny - 1) {
                g.hinges.insert(g.hinges.end(), {b, c + nx, c, d});
                g.hinge_w.push_back(kb * 3.0f * (dx * dx) / (2.0f * area));
            }
        }
    }

    g.csr_row.resize(N + 1);
    for (uint32_t i = 0; i < N; ++i) {
        adj[i].insert(i);
        g.csr_row[i] = uint32_t(g.csr_nbr.size());
        for (uint32_t nb : adj[i]) g.csr_nbr.push_back(nb);
    }
    g.csr_row[N] = uint32_t(g.csr_nbr.size());

    uint32_t cnx = (nx + 3) / 4, cny = (ny + 3) / 4;
    uint32_t C = cnx * cny;
    g.cluster_id.resize(N);
    std::vector<uint32_t> csz(C, 0);
    for (uint32_t j = 0; j < ny; ++j) {
        for (uint32_t i = 0; i < nx; ++i) {
            uint32_t cid = (j / 4) * cnx + (i / 4);
            g.cluster_id[j * nx + i] = cid;
            csz[cid]++;
        }
    }
    g.cluster_inv.resize(C);
    for (uint32_t c = 0; c < C; ++c) g.cluster_inv[c] = 1.0f / float(std::max(csz[c], 1u));

    std::vector<std::set<uint32_t>> cadj(C);
    for (uint32_t u = 0; u < N; ++u) {
        uint32_t cu = g.cluster_id[u];
        cadj[cu].insert(cu);
        for (uint32_t e = g.csr_row[u]; e < g.csr_row[u + 1]; ++e) {
            uint32_t cv = g.cluster_id[g.csr_nbr[e]];
            cadj[cu].insert(cv); cadj[cv].insert(cu);
        }
    }
    g.coarse_row.resize(C + 1);
    for (uint32_t c = 0; c < C; ++c) {
        g.coarse_row[c] = uint32_t(g.coarse_nbr.size());
        for (uint32_t nb : cadj[c]) g.coarse_nbr.push_back(nb);
    }
    g.coarse_row[C] = uint32_t(g.coarse_nbr.size());

    g.desc.num_verts = N;
    g.desc.num_faces = uint32_t(g.face_area.size());
    g.desc.num_hinges = uint32_t(g.hinge_w.size());
    g.desc.num_clusters = C;
    g.desc.positions = g.pos.data();
    g.desc.pinned = g.pinned.data();
    g.desc.faces = g.faces.data();
    g.desc.face_dm_inv = g.face_dm.data();
    g.desc.face_area = g.face_area.data();
    g.desc.hinges = g.hinges.data();
    g.desc.hinge_weight = g.hinge_w.data();
    g.desc.csr_row_ptr = g.csr_row.data();
    g.desc.csr_neighbors = g.csr_nbr.data();
    g.desc.csr_nnz = uint32_t(g.csr_nbr.size());
    g.desc.cluster_id = g.cluster_id.data();
    g.desc.cluster_inv_size = g.cluster_inv.data();
    g.desc.coarse_row_ptr = g.coarse_row.data();
    g.desc.coarse_neighbors = g.coarse_nbr.data();
    g.desc.coarse_nnz = uint32_t(g.coarse_nbr.size());
    return g;
}

static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct ProfileField {
    const char* name;
    double TinyNedoVulkanProfile::*value;
};

static const ProfileField profileFields[] = {
    {"total_ms", &TinyNedoVulkanProfile::total_ms},
    {"prepare_pred_ms", &TinyNedoVulkanProfile::prepare_pred_ms},
    {"broadphase_ms", &TinyNedoVulkanProfile::broadphase_ms},
    {"vgrad_ms", &TinyNedoVulkanProfile::vgrad_ms},
    {"cloth_tet_rod_ms", &TinyNedoVulkanProfile::cloth_tet_rod_ms},
    {"contact_grad_ms", &TinyNedoVulkanProfile::contact_grad_ms},
    {"reduce_ms", &TinyNedoVulkanProfile::nedo_reduce_ms},
    {"encode_ms", &TinyNedoVulkanProfile::nedo_encode_ms},
    {"coarse_ms", &TinyNedoVulkanProfile::nedo_coarse_ms},
    {"super_ms", &TinyNedoVulkanProfile::nedo_super_ms},
    {"update_ms", &TinyNedoVulkanProfile::nedo_update_ms},
    {"finish_ms", &TinyNedoVulkanProfile::nedo_finish_ms},
    {"dat_accept_ms", &TinyNedoVulkanProfile::dat_accept_ms},
    {"finish_step_ms", &TinyNedoVulkanProfile::finish_step_ms},
};

int main(int argc, char** argv) {
    const char* weights = (argc > 1) ? argv[1] : TINYNEDO_DEFAULT_WEIGHTS;
    const char* spvDir  = (argc > 2) ? argv[2] : TINYNEDO_DEFAULT_SPV_DIR;
    const char* outJson = (argc > 3) ? argv[3] : "vulkan_benchmark.json";

    char* end = nullptr;
    unsigned long maxSide = (argc > 4) ? std::strtoul(argv[4], &end, 10) : 256u;
    if (maxSide < 33 || maxSide > 256 || (end && *end)) {
        std::fprintf(stderr, "Maximum grid side must be between 33 and 256.\n");
        return 1;
    }
    bool profile = argc > 5 && std::string(argv[5]) == "--profile";
    if (argc > 6 || (argc > 5 && !profile)) {
        std::fprintf(stderr, "Usage: bench_vulkan [weights [shaders [output.json [max-grid-side [--profile]]]]]\n");
        return 1;
    }

    GridCloth testGrid = buildGrid(33, 33);
    auto* ps = tinynedo_vulkan_create(&testGrid.desc, weights, spvDir);
    if (!ps) return 1;
    const std::string deviceName = tinynedo_vulkan_device_name(ps);
    std::vector<int> modes{TINYNEDO_VK_MODE_REPO_GLSL450, TINYNEDO_VK_MODE_SCALAR_F16};
    if (tinynedo_vulkan_has_coopmat(ps)) modes.push_back(TINYNEDO_VK_MODE_COOPMAT);
    if (tinynedo_vulkan_has_coopmat2(ps)) modes.push_back(TINYNEDO_VK_MODE_COOPMAT2);
    std::printf("Vulkan Device: %s (CoopMat=%s, CoopMat2=%s; unavailable paths are not benchmarked)\n",
        tinynedo_vulkan_device_name(ps),
        tinynedo_vulkan_has_coopmat(ps) ? "YES" : "NO",
        tinynedo_vulkan_has_coopmat2(ps) ? "YES" : "NO");

    uint32_t N0 = testGrid.desc.num_verts;
    std::vector<float> grad(N0 * 4), lg(N0 * 4), lu(N0 * 4);
    std::vector<float> reference(N0 * 4), output(N0 * 4);
    for (uint32_t i = 0; i < N0; ++i) {
        grad[i * 4 + 0] = std::sin(float(i) * 0.13f) * 0.8f;
        grad[i * 4 + 1] = std::cos(float(i) * 0.29f) * 1.1f;
        grad[i * 4 + 2] = std::sin(float(i) * 0.47f) * 0.5f;
        grad[i * 4 + 3] = testGrid.pinned[i];
        lg[i * 4 + 0] = std::cos(float(i) * 0.17f) * 0.6f;
        lg[i * 4 + 1] = std::sin(float(i) * 0.31f) * 0.4f;
        lg[i * 4 + 2] = std::cos(float(i) * 0.53f) * 0.7f;
        lu[i * 4 + 0] = std::sin(float(i) * 0.11f) * 1.0e-3f;
        lu[i * 4 + 1] = std::cos(float(i) * 0.23f) * 1.0e-3f;
        lu[i * 4 + 2] = std::sin(float(i) * 0.37f) * 1.0e-3f;
    }
    float lsIn[3] = {-7.5f, -7.5f, -7.5f};
    float referenceScale[3], outputScale[3];
    float parityDiff[TINYNEDO_VK_MODE_COUNT] = {};
    float scaleDiff[TINYNEDO_VK_MODE_COUNT] = {};
    tinynedo_vulkan_forward_only(ps, grad.data(), lg.data(), lu.data(), lsIn,
        TINYNEDO_VK_MODE_SCALAR_F16, reference.data(), referenceScale, nullptr);
    bool parityOk = true;
    for (int mode : modes) {
        tinynedo_vulkan_forward_only(ps, grad.data(), lg.data(), lu.data(), lsIn,
            mode, output.data(), outputScale, nullptr);
        bool finite = true;
        for (size_t i = 0; i < output.size(); ++i) {
            finite &= std::isfinite(output[i]) && std::isfinite(reference[i]);
            parityDiff[mode] = std::max(parityDiff[mode], std::fabs(output[i] - reference[i]));
        }
        for (int i = 0; i < 3; ++i) {
            finite &= std::isfinite(outputScale[i]) && std::isfinite(referenceScale[i]);
            scaleDiff[mode] = std::max(scaleDiff[mode], std::fabs(outputScale[i] - referenceScale[i]));
        }
        bool ok = finite && parityDiff[mode] < 1e-4f && scaleDiff[mode] < 1e-3f;
        parityOk &= ok;
        std::printf("[%s] %s vs Scalar FP16: max_update_diff=%.3e max_logscale_diff=%.3e\n",
            ok ? "PASS" : "FAIL", tinynedo_vulkan_mode_name(mode), parityDiff[mode], scaleDiff[mode]);
    }
    tinynedo_vulkan_destroy(ps);
    if (!parityOk) return 1;

    const uint32_t sizes[] = {33, 48, 64, 128, 181, 256};
    const char* keys[TINYNEDO_VK_MODE_COUNT] = {"repo_glsl", "scalar_f16", "coopmat", "coopmat2"};
    std::ofstream jf(outJson);
    if (!jf) {
        std::fprintf(stderr, "Cannot write benchmark results to %s\n", outJson);
        return 1;
    }
    jf << "{\n  \"backend\": \"Vulkan CoopMat / CoopMat2\",\n  \"device\": \"" << deviceName << "\",\n"
       << "  \"parity_repo_vs_scalar_max_diff\": " << parityDiff[TINYNEDO_VK_MODE_REPO_GLSL450] << ",\n"
       << "  \"parity_coopmat_vs_scalar_max_diff\": ";
    bool hasCoopMat = std::find(modes.begin(), modes.end(), TINYNEDO_VK_MODE_COOPMAT) != modes.end();
    if (hasCoopMat) jf << parityDiff[TINYNEDO_VK_MODE_COOPMAT];
    else jf << "null";
    jf << ",\n  \"parity_logscale_max_diff\": ";
    if (hasCoopMat) jf << scaleDiff[TINYNEDO_VK_MODE_COOPMAT];
    else jf << "null";
    jf << ",\n  \"parity\": {";
    for (size_t i = 0; i < modes.size(); ++i) {
        int mode = modes[i];
        if (i) jf << ", ";
        jf << "\"" << keys[mode] << "\": {\"max_update_diff\": " << parityDiff[mode]
           << ", \"max_logscale_diff\": " << scaleDiff[mode] << "}";
    }
    jf << "},\n  \"results\": [\n";

    bool first = true;
    for (uint32_t side : sizes) {
        if (side > maxSide) continue;
        GridCloth g = buildGrid(side, side);
        auto* s = tinynedo_vulkan_create(&g.desc, weights, spvDir);
        if (!s) return 1;

        TinyNedoVulkanStepParams sp{};
        sp.substeps = 2;
        sp.iterations = 8;
        sp.dt = 1.0f / 60.0f;
        sp.gravity = 9.81f;
        sp.damping = 0.3f;
        sp.mu = 30.0f;
        sp.ka = 30.0f;
        sp.warp_scale = 1.5f;
        sp.weft_scale = 1.0f;
        sp.wind[0] = 2.0f; sp.wind[1] = 0.0f; sp.wind[2] = -3.0f;
        sp.wind_drag = 0.2f; sp.wind_lift = 0.1f;
        sp.floor_y = 0.0f;
        sp.contact_r = 0.012f; sp.contact_k = 1.8e4f; sp.sdf_k = 5.0e4f;
        sp.friction = 0.35f; sp.query_radius = 0.036f;
        sp.sphere_pos[0] = 0.0f; sp.sphere_pos[1] = 0.5f; sp.sphere_pos[2] = -0.15f; sp.sphere_pos[3] = 0.18f;

        TinyNedoVulkanCapsule cap{{0.0f, 0.3f, -0.2f}, 0.12f, {0.0f, 0.9f, -0.2f}, 0.0f, {0.0f, 0.0f, 0.0f}, 0.0f};
        tinynedo_vulkan_set_capsules(s, &cap, 1);

        std::vector<float> gr(g.desc.num_verts * 4, 0.25f);
        std::vector<float> history(g.desc.num_verts * 4, 0.001f);
        for (uint32_t i = 0; i < g.desc.num_verts; ++i) gr[i * 4 + 3] = g.pinned[i];
        double stepMs[TINYNEDO_VK_MODE_COUNT] = {}, fwdMs[TINYNEDO_VK_MODE_COUNT] = {};
        auto runSample = [&](int mode, bool forward) {
            if (forward)
                return tinynedo_vulkan_forward_only(s, gr.data(), history.data(), history.data(),
                    lsIn, mode, nullptr, nullptr, nullptr);
            tinynedo_vulkan_reset(s, g.pos.data(), g.pinned.data());
            sp.mode = mode;
            return tinynedo_vulkan_step(s, &sp, nullptr);
        };
        for (bool forward : {false, true}) {
            std::vector<double> times[TINYNEDO_VK_MODE_COUNT];
            for (int mode : modes)
                for (int w = 0; w < 3; ++w) runSample(mode, forward);
            for (size_t round = 0; round < 15; ++round) {
                for (size_t i = 0; i < modes.size(); ++i) {
                    int mode = modes[(round + i) % modes.size()];
                    times[mode].push_back(runSample(mode, forward));
                }
            }
            for (int mode : modes)
                (forward ? fwdMs[mode] : stepMs[mode]) = median(times[mode]);
        }
        std::printf("N=%6u (%3ux%3u), Auto=%s | 16-iter step / 1-iter NN:",
            g.desc.num_verts, side, side, tinynedo_vulkan_mode_name(tinynedo_vulkan_preferred_mode(s)));
        for (int mode : modes)
            std::printf(" %s=%.4f/%.4fms", tinynedo_vulkan_mode_name(mode), stepMs[mode], fwdMs[mode]);
        std::printf("\n");

        if (!first) jf << ",\n";
        first = false;
        jf << "    {\"grid\": \"" << side << "x" << side << "\", \"verts\": " << g.desc.num_verts
           << ", \"faces\": " << g.desc.num_faces
           << ", \"update_vertices\": " << tinynedo_vulkan_update_vertices(s)
           << ", \"auto_mode\": \"" << tinynedo_vulkan_mode_name(tinynedo_vulkan_preferred_mode(s)) << "\"";
        TinyNedoVulkanMemoryInfo memory{};
        tinynedo_vulkan_memory_info(s, &memory);
        jf << ", \"storage_mode\": \"" << (memory.mapped_storage_bytes ? "mapped" : "device") << "\""
           << ", \"device_local_bytes\": " << memory.device_local_bytes
           << ", \"mapped_storage_bytes\": " << memory.mapped_storage_bytes;
        for (int mode : modes) {
            jf << ", \"step_" << keys[mode] << "_ms\": " << stepMs[mode]
               << ", \"fwd1_" << keys[mode] << "_ms\": " << fwdMs[mode];
            if (mode == TINYNEDO_VK_MODE_COOPMAT || mode == TINYNEDO_VK_MODE_COOPMAT2)
                jf << ", \"fps_" << keys[mode] << "\": " << 1000.0 / stepMs[mode]
                   << ", \"" << keys[mode] << "_speedup_step_vs_scalar\": " << stepMs[1] / stepMs[mode]
                   << ", \"" << keys[mode] << "_speedup_step_vs_repo\": " << stepMs[0] / stepMs[mode]
                   << ", \"" << keys[mode] << "_speedup_fwd_vs_scalar\": " << fwdMs[1] / fwdMs[mode]
                   << ", \"" << keys[mode] << "_speedup_fwd_vs_repo\": " << fwdMs[0] / fwdMs[mode];
        }
        if (profile) {
            jf << ", \"profile\": {";
            bool firstMode = true;
            for (int mode : modes) {
                TinyNedoVulkanProfile samples[3]{}, result{};
                sp.mode = mode;
                for (auto& sample : samples) {
                    tinynedo_vulkan_reset(s, g.pos.data(), g.pinned.data());
                    tinynedo_vulkan_profile_step(s, &sp, &sample);
                }
                if (!firstMode) jf << ", ";
                firstMode = false;
                jf << "\"" << keys[mode] << "\": {";
                bool firstField = true;
                for (const auto& field : profileFields) {
                    std::vector<double> times;
                    for (const auto& sample : samples) times.push_back(sample.*(field.value));
                    result.*(field.value) = median(times);
                    if (!firstField) jf << ", ";
                    firstField = false;
                    jf << "\"" << field.name << "\": " << result.*(field.value);
                }
                jf << "}";
                std::printf("  Profile %s: total=%.4f encode=%.4f update=%.4f finish=%.4fms (3-sample per-pass medians)\n",
                    tinynedo_vulkan_mode_name(mode), result.total_ms, result.nedo_encode_ms,
                    result.nedo_update_ms, result.nedo_finish_ms);
            }
            jf << "}";
        }
        jf << "}";

        tinynedo_vulkan_destroy(s);
    }
    jf << "\n  ]\n}\n";
    jf.close();
    if (!jf) {
        std::fprintf(stderr, "Failed writing benchmark results to %s\n", outJson);
        return 1;
    }
    std::printf("\nSaved Vulkan benchmark JSON -> %s\n", outJson);
    return 0;
}

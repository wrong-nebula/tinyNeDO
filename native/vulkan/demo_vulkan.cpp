// Tiny-NeDO v3 — Native Vulkan 1.3 + CoopMat / CoopMat2 Interactive Sandbox
// Replicates the WebGPU sandbox (index.html / demo.js) with Dear ImGui HUD, all 12 scenes
// (3-Layer Sphere, Cloth + Jelly, Soft Jelly, ABD Box, Curtain, Cloth Table, Cape + Capsules,
// 2-Way Rigid, Torus-Knot SDF, Tearable Silk, RL Cloth Fold, Hair / Rods) + 128x128 Stress,
// GPU smooth normals, and live backend switching.

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_vulkan.h"

#include "tinynedo_vulkan.h"
#include "tinynedo_scenes.h"
#include "tinynedo_app_paths.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#define VK_CHECK(x) do { \
    VkResult err__ = (x); \
    if (err__ != VK_SUCCESS) { \
        std::fprintf(stderr, "Vulkan error %d%s at %s:%d\n", (int)err__, \
            err__ == VK_ERROR_SURFACE_LOST_KHR ? " (presentation surface lost)" : "", __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

// ============================================================================
// Minimal Column-Major 4x4 Math
// ============================================================================
struct Vec3 { float x, y, z; };
struct Mat4 { float m[16]; };

static Vec3 vsub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 vadd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec3 vmul(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static float vdot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 vcross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static Vec3 vnorm(Vec3 a) {
    float l = std::sqrt(vdot(a, a));
    return l > 1e-8f ? vmul(a, 1.0f / l) : Vec3{0, 1, 0};
}

static Mat4 mat4Identity() {
    Mat4 r{};
    r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
    return r;
}

static Mat4 mat4Mul(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row)
            for (int k = 0; k < 4; ++k)
                r.m[c * 4 + row] += a.m[k * 4 + row] * b.m[c * 4 + k];
    return r;
}

static Mat4 mat4PerspectiveVk(float fovyRad, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fovyRad * 0.5f);
    Mat4 r{};
    r.m[0]  = f / aspect;
    r.m[5]  = -f; // Vulkan clip-space Y flipped
    r.m[10] = zf / (zn - zf);
    r.m[11] = -1.0f;
    r.m[14] = (zn * zf) / (zn - zf);
    return r;
}

static Mat4 mat4LookAt(Vec3 eye, Vec3 center, Vec3 up) {
    Vec3 f = vnorm(vsub(center, eye));
    Vec3 s = vnorm(vcross(f, up));
    Vec3 u = vcross(s, f);
    Mat4 r = mat4Identity();
    r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -vdot(s, eye);
    r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -vdot(u, eye);
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  vdot(f, eye);
    return r;
}

static Mat4 mat4TranslateScale(Vec3 t, Vec3 s) {
    Mat4 r{};
    r.m[0] = s.x; r.m[5] = s.y; r.m[10] = s.z; r.m[15] = 1.0f;
    r.m[12] = t.x; r.m[13] = t.y; r.m[14] = t.z;
    return r;
}

// Oriented box world transform: box_rot0/1/2 are local->world rows of R^T (world->local),
// so world = center + R * (half * local) where columns of R are (r0, r1, r2) transposed.
// Specifically: local = (dot(r0, p-c), dot(r1, p-c), dot(r2, p-c)) => p = c + lx*r0 + ly*r1 + lz*r2!
static Mat4 mat4OrientedBox(Vec3 c, tn_scene::Vec3 r0, tn_scene::Vec3 r1, tn_scene::Vec3 r2, Vec3 half) {
    Mat4 m{};
    m.m[0] = r0.x * half.x; m.m[1] = r0.y * half.x; m.m[2] = r0.z * half.x; m.m[3] = 0.0f;
    m.m[4] = r1.x * half.y; m.m[5] = r1.y * half.y; m.m[6] = r1.z * half.y; m.m[7] = 0.0f;
    m.m[8] = r2.x * half.z; m.m[9] = r2.y * half.z; m.m[10] = r2.z * half.z; m.m[11] = 0.0f;
    m.m[12] = c.x; m.m[13] = c.y; m.m[14] = c.z; m.m[15] = 1.0f;
    return m;
}

// Oriented cylinder from p0 to p1 with radius rad (unit cylinder along Y in [-1, 1], radius 1)
static Mat4 mat4CylinderBetween(Vec3 a, Vec3 b, float rad) {
    Vec3 d = vsub(b, a);
    float len = std::sqrt(vdot(d, d));
    Vec3 mid = vmul(vadd(a, b), 0.5f);
    if (len < 1e-6f) return mat4TranslateScale(mid, {rad, 1e-4f, rad});
    Vec3 y = vmul(d, 1.0f / len);
    Vec3 ref = (std::fabs(y.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 x = vnorm(vcross(ref, y));
    Vec3 z = vcross(x, y);
    Mat4 m{};
    m.m[0] = x.x * rad;         m.m[1] = x.y * rad;         m.m[2] = x.z * rad;
    m.m[4] = y.x * (len * 0.5f); m.m[5] = y.y * (len * 0.5f); m.m[6] = y.z * (len * 0.5f);
    m.m[8] = z.x * rad;         m.m[9] = z.y * rad;         m.m[10] = z.z * rad;
    m.m[12] = mid.x;            m.m[13] = mid.y;            m.m[14] = mid.z;
    m.m[15] = 1.0f;
    return m;
}

// ============================================================================
// Solid Primitive Geometry (Unit Sphere, Unit Box [-1,1]^3, Unit Cylinder, Floor)
// ============================================================================
struct SolidVert { float px, py, pz, nx, ny, nz; };

static void buildUnitSphere(std::vector<SolidVert>& verts, std::vector<uint32_t>& idx, int stacks = 20, int slices = 32) {
    verts.clear(); idx.clear();
    const float PI = 3.14159265359f;
    for (int i = 0; i <= stacks; ++i) {
        float phi = PI * float(i) / float(stacks);
        float sp = std::sin(phi), cp = std::cos(phi);
        for (int j = 0; j <= slices; ++j) {
            float th = 2.0f * PI * float(j) / float(slices);
            float x = sp * std::cos(th), y = cp, z = sp * std::sin(th);
            verts.push_back({x, y, z, x, y, z});
        }
    }
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            uint32_t a = i * (slices + 1) + j;
            uint32_t b = a + (slices + 1);
            idx.insert(idx.end(), {a, b, a + 1, a + 1, b, b + 1});
        }
    }
}

static void buildUnitBox(std::vector<SolidVert>& verts, std::vector<uint32_t>& idx) {
    verts.clear(); idx.clear();
    struct Face { float n[3]; float p[4][3]; };
    const Face faces[6] = {
        {{ 1, 0, 0}, {{ 1,-1,-1},{ 1, 1,-1},{ 1, 1, 1},{ 1,-1, 1}}},
        {{-1, 0, 0}, {{-1,-1, 1},{-1, 1, 1},{-1, 1,-1},{-1,-1,-1}}},
        {{ 0, 1, 0}, {{-1, 1,-1},{-1, 1, 1},{ 1, 1, 1},{ 1, 1,-1}}},
        {{ 0,-1, 0}, {{-1,-1, 1},{-1,-1,-1},{ 1,-1,-1},{ 1,-1, 1}}},
        {{ 0, 0, 1}, {{-1,-1, 1},{ 1,-1, 1},{ 1, 1, 1},{-1, 1, 1}}},
        {{ 0, 0,-1}, {{ 1,-1,-1},{-1,-1,-1},{-1, 1,-1},{ 1, 1,-1}}},
    };
    for (int f = 0; f < 6; ++f) {
        uint32_t base = (uint32_t)verts.size();
        for (int k = 0; k < 4; ++k)
            verts.push_back({faces[f].p[k][0], faces[f].p[k][1], faces[f].p[k][2],
                             faces[f].n[0], faces[f].n[1], faces[f].n[2]});
        idx.insert(idx.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
}

static void buildUnitCylinder(std::vector<SolidVert>& verts, std::vector<uint32_t>& idx, int slices = 20) {
    verts.clear(); idx.clear();
    const float PI = 3.14159265359f;
    for (int j = 0; j <= slices; ++j) {
        float th = 2.0f * PI * float(j) / float(slices);
        float x = std::cos(th), z = std::sin(th);
        verts.push_back({x, -1.0f, z, x, 0.0f, z});
        verts.push_back({x,  1.0f, z, x, 0.0f, z});
    }
    for (int j = 0; j < slices; ++j) {
        uint32_t a = j * 2, b = a + 1, c = a + 2, d = a + 3;
        idx.insert(idx.end(), {a, b, c, b, d, c});
    }
}

static void buildFloorQuad(std::vector<SolidVert>& verts, std::vector<uint32_t>& idx, float s = 8.0f) {
    verts = {
        {-s, 0.0f, -s, 0, 1, 0},
        { s, 0.0f, -s, 0, 1, 0},
        { s, 0.0f,  s, 0, 1, 0},
        {-s, 0.0f,  s, 0, 1, 0},
    };
    idx = {0, 2, 1, 0, 3, 2};
}

// ============================================================================
// Vulkan Helpers
// ============================================================================
static std::vector<uint32_t> readSpv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "Failed to open SPIR-V: %s\n", path.c_str()); std::exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> out(sz / 4);
    f.read((char*)out.data(), sz);
    return out;
}

static VkShaderModule makeShader(VkDevice dev, const std::string& path) {
    auto code = readSpv(path);
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = code.size() * 4;
    ci.pCode = code.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &ci, nullptr, &mod));
    return mod;
}

static uint32_t findMemType(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
    std::fprintf(stderr, "No matching Vulkan memory type!\n");
    std::exit(1);
}

struct GpuBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

static GpuBuf createGpuBuf(VkDevice dev, VkPhysicalDevice phys, VkDeviceSize sz,
                           VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
    GpuBuf b{};
    b.size = std::max<VkDeviceSize>(sz, 16);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = b.size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &b.buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = findMemType(phys, req.memoryTypeBits, props);
    VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    if (props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
        VK_CHECK(vkMapMemory(dev, b.mem, 0, b.size, 0, &b.mapped));
    return b;
}

static void destroyGpuBuf(VkDevice dev, GpuBuf& b) {
    if (b.mapped) { vkUnmapMemory(dev, b.mem); b.mapped = nullptr; }
    if (b.buf)    { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
    if (b.mem)    { vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
}

// ============================================================================
// Scene Registry & Demo State
// ============================================================================
struct SceneEntry {
    const char* id;
    const char* label;
};

static const int kNumScenes = 13;
static const SceneEntry kScenes[kNumScenes] = {
    {"sphere3",     "3-Layer Sphere"},
    {"trampoline",  "Cloth + Jelly"},
    {"jelly",       "Soft Jelly"},
    {"abd_box",     "ABD Box + Cloth"},
    {"curtain",     "Curtain"},
    {"pull",        "Cloth Table"},
    {"cape",        "Cape + Capsules"},
    {"hammock2way", "2-Way Rigid"},
    {"torusknot",   "Torus-Knot SDF"},
    {"tear",        "Tearable Silk"},
    {"rl_fold",     "RL Cloth Fold"},
    {"hair_rods",   "Hair / Rods"},
    {"stress",      "128x128 Stress"},
};

struct RenderPC {
    Mat4 viewProj;
    float camPos[4];
    float spherePos[4];
    uint32_t fabricType;
    uint32_t wireframe;
    uint32_t cullTorn;
    uint32_t _pad1;
};

struct SolidCameraUBO {
    Mat4 viewProj;
    float camPos[4];
};

struct SolidPC {
    Mat4 model;
    float colorMat[4];
    float flags[4];
};

struct NormalPC {
    uint32_t num_verts;
    uint32_t num_tris;
    uint32_t op;
    uint32_t _pad;
};

struct BenchSummary {
    bool valid = false;
    std::string sceneLabel;
    double repoMs = 0.0;
    double scalarMs = 0.0;
    double coopMs = 0.0;
    double coop2Ms = 0.0;
};

struct DemoState {
    // Camera
    float yaw = 0.62f;
    float pitch = 0.42f;
    float dist = 1.65f;
    Vec3 target = {0.0f, 0.34f, 0.0f};

    // Mouse / Interaction
    int interactMode = 0; // 0 = Orbit, 1 = Pinch Soft, 2 = Drag Collider
    bool draggingOrbit = false;
    bool draggingPull = false;
    bool draggingCollider = false;
    double lastX = 0.0, lastY = 0.0;
    uint32_t pullVertex = 0xFFFFFFFFu;
    float pullDepth = 1.0f;
    Vec3 pullTarget = {0, 0, 0};

    // Solver & UI Controls
    int sceneIdx = 0;
    int pendingSceneIdx = -1;
    int backendMode = TINYNEDO_VK_MODE_AUTO;
    int fabricType = 0;   // 0=Silk, 1=Linen, 2=Denim
    int substeps = 2;
    int iterations = 6;
    float windSpeed = 0.0f;
    float stiffness = 1.0f;
    bool eeEnabled = true;
    bool subdivEnabled = true;
    bool wireframe = false;
    bool paused = false;
    bool stepOnce = false;
    bool resetRequested = false;
    bool vsync = false;
    bool pendingVsyncToggle = false;
    bool showHud = true;
    bool showTune = false;
    bool benchRequested = false;
    bool fbResized = false;

    // Runtime Collider Overrides (for Drag Collider / animated ABD box / RL grippers)
    float simTime = 0.0f;
    float sphereYaw = 0.0f;
    tn_scene::ColliderSphere curSphere{};
    tn_scene::ColliderBox curBox{};
    float boxVel[3] = {0, 0, 0};
    float sphereVel[3] = {0, 0, 0};
    float rlGrip0[3] = {0, 0, 0};
    float rlGrip1[3] = {0, 0, 0};

    // Stats
    double fpsSmooth = 60.0;
    double frameMsSmooth = 16.6;
    double gpuSimMsSmooth = 0.0;
    int gpuFreqMhz = 0;
    double lastFreqPoll = -1.0;
    BenchSummary bench{};
};

static Vec3 computeCamPos(const DemoState& st) {
    float cp = std::cos(st.pitch), sp = std::sin(st.pitch);
    return {
        st.target.x + st.dist * cp * std::sin(st.yaw),
        st.target.y + st.dist * sp,
        st.target.z + st.dist * cp * std::cos(st.yaw),
    };
}

static void screenRay(const DemoState& st, double mx, double my, int winW, int winH,
                      Vec3& outOrig, Vec3& outDir) {
    Vec3 eye = computeCamPos(st);
    Vec3 f = vnorm(vsub(st.target, eye));
    Vec3 r = vnorm(vcross(f, {0, 1, 0}));
    Vec3 u = vcross(r, f);
    float aspect = float(std::max(winW, 1)) / float(std::max(winH, 1));
    float tanHalf = std::tan(0.5f * (45.0f * 3.14159265f / 180.0f));
    float ndcX = float(2.0 * mx / std::max(winW, 1) - 1.0);
    float ndcY = float(1.0 - 2.0 * my / std::max(winH, 1));
    outOrig = eye;
    outDir = vnorm(vadd(f, vadd(vmul(r, ndcX * aspect * tanHalf), vmul(u, ndcY * tanHalf))));
}

static void applyImGuiStyle() {
    ImGui::StyleColorsDark();
    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowRounding = 10.0f;
    s.FrameRounding = 6.0f;
    s.GrabRounding = 6.0f;
    s.PopupRounding = 8.0f;
    s.WindowPadding = ImVec2(12, 11);
    s.FramePadding = ImVec2(8, 5);
    s.ItemSpacing = ImVec2(6, 6);
    s.WindowBorderSize = 1.0f;
    s.FrameBorderSize = 1.0f;

    ImVec4* c = s.Colors;
    c[ImGuiCol_WindowBg]      = ImVec4(0.078f, 0.090f, 0.114f, 0.88f);
    c[ImGuiCol_Border]        = ImVec4(1.0f, 1.0f, 1.0f, 0.11f);
    c[ImGuiCol_FrameBg]       = ImVec4(1.0f, 1.0f, 1.0f, 0.055f);
    c[ImGuiCol_FrameBgHovered]= ImVec4(1.0f, 1.0f, 1.0f, 0.11f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.408f, 0.643f, 1.0f, 0.25f);
    c[ImGuiCol_Button]        = ImVec4(1.0f, 1.0f, 1.0f, 0.055f);
    c[ImGuiCol_ButtonHovered] = ImVec4(1.0f, 1.0f, 1.0f, 0.12f);
    c[ImGuiCol_ButtonActive]  = ImVec4(0.408f, 0.643f, 1.0f, 0.30f);
    c[ImGuiCol_Header]        = ImVec4(0.408f, 0.643f, 1.0f, 0.18f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.408f, 0.643f, 1.0f, 0.28f);
    c[ImGuiCol_SliderGrab]    = ImVec4(0.408f, 0.643f, 1.0f, 0.90f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.55f, 0.76f, 1.0f, 1.0f);
    c[ImGuiCol_CheckMark]     = ImVec4(0.357f, 0.878f, 0.627f, 1.0f);
    c[ImGuiCol_Text]          = ImVec4(0.933f, 0.945f, 0.965f, 1.0f);
    c[ImGuiCol_TextDisabled]  = ImVec4(0.604f, 0.639f, 0.698f, 1.0f);
}

static bool activeButton(const char* label, bool active, ImVec2 sz = ImVec2(0, 0)) {
    if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button,        ImVec4(0.408f, 0.643f, 1.0f, 0.22f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.408f, 0.643f, 1.0f, 0.32f));
        ImGui::PushStyleColor(ImGuiCol_Border,        ImVec4(0.408f, 0.643f, 1.0f, 0.65f));
        ImGui::PushStyleColor(ImGuiCol_Text,          ImVec4(0.75f,  0.86f,  1.0f, 1.0f));
    }
    bool clicked = ImGui::Button(label, sz);
    if (active) ImGui::PopStyleColor(4);
    return clicked;
}

// ============================================================================
// Main Application
// ============================================================================
int main(int argc, char** argv) {
    std::string weightsPath = TINYNEDO_DEFAULT_WEIGHTS;
    std::string spvDir      = TINYNEDO_DEFAULT_SPV_DIR;
    int initialScene = 0;
    int smokeFrames = 0;
    int initialBackend = TINYNEDO_VK_MODE_AUTO;
    bool syncStep = false;
    double maxFps = 0.0;
    std::string benchmarkJson;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--max-fps" || a == "--benchmark-json") && i + 1 == argc) {
            std::fprintf(stderr, "%s requires a value.\n", a.c_str());
            return 1;
        }
        if (a == "--sync-step") syncStep = true;
        else if (a == "--benchmark-json" && i + 1 < argc) benchmarkJson = argv[++i];
        else if (a == "--max-fps" && i + 1 < argc) {
            char* end = nullptr;
            maxFps = std::strtod(argv[++i], &end);
            if (*end || end == argv[i] || !std::isfinite(maxFps) || maxFps <= 0.0 || maxFps > 1000.0) {
                std::fprintf(stderr, "--max-fps requires a number greater than zero and at most 1000.\n");
                return 1;
            }
        } else if (a == "--weights" && i + 1 < argc) weightsPath = argv[++i];
        else if (a == "--spv" && i + 1 < argc) spvDir = argv[++i];
        else if (a == "--scene" && i + 1 < argc) {
            std::string s = argv[++i];
            for (int k = 0; k < kNumScenes; ++k) if (s == kScenes[k].id) initialScene = k;
        } else if (a == "--smoke-frames" && i + 1 < argc) {
            smokeFrames = std::atoi(argv[++i]);
        } else if (a == "--backend") {
            if (i + 1 == argc) {
                std::fprintf(stderr, "--backend requires auto, repo, scalar, coopmat, or coopmat2.\n");
                return 1;
            }
            std::string name = argv[++i];
            if (name == "auto") initialBackend = TINYNEDO_VK_MODE_AUTO;
            else if (name == "repo") initialBackend = TINYNEDO_VK_MODE_REPO_GLSL450;
            else if (name == "scalar") initialBackend = TINYNEDO_VK_MODE_SCALAR_F16;
            else if (name == "coopmat") initialBackend = TINYNEDO_VK_MODE_COOPMAT;
            else if (name == "coopmat2") initialBackend = TINYNEDO_VK_MODE_COOPMAT2;
            else {
                std::fprintf(stderr, "Unknown backend '%s'; use auto, repo, scalar, coopmat, or coopmat2.\n", name.c_str());
                return 1;
            }
        }
    }

    if (!benchmarkJson.empty() && smokeFrames <= 12) {
        std::fprintf(stderr, "--benchmark-json requires --smoke-frames greater than 12 (initial frames are excluded).\n");
        return 1;
    }
    if (!glfwInit()) { std::fprintf(stderr, "glfwInit failed\n"); return 1; }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* window = glfwCreateWindow(1440, 900, "Tiny-NeDO v3 — Vulkan 1.3 Sandbox", nullptr, nullptr);
    if (!window) { std::fprintf(stderr, "glfwCreateWindow failed\n"); return 1; }

    DemoState st{};
    st.sceneIdx = initialScene;
    st.backendMode = initialBackend;

    // ------------------------------------------------------------------------
    // 1. Vulkan Instance + Surface + Physical Device + Device (CoopMat + FP16)
    // ------------------------------------------------------------------------
    uint32_t glfwExtCount = 0;
    const char** glfwExts = glfwGetRequiredInstanceExtensions(&glfwExtCount);
    std::vector<const char*> instExts(glfwExts, glfwExts + glfwExtCount);

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "TinyNeDO_Vulkan_Sandbox";
    appInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo instCI{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instCI.pApplicationInfo = &appInfo;
    instCI.enabledExtensionCount = (uint32_t)instExts.size();
    instCI.ppEnabledExtensionNames = instExts.data();

    VkInstance instance = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&instCI, nullptr, &instance));

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VK_CHECK(glfwCreateWindowSurface(instance, window, nullptr, &surface));

    uint32_t physCount = 0;
    vkEnumeratePhysicalDevices(instance, &physCount, nullptr);
    if (physCount == 0) { std::fprintf(stderr, "No Vulkan GPU found\n"); return 1; }
    std::vector<VkPhysicalDevice> physDevs(physCount);
    vkEnumeratePhysicalDevices(instance, &physCount, physDevs.data());

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    uint32_t qFamily = 0;
    int bestScore = -1;
    for (auto pd : physDevs) {
        VkPhysicalDeviceProperties pr{};
        vkGetPhysicalDeviceProperties(pd, &pr);
        if (pr.apiVersion < VK_API_VERSION_1_3) continue;

        uint32_t cnt = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &cnt, nullptr);
        std::vector<VkQueueFamilyProperties> qlist(cnt);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &cnt, qlist.data());
        uint32_t qf = UINT32_MAX;
        for (uint32_t i = 0; i < cnt; ++i) {
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surface, &present);
            if ((qlist[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
                (qlist[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && present) {
                qf = i;
                break;
            }
        }
        if (qf == UINT32_MAX) continue;

        uint32_t extCnt = 0;
        if (vkEnumerateDeviceExtensionProperties(pd, nullptr, &extCnt, nullptr) != VK_SUCCESS) continue;
        std::vector<VkExtensionProperties> exts(extCnt);
        if (vkEnumerateDeviceExtensionProperties(pd, nullptr, &extCnt, exts.data()) != VK_SUCCESS) continue;
        bool hasSwapchain = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) hasSwapchain = true;
        }
        if (!hasSwapchain) continue;

        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDevice16BitStorageFeatures f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        f16.pNext = &f12;
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        f13.pNext = &f16;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &f13;
        vkGetPhysicalDeviceFeatures2(pd, &f2);
        if (!f16.storageBuffer16BitAccess ||
            !f12.shaderFloat16 || !f12.vulkanMemoryModel || !f12.vulkanMemoryModelDeviceScope ||
            !f13.synchronization2) {
            continue;
        }

        int score = 10;
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 1000;
        else if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 500;
        else if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 100;
        int mf = tinynedo_vulkan_matrix_features(instance, pd);
        if (mf & TINYNEDO_VK_MATRIX_COOPMAT2) score += 80;
        else if (mf & TINYNEDO_VK_MATRIX_COOPMAT) score += 50;

        if (score > bestScore) {
            bestScore = score;
            phys = pd;
            qFamily = qf;
        }
    }
    if (phys == VK_NULL_HANDLE) {
        std::fprintf(stderr, "No suitable Vulkan 1.3 GPU found (requires FP16, device-scope memory model, swapchain and synchronization2).\n");
        return 1;
    }

    VkPhysicalDeviceProperties devProps{};
    vkGetPhysicalDeviceProperties(phys, &devProps);
    VkPhysicalDeviceFeatures devFeats{};
    vkGetPhysicalDeviceFeatures(phys, &devFeats);
    bool hasWireframe = (devFeats.fillModeNonSolid == VK_TRUE);

    int matrixFeatures = tinynedo_vulkan_matrix_features(instance, phys);
    bool canCoopMat = (matrixFeatures & TINYNEDO_VK_MATRIX_COOPMAT) != 0;
    bool canCoopMat2 = (matrixFeatures & TINYNEDO_VK_MATRIX_COOPMAT2) != 0;

    std::vector<const char*> devExts = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    if (canCoopMat) devExts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (canCoopMat2) devExts.push_back(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);

    VkPhysicalDeviceVulkan12Features feat12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    feat12.shaderFloat16 = VK_TRUE;
    feat12.vulkanMemoryModel = VK_TRUE;
    feat12.vulkanMemoryModelDeviceScope = VK_TRUE;

    VkPhysicalDevice16BitStorageFeatures feat16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    feat16.storageBuffer16BitAccess = VK_TRUE;
    feat16.pNext = &feat12;

    VkPhysicalDeviceVulkan13Features feat13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    feat13.synchronization2 = VK_TRUE;
    feat13.subgroupSizeControl = canCoopMat ? VK_TRUE : VK_FALSE;
    feat13.computeFullSubgroups = canCoopMat ? VK_TRUE : VK_FALSE;
    feat13.pNext = &feat16;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR featCoop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV featCoop2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
    featCoop.cooperativeMatrix = canCoopMat ? VK_TRUE : VK_FALSE;
    featCoop.pNext = canCoopMat2 ? (void*)&featCoop2 : (void*)&feat13;
    featCoop2.cooperativeMatrixFlexibleDimensions = canCoopMat2 ? VK_TRUE : VK_FALSE;
    featCoop2.pNext = &feat13;

    VkPhysicalDeviceFeatures enabledCoreFeats{};
    if (hasWireframe) enabledCoreFeats.fillModeNonSolid = VK_TRUE;

    float qPrio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qPrio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = canCoopMat ? (void*)&featCoop : (void*)&feat13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)devExts.size();
    dci.ppEnabledExtensionNames = devExts.data();
    dci.pEnabledFeatures = &enabledCoreFeats;

    VkDevice device = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, qFamily, 0, &queue);

    // ------------------------------------------------------------------------
    // 2. Swapchain + Depth + RenderPass + Framebuffers
    // ------------------------------------------------------------------------
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat swapFmt = VK_FORMAT_B8G8R8A8_UNORM;
    VkFormat depthFmt = VK_FORMAT_D32_SFLOAT;
    VkExtent2D swapExtent{1440, 900};
    std::vector<VkImage> swapImgs;
    std::vector<VkImageView> swapViews;
    VkImage depthImg = VK_NULL_HANDLE;
    VkDeviceMemory depthMem = VK_NULL_HANDLE;
    VkImageView depthView = VK_NULL_HANDLE;
    VkRenderPass renderPass = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> framebuffers;

    auto createRenderPass = [&]() {
        VkAttachmentDescription atts[2]{};
        atts[0].format = swapFmt;
        atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[0].finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        atts[1].format = depthFmt;
        atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference depthRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &colorRef;
        sub.pDepthStencilAttachment = &depthRef;

        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass = 0;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 2;
        rpci.pAttachments = atts;
        rpci.subpassCount = 1;
        rpci.pSubpasses = &sub;
        rpci.dependencyCount = 1;
        rpci.pDependencies = &dep;
        VK_CHECK(vkCreateRenderPass(device, &rpci, nullptr, &renderPass));
    };

    auto destroySwapchainResources = [&]() {
        for (auto fb : framebuffers) vkDestroyFramebuffer(device, fb, nullptr);
        framebuffers.clear();
        if (depthView) { vkDestroyImageView(device, depthView, nullptr); depthView = VK_NULL_HANDLE; }
        if (depthImg)  { vkDestroyImage(device, depthImg, nullptr); depthImg = VK_NULL_HANDLE; }
        if (depthMem)  { vkFreeMemory(device, depthMem, nullptr); depthMem = VK_NULL_HANDLE; }
        for (auto iv : swapViews) vkDestroyImageView(device, iv, nullptr);
        swapViews.clear();
        if (swapchain) { vkDestroySwapchainKHR(device, swapchain, nullptr); swapchain = VK_NULL_HANDLE; }
    };

    auto createSwapchain = [&](bool wantVsync) {
        VK_CHECK(vkDeviceWaitIdle(device));
        destroySwapchainResources();

        VkSurfaceCapabilitiesKHR caps;
        VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &caps));
        uint32_t fmtCount = 0;
        VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &fmtCount, nullptr));
        std::vector<VkSurfaceFormatKHR> fmts(fmtCount);
        if (fmtCount) VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &fmtCount, fmts.data()));
        fmts.resize(fmtCount);
        if (fmts.empty()) {
            std::fprintf(stderr, "No Vulkan surface formats available for %s.\n", devProps.deviceName);
            std::exit(1);
        }
        VkSurfaceFormatKHR chosen = fmts[0];
        for (auto f : fmts)
            if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) { chosen = f; break; }
        swapFmt = chosen.format;

        uint32_t pmCount = 0;
        VK_CHECK(vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surface, &pmCount, nullptr));
        std::vector<VkPresentModeKHR> pms(pmCount);
        if (pmCount) VK_CHECK(vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surface, &pmCount, pms.data()));
        pms.resize(pmCount);
        if (pms.empty()) {
            std::fprintf(stderr, "No Vulkan presentation modes available for %s.\n", devProps.deviceName);
            std::exit(1);
        }
        VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
        if (!wantVsync) {
            for (auto m : pms) if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) { presentMode = m; break; }
            if (presentMode == VK_PRESENT_MODE_FIFO_KHR)
                for (auto m : pms) if (m == VK_PRESENT_MODE_MAILBOX_KHR) { presentMode = m; break; }
        }
        const char* presentModeName = presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR ? "IMMEDIATE" :
                                     presentMode == VK_PRESENT_MODE_MAILBOX_KHR ? "MAILBOX" : "FIFO";
        std::printf("Swapchain: VSync %s, present mode %s\n", wantVsync ? "on" : "off", presentModeName);
        if (!wantVsync && presentMode == VK_PRESENT_MODE_FIFO_KHR)
            std::fprintf(stderr, "Surface has no IMMEDIATE or MAILBOX mode; FIFO presentation is required despite VSync being off.\n");

        int fw = 0, fh = 0;
        glfwGetFramebufferSize(window, &fw, &fh);
        while (fw == 0 || fh == 0) {
            glfwWaitEvents();
            glfwGetFramebufferSize(window, &fw, &fh);
        }
        swapExtent.width = std::clamp<uint32_t>((uint32_t)fw, caps.minImageExtent.width, caps.maxImageExtent.width);
        swapExtent.height = std::clamp<uint32_t>((uint32_t)fh, caps.minImageExtent.height, caps.maxImageExtent.height);

        uint32_t imgCount = std::max(caps.minImageCount + 1, 2u);
        if (caps.maxImageCount > 0 && imgCount > caps.maxImageCount) imgCount = caps.maxImageCount;

        VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        sci.surface = surface;
        sci.minImageCount = imgCount;
        sci.imageFormat = chosen.format;
        sci.imageColorSpace = chosen.colorSpace;
        sci.imageExtent = swapExtent;
        sci.imageArrayLayers = 1;
        sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        sci.preTransform = caps.currentTransform;
        sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        sci.presentMode = presentMode;
        sci.clipped = VK_TRUE;
        VK_CHECK(vkCreateSwapchainKHR(device, &sci, nullptr, &swapchain));

        uint32_t scCount = 0;
        vkGetSwapchainImagesKHR(device, swapchain, &scCount, nullptr);
        swapImgs.resize(scCount);
        vkGetSwapchainImagesKHR(device, swapchain, &scCount, swapImgs.data());
        swapViews.resize(scCount);
        for (uint32_t i = 0; i < scCount; ++i) {
            VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            iv.image = swapImgs[i];
            iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
            iv.format = swapFmt;
            iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VK_CHECK(vkCreateImageView(device, &iv, nullptr, &swapViews[i]));
        }

        VkImageCreateInfo di{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        di.imageType = VK_IMAGE_TYPE_2D;
        di.format = depthFmt;
        di.extent = {swapExtent.width, swapExtent.height, 1};
        di.mipLevels = 1;
        di.arrayLayers = 1;
        di.samples = VK_SAMPLE_COUNT_1_BIT;
        di.tiling = VK_IMAGE_TILING_OPTIMAL;
        di.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        VK_CHECK(vkCreateImage(device, &di, nullptr, &depthImg));
        VkMemoryRequirements dreq;
        vkGetImageMemoryRequirements(device, depthImg, &dreq);
        VkMemoryAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        dai.allocationSize = dreq.size;
        dai.memoryTypeIndex = findMemType(phys, dreq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(device, &dai, nullptr, &depthMem));
        VK_CHECK(vkBindImageMemory(device, depthImg, depthMem, 0));

        VkImageViewCreateInfo div{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        div.image = depthImg;
        div.viewType = VK_IMAGE_VIEW_TYPE_2D;
        div.format = depthFmt;
        div.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(device, &div, nullptr, &depthView));

        if (!renderPass) createRenderPass();
        framebuffers.resize(scCount);
        for (uint32_t i = 0; i < scCount; ++i) {
            VkImageView views[2] = {swapViews[i], depthView};
            VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fci.renderPass = renderPass;
            fci.attachmentCount = 2;
            fci.pAttachments = views;
            fci.width = swapExtent.width;
            fci.height = swapExtent.height;
            fci.layers = 1;
            VK_CHECK(vkCreateFramebuffer(device, &fci, nullptr, &framebuffers[i]));
        }
    };

    createSwapchain(st.vsync);

    // ------------------------------------------------------------------------
    // 3. Command Pool, Sync Objects, Solid Meshes, and Pipelines
    // ------------------------------------------------------------------------
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qFamily;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd));

    VkSemaphore imgAvail = VK_NULL_HANDLE;
    std::vector<VkSemaphore> renderDonePerImg;
    VkFence inFlight = VK_NULL_HANDLE;
    VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VK_CHECK(vkCreateSemaphore(device, &smci, nullptr, &imgAvail));
    auto syncRenderDoneSemaphores = [&]() {
        for (auto s : renderDonePerImg) vkDestroySemaphore(device, s, nullptr);
        renderDonePerImg.resize(swapImgs.size(), VK_NULL_HANDLE);
        for (size_t i = 0; i < swapImgs.size(); ++i)
            VK_CHECK(vkCreateSemaphore(device, &smci, nullptr, &renderDonePerImg[i]));
    };
    syncRenderDoneSemaphores();
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VK_CHECK(vkCreateFence(device, &fci, nullptr, &inFlight));

    // Upload static solid primitives (floor, sphere, box, cylinder)
    auto uploadStatic = [&](const void* data, size_t bytes, VkBufferUsageFlags usage) {
        GpuBuf b = createGpuBuf(device, phys, bytes, usage,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        std::memcpy(b.mapped, data, bytes);
        return b;
    };

    std::vector<SolidVert> floorV, sphereV, boxV, cylV;
    std::vector<uint32_t> floorI, sphereI, boxI, cylI;
    buildFloorQuad(floorV, floorI);
    buildUnitSphere(sphereV, sphereI);
    buildUnitBox(boxV, boxI);
    buildUnitCylinder(cylV, cylI);

    GpuBuf floorVB  = uploadStatic(floorV.data(),  floorV.size() * sizeof(SolidVert),  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    GpuBuf floorIB  = uploadStatic(floorI.data(),  floorI.size() * sizeof(uint32_t),   VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    GpuBuf sphereVB = uploadStatic(sphereV.data(), sphereV.size() * sizeof(SolidVert), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    GpuBuf sphereIB = uploadStatic(sphereI.data(), sphereI.size() * sizeof(uint32_t),  VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    GpuBuf boxVB    = uploadStatic(boxV.data(),    boxV.size() * sizeof(SolidVert),    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    GpuBuf boxIB    = uploadStatic(boxI.data(),    boxI.size() * sizeof(uint32_t),     VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    GpuBuf cylVB    = uploadStatic(cylV.data(),    cylV.size() * sizeof(SolidVert),    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    GpuBuf cylIB    = uploadStatic(cylI.data(),    cylI.size() * sizeof(uint32_t),     VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    GpuBuf solidCamUBO = createGpuBuf(device, phys, sizeof(SolidCameraUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    // Descriptor Pool for compute normals + upsample + cloth render + solid UBO/SSBO
    VkDescriptorPoolSize poolSizes[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 48},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 16;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = poolSizes;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &descPool));

    // Upsample Cage Compute Pipeline (upsample_cage.comp: 3 SSBOs + 16B push constant)
    VkDescriptorSetLayoutBinding upBinds[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        upBinds[i].binding = i;
        upBinds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        upBinds[i].descriptorCount = 1;
        upBinds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo udslCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    udslCI.bindingCount = 3;
    udslCI.pBindings = upBinds;
    VkDescriptorSetLayout upDSL = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &udslCI, nullptr, &upDSL));

    VkPushConstantRange upPCR{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo uplCI{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    uplCI.setLayoutCount = 1;
    uplCI.pSetLayouts = &upDSL;
    uplCI.pushConstantRangeCount = 1;
    uplCI.pPushConstantRanges = &upPCR;
    VkPipelineLayout upPL = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(device, &uplCI, nullptr, &upPL));

    VkShaderModule upMod = makeShader(device, spvDir + "/upsample_cage.spv");
    VkComputePipelineCreateInfo ucpCI{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ucpCI.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                   VK_SHADER_STAGE_COMPUTE_BIT, upMod, "main", nullptr};
    ucpCI.layout = upPL;
    VkPipeline upPipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ucpCI, nullptr, &upPipe));
    vkDestroyShaderModule(device, upMod, nullptr);

    // Normal Compute Pipeline (mesh_normals.comp: 4 SSBOs + 16B push constant)
    VkDescriptorSetLayoutBinding normBinds[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        normBinds[i].binding = i;
        normBinds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        normBinds[i].descriptorCount = 1;
        normBinds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo ndslCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ndslCI.bindingCount = 4;
    ndslCI.pBindings = normBinds;
    VkDescriptorSetLayout normDSL = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &ndslCI, nullptr, &normDSL));

    VkPushConstantRange normPCR{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(NormalPC)};
    VkPipelineLayoutCreateInfo nplCI{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    nplCI.setLayoutCount = 1;
    nplCI.pSetLayouts = &normDSL;
    nplCI.pushConstantRangeCount = 1;
    nplCI.pPushConstantRanges = &normPCR;
    VkPipelineLayout normPL = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(device, &nplCI, nullptr, &normPL));

    VkShaderModule normMod = makeShader(device, spvDir + "/mesh_normals.spv");
    VkComputePipelineCreateInfo ncpCI{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ncpCI.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                   VK_SHADER_STAGE_COMPUTE_BIT, normMod, "main", nullptr};
    ncpCI.layout = normPL;
    VkPipeline normPipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ncpCI, nullptr, &normPipe));
    vkDestroyShaderModule(device, normMod, nullptr);

    // Cloth/Jelly/Hair Graphics Pipeline (5 SSBOs: pos, normals, meta, tri_idx, face_area + RenderPC)
    VkDescriptorSetLayoutBinding clothBinds[5]{};
    for (uint32_t i = 0; i < 5; ++i) {
        clothBinds[i].binding = i;
        clothBinds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        clothBinds[i].descriptorCount = 1;
        clothBinds[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    }
    VkDescriptorSetLayoutCreateInfo cdslCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    cdslCI.bindingCount = 5;
    cdslCI.pBindings = clothBinds;
    VkDescriptorSetLayout clothDSL = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &cdslCI, nullptr, &clothDSL));

    VkPushConstantRange clothPCR{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(RenderPC)};
    VkPipelineLayoutCreateInfo cplCI{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    cplCI.setLayoutCount = 1;
    cplCI.pSetLayouts = &clothDSL;
    cplCI.pushConstantRangeCount = 1;
    cplCI.pPushConstantRanges = &clothPCR;
    VkPipelineLayout clothPL = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(device, &cplCI, nullptr, &clothPL));

    // Solid Collider / Floor Graphics Pipeline (1 UBO + 1 SSBO RigidBodyBuf + SolidPC)
    VkDescriptorSetLayoutBinding solidBinds[2]{
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo sdslCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sdslCI.bindingCount = 2;
    sdslCI.pBindings = solidBinds;
    VkDescriptorSetLayout solidDSL = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &sdslCI, nullptr, &solidDSL));

    VkPushConstantRange solidPCR{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SolidPC)};
    VkPipelineLayoutCreateInfo splCI{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    splCI.setLayoutCount = 1;
    splCI.pSetLayouts = &solidDSL;
    splCI.pushConstantRangeCount = 1;
    splCI.pPushConstantRanges = &solidPCR;
    VkPipelineLayout solidPL = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(device, &splCI, nullptr, &solidPL));

    auto makeGraphicsPipeline = [&](const std::string& vsPath, const std::string& fsPath,
                                    VkPipelineLayout layout, bool hasVertexInput, bool cullBack, bool wire) {
        VkShaderModule vs = makeShader(device, vsPath);
        VkShaderModule fs = makeShader(device, fsPath);
        VkPipelineShaderStageCreateInfo stages[2]{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr},
        };
        VkVertexInputBindingDescription vbind{0, sizeof(SolidVert), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattr[2]{
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12},
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        if (hasVertexInput) {
            vi.vertexBindingDescriptionCount = 1;
            vi.pVertexBindingDescriptions = &vbind;
            vi.vertexAttributeDescriptionCount = 2;
            vi.pVertexAttributeDescriptions = vattr;
        }
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = 1;
        vp.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = (wire && hasWireframe) ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
        rs.cullMode = cullBack ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;

        VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dy.dynamicStateCount = 2;
        dy.pDynamicStates = dyn;

        VkGraphicsPipelineCreateInfo gpi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpi.stageCount = 2;
        gpi.pStages = stages;
        gpi.pVertexInputState = &vi;
        gpi.pInputAssemblyState = &ia;
        gpi.pViewportState = &vp;
        gpi.pRasterizationState = &rs;
        gpi.pMultisampleState = &ms;
        gpi.pDepthStencilState = &ds;
        gpi.pColorBlendState = &cb;
        gpi.pDynamicState = &dy;
        gpi.layout = layout;
        gpi.renderPass = renderPass;
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpi, nullptr, &pipe));
        vkDestroyShaderModule(device, vs, nullptr);
        vkDestroyShaderModule(device, fs, nullptr);
        return pipe;
    };

    VkPipeline clothPipeFill = makeGraphicsPipeline(spvDir + "/cloth.vert.spv", spvDir + "/cloth.frag.spv", clothPL, false, false, false);
    VkPipeline clothPipeWire = makeGraphicsPipeline(spvDir + "/cloth.vert.spv", spvDir + "/cloth.frag.spv", clothPL, false, false, true);
    VkPipeline solidPipe     = makeGraphicsPipeline(spvDir + "/solid.vert.spv", spvDir + "/solid.frag.spv", solidPL, true,  true,  false);

    // Allocate descriptor sets
    auto allocDS = [&](VkDescriptorSetLayout dsl) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(device, &ai, &ds));
        return ds;
    };
    VkDescriptorSet upDS        = allocDS(upDSL);
    VkDescriptorSet normDS      = allocDS(normDSL);
    VkDescriptorSet normFineDS  = allocDS(normDSL);
    VkDescriptorSet clothDS     = allocDS(clothDSL);
    VkDescriptorSet clothFineDS = allocDS(clothDSL);
    VkDescriptorSet clothHairDS = allocDS(clothDSL);
    VkDescriptorSet solidDS     = allocDS(solidDSL);

    {
        VkDescriptorBufferInfo uboInfo{solidCamUBO.buf, 0, sizeof(SolidCameraUBO)};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = solidDS; w.dstBinding = 0; w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &uboInfo;
        vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
    }

    // ------------------------------------------------------------------------
    // 4. Dear ImGui Initialization
    // ------------------------------------------------------------------------
    VkDescriptorPoolSize imguiPoolSizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
    };
    VkDescriptorPoolCreateInfo ipci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    ipci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    ipci.maxSets = 16;
    ipci.poolSizeCount = 1;
    ipci.pPoolSizes = imguiPoolSizes;
    VkDescriptorPool imguiPool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(device, &ipci, nullptr, &imguiPool));

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    applyImGuiStyle();
    ImGui_ImplGlfw_InitForVulkan(window, true);

    ImGui_ImplVulkan_InitInfo initInfo{};
    initInfo.Instance = instance;
    initInfo.PhysicalDevice = phys;
    initInfo.Device = device;
    initInfo.QueueFamily = qFamily;
    initInfo.Queue = queue;
    initInfo.DescriptorPool = imguiPool;
    initInfo.RenderPass = renderPass;
    initInfo.MinImageCount = 2;
    initInfo.ImageCount = (uint32_t)swapImgs.size();
    initInfo.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ImGui_ImplVulkan_Init(&initInfo);

    // ------------------------------------------------------------------------
    // 5. Scene & Solver Loader
    // ------------------------------------------------------------------------
    tn_scene::BuiltScene scene{};
    TinyNedoVulkanSolver* solver = nullptr;
    GpuBuf meshIB{}, normAccumBuf{}, normalsBuf{}, vertMetaBuf{};
    GpuBuf fineBindBuf{}, finePosBuf{}, fineIB{}, fineMetaBuf{}, fineNormAccumBuf{}, fineNormalsBuf{};
    GpuBuf ribbonIB{}, ribbonMetaBuf{}, torusVB{};
    uint32_t meshIdxCount = 0, fineIdxCount = 0, ribbonIdxCount = 0, torusVertCount = 0;
    bool hasCoopMatSolver = false;
    bool hasCoopMat2Solver = false;

    auto loadScene = [&](int idx) {
        vkDeviceWaitIdle(device);
        if (solver) { tinynedo_vulkan_destroy(solver); solver = nullptr; }
        destroyGpuBuf(device, meshIB);
        destroyGpuBuf(device, normAccumBuf);
        destroyGpuBuf(device, normalsBuf);
        destroyGpuBuf(device, vertMetaBuf);
        destroyGpuBuf(device, fineBindBuf);
        destroyGpuBuf(device, finePosBuf);
        destroyGpuBuf(device, fineIB);
        destroyGpuBuf(device, fineMetaBuf);
        destroyGpuBuf(device, fineNormAccumBuf);
        destroyGpuBuf(device, fineNormalsBuf);
        destroyGpuBuf(device, ribbonIB);
        destroyGpuBuf(device, ribbonMetaBuf);
        destroyGpuBuf(device, torusVB);
        meshIdxCount = fineIdxCount = ribbonIdxCount = torusVertCount = 0;

        st.sceneIdx = idx;
        scene = tn_scene::buildPresetScene(kScenes[idx].id);
        st.simTime = 0.0f;
        st.sphereYaw = 0.0f;
        st.pullVertex = 0xFFFFFFFFu;
        st.curSphere = scene.sphere;
        st.curBox = scene.box;
        st.boxVel[0] = st.boxVel[1] = st.boxVel[2] = 0.0f;
        st.sphereVel[0] = st.sphereVel[1] = st.sphereVel[2] = 0.0f;
        st.windSpeed = std::sqrt(scene.defaultWind[0]*scene.defaultWind[0] + scene.defaultWind[1]*scene.defaultWind[1] + scene.defaultWind[2]*scene.defaultWind[2]);
        st.substeps = (int)scene.defaultSubsteps;
        st.iterations = (int)scene.defaultIters;
        st.eeEnabled = scene.defaultEE;
        st.bench.valid = false;

        // Camera framing tailored per scene
        std::string sid(kScenes[idx].id);
        if (sid == "stress") {
            st.dist = 1.95f; st.target = {0.0f, 0.34f, 0.0f}; st.yaw = 0.65f; st.pitch = 0.44f;
        } else if (sid == "jelly") {
            st.dist = 1.75f; st.target = {0.08f, 0.30f, 0.0f}; st.yaw = 0.55f; st.pitch = 0.38f;
        } else if (sid == "trampoline" || sid == "hammock2way") {
            st.dist = 1.85f; st.target = {0.0f, 0.38f, 0.0f}; st.yaw = 0.62f; st.pitch = 0.42f;
        } else if (sid == "rl_fold") {
            st.dist = 1.35f; st.target = {0.0f, 0.08f, 0.0f}; st.yaw = 0.55f; st.pitch = 0.55f;
        } else if (sid == "hair_rods") {
            st.dist = 1.15f; st.target = {0.0f, 0.30f, 0.0f}; st.yaw = 0.50f; st.pitch = 0.25f;
        } else {
            st.dist = 1.65f; st.target = {0.0f, 0.34f, 0.0f}; st.yaw = 0.62f; st.pitch = 0.42f;
        }

        auto desc = scene.toMeshDesc();
        solver = tinynedo_vulkan_create_with_device(
            phys, device, queue, qFamily, matrixFeatures,
            &desc, weightsPath.c_str(), spvDir.c_str());
        if (!solver) { std::fprintf(stderr, "Failed to create Tiny-NeDO Vulkan solver\n"); std::exit(1); }
        hasCoopMatSolver = (tinynedo_vulkan_has_coopmat(solver) != 0);
        hasCoopMat2Solver = (tinynedo_vulkan_has_coopmat2(solver) != 0);
        if ((!hasCoopMatSolver && st.backendMode == TINYNEDO_VK_MODE_COOPMAT) ||
            (!hasCoopMat2Solver && st.backendMode == TINYNEDO_VK_MODE_COOPMAT2)) {
            std::fprintf(stderr, "%s unavailable; using Auto.\n", tinynedo_vulkan_mode_name(st.backendMode));
            st.backendMode = TINYNEDO_VK_MODE_AUTO;
        }
        tinynedo_vulkan_set_capsules(solver, scene.capsules.empty() ? nullptr : scene.capsules.data(), (uint32_t)scene.capsules.size());

        // Bind solver's GPU rigid body buffer into solidDS (binding 1) for zero-readback rigid rendering
        {
            VkBuffer rbBuf = (VkBuffer)(uintptr_t)tinynedo_vulkan_get_rigid_body_buffer(solver);
            VkDescriptorBufferInfo rbInfo{rbBuf, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = solidDS; w.dstBinding = 1; w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &rbInfo;
            vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
        }

        VkBuffer posBuf  = (VkBuffer)(uintptr_t)tinynedo_vulkan_get_pos_buffer(solver);
        VkBuffer areaBuf = (VkBuffer)(uintptr_t)tinynedo_vulkan_get_face_area_buffer(solver);

        // Coarse triangle index & normal buffers (always valid even if F==0 for hair_rods)
        std::vector<uint32_t> triIdx;
        triIdx.reserve(std::max<uint32_t>(scene.F * 3, 3u));
        for (uint32_t f = 0; f < scene.F; ++f) {
            triIdx.push_back(scene.faces[f * 4 + 0]);
            triIdx.push_back(scene.faces[f * 4 + 1]);
            triIdx.push_back(scene.faces[f * 4 + 2]);
        }
        meshIdxCount = scene.F * 3;
        if (triIdx.empty()) triIdx = {0, 0, 0};
        meshIB       = uploadStatic(triIdx.data(), triIdx.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        vertMetaBuf  = uploadStatic(scene.vertMeta.data(), scene.vertMeta.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        normAccumBuf = createGpuBuf(device, phys, scene.N * 3 * sizeof(int32_t),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        normalsBuf   = createGpuBuf(device, phys, scene.N * 4 * sizeof(float),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        auto writeNormDS = [&](VkDescriptorSet ds, VkBuffer pB, VkBuffer iB, VkBuffer aB, VkBuffer nB) {
            VkDescriptorBufferInfo inf[4] = {{pB, 0, VK_WHOLE_SIZE}, {iB, 0, VK_WHOLE_SIZE}, {aB, 0, VK_WHOLE_SIZE}, {nB, 0, VK_WHOLE_SIZE}};
            VkWriteDescriptorSet w[4]{};
            for (uint32_t i = 0; i < 4; ++i) {
                w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[i].dstSet = ds; w[i].dstBinding = i; w[i].descriptorCount = 1;
                w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w[i].pBufferInfo = &inf[i];
            }
            vkUpdateDescriptorSets(device, 4, w, 0, nullptr);
        };
        auto writeClothDS = [&](VkDescriptorSet ds, VkBuffer pB, VkBuffer nB, VkBuffer mB, VkBuffer iB, VkBuffer faB) {
            VkDescriptorBufferInfo inf[5] = {
                {pB, 0, VK_WHOLE_SIZE}, {nB, 0, VK_WHOLE_SIZE}, {mB, 0, VK_WHOLE_SIZE},
                {iB, 0, VK_WHOLE_SIZE}, {faB, 0, VK_WHOLE_SIZE}
            };
            VkWriteDescriptorSet w[5]{};
            for (uint32_t i = 0; i < 5; ++i) {
                w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[i].dstSet = ds; w[i].dstBinding = i; w[i].descriptorCount = 1;
                w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w[i].pBufferInfo = &inf[i];
            }
            vkUpdateDescriptorSets(device, 5, w, 0, nullptr);
        };

        writeNormDS(normDS, posBuf, meshIB.buf, normAccumBuf.buf, normalsBuf.buf);
        writeClothDS(clothDS, posBuf, normalsBuf.buf, vertMetaBuf.buf, meshIB.buf, areaBuf);

        // 4x Loop Subdivision Cage buffers (when fineN > 0)
        if (scene.fineN > 0 && !scene.fineTriIndices.empty()) {
            fineIdxCount     = uint32_t(scene.fineTriIndices.size());
            fineBindBuf      = uploadStatic(scene.fineBindings.data(), scene.fineBindings.size() * sizeof(tn_scene::CageBinding), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            fineIB           = uploadStatic(scene.fineTriIndices.data(), scene.fineTriIndices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            fineMetaBuf      = uploadStatic(scene.fineMeta.data(), scene.fineMeta.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            finePosBuf       = createGpuBuf(device, phys, scene.fineN * 4 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            fineNormAccumBuf = createGpuBuf(device, phys, scene.fineN * 3 * sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            fineNormalsBuf   = createGpuBuf(device, phys, scene.fineN * 4 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

            VkDescriptorBufferInfo uInf[3] = {{posBuf, 0, VK_WHOLE_SIZE}, {fineBindBuf.buf, 0, VK_WHOLE_SIZE}, {finePosBuf.buf, 0, VK_WHOLE_SIZE}};
            VkWriteDescriptorSet uw[3]{};
            for (uint32_t i = 0; i < 3; ++i) {
                uw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                uw[i].dstSet = upDS; uw[i].dstBinding = i; uw[i].descriptorCount = 1;
                uw[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                uw[i].pBufferInfo = &uInf[i];
            }
            vkUpdateDescriptorSets(device, 3, uw, 0, nullptr);
            writeNormDS(normFineDS, finePosBuf.buf, fineIB.buf, fineNormAccumBuf.buf, fineNormalsBuf.buf);
            writeClothDS(clothFineDS, finePosBuf.buf, fineNormalsBuf.buf, fineMetaBuf.buf, fineIB.buf, areaBuf);
        }

        // Hair / Rod ribbons (when hasRods)
        if (scene.hasRods && !scene.ribbonDrawIds.empty()) {
            ribbonIdxCount = uint32_t(scene.ribbonDrawIds.size());
            ribbonIB       = uploadStatic(scene.ribbonDrawIds.data(), scene.ribbonDrawIds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            ribbonMetaBuf  = uploadStatic(scene.ribbonMeta.data(), scene.ribbonMeta.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            VkBuffer rPos  = (VkBuffer)(uintptr_t)tinynedo_vulkan_get_ribbon_pos_buffer(solver);
            VkBuffer rNrm  = (VkBuffer)(uintptr_t)tinynedo_vulkan_get_ribbon_norm_buffer(solver);
            writeClothDS(clothHairDS, rPos, rNrm, ribbonMetaBuf.buf, ribbonIB.buf, areaBuf);
        }

        // Sculpted Torus-Knot SDF render mesh (when !torusMeshVerts.empty())
        if (!scene.torusMeshVerts.empty()) {
            torusVertCount = uint32_t(scene.torusMeshVerts.size() / 6);
            torusVB = uploadStatic(scene.torusMeshVerts.data(), scene.torusMeshVerts.size() * sizeof(float), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        }
    };

    loadScene(st.sceneIdx);

    // ------------------------------------------------------------------------
    // 6. GLFW Input Callbacks (Respecting ImGui WantCaptureMouse/Keyboard)
    // ------------------------------------------------------------------------
    struct CallbackCtx { DemoState* st; tn_scene::BuiltScene* scene; TinyNedoVulkanSolver** solver; };
    CallbackCtx cbCtx{&st, &scene, &solver};
    glfwSetWindowUserPointer(window, &cbCtx);

    glfwSetFramebufferSizeCallback(window, [](GLFWwindow* w, int, int) {
        auto* ctx = (CallbackCtx*)glfwGetWindowUserPointer(w);
        ctx->st->fbResized = true;
    });

    glfwSetScrollCallback(window, [](GLFWwindow* w, double dx, double dy) {
        ImGui_ImplGlfw_ScrollCallback(w, dx, dy);
        if (ImGui::GetIO().WantCaptureMouse) return;
        auto* ctx = (CallbackCtx*)glfwGetWindowUserPointer(w);
        ctx->st->dist = std::clamp(ctx->st->dist * (1.0f - (float)dy * 0.1f), 0.55f, 6.0f);
    });

    glfwSetMouseButtonCallback(window, [](GLFWwindow* w, int button, int action, int mods) {
        ImGui_ImplGlfw_MouseButtonCallback(w, button, action, mods);
        if (ImGui::GetIO().WantCaptureMouse) return;
        auto* ctx = (CallbackCtx*)glfwGetWindowUserPointer(w);
        auto& s = *ctx->st;
        if (button != GLFW_MOUSE_BUTTON_LEFT) return;

        if (action == GLFW_PRESS) {
            glfwGetCursorPos(w, &s.lastX, &s.lastY);
            bool shiftHeld = (mods & GLFW_MOD_SHIFT) != 0;
            int mode = shiftHeld ? 1 : s.interactMode;
            if (mode == 1 && *ctx->solver) {
                int ww, wh; glfwGetWindowSize(w, &ww, &wh);
                Vec3 ro, rd; screenRay(s, s.lastX, s.lastY, ww, wh, ro, rd);
                const float* pos = tinynedo_vulkan_get_pos_ptr(*ctx->solver);
                uint32_t bestIdx = 0xFFFFFFFFu;
                float bestDist = 0.08f, bestT = 1.0f;
                for (uint32_t i = 0; i < ctx->scene->N; ++i) {
                    Vec3 p{pos[i * 4], pos[i * 4 + 1], pos[i * 4 + 2]};
                    Vec3 d = vsub(p, ro);
                    float t = vdot(d, rd);
                    if (t <= 0.05f) continue;
                    Vec3 proj = vadd(ro, vmul(rd, t));
                    float dist = std::sqrt(vdot(vsub(p, proj), vsub(p, proj)));
                    if (dist < bestDist) { bestDist = dist; bestIdx = i; bestT = t; }
                }
                if (bestIdx != 0xFFFFFFFFu) {
                    s.draggingPull = true;
                    s.pullVertex = bestIdx;
                    s.pullDepth = bestT;
                    s.pullTarget = vadd(ro, vmul(rd, bestT));
                } else {
                    s.draggingOrbit = true;
                }
            } else if (mode == 2) {
                s.draggingCollider = true;
            } else {
                s.draggingOrbit = true;
            }
        } else {
            s.draggingOrbit = false;
            s.draggingPull = false;
            s.draggingCollider = false;
            s.pullVertex = 0xFFFFFFFFu;
        }
    });

    glfwSetCursorPosCallback(window, [](GLFWwindow* w, double x, double y) {
        ImGui_ImplGlfw_CursorPosCallback(w, x, y);
        auto* ctx = (CallbackCtx*)glfwGetWindowUserPointer(w);
        auto& s = *ctx->st;
        double dx = x - s.lastX, dy = y - s.lastY;
        s.lastX = x; s.lastY = y;
        if (ImGui::GetIO().WantCaptureMouse && !s.draggingOrbit && !s.draggingPull && !s.draggingCollider) return;

        if (s.draggingOrbit) {
            s.yaw   -= (float)dx * 0.006f;
            s.pitch  = std::clamp(s.pitch + (float)dy * 0.006f, -0.35f, 1.48f);
        } else if (s.draggingPull) {
            int ww, wh; glfwGetWindowSize(w, &ww, &wh);
            Vec3 ro, rd; screenRay(s, x, y, ww, wh, ro, rd);
            s.pullTarget = vadd(ro, vmul(rd, s.pullDepth));
            s.pullTarget.y = std::max(s.pullTarget.y, 0.03f);
        } else if (s.draggingCollider) {
            Vec3 eye = computeCamPos(s);
            Vec3 f = vnorm(vsub(s.target, eye));
            Vec3 r = vnorm(vcross(f, {0, 1, 0}));
            Vec3 u = vcross(r, f);
            float scale = s.dist * 0.0018f;
            Vec3 delta = vadd(vmul(r, (float)dx * scale), vmul(u, -(float)dy * scale));
            if (s.curSphere.r > 0.0f) {
                s.curSphere.x += delta.x; s.curSphere.y = std::max(s.curSphere.r, s.curSphere.y + delta.y); s.curSphere.z += delta.z;
            } else if (s.curBox.active) {
                s.curBox.x += delta.x; s.curBox.y = std::max(s.curBox.hy, s.curBox.y + delta.y); s.curBox.z += delta.z;
            }
        }
    });

    glfwSetKeyCallback(window, [](GLFWwindow* w, int key, int scancode, int action, int mods) {
        ImGui_ImplGlfw_KeyCallback(w, key, scancode, action, mods);
        if (ImGui::GetIO().WantCaptureKeyboard) return;
        if (action != GLFW_PRESS) return;
        auto* ctx = (CallbackCtx*)glfwGetWindowUserPointer(w);
        auto& s = *ctx->st;
        if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(w, 1);
        else if (key == GLFW_KEY_SPACE) s.paused = !s.paused;
        else if (key == GLFW_KEY_R) s.resetRequested = true;
        else if (key == GLFW_KEY_H) s.showHud = !s.showHud;
        else if (key == GLFW_KEY_B) {
            do {
                s.backendMode++;
                if (s.backendMode == TINYNEDO_VK_MODE_COUNT) s.backendMode = TINYNEDO_VK_MODE_AUTO;
            } while ((s.backendMode == TINYNEDO_VK_MODE_COOPMAT && !tinynedo_vulkan_has_coopmat(*ctx->solver)) ||
                     (s.backendMode == TINYNEDO_VK_MODE_COOPMAT2 && !tinynedo_vulkan_has_coopmat2(*ctx->solver)));
        }
        else if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9) s.pendingSceneIdx = key - GLFW_KEY_1;
    });

    // ------------------------------------------------------------------------
    // 7. Helper to build TinyNedoVulkanStepParams from current DemoState
    // ------------------------------------------------------------------------
    auto buildStepParams = [&](int mode) {
        TinyNedoVulkanStepParams p{};
        p.substeps = (uint32_t)st.substeps;
        p.iterations = (uint32_t)st.iterations;
        p.dt = 1.0f / 60.0f;
        p.gravity = 9.81f;
        p.damping = scene.damping;
        p.mu = scene.mu * st.stiffness;
        p.ka = scene.ka * st.stiffness;
        p.warp_scale = (st.fabricType == 2) ? 1.35f : 1.0f;
        p.weft_scale = (st.fabricType == 1) ? 1.15f : 1.0f;
        p.floor_y = 0.0f;
        p.wind[0] = st.windSpeed * 0.85f;
        p.wind[1] = st.windSpeed * 0.12f * std::sin(st.simTime * 2.3f);
        p.wind[2] = st.windSpeed * 0.45f * std::cos(st.simTime * 1.4f);
        p.wind_drag = (st.windSpeed > 0.01f) ? 0.14f : 0.0f;
        p.wind_lift = (st.windSpeed > 0.01f) ? 0.04f : 0.0f;
        p.contact_r = scene.contactR;
        p.contact_k = scene.contactK;
        p.sdf_k = scene.sdfK;
        p.friction = scene.friction;
        p.friction_eps = 0.01f;
        p.query_radius = scene.queryRadius;
        p.sphere_is_spin = scene.sphere.spin ? 1 : 0;

        p.sphere_pos[0] = st.curSphere.x;
        p.sphere_pos[1] = st.curSphere.y;
        p.sphere_pos[2] = st.curSphere.z;
        p.sphere_pos[3] = st.curSphere.r;
        p.sphere_vel[0] = st.sphereVel[0];
        p.sphere_vel[1] = scene.sphere.spin ? 2.6f : st.sphereVel[1];
        p.sphere_vel[2] = st.sphereVel[2];

        p.box_pos[0] = st.curBox.x;
        p.box_pos[1] = st.curBox.y;
        p.box_pos[2] = st.curBox.z;
        p.box_pos[3] = st.curBox.active ? 1.0f : 0.0f;
        p.box_half[0] = st.curBox.hx;
        p.box_half[1] = st.curBox.hy;
        p.box_half[2] = st.curBox.hz;
        p.pull_radius = 0.12f;

        tn_scene::Vec3 r0, r1, r2;
        tn_scene::eulerBasis(st.curBox.pitch, st.curBox.yaw, st.curBox.roll, r0, r1, r2);
        p.box_rot0[0] = r0.x; p.box_rot0[1] = r0.y; p.box_rot0[2] = r0.z;
        p.box_rot1[0] = r1.x; p.box_rot1[1] = r1.y; p.box_rot1[2] = r1.z;
        p.box_rot2[0] = r2.x; p.box_rot2[1] = r2.y; p.box_rot2[2] = r2.z;
        p.box_vel[0]  = st.boxVel[0]; p.box_vel[1] = st.boxVel[1]; p.box_vel[2] = st.boxVel[2];

        p.pull_vertex = st.draggingPull ? st.pullVertex : 0xFFFFFFFFu;
        p.pull_target[0] = st.pullTarget.x; p.pull_target[1] = st.pullTarget.y;
        p.pull_target[2] = st.pullTarget.z; p.pull_target[3] = st.draggingPull ? 85.0f : 0.0f;
        p.ee_enabled = st.eeEnabled ? 1 : 0;
        p.mode = mode;

        p.enable_tear      = scene.enableTear ? 1 : 0;
        p.enable_plastic   = scene.enablePlastic ? 1 : 0;
        p.yield_thresh     = scene.yieldThresh;
        p.yield_rate       = scene.yieldRate;
        p.tear_thresh      = scene.tearThresh;
        p.min_dm_scale     = scene.minDmScale;
        p.use_pin_targets  = (scene.isRlFold || scene.hasRods) ? 1 : 0;
        p.use_voxel_sdf    = (scene.voxelSdfRes > 0) ? 1 : 0;
        p.use_rigid_bodies = scene.hasGpuRigid ? 1 : 0;
        p.use_rods         = scene.hasRods ? 1 : 0;
        p.rod_wind_drag    = scene.rodWindDrag;
        return p;
    };

    // ------------------------------------------------------------------------
    // 8. Main Render & Simulation Loop
    // ------------------------------------------------------------------------
    auto lastClock = std::chrono::steady_clock::now();
    int frameCounter = 0;
    int titleMode = TINYNEDO_VK_MODE_COUNT;
    bool simTimingPending = false;
    std::vector<double> benchmarkFrames, benchmarkEnqueue, benchmarkSim;
    auto updateSimTiming = [&](double simMs) {
        st.gpuSimMsSmooth = (st.gpuSimMsSmooth == 0.0) ? simMs : (st.gpuSimMsSmooth * 0.90 + simMs * 0.10);
    };

    while (!glfwWindowShouldClose(window)) {
        auto frameStart = std::chrono::steady_clock::now();
        double stepCallMs = 0.0;
        bool stepped = false;
        glfwPollEvents();
        if (smokeFrames > 0 && frameCounter >= smokeFrames) break;

        if (st.pendingSceneIdx >= 0) {
            loadScene(st.pendingSceneIdx);
            simTimingPending = false;
            st.pendingSceneIdx = -1;
        }
        if (st.resetRequested) {
            loadScene(st.sceneIdx);
            simTimingPending = false;
            st.resetRequested = false;
        }
        if (st.pendingVsyncToggle || st.fbResized) {
            createSwapchain(st.vsync);
            syncRenderDoneSemaphores();
            st.pendingVsyncToggle = false;
            st.fbResized = false;
        }
        int activeMode = st.backendMode == TINYNEDO_VK_MODE_AUTO ?
            tinynedo_vulkan_preferred_mode(solver) : st.backendMode;
        if (activeMode != titleMode) {
            std::string title = std::string("Tiny-NeDO v3 - Vulkan 1.3 ") +
                tinynedo_vulkan_mode_name(activeMode) + " Sandbox";
            glfwSetWindowTitle(window, title.c_str());
            titleMode = activeMode;
        }

        // Wait for previous graphics frame BEFORE stepping physics so compute never races graphics
        VK_CHECK(vkWaitForFences(device, 1, &inFlight, VK_TRUE, UINT64_MAX));
        if (simTimingPending) {
            updateSimTiming(tinynedo_vulkan_wait_step(solver));
            simTimingPending = false;
        }

        // Identical fresh state per backend.
        if (st.benchRequested) {
            st.benchRequested = false;
            auto desc = scene.toMeshDesc();
            auto benchMode = [&](int mode) {
                TinyNedoVulkanSolver* tmp = tinynedo_vulkan_create_with_device(
                    phys, device, queue, qFamily, matrixFeatures,
                    &desc, weightsPath.c_str(), spvDir.c_str());
                if (!tmp) return 0.0;
                tinynedo_vulkan_set_capsules(tmp, scene.capsules.empty() ? nullptr : scene.capsules.data(), (uint32_t)scene.capsules.size());
                auto p = buildStepParams(mode);
                for (int w = 0; w < 6; ++w) tinynedo_vulkan_step(tmp, &p, nullptr);
                double sum = 0.0;
                const int NRUN = 20;
                for (int r = 0; r < NRUN; ++r) sum += tinynedo_vulkan_step(tmp, &p, nullptr);
                tinynedo_vulkan_destroy(tmp);
                return sum / NRUN;
            };
            st.bench.sceneLabel = kScenes[st.sceneIdx].label;
            st.bench.repoMs   = benchMode(TINYNEDO_VK_MODE_REPO_GLSL450);
            st.bench.scalarMs = benchMode(TINYNEDO_VK_MODE_SCALAR_F16);
            st.bench.coopMs   = hasCoopMatSolver ? benchMode(TINYNEDO_VK_MODE_COOPMAT) : 0.0;
            st.bench.coop2Ms  = hasCoopMat2Solver ? benchMode(TINYNEDO_VK_MODE_COOPMAT2) : 0.0;
            st.bench.valid = true;
        }

        // Step physics simulation
        if (!st.paused || st.stepOnce) {
            st.stepOnce = false;
            st.simTime += 1.0f / 60.0f;

            // Animated ABD box motion (matches demo.js feel)
            if (std::string(kScenes[st.sceneIdx].id) == "abd_box" && !st.draggingCollider) {
                float prevY = st.curBox.y;
                st.curBox.yaw   = 0.35f + 0.45f * std::sin(st.simTime * 0.9f);
                st.curBox.pitch = 0.25f * std::cos(st.simTime * 0.7f);
                st.curBox.y     = 0.36f + 0.05f * std::sin(st.simTime * 1.4f);
                st.boxVel[0]    = 0.0f;
                st.boxVel[1]    = (st.curBox.y - prevY) * 60.0f;
                st.boxVel[2]    = 0.0f;
            } else {
                st.boxVel[0] = st.boxVel[1] = st.boxVel[2] = 0.0f;
            }

            // Animated Curtain swinging sphere OR Tearable Silk drop-through heavy ball
            if (scene.sphere.swing && !st.draggingCollider) {
                float prevZ = st.curSphere.z;
                st.curSphere.z = -0.30f + 0.52f * std::sin(st.simTime * 1.65f);
                st.sphereVel[0] = 0.0f;
                st.sphereVel[1] = 0.0f;
                st.sphereVel[2] = (st.curSphere.z - prevZ) * 60.0f;
            } else if (scene.sphere.dropThrough && !st.draggingCollider) {
                const float fdt = 1.0f / 60.0f;
                st.curSphere.vy -= 4.8f * fdt;
                st.curSphere.y += st.curSphere.vy * fdt;
                if (st.curSphere.y < st.curSphere.r) {
                    st.curSphere.y = st.curSphere.r;
                    st.curSphere.vy = -st.curSphere.vy * 0.32f;
                    if (std::fabs(st.curSphere.vy) < 0.08f) st.curSphere.vy = 0.0f;
                }
                st.sphereVel[0] = 0.0f;
                st.sphereVel[1] = st.curSphere.vy;
                st.sphereVel[2] = 0.0f;
            } else {
                st.sphereVel[0] = st.sphereVel[1] = st.sphereVel[2] = 0.0f;
            }

            // Kinematic moving pin targets for RL Cloth Fold & Hair / Rods
            if (scene.isRlFold) {
                float phase = std::fmod(st.simTime, 5.5f);
                float u = std::clamp(phase / 3.8f, 0.0f, 1.0f);
                float s = 0.5f - 0.5f * std::cos(u * 3.14159265f);
                float gx = -0.31f + 0.58f * s;
                float gy = 0.032f + 0.17f * std::sin(3.14159265f * s);
                st.rlGrip0[0] = gx; st.rlGrip0[1] = gy; st.rlGrip0[2] = -0.31f;
                st.rlGrip1[0] = gx; st.rlGrip1[1] = gy; st.rlGrip1[2] =  0.31f;
                std::vector<float> pt(scene.N * 4, 0.0f);
                pt[scene.rlGripV0 * 4 + 0] = st.rlGrip0[0]; pt[scene.rlGripV0 * 4 + 1] = st.rlGrip0[1];
                pt[scene.rlGripV0 * 4 + 2] = st.rlGrip0[2]; pt[scene.rlGripV0 * 4 + 3] = 1.0f;
                pt[scene.rlGripV1 * 4 + 0] = st.rlGrip1[0]; pt[scene.rlGripV1 * 4 + 1] = st.rlGrip1[1];
                pt[scene.rlGripV1 * 4 + 2] = st.rlGrip1[2]; pt[scene.rlGripV1 * 4 + 3] = 1.0f;
                tinynedo_vulkan_set_pin_targets(solver, pt.data(), scene.N);
            } else if (scene.hasRods && !scene.hairRoots.empty()) {
                st.sphereYaw += 0.85f * (1.0f / 60.0f);
                std::vector<float> pt(scene.N * 4, 0.0f);
                for (const auto& hr : scene.hairRoots) {
                    float phi = hr.phi + st.sphereYaw;
                    pt[hr.vid * 4 + 0] = st.curSphere.x + hr.r * std::sin(hr.theta) * std::cos(phi);
                    pt[hr.vid * 4 + 1] = st.curSphere.y + hr.r * std::cos(hr.theta);
                    pt[hr.vid * 4 + 2] = st.curSphere.z + hr.r * std::sin(hr.theta) * std::sin(phi);
                    pt[hr.vid * 4 + 3] = 1.0f;
                }
                tinynedo_vulkan_set_pin_targets(solver, pt.data(), scene.N);
            }

            auto sp = buildStepParams(st.backendMode);
            auto stepStart = std::chrono::steady_clock::now();
            if (syncStep) {
                updateSimTiming(tinynedo_vulkan_step(solver, &sp, nullptr));
            } else {
                tinynedo_vulkan_step_async(solver, &sp);
                simTimingPending = true;
            }
            stepCallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - stepStart).count();
            stepped = true;
#ifdef __linux__
            double tNow = glfwGetTime();
            if (tNow - st.lastFreqPoll >= 0.25) {
                st.lastFreqPoll = tNow;
                int mhz = 0;
                for (int c = 0; c < 4 && mhz == 0; ++c) {
                    char pbuf[128];
                    std::snprintf(pbuf, sizeof(pbuf), "/sys/class/drm/card%d/device/tile0/gt0/freq0/act_freq", c);
                    if (FILE* fp = std::fopen(pbuf, "r")) {
                        if (std::fscanf(fp, "%d", &mhz) != 1) mhz = 0;
                        std::fclose(fp);
                    }
                }
                if (mhz > 0) st.gpuFreqMhz = mhz;
            }
#endif
        }

        // Acquire swapchain image
        uint32_t imgIdx = 0;
        VkResult acq = vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, imgAvail, VK_NULL_HANDLE, &imgIdx);
        if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
            createSwapchain(st.vsync);
            syncRenderDoneSemaphores();
            continue;
        }
        if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
            VK_CHECK(acq);
        }
        VK_CHECK(vkResetFences(device, 1, &inFlight));

        // Build Dear ImGui frame
        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        if (st.showHud) {
            ImGui::SetNextWindowPos(ImVec2(16, 16), ImGuiCond_Always);
            ImGui::SetNextWindowSize(ImVec2(396, 0), ImGuiCond_Always);
            ImGuiWindowFlags wflags = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar;
            ImGui::Begin("##HUD", nullptr, wflags);

            // Title row + badges
            ImGui::Text("Tiny-NeDO v3 Vulkan");
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.357f, 0.878f, 0.627f, 1.0f), "[%s%s]",
                st.backendMode == TINYNEDO_VK_MODE_AUTO ? "Auto: " : "",
                tinynedo_vulkan_mode_name(activeMode));
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.408f, 0.643f, 1.0f, 1.0f), "%.0f FPS", st.fpsSmooth);
            ImGui::TextDisabled("13.4K params | 3-Level V-Cycle | VT+EE + Planar-DAT");

            // Stats card
            ImGui::Separator();
            ImGui::Columns(2, nullptr, false);
            ImGui::TextDisabled("FRAME / GPU SIM");
            if (st.gpuFreqMhz > 0)
                ImGui::Text("%.2f ms  (sim %.2f ms @ %d MHz)", st.frameMsSmooth, st.gpuSimMsSmooth, st.gpuFreqMhz);
            else
                ImGui::Text("%.2f ms  (sim %.2f ms)", st.frameMsSmooth, st.gpuSimMsSmooth);
            ImGui::NextColumn();
            ImGui::TextDisabled("SIM CLOCK");
            ImGui::Text("t = %.2f s", st.simTime);
            ImGui::Columns(1);
            ImGui::TextDisabled("MESH: N=%u  F=%u  T=%u  C=%u  S=%u",
                                scene.N, scene.F, scene.T, scene.C, scene.S);
            ImGui::TextDisabled("GPU: %s", devProps.deviceName);

            // Scene Grid (12 Interactive Scenes + 128x128 Stress)
            ImGui::Separator();
            ImGui::TextDisabled("SCENE (12 SCENES + STRESS)");
            float bw = (ImGui::GetContentRegionAvail().x - 12.0f) / 3.0f;
            for (int i = 0; i < kNumScenes; ++i) {
                if (i % 3 != 0) ImGui::SameLine();
                if (activeButton(kScenes[i].label, st.sceneIdx == i, ImVec2(bw, 0))) {
                    st.pendingSceneIdx = i;
                }
            }

            // Tune / Fabric PBR & Physics
            if (ImGui::Button(st.showTune ? "Tune / Fabric PBR ^" : "Tune / Fabric PBR v",
                              ImVec2(ImGui::GetContentRegionAvail().x, 0))) {
                st.showTune = !st.showTune;
            }
            if (st.showTune) {
                float fw = (ImGui::GetContentRegionAvail().x - 12.0f) / 3.0f;
                const char* fabNames[3] = {"Silk", "Linen", "Denim"};
                for (int f = 0; f < 3; ++f) {
                    if (f > 0) ImGui::SameLine();
                    if (activeButton(fabNames[f], st.fabricType == f, ImVec2(fw, 0))) st.fabricType = f;
                }
                ImGui::SliderFloat("Wind (m/s)", &st.windSpeed, 0.0f, 8.0f, "%.1f");
                ImGui::SliderFloat("Stiffness", &st.stiffness, 0.4f, 2.5f, "%.2fx");
            }

            // Substeps & Iterations
            ImGui::Separator();
            ImGui::TextDisabled("SUBSTEPS & TINY-NEDO ITERATIONS");
            {
                float sw = (ImGui::GetContentRegionAvail().x - 12.0f) / 3.0f;
                const char* subLbl[3] = {"1x60Hz", "2x120Hz", "3x180Hz"};
                for (int s = 1; s <= 3; ++s) {
                    if (s > 1) ImGui::SameLine();
                    if (activeButton(subLbl[s - 1], st.substeps == s, ImVec2(sw, 0))) st.substeps = s;
                }
                float iw = (ImGui::GetContentRegionAvail().x - 18.0f) / 4.0f;
                const int itVals[4] = {4, 6, 10, 16};
                const char* itLbl[4] = {"4 it", "6 it", "10 it", "16 it"};
                for (int k = 0; k < 4; ++k) {
                    if (k > 0) ImGui::SameLine();
                    if (activeButton(itLbl[k], st.iterations == itVals[k], ImVec2(iw, 0))) st.iterations = itVals[k];
                }
            }

            // Vulkan Compute Backend & A/B Benchmark
            ImGui::Separator();
            ImGui::TextDisabled("VULKAN BACKEND & BENCHMARK");
            {
                float mw = (ImGui::GetContentRegionAvail().x - 6.0f) / 2.0f;
                std::string autoLabel = std::string("Auto: ") +
                    tinynedo_vulkan_mode_name(tinynedo_vulkan_preferred_mode(solver));
                if (activeButton(autoLabel.c_str(), st.backendMode == TINYNEDO_VK_MODE_AUTO, ImVec2(-1, 0)))
                    st.backendMode = TINYNEDO_VK_MODE_AUTO;
                if (activeButton("Repo GLSL", st.backendMode == TINYNEDO_VK_MODE_REPO_GLSL450, ImVec2(mw, 0)))
                    st.backendMode = TINYNEDO_VK_MODE_REPO_GLSL450;
                ImGui::SameLine();
                if (activeButton("Scalar FP16", st.backendMode == TINYNEDO_VK_MODE_SCALAR_F16, ImVec2(mw, 0)))
                    st.backendMode = TINYNEDO_VK_MODE_SCALAR_F16;
                ImGui::BeginDisabled(!hasCoopMatSolver);
                if (activeButton("CoopMat", st.backendMode == TINYNEDO_VK_MODE_COOPMAT, ImVec2(mw, 0)))
                    st.backendMode = TINYNEDO_VK_MODE_COOPMAT;
                ImGui::EndDisabled();
                ImGui::SameLine();
                ImGui::BeginDisabled(!hasCoopMat2Solver);
                if (activeButton("CoopMat2", st.backendMode == TINYNEDO_VK_MODE_COOPMAT2, ImVec2(mw, 0)))
                    st.backendMode = TINYNEDO_VK_MODE_COOPMAT2;
                ImGui::EndDisabled();

                if (ImGui::Checkbox("VSync (FIFO)", &st.vsync)) st.pendingVsyncToggle = true;
                ImGui::SameLine();
                if (ImGui::Button("Run Backend Benchmark", ImVec2(ImGui::GetContentRegionAvail().x, 0)))
                    st.benchRequested = true;

                if (st.bench.valid) {
                    ImGui::Text("A/B (%s): Repo %.2f | Scalar %.2f ms",
                                st.bench.sceneLabel.c_str(), st.bench.repoMs, st.bench.scalarMs);
                    if (hasCoopMatSolver) ImGui::Text("CoopMat: %.3f ms", st.bench.coopMs);
                    if (hasCoopMat2Solver) ImGui::Text("CoopMat2: %.3f ms", st.bench.coop2Ms);
                }
            }

            // Interaction & Solver Controls
            ImGui::Separator();
            ImGui::TextDisabled("INTERACTION & SOLVER");
            {
                float mw = (ImGui::GetContentRegionAvail().x - 12.0f) / 3.0f;
                if (activeButton("Orbit", st.interactMode == 0, ImVec2(mw, 0))) st.interactMode = 0;
                ImGui::SameLine();
                if (activeButton("Pinch Soft", st.interactMode == 1, ImVec2(mw, 0))) st.interactMode = 1;
                ImGui::SameLine();
                if (activeButton("Drag Collider", st.interactMode == 2, ImVec2(mw, 0))) st.interactMode = 2;

                if (activeButton(st.eeEnabled ? "EE: ON" : "EE: OFF", st.eeEnabled, ImVec2(mw, 0)))
                    st.eeEnabled = !st.eeEnabled;
                ImGui::SameLine();
                if (activeButton(st.subdivEnabled ? "4x Subdiv: ON" : "4x Subdiv: OFF", st.subdivEnabled, ImVec2(mw, 0)))
                    st.subdivEnabled = !st.subdivEnabled;
                ImGui::SameLine();
                if (activeButton("Wireframe", st.wireframe, ImVec2(mw, 0)))
                    st.wireframe = !st.wireframe;

                if (activeButton(st.paused ? "Resume" : "Pause", st.paused, ImVec2(mw, 0))) st.paused = !st.paused;
                ImGui::SameLine();
                if (ImGui::Button("Step", ImVec2(mw, 0))) { st.paused = true; st.stepOnce = true; }
                ImGui::SameLine();
                if (ImGui::Button("Reset", ImVec2(mw, 0))) st.resetRequested = true;
            }

            ImGui::Separator();
            ImGui::TextDisabled("Drag: Orbit | Shift+Drag: Pinch | 1-9: Scene | B: Backend | H: HUD");
            ImGui::End();
        }

        ImGui::Render();

        // Update camera matrices
        Vec3 camPos = computeCamPos(st);
        float aspect = float(swapExtent.width) / float(std::max(swapExtent.height, 1u));
        Mat4 viewProj = mat4Mul(mat4PerspectiveVk(45.0f * 3.14159265f / 180.0f, aspect, 0.05f, 40.0f),
                                mat4LookAt(camPos, st.target, {0, 1, 0}));

        SolidCameraUBO camUBO{};
        camUBO.viewProj = viewProj;
        camUBO.camPos[0] = camPos.x; camUBO.camPos[1] = camPos.y; camUBO.camPos[2] = camPos.z; camUBO.camPos[3] = 1.0f;
        std::memcpy(solidCamUBO.mapped, &camUBO, sizeof(camUBO));

        // Update Hair / Rod ribbons on GPU right before render pass (camera-facing)
        if (scene.hasRods && ribbonIdxCount > 0) {
            float cp[3] = {camPos.x, camPos.y, camPos.z};
            tinynedo_vulkan_build_rod_ribbons(solver, cp, 0.0055f);
        }

        // Record Command Buffer: Compute->Vertex visibility barrier -> Optional 4x Subdiv -> Normals -> Render Pass
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &cbi));

        auto normBarrier = [&]() {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        };
        // Ensure prior compute solver / ribbon writes are visible to vertex & compute stages
        normBarrier();

        bool useSubdiv = st.subdivEnabled && scene.fineN > 0 && fineIdxCount > 0 && !scene.enableTear && !scene.hasRods;

        // 1. Optional 4x Loop Subdivision upsampling + smooth triangle-derived vertex normals on GPU
        if (useSubdiv) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, upPipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, upPL, 0, 1, &upDS, 0, nullptr);
            uint32_t upPC[4] = {scene.fineN, 0, 0, 0};
            vkCmdPushConstants(cmd, upPL, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(upPC), upPC);
            vkCmdDispatch(cmd, (scene.fineN + 63) / 64, 1, 1);
            normBarrier();

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, normPipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, normPL, 0, 1, &normFineDS, 0, nullptr);
            NormalPC npc{scene.fineN, scene.fineF, 0, 0};
            vkCmdPushConstants(cmd, normPL, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), &npc);
            vkCmdDispatch(cmd, (scene.fineN + 63) / 64, 1, 1);
            normBarrier();
            npc.op = 1;
            vkCmdPushConstants(cmd, normPL, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), &npc);
            vkCmdDispatch(cmd, (scene.fineF + 63) / 64, 1, 1);
            normBarrier();
            npc.op = 2;
            vkCmdPushConstants(cmd, normPL, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), &npc);
            vkCmdDispatch(cmd, (scene.fineN + 63) / 64, 1, 1);
            normBarrier();
        } else if (scene.F > 0 && !scene.hasRods) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, normPipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, normPL, 0, 1, &normDS, 0, nullptr);
            NormalPC npc{scene.N, scene.F, 0, 0};
            vkCmdPushConstants(cmd, normPL, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), &npc);
            vkCmdDispatch(cmd, (scene.N + 63) / 64, 1, 1);
            normBarrier();
            npc.op = 1;
            vkCmdPushConstants(cmd, normPL, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), &npc);
            vkCmdDispatch(cmd, (scene.F + 63) / 64, 1, 1);
            normBarrier();
            npc.op = 2;
            vkCmdPushConstants(cmd, normPL, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), &npc);
            vkCmdDispatch(cmd, (scene.N + 63) / 64, 1, 1);
            normBarrier();
        }

        // 2. Main Graphics Render Pass
        VkClearValue clears[2]{};
        clears[0].color = {{0.075f, 0.082f, 0.098f, 1.0f}};
        clears[1].depthStencil = {1.0f, 0};

        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = renderPass;
        rpbi.framebuffer = framebuffers[imgIdx];
        rpbi.renderArea.extent = swapExtent;
        rpbi.clearValueCount = 2;
        rpbi.pClearValues = clears;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport vp{0.0f, 0.0f, (float)swapExtent.width, (float)swapExtent.height, 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, swapExtent};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);

        // 2a. Draw Solids (Floor + Sphere + Oriented ABD Box + Capsules)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, solidPipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, solidPL, 0, 1, &solidDS, 0, nullptr);
        VkDeviceSize zeroOff = 0;

        auto drawSolid = [&](const GpuBuf& vb, const GpuBuf& ib, uint32_t count,
                             const Mat4& model, float r, float g, float b, float met, float isSolid) {
            SolidPC spc{model, {r, g, b, met}, {isSolid, 0, 0, 0}};
            vkCmdPushConstants(cmd, solidPL, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(spc), &spc);
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb.buf, &zeroOff);
            vkCmdBindIndexBuffer(cmd, ib.buf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, count, 1, 0, 0, 0);
        };

        // Floor
        drawSolid(floorVB, floorIB, (uint32_t)floorI.size(), mat4Identity(), 0.2f, 0.2f, 0.24f, 0.1f, 0.0f);

        // Sphere collider
        if (st.curSphere.r > 0.0f) {
            float vr = std::max(st.curSphere.r - 0.004f, 0.01f);
            drawSolid(sphereVB, sphereIB, (uint32_t)sphereI.size(),
                      mat4TranslateScale({st.curSphere.x, st.curSphere.y, st.curSphere.z}, {vr, vr, vr}),
                      0.55f, 0.62f, 0.72f, 0.75f, 1.0f);
        }

        // Oriented ABD Box collider
        if (st.curBox.active) {
            tn_scene::Vec3 r0, r1, r2;
            tn_scene::eulerBasis(st.curBox.pitch, st.curBox.yaw, st.curBox.roll, r0, r1, r2);
            Mat4 boxM = mat4OrientedBox({st.curBox.x, st.curBox.y, st.curBox.z}, r0, r1, r2,
                                        {st.curBox.hx, st.curBox.hy, st.curBox.hz});
            drawSolid(boxVB, boxIB, (uint32_t)boxI.size(), boxM, 0.45f, 0.56f, 0.70f, 0.55f, 1.0f);
        }

        // Capsule colliders (e.g. Cape + Capsules)
        for (const auto& c : scene.capsules) {
            Vec3 a{c.p0[0], c.p0[1], c.p0[2]}, b{c.p1[0], c.p1[1], c.p1[2]};
            float vr = std::max(c.r - 0.003f, 0.01f);
            drawSolid(cylVB, cylIB, (uint32_t)cylI.size(), mat4CylinderBetween(a, b, vr), 0.52f, 0.58f, 0.68f, 0.7f, 1.0f);
            drawSolid(sphereVB, sphereIB, (uint32_t)sphereI.size(), mat4TranslateScale(a, {vr, vr, vr}), 0.52f, 0.58f, 0.68f, 0.7f, 1.0f);
            drawSolid(sphereVB, sphereIB, (uint32_t)sphereI.size(), mat4TranslateScale(b, {vr, vr, vr}), 0.52f, 0.58f, 0.68f, 0.7f, 1.0f);
        }

        // Zero-readback GPU 2-Way Rigid Body box (hammock2way)
        if (scene.hasGpuRigid) {
            SolidPC spc{mat4Identity(), {0.84f, 0.58f, 0.30f, 0.45f}, {1.0f, 1.0f, 0.0f, 0.0f}};
            vkCmdPushConstants(cmd, solidPL, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(spc), &spc);
            vkCmdBindVertexBuffers(cmd, 0, 1, &boxVB.buf, &zeroOff);
            vkCmdBindIndexBuffer(cmd, boxIB.buf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, (uint32_t)boxI.size(), 1, 0, 0, 0);
        }

        // Sculpted 3D Voxel SDF Torus-Knot mesh (torusknot)
        if (torusVertCount > 0) {
            SolidPC spc{mat4Identity(), {0.72f, 0.66f, 0.62f, 0.82f}, {1.0f, 0.0f, 0.0f, 0.0f}};
            vkCmdPushConstants(cmd, solidPL, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(spc), &spc);
            vkCmdBindVertexBuffers(cmd, 0, 1, &torusVB.buf, &zeroOff);
            vkCmdDraw(cmd, torusVertCount, 1, 0, 0);
        }

        // RL Cloth Fold dual gripper spheres
        if (scene.isRlFold) {
            drawSolid(sphereVB, sphereIB, (uint32_t)sphereI.size(),
                      mat4TranslateScale({st.rlGrip0[0], st.rlGrip0[1], st.rlGrip0[2]}, {0.022f, 0.022f, 0.022f}),
                      0.25f, 0.88f, 0.78f, 0.5f, 1.0f);
            drawSolid(sphereVB, sphereIB, (uint32_t)sphereI.size(),
                      mat4TranslateScale({st.rlGrip1[0], st.rlGrip1[1], st.rlGrip1[2]}, {0.022f, 0.022f, 0.022f}),
                      0.25f, 0.88f, 0.78f, 0.5f, 1.0f);
        }

        // 2b. Draw Cloth / Jelly / Hair Ribbons (non-indexed via tri_idx SSBO for torn-face culling)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, st.wireframe ? clothPipeWire : clothPipeFill);
        VkDescriptorSet activeClothDS = scene.hasRods ? clothHairDS : (useSubdiv ? clothFineDS : clothDS);
        uint32_t drawVertCount = scene.hasRods ? ribbonIdxCount : (useSubdiv ? fineIdxCount : meshIdxCount);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, clothPL, 0, 1, &activeClothDS, 0, nullptr);
        RenderPC rpc{};
        rpc.viewProj = viewProj;
        rpc.camPos[0] = camPos.x; rpc.camPos[1] = camPos.y; rpc.camPos[2] = camPos.z; rpc.camPos[3] = 1.0f;
        rpc.spherePos[0] = st.curSphere.x; rpc.spherePos[1] = st.curSphere.y;
        rpc.spherePos[2] = st.curSphere.z; rpc.spherePos[3] = st.curSphere.r;
        rpc.fabricType = (uint32_t)st.fabricType;
        rpc.wireframe = st.wireframe ? 1u : 0u;
        rpc.cullTorn = (!useSubdiv && scene.enableTear) ? 1u : 0u;
        vkCmdPushConstants(cmd, clothPL, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(rpc), &rpc);
        if (drawVertCount > 0) vkCmdDraw(cmd, drawVertCount, 1, 0, 0);

        // 2c. Render Dear ImGui HUD
        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);

        vkCmdEndRenderPass(cmd);
        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSemaphore renderDone = renderDonePerImg[imgIdx];
        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &imgAvail;
        si.pWaitDstStageMask = &waitStage;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &renderDone;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, inFlight));

        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &renderDone;
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain;
        pi.pImageIndices = &imgIdx;
        VkResult pres = vkQueuePresentKHR(queue, &pi);
        if (pres != VK_SUCCESS && pres != VK_ERROR_OUT_OF_DATE_KHR && pres != VK_SUBOPTIMAL_KHR) {
            VK_CHECK(pres);
        }
        if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR || st.fbResized) {
            st.fbResized = false;
            createSwapchain(st.vsync);
            syncRenderDoneSemaphores();
        }
        if (!benchmarkJson.empty()) {
            // Measure completed frame latency, excluding the optional thermal FPS cap.
            VK_CHECK(vkWaitForFences(device, 1, &inFlight, VK_TRUE, UINT64_MAX));
            double simMs = tinynedo_vulkan_wait_step(solver);
            if (simTimingPending) updateSimTiming(simMs);
            simTimingPending = false;
            if (frameCounter >= 12 && stepped) {
                benchmarkFrames.push_back(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - frameStart).count());
                benchmarkEnqueue.push_back(stepCallMs);
                benchmarkSim.push_back(simMs);
            }
        }

        // Frame timing
        auto now = std::chrono::steady_clock::now();
        double dtMs = std::chrono::duration<double, std::milli>(now - lastClock).count();
        lastClock = now;
        if (dtMs > 0.1 && dtMs < 500.0) {
            st.frameMsSmooth = st.frameMsSmooth * 0.90 + dtMs * 0.10;
            st.fpsSmooth = 1000.0 / std::max(st.frameMsSmooth, 0.1);
        }
        frameCounter++;
        if (maxFps > 0.0) {
            auto deadline = frameStart + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(1.0 / maxFps));
            std::this_thread::sleep_until(deadline);
        }
    }
    int exitStatus = 0;
    if (!benchmarkJson.empty()) {
        if (benchmarkFrames.empty()) {
            std::fprintf(stderr, "No completed simulation frames were benchmarked.\n");
            exitStatus = 1;
        } else {
            auto med = [](std::vector<double> values) {
                std::sort(values.begin(), values.end());
                return values[values.size() / 2];
            };
            double frameMs = med(benchmarkFrames), callMs = med(benchmarkEnqueue), gpuMs = med(benchmarkSim);
            int mode = st.backendMode == TINYNEDO_VK_MODE_AUTO ?
                tinynedo_vulkan_preferred_mode(solver) : st.backendMode;
            TinyNedoVulkanMemoryInfo memory{};
            tinynedo_vulkan_memory_info(solver, &memory);
            const char* datInit = std::getenv("TINYNEDO_VK_DAT_INIT");
            std::ofstream json(benchmarkJson);
            json << "{\n  \"scene\": \"" << kScenes[st.sceneIdx].id << "\", \"async\": " << (syncStep ? "false" : "true")
                 << ",\n  \"device\": \"" << tinynedo_vulkan_device_name(solver)
                 << "\", \"backend\": \"" << tinynedo_vulkan_mode_name(mode) << "\""
                 << ",\n  \"vertices\": " << scene.N << ", \"substeps\": " << st.substeps << ", \"iterations\": " << st.iterations
                 << ", \"max_fps\": " << maxFps << ", \"vsync\": " << (st.vsync ? "true" : "false")
                 << ",\n  \"mapped_storage_bytes\": " << memory.mapped_storage_bytes
                 << ", \"dat_init\": \"" << (datInit ? datInit : "separate")
                 << "\", \"update_vertices\": " << tinynedo_vulkan_update_vertices(solver)
                 << ", \"samples\": " << benchmarkFrames.size()
                 << ",\n  \"frame_wall_ms\": " << frameMs << ", \"step_call_ms\": " << callMs
                 << ", \"sim_gpu_ms\": " << gpuMs << "\n}\n";
            json.flush();
            if (!json.good()) {
                std::fprintf(stderr, "Cannot write benchmark JSON: %s\n", benchmarkJson.c_str());
                exitStatus = 1;
            }
            std::printf("RENDER %s %s frame=%.6fms step-call=%.6fms sim-gpu=%.6fms\n",
                kScenes[st.sceneIdx].id, syncStep ? "sync" : "async", frameMs, callMs, gpuMs);
        }
    }

    // ------------------------------------------------------------------------
    // 9. Clean Teardown
    // ------------------------------------------------------------------------
    vkDeviceWaitIdle(device);
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    vkDestroyDescriptorPool(device, imguiPool, nullptr);

    if (solver) tinynedo_vulkan_destroy(solver);
    destroyGpuBuf(device, meshIB);
    destroyGpuBuf(device, normAccumBuf);
    destroyGpuBuf(device, normalsBuf);
    destroyGpuBuf(device, vertMetaBuf);
    destroyGpuBuf(device, fineBindBuf);
    destroyGpuBuf(device, finePosBuf);
    destroyGpuBuf(device, fineIB);
    destroyGpuBuf(device, fineMetaBuf);
    destroyGpuBuf(device, fineNormAccumBuf);
    destroyGpuBuf(device, fineNormalsBuf);
    destroyGpuBuf(device, ribbonIB);
    destroyGpuBuf(device, ribbonMetaBuf);
    destroyGpuBuf(device, torusVB);
    destroyGpuBuf(device, floorVB); destroyGpuBuf(device, floorIB);
    destroyGpuBuf(device, sphereVB); destroyGpuBuf(device, sphereIB);
    destroyGpuBuf(device, boxVB); destroyGpuBuf(device, boxIB);
    destroyGpuBuf(device, cylVB); destroyGpuBuf(device, cylIB);
    destroyGpuBuf(device, solidCamUBO);

    vkDestroyPipeline(device, upPipe, nullptr);
    vkDestroyPipelineLayout(device, upPL, nullptr);
    vkDestroyDescriptorSetLayout(device, upDSL, nullptr);
    vkDestroyPipeline(device, normPipe, nullptr);
    vkDestroyPipeline(device, clothPipeFill, nullptr);
    vkDestroyPipeline(device, clothPipeWire, nullptr);
    vkDestroyPipeline(device, solidPipe, nullptr);
    vkDestroyPipelineLayout(device, normPL, nullptr);
    vkDestroyPipelineLayout(device, clothPL, nullptr);
    vkDestroyPipelineLayout(device, solidPL, nullptr);
    vkDestroyDescriptorSetLayout(device, normDSL, nullptr);
    vkDestroyDescriptorSetLayout(device, clothDSL, nullptr);
    vkDestroyDescriptorSetLayout(device, solidDSL, nullptr);
    vkDestroyDescriptorPool(device, descPool, nullptr);

    vkDestroyFence(device, inFlight, nullptr);
    vkDestroySemaphore(device, imgAvail, nullptr);
    for (auto s : renderDonePerImg) vkDestroySemaphore(device, s, nullptr);
    vkDestroyCommandPool(device, cmdPool, nullptr);
    destroySwapchainResources();
    if (renderPass) vkDestroyRenderPass(device, renderPass, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);
    glfwDestroyWindow(window);
    glfwTerminate();
    return exitStatus;
}

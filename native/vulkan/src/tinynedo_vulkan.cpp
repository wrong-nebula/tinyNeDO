#include "tinynedo_vulkan.h"
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define VK_CHECK(x) do { \
    VkResult _r = (x); \
    if (_r != VK_SUCCESS) { \
        std::fprintf(stderr, "Vulkan error %d at %s:%d\n", int(_r), __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

struct SimParamsUBO {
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

struct CapsuleUBO {
    uint32_t count, _p0, _p1, _p2;
    TinyNedoVulkanCapsule caps[32];
};

struct DatParamsUBO {
    uint32_t num_verts, num_faces;
    float dt, gamma;
    float safe_radius, sphere_r, floor_y;
    uint32_t num_capsules;
    float sphere_pos[4];
    float box_pos[4];
    float box_half[4];
    float box_rot0[4];
    float box_rot1[4];
    float box_rot2[4];
};

struct NedoPC {
    uint32_t num_verts;
    uint32_t num_reduce_parts;
    uint32_t num_clusters;
    uint32_t centralized;
};

struct SuperPC {
    uint32_t num_clusters;
    uint32_t num_supers;
    uint32_t op;
    uint32_t _pad0;
};

struct RigidParamsUBO {
    uint32_t num_verts, num_bodies;
    float dt, gravity;
    float contact_r, sdf_k, friction, floor_y;
    float restitution, lin_damp, ang_damp, impulse_gain;
};

struct VoxelSdfParamsUBO {
    float bmin[4];
    float inv_size[4];
    float contact[4];
};

struct TearParamsUBO {
    uint32_t num_faces, num_hinges, enable_tear, enable_plastic;
    float yield_thresh, yield_rate, tear_thresh, min_dm_scale;
};

struct RodParamsUBO {
    uint32_t num_segs, num_bends, _p0, _p1;
    float wind_drag[4];
};

struct RodPC {
    uint32_t op, num_strands, nodes_per_strand, _p0;
    float cam_pos_width[4];
};

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct ComputePipe {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
};

struct BufferTransfer {
    enum Kind { Upload, Clear, Copy } kind;
    VkBuffer dst;
    VkBuffer src;
    VkDeviceSize size;
    VkDeviceSize srcOffset = 0;
    VkDeviceSize dstOffset = 0;
};

struct TinyNedoVulkanSolver {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qFamily = 0;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool submissionPending = false;
    bool stepTimingPending = false;
    double lastStepMs = 0.0;
    float timestampPeriodNs = 1.0f;
    std::string deviceName;
    std::string driverInfo; // driver name + version string; empty for a caller-owned device
    bool hasCoopMat = false;
    bool hasCoopMat2 = false;
    uint32_t coopSubgroupSize = 0;
    int preferredMode = TINYNEDO_VK_MODE_SCALAR_F16;
    bool hasSuper = false;
    bool ownsDevice = true;
    bool fusedDatInit = false;
    uint32_t updateVerts = 32;

    uint32_t N = 0, F = 0, H = 0, E = 0, T = 0, C = 0, S = 0, reduceParts = 0;
    uint32_t numRigidBodies = 0, voxelSdfRes = 0;
    float voxelBmin[3] = {0, 0, 0}, voxelBmax[3] = {1, 1, 1};
    uint32_t numRodSegs = 0, numRodBends = 0, numStrands = 0, nodesPerStrand = 0;
    // Self-contact broadphase (broadphase_contact.comp): the hash table's bucket count, the pair
    // buffers' capacities (EE 0 until ensureEE makes its structures), the largest capacity the
    // device can bind, the words of block_sums each scan uses, and the H limits (f32).
    uint32_t hashTableSize = 1024u, maxVtPairs = 0u, maxEePairs = 0u, maxPairsLimit = 0u, blockSumStride = 0u;
    float vtHLimit = 0.0f, eeHLimit = 0.0f;
    bool eeReady = false;
    float restExclR2 = 0.0025f;
    CapsuleUBO capData{};

    // Buffers
    VkBuf bSimParams, bCapSet, bDatParams;
    VkBuf bWeights;
    VkBuf bPosCurr, bVelCurr, bRestPos, bInertial, bCandidate, bPredDisp, bPinTargets;
    VkBuf bFaces, bFaceDm, bFaceArea, bHinges, bHingeW, bEdges;
    VkBuf bTets, bTetDmInv, bTetMat;
    VkBuf bCsrRow, bCsrNbr, bClusterId, bClusterInv, bCoarseRow, bCoarseNbr;
    VkBuf bSuperId, bSuperInv, bSuperRow, bSuperNbr, bSuperAcc, bSuperH, bSuperOut;
    VkBuf bVtTable, bVtCells, bVtElems, bVtRank, bVtQ;
    VkBuf bEeTable, bEeCells, bEeElems, bEeRank, bEeQ;
    VkBuf bBlockSums, bBpPlaceholder, bVtPairs, bEePairs, bPairCounts, bIndirect, bFracU32;
    VkBuf bGradAcc; // fixed-point scatter accumulator, 8 u32 per vertex (grad_resolve.comp)
    VkBuf bGrad, bRawGrad, bLastGrad, bLastUpd, bLogScale, bUpdOut;
    VkBuf bReduceStats, bPoolAcc, bCoarseAcc, bCoarseH, bCoarseOut;
    VkBuf bH0, bV, bDir;

    // Optional full-parity buffers & 3D Voxel SDF image
    VkBuf bRigidParams, bRigidBodies, bRigidAcc;
    VkBuf bVoxelParams;
    VkImage voxelImage = VK_NULL_HANDLE;
    VkDeviceMemory voxelMem = VK_NULL_HANDLE;
    VkImageView voxelView = VK_NULL_HANDLE;
    VkSampler voxelSampler = VK_NULL_HANDLE;
    VkBuf bTearParams;
    VkBuf bRodParams, bRodSegs, bRodSegMeta, bRodBends, bRodBendMeta, bRibbonPos, bRibbonNorm;

    // Pipelines
    ComputePipe pPrepare, pVertexGrad, pClothGrad, pTetGrad, pBroadphase, pGradResolve, pDatTrunc, pDatOps, pFinishStep;
    ComputePipe pRigid, pVoxelSdf, pTear, pRod;
    ComputePipe pReduce, pEncode, pEncodeCoopMat, pEncodeCoopMat2, pRestrict, pCoarse1, pSuper, pCoarse2;
    ComputePipe pUpdateRepo, pUpdateScalar, pUpdateCoopMat, pUpdateCoopMat2, pFinish;
    ComputePipe pGlobalStats, pControl;

    // Reusable command buffers
    VkCommandBuffer cmdFwd[TINYNEDO_VK_MODE_COUNT] = {};
    VkCommandBuffer cmdStep[TINYNEDO_VK_MODE_COUNT] = {};
    VkCommandBuffer cmdGradOnly = VK_NULL_HANDLE;
    VkCommandBuffer cmdRibbons = VK_NULL_HANDLE;
    uint32_t cachedSubsteps[TINYNEDO_VK_MODE_COUNT] = {};
    uint32_t cachedIters[TINYNEDO_VK_MODE_COUNT] = {};
    uint32_t cachedFlags[TINYNEDO_VK_MODE_COUNT] = {};
    bool mappedStorage = false;
    VkDeviceSize storageBytes = 0, mappedStorageBytes = 0;
    VkBuf uploadBuffer, readbackBuffer;
    VkCommandBuffer cmdTransfer = VK_NULL_HANDLE;
    std::vector<uint8_t> uploadBytes;
    std::vector<BufferTransfer> transfers;
    std::vector<float> positionReadback;
};

static int resolveMode(const TinyNedoVulkanSolver* s, int mode) {
    if (mode == TINYNEDO_VK_MODE_AUTO) return s->preferredMode;
    mode = std::clamp(mode, 0, int(TINYNEDO_VK_MODE_COUNT) - 1);
    if (mode == TINYNEDO_VK_MODE_COOPMAT2 && !s->hasCoopMat2)
        return s->hasCoopMat ? TINYNEDO_VK_MODE_COOPMAT : TINYNEDO_VK_MODE_SCALAR_F16;
    if (mode == TINYNEDO_VK_MODE_COOPMAT && !s->hasCoopMat)
        return TINYNEDO_VK_MODE_SCALAR_F16;
    return mode;
}

static uint32_t findMemType(VkPhysicalDevice phys, uint32_t typeBits, VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) return i;
    }
    std::fprintf(stderr, "No matching Vulkan memory type for flags 0x%x\n", req);
    std::abort();
}

static VkBuf allocateBuf(TinyNedoVulkanSolver* s, VkDeviceSize logicalSize, VkBufferUsageFlags usage,
                        VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred, bool map) {
    VkDeviceSize allocSize = std::max<VkDeviceSize>(logicalSize, 16);
    allocSize = (allocSize + 15u) & ~VkDeviceSize(15u);
    VkBuf b{};
    b.size = allocSize;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = allocSize;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(s->dev, &bci, nullptr, &b.buf));

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(s->dev, b.buf, &mr);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(s->phys, &mp);
    uint32_t memIdx = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        auto flags = mp.memoryTypes[i].propertyFlags;
        if ((mr.memoryTypeBits & (1u << i)) && (flags & required) == required &&
            (flags & preferred) == preferred) {
            memIdx = i;
            break;
        }
    }
    if (memIdx == UINT32_MAX) {
        memIdx = findMemType(s->phys, mr.memoryTypeBits, required);
    }

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = memIdx;
    VK_CHECK(vkAllocateMemory(s->dev, &mai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(s->dev, b.buf, b.mem, 0));
    if (map) VK_CHECK(vkMapMemory(s->dev, b.mem, 0, allocSize, 0, &b.mapped));
    return b;
}

static void destroyBuf(VkDevice dev, VkBuf& b) {
    if (b.mapped) vkUnmapMemory(dev, b.mem);
    if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
    b = {};
}

static void waitPending(TinyNedoVulkanSolver* s) {
    if (!s->submissionPending) return;
    VK_CHECK(vkWaitForFences(s->dev, 1, &s->fence, VK_TRUE, UINT64_MAX));
    if (s->stepTimingPending) {
        uint64_t ts[2]{};
        VK_CHECK(vkGetQueryPoolResults(s->dev, s->queryPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT));
        s->lastStepMs = double(ts[1] - ts[0]) * double(s->timestampPeriodNs) * 1.0e-6;
        s->stepTimingPending = false;
    }
    s->submissionPending = false;
}

static void writeBuf(TinyNedoVulkanSolver* s, const VkBuf& b, const void* data, VkDeviceSize size,
                     VkDeviceSize dstOffset = 0) {
    waitPending(s);
    if (size == 0) return;
    if (dstOffset > b.size || size > b.size - dstOffset || (size | dstOffset) % 4u != 0u) {
        std::fprintf(stderr, "Invalid Vulkan buffer upload size: %llu (capacity %llu); transfers require 4-byte alignment.\n",
            static_cast<unsigned long long>(size), static_cast<unsigned long long>(b.size));
        std::abort();
    }
    if (b.mapped) {
        std::memcpy(static_cast<uint8_t*>(b.mapped) + dstOffset, data, size);
    } else {
        VkDeviceSize offset = s->uploadBytes.size();
        s->uploadBytes.resize(size_t(offset + size));
        std::memcpy(s->uploadBytes.data() + offset, data, size);
        s->transfers.push_back({BufferTransfer::Upload, b.buf, VK_NULL_HANDLE, size, offset, dstOffset});
    }
}

static void clearBuf(TinyNedoVulkanSolver* s, const VkBuf& b, VkDeviceSize size = VK_WHOLE_SIZE) {
    waitPending(s);
    if (size == VK_WHOLE_SIZE) size = b.size;
    if (size == 0) return;
    if (size > b.size || size % 4u != 0u) {
        std::fprintf(stderr, "Invalid Vulkan buffer clear size: %llu; check capacity and 4-byte alignment.\n",
            static_cast<unsigned long long>(size));
        std::abort();
    }
    if (b.mapped) std::memset(b.mapped, 0, size_t(size));
    else s->transfers.push_back({BufferTransfer::Clear, b.buf, VK_NULL_HANDLE, size});
}

static void copyBuf(TinyNedoVulkanSolver* s, const VkBuf& dst, const VkBuf& src, VkDeviceSize size,
                    VkDeviceSize srcOffset = 0) {
    if (size > dst.size || srcOffset > src.size || size > src.size - srcOffset || (size | srcOffset) % 4u != 0u) {
        std::fprintf(stderr, "Invalid Vulkan buffer copy size: %llu; check capacities and 4-byte alignment.\n",
            static_cast<unsigned long long>(size));
        std::abort();
    }
    s->transfers.push_back({BufferTransfer::Copy, dst.buf, src.buf, size, srcOffset});
}

static VkBuf createBuf(TinyNedoVulkanSolver* s, VkDeviceSize size, VkBufferUsageFlags usage, const void* data = nullptr) {
    const bool storage = (usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) != 0;
    const bool map = !storage || s->mappedStorage;
    VkMemoryPropertyFlags required = storage ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0;
    if (map) required |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkBuf b = allocateBuf(s, size, usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         required, map ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0, map);
    if (storage) {
        s->storageBytes += b.size;
        if (map) s->mappedStorageBytes += b.size;
    }
    clearBuf(s, b);
    if (data) writeBuf(s, b, data, size);
    return b;
}

static void destroyStorageBuf(TinyNedoVulkanSolver* s, VkBuf& b) {
    s->storageBytes -= b.size;
    if (b.mapped) s->mappedStorageBytes -= b.size;
    destroyBuf(s->dev, b);
}

static void submitCommands(TinyNedoVulkanSolver* s, VkCommandBuffer compute = VK_NULL_HANDLE,
                           bool wait = true, bool stepTiming = false) {
    waitPending(s);
    VkCommandBuffer commands[2];
    uint32_t count = 0;
    if (!s->transfers.empty()) {
        if (s->uploadBuffer.size < s->uploadBytes.size()) {
            destroyBuf(s->dev, s->uploadBuffer);
            s->uploadBuffer = allocateBuf(s, s->uploadBytes.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true);
        }
        if (!s->uploadBytes.empty())
            std::memcpy(s->uploadBuffer.mapped, s->uploadBytes.data(), s->uploadBytes.size());
        VK_CHECK(vkResetCommandBuffer(s->cmdTransfer, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(s->cmdTransfer, &bi));
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        before.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(s->cmdTransfer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &before, 0, nullptr, 0, nullptr);
        VkMemoryBarrier between{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        between.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        between.dstAccessMask = between.srcAccessMask;
        for (const auto& t : s->transfers) {
            if (t.kind == BufferTransfer::Clear) vkCmdFillBuffer(s->cmdTransfer, t.dst, 0, t.size, 0);
            else {
                VkBufferCopy region{t.srcOffset, t.dstOffset, t.size};
                VkBuffer src = t.kind == BufferTransfer::Upload ? s->uploadBuffer.buf : t.src;
                vkCmdCopyBuffer(s->cmdTransfer, src, t.dst, 1, &region);
            }
            // Initialization/reset batches can clear, upload, and copy the same buffer.
            vkCmdPipelineBarrier(s->cmdTransfer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &between, 0, nullptr, 0, nullptr);
        }
        VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        after.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(s->cmdTransfer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &after, 0, nullptr, 0, nullptr);
        VK_CHECK(vkEndCommandBuffer(s->cmdTransfer));
        commands[count++] = s->cmdTransfer;
    }
    if (compute) commands[count++] = compute;
    if (count == 0) return;
    VK_CHECK(vkResetFences(s->dev, 1, &s->fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = count;
    si.pCommandBuffers = commands;
    VK_CHECK(vkQueueSubmit(s->queue, 1, &si, s->fence));
    s->submissionPending = true;
    s->stepTimingPending = stepTiming;
    s->transfers.clear();
    s->uploadBytes.clear();
    if (wait) waitPending(s);
}

static void readBuf(TinyNedoVulkanSolver* s, const VkBuf& src, void* data, VkDeviceSize size,
                    VkDeviceSize srcOffset = 0) {
    waitPending(s);
    if (size == 0) return;
    if (s->readbackBuffer.size < size) {
        destroyBuf(s->dev, s->readbackBuffer);
        s->readbackBuffer = allocateBuf(s, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
    }
    copyBuf(s, s->readbackBuffer, src, size, srcOffset);
    submitCommands(s);
    std::memcpy(data, s->readbackBuffer.mapped, size);
}

static std::vector<uint32_t> loadSpv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "Failed to open SPIR-V: %s\n", path.c_str());
        std::abort();
    }
    size_t sz = size_t(f.tellg());
    f.seekg(0);
    std::vector<uint32_t> data(sz / 4);
    f.read(reinterpret_cast<char*>(data.data()), sz);
    return data;
}

struct BindingSpec {
    uint32_t binding;
    VkDescriptorType type;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkImageView imgView = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
};

static ComputePipe createComputePipe(
    TinyNedoVulkanSolver* s,
    const std::string& spvPath,
    const std::vector<BindingSpec>& bindings,
    uint32_t pushConstSize,
    uint32_t reqSubgroupSize = 0,
    const VkSpecializationInfo* specialization = nullptr
) {
    ComputePipe cp{};
    std::vector<VkDescriptorSetLayoutBinding> dslb;
    for (auto& b : bindings) {
        VkDescriptorSetLayoutBinding lb{};
        lb.binding = b.binding;
        lb.descriptorType = b.type;
        lb.descriptorCount = 1;
        lb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        dslb.push_back(lb);
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = uint32_t(dslb.size());
    dslci.pBindings = dslb.data();
    VK_CHECK(vkCreateDescriptorSetLayout(s->dev, &dslci, nullptr, &cp.dsl));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushConstSize};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &cp.dsl;
    if (pushConstSize > 0) {
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
    }
    VK_CHECK(vkCreatePipelineLayout(s->dev, &plci, nullptr, &cp.pl));

    auto spv = loadSpv(spvPath);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * 4;
    smci.pCode = spv.data();
    VkShaderModule sm;
    VK_CHECK(vkCreateShaderModule(s->dev, &smci, nullptr, &sm));

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rss.requiredSubgroupSize = reqSubgroupSize;

    VkPipelineShaderStageCreateInfo ssci{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ssci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ssci.module = sm;
    ssci.pName = "main";
    ssci.pSpecializationInfo = specialization;
    if (reqSubgroupSize > 0) {
        ssci.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        ssci.pNext = &rss;
    }

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = ssci;
    cpci.layout = cp.pl;
    VK_CHECK(vkCreateComputePipelines(s->dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &cp.pipe));
    vkDestroyShaderModule(s->dev, sm, nullptr);

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = s->descPool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &cp.dsl;
    VK_CHECK(vkAllocateDescriptorSets(s->dev, &dsai, &cp.ds));

    std::vector<VkDescriptorBufferInfo> dbis(bindings.size());
    std::vector<VkDescriptorImageInfo> diis(bindings.size());
    std::vector<VkWriteDescriptorSet> writes(bindings.size());
    for (size_t i = 0; i < bindings.size(); ++i) {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = cp.ds;
        writes[i].dstBinding = bindings[i].binding;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = bindings[i].type;
        if (bindings[i].type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
            diis[i] = {bindings[i].sampler, bindings[i].imgView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            writes[i].pImageInfo = &diis[i];
        } else {
            dbis[i] = {bindings[i].buf, 0, bindings[i].size};
            writes[i].pBufferInfo = &dbis[i];
        }
    }
    vkUpdateDescriptorSets(s->dev, uint32_t(writes.size()), writes.data(), 0, nullptr);
    return cp;
}

static void destroyPipe(VkDevice dev, ComputePipe& cp) {
    if (cp.pipe) vkDestroyPipeline(dev, cp.pipe, nullptr);
    if (cp.pl) vkDestroyPipelineLayout(dev, cp.pl, nullptr);
    if (cp.dsl) vkDestroyDescriptorSetLayout(dev, cp.dsl, nullptr);
    cp = {};
}

static inline void cmdBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

static inline void cmdIndirectBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

static inline void cmdDispatch(VkCommandBuffer cmd, const ComputePipe& cp, uint32_t groups, const void* pc = nullptr, uint32_t pcSize = 0) {
    if (groups == 0) return;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pl, 0, 1, &cp.ds, 0, nullptr);
    if (pc && pcSize > 0) {
        vkCmdPushConstants(cmd, cp.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize, pc);
    }
    vkCmdDispatch(cmd, groups, 1, 1);
}

static inline void cmdDispatchIndirect(VkCommandBuffer cmd, const ComputePipe& cp, VkBuffer indBuf, VkDeviceSize offset, const void* pc = nullptr, uint32_t pcSize = 0) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pl, 0, 1, &cp.ds, 0, nullptr);
    if (pc && pcSize > 0) {
        vkCmdPushConstants(cmd, cp.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize, pc);
    }
    vkCmdDispatchIndirect(cmd, indBuf, offset);
}

// ---- Self-contact broadphase (broadphase_contact.comp, which explains the method) ----
struct BroadPC { uint32_t op, a, n, bs; };
enum : uint32_t {
    BP_CLEAR = 0, BP_EXTENT = 1, BP_COUNT = 2, BP_SCAN = 3, BP_SCAN_ADD = 4, BP_SCATTER = 5,
    BP_QUERY_VT = 6, BP_QUERY_EE = 7, BP_CHECK = 8, BP_REBUILD_VT = 9, BP_REBUILD_EE = 10,
    BP_INDIRECT = 11, BP_VT_GRAD = 12, BP_EE_GRAD = 13,
};
static constexpr uint32_t BP_STATE_WORDS = 16, BP_S_H = 0, BP_S_HLIM = 2, BP_S_MAX_TOTAL = 4,
    BP_S_OVERFLOWS = 5, BP_S_BROADPHASES = 6, BP_S_MAX_H = 7, BP_S_OVER_LIMIT = 8;
static constexpr uint32_t BP_SCAN_BLOCK = 1024, BP_MIN_PAIRS = 65536, BP_PAIRS_PER_ELEMENT = 16;
static constexpr double BP_H_LIMIT_FACTOR = 4.0, BP_GROW_THRESHOLD = 0.75;
// Byte offsets in bIndirect: the pair passes (BP_INDIRECT), then the rebuild's scan, scan add and
// rebuild for VT and for EE (BP_CHECK).
static constexpr VkDeviceSize BP_ARGS_VT = 0, BP_ARGS_EE = 16, BP_ARGS_REBUILD_VT = 32, BP_ARGS_REBUILD_EE = 80;

static uint32_t groups64(uint32_t n) { return (n + 63u) / 64u; }

// Records one broadphase: VT (if there are faces) and EE (if enabled) side by side, then the
// check, the deterministic rebuild after an overflow (indirect: nothing runs otherwise), and the
// pair passes' dispatch arguments.
static void recordBroadphase(TinyNedoVulkanSolver* s, VkCommandBuffer cmd, bool doEE) {
    const ComputePipe& bp = s->pBroadphase;
    const uint32_t T = s->hashTableSize;
    const bool doVT = s->F > 0;
    auto both = [&](uint32_t op, uint32_t gVT, uint32_t gEE) {
        BroadPC vt{op, 0u, 0u, 0u}, ee{op, 1u, 0u, 0u};
        if (doVT) cmdDispatch(cmd, bp, gVT, &vt, sizeof(vt));
        if (doEE) cmdDispatch(cmd, bp, gEE, &ee, sizeof(ee));
        cmdBarrier(cmd);
    };
    auto scan = [&](uint32_t op, uint32_t which, uint32_t n) {
        BroadPC pc{op, which, n, (which & 1u) * s->blockSumStride};
        cmdDispatch(cmd, bp, (n + BP_SCAN_BLOCK - 1u) / BP_SCAN_BLOCK, &pc, sizeof(pc));
    };
    // The VT clear zeroes both pair counts, so it runs even without faces.
    BroadPC clr{BP_CLEAR, 0u, 0u, 0u};
    cmdDispatch(cmd, bp, groups64(T), &clr, sizeof(clr));
    if (doEE) { BroadPC c{BP_CLEAR, 1u, 0u, 0u}; cmdDispatch(cmd, bp, groups64(T), &c, sizeof(c)); }
    cmdBarrier(cmd);
    both(BP_EXTENT, groups64(s->F), groups64(s->E));
    both(BP_COUNT, groups64(s->F), groups64(s->E));
    if (doVT) scan(BP_SCAN, 0u, T);
    if (doEE) scan(BP_SCAN, 1u, T);
    cmdBarrier(cmd);
    if (doVT) scan(BP_SCAN_ADD, 0u, T);
    if (doEE) scan(BP_SCAN_ADD, 1u, T);
    cmdBarrier(cmd);
    both(BP_SCATTER, groups64(s->F), groups64(s->E));
    {
        BroadPC qv{BP_QUERY_VT, 0u, 0u, 0u}, qe{BP_QUERY_EE, 1u, 0u, 0u};
        if (doVT) cmdDispatch(cmd, bp, groups64(s->N), &qv, sizeof(qv));
        if (doEE) cmdDispatch(cmd, bp, groups64(s->E), &qe, sizeof(qe));
        cmdBarrier(cmd);
    }
    BroadPC chk{BP_CHECK, 0u, 0u, 0u};
    cmdDispatch(cmd, bp, 1u, &chk, sizeof(chk));
    cmdIndirectBarrier(cmd);
    // Rebuild (zero workgroups unless that pair buffer overflowed).
    BroadPC vs{BP_SCAN, 2u, s->N, 0u}, va{BP_SCAN_ADD, 2u, s->N, 0u}, vr{BP_REBUILD_VT, 0u, 0u, 0u};
    BroadPC es{BP_SCAN, 3u, s->E, s->blockSumStride}, ea{BP_SCAN_ADD, 3u, s->E, s->blockSumStride}, er{BP_REBUILD_EE, 1u, 0u, 0u};
    if (doVT) cmdDispatchIndirect(cmd, bp, s->bIndirect.buf, BP_ARGS_REBUILD_VT, &vs, sizeof(vs));
    if (doEE) cmdDispatchIndirect(cmd, bp, s->bIndirect.buf, BP_ARGS_REBUILD_EE, &es, sizeof(es));
    cmdBarrier(cmd);
    if (doVT) cmdDispatchIndirect(cmd, bp, s->bIndirect.buf, BP_ARGS_REBUILD_VT + 16, &va, sizeof(va));
    if (doEE) cmdDispatchIndirect(cmd, bp, s->bIndirect.buf, BP_ARGS_REBUILD_EE + 16, &ea, sizeof(ea));
    cmdBarrier(cmd);
    if (doVT) cmdDispatchIndirect(cmd, bp, s->bIndirect.buf, BP_ARGS_REBUILD_VT + 32, &vr, sizeof(vr));
    if (doEE) cmdDispatchIndirect(cmd, bp, s->bIndirect.buf, BP_ARGS_REBUILD_EE + 32, &er, sizeof(er));
    cmdBarrier(cmd);
    BroadPC ind{BP_INDIRECT, 0u, 0u, 0u};
    cmdDispatch(cmd, bp, 1u, &ind, sizeof(ind));
    cmdIndirectBarrier(cmd);
}

// The VT and EE contact gradients over the pairs (indirect), into the fixed-point accumulator.
static void recordContactGrad(TinyNedoVulkanSolver* s, VkCommandBuffer cmd, bool doEE) {
    BroadPC vt{BP_VT_GRAD, 0u, 0u, 0u}, ee{BP_EE_GRAD, 1u, 0u, 0u};
    cmdDispatchIndirect(cmd, s->pBroadphase, s->bIndirect.buf, BP_ARGS_VT, &vt, sizeof(vt));
    if (doEE) cmdDispatchIndirect(cmd, s->pBroadphase, s->bIndirect.buf, BP_ARGS_EE, &ee, sizeof(ee));
}

// Adds the scatter sum to each vertex's own gradient term (after every scatter of the iteration).
static void recordGradResolve(TinyNedoVulkanSolver* s, VkCommandBuffer cmd) {
    cmdDispatch(cmd, s->pGradResolve, groups64(s->N), &s->N, sizeof(uint32_t));
}

static void recordEncode(TinyNedoVulkanSolver* s, VkCommandBuffer cmd, int mode, const NedoPC& pc) {
    if (pc.centralized) {
        cmdDispatch(cmd, s->pGlobalStats, 1, &pc, sizeof(pc));
        cmdBarrier(cmd);
    }
    uint32_t matrixGroups = (s->N + 31u) / 32u;
    if (mode == TINYNEDO_VK_MODE_COOPMAT2 && s->hasCoopMat2)
        cmdDispatch(cmd, s->pEncodeCoopMat2, matrixGroups, &pc, sizeof(pc));
    else if (mode == TINYNEDO_VK_MODE_COOPMAT && s->hasCoopMat)
        cmdDispatch(cmd, s->pEncodeCoopMat, matrixGroups, &pc, sizeof(pc));
    else
        cmdDispatch(cmd, s->pEncode, (s->N + 63u) / 64u, &pc, sizeof(pc));
}

static void recordUpdate(TinyNedoVulkanSolver* s, VkCommandBuffer cmd, int mode, const NedoPC& pc) {
    uint32_t matrixGroups = (s->N + s->updateVerts - 1u) / s->updateVerts;
    if (mode == TINYNEDO_VK_MODE_COOPMAT2 && s->hasCoopMat2)
        cmdDispatch(cmd, s->pUpdateCoopMat2, matrixGroups, &pc, sizeof(pc));
    else if (mode == TINYNEDO_VK_MODE_COOPMAT && s->hasCoopMat)
        cmdDispatch(cmd, s->pUpdateCoopMat, matrixGroups, &pc, sizeof(pc));
    else
        cmdDispatch(cmd, mode == TINYNEDO_VK_MODE_REPO_GLSL450 ? s->pUpdateRepo : s->pUpdateScalar,
            (s->N + 63u) / 64u, &pc, sizeof(pc));
}

static NedoPC nedoParams(const TinyNedoVulkanSolver* s) {
    // Avoid two extra dispatches on meshes too small to amortize them.
    return {s->N, s->reduceParts, s->C, s->N >= 1024u ? 1u : 0u};
}

static void recordFinish(TinyNedoVulkanSolver* s, VkCommandBuffer cmd, const NedoPC& pc) {
    if (pc.centralized) {
        cmdDispatch(cmd, s->pControl, 1, &pc, sizeof(pc));
        cmdBarrier(cmd);
    }
    cmdDispatch(cmd, s->pFinish, (s->N + 63u) / 64u, &pc, sizeof(pc));
    cmdBarrier(cmd);
}

static void recordNedoForward(TinyNedoVulkanSolver* s, VkCommandBuffer cmd, int mode) {
    NedoPC pc = nedoParams(s);
    uint32_t gV = (s->N + 63u) / 64u;

    // 1. Reduce
    cmdDispatch(cmd, s->pReduce, gV, &pc, sizeof(pc));
    cmdBarrier(cmd);

    // 2. Encode
    recordEncode(s, cmd, mode, pc);
    cmdBarrier(cmd);

    // 3. Restrict -> Coarse1 (+ parallel super clear) -> [Optional v3 Level-3 Super-Coarse] -> Coarse2 -> Prolong
    uint32_t gVW = (s->N + 15u) / 16u;
    cmdDispatch(cmd, s->pRestrict, gVW, &pc, sizeof(pc));
    cmdBarrier(cmd);
    cmdDispatch(cmd, s->pCoarse1, s->C, &pc, sizeof(pc));
    if (s->hasSuper) {
        SuperPC sp0{s->C, s->S, 0u, 0u};
        cmdDispatch(cmd, s->pSuper, s->S, &sp0, sizeof(sp0));
    }
    cmdBarrier(cmd);

    if (s->hasSuper) {
        SuperPC sp1{s->C, s->S, 1u, 0u};
        SuperPC sp2{s->C, s->S, 2u, 0u};
        SuperPC sp3{s->C, s->S, 3u, 0u};
        SuperPC sp4{s->C, s->S, 4u, 0u};
        cmdDispatch(cmd, s->pSuper, s->C, &sp1, sizeof(sp1)); cmdBarrier(cmd);
        cmdDispatch(cmd, s->pSuper, s->S, &sp2, sizeof(sp2)); cmdBarrier(cmd);
        cmdDispatch(cmd, s->pSuper, s->S, &sp3, sizeof(sp3)); cmdBarrier(cmd);
        cmdDispatch(cmd, s->pSuper, s->C, &sp4, sizeof(sp4)); cmdBarrier(cmd);
    }

    cmdDispatch(cmd, s->pCoarse2, s->C, &pc, sizeof(pc));
    cmdBarrier(cmd);
    // Note: prolong (h0_buf + coarse_out[cluster_id]) is fused directly into Stage-3 update!

    // 4. Stage-3 Update
    recordUpdate(s, cmd, mode, pc);
    cmdBarrier(cmd);

    // 5. Finish
    recordFinish(s, cmd, pc);
}

static void recordFwdCmd(TinyNedoVulkanSolver* s, int mode) {
    VkCommandBuffer cmd = s->cmdFwd[mode];
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    vkCmdResetQueryPool(cmd, s->queryPool, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s->queryPool, 0);
    recordNedoForward(s, cmd, mode);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->queryPool, 1);
    VK_CHECK(vkEndCommandBuffer(cmd));
}

static void recordGradOnlyCmd(TinyNedoVulkanSolver* s) {
    VkCommandBuffer cmd = s->cmdGradOnly;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    uint32_t gV  = (s->N + 63u) / 64u;
    uint32_t gFH = (std::max(s->F, s->H) + 63u) / 64u;
    uint32_t gT  = (s->T + 63u) / 64u;
    cmdDispatch(cmd, s->pVertexGrad, gV);
    cmdBarrier(cmd);
    if (gFH > 0) {
        cmdDispatch(cmd, s->pClothGrad, gFH);
        cmdBarrier(cmd);
    }
    if (gT > 0) {
        cmdDispatch(cmd, s->pTetGrad, gT, &s->T, sizeof(uint32_t));
        cmdBarrier(cmd);
    }
    recordGradResolve(s, cmd);
    cmdBarrier(cmd);
    VK_CHECK(vkEndCommandBuffer(cmd));
}

static void recordStepCmd(TinyNedoVulkanSolver* s, int mode, uint32_t substeps, uint32_t iters, uint32_t flags) {
    VkCommandBuffer cmd = s->cmdStep[mode];
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    vkCmdResetQueryPool(cmd, s->queryPool, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s->queryPool, 0);

    uint32_t gV  = (s->N + 63u) / 64u;
    uint32_t gF  = (s->F + 63u) / 64u;
    uint32_t gH  = (s->H + 63u) / 64u;
    uint32_t gFH = (std::max(s->F, s->H) + 63u) / 64u;
    uint32_t gT  = (s->T + 63u) / 64u;
    uint32_t gRod = (std::max(s->numRodSegs, s->numRodBends) + 63u) / 64u;

    uint32_t opPred = 0u, opAccept = 1u;
    uint32_t dtInit = 0u, dtVtPred = 1u, dtEePred = 2u, dtVtUpd = 3u, dtEeUpd = 4u;
    uint32_t rClear[4] = {0u, 0, 0, 0}, rCouple[4] = {1u, 0, 0, 0}, rProj[4] = {2u, 0, 0, 0}, rInt[4] = {3u, 0, 0, 0};
    uint32_t vGrad[4] = {0u, 0, 0, 0}, vProj[4] = {1u, 0, 0, 0};
    uint32_t tFace[4] = {0u, 0, 0, 0}, tHinge[4] = {1u, 0, 0, 0};
    RodPC rodGradPC{0u, s->numStrands, s->nodesPerStrand, 0u, {0, 0, 0, 0}};

    bool doEE    = ((flags & 1u) != 0u) && s->E > 0;
    bool doRigid = ((flags & 2u) != 0u) && s->numRigidBodies > 0;
    bool doVoxel = ((flags & 4u) != 0u) && s->voxelSdfRes > 0;
    bool doTear  = ((flags & 8u) != 0u) && s->F > 0;
    bool doRods  = ((flags & 16u) != 0u) && gRod > 0;

    for (uint32_t sub = 0; sub < substeps; ++sub) {
        // 1. Ballistic predictor (NO history reset per substep — matches WebGPU!)
        cmdDispatch(cmd, s->pPrepare, gV);
        cmdBarrier(cmd);

        // 2. Self-contact broadphase (VT, and EE when enabled) at the start of the substep
        if (s->F > 0) recordBroadphase(s, cmd, doEE);

        // 3. Planar-DAT truncation for ballistic prediction
        if (!s->fusedDatInit) {
            cmdDispatch(cmd, s->pDatTrunc, gV, &dtInit, sizeof(dtInit)); cmdBarrier(cmd);
        }
        if (s->F > 0) {
            cmdDispatchIndirect(cmd, s->pDatTrunc, s->bIndirect.buf, 0, &dtVtPred, sizeof(dtVtPred));
            if (doEE) {
                cmdDispatchIndirect(cmd, s->pDatTrunc, s->bIndirect.buf, 16, &dtEePred, sizeof(dtEePred));
            }
            cmdBarrier(cmd);
        }

        // Apply truncated predicted displacement
        cmdDispatch(cmd, s->pDatOps, gV, &opPred, sizeof(opPred));
        cmdBarrier(cmd);
        if (doRigid) { cmdDispatch(cmd, s->pRigid, gV, rProj, sizeof(rProj)); cmdBarrier(cmd); }
        if (doVoxel) { cmdDispatch(cmd, s->pVoxelSdf, gV, vProj, sizeof(vProj)); cmdBarrier(cmd); }

        // 4. Tiny-NeDO iterations
        for (uint32_t it = 0; it < iters; ++it) {
            cmdDispatch(cmd, s->pVertexGrad, gV);
            if (doRigid) {
                uint32_t gRClr = (s->numRigidBodies * 8u + 63u) / 64u;
                cmdDispatch(cmd, s->pRigid, gRClr, rClear, sizeof(rClear));
            }
            cmdBarrier(cmd);

            // The scatter passes add into the fixed-point accumulator (order-independent), so they
            // run side by side; grad_resolve then adds the sum to the vertex terms.
            if (gFH > 0) cmdDispatch(cmd, s->pClothGrad, gFH);
            if (gT > 0)  cmdDispatch(cmd, s->pTetGrad, gT, &s->T, sizeof(uint32_t));
            if (doRods)  cmdDispatch(cmd, s->pRod, gRod, &rodGradPC, sizeof(rodGradPC));
            if (s->F > 0) recordContactGrad(s, cmd, doEE);
            if (doRigid) cmdDispatch(cmd, s->pRigid, gV, rCouple, sizeof(rCouple));
            if (doVoxel) cmdDispatch(cmd, s->pVoxelSdf, gV, vGrad, sizeof(vGrad));
            cmdBarrier(cmd);
            recordGradResolve(s, cmd);
            cmdBarrier(cmd);

            recordNedoForward(s, cmd, mode);

            // Planar-DAT truncation for neural update
            if (!s->fusedDatInit) {
                cmdDispatch(cmd, s->pDatTrunc, gV, &dtInit, sizeof(dtInit)); cmdBarrier(cmd);
            }
            if (s->F > 0) {
                cmdDispatchIndirect(cmd, s->pDatTrunc, s->bIndirect.buf, 0, &dtVtUpd, sizeof(dtVtUpd));
                if (doEE) {
                    cmdDispatchIndirect(cmd, s->pDatTrunc, s->bIndirect.buf, 16, &dtEeUpd, sizeof(dtEeUpd));
                }
                cmdBarrier(cmd);
            }

            cmdDispatch(cmd, s->pDatOps, gV, &opAccept, sizeof(opAccept));
            cmdBarrier(cmd);
            if (doRigid) { cmdDispatch(cmd, s->pRigid, gV, rProj, sizeof(rProj)); cmdBarrier(cmd); }
            if (doVoxel) { cmdDispatch(cmd, s->pVoxelSdf, gV, vProj, sizeof(vProj)); cmdBarrier(cmd); }
        }

        cmdDispatch(cmd, s->pFinishStep, gV);
        cmdBarrier(cmd);
        if (doRigid) {
            uint32_t gRInt = (s->numRigidBodies + 63u) / 64u;
            cmdDispatch(cmd, s->pRigid, gRInt, rInt, sizeof(rInt)); cmdBarrier(cmd);
        }
        if (doTear) {
            cmdDispatch(cmd, s->pTear, gF, tFace, sizeof(tFace)); cmdBarrier(cmd);
            if (gH > 0) { cmdDispatch(cmd, s->pTear, gH, tHinge, sizeof(tHinge)); cmdBarrier(cmd); }
        }
    }

    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->queryPool, 1);
    VK_CHECK(vkEndCommandBuffer(cmd));
    s->cachedSubsteps[mode] = substeps;
    s->cachedIters[mode] = iters;
    s->cachedFlags[mode] = flags;
}

static double submitAndTime(TinyNedoVulkanSolver* s, VkCommandBuffer cmd, double* out_wall_ms) {
    auto t0 = std::chrono::steady_clock::now();
    submitCommands(s, cmd);
    auto t1 = std::chrono::steady_clock::now();
    if (out_wall_ms) {
        *out_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    uint64_t ts[2] = {0, 0};
    VK_CHECK(vkGetQueryPoolResults(s->dev, s->queryPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    return double(ts[1] - ts[0]) * double(s->timestampPeriodNs) * 1.0e-6;
}

static void initSolverResources(
    TinyNedoVulkanSolver* s,
    const TinyNedoVulkanMeshDesc* mesh,
    const char* weights_f16_path,
    const char* spv_dir
);
static void selectPreferredMode(TinyNedoVulkanSolver* s, const float* pinned);

static constexpr uint32_t updateSharedBytes(uint32_t vertices, uint32_t subgroupSize) {
    // SIMD16 stages 64 FP16 inputs + 32 FP32 outputs per row (GELU fused in-register);
    // SIMD32 stages 64 FP16 inputs + 64 FP32 outputs per row. Neither stages weights in SLM.
    return vertices * (subgroupSize == 16 ? (64u * 2u + 32u * 4u) : (64u * 2u + 64u * 4u));
}

static int queryMatrixFeatures(VkInstance inst, VkPhysicalDevice phys, uint32_t& subgroupSize, uint32_t preferredSubgroup = 0) {
    subgroupSize = 0;
    uint32_t extCount = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &extCount, nullptr));
    std::vector<VkExtensionProperties> exts(extCount);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &extCount, exts.data()));
    bool hasKHR = false, hasNV = false;
    for (const auto& e : exts) {
        hasKHR |= std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0;
        hasNV |= std::strcmp(e.extensionName, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME) == 0;
    }
    if (!hasKHR) return 0;

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV fnv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
    f13.pNext = &fcm;
    fcm.pNext = hasNV ? &fnv : nullptr;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f13;
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    if (!f13.subgroupSizeControl || !f13.computeFullSubgroups || !fcm.cooperativeMatrix) return 0;

    VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceCooperativeMatrix2PropertiesNV pnv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &p13;
    p13.pNext = hasNV ? &pnv : nullptr;
    vkGetPhysicalDeviceProperties2(phys, &p2);
    if ((p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0) return 0;
    uint32_t sharedBytes = p2.properties.limits.maxComputeSharedMemorySize;
    bool subgroup16 = p13.minSubgroupSize <= 16 && p13.maxSubgroupSize >= 16 && sharedBytes >= updateSharedBytes(32, 16);
    bool subgroup32 = p13.minSubgroupSize <= 32 && p13.maxSubgroupSize >= 32 && sharedBytes >= updateSharedBytes(32, 32);
    subgroupSize = preferredSubgroup == 32 && subgroup32 ? 32u : (subgroup16 ? 16u : (subgroup32 ? 32u : 0u));
    if (subgroupSize == 0) return 0;

    // Shared-device callers already queried the shapes before enabling these flags.
    bool hasShape = inst == VK_NULL_HANDLE;
    auto fn = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
        (inst ? vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR") : nullptr);
    if (inst) {
        if (!fn) return 0;
        uint32_t cnt = 0;
        VK_CHECK(fn(phys, &cnt, nullptr));
        std::vector<VkCooperativeMatrixPropertiesKHR> props(cnt, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
        VK_CHECK(fn(phys, &cnt, props.data()));
        for (const auto& m : props) {
            if (m.NSize != 16 || m.KSize != 16 ||
                m.AType != VK_COMPONENT_TYPE_FLOAT16_KHR ||
                m.BType != VK_COMPONENT_TYPE_FLOAT16_KHR ||
                m.CType != VK_COMPONENT_TYPE_FLOAT32_KHR ||
                m.ResultType != VK_COMPONENT_TYPE_FLOAT32_KHR ||
                m.scope != VK_SCOPE_SUBGROUP_KHR || m.saturatingAccumulation) continue;
            if (m.MSize == 8 && subgroup16) {
                subgroupSize = 16;
                hasShape = true;
                break;
            }
            if (m.MSize == 16 && subgroup32) {
                subgroupSize = 32;
                hasShape = true;
            }
        }
    }
    if (!hasShape) { subgroupSize = 0; return 0; }
    int result = TINYNEDO_VK_MATRIX_COOPMAT;
    if (subgroupSize == 32) result |= TINYNEDO_VK_MATRIX_SUBGROUP32;
    if (!hasNV || !subgroup32 || !fnv.cooperativeMatrixFlexibleDimensions ||
        pnv.cooperativeMatrixFlexibleDimensionsMaxDimension < 64) return result;
    if (!inst) return result | TINYNEDO_VK_MATRIX_COOPMAT2;

    auto flexible = (PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV)
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV");
    if (!flexible) return result;
    uint32_t count = 0;
    VK_CHECK(flexible(phys, &count, nullptr));
    std::vector<VkCooperativeMatrixFlexibleDimensionsPropertiesNV> props(count,
        {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV});
    VK_CHECK(flexible(phys, &count, props.data()));
    for (const auto& m : props) {
        if (m.MGranularity && m.NGranularity && m.KGranularity &&
            16u % m.MGranularity == 0 && 32u % m.NGranularity == 0 && 16u % m.KGranularity == 0 &&
            m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
            m.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && m.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
            m.scope == VK_SCOPE_SUBGROUP_KHR && !m.saturatingAccumulation)
            return result | TINYNEDO_VK_MATRIX_COOPMAT2;
    }
    return result;
}

int tinynedo_vulkan_matrix_features(void* vk_instance, void* vk_physical_device) {
    uint32_t subgroupSize = 0;
    return queryMatrixFeatures(reinterpret_cast<VkInstance>(vk_instance),
        reinterpret_cast<VkPhysicalDevice>(vk_physical_device), subgroupSize);
}

static bool selectComputePhysicalDevice(VkInstance inst, VkPhysicalDevice& outPhys, uint32_t& outQFamily) {
    uint32_t devCnt = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &devCnt, nullptr));
    if (devCnt == 0) {
        std::fprintf(stderr, "No Vulkan physical devices found.\n");
        return false;
    }
    std::vector<VkPhysicalDevice> devs(devCnt);
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &devCnt, devs.data()));

    int bestScore = -1;
    VkPhysicalDevice bestPhys = VK_NULL_HANDLE;
    uint32_t bestQf = 0;

    for (VkPhysicalDevice pd : devs) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;

        uint32_t qfCnt = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCnt, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCnt);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCnt, qfs.data());
        uint32_t qf = UINT32_MAX;
        for (uint32_t i = 0; i < qfCnt; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
        }
        if (qf == UINT32_MAX) continue;

        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        f11.pNext = &f12;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &f11;
        vkGetPhysicalDeviceFeatures2(pd, &f2);
        if (!f11.storageBuffer16BitAccess ||
            !f12.shaderFloat16 || !f12.vulkanMemoryModel || !f12.vulkanMemoryModelDeviceScope) {
            continue;
        }

        int score = 10;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 1000;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 500;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 100;
        uint32_t dummySg = 0;
        int mf = queryMatrixFeatures(inst, pd, dummySg);
        if (mf & TINYNEDO_VK_MATRIX_COOPMAT2) score += 80;
        else if (mf & TINYNEDO_VK_MATRIX_COOPMAT) score += 50;

        if (score > bestScore) {
            bestScore = score;
            bestPhys = pd;
            bestQf = qf;
        }
    }

    if (bestPhys == VK_NULL_HANDLE) {
        std::fprintf(stderr, "No Vulkan 1.3 compute device with FP16 storage/arithmetic and device-scope memory model found.\n");
        return false;
    }
    outPhys = bestPhys;
    outQFamily = bestQf;
    return true;
}

TinyNedoVulkanSolver* tinynedo_vulkan_create(
    const TinyNedoVulkanMeshDesc* mesh,
    const char* weights_f16_path,
    const char* spv_dir
) {
    auto* s = new TinyNedoVulkanSolver();
    s->N = mesh->num_verts;
    s->F = mesh->num_faces;
    s->H = mesh->num_hinges;
    s->C = mesh->num_clusters;
    s->reduceParts = (s->N + 63u) / 64u;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "tinyNeDO-vulkan";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &s->inst));

    if (!selectComputePhysicalDevice(s->inst, s->phys, s->qFamily)) {
        vkDestroyInstance(s->inst, nullptr);
        delete s;
        return nullptr;
    }

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(s->phys, &props);
    s->deviceName = props.deviceName;
    s->timestampPeriodNs = props.limits.timestampPeriod;
    {
        // Core in Vulkan 1.2; this instance is created for 1.3.
        VkPhysicalDeviceDriverProperties drv{};
        drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &drv;
        vkGetPhysicalDeviceProperties2(s->phys, &props2);
        s->driverInfo = drv.driverName;
        if (drv.driverInfo[0]) s->driverInfo += std::string(" ") + drv.driverInfo;
    }

    int matrixFeatures = queryMatrixFeatures(s->inst, s->phys, s->coopSubgroupSize);
    s->hasCoopMat = (matrixFeatures & TINYNEDO_VK_MATRIX_COOPMAT) != 0;
    s->hasCoopMat2 = (matrixFeatures & TINYNEDO_VK_MATRIX_COOPMAT2) != 0;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = s->qFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    std::vector<const char*> devExts;
    if (s->hasCoopMat) devExts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (s->hasCoopMat2) devExts.push_back(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV cm2Feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
    cmFeat.cooperativeMatrix = VK_TRUE;
    cmFeat.pNext = s->hasCoopMat2 ? &cm2Feat : nullptr;
    cm2Feat.cooperativeMatrixFlexibleDimensions = s->hasCoopMat2 ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13.subgroupSizeControl = s->hasCoopMat ? VK_TRUE : VK_FALSE;
    v13.computeFullSubgroups = s->hasCoopMat ? VK_TRUE : VK_FALSE;
    v13.pNext = s->hasCoopMat ? &cmFeat : nullptr;

    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12.shaderFloat16 = VK_TRUE;
    v12.vulkanMemoryModel = VK_TRUE;
    v12.vulkanMemoryModelDeviceScope = VK_TRUE;
    v12.storageBuffer8BitAccess = VK_FALSE;
    v12.pNext = &v13;

    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    v11.storageBuffer16BitAccess = VK_TRUE;
    v11.pNext = &v12;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &v11;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(devExts.size());
    dci.ppEnabledExtensionNames = devExts.data();
    VK_CHECK(vkCreateDevice(s->phys, &dci, nullptr, &s->dev));
    vkGetDeviceQueue(s->dev, s->qFamily, 0, &s->queue);
    s->ownsDevice = true;

    initSolverResources(s, mesh, weights_f16_path, spv_dir);
    return s;
}

TinyNedoVulkanSolver* tinynedo_vulkan_create_with_device(
    void* vk_physical_device,
    void* vk_device,
    void* vk_queue,
    uint32_t queue_family_index,
    int matrix_features,
    const TinyNedoVulkanMeshDesc* mesh,
    const char* weights_f16_path,
    const char* spv_dir
) {
    auto* s = new TinyNedoVulkanSolver();
    s->N = mesh->num_verts;
    s->F = mesh->num_faces;
    s->H = mesh->num_hinges;
    s->C = mesh->num_clusters;
    s->reduceParts = (s->N + 63u) / 64u;

    s->phys = reinterpret_cast<VkPhysicalDevice>(vk_physical_device);
    s->dev = reinterpret_cast<VkDevice>(vk_device);
    s->queue = reinterpret_cast<VkQueue>(vk_queue);
    s->qFamily = queue_family_index;
    int supported = queryMatrixFeatures(VK_NULL_HANDLE, s->phys, s->coopSubgroupSize,
        matrix_features & TINYNEDO_VK_MATRIX_SUBGROUP32 ? 32u : 0u);
    s->hasCoopMat = (matrix_features & supported & TINYNEDO_VK_MATRIX_COOPMAT) != 0;
    s->hasCoopMat2 = s->hasCoopMat && (matrix_features & supported & TINYNEDO_VK_MATRIX_COOPMAT2) != 0;
    s->ownsDevice = false;

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(s->phys, &props);
    s->deviceName = props.deviceName;
    s->timestampPeriodNs = props.limits.timestampPeriod;

    initSolverResources(s, mesh, weights_f16_path, spv_dir);
    return s;
}

// Diagnostic threshold only: BP_H_LIMIT_FACTOR times the largest rest-pose half-extent.
// As in broadphase.js, compute in double and round to f32 once.
static float bpHalfExtentLimit(const float* restPos, const uint32_t* idx, uint32_t stride, uint32_t corners, uint32_t count) {
    double h = 0.0;
    for (uint32_t e = 0; e < count; ++e) {
        for (uint32_t k = 0; k < 3; ++k) {
            double lo = INFINITY, hi = -INFINITY;
            for (uint32_t c = 0; c < corners; ++c) {
                double x = restPos[size_t(idx[size_t(e) * stride + c]) * 4 + k];
                if (x < lo) lo = x;
                if (x > hi) hi = x;
            }
            h = std::max(h, 0.5 * (hi - lo));
        }
    }
    return (h > 0.0 && std::isfinite(h)) ? float(BP_H_LIMIT_FACTOR * h) : INFINITY;
}

static uint32_t bpInitialCapacity(const TinyNedoVulkanSolver* s, uint32_t queries) {
    uint64_t want = std::max<uint64_t>(BP_MIN_PAIRS, uint64_t(BP_PAIRS_PER_ELEMENT) * queries);
    return uint32_t(std::min<uint64_t>(want, s->maxPairsLimit));
}

// One pair type's table (with its H limit in the state words) and element buffers.
static void makeBroadphaseType(TinyNedoVulkanSolver* s, bool ee) {
    uint32_t elements = std::max(ee ? s->E : s->F, 1u);
    uint32_t queries = std::max(ee ? s->E : s->N, 1u);
    VkBufferUsageFlags SSBO = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkBuf table = createBuf(s, (2u * s->hashTableSize + BP_STATE_WORDS) * 4u, SSBO);
    float hlim = ee ? s->eeHLimit : s->vtHLimit;
    writeBuf(s, table, &hlim, sizeof(hlim), VkDeviceSize(2u * s->hashTableSize + BP_S_HLIM) * 4u);
    (ee ? s->bEeTable : s->bVtTable) = table;
    (ee ? s->bEeCells : s->bVtCells) = createBuf(s, VkDeviceSize(elements) * 32u, SSBO);
    (ee ? s->bEeElems : s->bVtElems) = createBuf(s, VkDeviceSize(elements) * 32u, SSBO);
    (ee ? s->bEeRank : s->bVtRank) = createBuf(s, VkDeviceSize(elements) * 8u, SSBO);
    (ee ? s->bEeQ : s->bVtQ) = createBuf(s, VkDeviceSize(queries) * 8u, SSBO);
}

static void writeStorageDescriptor(VkDevice dev, const ComputePipe& cp, uint32_t binding, const VkBuf& b) {
    VkDescriptorBufferInfo dbi{b.buf, 0, b.size};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = cp.ds;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &dbi;
    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
}

// After ensureEE or a grow replaced broadphase buffers: rebinds them, and drops the recorded step
// command buffers that bound the old ones (they are recorded again on the next step). Only called
// between steps after waiting for any pending submission.
static void bindBroadphaseBuffers(TinyNedoVulkanSolver* s) {
    const VkBuf& ph = s->bBpPlaceholder;
    auto ee = [&](const VkBuf& b) -> const VkBuf& { return s->eeReady ? b : ph; };
    writeStorageDescriptor(s->dev, s->pBroadphase, 9, s->bVtPairs);
    writeStorageDescriptor(s->dev, s->pBroadphase, 11, ee(s->bEePairs));
    writeStorageDescriptor(s->dev, s->pBroadphase, 16, ee(s->bEeTable));
    writeStorageDescriptor(s->dev, s->pBroadphase, 17, ee(s->bEeCells));
    writeStorageDescriptor(s->dev, s->pBroadphase, 18, ee(s->bEeElems));
    writeStorageDescriptor(s->dev, s->pBroadphase, 19, ee(s->bEeRank));
    writeStorageDescriptor(s->dev, s->pBroadphase, 20, ee(s->bEeQ));
    writeStorageDescriptor(s->dev, s->pDatTrunc, 3, s->bVtPairs);
    writeStorageDescriptor(s->dev, s->pDatTrunc, 4, ee(s->bEePairs));
    for (uint32_t m = 0; m < TINYNEDO_VK_MODE_COUNT; ++m) s->cachedSubsteps[m] = 0;
}

// Makes the EE structures on the first step with EE enabled, so a mesh that never enables EE
// does not pay for them.
static void ensureEE(TinyNedoVulkanSolver* s) {
    if (s->eeReady || s->E == 0) return;
    makeBroadphaseType(s, true);
    s->maxEePairs = bpInitialCapacity(s, s->E);
    s->bEePairs = createBuf(s, VkDeviceSize(s->maxEePairs) * 8u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    s->eeReady = true;
    bindBroadphaseBuffers(s);
}

static void initHistoryBuffers(TinyNedoVulkanSolver* s) {
    clearBuf(s, s->bLastGrad);
    clearBuf(s, s->bLastUpd);
    float ls[8] = {-9.21034037f, -9.21034037f, -9.21034037f, 0.0f,
                   -9.21034037f, -9.21034037f, -9.21034037f, 0.0f};
    writeBuf(s, s->bLogScale, ls, sizeof(ls));
}

static void createVoxelSdfTexture(TinyNedoVulkanSolver* s, uint32_t res, const uint16_t* dataF16) {
    uint32_t dim = (res > 0 && dataF16 != nullptr) ? res : 1u;
    uint16_t dummy[4] = {0, 0x3c00, 0, 0x3c00}; // (0, 1, 0, 1.0)
    const uint16_t* src = (res > 0 && dataF16 != nullptr) ? dataF16 : dummy;
    VkDeviceSize byteSize = VkDeviceSize(dim) * dim * dim * 4 * sizeof(uint16_t);

    VkBuf staging = createBuf(s, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, src);

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_3D;
    ici.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    ici.extent = {dim, dim, dim};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(s->dev, &ici, nullptr, &s->voxelImage));

    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(s->dev, s->voxelImage, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = findMemType(s->phys, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(s->dev, &mai, nullptr, &s->voxelMem));
    VK_CHECK(vkBindImageMemory(s->dev, s->voxelImage, s->voxelMem, 0));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = s->cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(s->dev, &cbai, &cmd));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

    VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b1.image = s->voxelImage;
    b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);

    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    reg.imageExtent = {dim, dim, dim};
    vkCmdCopyBufferToImage(cmd, staging.buf, s->voxelImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);

    VkImageMemoryBarrier b2 = b1;
    b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);

    VK_CHECK(vkEndCommandBuffer(cmd));
    submitCommands(s, cmd);
    vkFreeCommandBuffers(s->dev, s->cmdPool, 1, &cmd);
    destroyBuf(s->dev, staging);

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = s->voxelImage;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_3D;
    ivci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(s->dev, &ivci, nullptr, &s->voxelView));

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VK_CHECK(vkCreateSampler(s->dev, &sci, nullptr, &s->voxelSampler));
}

static void initSolverResources(
    TinyNedoVulkanSolver* s,
    const TinyNedoVulkanMeshDesc* mesh,
    const char* weights_f16_path,
    const char* spv_dir
) {
    s->N = mesh->num_verts;
    s->F = mesh->num_faces;
    s->H = mesh->num_hinges;
    s->E = mesh->num_edges;
    s->T = mesh->num_tets;
    s->C = mesh->num_clusters;
    s->S = mesh->num_supers;
    s->reduceParts = (s->N + 63u) / 64u;
    s->restExclR2 = (mesh->rest_excl_r2 > 0.0f) ? mesh->rest_excl_r2 : 0.0025f;

    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(s->phys, &properties);
    const char* datInit = std::getenv("TINYNEDO_VK_DAT_INIT");
    if (datInit && std::strcmp(datInit, "fused") == 0) s->fusedDatInit = true;
    else if (datInit && std::strcmp(datInit, "separate") != 0) {
        std::fprintf(stderr, "Invalid TINYNEDO_VK_DAT_INIT=%s; expected fused or separate.\n", datInit);
        std::abort();
    }
    auto supportsUpdate64 = [&]() -> bool {
        VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &p13;
        vkGetPhysicalDeviceProperties2(s->phys, &p2);
        uint32_t minSubgroup = s->hasCoopMat ? s->coopSubgroupSize : 32u;
        return p2.properties.limits.maxComputeSharedMemorySize >= updateSharedBytes(64, minSubgroup) &&
               p2.properties.limits.maxComputeWorkGroupInvocations >= 128u &&
               p2.properties.limits.maxComputeWorkGroupSize[0] >= 128u &&
               p13.maxComputeWorkgroupSubgroups >= 128u / minSubgroup;
    };
    const char* updateVerts = std::getenv("TINYNEDO_VK_UPDATE_VERTS");
    if (updateVerts && std::strcmp(updateVerts, "64") == 0) s->updateVerts = 64;
    else if (updateVerts && std::strcmp(updateVerts, "32") == 0) s->updateVerts = 32;
    else if (updateVerts) {
        std::fprintf(stderr, "Invalid TINYNEDO_VK_UPDATE_VERTS=%s; expected 32 or 64.\n", updateVerts);
        std::abort();
    } else if (s->hasCoopMat && s->coopSubgroupSize == 16u && supportsUpdate64()) {
        s->updateVerts = 64;
    }
    if (s->updateVerts == 64 && (s->hasCoopMat || s->hasCoopMat2) && !supportsUpdate64()) {
        std::fprintf(stderr, "64-vertex cooperative updates exceed this GPU's workgroup/shared-memory limits.\n");
        std::abort();
    }
    const char* memoryMode = std::getenv("TINYNEDO_VK_MEMORY");
    if (!memoryMode || std::strcmp(memoryMode, "auto") == 0) {
        s->mappedStorage = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    } else if (std::strcmp(memoryMode, "device") == 0) {
        s->mappedStorage = false;
    } else if (std::strcmp(memoryMode, "mapped") == 0) {
        s->mappedStorage = true;
    } else {
        std::fprintf(stderr, "Invalid TINYNEDO_VK_MEMORY=%s; expected auto, device, or mapped.\n", memoryMode);
        std::abort();
    }

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = s->qFamily;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(s->dev, &cpci, nullptr, &s->cmdPool));
    VkCommandBufferAllocateInfo transferAI{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    transferAI.commandPool = s->cmdPool;
    transferAI.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    transferAI.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(s->dev, &transferAI, &s->cmdTransfer));

    VkDescriptorPoolSize dps[3] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 640},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 64},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 96;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = dps;
    VK_CHECK(vkCreateDescriptorPool(s->dev, &dpci, nullptr, &s->descPool));

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VK_CHECK(vkCreateQueryPool(s->dev, &qpci, nullptr, &s->queryPool));

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(s->dev, &fci, nullptr, &s->fence));

    // Load and validate weights (v2 = 22544 B, v3 = 26768 B)
    std::ifstream wf(weights_f16_path, std::ios::binary | std::ios::ate);
    if (!wf) { std::fprintf(stderr, "Failed to open weights: %s\n", weights_f16_path); std::abort(); }
    size_t wSz = size_t(wf.tellg());
    if (wSz != 22544u && wSz != 26768u) {
        std::fprintf(stderr, "Unexpected FP16 weights size %zu (expected 22544 for v2 or 26768 for v3): %s\n",
                     wSz, weights_f16_path);
        std::abort();
    }
    wf.seekg(0);
    std::vector<uint8_t> wBytes(wSz);
    wf.read(reinterpret_cast<char*>(wBytes.data()), wSz);
    s->hasSuper = (wSz == 26768u && s->S > 0 && mesh->super_id && mesh->super_inv_size &&
                   mesh->super_row_ptr && mesh->super_neighbors && mesh->super_nnz > 0);

    // Create buffers
    const VkBufferUsageFlags SSBO = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const VkBufferUsageFlags UBO  = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;

    s->bSimParams = createBuf(s, sizeof(SimParamsUBO), UBO);
    s->bCapSet    = createBuf(s, sizeof(CapsuleUBO), UBO);
    s->bDatParams = createBuf(s, sizeof(DatParamsUBO), UBO);
    s->bWeights   = createBuf(s, wBytes.size(), SSBO, wBytes.data());

    std::vector<float> velInit(s->N * 4, 0.0f);
    for (uint32_t i = 0; i < s->N; ++i) velInit[i * 4 + 3] = mesh->pinned[i];
    std::vector<float> restInit(s->N * 4, 0.0f);
    if (mesh->rest_pos) {
        std::memcpy(restInit.data(), mesh->rest_pos, s->N * 16);
    } else {
        for (uint32_t i = 0; i < s->N; ++i) {
            restInit[i * 4 + 0] = mesh->positions[i * 4 + 0];
            restInit[i * 4 + 1] = mesh->positions[i * 4 + 1];
            restInit[i * 4 + 2] = mesh->positions[i * 4 + 2];
            restInit[i * 4 + 3] = 0.0f;
        }
    }

    s->bPosCurr   = createBuf(s, s->N * 16, SSBO, mesh->positions);
    s->bVelCurr   = createBuf(s, s->N * 16, SSBO, velInit.data());
    s->bRestPos   = createBuf(s, s->N * 16, SSBO, restInit.data());
    s->bInertial  = createBuf(s, s->N * 16, SSBO, mesh->positions);
    s->bCandidate = createBuf(s, s->N * 16, SSBO, mesh->positions);
    s->bPredDisp  = createBuf(s, s->N * 16, SSBO);
    s->bPinTargets= createBuf(s, s->N * 16, SSBO);

    // Optional full-parity extensions
    s->numRigidBodies = mesh->num_rigid_bodies;
    s->bRigidParams = createBuf(s, sizeof(RigidParamsUBO), UBO);
    s->bRigidBodies = createBuf(s, std::max(s->numRigidBodies, 1u) * 80, SSBO,
                                (s->numRigidBodies > 0 && mesh->rigid_bodies) ? mesh->rigid_bodies : nullptr);
    s->bRigidAcc    = createBuf(s, std::max(s->numRigidBodies, 1u) * 32, SSBO);

    s->voxelSdfRes = (mesh->voxel_sdf_res > 0 && mesh->voxel_sdf_f16 != nullptr) ? mesh->voxel_sdf_res : 0u;
    std::memcpy(s->voxelBmin, mesh->voxel_sdf_bmin, 12);
    std::memcpy(s->voxelBmax, mesh->voxel_sdf_bmax, 12);
    s->bVoxelParams = createBuf(s, sizeof(VoxelSdfParamsUBO), UBO);
    createVoxelSdfTexture(s, s->voxelSdfRes, mesh->voxel_sdf_f16);

    s->bTearParams = createBuf(s, sizeof(TearParamsUBO), UBO);

    s->numRodSegs = mesh->num_rod_segs;
    s->numRodBends = mesh->num_rod_bends;
    s->numStrands = mesh->num_strands;
    s->nodesPerStrand = mesh->nodes_per_strand;
    uint32_t ribbonN = std::max(s->numStrands * s->nodesPerStrand * 2u, 1u);
    s->bRodParams   = createBuf(s, sizeof(RodParamsUBO), UBO);
    s->bRodSegs     = createBuf(s, std::max(s->numRodSegs, 1u) * 8, SSBO,
                                (s->numRodSegs > 0 && mesh->rod_segs) ? mesh->rod_segs : nullptr);
    s->bRodSegMeta  = createBuf(s, std::max(s->numRodSegs, 1u) * 16, SSBO,
                                (s->numRodSegs > 0 && mesh->rod_seg_meta) ? mesh->rod_seg_meta : nullptr);
    s->bRodBends    = createBuf(s, std::max(s->numRodBends, 1u) * 16, SSBO,
                                (s->numRodBends > 0 && mesh->rod_bends) ? mesh->rod_bends : nullptr);
    s->bRodBendMeta = createBuf(s, std::max(s->numRodBends, 1u) * 16, SSBO,
                                (s->numRodBends > 0 && mesh->rod_bend_meta) ? mesh->rod_bend_meta : nullptr);
    s->bRibbonPos   = createBuf(s, ribbonN * 16, SSBO);
    s->bRibbonNorm  = createBuf(s, ribbonN * 16, SSBO);

    s->bFaces     = createBuf(s, s->F * 16, SSBO, mesh->faces);
    s->bFaceDm    = createBuf(s, s->F * 16, SSBO, mesh->face_dm_inv);
    s->bFaceArea  = createBuf(s, s->F * 4,  SSBO, mesh->face_area);
    s->bHinges    = createBuf(s, s->H * 16, SSBO, mesh->hinges);
    s->bHingeW    = createBuf(s, s->H * 4,  SSBO, mesh->hinge_weight);
    s->bEdges     = createBuf(s, s->E * 8,  SSBO, mesh->edges);

    s->bTets      = createBuf(s, s->T * 16, SSBO, mesh->tets);
    s->bTetDmInv  = createBuf(s, s->T * 48, SSBO, mesh->tet_dm_inv);
    s->bTetMat    = createBuf(s, s->T * 16, SSBO, mesh->tet_mat);

    s->bCsrRow    = createBuf(s, (s->N + 1) * 4, SSBO, mesh->csr_row_ptr);
    s->bCsrNbr    = createBuf(s, mesh->csr_nnz * 4, SSBO, mesh->csr_neighbors);
    s->bClusterId = createBuf(s, s->N * 4, SSBO, mesh->cluster_id);
    s->bClusterInv= createBuf(s, s->C * 4, SSBO, mesh->cluster_inv_size);
    s->bCoarseRow = createBuf(s, (s->C + 1) * 4, SSBO, mesh->coarse_row_ptr);
    s->bCoarseNbr = createBuf(s, mesh->coarse_nnz * 4, SSBO, mesh->coarse_neighbors);

    s->bSuperId   = createBuf(s, s->hasSuper ? s->C * 4 : 16, SSBO, s->hasSuper ? mesh->super_id : nullptr);
    s->bSuperInv  = createBuf(s, s->hasSuper ? s->S * 4 : 16, SSBO, s->hasSuper ? mesh->super_inv_size : nullptr);
    s->bSuperRow  = createBuf(s, s->hasSuper ? (s->S + 1) * 4 : 16, SSBO, s->hasSuper ? mesh->super_row_ptr : nullptr);
    s->bSuperNbr  = createBuf(s, s->hasSuper ? mesh->super_nnz * 4 : 16, SSBO, s->hasSuper ? mesh->super_neighbors : nullptr);
    s->bSuperAcc  = createBuf(s, s->hasSuper ? s->S * 32 * 4 : 16, SSBO);
    s->bSuperH    = createBuf(s, s->hasSuper ? s->S * 32 * 4 : 16, SSBO);
    s->bSuperOut  = createBuf(s, s->hasSuper ? s->S * 32 * 4 : 16, SSBO);

    // Self-contact broadphase: a power of two of buckets, at least the inserted elements; pair
    // buffers of BP_PAIRS_PER_ELEMENT pairs per query element (at least BP_MIN_PAIRS). The EE
    // structures are made by ensureEE on the first step with EE enabled; until then a 16-byte
    // placeholder is bound in their place (the passes that would read them do not run).
    {
        uint32_t t = 1024u;
        while (t < s->F || t < s->E) t <<= 1u;
        s->hashTableSize = t;
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(s->phys, &props);
        s->maxPairsLimit = props.limits.maxStorageBufferRange / 8u;
        s->blockSumStride = (std::max({s->hashTableSize, s->N, s->E, 1u}) + BP_SCAN_BLOCK - 1u) / BP_SCAN_BLOCK;
        s->vtHLimit = bpHalfExtentLimit(restInit.data(), mesh->faces, 4, 3, s->F);
        s->eeHLimit = bpHalfExtentLimit(restInit.data(), mesh->edges, 2, 2, s->E);
    }
    makeBroadphaseType(s, false);
    s->maxVtPairs  = bpInitialCapacity(s, s->N);
    s->bVtPairs    = createBuf(s, VkDeviceSize(s->maxVtPairs) * 8u, SSBO);
    s->bBpPlaceholder = createBuf(s, 16, SSBO);
    s->bBlockSums  = createBuf(s, 2u * s->blockSumStride * 4u, SSBO);
    s->bPairCounts = createBuf(s, 16, SSBO);
    s->bIndirect   = createBuf(s, 128, SSBO | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    s->bFracU32    = createBuf(s, s->N * 4, SSBO);

    s->bGrad      = createBuf(s, s->N * 16, SSBO);
    s->bGradAcc   = createBuf(s, s->N * 32, SSBO);
    s->bRawGrad   = createBuf(s, s->N * 16, SSBO);
    s->bLastGrad  = createBuf(s, s->N * 16, SSBO);
    s->bLastUpd   = createBuf(s, s->N * 16, SSBO);
    s->bLogScale  = createBuf(s, 48, SSBO);
    s->bUpdOut    = createBuf(s, s->N * 16, SSBO);
    initHistoryBuffers(s);

    s->bReduceStats = createBuf(s, (s->reduceParts + 1u) * 16, SSBO);
    s->bPoolAcc   = createBuf(s, 32 * 4, SSBO);
    s->bCoarseAcc = createBuf(s, s->C * 32 * 4, SSBO);
    s->bCoarseH   = createBuf(s, s->C * 32 * 4, SSBO);
    s->bCoarseOut = createBuf(s, s->C * 32 * 4, SSBO);
    s->bH0        = createBuf(s, s->N * 32 * 4, SSBO);
    s->bV         = createBuf(s, s->N * 32 * 2, SSBO);
    s->bDir       = createBuf(s, s->N * 16, SSBO);
    std::printf("Solver storage: %s, %.2f MiB device-local (%.2f MiB CPU-mapped); no host-only storage fallback.\n",
        s->mappedStorage ? "mapped (UMA/ReBAR)" : "device (staged transfers)",
        double(s->storageBytes) / (1024 * 1024), double(s->mappedStorageBytes) / (1024 * 1024));

    std::string dir(spv_dir);
    if (s->hasCoopMat2 &&
        (!std::ifstream(dir + "/nedo_encode_coopmat2.spv") ||
         !std::ifstream(dir + "/nedo_update_coopmat2.spv"))) {
        std::fprintf(stderr, "CoopMat2 shaders unavailable; rebuild with a GL_NV_cooperative_matrix2-capable glslangValidator. Using other backends.\n");
        s->hasCoopMat2 = false;
    }
    auto S = [&](uint32_t idx, const VkBuf& b) -> BindingSpec {
        return {idx, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, b.buf, b.size};
    };
    auto U = [&](uint32_t idx, const VkBuf& b) -> BindingSpec {
        return {idx, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, b.buf, b.size};
    };

    auto I = [&](uint32_t idx, VkImageView iv, VkSampler samp) -> BindingSpec {
        return {idx, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_NULL_HANDLE, 0, iv, samp};
    };

    VkBool32 fusedInit = s->fusedDatInit ? VK_TRUE : VK_FALSE;
    VkSpecializationMapEntry initEntry{0, 0, sizeof(fusedInit)};
    VkSpecializationInfo initSpec{1, &initEntry, sizeof(fusedInit), &fusedInit};
    s->pPrepare = createComputePipe(s, dir + "/physics_prepare.spv",
        {U(0, s->bSimParams), U(1, s->bCapSet), S(2, s->bPosCurr), S(3, s->bVelCurr),
         S(4, s->bInertial), S(5, s->bCandidate), S(6, s->bPredDisp), S(7, s->bPinTargets),
         S(8, s->bFracU32)}, 0, 0, &initSpec);
    s->pRigid = createComputePipe(s, dir + "/rigid_couple.spv",
        {U(0, s->bRigidParams), S(1, s->bRigidBodies), S(2, s->bRigidAcc), S(3, s->bPosCurr),
         S(4, s->bCandidate), S(5, s->bVelCurr), S(6, s->bGradAcc)}, 16);
    s->pVoxelSdf = createComputePipe(s, dir + "/voxel_sdf.spv",
        {U(0, s->bVoxelParams), I(1, s->voxelView, s->voxelSampler), S(2, s->bPosCurr),
         S(3, s->bCandidate), S(4, s->bVelCurr), S(5, s->bGradAcc)}, 16);
    s->pTear = createComputePipe(s, dir + "/tear_plastic.spv",
        {U(0, s->bTearParams), S(1, s->bPosCurr), S(2, s->bFaces), S(3, s->bFaceDm),
         S(4, s->bFaceArea), S(5, s->bHinges), S(6, s->bHingeW)}, 16);
    s->pRod = createComputePipe(s, dir + "/rod_grad.spv",
        {U(0, s->bRodParams), S(1, s->bRodSegs), S(2, s->bRodSegMeta), S(3, s->bRodBends),
         S(4, s->bRodBendMeta), S(5, s->bCandidate), S(6, s->bVelCurr), S(7, s->bGradAcc),
         S(8, s->bPosCurr), S(9, s->bRibbonPos), S(10, s->bRibbonNorm)}, sizeof(RodPC));
    s->pVertexGrad = createComputePipe(s, dir + "/physics_vertex_grad.spv",
        {U(0, s->bSimParams), U(1, s->bCapSet), S(2, s->bPosCurr), S(3, s->bVelCurr),
         S(4, s->bInertial), S(5, s->bCandidate), S(6, s->bGrad), S(7, s->bRestPos), S(8, s->bGradAcc)}, 0);
    s->pClothGrad = createComputePipe(s, dir + "/physics_cloth_grad.spv",
        {U(0, s->bSimParams), S(1, s->bFaces), S(2, s->bFaceDm), S(3, s->bFaceArea),
         S(4, s->bHinges), S(5, s->bHingeW), S(6, s->bVelCurr), S(7, s->bCandidate), S(8, s->bGradAcc)}, 0);
    s->pTetGrad = createComputePipe(s, dir + "/tet_grad.spv",
        {S(0, s->bTets), S(1, s->bTetDmInv), S(2, s->bTetMat), S(3, s->bCandidate), S(4, s->bGradAcc)}, sizeof(uint32_t));
    s->pGradResolve = createComputePipe(s, dir + "/grad_resolve.spv",
        {S(0, s->bGrad), S(1, s->bGradAcc)}, sizeof(uint32_t));
    // EE bindings: the placeholder until ensureEE (bindBroadphaseBuffers rewrites them).
    const VkBuf& ph = s->bBpPlaceholder;
    s->pBroadphase = createComputePipe(s, dir + "/broadphase_contact.spv",
        {U(0, s->bSimParams), S(1, s->bFaces), S(2, s->bEdges), S(3, s->bRestPos), S(4, s->bPosCurr),
         S(5, s->bCandidate), S(6, s->bGradAcc), S(7, s->bVtTable), S(8, s->bVtCells),
         S(9, s->bVtPairs), S(10, s->bPairCounts), S(11, ph), S(12, s->bIndirect),
         S(13, s->bVtElems), S(14, s->bVtRank), S(15, s->bVtQ), S(16, ph), S(17, ph), S(18, ph),
         S(19, ph), S(20, ph), S(21, s->bBlockSums)}, sizeof(BroadPC));
    s->pDatTrunc = createComputePipe(s, dir + "/dat_truncate.spv",
        {U(0, s->bDatParams), S(1, s->bFaces), S(2, s->bEdges), S(3, s->bVtPairs), S(4, ph),
         S(5, s->bPairCounts), S(6, s->bCandidate), S(7, s->bPredDisp), S(8, s->bUpdOut), S(9, s->bFracU32)}, sizeof(uint32_t));
    s->pDatOps = createComputePipe(s, dir + "/dat_ops.spv",
        {U(0, s->bDatParams), U(1, s->bCapSet), S(2, s->bPosCurr), S(3, s->bVelCurr),
         S(4, s->bCandidate), S(5, s->bUpdOut), S(6, s->bRawGrad), S(7, s->bLastGrad),
         S(8, s->bLastUpd), S(9, s->bLogScale), S(10, s->bPredDisp), S(11, s->bFracU32)}, sizeof(uint32_t));
    s->pFinishStep = createComputePipe(s, dir + "/finish_step.spv",
        {U(0, s->bDatParams), S(1, s->bPosCurr), S(2, s->bVelCurr), S(3, s->bCandidate)}, 0);

    s->pReduce = createComputePipe(s, dir + "/nedo_reduce.spv",
        {S(0, s->bGrad), S(1, s->bRawGrad), S(2, s->bReduceStats), S(3, s->bPoolAcc), S(4, s->bCoarseAcc)}, sizeof(NedoPC));
    s->pGlobalStats = createComputePipe(s, dir + "/nedo_global_stats.spv",
        {S(0, s->bReduceStats)}, sizeof(NedoPC));
    s->pControl = createComputePipe(s, dir + "/nedo_control.spv",
        {S(0, s->bWeights), S(1, s->bPoolAcc), S(2, s->bLogScale)}, sizeof(NedoPC));
    s->pEncode = createComputePipe(s, dir + "/nedo_encode.spv",
        {S(0, s->bWeights), S(1, s->bRawGrad), S(2, s->bLastGrad), S(3, s->bLastUpd),
         S(4, s->bLogScale), S(5, s->bReduceStats), S(6, s->bH0), S(7, s->bV)}, sizeof(NedoPC));
    if (s->hasCoopMat) {
        const char* shader = s->coopSubgroupSize == 16 ? "/nedo_encode_coopmat.spv" : "/nedo_encode_coopmat32.spv";
        s->pEncodeCoopMat = createComputePipe(s, dir + shader,
            {S(0, s->bWeights), S(1, s->bRawGrad), S(2, s->bLastGrad), S(3, s->bLastUpd),
             S(4, s->bLogScale), S(5, s->bReduceStats), S(6, s->bH0), S(7, s->bV)}, sizeof(NedoPC), s->coopSubgroupSize);
    }
    if (s->hasCoopMat2) {
        s->pEncodeCoopMat2 = createComputePipe(s, dir + "/nedo_encode_coopmat2.spv",
            {S(0, s->bWeights), S(1, s->bRawGrad), S(2, s->bLastGrad), S(3, s->bLastUpd),
             S(4, s->bLogScale), S(5, s->bReduceStats), S(6, s->bH0), S(7, s->bV)}, sizeof(NedoPC), 32u);
    }
    s->pRestrict = createComputePipe(s, dir + "/nedo_restrict.spv",
        {S(0, s->bClusterId), S(1, s->bV), S(2, s->bCoarseAcc)}, sizeof(NedoPC));
    s->pCoarse1 = createComputePipe(s, dir + "/nedo_coarse1.spv",
        {S(0, s->bWeights), S(1, s->bClusterInv), S(2, s->bCoarseRow), S(3, s->bCoarseNbr),
         S(4, s->bCoarseAcc), S(5, s->bCoarseH)}, sizeof(NedoPC));
    if (s->hasSuper) {
        s->pSuper = createComputePipe(s, dir + "/nedo_super.spv",
            {S(0, s->bWeights), S(1, s->bSuperId), S(2, s->bSuperInv), S(3, s->bSuperRow), S(4, s->bSuperNbr),
             S(5, s->bCoarseH), S(6, s->bSuperAcc), S(7, s->bSuperH), S(8, s->bSuperOut)}, sizeof(SuperPC));
    }
    s->pCoarse2 = createComputePipe(s, dir + "/nedo_coarse2.spv",
        {S(0, s->bWeights), S(1, s->bCoarseRow), S(2, s->bCoarseNbr), S(3, s->bCoarseH), S(4, s->bCoarseOut)}, sizeof(NedoPC));

    std::vector<BindingSpec> updBinds = {
        S(0, s->bWeights), S(1, s->bCsrRow), S(2, s->bCsrNbr),
        S(3, s->bH0), S(4, s->bV), S(5, s->bDir), S(6, s->bPoolAcc),
        S(7, s->bClusterId), S(8, s->bCoarseOut)
    };
    s->pUpdateRepo   = createComputePipe(s, dir + "/nedo_update_repo_glsl.spv", updBinds, sizeof(NedoPC));
    s->pUpdateScalar = createComputePipe(s, dir + "/nedo_update_scalar.spv", updBinds, sizeof(NedoPC));
    if (s->hasCoopMat) {
        std::string shader = s->coopSubgroupSize == 16 ? "/nedo_update_coopmat" : "/nedo_update_coopmat32";
        shader += s->updateVerts == 64 ? "_64.spv" : ".spv";
        s->pUpdateCoopMat = createComputePipe(s, dir + shader, updBinds, sizeof(NedoPC), s->coopSubgroupSize);
    }
    if (s->hasCoopMat2) {
        const char* shader = s->updateVerts == 64 ? "/nedo_update_coopmat2_64.spv" : "/nedo_update_coopmat2.spv";
        s->pUpdateCoopMat2 = createComputePipe(s, dir + shader, updBinds, sizeof(NedoPC), 32u);
    }

    s->pFinish = createComputePipe(s, dir + "/nedo_finish.spv",
        {S(0, s->bWeights), S(1, s->bRawGrad), S(2, s->bLogScale), S(3, s->bUpdOut), S(4, s->bDir),
         S(5, s->bPoolAcc), S(6, s->bFracU32)}, sizeof(NedoPC), 0, &initSpec);

    // Allocate command buffers
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = s->cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = TINYNEDO_VK_MODE_COUNT;
    VK_CHECK(vkAllocateCommandBuffers(s->dev, &cbai, s->cmdFwd));
    VK_CHECK(vkAllocateCommandBuffers(s->dev, &cbai, s->cmdStep));
    cbai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(s->dev, &cbai, &s->cmdGradOnly));
    VK_CHECK(vkAllocateCommandBuffers(s->dev, &cbai, &s->cmdRibbons));

    for (int m = 0; m < TINYNEDO_VK_MODE_COUNT; ++m) recordFwdCmd(s, m);
    recordGradOnlyCmd(s);
    selectPreferredMode(s, mesh->pinned);
    submitCommands(s);
}

void tinynedo_vulkan_destroy(TinyNedoVulkanSolver* s) {
    if (!s) return;
    vkDeviceWaitIdle(s->dev);
    destroyPipe(s->dev, s->pPrepare);
    destroyPipe(s->dev, s->pVertexGrad);
    destroyPipe(s->dev, s->pClothGrad);
    destroyPipe(s->dev, s->pTetGrad);
    destroyPipe(s->dev, s->pBroadphase);
    destroyPipe(s->dev, s->pGradResolve);
    destroyPipe(s->dev, s->pDatTrunc);
    destroyPipe(s->dev, s->pDatOps);
    destroyPipe(s->dev, s->pFinishStep);
    destroyPipe(s->dev, s->pRigid);
    destroyPipe(s->dev, s->pVoxelSdf);
    destroyPipe(s->dev, s->pTear);
    destroyPipe(s->dev, s->pRod);
    destroyPipe(s->dev, s->pReduce);
    destroyPipe(s->dev, s->pGlobalStats);
    destroyPipe(s->dev, s->pControl);
    destroyPipe(s->dev, s->pEncode);
    destroyPipe(s->dev, s->pEncodeCoopMat);
    destroyPipe(s->dev, s->pEncodeCoopMat2);
    destroyPipe(s->dev, s->pRestrict);
    destroyPipe(s->dev, s->pCoarse1);
    destroyPipe(s->dev, s->pSuper);
    destroyPipe(s->dev, s->pCoarse2);
    destroyPipe(s->dev, s->pUpdateRepo);
    destroyPipe(s->dev, s->pUpdateScalar);
    destroyPipe(s->dev, s->pUpdateCoopMat);
    destroyPipe(s->dev, s->pUpdateCoopMat2);
    destroyPipe(s->dev, s->pFinish);

    destroyBuf(s->dev, s->bSimParams);
    destroyBuf(s->dev, s->bCapSet);
    destroyBuf(s->dev, s->bDatParams);
    destroyBuf(s->dev, s->bWeights);
    destroyBuf(s->dev, s->bPosCurr);
    destroyBuf(s->dev, s->bVelCurr);
    destroyBuf(s->dev, s->bRestPos);
    destroyBuf(s->dev, s->bInertial);
    destroyBuf(s->dev, s->bCandidate);
    destroyBuf(s->dev, s->bPredDisp);
    destroyBuf(s->dev, s->bPinTargets);
    destroyBuf(s->dev, s->bRigidParams);
    destroyBuf(s->dev, s->bRigidBodies);
    destroyBuf(s->dev, s->bRigidAcc);
    destroyBuf(s->dev, s->bVoxelParams);
    if (s->voxelSampler) vkDestroySampler(s->dev, s->voxelSampler, nullptr);
    if (s->voxelView) vkDestroyImageView(s->dev, s->voxelView, nullptr);
    if (s->voxelImage) vkDestroyImage(s->dev, s->voxelImage, nullptr);
    if (s->voxelMem) vkFreeMemory(s->dev, s->voxelMem, nullptr);
    destroyBuf(s->dev, s->bTearParams);
    destroyBuf(s->dev, s->bRodParams);
    destroyBuf(s->dev, s->bRodSegs);
    destroyBuf(s->dev, s->bRodSegMeta);
    destroyBuf(s->dev, s->bRodBends);
    destroyBuf(s->dev, s->bRodBendMeta);
    destroyBuf(s->dev, s->bRibbonPos);
    destroyBuf(s->dev, s->bRibbonNorm);
    destroyBuf(s->dev, s->bFaces);
    destroyBuf(s->dev, s->bFaceDm);
    destroyBuf(s->dev, s->bFaceArea);
    destroyBuf(s->dev, s->bHinges);
    destroyBuf(s->dev, s->bHingeW);
    destroyBuf(s->dev, s->bEdges);
    destroyBuf(s->dev, s->bTets);
    destroyBuf(s->dev, s->bTetDmInv);
    destroyBuf(s->dev, s->bTetMat);
    destroyBuf(s->dev, s->bCsrRow);
    destroyBuf(s->dev, s->bCsrNbr);
    destroyBuf(s->dev, s->bClusterId);
    destroyBuf(s->dev, s->bClusterInv);
    destroyBuf(s->dev, s->bCoarseRow);
    destroyBuf(s->dev, s->bCoarseNbr);
    destroyBuf(s->dev, s->bSuperId);
    destroyBuf(s->dev, s->bSuperInv);
    destroyBuf(s->dev, s->bSuperRow);
    destroyBuf(s->dev, s->bSuperNbr);
    destroyBuf(s->dev, s->bSuperAcc);
    destroyBuf(s->dev, s->bSuperH);
    destroyBuf(s->dev, s->bSuperOut);
    for (VkBuf* b : {&s->bVtTable, &s->bVtCells, &s->bVtElems, &s->bVtRank, &s->bVtQ,
                     &s->bEeTable, &s->bEeCells, &s->bEeElems, &s->bEeRank, &s->bEeQ,
                     &s->bBlockSums, &s->bBpPlaceholder, &s->bGradAcc}) {
        destroyBuf(s->dev, *b);
    }
    destroyBuf(s->dev, s->bVtPairs);
    destroyBuf(s->dev, s->bEePairs);
    destroyBuf(s->dev, s->bPairCounts);
    destroyBuf(s->dev, s->bIndirect);
    destroyBuf(s->dev, s->bFracU32);
    destroyBuf(s->dev, s->bGrad);
    destroyBuf(s->dev, s->bRawGrad);
    destroyBuf(s->dev, s->bLastGrad);
    destroyBuf(s->dev, s->bLastUpd);
    destroyBuf(s->dev, s->bLogScale);
    destroyBuf(s->dev, s->bUpdOut);
    destroyBuf(s->dev, s->bReduceStats);
    destroyBuf(s->dev, s->bPoolAcc);
    destroyBuf(s->dev, s->bCoarseAcc);
    destroyBuf(s->dev, s->bCoarseH);
    destroyBuf(s->dev, s->bCoarseOut);
    destroyBuf(s->dev, s->bH0);
    destroyBuf(s->dev, s->bV);
    destroyBuf(s->dev, s->bDir);
    destroyBuf(s->dev, s->uploadBuffer);
    destroyBuf(s->dev, s->readbackBuffer);

    vkDestroyFence(s->dev, s->fence, nullptr);
    vkDestroyQueryPool(s->dev, s->queryPool, nullptr);
    vkDestroyDescriptorPool(s->dev, s->descPool, nullptr);
    vkDestroyCommandPool(s->dev, s->cmdPool, nullptr);
    if (s->ownsDevice) {
        vkDestroyDevice(s->dev, nullptr);
        vkDestroyInstance(s->inst, nullptr);
    }
    delete s;
}

const char* tinynedo_vulkan_device_name(const TinyNedoVulkanSolver* s) {
    return s ? s->deviceName.c_str() : "";
}

const char* tinynedo_vulkan_driver_info(const TinyNedoVulkanSolver* s) {
    return s ? s->driverInfo.c_str() : "";
}

int tinynedo_vulkan_has_coopmat(const TinyNedoVulkanSolver* s) {
    return (s && s->hasCoopMat) ? 1 : 0;
}

int tinynedo_vulkan_has_coopmat2(const TinyNedoVulkanSolver* s) {
    return (s && s->hasCoopMat2) ? 1 : 0;
}

int tinynedo_vulkan_preferred_mode(const TinyNedoVulkanSolver* s) {
    return s ? s->preferredMode : TINYNEDO_VK_MODE_SCALAR_F16;
}

uint32_t tinynedo_vulkan_update_vertices(const TinyNedoVulkanSolver* s) {
    return s ? s->updateVerts : 0u;
}

const char* tinynedo_vulkan_mode_name(int mode) {
    switch (mode) {
    case TINYNEDO_VK_MODE_AUTO: return "Auto";
    case TINYNEDO_VK_MODE_REPO_GLSL450: return "Repo GLSL";
    case TINYNEDO_VK_MODE_SCALAR_F16: return "Scalar FP16";
    case TINYNEDO_VK_MODE_COOPMAT: return "CoopMat";
    case TINYNEDO_VK_MODE_COOPMAT2: return "CoopMat2";
    default: return "Unknown";
    }
}

uint64_t tinynedo_vulkan_get_pos_buffer(const TinyNedoVulkanSolver* s) {
    return s ? reinterpret_cast<uint64_t>(s->bPosCurr.buf) : 0;
}

uint64_t tinynedo_vulkan_get_face_area_buffer(const TinyNedoVulkanSolver* s) {
    return s ? reinterpret_cast<uint64_t>(s->bFaceArea.buf) : 0;
}

uint64_t tinynedo_vulkan_get_rigid_body_buffer(const TinyNedoVulkanSolver* s) {
    return s ? reinterpret_cast<uint64_t>(s->bRigidBodies.buf) : 0;
}

uint64_t tinynedo_vulkan_get_ribbon_pos_buffer(const TinyNedoVulkanSolver* s) {
    return s ? reinterpret_cast<uint64_t>(s->bRibbonPos.buf) : 0;
}

uint64_t tinynedo_vulkan_get_ribbon_norm_buffer(const TinyNedoVulkanSolver* s) {
    return s ? reinterpret_cast<uint64_t>(s->bRibbonNorm.buf) : 0;
}

const float* tinynedo_vulkan_get_pos_ptr(const TinyNedoVulkanSolver* s) {
    if (!s) return nullptr;
    auto* solver = const_cast<TinyNedoVulkanSolver*>(s);
    solver->positionReadback.resize(s->N * 4);
    readBuf(solver, s->bPosCurr, solver->positionReadback.data(), s->N * 16);
    return solver->positionReadback.data();
}

void tinynedo_vulkan_memory_info(const TinyNedoVulkanSolver* s, TinyNedoVulkanMemoryInfo* info) {
    info->device_local_bytes = s->storageBytes;
    info->mapped_storage_bytes = s->mappedStorageBytes;
}

void tinynedo_vulkan_reset(TinyNedoVulkanSolver* s, const float* positions, const float* pinned) {
    if (!s) return;
    VK_CHECK(vkQueueWaitIdle(s->queue));
    std::vector<float> velInit(s->N * 4, 0.0f);
    for (uint32_t i = 0; i < s->N; ++i) velInit[i * 4 + 3] = pinned[i];
    writeBuf(s, s->bPosCurr, positions, s->N * 16);
    writeBuf(s, s->bVelCurr, velInit.data(), s->N * 16);
    writeBuf(s, s->bInertial, positions, s->N * 16);
    writeBuf(s, s->bCandidate, positions, s->N * 16);
    clearBuf(s, s->bPredDisp);
    clearBuf(s, s->bPinTargets);
    initHistoryBuffers(s);
    submitCommands(s);
}

void tinynedo_vulkan_reset_rigid_bodies(TinyNedoVulkanSolver* s, const float* rigid_bodies, uint32_t count) {
    if (!s || !rigid_bodies || count == 0 || s->numRigidBodies == 0) return;
    VK_CHECK(vkQueueWaitIdle(s->queue));
    uint32_t n = std::min(count, s->numRigidBodies);
    writeBuf(s, s->bRigidBodies, rigid_bodies, n * 80);
    clearBuf(s, s->bRigidAcc, n * 32);
    submitCommands(s);
}

void tinynedo_vulkan_reset_faces_and_hinges(
    TinyNedoVulkanSolver* s,
    const uint32_t* faces,
    const float* face_dm_inv,
    const float* face_area,
    const float* hinge_weight
) {
    if (!s) return;
    VK_CHECK(vkQueueWaitIdle(s->queue));
    if (faces && s->F > 0)       writeBuf(s, s->bFaces, faces, s->F * 16);
    if (face_dm_inv && s->F > 0) writeBuf(s, s->bFaceDm, face_dm_inv, s->F * 16);
    if (face_area && s->F > 0)   writeBuf(s, s->bFaceArea, face_area, s->F * 4);
    if (hinge_weight && s->H > 0)writeBuf(s, s->bHingeW, hinge_weight, s->H * 4);
    submitCommands(s);
}

void tinynedo_vulkan_set_pin_targets(TinyNedoVulkanSolver* s, const float* targets, uint32_t count) {
    if (!s || !targets || count == 0) return;
    uint32_t n = std::min(count, s->N);
    writeBuf(s, s->bPinTargets, targets, n * 16);
}

void tinynedo_vulkan_build_rod_ribbons(TinyNedoVulkanSolver* s, const float cam_pos[3], float half_width) {
    if (!s || s->numStrands == 0 || s->nodesPerStrand == 0) return;
    waitPending(s);
    uint32_t total = s->numStrands * s->nodesPerStrand;
    uint32_t g = (total + 63u) / 64u;
    RodPC pc{1u, s->numStrands, s->nodesPerStrand, 0u, {cam_pos[0], cam_pos[1], cam_pos[2], half_width}};

    VK_CHECK(vkResetCommandBuffer(s->cmdRibbons, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(s->cmdRibbons, &bi));
    cmdDispatch(s->cmdRibbons, s->pRod, g, &pc, sizeof(pc));
    cmdBarrier(s->cmdRibbons);
    VK_CHECK(vkEndCommandBuffer(s->cmdRibbons));

    submitCommands(s, s->cmdRibbons);
}

void tinynedo_vulkan_set_capsules(TinyNedoVulkanSolver* s, const TinyNedoVulkanCapsule* caps, uint32_t count) {
    waitPending(s);
    s->capData.count = std::min(count, 32u);
    if (s->capData.count > 0) {
        std::memcpy(s->capData.caps, caps, s->capData.count * sizeof(TinyNedoVulkanCapsule));
    }
    std::memcpy(s->bCapSet.mapped, &s->capData, sizeof(CapsuleUBO));
}

static void fillStepUniforms(TinyNedoVulkanSolver* s, const TinyNedoVulkanStepParams* p, float sub_dt) {
    waitPending(s);
    SimParamsUBO sim{};
    sim.num_verts = s->N;
    sim.num_faces = s->F;
    sim.num_hinges = s->H;
    sim.num_edges = s->E;
    sim.dt = sub_dt;
    sim.gravity = p->gravity;
    sim.damping = p->damping;
    sim.mu = p->mu;
    sim.bulk = p->ka + p->mu;
    sim.stretch_slope = (sim.bulk * (1.0e-10f - 1.0f) - sim.mu) / 2.0e-10f;
    sim.contact_r = p->contact_r;
    sim.contact_k = p->contact_k;
    sim.friction = p->friction;
    sim.friction_eps = (p->friction_eps > 0.0f) ? p->friction_eps : 0.01f;
    sim.query_radius = (p->query_radius > 0.0f) ? p->query_radius : 0.03f;
    sim.curv_thresh = p->sphere_is_spin ? 1.0f : 0.0f;
    std::memcpy(sim.pull_target, p->pull_target, 16);
    sim.pull_vertex = (p->pull_target[3] > 0.0f) ? p->pull_vertex : 0xFFFFFFFFu;
    sim.max_vt_pairs = s->maxVtPairs;
    sim.rest_excl_r2 = s->restExclR2;
    sim.hash_table_mask = s->hashTableSize - 1u;
    std::memcpy(sim.sphere_pos, p->sphere_pos, 16);
    sim.sphere_vel[0] = p->sphere_vel[0];
    sim.sphere_vel[1] = p->sphere_vel[1];
    sim.sphere_vel[2] = p->sphere_vel[2];
    sim.sphere_vel[3] = p->sdf_k;
    std::memcpy(sim.box_pos, p->box_pos, 16);
    sim.box_half[0] = p->box_half[0];
    sim.box_half[1] = p->box_half[1];
    sim.box_half[2] = p->box_half[2];
    sim.box_half[3] = (p->pull_radius > 0.0f) ? p->pull_radius : 0.12f;
    sim.box_rot0[0] = p->box_rot0[0]; sim.box_rot0[1] = p->box_rot0[1]; sim.box_rot0[2] = p->box_rot0[2]; sim.box_rot0[3] = p->box_vel[0];
    sim.box_rot1[0] = p->box_rot1[0]; sim.box_rot1[1] = p->box_rot1[1]; sim.box_rot1[2] = p->box_rot1[2]; sim.box_rot1[3] = p->box_vel[1];
    sim.box_rot2[0] = p->box_rot2[0]; sim.box_rot2[1] = p->box_rot2[1]; sim.box_rot2[2] = p->box_rot2[2]; sim.box_rot2[3] = p->box_vel[2];
    if (p->box_pos[3] > 0.5f &&
        p->box_rot0[0] == 0.0f && p->box_rot0[1] == 0.0f && p->box_rot0[2] == 0.0f) {
        sim.box_rot0[0] = 1.0f; sim.box_rot1[1] = 1.0f; sim.box_rot2[2] = 1.0f;
    }
    sim.ee_params[0] = s->maxEePairs;
    sim.ee_params[1] = (p->ee_enabled && s->E > 0) ? 1u : 0u;
    sim.ee_params[2] = s->capData.count;
    sim.ee_params[3] = p->use_pin_targets ? 1u : 0u;
    sim.wind_vec[0] = p->wind[0];
    sim.wind_vec[1] = p->wind[1];
    sim.wind_vec[2] = p->wind[2];
    sim.wind_vec[3] = p->wind_drag;
    sim.aniso_params[0] = (p->warp_scale > 0.0f) ? p->warp_scale : 1.0f;
    sim.aniso_params[1] = (p->weft_scale > 0.0f) ? p->weft_scale : 1.0f;
    sim.aniso_params[2] = p->wind_lift;
    sim.aniso_params[3] = p->floor_y;
    std::memcpy(s->bSimParams.mapped, &sim, sizeof(SimParamsUBO));

    DatParamsUBO dat{};
    dat.num_verts = s->N;
    dat.num_faces = s->F;
    dat.dt = sub_dt;
    dat.gamma = 0.85f;
    dat.safe_radius = 0.5f * dat.gamma * sim.query_radius;
    dat.sphere_r = p->sphere_pos[3];
    dat.floor_y = p->floor_y;
    dat.num_capsules = s->capData.count;
    std::memcpy(dat.sphere_pos, p->sphere_pos, 16);
    std::memcpy(dat.box_pos, sim.box_pos, 16);
    std::memcpy(dat.box_half, sim.box_half, 16);
    std::memcpy(dat.box_rot0, sim.box_rot0, 16);
    std::memcpy(dat.box_rot1, sim.box_rot1, 16);
    std::memcpy(dat.box_rot2, sim.box_rot2, 16);
    std::memcpy(s->bDatParams.mapped, &dat, sizeof(DatParamsUBO));

    if (s->numRigidBodies > 0 && p->use_rigid_bodies) {
        RigidParamsUBO rp{};
        rp.num_verts = s->N;
        rp.num_bodies = s->numRigidBodies;
        rp.dt = sub_dt;
        rp.gravity = p->gravity;
        rp.contact_r = p->contact_r;
        rp.sdf_k = p->sdf_k;
        rp.friction = p->friction;
        rp.floor_y = p->floor_y;
        rp.restitution = 0.25f;
        rp.lin_damp = 0.35f;
        rp.ang_damp = 0.65f;
        rp.impulse_gain = 0.35f;
        std::memcpy(s->bRigidParams.mapped, &rp, sizeof(rp));
    }
    if (s->voxelSdfRes > 0 && p->use_voxel_sdf) {
        VoxelSdfParamsUBO vp{};
        vp.bmin[0] = s->voxelBmin[0]; vp.bmin[1] = s->voxelBmin[1]; vp.bmin[2] = s->voxelBmin[2]; vp.bmin[3] = 1.0f;
        vp.inv_size[0] = 1.0f / std::max(s->voxelBmax[0] - s->voxelBmin[0], 1e-5f);
        vp.inv_size[1] = 1.0f / std::max(s->voxelBmax[1] - s->voxelBmin[1], 1e-5f);
        vp.inv_size[2] = 1.0f / std::max(s->voxelBmax[2] - s->voxelBmin[2], 1e-5f);
        vp.inv_size[3] = sub_dt;
        vp.contact[0] = p->contact_r;
        vp.contact[1] = p->sdf_k;
        vp.contact[2] = p->friction;
        vp.contact[3] = float(s->N);
        std::memcpy(s->bVoxelParams.mapped, &vp, sizeof(vp));
    }
    if (p->enable_tear || p->enable_plastic) {
        TearParamsUBO tp{};
        tp.num_faces = s->F;
        tp.num_hinges = s->H;
        tp.enable_tear = p->enable_tear ? 1u : 0u;
        tp.enable_plastic = p->enable_plastic ? 1u : 0u;
        tp.yield_thresh = (p->yield_thresh > 0.0f) ? p->yield_thresh : 1.18f;
        tp.yield_rate   = (p->yield_rate > 0.0f)   ? p->yield_rate   : 0.22f;
        tp.tear_thresh  = (p->tear_thresh > 0.0f)  ? p->tear_thresh  : 1.55f;
        tp.min_dm_scale = (p->min_dm_scale > 0.0f) ? p->min_dm_scale : 0.25f;
        std::memcpy(s->bTearParams.mapped, &tp, sizeof(tp));
    }
    if (p->use_rods && (s->numRodSegs > 0 || s->numRodBends > 0)) {
        RodParamsUBO rdp{};
        rdp.num_segs = s->numRodSegs;
        rdp.num_bends = s->numRodBends;
        rdp.wind_drag[0] = p->wind[0];
        rdp.wind_drag[1] = p->wind[1];
        rdp.wind_drag[2] = p->wind[2];
        rdp.wind_drag[3] = p->rod_wind_drag;
        std::memcpy(s->bRodParams.mapped, &rdp, sizeof(rdp));
    }
}

static VkCommandBuffer prepareStep(TinyNedoVulkanSolver* s, const TinyNedoVulkanStepParams* p) {
    uint32_t substeps = std::max(p->substeps, 1u);
    uint32_t iters = std::max(p->iterations, 1u);
    float sub_dt = p->dt / float(substeps);
    int mode = resolveMode(s, p->mode);
    uint32_t flags = 0u;
    if (p->ee_enabled && s->E > 0) flags |= 1u;
    if (p->use_rigid_bodies && s->numRigidBodies > 0) flags |= 2u;
    if (p->use_voxel_sdf && s->voxelSdfRes > 0) flags |= 4u;
    if ((p->enable_tear || p->enable_plastic) && s->F > 0) flags |= 8u;
    if (p->use_rods && (s->numRodSegs > 0 || s->numRodBends > 0)) flags |= 16u;
    if (flags & 1u) ensureEE(s);

    fillStepUniforms(s, p, sub_dt);

    if (s->cachedSubsteps[mode] != substeps || s->cachedIters[mode] != iters || s->cachedFlags[mode] != flags) {
        recordStepCmd(s, mode, substeps, iters, flags);
    }
    return s->cmdStep[mode];
}

void tinynedo_vulkan_step_async(TinyNedoVulkanSolver* s, const TinyNedoVulkanStepParams* p) {
    VkCommandBuffer cmd = prepareStep(s, p);
    submitCommands(s, cmd, false, true);
}

double tinynedo_vulkan_wait_step(TinyNedoVulkanSolver* s) {
    waitPending(s);
    return s->lastStepMs;
}

double tinynedo_vulkan_step(TinyNedoVulkanSolver* s, const TinyNedoVulkanStepParams* p, double* out_wall_ms) {
    VkCommandBuffer cmd = prepareStep(s, p);
    auto start = std::chrono::steady_clock::now();
    submitCommands(s, cmd, true, true);
    if (out_wall_ms)
        *out_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return s->lastStepMs;
}

void tinynedo_vulkan_profile_step(TinyNedoVulkanSolver* s, const TinyNedoVulkanStepParams* p, TinyNedoVulkanProfile* out_prof) {
    std::memset(out_prof, 0, sizeof(*out_prof));
    uint32_t substeps = std::max(p->substeps, 1u);
    uint32_t iters = std::max(p->iterations, 1u);
    float sub_dt = p->dt / float(substeps);
    int mode = resolveMode(s, p->mode);
    uint32_t flags = 0u;
    if (p->ee_enabled && s->E > 0) flags |= 1u;
    if (p->use_rigid_bodies && s->numRigidBodies > 0) flags |= 2u;
    if (p->use_voxel_sdf && s->voxelSdfRes > 0) flags |= 4u;
    if ((p->enable_tear || p->enable_plastic) && s->F > 0) flags |= 8u;
    if (p->use_rods && (s->numRodSegs > 0 || s->numRodBends > 0)) flags |= 16u;
    if (flags & 1u) ensureEE(s);
    fillStepUniforms(s, p, sub_dt);

    // Allocate temporary query pool and command buffer
    uint32_t maxQ = 2 + substeps * (8 + iters * 24);
    VkQueryPool qp = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = maxQ;
    VK_CHECK(vkCreateQueryPool(s->dev, &qpci, nullptr, &qp));

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = s->cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(s->dev, &cbai, &cmd));

    struct Span { uint32_t q0, q1; double* dst; };
    std::vector<Span> spans;
    uint32_t qCur = 0;
    auto mark = [&](VkPipelineStageFlagBits stage) -> uint32_t {
        uint32_t id = qCur++;
        vkCmdWriteTimestamp(cmd, stage, qp, id);
        return id;
    };

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    vkCmdResetQueryPool(cmd, qp, 0, maxQ);
    uint32_t qStart = mark(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);

    uint32_t gV  = (s->N + 63u) / 64u;
    uint32_t gF  = (s->F + 63u) / 64u;
    uint32_t gH  = (s->H + 63u) / 64u;
    uint32_t gFH = (std::max(s->F, s->H) + 63u) / 64u;
    uint32_t gT  = (s->T + 63u) / 64u;
    uint32_t gVW = (s->N + 15u) / 16u;
    uint32_t gRod = (std::max(s->numRodSegs, s->numRodBends) + 63u) / 64u;
    NedoPC npc = nedoParams(s);

    uint32_t opPred = 0u, opAccept = 1u;
    uint32_t dtInit = 0u, dtVtPred = 1u, dtEePred = 2u, dtVtUpd = 3u, dtEeUpd = 4u;
    uint32_t rClear[4] = {0u, 0, 0, 0}, rCouple[4] = {1u, 0, 0, 0}, rProj[4] = {2u, 0, 0, 0}, rInt[4] = {3u, 0, 0, 0};
    uint32_t vGrad[4] = {0u, 0, 0, 0}, vProj[4] = {1u, 0, 0, 0};
    uint32_t tFace[4] = {0u, 0, 0, 0}, tHinge[4] = {1u, 0, 0, 0};
    RodPC rodGradPC{0u, s->numStrands, s->nodesPerStrand, 0u, {0, 0, 0, 0}};

    bool doEE    = ((flags & 1u) != 0u) && s->E > 0;
    bool doRigid = ((flags & 2u) != 0u) && s->numRigidBodies > 0;
    bool doVoxel = ((flags & 4u) != 0u) && s->voxelSdfRes > 0;
    bool doTear  = ((flags & 8u) != 0u) && s->F > 0;
    bool doRods  = ((flags & 16u) != 0u) && gRod > 0;

    for (uint32_t sub = 0; sub < substeps; ++sub) {
        uint32_t q0 = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        cmdDispatch(cmd, s->pPrepare, gV); cmdBarrier(cmd);
        uint32_t q1 = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        spans.push_back({q0, q1, &out_prof->prepare_pred_ms});

        if (s->F > 0) recordBroadphase(s, cmd, doEE);
        uint32_t q2 = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        spans.push_back({q1, q2, &out_prof->broadphase_ms});

        if (!s->fusedDatInit) {
            cmdDispatch(cmd, s->pDatTrunc, gV, &dtInit, sizeof(dtInit)); cmdBarrier(cmd);
        }
        if (s->F > 0) {
            cmdDispatchIndirect(cmd, s->pDatTrunc, s->bIndirect.buf, 0, &dtVtPred, sizeof(dtVtPred));
            if (doEE) cmdDispatchIndirect(cmd, s->pDatTrunc, s->bIndirect.buf, 16, &dtEePred, sizeof(dtEePred));
            cmdBarrier(cmd);
        }
        cmdDispatch(cmd, s->pDatOps, gV, &opPred, sizeof(opPred)); cmdBarrier(cmd);
        if (doRigid) { cmdDispatch(cmd, s->pRigid, gV, rProj, sizeof(rProj)); cmdBarrier(cmd); }
        if (doVoxel) { cmdDispatch(cmd, s->pVoxelSdf, gV, vProj, sizeof(vProj)); cmdBarrier(cmd); }
        uint32_t q3 = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        spans.push_back({q2, q3, &out_prof->prepare_pred_ms});

        for (uint32_t it = 0; it < iters; ++it) {
            uint32_t a = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            cmdDispatch(cmd, s->pVertexGrad, gV); cmdBarrier(cmd);
            uint32_t b = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            spans.push_back({a, b, &out_prof->vgrad_ms});

            if (gFH > 0) { cmdDispatch(cmd, s->pClothGrad, gFH); cmdBarrier(cmd); }
            if (gT > 0)  { cmdDispatch(cmd, s->pTetGrad, gT, &s->T, sizeof(uint32_t)); cmdBarrier(cmd); }
            if (doRods)  { cmdDispatch(cmd, s->pRod, gRod, &rodGradPC, sizeof(rodGradPC)); cmdBarrier(cmd); }
            uint32_t c = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            spans.push_back({b, c, &out_prof->cloth_tet_rod_ms});

            if (s->F > 0) {
                recordContactGrad(s, cmd, doEE);
                cmdBarrier(cmd);
            }
            if (doRigid) {
                uint32_t gRClr = (s->numRigidBodies * 8u + 63u) / 64u;
                cmdDispatch(cmd, s->pRigid, gRClr, rClear, sizeof(rClear)); cmdBarrier(cmd);
                cmdDispatch(cmd, s->pRigid, gV, rCouple, sizeof(rCouple)); cmdBarrier(cmd);
            }
            if (doVoxel) { cmdDispatch(cmd, s->pVoxelSdf, gV, vGrad, sizeof(vGrad)); cmdBarrier(cmd); }
            recordGradResolve(s, cmd); cmdBarrier(cmd);
            uint32_t d = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            spans.push_back({c, d, &out_prof->contact_grad_ms});

            // NeDO Forward broken down per stage
            cmdDispatch(cmd, s->pReduce, gV, &npc, sizeof(npc)); cmdBarrier(cmd);
            uint32_t e = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            spans.push_back({d, e, &out_prof->nedo_reduce_ms});

            recordEncode(s, cmd, mode, npc);
            cmdBarrier(cmd);
            uint32_t f = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            spans.push_back({e, f, &out_prof->nedo_encode_ms});

            cmdDispatch(cmd, s->pRestrict, gVW, &npc, sizeof(npc)); cmdBarrier(cmd);
            cmdDispatch(cmd, s->pCoarse1, s->C, &npc, sizeof(npc));
            if (s->hasSuper) {
                SuperPC sp0{s->C, s->S, 0u, 0u};
                cmdDispatch(cmd, s->pSuper, s->S, &sp0, sizeof(sp0));
            }
            cmdBarrier(cmd);
            uint32_t g1 = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            spans.push_back({f, g1, &out_prof->nedo_coarse_ms});

            if (s->hasSuper) {
                SuperPC sp1{s->C, s->S, 1u, 0u}, sp2{s->C, s->S, 2u, 0u},
                        sp3{s->C, s->S, 3u, 0u}, sp4{s->C, s->S, 4u, 0u};
                cmdDispatch(cmd, s->pSuper, s->C, &sp1, sizeof(sp1)); cmdBarrier(cmd);
                cmdDispatch(cmd, s->pSuper, s->S, &sp2, sizeof(sp2)); cmdBarrier(cmd);
                cmdDispatch(cmd, s->pSuper, s->S, &sp3, sizeof(sp3)); cmdBarrier(cmd);
                cmdDispatch(cmd, s->pSuper, s->C, &sp4, sizeof(sp4)); cmdBarrier(cmd);
            }
            uint32_t g2 = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            spans.push_back({g1, g2, &out_prof->nedo_super_ms});

            cmdDispatch(cmd, s->pCoarse2, s->C, &npc, sizeof(npc)); cmdBarrier(cmd);
            uint32_t h = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            spans.push_back({g2, h, &out_prof->nedo_coarse_ms});

            recordUpdate(s, cmd, mode, npc);
            cmdBarrier(cmd);
            uint32_t k = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            spans.push_back({h, k, &out_prof->nedo_update_ms});

            recordFinish(s, cmd, npc);
            uint32_t m = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            spans.push_back({k, m, &out_prof->nedo_finish_ms});

            if (!s->fusedDatInit) {
                cmdDispatch(cmd, s->pDatTrunc, gV, &dtInit, sizeof(dtInit)); cmdBarrier(cmd);
            }
            if (s->F > 0) {
                cmdDispatchIndirect(cmd, s->pDatTrunc, s->bIndirect.buf, 0, &dtVtUpd, sizeof(dtVtUpd));
                if (doEE) cmdDispatchIndirect(cmd, s->pDatTrunc, s->bIndirect.buf, 16, &dtEeUpd, sizeof(dtEeUpd));
                cmdBarrier(cmd);
            }
            cmdDispatch(cmd, s->pDatOps, gV, &opAccept, sizeof(opAccept)); cmdBarrier(cmd);
            if (doRigid) { cmdDispatch(cmd, s->pRigid, gV, rProj, sizeof(rProj)); cmdBarrier(cmd); }
            if (doVoxel) { cmdDispatch(cmd, s->pVoxelSdf, gV, vProj, sizeof(vProj)); cmdBarrier(cmd); }
            uint32_t n = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            spans.push_back({m, n, &out_prof->dat_accept_ms});
        }

        uint32_t qf0 = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        cmdDispatch(cmd, s->pFinishStep, gV); cmdBarrier(cmd);
        if (doRigid) {
            uint32_t gRInt = (s->numRigidBodies + 63u) / 64u;
            cmdDispatch(cmd, s->pRigid, gRInt, rInt, sizeof(rInt)); cmdBarrier(cmd);
        }
        if (doTear) {
            cmdDispatch(cmd, s->pTear, gF, tFace, sizeof(tFace)); cmdBarrier(cmd);
            if (gH > 0) { cmdDispatch(cmd, s->pTear, gH, tHinge, sizeof(tHinge)); cmdBarrier(cmd); }
        }
        uint32_t qf1 = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        spans.push_back({qf0, qf1, &out_prof->finish_step_ms});
    }

    uint32_t qEnd = mark(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    VK_CHECK(vkEndCommandBuffer(cmd));

    submitCommands(s, cmd);

    std::vector<uint64_t> ts(qCur, 0);
    VK_CHECK(vkGetQueryPoolResults(s->dev, qp, 0, qCur, qCur * sizeof(uint64_t), ts.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    double scale = double(s->timestampPeriodNs) * 1.0e-6;
    out_prof->total_ms = double(ts[qEnd] - ts[qStart]) * scale;
    for (const auto& sp : spans) {
        *(sp.dst) += double(ts[sp.q1] - ts[sp.q0]) * scale;
    }

    vkFreeCommandBuffers(s->dev, s->cmdPool, 1, &cmd);
    vkDestroyQueryPool(s->dev, qp, nullptr);
}

static uint64_t broadphaseBytes(const TinyNedoVulkanSolver* s) {
    uint64_t n = 0;
    for (const VkBuf* b : {&s->bVtTable, &s->bVtCells, &s->bVtElems, &s->bVtRank, &s->bVtQ,
                           &s->bEeTable, &s->bEeCells, &s->bEeElems, &s->bEeRank, &s->bEeQ,
                           &s->bBlockSums, &s->bBpPlaceholder, &s->bVtPairs, &s->bEePairs,
                           &s->bPairCounts, &s->bIndirect}) {
        n += b->size;
    }
    return n;
}

static void readPairStats(TinyNedoVulkanSolver* s, const VkBuf& table, uint32_t stateOffset,
                          uint32_t capacity, TinyNedoVulkanPairStats* out) {
    std::memset(out, 0, sizeof(*out));
    out->capacity = capacity;
    uint32_t st[BP_STATE_WORDS];
    readBuf(s, table, st, sizeof(st), VkDeviceSize(stateOffset) * 4u);
    out->max_total = st[BP_S_MAX_TOTAL];
    out->overflows = st[BP_S_OVERFLOWS];
    out->broadphases = st[BP_S_BROADPHASES];
    std::memcpy(&out->max_half_extent, &st[BP_S_MAX_H], 4);
    std::memcpy(&out->half_extent_limit, &st[BP_S_HLIM], 4);
    out->over_limit = st[BP_S_OVER_LIMIT];
}

void tinynedo_vulkan_read_broadphase_stats(TinyNedoVulkanSolver* s, TinyNedoVulkanBroadphaseStats* out) {
    std::memset(out, 0, sizeof(*out));
    if (!s) return;
    VK_CHECK(vkQueueWaitIdle(s->queue));
    out->table_size = s->hashTableSize;
    out->bytes = broadphaseBytes(s);
    readPairStats(s, s->bVtTable, 2u * s->hashTableSize, s->maxVtPairs, &out->vt);
    if (s->eeReady) readPairStats(s, s->bEeTable, 2u * s->hashTableSize, s->maxEePairs, &out->ee);
}

int tinynedo_vulkan_grow_broadphase(TinyNedoVulkanSolver* s) {
    if (!s) return 0;
    TinyNedoVulkanBroadphaseStats st;
    tinynedo_vulkan_read_broadphase_stats(s, &st);
    auto target = [&](const TinyNedoVulkanPairStats& p) -> uint32_t {
        if (p.overflows == 0 && double(p.max_total) <= BP_GROW_THRESHOLD * double(p.capacity)) return 0;
        uint64_t want = std::min<uint64_t>(s->maxPairsLimit, 2ull * p.max_total);
        return want > p.capacity ? uint32_t(want) : 0u;
    };
    bool grew = false;
    VkBufferUsageFlags SSBO = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (uint32_t vt = target(st.vt)) {
        destroyStorageBuf(s, s->bVtPairs);
        s->maxVtPairs = vt;
        s->bVtPairs = createBuf(s, VkDeviceSize(vt) * 8u, SSBO);
        grew = true;
    }
    if (s->eeReady) {
        if (uint32_t ee = target(st.ee)) {
            destroyStorageBuf(s, s->bEePairs);
            s->maxEePairs = ee;
            s->bEePairs = createBuf(s, VkDeviceSize(ee) * 8u, SSBO);
            grew = true;
        }
    }
    if (grew) bindBroadphaseBuffers(s);
    return grew ? 1 : 0;
}

void tinynedo_vulkan_eval_grad_only(TinyNedoVulkanSolver* s, const TinyNedoVulkanStepParams* p, float* grad_out) {
    float sub_dt = p->dt / float(std::max(p->substeps, 1u));
    fillStepUniforms(s, p, sub_dt);
    copyBuf(s, s->bCandidate, s->bPosCurr, s->N * 16);
    copyBuf(s, s->bInertial, s->bPosCurr, s->N * 16);

    submitCommands(s, s->cmdGradOnly);
    if (grad_out) readBuf(s, s->bGrad, grad_out, s->N * 16);
}

double tinynedo_vulkan_forward_only(
    TinyNedoVulkanSolver* s,
    const float* grad_in,
    const float* last_grad,
    const float* last_update,
    const float* log_scale_in,
    int mode,
    float* update_out,
    float* log_scale_out,
    double* out_wall_ms
) {
    mode = resolveMode(s, mode);
    if (grad_in) writeBuf(s, s->bGrad, grad_in, s->N * 16);
    if (last_grad) writeBuf(s, s->bLastGrad, last_grad, s->N * 16);
    if (last_update) writeBuf(s, s->bLastUpd, last_update, s->N * 16);
    if (log_scale_in) {
        float ls[8] = {log_scale_in[0], log_scale_in[1], log_scale_in[2], 0.0f, 0, 0, 0, 0};
        writeBuf(s, s->bLogScale, ls, sizeof(ls));
    }

    double gpuMs = submitAndTime(s, s->cmdFwd[mode], out_wall_ms);

    if (update_out) readBuf(s, s->bUpdOut, update_out, s->N * 16);
    if (log_scale_out) {
        float ls[8];
        readBuf(s, s->bLogScale, ls, sizeof(ls));
        log_scale_out[0] = ls[4];
        log_scale_out[1] = ls[5];
        log_scale_out[2] = ls[6];
    }
    return gpuMs;
}

static void selectPreferredMode(TinyNedoVulkanSolver* s, const float* pinned) {
    std::vector<int> modes{TINYNEDO_VK_MODE_REPO_GLSL450, TINYNEDO_VK_MODE_SCALAR_F16};
    if (s->hasCoopMat) modes.push_back(TINYNEDO_VK_MODE_COOPMAT);
    if (s->hasCoopMat2) modes.push_back(TINYNEDO_VK_MODE_COOPMAT2);
    std::vector<float> savedGrad(s->N * 4), grad(s->N * 4, 0.0f);
    readBuf(s, s->bGrad, savedGrad.data(), s->N * 16);
    float savedScale[8];
    readBuf(s, s->bLogScale, savedScale, sizeof(savedScale));
    for (uint32_t i = 0; i < s->N; ++i) {
        grad[i * 4] = std::sin(float(i) * 0.13f) * 2.5f;
        grad[i * 4 + 1] = std::cos(float(i) * 0.29f) * 2.5f;
        grad[i * 4 + 2] = std::sin(float(i) * 0.47f) * 2.5f;
        grad[i * 4 + 3] = pinned ? pinned[i] : 0.0f;
    }
    std::vector<float> reference(grad.size()), output(grad.size());
    float referenceScale[3], outputScale[3];
    tinynedo_vulkan_forward_only(s, grad.data(), nullptr, nullptr, savedScale,
        TINYNEDO_VK_MODE_SCALAR_F16, reference.data(), referenceScale, nullptr);
    std::vector<int> correctModes;
    for (int mode : modes) {
        tinynedo_vulkan_forward_only(s, grad.data(), nullptr, nullptr, savedScale,
            mode, output.data(), outputScale, nullptr);
        bool correct = true;
        for (size_t i = 0; i < output.size(); ++i)
            correct &= std::isfinite(output[i]) && std::isfinite(reference[i]) &&
                std::fabs(output[i] - reference[i]) < 1e-4f;
        for (int i = 0; i < 3; ++i)
            correct &= std::isfinite(outputScale[i]) && std::isfinite(referenceScale[i]) &&
                std::fabs(outputScale[i] - referenceScale[i]) < 1e-3f;
        if (correct) correctModes.push_back(mode);
        else std::fprintf(stderr, "%s failed backend calibration parity; excluded from Auto.\n",
            tinynedo_vulkan_mode_name(mode));
    }
    if (correctModes.empty()) {
        std::fprintf(stderr, "No numerically valid Vulkan backend during calibration.\n");
        std::abort();
    }
    std::vector<double> samples[TINYNEDO_VK_MODE_COUNT];
    for (int mode : correctModes)
        for (int w = 0; w < 3; ++w)
            tinynedo_vulkan_forward_only(s, nullptr, nullptr, nullptr, savedScale, mode, nullptr, nullptr, nullptr);
    for (size_t round = 0; round < 9; ++round) {
        for (size_t i = 0; i < correctModes.size(); ++i) {
            int mode = correctModes[(i + round) % correctModes.size()];
            samples[mode].push_back(tinynedo_vulkan_forward_only(s, nullptr, nullptr, nullptr,
                savedScale, mode, nullptr, nullptr, nullptr));
        }
    }
    double best = 1e30;
    std::printf("Backend selection (%s, N=%u):", s->deviceName.c_str(), s->N);
    for (int mode : correctModes) {
        auto& times = samples[mode];
        std::sort(times.begin(), times.end());
        double ms = times[times.size() / 2];
        std::printf(" %s=%.4fms", tinynedo_vulkan_mode_name(mode), ms);
        if (ms < best) { best = ms; s->preferredMode = mode; }
    }
    std::printf(" -> Auto=%s\n", tinynedo_vulkan_mode_name(s->preferredMode));
    writeBuf(s, s->bGrad, savedGrad.data(), s->N * 16);
    writeBuf(s, s->bLogScale, savedScale, sizeof(savedScale));
}

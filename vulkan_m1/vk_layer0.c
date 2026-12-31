#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sched.h>
#include <time.h>
#include "vk_layer0.h"
#include "sg_lane_check_spv.h"
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <signal.h>
#include <pthread.h>

#define MAX_BUFS 4096
#define MAX_SETS 8192
#define MAX_PIPES 96
#define MAX_SLABS 64
#define MAX_ARRAY 32
#define SLAB_BYTES (256ull * 1024ull * 1024ull)

typedef struct {
    VkDeviceMemory memory;
    uint8_t *mapped;
    VkDeviceSize size;
    VkDeviceSize used;
    uint32_t mem_type;
} VkSlab;

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory; // non-null only for dedicated allocations
    void *mapped;
    VkDeviceSize size;
    int32_t fallback_id;   // >= 0 when released/placeholder
} VkBuf;

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    uint32_t bindings;
    uint32_t pc_bytes;
    uint32_t array_mask;
    uint32_t array_count;
} VkPipe;

typedef struct {
    uint32_t count;
    int32_t buf_ids[16];
    uint64_t offsets[16];
    uint64_t ranges[16];
} VkSetMeta;

typedef struct {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    VkQueue queue;
    uint32_t family;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkCommandBuffer cmd2;
    VkCommandBuffer cur_cmd;
    VkCommandBuffer static_cmds[42];
    VkFence fence;
    VkQueryPool qpool;
    float ts_period;
    uint64_t max_ssbo;
    VkDescriptorPool desc_pool;
    VkPipe pipes[MAX_PIPES];
    uint32_t pipe_count;
    VkSlab slabs[MAX_SLABS];
    uint32_t slab_count;
    VkBuf bufs[MAX_BUFS];
    uint32_t buf_count;
    VkDescriptorSet sets[MAX_SETS];
    VkSetMeta *set_meta;
    uint32_t set_count;
} VkCtx;
static void sub_setup(VkCtx *c);

static void drop_buf(VkCtx *c, VkBuf *b) {
    if (b->memory && b->mapped) vkUnmapMemory(c->device, b->memory);
    if (b->buffer) vkDestroyBuffer(c->device, b->buffer, NULL);
    if (b->memory) vkFreeMemory(c->device, b->memory, NULL);
    memset(b, 0, sizeof(*b));
}

void tf_vk_l0_close(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return;
    if (c->device) {
        vkDeviceWaitIdle(c->device);
        for (uint32_t i = 0; i < c->buf_count; ++i) drop_buf(c, &c->bufs[i]);
        for (uint32_t i = 0; i < c->slab_count; ++i) {
            if (c->slabs[i].mapped) vkUnmapMemory(c->device, c->slabs[i].memory);
            if (c->slabs[i].memory) vkFreeMemory(c->device, c->slabs[i].memory, NULL);
        }
        if (c->qpool) vkDestroyQueryPool(c->device, c->qpool, NULL);
    if (c->fence) vkDestroyFence(c->device, c->fence, NULL);
        if (c->cmd_pool) vkDestroyCommandPool(c->device, c->cmd_pool, NULL);
        if (c->desc_pool) vkDestroyDescriptorPool(c->device, c->desc_pool, NULL);
        for (uint32_t i = 0; i < c->pipe_count; ++i) {
            if (c->pipes[i].pipe) vkDestroyPipeline(c->device, c->pipes[i].pipe, NULL);
            if (c->pipes[i].pl) vkDestroyPipelineLayout(c->device, c->pipes[i].pl, NULL);
            if (c->pipes[i].dsl) vkDestroyDescriptorSetLayout(c->device, c->pipes[i].dsl, NULL);
        }
        vkDestroyDevice(c->device, NULL);
    }
    if (c->instance) vkDestroyInstance(c->instance, NULL);
    free(c->set_meta);
    free(c);
}

#define CHECK(expr) do { VkResult _r = (expr); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "VK_L0_ERR line=%d res=%d\n", __LINE__, (int)_r); goto fail; } } while (0)

static uint64_t ssbo_limit(const VkPhysicalDeviceLimits *lim) {
    uint64_t v = lim->maxStorageBufferRange;
    const char *e = getenv("TF_VK_SSBO_MAX_MB");
    uint64_t mb = e ? strtoull(e, NULL, 10) : 0;
    return mb > 0 && (mb << 20) < v ? mb << 20 : v;
}

int32_t tf_vk_l0_probe_limits(uint64_t *max_range, uint64_t *offset_align) {
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) return -1;
    VkPhysicalDevice dev = VK_NULL_HANDLE;
    uint32_t n = 1;
    VkResult r = vkEnumeratePhysicalDevices(inst, &n, &dev);
    int32_t rc = -1;
    if ((r == VK_SUCCESS || r == VK_INCOMPLETE) && n > 0) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(dev, &p);
        *max_range = ssbo_limit(&p.limits);
        *offset_align = p.limits.minStorageBufferOffsetAlignment;
        rc = 0;
    }
    vkDestroyInstance(inst, NULL);
    return rc;
}

static int tf_vk_l0_check_subgroup_lanes(VkCtx *c, const char *dev_name, uint32_t prop_sg) {
    const uint32_t sizes[4] = { 32u, 64u, 128u, 256u };
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint32_t *mapped = NULL;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkShaderModule sm = VK_NULL_HANDLE;
    int ok = 0;

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = 16,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    };
    if (vkCreateBuffer(c->device, &bci, NULL, &buf) != VK_SUCCESS) goto done;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->device, buf, &mr);
    uint32_t mem_idx = UINT32_MAX;
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
        if ((mr.memoryTypeBits & (1u << i)) && (c->mem_props.memoryTypes[i].propertyFlags & want) == want) {
            mem_idx = i;
            break;
        }
    }
    if (mem_idx == UINT32_MAX) goto done;
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mem_idx,
    };
    if (vkAllocateMemory(c->device, &mai, NULL, &mem) != VK_SUCCESS) goto done;
    if (vkBindBufferMemory(c->device, buf, mem, 0) != VK_SUCCESS) goto done;
    if (vkMapMemory(c->device, mem, 0, 16, 0, (void **)&mapped) != VK_SUCCESS) goto done;

    VkDescriptorSetLayoutBinding b0 = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &b0,
    };
    if (vkCreateDescriptorSetLayout(c->device, &dslci, NULL, &dsl) != VK_SUCCESS) goto done;
    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    if (vkCreateDescriptorPool(c->device, &dpci, NULL, &dpool) != VK_SUCCESS) goto done;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    if (vkAllocateDescriptorSets(c->device, &dsai, &dset) != VK_SUCCESS) goto done;
    VkDescriptorBufferInfo dbi = { .buffer = buf, .offset = 0, .range = 16 };
    VkWriteDescriptorSet wds = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &dbi,
    };
    vkUpdateDescriptorSets(c->device, 1, &wds, 0, NULL);

    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
    };
    if (vkCreatePipelineLayout(c->device, &plci, NULL, &pl) != VK_SUCCESS) goto done;
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(k_sg_lane_check_spv),
        .pCode = k_sg_lane_check_spv,
    };
    if (vkCreateShaderModule(c->device, &smci, NULL, &sm) != VK_SUCCESS) goto done;

    uint32_t obs_sg[4] = {0, 0, 0, 0};
    uint32_t fails[4] = {0, 0, 0, 0};
    uint32_t first_idx[4] = {0, 0, 0, 0};
    uint32_t first_lid[4] = {0, 0, 0, 0};
    int any_fail = 0;

    for (int i = 0; i < 4; ++i) {
        uint32_t wg_sz = sizes[i];
        VkSpecializationMapEntry sme = { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) };
        VkSpecializationInfo si = {
            .mapEntryCount = 1,
            .pMapEntries = &sme,
            .dataSize = sizeof(uint32_t),
            .pData = &wg_sz,
        };
        VkComputePipelineCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = sm,
                .pName = "main",
                .pSpecializationInfo = &si,
            },
            .layout = pl,
        };
        VkPipeline pipe = VK_NULL_HANDLE;
        if (vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe) != VK_SUCCESS) goto done;

        mapped[0] = 0; mapped[1] = 0; mapped[2] = 0; mapped[3] = 0;
        vkResetCommandBuffer(c->cmd, 0);
        VkCommandBufferBeginInfo cbbi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkBeginCommandBuffer(c->cmd, &cbbi) != VK_SUCCESS) { vkDestroyPipeline(c->device, pipe, NULL); goto done; }
        vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, NULL);
        vkCmdDispatch(c->cmd, 1, 1, 1);
        VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
        if (vkEndCommandBuffer(c->cmd) != VK_SUCCESS) { vkDestroyPipeline(c->device, pipe, NULL); goto done; }

        vkResetFences(c->device, 1, &c->fence);
        VkSubmitInfo sub = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &c->cmd,
        };
        VkResult sr = vkQueueSubmit(c->queue, 1, &sub, c->fence);
        if (sr == VK_SUCCESS) sr = vkWaitForFences(c->device, 1, &c->fence, VK_TRUE, UINT64_MAX);
        vkDestroyPipeline(c->device, pipe, NULL);
        if (sr != VK_SUCCESS) goto done;

        fails[i] = mapped[0];
        obs_sg[i] = mapped[1];
        first_idx[i] = mapped[2];
        first_lid[i] = mapped[3];
        if (fails[i] != 0u || obs_sg[i] < 16u) any_fail = 1;
    }

    fprintf(stderr, "VK_SG_LANE_CHECK device=\"%s\" prop_sg=%u "
            "sz32=%s(sg=%u) sz64=%s(sg=%u) sz128=%s(sg=%u) sz256=%s(sg=%u)\n",
            dev_name, prop_sg,
            (fails[0] == 0u && obs_sg[0] >= 16u) ? "ok" : "FAIL", obs_sg[0],
            (fails[1] == 0u && obs_sg[1] >= 16u) ? "ok" : "FAIL", obs_sg[1],
            (fails[2] == 0u && obs_sg[2] >= 16u) ? "ok" : "FAIL", obs_sg[2],
            (fails[3] == 0u && obs_sg[3] >= 16u) ? "ok" : "FAIL", obs_sg[3]);
    if (any_fail) {
        for (int i = 0; i < 4; ++i) {
            if (fails[i] != 0u || obs_sg[i] < 16u) {
                fprintf(stderr, "VK_UNSUPPORTED: subgroup lane check failed for local_size_x=%u "
                        "(fails=%u observed_sg=%u first_idx=%u first_sg_id=%u device=\"%s\")\n",
                        sizes[i], fails[i], obs_sg[i], first_idx[i], first_lid[i], dev_name);
            }
        }
        goto done;
    }
    ok = 1;

done:
    if (sm) vkDestroyShaderModule(c->device, sm, NULL);
    if (pl) vkDestroyPipelineLayout(c->device, pl, NULL);
    if (dpool) vkDestroyDescriptorPool(c->device, dpool, NULL);
    if (dsl) vkDestroyDescriptorSetLayout(c->device, dsl, NULL);
    if (mapped) vkUnmapMemory(c->device, mem);
    if (buf) vkDestroyBuffer(c->device, buf, NULL);
    if (mem) vkFreeMemory(c->device, mem, NULL);
    return ok ? 0 : -1;
}

void *tf_vk_l0_open(const TfVkSpv *pipes, uint32_t pipe_count) {
    return tf_vk_l0_open_arrays(pipes, pipe_count, NULL, 1);
}

void *tf_vk_l0_open_arrays(const TfVkSpv *pipes, uint32_t pipe_count, const uint32_t *array_masks, uint32_t array_count) {
    if (!pipes || pipe_count == 0 || pipe_count > MAX_PIPES) return NULL;
    VkCtx *c = (VkCtx *)calloc(1, sizeof(VkCtx));
    if (!c) return NULL;
    c->set_meta = (VkSetMeta *)calloc(MAX_SETS, sizeof(VkSetMeta));
    if (!c->set_meta) { free(c); return NULL; }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "TensorFold Fold8 Vulkan M1",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    CHECK(vkCreateInstance(&ici, NULL, &c->instance));

    uint32_t ndev = 0;
    CHECK(vkEnumeratePhysicalDevices(c->instance, &ndev, NULL));
    if (ndev == 0) goto fail;
    VkPhysicalDevice devs[16];
    if (ndev > 16) ndev = 16;
    CHECK(vkEnumeratePhysicalDevices(c->instance, &ndev, devs));
    c->phys = devs[0];

    VkPhysicalDeviceSubgroupProperties sg = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    VkPhysicalDeviceProperties2 props2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sg };
    vkGetPhysicalDeviceProperties2(c->phys, &props2);

    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceVulkan11Features f11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12 };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11 };
    vkGetPhysicalDeviceFeatures2(c->phys, &f2);
    vkGetPhysicalDeviceMemoryProperties(c->phys, &c->mem_props);

    c->ts_period = props2.properties.limits.timestampPeriod;
    c->max_ssbo = ssbo_limit(&props2.properties.limits);
    fprintf(stderr, "VK_CAPS device=\"%s\" api=%u.%u.%u subgroup=%u sg_ops=0x%x "
            "s8=%u s16=%u f16=%u i8=%u bda=%u timeline=%u max_ssbo=%u max_shm=%u\n",
            props2.properties.deviceName,
            VK_VERSION_MAJOR(props2.properties.apiVersion),
            VK_VERSION_MINOR(props2.properties.apiVersion),
            VK_VERSION_PATCH(props2.properties.apiVersion),
            sg.subgroupSize, sg.supportedOperations,
            f12.storageBuffer8BitAccess, f11.storageBuffer16BitAccess,
            f12.shaderFloat16, f12.shaderInt8,
            f12.bufferDeviceAddress, f12.timelineSemaphore,
            props2.properties.limits.maxStorageBufferRange,
            props2.properties.limits.maxComputeSharedMemorySize);
    for (uint32_t i = 0; i < c->mem_props.memoryHeapCount; ++i) {
        fprintf(stderr, "VK_HEAP idx=%u mb=%.1f flags=0x%x\n",
                i, (double)c->mem_props.memoryHeaps[i].size / (1024.0 * 1024.0),
                c->mem_props.memoryHeaps[i].flags);
    }

    /* Array bindings need dynamic indexing and many more storage buffers: fail here, not with wrong answers. */
    uint32_t array_sets_room = 0;
    if (array_masks) {
        const VkPhysicalDeviceLimits *lim = &props2.properties.limits;
        uint32_t need = 0;
        for (uint32_t i = 0; i < pipe_count; ++i) {
            uint32_t cnt = 0;
            for (uint32_t j = 0; j < pipes[i].binding_count; ++j) cnt += ((array_masks[i] >> j) & 1u) ? array_count : 1u;
            if (cnt > need) need = cnt;
        }
        fprintf(stderr, "VK_LIMITS stage_ssbo=%u set_ssbo=%u stage_res=%u ssbo_dyn_index=%u need_ssbo=%u\n",
                lim->maxPerStageDescriptorStorageBuffers, lim->maxDescriptorSetStorageBuffers,
                lim->maxPerStageResources, f2.features.shaderStorageBufferArrayDynamicIndexing, need);
        if (array_count == 0 || array_count > MAX_ARRAY || !f2.features.shaderStorageBufferArrayDynamicIndexing ||
            need > lim->maxPerStageDescriptorStorageBuffers || need > lim->maxDescriptorSetStorageBuffers ||
            need > lim->maxPerStageResources) {
            fprintf(stderr, "VK_L0_ERR the device cannot bind the weights in parts\n");
            goto fail;
        }
        array_sets_room = 32 * 2 * array_count;
    }

    if (sg.subgroupSize < 16u) {
        fprintf(stderr, "VK_UNSUPPORTED: subgroup size %u < 16 (device=\"%s\")\n",
                sg.subgroupSize, props2.properties.deviceName);
        goto fail;
    }
    if ((sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) == 0u ||
        (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0u) {
        fprintf(stderr, "VK_UNSUPPORTED: compute subgroup shuffle not supported "
                "(sg_ops=0x%x stages=0x%x device=\"%s\")\n",
                sg.supportedOperations, sg.supportedStages, props2.properties.deviceName);
        goto fail;
    }

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, NULL);
    VkQueueFamilyProperties qprops[64];
    if (nq > 64) nq = 64;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, qprops);
    c->family = nq;
    for (uint32_t i = 0; i < nq; ++i) {
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { c->family = i; break; }
    }
    if (c->family == nq) goto fail;

    VkPhysicalDeviceVulkan12Features en12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .storageBuffer8BitAccess = f12.storageBuffer8BitAccess,
        .uniformAndStorageBuffer8BitAccess = f12.uniformAndStorageBuffer8BitAccess,
        .shaderInt8 = f12.shaderInt8,
        .shaderFloat16 = f12.shaderFloat16,
        .timelineSemaphore = f12.timelineSemaphore,
        .bufferDeviceAddress = f12.bufferDeviceAddress,
    };
    VkPhysicalDeviceVulkan11Features en11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &en12,
        .storageBuffer16BitAccess = f11.storageBuffer16BitAccess,
        .uniformAndStorageBuffer16BitAccess = f11.uniformAndStorageBuffer16BitAccess,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = c->family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkPhysicalDeviceFeatures en10 = { .shaderStorageBufferArrayDynamicIndexing = VK_TRUE };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &en11,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .pEnabledFeatures = array_masks ? &en10 : NULL,
    };
    CHECK(vkCreateDevice(c->phys, &dci, NULL, &c->device));
    vkGetDeviceQueue(c->device, c->family, 0, &c->queue);

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, MAX_SETS * 8 + array_sets_room };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = MAX_SETS,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    CHECK(vkCreateDescriptorPool(c->device, &dpci, NULL, &c->desc_pool));

    c->pipe_count = pipe_count;
    for (uint32_t i = 0; i < pipe_count; ++i) {
        VkDescriptorSetLayoutBinding b[16];
        for (uint32_t j = 0; j < pipes[i].binding_count; ++j) {
            b[j] = (VkDescriptorSetLayoutBinding){
                .binding = j,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = array_masks && ((array_masks[i] >> j) & 1u) ? array_count : 1u,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            };
        }
        VkDescriptorSetLayoutCreateInfo dslci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = pipes[i].binding_count,
            .pBindings = b,
        };
        CHECK(vkCreateDescriptorSetLayout(c->device, &dslci, NULL, &c->pipes[i].dsl));
        VkPushConstantRange pcr = {
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset = 0,
            .size = pipes[i].pc_bytes,
        };
        VkPipelineLayoutCreateInfo plci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &c->pipes[i].dsl,
            .pushConstantRangeCount = pipes[i].pc_bytes > 0 ? 1u : 0u,
            .pPushConstantRanges = pipes[i].pc_bytes > 0 ? &pcr : NULL,
        };
        CHECK(vkCreatePipelineLayout(c->device, &plci, NULL, &c->pipes[i].pl));

        VkShaderModuleCreateInfo smci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = pipes[i].byte_len,
            .pCode = pipes[i].words,
        };
        VkShaderModule sm = VK_NULL_HANDLE;
        CHECK(vkCreateShaderModule(c->device, &smci, NULL, &sm));
        VkComputePipelineCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = sm,
                .pName = "main",
            },
            .layout = c->pipes[i].pl,
        };
        VkResult pr = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &cpci, NULL, &c->pipes[i].pipe);
        vkDestroyShaderModule(c->device, sm, NULL);
        CHECK(pr);
        c->pipes[i].bindings = pipes[i].binding_count;
        c->pipes[i].pc_bytes = pipes[i].pc_bytes;
        c->pipes[i].array_mask = array_masks ? array_masks[i] : 0;
        c->pipes[i].array_count = array_masks ? array_count : 1;
    }

    VkCommandPoolCreateInfo cci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = c->family,
    };
    CHECK(vkCreateCommandPool(c->device, &cci, NULL, &c->cmd_pool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 2,
    };
    VkCommandBuffer cbs[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    CHECK(vkAllocateCommandBuffers(c->device, &cbai, cbs));
    c->cmd = cbs[0];
    c->cmd2 = cbs[1];
    c->cur_cmd = c->cmd;
    VkCommandBufferAllocateInfo scbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 42,
    };
    CHECK(vkAllocateCommandBuffers(c->device, &scbai, c->static_cmds));
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    CHECK(vkCreateFence(c->device, &fci, NULL, &c->fence));
    if (tf_vk_l0_check_subgroup_lanes(c, props2.properties.deviceName, sg.subgroupSize) != 0) goto fail;
    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 16,
    };
    vkCreateQueryPool(c->device, &qpci, NULL, &c->qpool);
    sub_setup(c);
    return c;

fail:
    tf_vk_l0_close(c);
    return NULL;
}

static int alloc_dedicated_into(VkCtx *c, size_t bytes, VkBuf *out) {
    VkBuf nb = {0};
    nb.fallback_id = -1;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    };
    if (vkCreateBuffer(c->device, &bci, NULL, &nb.buffer) != VK_SUCCESS) return -1;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->device, nb.buffer, &mr);
    uint32_t idx = UINT32_MAX;
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
        if ((mr.memoryTypeBits & (1u << i)) &&
            ((c->mem_props.memoryTypes[i].propertyFlags & (want | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) == (want | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) {
            idx = i; break;
        }
    }
    if (idx == UINT32_MAX) {
        for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
            if ((mr.memoryTypeBits & (1u << i)) &&
                ((c->mem_props.memoryTypes[i].propertyFlags & want) == want)) {
                idx = i; break;
            }
        }
    }
    if (idx == UINT32_MAX) { drop_buf(c, &nb); return -1; }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = idx,
    };
    if (vkAllocateMemory(c->device, &mai, NULL, &nb.memory) != VK_SUCCESS) { drop_buf(c, &nb); return -1; }
    if (vkBindBufferMemory(c->device, nb.buffer, nb.memory, 0) != VK_SUCCESS) { drop_buf(c, &nb); return -1; }
    if (vkMapMemory(c->device, nb.memory, 0, bytes, 0, &nb.mapped) != VK_SUCCESS) { drop_buf(c, &nb); return -1; }
    nb.size = bytes;
    *out = nb;
    return 0;
}

int32_t tf_vk_l0_alloc_dedicated(void *opaque, size_t bytes, void **out_mapped) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || c->buf_count >= MAX_BUFS || bytes == 0) return -1;
    VkBuf b;
    if (alloc_dedicated_into(c, bytes, &b) != 0) return -1;
    int32_t id = (int32_t)c->buf_count++;
    c->bufs[id] = b;
    if (out_mapped) *out_mapped = b.mapped;
    return id;
}

int32_t tf_vk_l0_alloc_placeholder(void *opaque, size_t bytes, int32_t fallback_buf_id) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || c->buf_count >= MAX_BUFS || bytes == 0) return -1;
    if (fallback_buf_id < 0 || (uint32_t)fallback_buf_id >= c->buf_count || !c->bufs[fallback_buf_id].buffer) return -1;
    VkBuf b = {0};
    b.size = bytes;
    b.fallback_id = fallback_buf_id;
    int32_t id = (int32_t)c->buf_count++;
    c->bufs[id] = b;
    return id;
}

int32_t tf_vk_l0_alloc(void *opaque, size_t bytes, void **out_mapped) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || c->buf_count >= MAX_BUFS || bytes == 0) return -1;
    VkBuf b = {0};
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    };
    if (vkCreateBuffer(c->device, &bci, NULL, &b.buffer) != VK_SUCCESS) return -1;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->device, b.buffer, &mr);
    uint32_t idx = UINT32_MAX;
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    /* Prefer DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (unified Adreno RAM). */
    for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
        if ((mr.memoryTypeBits & (1u << i)) &&
            ((c->mem_props.memoryTypes[i].propertyFlags & (want | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) == (want | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) {
            idx = i; break;
        }
    }
    if (idx == UINT32_MAX) {
        for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
            if ((mr.memoryTypeBits & (1u << i)) &&
                ((c->mem_props.memoryTypes[i].propertyFlags & want) == want)) {
                idx = i; break;
            }
        }
    }
    if (idx == UINT32_MAX) { drop_buf(c, &b); return -1; }
    if (mr.size < SLAB_BYTES) {
        VkDeviceSize align = mr.alignment < 256 ? 256 : mr.alignment;
        int32_t sidx = -1;
        for (uint32_t s = 0; s < c->slab_count; ++s) {
            if (c->slabs[s].mem_type != idx) continue;
            VkDeviceSize off = (c->slabs[s].used + align - 1) & ~(align - 1);
            if (off + mr.size <= c->slabs[s].size) { sidx = (int32_t)s; break; }
        }
        if (sidx < 0) {
            if (c->slab_count >= MAX_SLABS) { drop_buf(c, &b); return -1; }
            VkSlab sl = {0};
            sl.size = SLAB_BYTES;
            sl.mem_type = idx;
            VkMemoryAllocateInfo mai = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .allocationSize = sl.size,
                .memoryTypeIndex = idx,
            };
            if (vkAllocateMemory(c->device, &mai, NULL, &sl.memory) != VK_SUCCESS) { drop_buf(c, &b); return -1; }
            if (vkMapMemory(c->device, sl.memory, 0, sl.size, 0, (void **)&sl.mapped) != VK_SUCCESS) {
                vkFreeMemory(c->device, sl.memory, NULL);
                drop_buf(c, &b);
                return -1;
            }
            sidx = (int32_t)c->slab_count++;
            c->slabs[sidx] = sl;
        }
        VkSlab *sl = &c->slabs[sidx];
        VkDeviceSize off = (sl->used + align - 1) & ~(align - 1);
        if (vkBindBufferMemory(c->device, b.buffer, sl->memory, off) != VK_SUCCESS) { drop_buf(c, &b); return -1; }
        b.mapped = sl->mapped + off;
        b.memory = VK_NULL_HANDLE;
        sl->used = off + mr.size;
    } else {
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = mr.size,
            .memoryTypeIndex = idx,
        };
        if (vkAllocateMemory(c->device, &mai, NULL, &b.memory) != VK_SUCCESS) { drop_buf(c, &b); return -1; }
        if (vkBindBufferMemory(c->device, b.buffer, b.memory, 0) != VK_SUCCESS) { drop_buf(c, &b); return -1; }
        if (vkMapMemory(c->device, b.memory, 0, bytes, 0, &b.mapped) != VK_SUCCESS) { drop_buf(c, &b); return -1; }
    }
    b.size = bytes;
    b.fallback_id = -1;
    int32_t id = (int32_t)c->buf_count++;
    c->bufs[id] = b;
    if (out_mapped) *out_mapped = b.mapped;
    return id;
}

static void warn_range(const VkCtx *c, uint32_t pipe_id, uint32_t binding, int32_t bid, uint64_t rng) {
    if (rng > c->max_ssbo)
        fprintf(stderr, "VK_WARN binding over maxStorageBufferRange: pipe=%u binding=%u buf=%d mb=%.1f limit_mb=%.1f\n",
                pipe_id, binding, bid, rng / 1048576.0, c->max_ssbo / 1048576.0);
}

int32_t tf_vk_l0_make_set_ranged(void *opaque, uint32_t pipe_id, const int32_t *buf_ids,
                                 const uint64_t *offsets, const uint64_t *ranges, uint32_t count) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || pipe_id >= c->pipe_count || c->set_count >= MAX_SETS || count != c->pipes[pipe_id].bindings) return -1;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = c->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &c->pipes[pipe_id].dsl,
    };
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(c->device, &dsai, &ds) != VK_SUCCESS) return -1;
    VkDescriptorBufferInfo infos[16];
    VkWriteDescriptorSet writes[16];
    uint32_t nw = 0;
    for (uint32_t i = 0; i < count; ++i) {
        int32_t bid = buf_ids[i];
        if (bid < 0 || (uint32_t)bid >= c->buf_count) return -1;
        uint64_t off = offsets ? offsets[i] : 0;
        uint64_t rng = (ranges && ranges[i] > 0) ? ranges[i] : (c->bufs[bid].size - off);
        if ((c->pipes[pipe_id].array_mask >> i) & 1u) continue; /* tf_vk_l0_set_array fills it */
        VkBuffer use_buf = c->bufs[bid].buffer;
        uint64_t use_off = off;
        uint64_t use_rng = rng;
        if (!use_buf) {
            int32_t fb = c->bufs[bid].fallback_id;
            if (fb < 0 || (uint32_t)fb >= c->buf_count || !c->bufs[fb].buffer) return -1;
            use_buf = c->bufs[fb].buffer;
            use_off = 0;
            use_rng = c->bufs[fb].size;
        }
        warn_range(c, pipe_id, i, bid, use_rng);
        infos[i] = (VkDescriptorBufferInfo){ use_buf, use_off, use_rng };
        writes[nw++] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ds,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &infos[i],
        };
    }
    vkUpdateDescriptorSets(c->device, nw, writes, 0, NULL);
    int32_t sid = (int32_t)c->set_count++;
    c->sets[sid] = ds;
    if (c->set_meta) {
        VkSetMeta *sm = &c->set_meta[sid];
        sm->count = count;
        for (uint32_t i = 0; i < count; ++i) {
            if ((c->pipes[pipe_id].array_mask >> i) & 1u) {
                sm->buf_ids[i] = -1;
                sm->offsets[i] = 0;
                sm->ranges[i] = 0;
            } else {
                int32_t bid = buf_ids[i];
                uint64_t off = offsets ? offsets[i] : 0;
                uint64_t rng = (ranges && ranges[i] > 0) ? ranges[i] : (c->bufs[bid].size - off);
                sm->buf_ids[i] = bid;
                sm->offsets[i] = off;
                sm->ranges[i] = rng;
            }
        }
    }
    return sid;
}

static void rewrite_sets_for_buf(VkCtx *c, int32_t target_bid, VkBuffer new_buf, uint64_t fallback_range) {
    if (!c || !c->set_meta) return;
    for (uint32_t sid = 0; sid < c->set_count; ++sid) {
        const VkSetMeta *sm = &c->set_meta[sid];
        VkDescriptorBufferInfo infos[16];
        VkWriteDescriptorSet writes[16];
        uint32_t nw = 0;
        for (uint32_t i = 0; i < sm->count; ++i) {
            if (sm->buf_ids[i] != target_bid) continue;
            uint64_t off = fallback_range ? 0 : sm->offsets[i];
            uint64_t rng = fallback_range ? fallback_range : sm->ranges[i];
            infos[nw] = (VkDescriptorBufferInfo){ new_buf, off, rng };
            writes[nw] = (VkWriteDescriptorSet){
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = c->sets[sid],
                .dstBinding = i,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .pBufferInfo = &infos[nw],
            };
            nw++;
        }
        if (nw > 0) vkUpdateDescriptorSets(c->device, nw, writes, 0, NULL);
    }
}

int tf_vk_l0_release_buf(void *opaque, int32_t buf_id, int32_t fallback_buf_id) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || buf_id < 0 || (uint32_t)buf_id >= c->buf_count) return -1;
    if (fallback_buf_id < 0 || (uint32_t)fallback_buf_id >= c->buf_count || fallback_buf_id == buf_id) return -1;
    VkBuf *b = &c->bufs[buf_id];
    VkBuf *fb = &c->bufs[fallback_buf_id];
    if (!fb->buffer || fb->size == 0) return -1;
    if (!b->buffer) { b->fallback_id = fallback_buf_id; return 0; } /* already released */
    if (!b->memory) return -1; /* only dedicated allocations can be freed to OS */
    VkDeviceSize orig_size = b->size;
    rewrite_sets_for_buf(c, buf_id, fb->buffer, fb->size);
    drop_buf(c, b);
    b->size = orig_size;
    b->fallback_id = fallback_buf_id;
    return 0;
}

int tf_vk_l0_restore_buf(void *opaque, int32_t buf_id, void **out_mapped) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || buf_id < 0 || (uint32_t)buf_id >= c->buf_count) return -1;
    VkBuf *b = &c->bufs[buf_id];
    if (b->buffer) {
        if (out_mapped) *out_mapped = b->mapped;
        return 0;
    }
    if (b->size == 0) return -1;
    VkBuf nb;
    if (alloc_dedicated_into(c, (size_t)b->size, &nb) != 0) return -1;
    *b = nb;
    rewrite_sets_for_buf(c, buf_id, b->buffer, 0);
    if (out_mapped) *out_mapped = b->mapped;
    return 0;
}

int tf_vk_l0_resize_buf(void *opaque, int32_t buf_id, size_t new_bytes, size_t copy_bytes, void **out_mapped) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || buf_id < 0 || (uint32_t)buf_id >= c->buf_count || new_bytes == 0) return -1;
    VkBuf *b = &c->bufs[buf_id];
    if (!b->buffer || !b->memory || !b->mapped) return -1;
    if (copy_bytes > new_bytes || copy_bytes > (size_t)b->size) return -1;
    if ((size_t)b->size == new_bytes) {
        if (out_mapped) *out_mapped = b->mapped;
        return 0;
    }
    VkBuf nb;
    if (alloc_dedicated_into(c, new_bytes, &nb) != 0) return -1;
    if (copy_bytes > 0) memcpy(nb.mapped, b->mapped, copy_bytes);
    if (c->set_meta) {
        for (uint32_t sid = 0; sid < c->set_count; ++sid) {
            VkSetMeta *sm = &c->set_meta[sid];
            for (uint32_t i = 0; i < sm->count; ++i) {
                if (sm->buf_ids[i] == buf_id && sm->offsets[i] == 0) {
                    sm->ranges[i] = new_bytes;
                }
            }
        }
    }
    rewrite_sets_for_buf(c, buf_id, nb.buffer, 0);
    drop_buf(c, b);
    *b = nb;
    if (out_mapped) *out_mapped = b->mapped;
    return 0;
}

int32_t tf_vk_l0_set_array(void *opaque, uint32_t pipe_id, int32_t set_id, uint32_t binding, const int32_t *buf_ids,
                           const uint64_t *offsets, const uint64_t *ranges, uint32_t n) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || pipe_id >= c->pipe_count || set_id < 0 || (uint32_t)set_id >= c->set_count || n == 0) return -1;
    uint32_t cnt = c->pipes[pipe_id].array_count;
    if (binding >= 16 || ((c->pipes[pipe_id].array_mask >> binding) & 1u) == 0 || cnt > MAX_ARRAY || n > cnt) return -1;
    VkDescriptorBufferInfo infos[MAX_ARRAY];
    for (uint32_t e = 0; e < cnt; ++e) {
        uint32_t k = e < n ? e : n - 1;
        int32_t bid = buf_ids[k];
        if (bid < 0 || (uint32_t)bid >= c->buf_count) return -1;
        uint64_t off = offsets ? offsets[k] : 0;
        uint64_t rng = (ranges && ranges[k] > 0) ? ranges[k] : (c->bufs[bid].size - off);
        if (e < n) warn_range(c, pipe_id, binding, bid, rng);
        infos[e] = (VkDescriptorBufferInfo){ c->bufs[bid].buffer, off, rng };
    }
    VkWriteDescriptorSet w = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->sets[set_id],
        .dstBinding = binding,
        .descriptorCount = cnt,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = infos,
    };
    vkUpdateDescriptorSets(c->device, 1, &w, 0, NULL);
    return 0;
}

int32_t tf_vk_l0_make_set(void *opaque, uint32_t pipe_id, const int32_t *buf_ids, uint32_t count) {
    return tf_vk_l0_make_set_ranged(opaque, pipe_id, buf_ids, NULL, NULL, count);
}

// Round-latency probe, off unless asked for. TF_VK_GPU_PROF=<file>: one line per submit with host and GPU times.
// TF_VK_SPIN=1: poll the fence instead of sleeping on it. TF_VK_PIN=<hex mask>: run the submitting thread on these cores.
#define SUB_MAX 65536
typedef struct { uint64_t sub, ret, wbeg, done, g0, g1; } SubRec;
static SubRec *g_sub = NULL;
static uint32_t g_sub_n = 0;
static VkQueryPool g_sub_pool = VK_NULL_HANDLE;
static double g_sub_period = 1.0;
static int g_spin = 0;
// TF_VK_GPU_OPS=<file>: GPU time of every dispatch group (up to the next barrier): "submit pipe us gx gy gz".
#define OPS_MAX 262144
#define OPS_PER_SUBMIT 250
typedef struct { uint32_t sub; uint16_t pipe; float us; uint32_t gx, gy, gz; } OpRec;
static OpRec *g_ops = NULL;
static uint32_t g_ops_n = 0, g_ops_sub = 0, g_ops_i = 0;
static OpRec g_ops_cur[OPS_PER_SUBMIT];
static OpRec g_ops_last;
// TF_VK_GPU_OPS_SPLIT=1: a barrier after every dispatch, so each program is timed alone (slower overall; timing only).
static int g_ops_split = 0, g_ops_open = 0;
static VkQueryPool g_ops_pool = VK_NULL_HANDLE;
static void ops_dump(void) {
    const char *path = getenv("TF_VK_GPU_OPS");
    FILE *f = (g_ops && path) ? fopen(path, "w") : NULL;
    if (!f) return;
    for (uint32_t i = 0; i < g_ops_n; ++i)
        fprintf(f, "%u %u %.1f %u %u %u\n", g_ops[i].sub, g_ops[i].pipe, g_ops[i].us, g_ops[i].gx, g_ops[i].gy, g_ops[i].gz);
    fclose(f);
}
static uint64_t sub_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
static void sub_dump(void) {
    const char *path = getenv("TF_VK_GPU_PROF");
    FILE *f = (g_sub && path) ? fopen(path, "w") : NULL;
    if (!f) return;
    for (uint32_t i = 0; i < g_sub_n; ++i)
        fprintf(f, "%llu %llu %llu %llu %.0f %.0f\n", (unsigned long long)g_sub[i].sub, (unsigned long long)g_sub[i].ret,
                (unsigned long long)g_sub[i].wbeg, (unsigned long long)g_sub[i].done,
                (double)g_sub[i].g0 * g_sub_period, (double)g_sub[i].g1 * g_sub_period);
    fclose(f);
}
static int wait_fence(VkDevice d, VkFence *f) {
    if (g_spin) {
        for (;;) {
            VkResult q = vkGetFenceStatus(d, *f);
            if (q == VK_SUCCESS) return 0;
            if (q != VK_NOT_READY) return -1;
#if defined(__aarch64__)
            __asm__ volatile("yield");
#endif
        }
    }
    return vkWaitForFences(d, 1, f, VK_TRUE, 10000000000ull) == VK_SUCCESS ? 0 : -1;
}

static void sub_setup(VkCtx *c) {
    const char *spin = getenv("TF_VK_SPIN"), *pin = getenv("TF_VK_PIN"), *prof = getenv("TF_VK_GPU_PROF");
    g_spin = spin && spin[0] == '1';
#if defined(__linux__)
    if (pin && pin[0] && strcmp(pin, "0") != 0) {
        unsigned long mask = 0;
        if (strcmp(pin, "auto") == 0) {
            unsigned long freqs[32] = {0};
            unsigned long max_f = 0, min_f = ~0ul;
            int n_seen = 0;
            for (int i = 0; i < 32; ++i) {
                char p[96];
                snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
                FILE *f = fopen(p, "r");
                if (!f) continue;
                unsigned long khz = 0;
                if (fscanf(f, "%lu", &khz) == 1 && khz > 0) {
                    freqs[i] = khz;
                    if (khz > max_f) max_f = khz;
                    if (khz < min_f) min_f = khz;
                    n_seen++;
                }
                fclose(f);
            }
            if (n_seen >= 2 && max_f > min_f) {
                for (int i = 0; i < 32; ++i) if (freqs[i] == max_f) mask |= (1ul << i);
                cpu_set_t set;
                CPU_ZERO(&set);
                for (int i = 0; i < 32; ++i) if (mask >> i & 1) CPU_SET(i, &set);
                fprintf(stderr, "VK_PIN auto mask=%lx max_khz=%lu rc=%d\n", mask, max_f, sched_setaffinity(0, sizeof(set), &set));
            } else {
                fprintf(stderr, "VK_PIN auto skipped (n_seen=%d min=%lu max=%lu)\n", n_seen, min_f, max_f);
            }
        } else {
            mask = strtoul(pin, NULL, 16);
            if (mask) {
                cpu_set_t set;
                CPU_ZERO(&set);
                for (int i = 0; i < 32; ++i) if (mask >> i & 1) CPU_SET(i, &set);
                fprintf(stderr, "VK_PIN mask=%lx rc=%d\n", mask, sched_setaffinity(0, sizeof(set), &set));
            }
        }
    }
#else
    (void)pin;
#endif
    if (getenv("TF_VK_GPU_OPS")) {
        g_ops_split = getenv("TF_VK_GPU_OPS_SPLIT") != NULL;
        VkQueryPoolCreateInfo o = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = OPS_PER_SUBMIT + 1 };
        g_sub_period = c->ts_period;
        if (vkCreateQueryPool(c->device, &o, NULL, &g_ops_pool) == VK_SUCCESS) g_ops = calloc(OPS_MAX, sizeof(OpRec));
        if (g_ops) atexit(ops_dump);
    }
    if (!prof) return;
    VkQueryPoolCreateInfo q = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
    if (vkCreateQueryPool(c->device, &q, NULL, &g_sub_pool) != VK_SUCCESS) return;
    g_sub_period = c->ts_period;
    g_sub = calloc(SUB_MAX, sizeof(SubRec));
    if (g_sub) atexit(sub_dump);
}

int tf_vk_l0_begin(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    c->cur_cmd = c->cmd;
    if (vkResetCommandBuffer(c->cur_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(c->cur_cmd, &bi) != VK_SUCCESS) return -1;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    if (g_sub) {
        vkCmdResetQueryPool(c->cur_cmd, g_sub_pool, 0, 2);
        vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_sub_pool, 0);
    }
    if (g_ops) {
        g_ops_i = 0;
        vkCmdResetQueryPool(c->cur_cmd, g_ops_pool, 0, OPS_PER_SUBMIT + 1);
        vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_ops_pool, 0);
    }
    return 0;
}

int tf_vk_l0_begin_aux(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    c->cur_cmd = c->cmd2;
    if (vkResetCommandBuffer(c->cur_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(c->cur_cmd, &bi) != VK_SUCCESS) return -1;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    return 0;
}

int tf_vk_l0_rec_begin(void *opaque, uint32_t slot) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || slot >= 42) return -1;
    c->cur_cmd = c->static_cmds[slot];
    if (vkResetCommandBuffer(c->cur_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
    };
    if (vkBeginCommandBuffer(c->cur_cmd, &bi) != VK_SUCCESS) return -1;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    return 0;
}

int tf_vk_l0_rec_end(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    VkResult res = vkEndCommandBuffer(c->cur_cmd);
    c->cur_cmd = c->cmd;
    return res == VK_SUCCESS ? 0 : -1;
}

int tf_vk_l0_submit_static_wait(void *opaque, uint32_t slot) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || slot >= 42) return -1;
    if (vkResetFences(c->device, 1, &c->fence) != VK_SUCCESS) return -1;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->static_cmds[slot],
    };
    if (vkQueueSubmit(c->queue, 1, &si, c->fence) != VK_SUCCESS) return -1;
    if (vkWaitForFences(c->device, 1, &c->fence, VK_TRUE, 10000000000ull) != VK_SUCCESS) return -1;
    return 0;
}

void tf_vk_l0_dispatch_nb(void *opaque, uint32_t pipe_id, int32_t set_id,
                          const void *pc, uint32_t pc_bytes,
                          uint32_t gx, uint32_t gy, uint32_t gz) {
    VkCtx *c = (VkCtx *)opaque;
    vkCmdBindPipeline(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pipe);
    vkCmdBindDescriptorSets(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pl,
                            0, 1, &c->sets[set_id], 0, NULL);
    if (pc && pc_bytes > 0) {
        vkCmdPushConstants(c->cur_cmd, c->pipes[pipe_id].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
    }
    vkCmdDispatch(c->cur_cmd, gx, gy, gz);
    if (g_ops) {
        g_ops_last = (OpRec){ .pipe = (uint16_t)pipe_id, .gx = gx, .gy = gy, .gz = gz };
        g_ops_open = 1;
        if (g_ops_split) tf_vk_l0_barrier(opaque);
    }
}

void tf_vk_l0_barrier(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    if (g_ops && g_ops_open && c->cur_cmd == c->cmd && g_ops_i < OPS_PER_SUBMIT) {
        g_ops_open = 0;
        g_ops_cur[g_ops_i++] = g_ops_last;
        vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_ops_pool, g_ops_i);
    }
}

void tf_vk_l0_dispatch(void *opaque, uint32_t pipe_id, int32_t set_id,
                       const void *pc, uint32_t pc_bytes,
                       uint32_t gx, uint32_t gy, uint32_t gz) {
    tf_vk_l0_dispatch_nb(opaque, pipe_id, set_id, pc, pc_bytes, gx, gy, gz);
    tf_vk_l0_barrier(opaque);
}

int tf_vk_l0_submit_nowait(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    VkCommandBuffer cb = c->cur_cmd;
    if (vkEndCommandBuffer(cb) != VK_SUCCESS) return -1;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    if (vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return -1;
    return 0;
}

int tf_vk_l0_submit_async(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    VkCommandBuffer cb = c->cur_cmd;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    if (g_sub) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_sub_pool, 1);
    if (vkEndCommandBuffer(cb) != VK_SUCCESS) return -1;
    if (vkResetFences(c->device, 1, &c->fence) != VK_SUCCESS) return -1;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    const int rec = g_sub && g_sub_n < SUB_MAX;
    if (rec) g_sub[g_sub_n].sub = sub_now();
    if (vkQueueSubmit(c->queue, 1, &si, c->fence) != VK_SUCCESS) return -1;
    if (rec) g_sub[g_sub_n].ret = sub_now();
    c->cur_cmd = c->cmd;
    return 0;
}

void tf_vk_l0_wait_idle(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (c && c->queue) (void)vkQueueWaitIdle(c->queue);
}

int tf_vk_l0_wait(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    const int rec = g_sub && g_sub_n < SUB_MAX;
    if (rec) g_sub[g_sub_n].wbeg = sub_now();
    if (wait_fence(c->device, &c->fence) != 0) return -1;
    if (g_ops && g_ops_i > 0) {
        uint64_t v[OPS_PER_SUBMIT + 1];
        if (vkGetQueryPoolResults(c->device, g_ops_pool, 0, g_ops_i + 1, sizeof(v), v, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            for (uint32_t i = 0; i < g_ops_i && g_ops_n < OPS_MAX; ++i) {
                g_ops_cur[i].sub = g_ops_sub;
                g_ops_cur[i].us = (float)((double)(v[i + 1] - v[i]) * g_sub_period / 1e3);
                g_ops[g_ops_n++] = g_ops_cur[i];
            }
        g_ops_i = 0;
    }
    g_ops_sub++;
    if (rec) {
        SubRec *q = &g_sub[g_sub_n];
        q->done = sub_now();
        uint64_t v[2] = {0};
        if (vkGetQueryPoolResults(c->device, g_sub_pool, 0, 2, sizeof(v), v, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            q->g0 = v[0];
            q->g1 = v[1];
            g_sub_n++;
        }
    }
    return 0;
}

int tf_vk_l0_submit_wait(void *opaque) {
    if (tf_vk_l0_submit_async(opaque) != 0) return -1;
    return tf_vk_l0_wait(opaque);
}

void tf_vk_l0_ts_reset(void *opaque, uint32_t count) {
    VkCtx *c = (VkCtx *)opaque;
    if (c && c->qpool) vkCmdResetQueryPool(c->cur_cmd, c->qpool, 0, count);
}

void tf_vk_l0_ts(void *opaque, uint32_t idx) {
    VkCtx *c = (VkCtx *)opaque;
    if (c && c->qpool) vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->qpool, idx);
}

int tf_vk_l0_ts_read(void *opaque, uint32_t count, double *out_ms) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || !c->qpool || count > 16) return -1;
    uint64_t vals[16] = {0};
    if (vkGetQueryPoolResults(c->device, c->qpool, 0, count, sizeof(uint64_t) * count, vals,
                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS)
        return -1;
    for (uint32_t i = 0; i < count; ++i) {
        out_ms[i] = (double)(vals[i] - vals[0]) * (double)c->ts_period / 1e6;
    }
    return 0;
}

int tf_vk_thermal_status(void) {
    typedef void *(*AcquireFn)(void);
    typedef int32_t (*StatusFn)(void *);
    static int inited = 0;
    static void *mgr = NULL;
    static StatusFn get_status = NULL;
    if (!inited) {
        inited = 1;
        void *lib = dlopen("libandroid.so", RTLD_LAZY);
        if (lib) {
            AcquireFn acq = (AcquireFn)dlsym(lib, "AThermal_acquireManager");
            get_status = (StatusFn)dlsym(lib, "AThermal_getCurrentThermalStatus");
            if (acq && get_status) mgr = acq();
        }
    }
    if (!mgr || !get_status) return 0;
    int32_t s = get_status(mgr);
    return s < 0 ? 0 : (int)s;
}

static volatile sig_atomic_t g_sigusr1_cnt = 0;
static void sigusr1_noop_handler(int sig) {
    (void)sig;
    g_sigusr1_cnt++;
}

void tf_vk_install_sigusr1_noop(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = sigusr1_noop_handler;
    sa.sa_flags = 0; // intentionally NO SA_RESTART so pread() returns EINTR
    sigaction(SIGUSR1, &sa, NULL);
}

uint32_t tf_vk_sigusr1_count(void) {
    return (uint32_t)g_sigusr1_cnt;
}

static pthread_mutex_t g_engine_mu = PTHREAD_MUTEX_INITIALIZER;
void tf_vk_l0_engine_lock(void) { pthread_mutex_lock(&g_engine_mu); }
int tf_vk_l0_engine_trylock(void) { return pthread_mutex_trylock(&g_engine_mu); }
void tf_vk_l0_engine_unlock(void) { pthread_mutex_unlock(&g_engine_mu); }

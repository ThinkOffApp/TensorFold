#pragma once
#include <stddef.h>
#include <stdint.h>

enum {
    VK_PIPE_HC_WB_NORM = 0,
    VK_PIPE_Q8_GEMV = 1,
    VK_PIPE_BF16_GEMV = 2,
    VK_PIPE_HC_UP_MIX = 3,
    VK_PIPE_GDN_FRONT = 4,
    VK_PIPE_GDN_RECUR = 5,
    VK_PIPE_WRITEBACK = 6,
    VK_PIPE_ROUTER_ROUTE = 7,
    VK_PIPE_MOE_NVFP4 = 8,
    VK_PIPE_SWIGLU = 9,
    VK_PIPE_SHARED_GUA = 10,
    VK_PIPE_MOE_COMBINE = 11,
    VK_PIPE_QSA_PREP = 12,
    VK_PIPE_QSA_ATTN = 13,
    VK_PIPE_PLE_GATE = 14,
    VK_PIPE_PLE_CONV = 15,
    VK_PIPE_ROUTER_LOGITS = 16,
    VK_PIPE_ROUTE_TOPK = 17,
    VK_PIPE_MOE_GATE_UP_SILU = 18,
    VK_PIPE_ARGMAX_P1 = 19,
    VK_PIPE_ARGMAX_P2 = 20,
    VK_PIPE_Q8_GEMV_SN = 21,
    VK_PIPE_Q8_GEMV_M2 = 22,
    VK_PIPE_Q8_GEMV_SN_M2 = 23,
    VK_PIPE_GDN_FRONT_M2 = 24,
    VK_PIPE_GDN_RECUR_M2 = 25,
    VK_PIPE_PLE_CONV_M2 = 26,
    VK_PIPE_MTP_PRE_NORM = 27,
    VK_PIPE_MTP_ADD_FE = 28,
    VK_PIPE_Q4_GEMV = 29,
    VK_PIPE_Q4_GEMV_SN = 30,
    VK_PIPE_Q4_GEMV_M2 = 31,
    VK_PIPE_Q4_GEMV_SN_M2 = 32,
    VK_PIPE_MOE_GATE_UP_SILU_M2 = 33,
    VK_PIPE_MOE_NVFP4_M2 = 34,
    VK_PIPE_SHARED_GUA_Q4 = 35,
    VK_PIPE_SHARED_GUA_Q4_M2 = 36,
    VK_PIPE_HC_UP_MIX_Q4 = 37,
    VK_PIPE_HC_UP_MIX_Q4_M2 = 38,
    VK_PIPE_ROUTER_LOGITS_M2 = 39,
    VK_PIPE_HC_WB_NORM_M2 = 40,
    VK_PIPE_BF16_GEMV_M2 = 41,
    VK_PIPE_MOE_COMBINE_M2 = 42,
    VK_PIPE_WRITEBACK_M2 = 43,
    VK_PIPE_COPY_U32 = 44,
    VK_PIPE_MOE_GATE_UP_SILU_MB = 45,
    VK_PIPE_MOE_DOWN_MB = 46,
    VK_PIPE_QSA_PREP_MB = 47,
    VK_PIPE_QSA_ATTN_MB = 48,
    VK_PIPE_Q4_GEMV_SN_MB = 49,
    VK_PIPE_BF16_GEMV_MB = 50,
    VK_PIPE_HC_UP_MIX_Q4_MB = 51,
    VK_PIPE_ROUTER_LOGITS_MB = 52,
    VK_PIPE_ROUTE_TOPK_MB = 53,
    VK_PIPE_GDN_FRONT_MB = 54,
    VK_PIPE_GDN_RECUR_MB = 55,
    VK_PIPE_SHARED_GUA_Q4_MB = 56,
    VK_PIPE_HEAD1B_PREP = 57,
    VK_PIPE_HEAD1B_SCAN = 58,
    VK_PIPE_HEAD1B_RESCORE = 59,
    VK_PIPE_HEAD1B_ARGMAX = 60,
    VK_PIPE_Q4_GEMV_SN4_MB = 61,
    VK_PIPE_MOE_GATE_UP_SILU_MB_P1 = 62,
    VK_PIPE_MOE_GATE_UP_SILU_MB_P24 = 63,
    VK_PIPE_MOE_DOWN_MB_P1 = 64,
    VK_PIPE_MOE_DOWN_MB_P24 = 65,
    VK_PIPE_COUNT = 66
};

typedef struct TfVkSpv {
    const uint32_t *words;
    size_t byte_len;
    uint32_t binding_count;
    uint32_t pc_bytes;
} TfVkSpv;

void *tf_vk_l0_open(const TfVkSpv *pipes, uint32_t pipe_count);
/* Same, with array bindings: bit j of array_masks[i] makes binding j of pipeline i an array of array_count buffers. */
void *tf_vk_l0_open_arrays(const TfVkSpv *pipes, uint32_t pipe_count, const uint32_t *array_masks, uint32_t array_count);

/* maxStorageBufferRange and minStorageBufferOffsetAlignment, before a context exists. No binding may be larger than the
   range: the Adreno 750 (128 MB) reads such a binding as zeros. TF_VK_SSBO_MAX_MB lowers it for tests. 0 or -1. */
int32_t tf_vk_l0_probe_limits(uint64_t *max_range, uint64_t *offset_align);

/* Fills array binding `binding`: element i gets buf_ids[min(i, n-1)] (NULL or 0 range = whole). 0 or -1. */
int32_t tf_vk_l0_set_array(void *ctx, uint32_t pipe_id, int32_t set_id, uint32_t binding, const int32_t *buf_ids,
                           const uint64_t *offsets, const uint64_t *ranges, uint32_t n);
void tf_vk_l0_close(void *ctx);

/* Allocate a persistently mapped HOST_VISIBLE|HOST_COHERENT storage buffer. Returns handle >= 0 or -1. */
int32_t tf_vk_l0_alloc(void *ctx, size_t bytes, void **out_mapped);
/* Same as tf_vk_l0_alloc, but always uses a dedicated VkDeviceMemory (never slab-packed), so it can be released/resized. */
int32_t tf_vk_l0_alloc_dedicated(void *ctx, size_t bytes, void **out_mapped);
/* Reserve a buf_id of `bytes` with no VkDeviceMemory allocated yet; sets referencing it temporarily bind fallback_buf_id. */
int32_t tf_vk_l0_alloc_placeholder(void *ctx, size_t bytes, int32_t fallback_buf_id);
/* Free a dedicated buffer's backing VkDeviceMemory while keeping its buf_id; rewrites all descriptor sets
   referencing buf_id to temporarily point to fallback_buf_id (caller must ensure GPU is idle). 0 or -1. */
int tf_vk_l0_release_buf(void *ctx, int32_t buf_id, int32_t fallback_buf_id);
/* Re-allocate a previously released dedicated buffer under the same buf_id and rewrite its descriptor sets back.
   On failure (e.g. OOM), leaves sets bound to fallback_buf_id and returns -1. */
int tf_vk_l0_restore_buf(void *ctx, int32_t buf_id, void **out_mapped);
/* Resize a dedicated buffer to new_bytes (always dedicated), copying copy_bytes from the old buffer, rewriting sets,
   and freeing the old memory. On failure (e.g. OOM), leaves the old buffer & sets intact and returns -1. */
int tf_vk_l0_resize_buf(void *ctx, int32_t buf_id, size_t new_bytes, size_t copy_bytes, void **out_mapped);

/* Allocate and write a descriptor set once at init. Returns set_id >= 0 or -1. */
int32_t tf_vk_l0_make_set(void *ctx, uint32_t pipe_id, const int32_t *buf_ids, uint32_t count);
int32_t tf_vk_l0_make_set_ranged(void *ctx, uint32_t pipe_id, const int32_t *buf_ids,
                                 const uint64_t *offsets, const uint64_t *ranges, uint32_t count);

int tf_vk_l0_begin(void *ctx);
int tf_vk_l0_begin_aux(void *ctx);
void tf_vk_l0_dispatch(void *ctx, uint32_t pipe_id, int32_t set_id,
                       const void *pc, uint32_t pc_bytes,
                       uint32_t gx, uint32_t gy, uint32_t gz);
void tf_vk_l0_dispatch_nb(void *ctx, uint32_t pipe_id, int32_t set_id,
                          const void *pc, uint32_t pc_bytes,
                          uint32_t gx, uint32_t gy, uint32_t gz);
void tf_vk_l0_barrier(void *ctx);
int tf_vk_l0_submit_wait(void *ctx);
int tf_vk_l0_submit_async(void *ctx);
int tf_vk_l0_submit_nowait(void *ctx);
int tf_vk_l0_wait(void *ctx);
void tf_vk_l0_wait_idle(void *ctx);
int tf_vk_l0_rec_begin(void *ctx, uint32_t slot);
int tf_vk_l0_rec_end(void *ctx);
int tf_vk_l0_submit_static_wait(void *ctx, uint32_t slot);
void tf_vk_l0_ts_reset(void *ctx, uint32_t count);
void tf_vk_l0_ts(void *ctx, uint32_t idx);
int tf_vk_l0_ts_read(void *ctx, uint32_t count, double *out_ms);
int tf_vk_thermal_status(void);
void tf_vk_install_sigusr1_noop(void);
uint32_t tf_vk_sigusr1_count(void);
void tf_vk_l0_engine_lock(void);
int tf_vk_l0_engine_trylock(void);
void tf_vk_l0_engine_unlock(void);

#include <stdint.h>
#include "labread.h"
extern int64_t lf_shrink_experts(void);
#include <jni.h>
#include <string.h>
JNIEXPORT jlong JNICALL Java_com_thinkoff_tensorfold_LabProfile_shrinkExperts(JNIEnv *env,jclass cls) {
    return lf_shrink_experts();
}
static _Thread_local int plain;
static _Thread_local uint16_t payload[32768];
static _Thread_local int length;
void lf_mode(int baseline) { plain=baseline; length=0; }
void lf_keys(const uint16_t *keys, unsigned count) {
    length=0;
    if (count && count<=32768) {
        memcpy(payload,keys,count*2);
        length=count*2;
    }
}
JNIEXPORT jbyteArray JNICALL Java_com_thinkoff_tensorfold_LabProfile_keys(JNIEnv *env,jclass cls) {
    if (!length) return NULL;
    jbyteArray out=(*env)->NewByteArray(env,length);
    if (out) (*env)->SetByteArrayRegion(env,out,0,length,(const jbyte*)payload);
    length=0;
    return out;
}
uint64_t plain_lab_gpu_ns(void);
uint64_t trained_lab_gpu_ns(void);
uint64_t lab_gpu_ns(void) { return plain ? plain_lab_gpu_ns() : trained_lab_gpu_ns(); }
int plain_tf_vk_l0_begin(void *ctx);
int trained_tf_vk_l0_begin(void *ctx);
int tf_vk_l0_begin(void *ctx) { return plain ? plain_tf_vk_l0_begin(ctx) : trained_tf_vk_l0_begin(ctx); }
void plain_tf_vk_l0_dispatch(void *ctx, uint32_t pipe_id, int32_t set_id,
                       const void *pc, uint32_t pc_bytes,
                       uint32_t gx, uint32_t gy, uint32_t gz);
void trained_tf_vk_l0_dispatch(void *ctx, uint32_t pipe_id, int32_t set_id,
                       const void *pc, uint32_t pc_bytes,
                       uint32_t gx, uint32_t gy, uint32_t gz);
void tf_vk_l0_dispatch(void *ctx, uint32_t pipe_id, int32_t set_id,
                       const void *pc, uint32_t pc_bytes,
                       uint32_t gx, uint32_t gy, uint32_t gz) { plain ? plain_tf_vk_l0_dispatch(ctx,pipe_id,set_id,pc,pc_bytes,gx,gy,gz) : trained_tf_vk_l0_dispatch(ctx,pipe_id,set_id,pc,pc_bytes,gx,gy,gz); }
void plain_tf_vk_l0_dispatch_nb(void *ctx, uint32_t pipe_id, int32_t set_id,
                          const void *pc, uint32_t pc_bytes,
                          uint32_t gx, uint32_t gy, uint32_t gz);
void trained_tf_vk_l0_dispatch_nb(void *ctx, uint32_t pipe_id, int32_t set_id,
                          const void *pc, uint32_t pc_bytes,
                          uint32_t gx, uint32_t gy, uint32_t gz);
void tf_vk_l0_dispatch_nb(void *ctx, uint32_t pipe_id, int32_t set_id,
                          const void *pc, uint32_t pc_bytes,
                          uint32_t gx, uint32_t gy, uint32_t gz) { plain ? plain_tf_vk_l0_dispatch_nb(ctx,pipe_id,set_id,pc,pc_bytes,gx,gy,gz) : trained_tf_vk_l0_dispatch_nb(ctx,pipe_id,set_id,pc,pc_bytes,gx,gy,gz); }
void plain_tf_vk_l0_barrier(void *ctx);
void trained_tf_vk_l0_barrier(void *ctx);
void tf_vk_l0_barrier(void *ctx) { plain ? plain_tf_vk_l0_barrier(ctx) : trained_tf_vk_l0_barrier(ctx); }
int plain_tf_vk_l0_submit_wait(void *ctx);
int trained_tf_vk_l0_submit_wait(void *ctx);
int tf_vk_l0_submit_wait(void *ctx) { return plain ? plain_tf_vk_l0_submit_wait(ctx) : trained_tf_vk_l0_submit_wait(ctx); }
int plain_tf_vk_l0_submit_async(void *ctx);
int trained_tf_vk_l0_submit_async(void *ctx);
int tf_vk_l0_submit_async(void *ctx) { return plain ? plain_tf_vk_l0_submit_async(ctx) : trained_tf_vk_l0_submit_async(ctx); }
int plain_tf_vk_l0_wait(void *ctx);
int trained_tf_vk_l0_wait(void *ctx);
int tf_vk_l0_wait(void *ctx) { return plain ? plain_tf_vk_l0_wait(ctx) : trained_tf_vk_l0_wait(ctx); }

#include <stdio.h>
#include <inttypes.h>
int64_t lf_read_bytes(void) {
    FILE *f = fopen("/proc/self/io", "r");
    if (!f) return -1;
    char line[128];
    int64_t bytes = -1;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "read_bytes: %" SCNd64, &bytes) == 1) break;
    fclose(f);
    return bytes;
}

// The waiting thread never enters Vulkan. Its ticket contains no model pointers.
extern void lf_arm(void);
extern int32_t lf_layer(void);
extern int64_t lf_offer(const uint8_t *,size_t);
extern int32_t lf_poll(int64_t,uint8_t *);
extern void lf_withdraw(int64_t);
JNIEXPORT void JNICALL Java_com_thinkoff_tensorfold_LabProfile_arm(JNIEnv *e,jclass c){lf_arm();}
JNIEXPORT jint JNICALL Java_com_thinkoff_tensorfold_LabProfile_layer(JNIEnv *e,jclass c){return lf_layer();}
JNIEXPORT jlong JNICALL Java_com_thinkoff_tensorfold_LabProfile_offer(JNIEnv *e,jclass c,jbyteArray data){
    jsize n=(*e)->GetArrayLength(e,data);
    if(n<=0||n>8192)return 0;
    uint8_t buf[8192];
    (*e)->GetByteArrayRegion(e,data,0,n,(jbyte*)buf);
    return (*e)->ExceptionCheck(e)?0:lf_offer(buf,n);
}
JNIEXPORT jbyteArray JNICALL Java_com_thinkoff_tensorfold_LabProfile_poll(JNIEnv *e,jclass c,jlong id){
    uint8_t buf[16384];
    int n=lf_poll(id,buf);
    if(!n)return NULL;
    jbyteArray data=(*e)->NewByteArray(e,n<0?0:n);
    if(data&&n>0)(*e)->SetByteArrayRegion(e,data,0,n,(jbyte*)buf);
    return data;
}
JNIEXPORT void JNICALL Java_com_thinkoff_tensorfold_LabProfile_withdraw(JNIEnv *e,jclass c,jlong id){lf_withdraw(id);}

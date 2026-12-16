#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double load_seconds;
    double prefill_seconds;
    double decode_seconds;
    double prefill_tokens_per_second;
    double decode_tokens_per_second;
    size_t prompt_tokens;
    size_t generated;
    size_t context_tokens;
    size_t resident_bytes;
    char error_name[64];
} TFInkling2Stats;

int tf_inkling2_greedy(
    const char *model_dir,
    const uint32_t *prompt_ids,
    size_t prompt_len,
    uint32_t *out_ids,
    size_t max_new,
    size_t max_context,
    TFInkling2Stats *stats
);

typedef struct TFInkling2Session TFInkling2Session;
typedef int (*TFInkling2Piece)(void *user, const char *utf8, size_t len);

TFInkling2Session *tf_inkling2_open(const char *model_dir, size_t context, TFInkling2Stats *stats);
int tf_inkling2_chat(TFInkling2Session *session, const char *text, size_t text_len, size_t max_new, float temperature,
                     TFInkling2Piece piece, void *user, TFInkling2Stats *stats);
int tf_inkling2_reset(TFInkling2Session *session);
void tf_inkling2_close(TFInkling2Session *session);

#ifdef __cplusplus
}
#endif

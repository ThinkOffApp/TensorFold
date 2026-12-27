// C entry of libtfqwen4.a (zig/qwen4_app_lib.zig). Set TF_QWEN4_ROUTED=1, TF_QWEN4_RESIDENT_Q8=1 and
// TF_QWEN4_EXPERT_CACHE_MB in the environment (setenv) before the first call. Optional: TF_QWEN4_SYSTEM, a system
// message that heads every chat conversation (unset: none), read at open and again at every tf_qwen4_reset.
// Optional: TF_QWEN4_PREFIX_CACHE_MB, read at open: integer MiB budget for the single-slot prefix snapshot cache of
// Qwen4-35B-A3B (unset, 0 or not a number: disabled). The snapshot is memory on top of what the engine plans for,
// about 62 MiB and 23 KiB a prefix token; a prefix that needs more than the budget is not saved.
#pragma once
#include <stddef.h>
#include <stdint.h>
typedef struct {
    double load_seconds, prefill_seconds, decode_seconds, decode_tokens_per_second;
    uint32_t generated;
    int32_t error_code;
    char error_name[64];
    // chat turns only: tokens prefilled this turn, tokens the stream holds after it, prefill rate
    uint32_t prompt_tokens, context_tokens;
    double prefill_tokens_per_second;
    // 1 when TF_QWEN4_TOOL_MARGIN opened this reply with <tool_call> although another token scored higher: the
    // app should ask the user before it runs a call that changes something.
    uint32_t forced_call;
    // TF_QWEN4_MTP=1 (else 0): forwards of the main model in this reply's decode, how many of them also read a
    // drafted next token, and how many drafted tokens were the model's own pick (each saved a forward). The
    // reply's tokens are the same with and without it.
    uint32_t passes, drafted, accepted;
} TFQwen4Stats;
// Greedy decode of `max_new` tokens after `prompt`; returns 0 on success, else stats->error_name names the error.
// Loads the model on every call (the exactness check against the server's greedy reference).
int tf_qwen4_greedy(const char *model_dir, const uint32_t *prompt, size_t prompt_len, uint32_t *out, size_t max_new,
                    size_t context, TFQwen4Stats *stats);

// Chat session: the model and one stream of `context` tokens stay loaded until tf_qwen4_close. Not thread-safe:
// call one session from one thread (or a serial queue) at a time.
typedef struct TFQwen4Session TFQwen4Session;
// A complete UTF-8 piece of the reply (not NUL-terminated); return nonzero to stop the turn.
typedef int (*TFQwen4Piece)(void *user, const char *utf8, size_t len);
// Loads tokenizer.json, chat_template.jinja (or tokenizer-compat/chat_template.jinja) and the weights; NULL on
// failure (stats->error_name says why). stats->load_seconds is set.
TFQwen4Session *tf_qwen4_open(const char *model_dir, size_t context, TFQwen4Stats *stats);
// One turn: renders the conversation with the Qwen4 chat template (thinking off), prefills only the tokens the
// stream has not seen, and streams the reply through `piece` until <|im_end|>/EOS, `max_new` tokens or a nonzero
// return from `piece`. temperature <= 0 is greedy (else top-k 20, top-p 0.95). Returns 0 on success; on failure the
// user message is dropped and the next turn re-prefills the conversation (error "ContextFull": start a new chat).
int tf_qwen4_chat(TFQwen4Session *session, const char *text, size_t text_len, size_t max_new, float temperature,
                  TFQwen4Piece piece, void *user, TFQwen4Stats *stats);
// Multimodal chat turn: `image_rows_bf16` holds `(grid_h/2)*(grid_w/2)*hidden` BF16 visual embeddings from the
// Qwen4 ViT encoder (`grid_h` and `grid_w` are patch counts, both positive multiples of 2).
int tf_qwen4_chat_image(TFQwen4Session *session, const char *text, size_t text_len,
                        const uint16_t *image_rows_bf16, uint32_t grid_h, uint32_t grid_w,
                        size_t max_new, float temperature, TFQwen4Piece piece, void *user, TFQwen4Stats *stats);
// Tools: set TF_QWEN4_TOOLS (a JSON array of function schemas) before tf_qwen4_open and the chat template lists
// them in its opening system block; a reply that needs one then holds a <tool_call> block. Run the tool and pass
// what it returned here: the turn after that reply, streamed as tf_qwen4_chat streams. Do not call tf_qwen4_prime
// between the call and its result. Fails (error "Qwen4NoToolCall") when the last message is not a reply.
int tf_qwen4_tool_result(TFQwen4Session *session, const char *text, size_t text_len, size_t max_new,
                         float temperature, TFQwen4Piece piece, void *user, TFQwen4Stats *stats);
// Optional, after tf_qwen4_open, tf_qwen4_reset or a turn: prefills what the next turn starts with whatever the user
// says (the system message TF_QWEN4_SYSTEM of a new conversation, the closing ids of the last reply, the opening of
// the user message), so that turn prefills only the user's message. Returns 0 on success, also when there was
// nothing to prefill (stats->prompt_tokens is then 0). When TF_QWEN4_PREFIX_CACHE_MB is set and the rendered
// prefix matches the saved snapshot, restores the stream via GPU copy and returns 0 with stats->prompt_tokens == 0
// and stats->context_tokens set to the restored prefix length. The match is on the whole text, so a clock in the
// system message defeats it. The snapshot stays until another new conversation is primed or the session closes. With
// TF_QWEN4_MTP the drafting head starts empty after a restore: the same reply, at times in a few more forwards.
// Same thread rule as the other session calls.
int tf_qwen4_prime(TFQwen4Session *session, TFQwen4Stats *stats);
// Forgets the conversation and reads TF_QWEN4_SYSTEM again; the model stays loaded. Returns 0 on success. Call setenv
// for it before, from the same thread or queue.
int tf_qwen4_reset(TFQwen4Session *session);
void tf_qwen4_close(TFQwen4Session *session);
// The flash read speed the expert cache sees, with no GPU work and no model load: every routed expert read through
// the cache's reader pool, a cold pass, the same bytes again and a shuffled pass, each printed to stderr as a
// QWEN4_FLASH line (bytes, seconds, GB/s). Returns 0 on success, else stats->error_name names the error.
int tf_qwen4_flash_bench(const char *model_dir, TFQwen4Stats *stats);
// The 4-bit decode GEMV on this GPU, no model load: the lane-per-group kernels checked bit for bit against the
// 32-lane one, then a GEMV4 line per decode shape on stderr (each kernel's GPU time a dispatch, and variants with
// constant weights or only the reads, to show where the time goes). Returns 0 on success.
int tf_qwen4_gemv_bench(TFQwen4Stats *stats);

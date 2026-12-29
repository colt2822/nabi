/*
 * nabi_tok.h - the tokenizers of Qwen3, Llama 3 and Mistral 7B in plain C11, no dependencies.
 *
 *     Qwen3, Llama 3   text -> added tokens -> NFC (Qwen3) -> split -> bytes -> BPE merges -> ids
 *     Mistral          text -> added tokens -> U+2581 for spaces -> characters -> BPE merges -> ids
 *
 * Reads a Hugging Face tokenizer.json and tells them apart by its contents. Ids are those of the
 * `tokenizers` library, whose Unicode tables are built in. A file that asks for anything else
 * (another split pattern, another normalizer, stripping added tokens) is refused at load rather
 * than tokenized wrongly. That includes the "tekken" files of Mistral's newer models.
 *
 * A loaded tokenizer is read-only, so threads may share it.
 *
 * Functions that write a buffer work like snprintf: they return the full size, write at most
 * `cap` items, and accept a NULL buffer with cap 0. Strings are not NUL-terminated.
 */
#ifndef NABI_TOK_H
#define NABI_TOK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    NABI_TOK_ENOMEM = -1,
    NABI_TOK_EINVAL = -2, /* text over 1 GiB, or a chat role the template does not know */

    /* encode: treat "<|im_end|>" and the like as ordinary text (for untrusted input) */
    NABI_TOK_PLAIN = 1,
    /* encode: start with the token that the file puts in front of a text, if any and if the text
     * does not begin with it: <|begin_of_text|> of Llama 3, <s> of Mistral, nothing for Qwen3 */
    NABI_TOK_BOS = 2,
    /* decode: leave out tokens marked special; <think> and <tool_call> are not */
    NABI_TOK_SKIP_SPECIAL = 1,

    NABI_TOK_MAX_EOS = 6,

    /* chat formats */
    NABI_TOK_CHAT_NONE = 0,
    NABI_TOK_CHAT_QWEN3 = 1,  /* <|im_start|> */
    NABI_TOK_CHAT_LLAMA3 = 2, /* <|start_header_id|> */
    NABI_TOK_CHAT_MISTRAL = 3 /* [INST], as Mistral 7B v0.3 writes it */
};

typedef struct nabi_tok nabi_tok;

/* `path` is the tokenizer.json itself. On failure returns NULL and explains in `err`. */
nabi_tok *nabi_tok_load(const char *path, char *err, size_t err_cap);
void nabi_tok_free(nabi_tok *t);

uint32_t nabi_tok_size(const nabi_tok *t); /* highest id + 1 */
/* Id of a token given its raw bytes, e.g. "<|im_end|>" or " the"; -1 if there is none. */
int64_t nabi_tok_id(const nabi_tok *t, const char *bytes, size_t len);
/* The tokens that end a reply, among <|im_end|>, <|endoftext|>, <|eot_id|>, <|eom_id|>,
 * <|end_of_text|> and </s>. Returns how many there are. */
size_t nabi_tok_eos(const nabi_tok *t, uint32_t ids[NABI_TOK_MAX_EOS]);
/* NABI_TOK_CHAT_*, from the control tokens of the file */
int nabi_tok_chat_format(const nabi_tok *t);
/* Raw bytes of one token, for streaming; may end inside a UTF-8 character. NULL if unknown. */
const char *nabi_tok_bytes(const nabi_tok *t, uint32_t id, size_t *len);

/*
 * Text to ids. 3 * len + 2 ids are always enough. Bytes that are not valid UTF-8 are kept as they
 * are; decoding gives back the input, in NFC form for Qwen3.
 */
int64_t nabi_tok_encode(const nabi_tok *t, const char *text, size_t len, int flags,
                        uint32_t *ids, size_t cap);
/* Ids to bytes. For Mistral without the space at the start, which encoding has added. Unknown ids
 * give nothing: Qwen3's lm_head is wider than its vocabulary. */
int64_t nabi_tok_decode(const nabi_tok *t, const uint32_t *ids, size_t n, int flags,
                        char *out, size_t cap);

/* ---- chat templates -------------------------------------------------------- */

typedef struct {
    const char *name;
    const char *arguments; /* a JSON object, inserted as is */
} nabi_tok_call;

typedef struct {
    const char *role;      /* system, user, assistant or tool */
    const char *content;   /* NULL is "" */
    const char *reasoning; /* reasoning_content; NULL: look for </think> in content */
    const nabi_tok_call *calls;
    size_t n_calls;
} nabi_tok_message;

typedef struct {
    const char *const *tools; /* one JSON object each, inserted as is */
    size_t n_tools;
    int add_generation_prompt;
    int no_thinking; /* enable_thinking=False */
} nabi_tok_chat_options;

/*
 * Renders the conversation to text with Qwen3's template; encode it with flags 0. `options` may be NULL. As with
 * the original template, control tokens inside a message are not escaped.
 */
int64_t nabi_tok_chat(const nabi_tok_message *messages, size_t n, const nabi_tok_chat_options *options,
                      char *out, size_t cap);
/*
 * The same with the template of a NABI_TOK_CHAT_* format. Those of Llama 3 and Mistral know no
 * tools and ignore `reasoning` and `no_thinking`; Mistral's wants user and assistant in turn,
 * after an optional system message. Anything else is NABI_TOK_EINVAL.
 */
int64_t nabi_tok_chat_as(int format, const nabi_tok_message *messages, size_t n,
                         const nabi_tok_chat_options *options, char *out, size_t cap);

#ifdef __cplusplus
}
#endif
#endif

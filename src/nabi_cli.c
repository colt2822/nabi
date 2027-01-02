/* nabi - run a .nabi model from the command line, without Python.
 *
 *   gcc -std=c11 -O2 -Wall -Wextra -D_GNU_SOURCE -mavx2 -fopenmp -Iinclude src/nabi_cli.c \
 *       src/nabi_run.c src/nabi_kv_vault.c src/nabi_ngram.c src/nabi_block_runner.c src/nabi_3bit_cpu.c src/nabi_kernel.c -o nabi -ldl -lz -lm -pthread
 *
 * -fopenmp is optional; without it there is one thread. Leave out -mavx2 on other machines.
 * Add -DNABI_CLI_TOK src/nabi_tok.c to read a tokenizer.json (Qwen3, Llama 3, Mistral 7B) directly.
 *
 *   ./nabi --nabi model.nabi --prompt "9707 11 1879" --max-tokens 32
 *   ./nabi --nabi model.nabi --tokenizer tokenizer.json --prompt "Hello, world"
 *   ./nabi --nabi model.nabi --chat --prompt "Why is the sky blue?"
 *   ./nabi --model model.nabi --backend cpu --spec --prompt "Hello"
 *   ./nabi --model model.nabi --backend cuda --spec --prompt "Hello"
 *   ./nabi --model model.nabi --backend cuda --ppl test.txt --max-seq 2048 --json
 *   ./nabi --nabi model.nabi --bench --json --threads 4
 *
 * stdout carries the result only: text or token ids, or one JSON object. Everything else goes
 * to stderr. Exit status: 0 success, 1 failure, 2 wrong usage.
 *
 * The tokenizer is optional: src/nabi_tok.c or a plugin, see nabi_tokenizer below. Without one,
 * --prompt is a list of token ids and the output is a list of token ids. CUDA also
 * discovers a sibling tokenizer.json for text prompts. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "nabi_3bit_cpu.h"
#include "nabi_cuda_engine.h"
#include <time.h>
#ifdef NABI_CLI_TOK
#include "nabi_tok.h"
#endif

#include <dlfcn.h>
#include <errno.h>
#include <getopt.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

/* ---- tokenizer interface --------------------------------------------------- */

/* A shared library that exports NABI_TOKENIZER_SYMBOL with type nabi_tokenizer_open. */
typedef struct {
    void *ctx;
    /* Write up to cap ids and return how many the text has, which may be more; -1 on error. */
    long (*encode)(void *ctx, const char *text, size_t len, uint32_t *ids, size_t cap);
    /* Write up to cap bytes of one token and return its length, which may be more; -1 on error.
     * A token may hold a part of a UTF-8 character. */
    long (*decode)(void *ctx, uint32_t id, char *bytes, size_t cap);
    void (*close)(void *ctx); /* may be NULL */
    const uint32_t *eos;      /* end tokens, valid until close() */
    size_t n_eos;
} nabi_tokenizer;

#define NABI_TOKENIZER_SYMBOL "nabi_tokenizer_open_v1"
/* data: the argument of --tokenizer-data, or NULL. Returns 0, or -1 with a message in err. */
typedef int (*nabi_tokenizer_open)(const char *data, nabi_tokenizer *out, char *err, size_t err_len);

/* ---- helpers --------------------------------------------------------------- */

enum { EXIT_USAGE = 2, BENCH_PROMPT = 32, MAX_THREADS = 1024 };

static int complain(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("nabi: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    return -1;
}

typedef struct {
    char *data;
    size_t len, cap;
} buffer;

static int reserve(buffer *b, size_t extra) {
    if (extra <= b->cap - b->len) return 0;
    size_t cap = b->cap ? b->cap : 256;
    while (cap - b->len < extra) cap *= 2;
    char *p = realloc(b->data, cap);
    if (!p) return complain("out of memory");
    b->data = p;
    b->cap = cap;
    return 0;
}

/* Length of the valid UTF-8 character at p, or 0. */
static size_t utf8_len(const unsigned char *p, size_t n) {
    const unsigned c = p[0];
    const size_t len = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0;
    if (!len || len > n) return 0;
    for (size_t i = 1; i < len; i++)
        if ((p[i] & 0xC0) != 0x80) return 0;
    if ((c == 0xE0 && p[1] < 0xA0) || (c == 0xED && p[1] > 0x9F) || /* overlong, surrogate */
        (c == 0xF0 && p[1] < 0x90) || (c == 0xF4 && p[1] > 0x8F))   /* overlong, > U+10FFFF */
        return 0;
    return len;
}

static void json_string(const char *text, size_t n) {
    const unsigned char *p = (const unsigned char *)text;
    putchar('"');
    for (size_t i = 0, len; i < n; i += len) {
        len = utf8_len(p + i, n - i);
        if (!len) {
            fputs("\\ufffd", stdout);
            len = 1;
        } else if (p[i] == '"' || p[i] == '\\') {
            printf("\\%c", p[i]);
        } else if (p[i] < 0x20) {
            printf("\\u%04x", p[i]);
        } else {
            fwrite(p + i, 1, len, stdout);
        }
    }
    putchar('"');
}

static void json_rate(const char *key, double value) { /* negative: unknown */
    if (value < 0) printf(",\"%s\":null", key);
    else printf(",\"%s\":%.4f", key, value);
}

/* ---- options --------------------------------------------------------------- */

typedef struct {
    const char *model, *prompt, *ppl, *tokenizer, *tokenizer_data;
    uint64_t max_tokens, threads, max_seq, hot_tokens;
    double kv_budget_mb, vram_target_gb;
    int bench, stats, json, cuda, spec, self_spec, kv_quant, pro_kv, chat;
    const char *cuda_lib, *vault_save, *vault_load;
    nabi_run_sampler sampler;
} options;

static const char USAGE[] =
    "usage: nabi --nabi FILE --prompt TEXT [options]\n"
    "       nabi --nabi FILE --bench [options]\n"
    "       nabi --nabi FILE --ppl TEXT_FILE [options]\n"
    "\n"
    "  --model, --nabi FILE   model file, with its embedding inside\n"
    "  --backend cpu|cuda     v1, v3 and v4 MoE on either backend (default: cpu)\n"
    "  --cuda-lib PATH        override libnabi_cuda.so beside the executable\n"
    "  --kv-quant fp16|q8|q4  KV storage (default fp16); q4 is 3.56x smaller than fp16\n"
    "  --pro-kv               center the keys of a q8 or q4 cache before RoPE\n"
    "  --kv-vault-save PATH   save prompt KV before the last token\n"
    "  --kv-vault-load PATH   restore a matching prompt prefix\n"
    "  --self-spec            draft with the outer half of CPU v3/v4 blocks\n"
    "  --spec                 prompt lookup with sampled verification (CPU or CUDA)\n"
    "  --prompt TEXT          text with a tokenizer, otherwise IDs such as 1,2,3\n"
    "                         CUDA finds tokenizer.json beside the model for text\n"
    "  --ppl TEXT_FILE        next-token perplexity with the model's tokenizer; resets KV\n"
    "                         every --max-seq inputs and scores every token after the first\n"
#ifdef NABI_CLI_TOK
    "  --chat                 put --prompt in the model's chat format (Qwen3, Llama 3 or Mistral);\n"
    "                         finds tokenizer.json beside the model\n"
#endif
    "  --max-tokens N         tokens to generate (default 256)\n"
    "  --bench                ignore end tokens and print speeds instead of the output;\n"
    "                         without --prompt, feed 32 fixed token ids\n"
    "  --stats                include prefill time, peak RSS and KV stats in the speed summary\n"
    "  --json                 print one JSON object including stats\n"
    "  --kv-budget-mb X       hard limit of the KV cache in 10^6 bytes (default 240)\n"
    "  --max-seq N            positions of the context (default: what the KV budget holds)\n"
    "  --hot-tokens N         CUDA: attention reads at most N positions (a multiple of 16, e.g. 2048)\n"
    "                         and the rest waits in pinned RAM; replaces --kv-budget-mb. Approximate.\n"
    "                         --max-seq can go to 8 times the model's positions (experimental)\n"
    "  --vram-target-gb X     hard limit of CUDA device memory in 10^9 bytes (default: auto)\n"
    "  --threads N            CPU only, 0 is automatic (default)\n"
#ifdef NABI_CLI_TOK
    "  --tokenizer PATH       tokenizer.json of Qwen3, Llama 3 or Mistral 7B, or a plugin (.so) exporting\n"
    "                         " NABI_TOKENIZER_SYMBOL "\n"
#else
    "  --tokenizer LIB.so     plugin exporting " NABI_TOKENIZER_SYMBOL "\n"
#endif
    "  --tokenizer-data PATH  passed to the plugin\n"
    "  --temperature X        0 is greedy (default 0.6)\n"
    "  --top-p X              (default 0.95)\n"
    "  --top-k N              0 is off (default 20)\n"
    "  --seed N               (default 0)\n"
    "  --help\n";

static int parse_integer(const char *name, const char *s, uint64_t max, uint64_t *out) {
    char *end;
    errno = 0;
    const unsigned long long v = strtoull(s, &end, 10);
    if (*s < '0' || *s > '9' || *end || errno || v > max)
        return complain("--%s: '%s' is not an integer from 0 to %llu", name, s, (unsigned long long)max);
    *out = v;
    return 0;
}

static int parse_real(const char *name, const char *s, double max, double *out) {
    char *end;
    const double v = strtod(s, &end);
    if (end == s || *end || !(v >= 0 && v <= max))
        return complain("--%s: '%s' is not a number from 0 to %g", name, s, max);
    *out = v;
    return 0;
}

/* 0: go on; 1: help was printed; -1: wrong usage */
static int parse_options(int argc, char **argv, options *o) {
    enum { MODEL = 1, PROMPT, PPL, MAX_TOKENS, BENCH, STATS, JSON, KV_BUDGET, VRAM_TARGET, THREADS, TOKENIZER, TOKENIZER_DATA,
           TEMPERATURE, TOP_P, TOP_K, SEED, BACKEND, SPEC, SELF_SPEC, CUDA_LIB, KV_QUANT, PRO_KV, VAULT_SAVE, VAULT_LOAD, MAX_SEQ, HOT_TOKENS, CHAT, HELP };
    static const struct option LONG[] = {
        {"model", 1, NULL, MODEL}, {"backend", 1, NULL, BACKEND}, {"spec", 0, NULL, SPEC},
        {"self-spec", 0, NULL, SELF_SPEC}, {"kv-quant", 1, NULL, KV_QUANT}, {"pro-kv", 0, NULL, PRO_KV},
        {"kv-vault-save", 1, NULL, VAULT_SAVE}, {"kv-vault-load", 1, NULL, VAULT_LOAD},
        {"cuda-lib", 1, NULL, CUDA_LIB}, {"max-seq", 1, NULL, MAX_SEQ}, {"hot-tokens", 1, NULL, HOT_TOKENS},
        {"nabi", 1, NULL, MODEL}, {"prompt", 1, NULL, PROMPT}, {"max-tokens", 1, NULL, MAX_TOKENS},
        {"bench", 0, NULL, BENCH}, {"ppl", 1, NULL, PPL}, {"stats", 0, NULL, STATS}, {"json", 0, NULL, JSON},
        {"kv-budget-mb", 1, NULL, KV_BUDGET}, {"vram-target-gb", 1, NULL, VRAM_TARGET},
        {"threads", 1, NULL, THREADS}, {"tokenizer", 1, NULL, TOKENIZER},
        {"tokenizer-data", 1, NULL, TOKENIZER_DATA}, {"temperature", 1, NULL, TEMPERATURE},
        {"top-p", 1, NULL, TOP_P}, {"top-k", 1, NULL, TOP_K}, {"seed", 1, NULL, SEED},
#ifdef NABI_CLI_TOK
        {"chat", 0, NULL, CHAT},
#endif
        {"help", 0, NULL, HELP}, {NULL, 0, NULL, 0}};
    *o = (options){.max_tokens = 256, .kv_budget_mb = 240, .sampler = {0.6f, 0.95f, 20, 0}};
    int c, at = 0, bad = 0;
    while (!bad && (c = getopt_long(argc, argv, "", LONG, &at)) != -1) {
        const char *name = c == '?' ? "" : LONG[at].name;
        uint64_t n = 0;
        double x = 0;
        switch (c) {
        case BACKEND:
            o->cuda = !strcmp(optarg, "cuda");
            if (!o->cuda && strcmp(optarg, "cpu")) bad = complain("--backend must be cpu or cuda");
            break;
        case KV_QUANT:
            o->kv_quant = !strcmp(optarg, "q8") ? NABI_CUDA_KV_Q8 : !strcmp(optarg, "q4") ? NABI_CUDA_KV_Q4 : NABI_CUDA_KV_F16;
            if (!o->kv_quant && strcmp(optarg, "fp16")) bad = complain("--kv-quant must be fp16, q8 or q4");
            break;
        case PRO_KV: o->pro_kv = 1; break;
        case VAULT_SAVE: o->vault_save = optarg; break;
        case VAULT_LOAD: o->vault_load = optarg; break;
        case SELF_SPEC: o->self_spec = 1; break;
        case SPEC: o->spec = 1; break;
        case CHAT: o->chat = 1; break;
        case CUDA_LIB: o->cuda_lib = optarg; break;
        case MODEL: o->model = optarg; break;
        case PROMPT: o->prompt = optarg; break;
        case PPL: o->ppl = optarg; break;
        case MAX_TOKENS: bad = parse_integer(name, optarg, UINT32_MAX, &o->max_tokens); break;
        case MAX_SEQ: bad = parse_integer(name, optarg, UINT32_MAX, &o->max_seq); break;
        case HOT_TOKENS: bad = parse_integer(name, optarg, NABI_KV_MAX_PAGES * NABI_CUDA_PAGE_TOKENS, &o->hot_tokens); break;
        case BENCH: o->bench = 1; break;
        case STATS: o->stats = 1; break;
        case JSON: o->json = 1; break;
        case KV_BUDGET: bad = parse_real(name, optarg, 1e9, &o->kv_budget_mb); break;
        case VRAM_TARGET: bad = parse_real(name, optarg, 1e4, &o->vram_target_gb); break;
        case THREADS: bad = parse_integer(name, optarg, MAX_THREADS, &o->threads); break;
        case TOKENIZER: o->tokenizer = optarg; break;
        case TOKENIZER_DATA: o->tokenizer_data = optarg; break;
        case TEMPERATURE:
            bad = parse_real(name, optarg, 1000, &x);
            o->sampler.temperature = (float)x;
            break;
        case TOP_P:
            bad = parse_real(name, optarg, 1, &x);
            o->sampler.top_p = (float)x;
            break;
        case TOP_K:
            bad = parse_integer(name, optarg, UINT32_MAX, &n);
            o->sampler.top_k = (uint32_t)n;
            break;
        case SEED: bad = parse_integer(name, optarg, UINT64_MAX, &o->sampler.seed); break;
        case HELP: fputs(USAGE, stdout); return 1;
        default: bad = -1; /* getopt has said why */
        }
    }
    if (!bad && optind < argc) bad = complain("unexpected argument '%s'", argv[optind]);

    if (!bad && o->self_spec && (o->cuda || o->spec))
        bad = complain("--self-spec requires CPU v3/v4 and cannot be combined with --spec");
    if (o->self_spec) o->spec = 1;
    if (!bad && o->pro_kv && !o->kv_quant)
        bad = complain("--pro-kv requires --kv-quant q8 or q4");
    if (!bad && o->hot_tokens && (!o->cuda || o->spec))
        bad = complain("--hot-tokens requires --backend cuda and cannot be combined with --spec");
    if (!bad && o->hot_tokens && (o->hot_tokens < 64 || o->hot_tokens % NABI_CUDA_PAGE_TOKENS))
        bad = complain("--hot-tokens must be a multiple of %d and at least 64", NABI_CUDA_PAGE_TOKENS);
    if (!bad && !o->model) bad = complain("--nabi is required");
    if (!bad && o->ppl && (o->prompt || o->bench || o->chat || o->spec || o->hot_tokens || o->vault_load || o->vault_save))
        bad = complain("--ppl cannot be combined with generation, --hot-tokens or KV snapshots");
    if (!bad && !o->prompt && !o->bench && !o->ppl) bad = complain("--prompt is required, except with --bench or --ppl");
    if (!bad && o->chat && !o->prompt) bad = complain("--chat needs --prompt");
    if (!bad && o->tokenizer_data && !o->tokenizer) bad = complain("--tokenizer-data needs --tokenizer");
#ifndef _OPENMP
    if (!bad && o->threads > 1) complain("built without OpenMP: --threads is ignored");
#endif
    if (bad) fputs("Try 'nabi --help'.\n", stderr);
    return bad;
}

/* Diagnose path errors before tokenizer discovery and CUDA library loading. */
static int check_model_path(const char *path) {
    struct stat st;
    if (stat(path, &st))
        return complain("cannot open .nabi model '%s': %s", path, strerror(errno));
    if (!S_ISREG(st.st_mode))
        return complain("cannot open .nabi model '%s': expected a regular file", path);
    if (st.st_size < (off_t)sizeof(nabi_file_header))
        return complain("%s: not a .nabi file or truncated header (%lld bytes)", path, (long long)st.st_size);
    return 0;
}

static int model_error(const char *path, const char *err) {
    /* The file reader includes the path, while engine validation errors may omit it. */
    size_t n = strlen(path);
    if (!strncmp(err, path, n) && !strncmp(err + n, ": ", 2)) err += n + 2;
    const char *hint = strstr(err, "checksum mismatch") || strstr(err, "truncated") ||
                       strstr(err, "not a .nabi file")
                           ? ". Check the model file or download it again" : "";
    return complain("cannot load .nabi model '%s': %s%s", path, *err ? err : "unknown error", hint);
}

/* ---- tokenizer and prompt --------------------------------------------------- */

static int is_json(const char *path) {
    const size_t n = strlen(path);
    return n >= 5 && !strcmp(path + n - 5, ".json");
}

#ifdef NABI_CLI_TOK
typedef struct {
    nabi_tok *tok;
    uint32_t eos[NABI_TOK_MAX_EOS];
    int chat, format; /* --chat: NABI_TOK_CHAT_* */
    int started;      /* the reply has begun */
} json_tokenizer;

static long json_encode(void *ctx, const char *text, size_t len, uint32_t *ids, size_t cap) {
    const json_tokenizer *t = ctx;
    if (!t->chat) return (long)nabi_tok_encode(t->tok, text, len, NABI_TOK_BOS, ids, cap);
    const nabi_tok_message m = {.role = "user", .content = text};
    const nabi_tok_chat_options o = {.add_generation_prompt = 1};
    const int64_t n = nabi_tok_chat_as(t->format, &m, 1, &o, NULL, 0);
    char *all = n < 0 ? NULL : malloc((size_t)n + 1);
    if (!all) return -1;
    nabi_tok_chat_as(t->format, &m, 1, &o, all, (size_t)n);
    const long got = (long)nabi_tok_encode(t->tok, all, (size_t)n, NABI_TOK_BOS, ids, cap);
    free(all);
    return got;
}

static long json_decode(void *ctx, uint32_t id, char *bytes, size_t cap) {
    json_tokenizer *t = ctx;
    size_t len = 0;
    if (t->chat && !t->started) { /* without the space that separates a reply of Mistral from [/INST] */
        const long n = (long)nabi_tok_decode(t->tok, &id, 1, 0, bytes, cap);
        t->started = n >= 0 && (size_t)n <= cap;
        return n;
    }
    const char *p = nabi_tok_bytes(t->tok, id, &len);
    if (!p) return 0; /* the head is wider than the vocabulary */
    memcpy(bytes, p, len < cap ? len : cap);
    return (long)len;
}

static void json_close(void *ctx) {
    nabi_tok_free(((json_tokenizer *)ctx)->tok);
    free(ctx);
}

static int open_json(const options *o, const char *path, nabi_tokenizer *out) {
    char err[256] = "failed to load";
    json_tokenizer *t = calloc(1, sizeof *t);
    if (!t) return complain("out of memory");
    if (!(t->tok = nabi_tok_load(path, err, sizeof err))) {
        free(t);
        return complain("tokenizer: %s", err);
    }
    t->chat = o->chat;
    t->format = nabi_tok_chat_format(t->tok);
    *out = (nabi_tokenizer){t, json_encode, json_decode, json_close, t->eos, nabi_tok_eos(t->tok, t->eos)};
    if (o->chat && t->format == NABI_TOK_CHAT_NONE)
        return complain("--chat: %s has the control tokens of no known chat format", path);
    return 0;
}
#else
static int open_json(const options *o, const char *path, nabi_tokenizer *out) {
    (void)o;
    (void)out;
    return complain("tokenizer: %s: this nabi was built without -DNABI_CLI_TOK and takes plugins only", path);
}
#endif

static int open_tokenizer(const options *o, void **lib, nabi_tokenizer *tok) {
    if (!o->tokenizer) {
        /* Preserve raw IDs, including when a tokenizer is installed. */
        if (!o->ppl && !o->chat && (!o->cuda || !o->prompt || !o->prompt[strspn(o->prompt, "0123456789, \t\r\n")])) return 0;
        const char *slash = strrchr(o->model, '/');
        size_t dir = slash ? (size_t)(slash + 1 - o->model) : 0;
        char *path = malloc(dir + sizeof "tokenizer.json");
        if (!path) return complain("out of memory");
        memcpy(path, o->model, dir);
        strcpy(path + dir, "tokenizer.json");
        int rc = open_json(o, path, tok);
        free(path);
        return rc;
    }
    if (is_json(o->tokenizer)) return open_json(o, o->tokenizer, tok);
    if (o->chat) return complain("--chat needs a tokenizer.json, not a plugin");
    /* dlopen() searches the system directories for a name without a slash. */
    char err[256] = "failed to start", *path = malloc(strlen(o->tokenizer) + 3);
    if (!path) return complain("out of memory");
    sprintf(path, "%s%s", strchr(o->tokenizer, '/') ? "" : "./", o->tokenizer);
    *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    free(path);
    if (!*lib) return complain("tokenizer: %s", dlerror());
    nabi_tokenizer_open init;
    *(void **)&init = dlsym(*lib, NABI_TOKENIZER_SYMBOL);
    if (!init) return complain("tokenizer: %s does not export " NABI_TOKENIZER_SYMBOL, o->tokenizer);
    if (init(o->tokenizer_data, tok, err, sizeof err)) {
        memset(tok, 0, sizeof *tok);
        return complain("tokenizer: %s", err);
    }
    if (!tok->encode || !tok->decode) return complain("tokenizer: %s lacks encode or decode", o->tokenizer);
    return 0;
}

static int parse_ids(const char *s, uint32_t *ids, size_t *n) {
    for (*n = 0;;) {
        s += strspn(s, ", \t\r\n");
        if (!*s) return 0;
        char *end;
        errno = 0;
        const unsigned long long v = strtoull(s, &end, 10);
        if (*s < '0' || *s > '9' || (*end && !strchr(", \t\r\n", *end)))
            return complain("without --tokenizer, --prompt must be token ids such as \"1,2,3\"");
        ids[(*n)++] = errno || v > UINT32_MAX ? UINT32_MAX : (uint32_t)v; /* never a valid id */
        s = end;
    }
}

static int make_prompt(const char *text, size_t len, const nabi_tokenizer *tok, uint32_t vocab, uint32_t **out, size_t *n) {
    size_t cap = text ? len / 2 + 1 : BENCH_PROMPT; /* ids are separated by one byte or more */
    if (cap > SIZE_MAX / sizeof(uint32_t)) return complain("input too large");
    uint32_t *ids = malloc(cap * sizeof *ids);
    if (!(*out = ids)) return complain("out of memory");
    if (!text) {
        for (*n = 0; *n < BENCH_PROMPT; ++*n) ids[*n] = (uint32_t)(*n * 7919 % vocab);
    } else if (!tok->encode) {
        if (parse_ids(text, ids, n)) return -1;
    } else {
        long got = tok->encode(tok->ctx, text, len, ids, cap);
        if (got > 0 && (size_t)got > cap) {
            cap = (size_t)got;
            if (cap > SIZE_MAX / sizeof *ids) return complain("too many tokens");
            if (!(ids = realloc(ids, cap * sizeof *ids))) return complain("out of memory");
            *out = ids;
            got = tok->encode(tok->ctx, text, len, ids, cap);
        }
        if (got < 0 || (size_t)got > cap) return complain("the tokenizer cannot encode the prompt");
        *n = (size_t)got;
    }
    if (!*n) return complain("the prompt is empty");
    for (size_t i = 0; i < *n; i++)
        if (ids[i] >= vocab) return complain("prompt token %zu is outside the vocabulary of %u", i, vocab);
    return 0;
}

/* Tokenize once so that neither line breaks nor context boundaries split BPE merges. */
static int read_corpus(const char *path, const nabi_tokenizer *tok, uint32_t vocab, uint32_t **ids, size_t *n) {
    if (!tok->encode) return complain("--ppl needs a tokenizer");
    FILE *f = fopen(path, "rb");
    if (!f) return complain("cannot open '%s': %s", path, strerror(errno));
    struct stat st;
    int rc;
    if (fstat(fileno(f), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 || (uint64_t)st.st_size > SIZE_MAX) {
        rc = complain("--ppl needs a nonempty regular file");
    } else {
        const size_t bytes = (size_t)st.st_size;
        char *text = malloc(bytes);
        if (!text) rc = complain("out of memory reading '%s'", path);
        else if (fread(text, 1, bytes, f) != bytes) rc = complain("cannot read '%s'", path);
        else rc = make_prompt(text, bytes, tok, vocab, ids, n);
        free(text);
    }
    fclose(f);
    if (!rc && *n < 2) return complain("--ppl needs at least two tokens");
    return rc;
}

/* ---- generation -------------------------------------------------------------- */

static volatile sig_atomic_t interrupted;
static void on_signal(int sig) {
    (void)sig;
    interrupted = 1;
}

typedef struct {
    const options *o;
    const nabi_tokenizer *tok;
    uint32_t *ids; /* the new tokens and when they came */
    uint64_t *ns;
    size_t n;
    uint64_t prompt_ns, prefix_ns;
    size_t prompt_done;
    buffer text; /* all of it with --json, else the last token */
    int failed;
} output;

static int on_token(void *user, const nabi_run_event *e) {
    output *out = user;
    if (e->is_prompt) {
        out->prompt_ns = out->prefix_ns + e->ns;
        out->prompt_done++;
        return interrupted;
    }
    out->ids[out->n] = e->token;
    out->ns[out->n++] = e->ns;
    if (out->o->bench) return interrupted;
    if (!out->tok->decode) {
        if (!out->o->json) printf("%s%u", out->n > 1 ? " " : "", e->token);
    } else {
        for (size_t i = 0; i < out->tok->n_eos; i++)
            if (out->tok->eos[i] == e->token) return interrupted; /* not part of the text */
        buffer *b = &out->text;
        if (!out->o->json) b->len = 0;
        if (reserve(b, 64)) return out->failed = 1;
        long len = out->tok->decode(out->tok->ctx, e->token, b->data + b->len, b->cap - b->len);
        if (len > 0 && (size_t)len > b->cap - b->len) {
            if (reserve(b, (size_t)len)) return out->failed = 1;
            len = out->tok->decode(out->tok->ctx, e->token, b->data + b->len, b->cap - b->len);
        }
        if (len < 0 || (size_t)len > b->cap - b->len) {
            complain("the tokenizer cannot decode token %u", e->token);
            return out->failed = 1;
        }
        b->len += (size_t)len;
        if (!out->o->json) fwrite(b->data, 1, b->len, stdout);
    }
    if (!out->o->json && fflush(stdout)) return out->failed = 1; /* reported by main() */
    return interrupted;
}

/* The engine header is C-only at the call boundary. Keep dlsym signatures in
 * sync with it without introducing any link-time CUDA dependency. */
typedef struct {
    void *lib;
    nabi_cuda *engine;
    nabi_cuda_spec *history;
    nabi_cuda_spec_stats stats;
    uint64_t positions, capacity; /* decoded; at most */
#define API(name) __typeof__(&nabi_cuda_##name) name
    API(create);
    API(destroy);
    API(reset);
    API(error);
    API(plan_panels);
    API(pro_kv_window);
    API(step);
    API(vault_save);
    API(vault_load);
    API(prefill);
    API(tiered_stats);
    API(spec_open);
    API(spec_close);
    API(spec_append);
    API(spec_step);
    API(spec_get_stats);
#undef API
} cuda_api;

static int load_cuda(cuda_api *g, const options *o) {
    g->lib = dlopen(o->cuda_lib ? o->cuda_lib : "libnabi_cuda.so", RTLD_NOW | RTLD_LOCAL);
    if (!g->lib) return complain("CUDA: %s (build with make nabi-cuda or set --cuda-lib)", dlerror());
#define LOAD(name) do { \
    void *symbol = dlsym(g->lib, "nabi_cuda_" #name); \
    _Static_assert(sizeof symbol == sizeof g->name, "POSIX function pointer size"); \
    memcpy(&g->name, &symbol, sizeof symbol); \
    if (!g->name) return complain("CUDA library does not export nabi_cuda_" #name); \
} while (0)
    LOAD(create);
    LOAD(destroy);
    if (o->ppl) LOAD(reset);
    LOAD(error);
    LOAD(plan_panels);
    if (o->pro_kv) LOAD(pro_kv_window); /* an older library would silently ignore the option */
    LOAD(step);
    if (o->vault_save) LOAD(vault_save);
    if (o->vault_load) LOAD(vault_load);
    LOAD(prefill);
    if (o->hot_tokens) LOAD(tiered_stats);
    if (o->spec) {
        LOAD(spec_open);
        LOAD(spec_close);
        LOAD(spec_append);
        LOAD(spec_step);
        LOAD(spec_get_stats);
    }
#undef LOAD
    return 0;
}

/* Translate the CLI's KV-only cap to the engine's whole-device budget.
 * The engine checks all tensor shapes and dtypes again at upload. */
static int open_cuda(cuda_api *g, const options *o, nabi_run_memory *m, nabi_file_header *header) {
    if (load_cuda(g, o)) return -1;
    char err[512] = "";
    nabi_file *f = nabi_file_open(o->model, err, sizeof err);
    if (!f) return model_error(o->model, err);
    const nabi_file_header *h = nabi_file_info(f);
    *header = *h;
    const nabi_file_tensor *q = nabi_file_find(f, "model.layers.0.self_attn.q_proj.nabi_panels");
    const nabi_file_tensor *embed = nabi_file_find(f, "model.embed_tokens.weight");
    uint32_t dtype = q ? q->dtype : 0;
    nabi_run_shape shape = {
        .n_layers = h->n_layers, .hidden = h->hidden, .intermediate = h->intermediate,
        .heads = h->heads, .kv_heads = h->kv_heads, .head_dim = h->head_dim, .vocab = h->vocab,
        .embed_dtype = embed ? embed->dtype : 0, .head_dtype = NABI_DTYPE_Q8_0,
        .kv_dtype = o->kv_quant == NABI_CUDA_KV_Q4 ? NABI_DTYPE_Q4_0 : o->kv_quant ? NABI_DTYPE_Q8_0 : NABI_DTYPE_F16,
        .max_positions = h->max_positions, .kv_budget_bytes = (uint64_t)llround(o->kv_budget_mb * 1e6),
        .max_seq = o->max_seq, .no_qk_norm = (h->flags & NABI_FILE_NO_QK_NORM) != 0, .pro_kv = o->pro_kv
    };
    if (h->version == NABI_FILE_VERSION_MOE) {
        shape.num_experts = h->num_experts;
        shape.num_experts_per_tok = h->num_experts_per_tok;
        shape.moe_intermediate = h->moe_intermediate;
    }
    /* A file with YaRN has its full range already. */
    const uint64_t stretch = h->flags & NABI_FILE_YARN ? 1 : NABI_CUDA_MAX_STRETCH;
    nabi_file_close(f);
    nabi_cuda_vram v = {0};
    const uint64_t positions = shape.max_positions;
    if (o->hot_tokens) {
        if (!shape.max_seq) shape.max_seq = positions ? positions : o->hot_tokens;
        if (positions && shape.max_seq > stretch * positions)
            return complain("--max-seq is above %llu, %d times the positions of this model",
                            (unsigned long long)(stretch * positions), (int)stretch);
        if (positions && shape.max_seq > positions) shape.max_positions = (uint32_t)shape.max_seq;
        const uint64_t row = o->kv_quant == NABI_CUDA_KV_Q4 ? 72 : o->kv_quant ? 136 : 256; /* per head and position */
        shape.kv_budget_bytes = o->hot_tokens * shape.n_layers * 2 * shape.kv_heads * row;
    } else if (positions && shape.max_seq > positions) {
        return complain("--max-seq is above the %llu positions of this model; --hot-tokens allows more",
                        (unsigned long long)positions);
    }
    const uint64_t vram_budget = o->vram_target_gb > 0 ? (uint64_t)llround(o->vram_target_gb * 1e9) : (~0ull >> 1);
    if (!shape.kv_budget_bytes || g->plan_panels(&shape, dtype, vram_budget, 0, o->hot_tokens ? 2 : 0, &v))
        return complain("CUDA: unsupported model or insufficient VRAM or --kv-budget-mb for one page");
    nabi_cuda_options config = {.path = o->model, .device = 0, .vram_budget = v.total, .kv_quant = o->kv_quant,
                                .pro_kv = o->pro_kv,
                                .max_seq = shape.max_seq, .hot_tokens = (uint32_t)o->hot_tokens,
                                .host_tier = o->hot_tokens != 0, .track_pages = o->hot_tokens != 0,
                                .sketch_layer = o->hot_tokens ? shape.n_layers / 2 : 0};
    if (!o->hot_tokens && shape.max_seq > v.kv_tokens)
        return complain("--max-seq %llu does not fit, %llu positions do; raise --kv-budget-mb or use --hot-tokens",
                        (unsigned long long)shape.max_seq, (unsigned long long)v.kv_tokens);
    g->engine = g->create(&config, err, sizeof err);
    if (!g->engine) return model_error(o->model, err);
    g->capacity = shape.max_seq && (o->hot_tokens || shape.max_seq < v.kv_tokens) ? shape.max_seq : v.kv_tokens;
    *m = (nabi_run_memory){v.panels, v.norms, v.embed_host, v.head, v.kv, v.kv_page,
                           v.kv_frames, v.kv_tokens, v.scratch, v.total, v.embed_host, v.routers};
    return 0;
}

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

/* CPU vaults keep the last prompt token pending, as the CUDA path does. */
static int generate_cpu(nabi_run *r, output *out, const uint32_t *prompt, size_t n, size_t limit,
                        nabi_run_spec_stats *stats) {
    const options *o = out->o;
    nabi_run_sampler sampler = o->sampler;
    const uint32_t *stops = out->tok->eos;
    const size_t nstop = o->bench ? 0 : out->tok->n_eos;
    if (o->vault_save || o->vault_load) {
        uint64_t restored = 0;
        if (o->vault_load && nabi_run_vault_load(r, o->vault_load, prompt, n - 1, &restored)) return NABI_RUN_ERROR;
        const uint64_t start = now_ns();
        for (uint64_t i = restored; i + 1 < n; i++) {
            if (interrupted) return NABI_RUN_STOPPED;
            const int rc = nabi_run_step(r, prompt[i], NULL);
            if (rc) return rc;
            nabi_run_event event = {prompt[i], 1, i, now_ns() - start};
            if (on_token(out, &event)) return NABI_RUN_STOPPED;
        }
        out->prompt_done += restored;
        if (o->vault_save && nabi_run_vault_save(r, o->vault_save)) return NABI_RUN_ERROR;
        out->prefix_ns = now_ns() - start;
        prompt += n - 1;
        n = 1;
    }
    if (!o->spec)
        return nabi_run_generate(r, prompt, n, limit, &sampler, stops, nstop, on_token, out);
    uint8_t *layers = NULL;
    if (o->self_spec) {
        const uint32_t blocks = nabi_run_info(r)->n_layers;
        layers = calloc(blocks, 1);
        if (!layers) return complain("out of memory"), NABI_RUN_ERROR;
        /* Same default as nabi_self_spec.cpu_layers. */
        for (uint32_t i = 0; i < blocks / 2; i++)
            layers[i % 2 ? blocks - 1 - i / 2 : i / 2] = 1;
    }
    int rc = nabi_run_generate_drafted(r, prompt, n, limit, &sampler, stops, nstop, on_token, out, stats, layers);
    free(layers);
    return rc;
}

static int generate_cuda(cuda_api *g, output *out, const uint32_t *prompt, size_t n, size_t limit) {
    const options *o = out->o;
    nabi_run_sampler sampler = o->sampler;
    const uint32_t *stops = out->tok->eos;
    const size_t nstop = o->bench ? 0 : out->tok->n_eos;
    if (o->spec && limit) {
        g->history = g->spec_open(n + limit);
        if (!g->history || g->spec_append(g->history, prompt, n))
            return complain("cannot initialize CUDA speculative history");
    }
    const uint64_t start = now_ns();
    if (o->vault_load && g->vault_load(g->engine, o->vault_load, prompt, n - 1, &g->positions))
        return NABI_RUN_ERROR;
    /* Leave the last prompt token pending. Only its prediction advances the RNG. */
    while (g->positions < n - 1) {
        if (interrupted) return NABI_RUN_STOPPED;
        size_t left = n - 1 - g->positions;
        /* Up to the end of a pass that starts here or at the next page, so that Ctrl-C works in between. */
        uint32_t room = NABI_CUDA_PREFILL_KMAX - g->positions % NABI_CUDA_PAGE_TOKENS, k = left < room ? left : room;
        int rc = g->prefill(g->engine, prompt + g->positions, k);
        if (rc) return rc;
        g->positions += k;
        out->prompt_done = g->positions;
    }
    if (o->vault_save && g->vault_save(g->engine, o->vault_save)) return NABI_RUN_ERROR;
    uint32_t pending = prompt[n - 1];
    do {
        uint32_t ids[NABI_CUDA_KMAX], count = 1;
        int rc;
        if (g->history) {
            rc = g->spec_step(g->engine, g->history, limit - out->n, &sampler, stops, nstop, ids, &count);
        } else {
            /* Request a result even for prefill-only runs to synchronize the stream. */
            rc = g->step(g->engine, &pending, 1, NULL, limit ? &sampler : NULL, ids);
        }
        if (rc) return rc;
        g->positions += count;
        const uint64_t elapsed = now_ns() - start;
        if (!out->n) {
            out->prompt_done = n;
            out->prompt_ns = elapsed;
            if (!limit) return NABI_RUN_OK;
        }
        for (uint32_t i = 0; i < count; i++) {
            pending = ids[i];
            nabi_run_event event = {pending, 0, out->n, elapsed};
            int stop = on_token(out, &event);
            for (size_t j = 0; j < nstop; j++)
                if (pending == stops[j]) return NABI_RUN_EOS;
            if (stop) return NABI_RUN_STOPPED;
        }
    } while (out->n < limit);
    return limit < o->max_tokens ? NABI_RUN_KV_FULL : NABI_RUN_OK;
}

static int compare_u64(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

typedef struct {
    double prefill_ms;
    uint64_t peak_rss_bytes; /* zero if unavailable */
    double prefill, decode, median_ms; /* tok/s, tok/s, ms; -1 if unknown */
} speeds;

/* The first new token comes from the last prompt step, so n tokens span n - 1 decode steps.
 * Overwrites out->ns. */
static speeds measure(output *out) {
    speeds s = {.prefill_ms = out->prompt_ns / 1e6, .prefill = -1, .decode = -1, .median_ms = -1};
    struct rusage usage;
    if ((out->o->stats || out->o->json) && !getrusage(RUSAGE_SELF, &usage) && usage.ru_maxrss > 0) {
        s.peak_rss_bytes = (uint64_t)usage.ru_maxrss;
#ifndef __APPLE__
        s.peak_rss_bytes *= 1024; /* KiB on Linux, bytes on macOS */
#endif
    }
    if (out->prompt_ns) s.prefill = (double)out->prompt_done * 1e9 / (double)out->prompt_ns;
    if (out->n < 2) return s;
    const size_t gaps = out->n - 1;
    const uint64_t total = out->ns[gaps] - out->ns[0];
    if (total) s.decode = (double)gaps * 1e9 / (double)total;
    for (size_t i = 0; i < gaps; i++) out->ns[i] = out->ns[i + 1] - out->ns[i];
    qsort(out->ns, gaps, sizeof *out->ns, compare_u64);
    s.median_ms = ((double)out->ns[(gaps - 1) / 2] + (double)out->ns[gaps / 2]) / 2e6;
    return s;
}

static double acceptance_rate(const cuda_api *g) {
    return g->stats.drafted ? (double)g->stats.accepted / g->stats.drafted : 0.0;
}

static void json_model(const options *o, const nabi_file_header *h) {
    const char *slash = strrchr(o->model, '/'), *name = slash ? slash + 1 : o->model;
    fputs("{\"model\":", stdout);
    json_string(name, strlen(name));
    printf(",\"version\":%u,\"bits_per_weight\":%g,\"backend\":\"%s\",\"kv_quant\":\"%s\"",
           h->version, 8.0 * h->panel_bytes / h->panel_rows / h->panel_cols, o->cuda ? "cuda" : "cpu",
           o->kv_quant == NABI_CUDA_KV_Q4 ? "q4" : o->kv_quant == NABI_CUDA_KV_Q8 ? "q8" : "fp16");
    printf(",\"pro_kv\":%s", o->pro_kv ? "true" : "false");
    if (h->version == NABI_FILE_VERSION_MOE)
        printf(",\"num_experts\":%u,\"num_experts_per_tok\":%u,\"moe_intermediate\":%u",
               h->num_experts, h->num_experts_per_tok, h->moe_intermediate);
}

static void print_json(const options *o, const nabi_file_header *h, const cuda_api *g, nabi_run_memory m, nabi_run_stats k,
                       const output *out, const char *status, speeds s) {
    json_model(o, h);
    if (o->spec) {
        printf(",\"spec\":{\"emitted\":%u,\"passes\":%u,\"drafted\":%u,\"accepted\":%u,\"acceptance_rate\":%.17g}",
               g->stats.emitted, g->stats.passes, g->stats.drafted, g->stats.accepted, acceptance_rate(g));
    }
    printf(",\"status\":\"%s\",\"bench\":%s,\"prompt_tokens\":%zu,\"new_tokens\":%zu",
           status, o->bench ? "true" : "false", out->prompt_done, out->n);
    fputs(",\"tokens\":[", stdout);
    for (size_t i = 0; i < out->n; i++) printf("%s%u", i ? "," : "", out->ids[i]);
    fputs("],\"text\":", stdout);
    if (out->tok->decode && !o->bench) json_string(out->text.data, out->text.len);
    else fputs("null", stdout);
    printf(",\"prefill_ms\":%.6f", s.prefill_ms);
    if (s.peak_rss_bytes) printf(",\"peak_rss_bytes\":%llu", (unsigned long long)s.peak_rss_bytes);
    else fputs(",\"peak_rss_bytes\":null", stdout);
    json_rate("prefill_tok_s", s.prefill);
    json_rate("decode_tok_s", s.decode);
    json_rate("decode_ms_median", s.median_ms);
#define U(x) (unsigned long long)(x)
    printf(",\"memory\":{\"panels\":%llu,\"norms\":%llu,\"embed\":%llu,\"head\":%llu,\"kv\":%llu,\"kv_page\":%llu,"
           "\"kv_frames\":%llu,\"kv_tokens\":%llu,\"scratch\":%llu,\"device\":%llu,\"host\":%llu,\"routers\":%llu}",
           U(m.panels), U(m.norms), U(m.embed), U(m.head), U(m.kv), U(m.kv_page), U(m.kv_frames), U(m.kv_tokens),
           U(m.scratch), U(m.device), U(m.host), U(m.routers));
    printf(",\"kv\":{\"pages\":%llu,\"resident\":%llu,\"evicted\":%llu,\"prefetched\":%llu,\"host_bytes\":%llu}}\n",
           U(k.pages), U(k.resident), U(k.evicted), U(k.prefetched), U(k.host_bytes));
#undef U
}

static void print_speeds(FILE *f, nabi_run_memory m, nabi_run_stats k, const output *out, const char *status, speeds s) {
    fprintf(f, "%zu prompt tokens", out->prompt_done);
    if (s.prefill >= 0) fprintf(f, ", %.2f tok/s", s.prefill);
    if (out->o->stats) fprintf(f, " (prefill %.3f ms)", s.prefill_ms);
    fprintf(f, "\n%zu new tokens (%s)", out->n, status);
    if (s.decode >= 0) fprintf(f, ", %s%.2f tok/s, median %.2f ms", out->o->stats ? "decode " : "",
                               s.decode, s.median_ms);
    else if (out->o->stats) fputs(", decode n/a", f);
    fputc('\n', f);
    if (out->o->stats) {
        if (s.peak_rss_bytes) fprintf(f, "peak RSS %.2f MiB\n", s.peak_rss_bytes / 1048576.0);
        else fputs("peak RSS unavailable\n", f);
        fprintf(f, "KV cache: pages=%llu, resident=%llu/%llu frames, capacity=%llu tokens, "
                   "%llu bytes allocated, %llu evicted, %llu prefetched\n",
                (unsigned long long)k.pages, (unsigned long long)k.resident, (unsigned long long)m.kv_frames,
                (unsigned long long)m.kv_tokens, (unsigned long long)m.kv, (unsigned long long)k.evicted,
                (unsigned long long)k.prefetched);
    }
}

/* Cross entropy of the target under the full, unmodified output distribution. */
static double token_loss(const float *row, uint32_t vocab, uint32_t target) {
    double peak = row[0];
    for (uint32_t i = 1; i < vocab; i++)
        if (row[i] > peak) peak = row[i];
    double sum = 0;
    for (uint32_t i = 0; i < vocab; i++) sum += exp(row[i] - peak);
    return (peak - row[target]) + log(sum);
}

/* One contiguous token stream. At a reset the last target becomes the first input.
 * Thus the partial tail and all cross-window targets count, each exactly once. */
static int perplexity(const options *o, const nabi_file_header *h, cuda_api *g, nabi_run *r,
                      const uint32_t *ids, size_t n, size_t context) {
    if (!context || (o->max_seq && o->max_seq > context))
        return complain("requested --ppl context does not fit; raise --kv-budget-mb or lower --max-seq");
    const size_t vocab = h->vocab;
    const uint32_t width = o->cuda ? NABI_CUDA_KMAX : nabi_file_has_3bit(h) ? NABI3_KMAX : NABI_RUN_SPEC_K;
    float *rows = calloc(vocab, width * sizeof *rows);
    if (!rows) return complain("out of memory");
    double nll = 0;
    size_t windows = 0;
    const uint64_t start = now_ns();
    for (size_t at = 0; at < n - 1;) {
        if (o->cuda) g->reset(g->engine);
        else nabi_run_reset(r);
        const size_t end = n - 1 - at < context ? n - 1 : at + context;
        const double previous = nll;
        while (at < end) {
            const uint32_t k = end - at < width ? (uint32_t)(end - at) : width;
            const int rc = o->cuda ? g->step(g->engine, ids + at, k, rows, NULL, NULL)
                                   : nabi_run_step_k(r, ids + at, k, rows);
            if (rc) {
                free(rows);
                return complain("scoring input %zu: %s", at, rc == NABI_RUN_KV_FULL ? "KV cache full" :
                                o->cuda ? g->error(g->engine) : nabi_run_error(r));
            }
            for (uint32_t j = 0; j < k; j++)
                nll += token_loss(rows + j * vocab, h->vocab, ids[at + j + 1]);
            if (!isfinite(nll)) {
                free(rows);
                return complain("non-finite loss at inputs %zu..%zu", at, at + k - 1);
            }
            at += k;
        }
        ++windows;
        if (o->stats) fprintf(stderr, "window %zu, %zu/%zu targets, window NLL %.17g, mean NLL %.8f\n",
                              windows, at, n - 1, nll - previous, nll / at);
    }
    const double seconds = (now_ns() - start) * 1e-9;
    free(rows);
    const double mean = nll / (n - 1), ppl = exp(mean);
    if (!isfinite(ppl)) return complain("perplexity overflow");
    if (o->json) {
        json_model(o, h);
        printf(",\"tokens\":%zu,\"scored_tokens\":%zu,\"context\":%zu,\"windows\":%zu,"
               "\"tokens_crc32\":\"%08lx\",\"nll\":%.17g,\"mean_nll\":%.17g,\"ppl\":%.17g,\"seconds\":%.9f",
               n, n - 1, context, windows, crc32_z(0, (const unsigned char *)ids, n * sizeof *ids),
               nll, mean, ppl, seconds);
        json_rate("score_tok_s", seconds > 0 ? (n - 1) / seconds : -1);
        puts("}");
    } else {
        printf("PPL %.8f over %zu targets in %zu windows (context %zu, mean NLL %.8f)\n",
               ppl, n - 1, windows, context, mean);
    }
    return 0;
}

static int run(const options *o, const nabi_tokenizer *tok, nabi_run *r) {
    output out = {.o = o, .tok = tok};
    cuda_api g = {0};
    nabi_run_memory m;
    nabi_file_header header;
    uint32_t *prompt = NULL;
    size_t n_prompt = 0;
    int result = -1;
    if (o->cuda) {
        if (open_cuda(&g, o, &m, &header)) goto done;
    } else {
        nabi_run_get_memory(r, &m);
        header = *nabi_run_info(r);
    }
    const uint64_t capacity = o->cuda ? g.capacity : o->max_seq && o->max_seq < m.kv_tokens ? o->max_seq : m.kv_tokens;
    if (o->ppl) {
        if (read_corpus(o->ppl, tok, header.vocab, &prompt, &n_prompt)) goto done;
        const uint32_t limit = header.max_positions;
        result = perplexity(o, &header, &g, r, prompt, n_prompt, limit && limit < capacity ? limit : capacity);
        goto done;
    }
    if (make_prompt(o->prompt, o->prompt ? strlen(o->prompt) : 0, tok, header.vocab, &prompt, &n_prompt)) goto done;
    const char *remedy = capacity == o->max_seq || o->hot_tokens ? "--max-seq" : "--kv-budget-mb";
    if (n_prompt > capacity) {
        complain("the prompt has %zu tokens but the KV cache holds %llu; raise %s", n_prompt,
                 (unsigned long long)capacity, remedy);
        goto done;
    }
    /* The last new token is never fed back, so it needs no room in the cache. */
    const uint64_t room = capacity - n_prompt + 1;
    const size_t most = (size_t)(o->max_tokens < room ? o->max_tokens : room);
    out.ids = malloc((most + 1) * sizeof *out.ids);
    out.ns = malloc((most + 1) * sizeof *out.ns);
    if (!out.ids || !out.ns) {
        complain("out of memory");
        goto done;
    }

    struct sigaction act = {.sa_handler = on_signal, .sa_flags = (int)SA_RESETHAND}; /* the second one kills */
    sigemptyset(&act.sa_mask);
    sigaction(SIGINT, &act, NULL);
    sigaction(SIGTERM, &act, NULL);

    nabi_run_spec_stats cpu_spec = {0};
    const int rc = o->cuda ? generate_cuda(&g, &out, prompt, n_prompt, most)
                           : generate_cpu(r, &out, prompt, n_prompt, (size_t)o->max_tokens, &cpu_spec);
    if (!o->json && !o->bench) putchar('\n');
    if (out.failed) goto done;
    if (rc == NABI_RUN_ERROR) {
        const char *err = o->cuda ? g.error(g.engine) : nabi_run_error(r);
        if (err && *err) complain("%s", err);
        goto done;
    }
    const char *status = rc == NABI_RUN_EOS ? "eos" : rc == NABI_RUN_STOPPED ? "stopped"
                         : rc == NABI_RUN_KV_FULL ? "kv_full" : "length";
    const speeds s = measure(&out);
    if (g.history) g.spec_get_stats(g.history, &g.stats);
    else if (o->spec) {
        g.stats.emitted = cpu_spec.emitted;
        g.stats.passes = cpu_spec.passes;
        g.stats.drafted = cpu_spec.drafted;
        g.stats.accepted = cpu_spec.accepted;
    }
    nabi_run_stats k = {0};
    if (o->json || o->stats) {
        if (o->hot_tokens) {
            g.tiered_stats(g.engine, &k);
        } else if (o->cuda) {
            k.pages = k.resident = (g.positions + NABI_CUDA_PAGE_TOKENS - 1) / NABI_CUDA_PAGE_TOKENS;
        } else nabi_run_get_stats(r, &k);
    }
    if (o->json) {
        print_json(o, &header, &g, m, k, &out, status, s);
    } else {
        FILE *f = o->bench ? stdout : stderr;
        print_speeds(f, m, k, &out, status, s);
        if (o->spec) fprintf(f, "speculative: %u tokens in %u passes, %u/%u guesses accepted (%.1f%%)\n",
                             g.stats.emitted, g.stats.passes, g.stats.accepted, g.stats.drafted, 100 * acceptance_rate(&g));
    }
    if (rc == NABI_RUN_KV_FULL) complain("the KV cache is full; raise %s", remedy);
    result = 0;
done:
    if (g.history) g.spec_close(g.history);
    if (g.engine) g.destroy(g.engine);
    if (g.lib) dlclose(g.lib);
    free(prompt);
    free(out.ids);
    free(out.ns);
    free(out.text.data);
    return result;
}

int main(int argc, char **argv) {
    options o;
    const int parsed = parse_options(argc, argv, &o);
    if (parsed < 0) return EXIT_USAGE;

    int result = 0;
    if (!parsed) {
        void *lib = NULL;
        nabi_tokenizer tok = {0};
        nabi_run *r = NULL;
        char err[512] = "";
        result = check_model_path(o.model);
        if (!result) result = open_tokenizer(&o, &lib, &tok);
        if (!result && o.cuda) result = run(&o, &tok, NULL);
        else if (!result) {
            const nabi_run_options ro = {.path = o.model, .kv_budget_bytes = (uint64_t)llround(o.kv_budget_mb * 1e6),
                                         .max_seq = o.max_seq, .kv_dtype = o.kv_quant == 2 ? NABI_DTYPE_Q4_0
                                                     : o.kv_quant     ? NABI_DTYPE_Q8_0
                                                                      : 0,
                                         .isa = -1, .threads = (int32_t)o.threads,
                                         .pro_kv = (uint32_t)o.pro_kv};
            r = nabi_run_open(&ro, err, sizeof err);
            if (r) result = run(&o, &tok, r);
            else result = model_error(o.model, err);
        }
        nabi_run_close(r);
        if (tok.close) tok.close(tok.ctx);
        if (lib) dlclose(lib);
    }
    if (fflush(stdout) || ferror(stdout)) result = complain("cannot write the output");
    return result ? EXIT_FAILURE : EXIT_SUCCESS;
}

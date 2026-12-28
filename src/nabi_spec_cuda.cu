/* Prompt lookup and dual-engine speculation. Only the sampled IDs cross PCIe on each pass. */
#include "nabi_cuda_engine.h"
#include "nabi_ngram.h"
#include <algorithm>
#include <memory>
#include <new>

struct nabi_cuda_spec {
    std::unique_ptr<nabi_ngram, decltype(&nabi_ngram_free)> text{nullptr, nabi_ngram_free};
    uint32_t capacity = 0, pending = 0;
    nabi_cuda_spec_stats stats = {};
};

static void record_pass(nabi_cuda_spec_stats *stats, uint32_t width, const uint32_t *tokens,
                        const uint32_t *out, uint32_t count) {
    stats->passes++;
    stats->drafted += width - 1;
    stats->emitted += count;
    stats->accepted += count - 1;
    // A matching stop token ends the pass without a bonus.
    if (count < width && out[count - 1] == tokens[count]) stats->accepted++;
}

extern "C" {

nabi_cuda_spec *nabi_cuda_spec_open(uint32_t capacity) {
    nabi_ngram_config config = {};
    config.capacity = capacity;
    config.min_match = 1;
    config.max_draft = NABI_CUDA_KMAX - 1;
    std::unique_ptr<nabi_cuda_spec> s(new (std::nothrow) nabi_cuda_spec);
    if (!s || !capacity || capacity > 1u << 30) return nullptr;
    s->text.reset(nabi_ngram_new(&config));
    s->capacity = capacity;
    return s->text ? s.release() : nullptr;
}

void nabi_cuda_spec_close(nabi_cuda_spec *s) { delete s; }

int nabi_cuda_spec_append(nabi_cuda_spec *s, const uint32_t *tokens, uint32_t n) {
    if (nabi_ngram_append(s->text.get(), (const int32_t *)tokens, n)) return -1;
    if (n) s->pending = tokens[n - 1];
    return 0;
}

void nabi_cuda_spec_get_stats(const nabi_cuda_spec *s, nabi_cuda_spec_stats *out) { *out = s->stats; }

int nabi_cuda_spec_step(nabi_cuda *e, nabi_cuda_spec *s, uint32_t room, nabi_run_sampler *sampler,
                        const uint32_t *stops, uint32_t n_stops, uint32_t *out, uint32_t *count) {
    *count = 0;
    const size_t size = nabi_ngram_size(s->text.get());
    room = (uint32_t)std::min<size_t>(room, s->capacity - size);
    if (!size || !room) return NABI_RUN_ERROR;
    uint32_t tokens[NABI_CUDA_KMAX] = {s->pending}, width;
    const uint32_t g = (uint32_t)nabi_ngram_draft(s->text.get(), (int32_t *)(tokens + 1), room - 1, nullptr);
    const int rc = nabi_cuda_verify_sampled(e, tokens, g + 1, sampler, stops, n_stops, out, count, &width);
    if (rc != NABI_RUN_OK) return rc;
    const uint32_t before = s->stats.accepted;
    record_pass(&s->stats, width, tokens, out, *count);
    // Adapt to verified guesses only. KV pressure can shorten the proposed pass.
    nabi_ngram_feedback(s->text.get(), width - 1, s->stats.accepted - before);
    return nabi_cuda_spec_append(s, out, *count) ? NABI_RUN_ERROR : NABI_RUN_OK; /* cannot fail: room was checked */
}

int nabi_cuda_draft_step(nabi_cuda *e, nabi_cuda *draft, uint32_t pending, uint32_t room,
                         nabi_run_sampler *sampler, const uint32_t *stops, uint32_t n_stops,
                         uint32_t *out, uint32_t *count, nabi_cuda_spec_stats *stats) {
    *count = 0;
    nabi_kv_view target_view, draft_view;
    if (!room || e == draft || nabi_cuda_info(e)->vocab != nabi_cuda_info(draft)->vocab ||
        nabi_cuda_kv_view(e, &target_view) || nabi_cuda_kv_view(draft, &draft_view) ||
        target_view.pos != draft_view.pos) return NABI_RUN_ERROR;

    // Couple the two draws without spending any of the target's random stream.
    nabi_run_sampler proposal = sampler ? *sampler : nabi_run_sampler{};
    uint32_t tokens[NABI_CUDA_KMAX] = {pending}, proposed = 0, width;
    const uint32_t k = std::min<uint32_t>(room, NABI_CUDA_KMAX);
    while (proposed + 1 < k) {
        int rc = nabi_cuda_step(draft, tokens + proposed, 1, nullptr, sampler ? &proposal : nullptr,
                                tokens + proposed + 1);
        if (rc != NABI_RUN_OK) {
            if (nabi_cuda_rewind(draft, draft_view.pos)) return NABI_RUN_ERROR;
            return rc;
        }
        ++proposed;
    }
    int rc = (!sampler || sampler->temperature <= 0) && n_stops <= 1
        ? nabi_cuda_verify(e, tokens, k, n_stops ? stops[0] : UINT32_MAX, out, count, &width)
        : nabi_cuda_verify_sampled(e, tokens, k, sampler, stops, n_stops, out, count, &width);
    if (rc != NABI_RUN_OK) {
        if (nabi_cuda_rewind(draft, draft_view.pos)) return NABI_RUN_ERROR;
        return rc;
    }

    // Verification committed count inputs. On a bonus (also k=1), the draft
    // has yet to consume the last input. No logits are needed for that row.
    if (*count > proposed) {
        rc = nabi_cuda_step(draft, tokens + proposed, 1, nullptr, nullptr, nullptr);
        if (rc != NABI_RUN_OK) {
            if (sampler && sampler->temperature > 0) sampler->seed -= *count;
            *count = 0;
            int rollback = nabi_cuda_rewind(e, target_view.pos);
            if (nabi_cuda_rewind(draft, draft_view.pos) || rollback) return NABI_RUN_ERROR;
            return rc;
        }
    } else if (nabi_cuda_rewind(draft, draft_view.pos + *count)) {
        return NABI_RUN_ERROR;
    }
    record_pass(stats, width, tokens, out, *count);
    return NABI_RUN_OK;
}

int nabi_cuda_spec_decode(nabi_cuda *e, const uint32_t *history, uint32_t n, uint32_t limit,
                          uint32_t stop, uint32_t *out, nabi_cuda_spec_stats *stats) {
    *stats = {};
    if (!n || (uint64_t)n + limit > (1u << 30)) return NABI_RUN_ERROR;
    if (!limit) return NABI_RUN_OK;
    std::unique_ptr<nabi_cuda_spec, decltype(&nabi_cuda_spec_close)> s(nabi_cuda_spec_open(n + limit), nabi_cuda_spec_close);
    if (!s || nabi_cuda_spec_append(s.get(), history, n)) return NABI_RUN_ERROR;
    while (stats->emitted < limit) {
        uint32_t count;
        const int rc = nabi_cuda_spec_step(e, s.get(), limit - stats->emitted, nullptr, &stop, 1, out + stats->emitted, &count);
        nabi_cuda_spec_get_stats(s.get(), stats);
        if (rc != NABI_RUN_OK) return rc;
        if (out[stats->emitted - 1] == stop) break;
    }
    return NABI_RUN_OK;
}

} /* extern "C" */

/* On-disk Qwen4 prefix. The launcher verifies the model, tokenizer, n-gram table
 * and SHA-256 of this file. Bump the magic if the layout or state semantics change.
 * One normal session mark plus the PRO-KV pages that an in-memory mark shares
 * with the live engine, those of the draft layer included: it is a token behind.
 * An engine without drafts can read a prefix that has them, not the reverse. Only the used pages travel, in bounded host buffers. */
#ifndef NABI_QWEN4_WARM_H
#define NABI_QWEN4_WARM_H

#include "nabi_qwen4_session.h"
#include <cstdio>
#include <cstring>

template <class ENGINE, class COPY>
bool qwen4_warm(FILE *file, bool reading, ENGINE &e, qwen4_session<ENGINE> &session, COPY transfer) {
    auto io = [&](void *data, size_t n) {
        return reading ? fread(data, 1, n, file) == n : fwrite(data, 1, n, file) == n;
    };
    if (!e.prokv) return false;
    char magic[] = "NABIW002";
    uint32_t quant = e.quant, count = session.fed.size();
    if (!io(magic, 8) || memcmp(magic, "NABIW002", 8) || !io(&quant, 4) || quant != (uint32_t)e.quant ||
        !io(&count, 4) || count < qwen4_session<ENGINE>::FIRST_MARK || count >= (uint32_t)e.max_seq) return false;

    std::vector<int32_t> ids(count);
    if (!reading) {
        if (count != (uint32_t)e.pos) return false;
        ids = session.fed;
    }
    if (!io(ids.data(), count * sizeof(int32_t))) return false;
    for (int32_t id : ids) if (id < 0 || id >= e.vocab) return false;

    typename ENGINE::saved state;
    if (!reading) e.save(state);
    uint32_t behind = !reading && state.drafts ? state.dpos : 0; /* tokens the draft layer has read, 0 without drafts */
    if (!io(&behind, 4) || (behind && behind != count - 1) || (e.drafts && !behind)) return false;
    if (reading) {
        state.bytes.resize(e.saved_bytes());
        state.pos = count, state.dpos = behind, state.drafts = e.drafts;
        state.before[0] = ids[count - 2], state.before[1] = ids[count - 1];
    }
    if (!io(state.bytes.data(), state.bytes.size())) return false;

    std::vector<uint8_t> buffer(8 << 20);
    bool ok = true;
    e.each_cache(count, behind, [&](void *base, size_t n) {
        for (size_t at = 0; ok && at < n; at += buffer.size()) {
            size_t bytes = std::min(n - at, buffer.size());
            auto *device = static_cast<uint8_t *>(base) + at;
            if (!reading) transfer(buffer.data(), device, bytes);
            ok = io(buffer.data(), bytes);
            if (reading && ok) transfer(device, buffer.data(), bytes);
        }
    });
    if (!ok) return false;
    if (reading) {
        if (fgetc(file) != EOF || ferror(file)) return false;
        e.load(state);
        session.forget();
        session.fed = std::move(ids);
        // Keep this as the first mark, so unrelated queries can rewind to it.
        session.marks.push_back({count, std::move(state)});
    }
    return true;
}
#endif

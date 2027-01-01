/* Exercise the production serializer with host memory instead of cudaMemcpy. */
#include "nabi_qwen4_warm.h"
#include <cassert>
#include <unistd.h>

struct engine {
    struct saved { int pos, dpos; int32_t before[2]; bool drafts; std::vector<uint8_t> bytes; };
    int max_seq = 512, vocab = 256, pos = 0, quant = 4;
    bool prokv = true, drafts = true;
    int dpos = 0; /* the draft layer is a token behind */
    bool unseen = false;
    uint8_t behind[512] = {};
    int32_t before[2] = {};
    uint64_t recurrent = 0;
    std::vector<uint8_t> pages = std::vector<uint8_t>((8 << 20) + 513);
    uint8_t index[512] = {}, calibration[16] = {};
    int fed = 0;

    void reset() { recurrent = 0, pos = dpos = 0, unseen = false, before[0] = before[1] = 0; }
    void feed(const int32_t *ids, size_t n) {
        for (size_t i = 0; i < n; ++i, ++pos, ++fed) {
            int id = ids[i];
            pages[pos] = id;
            pages[(8 << 20) + pos] = id + 1;
            index[pos] = (uint8_t)(pos + id);
            if (pos < 16) calibration[pos] = id;
            recurrent = recurrent * 31 + before[0] + id;
            before[0] = before[1], before[1] = id;
            if (drafts && unseen) behind[dpos++] = id;
            unseen = drafts;
        }
    }
    template<class F> void each_state(int, F f) { f(nullptr, sizeof(recurrent)); }
    template<class F> void each_cache(int n, int n_behind, F f) {
        f(calibration, sizeof(calibration));
        f(pages.data(), (8 << 20) + n);
        f(index, n);
        if (n_behind) f(behind, n_behind);
    }
    size_t saved_bytes() { return sizeof(recurrent); }
    void save(saved &s) {
        s.pos = pos, s.dpos = dpos, s.drafts = unseen, s.before[0] = before[0], s.before[1] = before[1];
        s.bytes.resize(sizeof(recurrent));
        memcpy(s.bytes.data(), &recurrent, sizeof(recurrent));
    }
    void load(const saved &s) {
        pos = s.pos, dpos = s.dpos, unseen = s.drafts, before[0] = s.before[0], before[1] = s.before[1];
        memcpy(&recurrent, s.bytes.data(), sizeof(recurrent));
    }
};

int main() {
    for (int bits : {4, 8}) {
        engine a, b;
        a.quant = b.quant = bits;
        qwen4_session<engine> first, restored;
        std::vector<int32_t> ids;
        for (int i = 0; i < 117; i++) ids.push_back(1 + i);
        first.open(a, ids, {});
        FILE *f = tmpfile();
        assert(f && qwen4_warm(f, false, a, first, memcpy));
        long size = ftell(f);
        auto restore = [&]() { rewind(f); return qwen4_warm(f, true, b, restored, memcpy); };
        b.prokv = false;
        assert(!restore());
        b.prokv = true;
        b.quant = 0;
        assert(!restore());
        b.quant = bits;
        b.max_seq = ids.size();
        assert(!restore());
        b.max_seq = 256;
        assert(restore() && b.fed == 0 && b.pos == a.pos && b.recurrent == a.recurrent);
        assert(b.pages == a.pages && !memcmp(a.index, b.index, sizeof(a.index)));
        assert(!memcmp(a.calibration, b.calibration, sizeof(a.calibration)));
        assert(restored.fed == ids && restored.marks.size() == 1);
        assert(b.dpos == a.dpos && b.dpos == (int)ids.size() - 1 && b.unseen && !memcmp(a.behind, b.behind, sizeof(a.behind)));
        // Repeated branches evict all marks except the restored one. Compare
        // each branch with a full cold prefill, including the two-token history.
        for (int branch = 1; branch <= 12; ++branch) {
            auto prompt = ids;
            prompt.insert(prompt.end(), {branch, 31, 32, 33});
            b.fed = 0;
            assert(restored.open(b, prompt, {ids.size() + 2}) == ids.size());
            a.reset(), a.feed(prompt.data(), prompt.size());
            assert(b.fed == 4 && b.recurrent == a.recurrent && b.pages == a.pages);
            assert(b.dpos == a.dpos && !memcmp(a.behind, b.behind, sizeof(a.behind)));
        }
        b.drafts = false; // `serve --no-spec` with the same snapshot
        assert(restore() && !b.unseen && b.recurrent != 0);
        b.drafts = true;
        assert(!fseek(f, 0, SEEK_END) && fputc(0, f) != EOF && !restore()); // trailing bytes
        assert(!ftruncate(fileno(f), size - 1) && !restore());             // missing tail
        rewind(f);
        assert(fputc('X', f) != EOF && !restore());                         // wrong version
        fclose(f);
        // A prefix without the draft layer must not reach an engine that drafts.
        engine plain;
        plain.drafts = false, plain.quant = bits;
        qwen4_session<engine> bare;
        bare.open(plain, ids, {});
        f = tmpfile();
        assert(f && qwen4_warm(f, false, plain, bare, memcpy) && !restore());
        b.drafts = false;
        assert(restore() && b.pos == (int)ids.size());
        fclose(f);
    }
}

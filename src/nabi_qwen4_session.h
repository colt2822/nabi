/*
 * nabi_qwen4_session.h - which part of a prompt the Qwen4 engine has read already.
 *
 * A conversation comes back with every turn: the same tokens and some more. The keys and values of a token stay at its
 * position, but the recurrent states only exist for the last token that was read, so the engine can go on from there or
 * from a mark, which is a copy of them. A mark counts as long as the tokens before it are those whose keys and values are
 * in the cache. The first mark, normally the end of the system prompt and its tools, outlives the later ones.
 *
 * ENGINE: reset(), feed(ids, n), save(saved &), load(const saved &), and a type `saved`. Plain C++, tested without a GPU by
 * tests/test_nabi_qwen4_serve.py.
 */
#ifndef NABI_QWEN4_SESSION_H
#define NABI_QWEN4_SESSION_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

template <class ENGINE> struct qwen4_session {
    enum { MARKS = 4, FIRST_MARK = 16 }; /* PRO-KV centers its keys by the first 16 tokens */
    struct mark { size_t at; typename ENGINE::saved state; };
    std::vector<int32_t> fed; /* the tokens whose keys and values are in the cache */
    std::vector<mark> marks;  /* by position, none behind the end of `fed` */

    struct plan { size_t from, same; int mark; }; /* mark -1: go on from the last token, or from nothing if `from` is 0 */
    plan match(const std::vector<int32_t> &ids) const {
        const size_t most = std::min(fed.size(), ids.size());
        const size_t same = std::mismatch(fed.begin(), fed.begin() + most, ids.begin()).first - fed.begin();
        if (same == fed.size() && same < ids.size()) return {same, same, -1};
        for (int i = (int)marks.size() - 1; i >= 0; i--) /* at least one token must be read, for its logits */
            if (marks[i].at <= same && marks[i].at < ids.size()) return {marks[i].at, same, i};
        return {0, same, -1};
    }

    /* Reads what is new in `ids` and returns how many tokens were not. */
    size_t open(ENGINE &E, const std::vector<int32_t> &ids, std::vector<size_t> cuts) {
        const plan p = match(ids);
        if (p.mark >= 0) E.load(marks[p.mark].state);
        else if (!p.from) E.reset();
        /* the positions behind `from` are written again, so marks there no longer describe the cache */
        while (!marks.empty() && marks.back().at > p.from) marks.pop_back();
        size_t at = p.from;
        std::sort(cuts.begin(), cuts.end());
        for (size_t cut : cuts) {
            if (cut <= at || cut >= ids.size() || cut < FIRST_MARK) continue;
            E.feed(ids.data() + at, cut - at), at = cut;
            if (marks.size() == MARKS) marks.erase(marks.begin() + 1);
            marks.emplace_back();
            marks.back().at = at;
            E.save(marks.back().state);
        }
        E.feed(ids.data() + at, ids.size() - at);
        fed = ids;
        return p.from;
    }

    void forget() { fed.clear(), marks.clear(); }
};

#endif

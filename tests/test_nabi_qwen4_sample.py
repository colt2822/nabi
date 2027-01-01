"""Tokens drawn on the card (src/nabi_qwen4_sample.cuh) against src/nabi_sample.c, without a GPU.

The kernels run on the emulated warps of cuda_emulator.py. For many settings the tokens that can be drawn must be exactly those of
nabi_sample_probs(), and the frequencies of a few thousand draws must fit its probabilities."""
import shutil
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import cuda_emulator as base  # noqa: E402
import test_nabi_qwen4_prefill as prefill  # noqa: E402

PROGRAM = r"""
#include "nabi_qwen4_sample.cuh"
extern "C" {
#include "nabi_sample.h"
}
#include <random>
#include <string>
#include <vector>
static std::mt19937_64 rng(5);
static int bad = 0;
#define EXPECT(ok, ...) do { if (!(ok)) bad++, printf(__VA_ARGS__), putchar('\n'); } while (0)
struct card {
    enum { K = 3 };
    int vocab;
    std::vector<float> x;
    std::vector<unsigned long long> key;
    std::vector<int32_t> token;
    pick_state *picks; draw_state *state;
    explicit card(int v) : vocab(v), x((size_t)K * v), key(K), token(K) {
        picks = (pick_state *)aligned_alloc(128, sizeof(pick_state) * K), state = (draw_state *)calloc(K, sizeof(draw_state));
        memset(picks, 0, sizeof(pick_state) * K);
    }
    draw_args args(float t, int k, float p) { return {x.data(), key.data(), vocab, K, k, p, t > 0 ? 1 / t : 0, token.data(), picks, state}; }
    void run(float t, int k, float p, int seed = 1) { for (int r = 0; r < K; r++) key[r] = draw_key(seed, 100 + r, 0); draw(args(t, k, p), nullptr); }
};
static std::vector<float> probs(const float *x, int vocab, float t, int k, float p) {
    nabi_sample_config c = nabi_sample_defaults(vocab);
    c.temperature = t, c.top_k = k, c.top_p = p;
    std::vector<uint64_t> memory(nabi_sample_bytes(&c) / 8 + 1);
    nabi_sampler *s = nabi_sample_init(memory.data(), memory.size() * 8, &c);
    std::vector<float> out(vocab);
    EXPECT(s && nabi_sample_probs(s, x, out.data()) > 0, "no reference");
    return out;
}
static void fill(card &c, float spread, float shift) {
    std::normal_distribution<float> n;
    for (float &v : c.x) v = shift + spread * n(rng);
    for (int r = 0; r < c.K; r++) for (int i = 0; i < 12; i++) c.x[(size_t)r * c.vocab + rng() % c.vocab] = shift + spread * (3.5f + 0.2f * i); /* a few likely ones */
}
int main(int argc, char **argv) {
    const std::string what = argc > 1 ? argv[1] : "";
    if (what == "sets") { /* what may be drawn, for every kind of setting */
        int cases = 0;
        for (int vocab : {320, 9000}) for (float spread : {0.01f, 2.5f, 9.0f}) for (float t : {0.1f, 1.0f, 2.0f}) for (int k : {0, 2, 20, 300, 100000}) for (float p : {0.0f, 0.5f, 0.95f, 1.0f}) {
            if (cases++ % (vocab == 9000 ? 7 : 3)) continue; /* a part of them, with every value of every setting */
            card c(vocab);
            fill(c, spread, vocab == 320 ? -20 : 15);
            for (int i = 0; i < 40; i++) c.x[rng() % c.x.size()] = -INFINITY;
            c.run(t, k, p);
            for (int r = 0; r < c.K; r++) {
                const float *x = &c.x[(size_t)r * vocab];
                const std::vector<float> want = probs(x, vocab, t, k, p);
                int missing = 0, extra = 0; /* rounding may move the last token of top-p: at most one, of hardly any difference */
                double off = 0;
                for (int i = 0; i < vocab; i++) {
                    const bool in = x[i] > -INFINITY && draw_distance(c.state[r].top, x[i]) <= c.state[r].cut[1];
                    if (in != (want[i] > 0)) {
                        const double w = exp(((double)x[i] - c.state[r].top) / t);
                        if (w < 1e-12) continue;
                        (in ? extra : missing)++, off += want[i];
                    }
                }
                EXPECT(missing + extra <= (p < 1 && p > 0), "vocab %d spread %g T %g k %d p %g: %d missing, %d extra", vocab, spread, t, k, p, missing, extra);
                EXPECT(c.token[r] >= 0 && c.token[r] < vocab && x[c.token[r]] > -INFINITY && draw_distance(c.state[r].top, x[c.token[r]]) <= c.state[r].cut[1], "token %d is cut", c.token[r]);
                for (unsigned long long v : c.state[r].bin) EXPECT(!v, "a histogram was not cleared");
            }
        }
    } else if (what == "frequencies") {
        struct { float t; int k; float p; } sets[] = {{1, 20, 0.95f}, {0.7f, 0, 0.9f}, {1.5f, 50, 1}};
        for (auto s : sets) {
            card c(640);
            fill(c, 1.5f, 3);
            c.run(s.t, s.k, s.p);
            std::vector<std::vector<int>> seen(c.K, std::vector<int>(c.vocab));
            const int draws = 2500;
            for (int i = 0; i < draws; i++) { /* the cuts stay, only the race is run again */
                for (int r = 0; r < c.K; r++) c.key[r] = draw_key(i, 7 + r, 0);
                const draw_args a = c.args(s.t, s.k, s.p);
                draw_pick_kernel<<<c.K * PICK_BLOCKS, BLOCK, 0, nullptr>>>(a);
                for (int r = 0; r < c.K; r++) seen[r][c.token[r]]++;
            }
            for (int r = 0; r < c.K; r++) {
                const std::vector<float> want = probs(&c.x[(size_t)r * c.vocab], c.vocab, s.t, s.k, s.p);
                double chi = 0, rest = 0, others = 0;
                int cells = 0;
                for (int i = 0; i < c.vocab; i++) {
                    const double e = want[i] * draws;
                    if (e < 8) rest += e, others += seen[r][i];
                    else chi += (seen[r][i] - e) * (seen[r][i] - e) / e, cells++;
                }
                if (rest > 8) chi += (others - rest) * (others - rest) / rest, cells++;
                const double f = cells - 1, limit = f + 4 * sqrt(2 * f) + 8; /* far out: a wrong kernel is off by much more */
                EXPECT(cells > 3 && chi < limit, "T %g k %d p %g row %d: chi2 %.1f with %d cells", s.t, s.k, s.p, r, chi, cells);
            }
        }
    } else {
        card c(4000);
        fill(c, 2, 0);
        c.x[10] = c.x[3999] = c.x[77] = 50;                        /* equal logits: the lowest id */
        c.x[2 * 4000 + 5] = 60;
        int32_t best[3];
        pick_kernel<<<c.K * PICK_BLOCKS, BLOCK, 0, nullptr>>>(c.x.data(), c.vocab, best, c.picks);
        c.run(0, 20, 0.95f);
        for (int r = 0; r < c.K; r++) EXPECT(best[r] == c.token[r], "row %d: greedy %d, drawn %d", r, best[r], c.token[r]);
        EXPECT(c.token[0] == 10 && c.token[2] == 5, "wrong greedy tokens");
        c.run(1, 1000, 0.9f, 3);
        const std::vector<int32_t> first = c.token;
        c.run(1, 1000, 0.9f, 3);
        EXPECT(first == c.token, "a seed must give the same tokens");
        /* edits */
        std::vector<uint32_t> allowed(125);
        for (int i : {3, 64, 3999}) allowed[i >> 5] |= 1u << (i & 31);
        logits_mask_kernel<<<7, BLOCK, 0, nullptr>>>(c.x.data(), 4000, allowed.data());
        for (int i = 0; i < 4000; i++) EXPECT((c.x[i] > -INFINITY) == (i == 3 || i == 64 || i == 3999), "mask at %d", i);
        const logit_bias bias[] = {{3999, -INFINITY}, {64, 100.0f}, {7, 5.0f}};
        logits_bias_kernel<<<1, BLOCK, 0, nullptr>>>(c.x.data(), bias, 3);
        c.run(0, 0, 1);
        EXPECT(c.token[0] == 64, "token %d after edits", c.token[0]);
        for (int i = 0; i < 4000; i++) c.x[i] = -INFINITY;
        c.x[4000 + 9] = NAN;
        for (float t : {0.0f, 1.0f}) {
            c.run(t, 20, 0.9f);
            EXPECT(c.token[0] == DRAW_NOTHING && c.token[1] == DRAW_NOT_FINITE && c.token[2] >= 0, "%d %d %d", c.token[0], c.token[1], c.token[2]);
        }
    }
    printf("%d wrong\n", bad);
    return bad != 0;
}
"""


@unittest.skipUnless(shutil.which("g++") and shutil.which("gcc"), "needs gcc and g++")
class Draw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        d = Path(tmp.name)
        (d / "cuda_runtime.h").write_text(base.CUDA_RUNTIME_H + prefill.EXTRA)
        (d / "cuda_fp16.h").write_text(base.CUDA_FP16_H + "static inline __half __ushort_as_half(uint16_t v) { return {v}; }\n")
        for name in ("nabi_cuda_ops.cuh", "nabi3_cuda_ops.cuh", "nabi_qwen4_sample.cuh"):
            text = (ROOT / "src" / name).read_text().replace('"+l"', '"+r"').replace("PICK_BLOCKS = 64", "PICK_BLOCKS = 8")  # fibers are slow
            (d / name).write_text(prefill.launches(text))
        (d / "main.cpp").write_text(prefill.launches(PROGRAM))
        objects = []
        for name, flags in (("nabi_kernel", ["-mf16c"]), ("nabi_sample", [])):
            objects.append(d / f"{name}.o")
            subprocess.run(["gcc", "-O2", *flags, f"-I{ROOT / 'include'}", "-c", ROOT / f"src/{name}.c", "-o", objects[-1]], check=True)
        r = subprocess.run(["g++", "-std=c++17", "-w", "-O2", "-mavx2", "-mfma", "-mf16c", "-ffp-contract=off", f"-I{d}", f"-I{ROOT / 'include'}", d / "main.cpp", *objects,
                            "-o", d / "draw"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[:6000])
        cls.program = d / "draw"

        with ThreadPoolExecutor(3) as pool:
            jobs = {what: pool.submit(subprocess.run, [cls.program, what], capture_output=True, text=True, timeout=300) for what in ("sets", "frequencies", "rest")}
            cls.results = {what: job.result() for what, job in jobs.items()}

    def run_part(self, what):
        r = self.results[what]
        self.assertEqual(r.returncode, 0, r.stdout[:3000] + r.stderr[-2000:])

    def test_what_can_be_drawn(self):
        self.run_part("sets")

    def test_how_often(self):
        self.run_part("frequencies")

    def test_greedy_edits_and_errors(self):
        self.run_part("rest")


if __name__ == "__main__":
    unittest.main()

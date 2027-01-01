"""KV prefix reuse across turns in tools/nabi_serve.py: on a tiny v4 file with the CPU engine, every reply with a warm cache must be
that of a server that has seen nothing. Needs no GPU."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import nabi_serve as sv  # noqa: E402
import test_nabi_moe as moe  # noqa: E402
import test_nabi_ollama_and_webui as http  # noqa: E402
import test_nabi_tok as toy  # noqa: E402

SYSTEM = {"role": "system", "content": "A system prompt that every conversation shares."}


class Reuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        d, dims = Path(tmp.name), moe.moe_dims(5, 2, 128, vocab=320)
        cls.model = moe.write_model(d / "model.nabi", dims, moe.make_tensors(dims))
        (d / "tokenizer.json").write_text(json.dumps(toy.train(10)))

    def backend(self, *args):
        b = sv.open_backend(sv.parse_args(["--nabi", str(self.model), "--threads", "1", "--ctx", "1024", *args]))
        self.addCleanup(b.close)
        return b

    def reply(self, backend, messages, metrics=None, **more):
        """(tokens, cached, prompt)"""
        requests = sv.Requests(backend, dict(temperature=0, top_p=1, top_k=0, min_p=0, max_tokens=12, thinking=False))
        job, _ = requests.chat({"messages": messages, **more})
        run, out = sv.Decoding(backend, metrics or sv.Metrics(), job), []
        sample = backend.sample
        backend.sample = lambda *a: out.append(sample(*a)) or out[-1]
        try:
            self.assertTrue(run.prefill())
            while run.step() is None:
                pass
        finally:
            del backend.sample
        return out, job.cached, len(job.ids)

    def test_same_replies_as_without_a_cache(self):
        user = lambda text: {"role": "user", "content": text}
        said = lambda text: {"role": "assistant", "content": text}
        turns = [[SYSTEM, user("First question?")],
                 [SYSTEM, user("First question?"), said("An answer that the client has edited."), user("Second?")],
                 [SYSTEM, user("First question?"), said("An answer that the client has edited."), user("Second, asked again?")],
                 [SYSTEM, user("First question?"), said("An answer that the client has edited."), user("Second, asked again?")],
                 [SYSTEM, user("Another conversation.")],
                 [user("None of it.")]]
        for args in ((), ("--kv-dtype", "f32"), ("--kv-quant", "q8"), ("--kv", "pro-q4"), ("--kv", "pro-q8"), ("--spec",)):
            with self.subTest(args=args):
                warm, metrics, cached = self.backend(*args), sv.Metrics(), []
                for messages in turns:
                    out, n, prompt = self.reply(warm, messages, metrics)
                    fresh, none, _ = self.reply(self.backend(*args), messages)
                    self.assertEqual((out, none), (fresh, 0))
                    cached.append(n)
                self.assertEqual(cached[0], 0)
                self.assertTrue(all(n >= sv.REUSE for n in cached[1:5]), cached)
                self.assertLess(cached[1], cached[2])
                self.assertGreater(cached[3], cached[2])
                self.assertEqual(self.reply(warm, messages, metrics, cache_prompt=False), (fresh, 0, prompt))
                p = metrics.prefixes
                self.assertEqual((p["lookups"], p["hits"], p["tokens"]), (6, sum(n > 0 for n in cached), sum(cached)))

    def test_common_prefix(self):
        for a, b, n in (([], [1], 0), ([1, 2], [1, 2, 3], 2), ([1, 2, 3], [1, 2], 2), ([1, 2, 3], [1, 5, 3], 1), ([4], [5], 0)):
            self.assertEqual(sv.common_prefix(a, b), n)


class Slots(http.Http):
    @classmethod
    def backend(cls):
        return sv.Slots([sv.MockBackend()])

    def test_opt_out(self):
        cached = lambda **kw: self.post("/v1/chat/completions", http.ask("hi", **kw))["usage"]["prompt_tokens_details"]["cached_tokens"]
        self.assertEqual([cached() > 0, cached() > 0, cached(cache_prompt=False) > 0, cached() > 0], [False, True, False, True])
        self.post("/v1/chat/completions", http.ask("hi", cache_prompt="no"), status=400)


class Metrics(http.Http):
    def test_hits_and_misses(self):
        first = http.ask("hi", stream=False)
        turn = {**first, "messages": [*first["messages"], {"role": "assistant", "content": "Hello there."}, {"role": "user", "content": "json"}]}
        for body, lookups, hits in ((first, 1, 0), (turn, 2, 1), (first, 3, 2)):
            usage = self.post("/v1/chat/completions", body)["usage"]
            m = self.get("/metrics?format=json")["prefix_cache"]
            self.assertEqual((m["lookups"], m["hits"], m["misses"], m["hit_rate"]), (lookups, hits, lookups - hits, hits / lookups))
            self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"] > 0, hits > 0)
        text = self.call("GET", "/metrics")[1]
        for line in ("lookups_total 3", "hits_total 2", "misses_total 1", f"tokens_reused_total {m['tokens_reused']}", f"hit_rate {2 / 3!r}"):
            self.assertIn(f"nabi_prefix_cache_{line}\n", text)
        page = self.call("GET", "/")[1]
        self.assertIn('id="prefix-note"', page)
        self.assertIn("m.prefix_cache", page)


if __name__ == "__main__":
    unittest.main()

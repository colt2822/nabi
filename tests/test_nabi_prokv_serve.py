"""Vault metrics over HTTP, from real CPU and optional CUDA inference on a tiny v4 file."""
import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import nabi_run as nr
import nabi_serve as sv
import test_nabi_moe as moe
import test_nabi_ollama_and_webui as http
import test_nabi_tok as toy


class RestoreTimings(unittest.TestCase):
    def test_quantiles_roll_over_and_totals_keep_counting(self):
        m = sv.Metrics()
        for duration in range(1, 1026):
            m.pro_kv_lookup(16, duration)
        m.pro_kv_lookup(0, 5000)
        self.assertEqual(m.vault_lookups, 1026)
        self.assertEqual(m.restores.snapshot(), {"count": 1025, "sum": sum(range(1, 1026)),
                                                 "last": 1025, "p50": 513, "p95": 974})
        self.assertEqual(m.ttft.snapshot()["count"], 0)


class VaultHttp(http.Http):
    kind = "cpu"

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        d = Path(tmp.name)
        dims = moe.moe_dims(5, 2, 128, vocab=320)
        cls.model = moe.write_model(d / "model.nabi", dims, moe.make_tensors(dims))
        (d / "tokenizer.json").write_text(json.dumps(toy.train(10)))

    def start(self, *args, pro=True):
        options = sv.parse_args(["--nabi", str(self.model), "--backend", self.kind, "--kv-quant", "q4",
                                 "--threads", "1", "--ctx", "512", "--vram-target-gb", "0.2",
                                 *(["--pro-kv"] if pro else []), *args])
        backend = sv.open_backend(options)
        self.server = sv.Server(backend, temperature=0, thinking=False)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(self.server.close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        return backend

    def stats(self, lookups, hits, enabled=True):
        p = self.get("/metrics?format=json")["pro_kv"]
        self.assertEqual((p["enabled"], p["lookups"], p["hits"]), (enabled, lookups, hits))
        self.assertEqual(p["hit_rate"], hits / max(lookups, 1))
        latency = p["restore_seconds"]
        self.assertEqual(latency["count"], hits)
        if hits:
            self.assertGreater(latency["last"], 0)
            self.assertLessEqual(latency["p50"], latency["p95"])
            self.assertGreaterEqual(latency["sum"], latency["last"])
        else:
            self.assertIsNone(latency["last"])
            self.assertIsNone(latency["p50"])
            self.assertIsNone(latency["p95"])
        return latency

    def test_chat_hit_and_damaged_snapshot(self):
        b = self.start("--spec")
        body = {"messages": [{"role": "user", "content": "Use the same prefix twice."}], "max_tokens": 4}
        job, _ = self.server.requests.chat(body)
        self.assertGreater(job.vault_at, 16)
        self.stats(0, 0)
        first = self.post("/v1/chat/completions", body)["choices"]
        self.stats(1, 0)
        # Without a prompt in between, the live KV cache would do and the vault would not be asked.
        between = lambda: self.post("/v1/completions", {"prompt": [41], "max_tokens": 1})
        self.assertEqual(self.post("/v1/chat/completions", body)["choices"], first)
        self.stats(1, 0)
        cached = self.get("/metrics?format=json")["tokens"]["prompt_cached"]
        self.assertEqual(cached, len(job.ids) - 1)
        between()
        hit = self.post("/v1/chat/completions", body)["choices"]
        self.assertEqual(first, hit)
        latency = self.stats(2, 1)
        self.assertEqual(self.get("/metrics?format=json")["tokens"]["prompt_cached"], cached + job.vault_at)
        metrics = self.call("GET", "/metrics")[1]
        self.assertIn("nabi_pro_kv_hit_rate 0.5\n", metrics)
        self.assertIn("nabi_pro_kv_restore_seconds_count 1\n", metrics)
        next(iter(b.chat_vault.entries.values())).write_bytes(b"damaged")
        between()
        self.assertEqual(self.post("/v1/chat/completions", body)["choices"], first)
        self.assertEqual(self.stats(3, 1), latency)
        between()
        self.assertEqual(self.post("/v1/chat/completions", body)["choices"], first)
        self.stats(4, 2)

    def test_explicit_load_live_continuation_and_mismatch(self):
        path = self.model.with_suffix(".nabi_kv")
        prefix = list(range(23))
        with nr.Engine(self.model, kv_dtype=nr.Q4_0, threads=1, pro_kv=True) as e:
            for t in prefix:
                e.step(t)
            e.vault_save(path)
        self.start("--kv-vault-load", str(path))
        body = {"prompt": prefix + [31], "max_tokens": 1}
        self.post("/v1/completions", body)
        latency = self.stats(1, 1)
        self.post("/v1/completions", dict(body, prompt=body["prompt"] + [32]))
        self.assertEqual(self.stats(1, 1), latency)  # the live history was sufficient
        with contextlib.redirect_stderr(io.StringIO()):
            err = self.post("/v1/completions", dict(body, prompt=[41]), status=500)
        self.assertIn("prompt prefix mismatch", err["error"]["message"])
        self.assertEqual(self.stats(2, 1), latency)
        self.post("/v1/completions", body)
        self.stats(3, 2)

    def test_ordinary_cache_is_separate(self):
        self.start(pro=False)
        body = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 1}
        for _ in range(2):
            self.post("/v1/chat/completions", body)
        self.assertGreater(self.get("/metrics?format=json")["kv_pages"]["hits"], 0)
        self.stats(0, 0, enabled=False)

    def test_batch_prefix_is_separate(self):
        self.start("--batch-scheduler", "--batch-size", "1")
        body = {"prompt": list(range(42)), "max_tokens": 1}
        for _ in range(2):
            self.post("/v1/completions", body)
        self.assertGreater(self.get("/metrics?format=json")["batch"]["prefix_hits_total"], 0)
        self.stats(0, 0)


@unittest.skipUnless(moe.CUDA, "set NABI_GPU and CUDA_VISIBLE_DEVICES after make nabi-cuda")
class CudaVaultHttp(VaultHttp):
    kind = "cuda"

    def test_draft_restore(self):
        self.start("--draft-model", str(self.model))
        body = {"messages": [{"role": "user", "content": "Draft and target share this prefix."}], "max_tokens": 8}
        first = self.post("/v1/chat/completions", body)["choices"]
        self.stats(1, 0)
        self.post("/v1/completions", {"prompt": [41], "max_tokens": 1})
        self.assertEqual(self.post("/v1/chat/completions", body)["choices"], first)
        self.stats(2, 1)


if __name__ == "__main__":
    unittest.main()

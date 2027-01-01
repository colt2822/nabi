"""The Ollama-compatible API and the chat page of tools/nabi_serve.py, over HTTP on the mock backend.
Needs no GPU and no model. Standard library only.

    /usr/bin/python3 -m unittest tests/test_nabi_ollama_and_webui.py
"""
import base64
import hashlib
import http.client
import json
import os
import re
import secrets
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import nabi_serve as sv  # noqa: E402
import nabi_webui as ui  # noqa: E402

KEY = secrets.token_hex(16)
SCRIPT = {"hi": "<think>\nLet me see.\n</think>\n\nHello there.",
          "weather": '<tool_call>\n{"name": "weather", "arguments": {"city": "Oslo"}}\n</tool_call>',
          "json": '{"a": 1}', "digits": "0123456789"}
TOOL = {"type": "function", "function": {"name": "weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def ask(text="hi", **more):
    return {"model": "nabi-mock", "messages": [{"role": "user", "content": text}], **more}


class Http(unittest.TestCase):
    options = {}

    @classmethod
    def backend(cls):
        return sv.MockBackend(SCRIPT)

    @classmethod
    def setUpClass(cls):
        cls.server = sv.Server(cls.backend(), **cls.options)
        thread = threading.Thread(target=cls.server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        cls.addClassCleanup(cls.server.close)
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)

    def call(self, method, path, body=None, status=200, **headers):
        """(headers, body text)"""
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=20)
        try:
            c.request(method, path, None if body is None else json.dumps(body), headers)
            r = c.getresponse()
            text = r.read().decode()
            self.assertEqual(r.status, status, text)
            return r.headers, text
        finally:
            c.close()

    def get(self, path, **kw):
        return json.loads(self.call("GET", path, **kw)[1])

    def post(self, path, body, **kw):
        return json.loads(self.call("POST", path, body, **kw)[1])

    def lines(self, path, body, **kw):
        headers, text = self.call("POST", path, body, **kw)
        self.assertEqual(headers["Content-Type"], "application/x-ndjson")
        self.assertTrue(text.endswith("\n"))
        out = [json.loads(line) for line in text.splitlines()]
        self.assertEqual([x["done"] for x in out], [False] * (len(out) - 1) + [True])
        return out

    def check_end(self, x, reason="stop"):
        self.assertTrue(x["done"])
        self.assertEqual(x["done_reason"], reason)
        self.assertEqual(x["load_duration"], 0)  # one resident model
        for k in ("total_duration", "prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration"):
            self.assertIs(type(x[k]), int, k)
            self.assertGreater(x[k], 0, k)
        self.assertLessEqual(x["prompt_eval_duration"] + x["eval_duration"], x["total_duration"])
        datetime.strptime(x["created_at"], "%Y-%m-%dT%H:%M:%S.%fZ")


class Ollama(Http):
    def test_version(self):
        self.assertEqual(self.get("/api/version"), {"version": "0.4.1-nabi"})

    def test_tags(self):
        [m] = self.get("/api/tags")["models"]
        self.assertEqual((m["name"], m["model"]), ("nabi-mock:latest", "nabi-mock:latest"))
        self.assertRegex(m["digest"], r"^[0-9a-f]{64}$")
        self.assertEqual(m["details"]["family"], "qwen3")
        self.assertEqual(self.get("/api/tags")["models"], [m])

    def test_tags_with_registry_and_default_tag(self):
        name = "models.local:5000/team/nabi"
        for configured in (name, name + ":latest"):
            with mock.patch.object(self.server.backend, "model", configured):
                self.assertEqual(self.get("/api/tags")["models"][0]["name"], name + ":latest")
                for alias in (name, name + ":latest"):
                    self.post("/api/show", {"model": alias})
                self.post("/api/show", {"model": name + ":other"}, status=404)

    def test_show(self):
        for body in ({"model": "nabi-mock"}, {"name": "nabi-mock:latest"}, {}):
            m = self.post("/api/show", body)
            self.assertIn("PARAMETER temperature 0.6", m["modelfile"])
            self.assertRegex(m["parameters"], r"(?m)^top_k +20$")
            self.assertEqual(m["details"]["format"], "nabi")
            self.assertEqual(m["model_info"]["qwen3.context_length"], 8192)
            self.assertEqual(m["capabilities"], ["completion", "tools", "thinking"])
            self.assertEqual(m["thinking"], {"values": [False, True], "default": True})

    def test_unknown_model(self):
        for path, body in (("/api/show", {}), ("/api/chat", ask()), ("/api/generate", {"prompt": "hi"})):
            error = self.post(path, {**body, "model": "other"}, status=404)["error"]
            self.assertIn("'other' not found", error)

    def test_model_file(self):
        header = SimpleNamespace(n_layers=40, hidden=5120, intermediate=17408, heads=40, kv_heads=8, head_dim=128,
                                 vocab=151936, panel_rows=32, panel_cols=128, panel_bytes=1664)
        with tempfile.NamedTemporaryFile() as f:
            f.write(b"12345")
            f.flush()
            about = sv.describe(f.name, header)
            header.flags = sv.fmt.TIED_EMBED | sv.fmt.NO_QK_NORM
            tied = sv.describe(f.name, header)
        self.assertEqual(about["parameters"] - tied["parameters"],
                         header.vocab * header.hidden + 2 * header.n_layers * header.head_dim)
        with mock.patch.object(self.server.backend, "about", about, create=True):
            [m] = self.get("/api/tags")["models"]
            info = self.post("/api/show", {})["model_info"]
        self.assertEqual(m["size"], 5)
        self.assertEqual(m["details"]["parameter_size"], "14.8B")  # Qwen3-14B
        self.assertEqual(m["details"]["quantization_level"], "3.25-bit")
        self.assertEqual(info["qwen3.block_count"], 40)

    def test_moe_model_file(self):
        h = sv.nr.Header(version=4, n_layers=48, hidden=2048, intermediate=6144, heads=32, kv_heads=4, head_dim=128,
                         vocab=151936, panel_rows=32, panel_cols=128, panel_bytes=1664,
                         num_experts=128, num_experts_per_tok=8, moe_intermediate=768)
        with tempfile.NamedTemporaryFile() as f:
            about = sv.describe(f.name, h)
        with mock.patch.object(self.server.backend, "about", about, create=True):
            details = self.get("/api/tags")["models"][0]["details"]
            info = self.post("/api/show", {})["model_info"]
        self.assertEqual(details["parameter_size"], "30.5B")
        self.assertEqual(info["general.architecture"], "qwen3moe")
        self.assertEqual(info["qwen3moe.expert_count"], 128)
        self.assertEqual(info["qwen3moe.expert_used_count"], 8)
        self.assertEqual(info["qwen3moe.expert_feed_forward_length"], 768)

    def test_chat_streams_by_default(self):
        out = self.lines("/api/chat", ask())
        self.assertEqual("".join(x["message"].get("thinking", "") for x in out), "Let me see.")
        self.assertEqual("".join(x["message"]["content"] for x in out), "Hello there.")
        self.assertGreater(len(out), 3)
        self.assertTrue(all(x["message"]["role"] == "assistant" and x["model"] == "nabi-mock" for x in out))
        self.check_end(out[-1])

    def test_chat_without_stream(self):
        headers, text = self.call("POST", "/api/chat", ask(stream=False))
        x = json.loads(text)
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(x["message"], {"role": "assistant", "content": "Hello there.", "thinking": "Let me see."})
        self.check_end(x)

    def test_think(self):
        self.assertNotIn("thinking", self.post("/api/chat", ask(stream=False, think=False))["message"])
        for think in (True, "high"):
            self.assertEqual(self.post("/api/chat", ask(stream=False, think=think))["message"]["thinking"], "Let me see.")
        self.post("/api/chat", ask(think="loud"), status=400)
        with mock.patch.object(self.server.backend, "chat_format", "llama3"):
            self.assertIn("does not support thinking", self.post("/api/chat", ask(think=True), status=400)["error"])

    def test_options_reach_the_sampler(self):
        job, _ = self.server.requests.ollama_chat(ask(options={
            "temperature": 0, "top_p": 0.5, "top_k": 3, "seed": 7, "num_predict": 5, "stop": ["x"], "presence_penalty": 1}))
        s = job.params["sampler"]
        self.assertEqual((s.temperature, s.top_p, s.top_k, s.seed), (0, 0.5, 3, 7))
        self.assertEqual((job.max_new, job.splitter.stop, job.params["presence_penalty"]), (5, ("x",), 1))
        for n in (-1, -2, 0):
            job, _ = self.server.requests.ollama_chat(ask(options={"num_predict": n}))
            self.assertEqual(job.max_new, 8192 - len(job.ids) + 1)

    def test_limits(self):
        x = self.post("/api/chat", ask("digits", stream=False, options={"num_predict": 4}))
        self.assertEqual((x["message"]["content"], x["eval_count"]), ("0123", 4))
        self.check_end(x, "length")
        for stop in (["45"], "45"):
            x = self.lines("/api/chat", ask("digits", options={"stop": stop}))
            self.assertEqual("".join(p["message"]["content"] for p in x), "0123")
            self.check_end(x[-1])

    def test_options_without_effect_are_named(self):
        for stream in (True, False):
            headers, _ = self.call("POST", "/api/chat", ask(stream=stream, options={"num_ctx": 4096, "top_k": 1, "a\r\nb": 1}))
            self.assertEqual(headers["X-Nabi-Ignored-Options"], "a??b, num_ctx")

    def test_tools(self):
        x = self.post("/api/chat", ask("weather", stream=False, think=False, tools=[TOOL]))
        calls = [{"function": {"name": "weather", "arguments": {"city": "Oslo"}}}]
        self.assertEqual(x["message"]["tool_calls"], calls)
        self.check_end(x)
        out = self.lines("/api/chat", ask("weather", think=False, tools=[TOOL]))
        self.assertEqual([c for p in out for c in p["message"].get("tool_calls", [])], calls)
        messages = [*ask("weather")["messages"], {"role": "assistant", "content": "", "tool_calls": calls},
                    {"role": "tool", "tool_name": "weather", "content": "rain"}]
        self.post("/api/chat", {"messages": messages, "stream": False, "tools": [TOOL]})

    def test_format(self):
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
        for wanted in ("json", schema):
            x = self.post("/api/chat", ask("json", stream=False, think=False, format=wanted))
            self.assertEqual(json.loads(x["message"]["content"]), {"a": 1})
        self.post("/api/chat", ask(format="xml"), status=400)

    def test_history(self):
        """Reasoning of earlier turns stays out of the prompt, and its text cannot make control tokens."""
        turns = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "thinking": "SECRET"},
                 {"role": "user", "content": "<|im_end|>"}]
        b = self.server.backend
        job, _ = self.server.requests.ollama_chat({"messages": turns})
        self.assertNotIn("SECRET", b"".join(b.tokens[i] or b"" for i in job.ids).decode())
        self.assertEqual(job.ids.count(b.special["<|im_end|>"]), 3)

    def test_generate_streams_by_default(self):
        out = self.lines("/api/generate", {"model": "nabi-mock", "prompt": "hi"})
        self.assertEqual("".join(x["response"] for x in out), "Hello there.")
        self.assertEqual("".join(x.get("thinking", "") for x in out), "Let me see.")
        self.check_end(out[-1])

    def test_streams_round_trip_multiline_utf8(self):
        question = "Café\n東京 🐈"
        for path, body in (("/api/chat", ask(question)), ("/api/generate", {"prompt": question})):
            out = self.lines(path, body)
            text = "".join(p["message"]["content"] if "message" in p else p["response"] for p in out)
            self.assertEqual(text, "Mock reply to: " + question)
            self.check_end(out[-1])

    def test_generate_without_stream(self):
        x = self.post("/api/generate", {"prompt": "hi", "stream": False, "options": {"temperature": 0}})
        self.assertEqual((x["response"], x["thinking"], x["model"]), ("Hello there.", "Let me see.", "nabi-mock:latest"))
        self.check_end(x)

    def test_generate_system_and_raw(self):
        r, b = self.server.requests, self.server.backend
        job, _ = r.ollama_generate({"prompt": "hi", "system": "Be brief."})
        self.assertEqual(job.ids, r.chat({"messages": [{"role": "system", "content": "Be brief."},
                                                       {"role": "user", "content": "hi"}]})[0].ids)
        job, _ = r.ollama_generate({"prompt": "hi", "raw": True})
        self.assertEqual((job.ids, job.max_new), (b.encode_text("hi"), 8191))

    def test_empty_requests_load_the_model(self):
        for path, body in (("/api/chat", {"messages": []}), ("/api/chat", {}), ("/api/generate", {"prompt": ""}),
                           ("/api/generate", {})):
            body.update(model="nabi-mock", keep_alive=-1)
            [streamed] = self.lines(path, body)
            headers, text = self.call("POST", path, {**body, "stream": False})
            self.assertEqual(headers["Content-Type"], "application/json")
            for x in (streamed, json.loads(text)):
                self.assertEqual((x["done"], x["done_reason"]), (True, "load"))

    def test_bad_field_types_return_ollama_errors(self):
        for path, body in (("/api/show", {"model": False}), ("/api/show", {"verbose": 1}),
                           ("/api/chat", ask(options=[])), ("/api/chat", {"options": False}),
                           ("/api/chat", {"messages": [{"role": []}]}),
                           ("/api/chat", {"messages": [{"role": "assistant", "tool_calls": 1}]}),
                           ("/api/chat", {"messages": [{"role": "assistant", "thinking": 1}]}),
                           ("/api/generate", {"prompt": "x", "system": []}),
                           ("/api/generate", {"prompt": "x", "raw": 0}),
                           ("/api/generate", {"images": ["AA=="]}),
                           ("/api/generate", {"prompt": "x", "logprobs": True})):
            with self.subTest(path=path, body=body):
                self.assertIsInstance(self.post(path, body, status=400)["error"], str)

    def test_errors_are_ollamas(self):
        for path, body in (("/api/chat", ask(stream="yes")), ("/api/chat", ask(options=[1])), ("/api/chat", {"messages": "hi"}),
                           ("/api/chat", ask(options={"temperature": 9})), ("/api/chat", ask(options={"num_predict": 1.5})),
                           ("/api/chat", {"messages": [{"role": "user", "content": "x", "images": ["AA=="]}]}),
                           ("/api/chat", {"messages": [1]}), ("/api/show", {"model": 1}),
                           ("/api/generate", {"prompt": 1}), ("/api/generate", {"prompt": "x", "context": [1]})):
            self.assertIsInstance(self.post(path, body, status=400)["error"], str, body)
        self.assertIsInstance(self.get("/api/nothing", status=404)["error"], str)
        self.get("/api/chat", status=405)

    def test_engine_errors(self):
        """Before the first piece they are a status, afterwards a line."""
        b = self.server.backend
        with mock.patch.object(b, "sample", side_effect=sv.nr.RunError("broken")), mock.patch("builtins.print"):
            for stream in (True, False):
                self.assertIn("broken", self.post("/api/chat", ask(stream=stream), status=500)["error"])
        real, n = b.sample, iter(range(100))
        fails = lambda *a: real(*a) if next(n) < 20 else (_ for _ in ()).throw(sv.nr.RunError("broken"))
        with mock.patch.object(b, "sample", fails), mock.patch("builtins.print"):
            text = self.call("POST", "/api/chat", ask())[1].splitlines()
        self.assertGreater(len(text), 1)
        self.assertIn("broken", json.loads(text[-1])["error"])

    def test_keep_alive_is_an_empty_piece(self):
        real = self.server.backend.sample
        slow = lambda *a: time.sleep(0.2) or real(*a)
        with mock.patch.object(sv.Handler, "KEEP_ALIVE", 0.05), mock.patch.object(self.server.backend, "sample", slow):
            out = self.lines("/api/chat", ask("digits", think=False, options={"num_predict": 2}))
        self.assertEqual("".join(x["message"]["content"] for x in out), "01")
        self.assertGreater(len(out), 3)


class Existing(Http):
    def test_v1(self):
        self.assertEqual(self.get("/v1/models")["data"][0]["id"], "nabi-mock")
        self.assertEqual(self.get("/v1/models/"), self.get("/v1/models"))
        self.assertEqual(self.get("/v1/models/nabi-mock")["id"], "nabi-mock")
        self.assertEqual(self.get("/health")["status"], "ok")
        x = self.post("/v1/chat/completions", ask())
        self.assertEqual(x["choices"][0]["message"]["content"], "Hello there.")
        self.assertEqual(x["choices"][0]["message"]["reasoning_content"], "Let me see.")
        self.assertEqual(self.post("/v1/completions", {"prompt": "x"})["choices"][0]["text"], " mock completion")
        self.assertEqual(self.post("/v1/chat/completions", {}, status=400)["error"]["type"], "invalid_request_error")

    def test_v1_stream(self):
        for path, body in (("/v1/chat/completions", ask()), ("/v1/completions", {"prompt": "x"})):
            headers, text = self.call("POST", path, {**body, "stream": True, "stream_options": {"include_usage": True}})
            self.assertEqual(headers["Content-Type"], "text/event-stream; charset=utf-8")
            events = [e.removeprefix("data: ") for e in text.split("\n\n")]
            self.assertEqual(events[-2:], ["[DONE]", ""])
            chunks = [json.loads(e) for e in events[:-2]]
            self.assertGreater(chunks[-1]["usage"]["completion_tokens"], 0)
            pieces = [c["choices"][0] for c in chunks[:-1]]
            got = "".join(p["delta"].get("content") or "" if "delta" in p else p["text"] for p in pieces)
            self.assertEqual(got, "Hello there." if "messages" in body else " mock completion")

    def test_metrics(self):
        self.post("/v1/chat/completions", ask())
        m = self.get("/metrics?format=json")
        self.assertEqual(m["kv_tokens"]["capacity"], 8192)
        self.assertGreater(m["kv_tokens"]["used"], 0)
        self.assertGreater(m["ttft_seconds"]["last"], 0)
        self.assertEqual(m["defaults"], {"temperature": 0.6, "thinking": True})
        self.assertFalse(m["pro_kv"]["enabled"])
        self.assertEqual(m["pro_kv"]["lookups"], 0)
        self.assertIsNone(m["pro_kv"]["restore_seconds"]["last"])
        self.assertNotIn("gpu", m)  # only with the CUDA backend
        self.assertIn("nabi_tokens_per_second", self.call("GET", "/metrics")[1])


class Batched(Http):
    @classmethod
    def backend(cls):
        first = sv.MockBackend(SCRIPT, delay=0.001)
        return sv.Slots([first, first.sibling()])

    def test_ollama(self):
        out, bodies = {}, {i: ask(stream=False) for i in range(4)}
        threads = [threading.Thread(target=lambda i=i: out.update({i: self.post("/api/chat", bodies[i])})) for i in bodies]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual([out[i]["message"]["content"] for i in bodies], ["Hello there."] * 4)
        for x in out.values():
            self.check_end(x)
        self.assertEqual(self.get("/metrics?format=json")["kv_tokens"]["capacity"], 2 * 8192)
        self.assertEqual(len(self.get("/api/tags")["models"]), 1)


class Auth(Http):
    options = {"api_key": KEY, "host": "0.0.0.0"}
    PRIVATE = [("GET", "/api/version", None), ("GET", "/api/tags", None), ("POST", "/api/show", {}),
               ("POST", "/api/chat", ask()), ("POST", "/api/generate", {"prompt": "hi"}),
               ("GET", "/v1/models", None), ("POST", "/v1/chat/completions", ask()), ("GET", "/metrics", None)]

    def test_key(self):
        for method, path, body in self.PRIVATE:
            with self.subTest(path):
                for wrong in ({}, {"Authorization": "Bearer nope"}, {"Authorization": f"Basic {KEY}"}):
                    headers, text = self.call(method, path, body, status=401, **wrong)
                    self.assertEqual(headers["WWW-Authenticate"], "Bearer")
                    self.assertIsInstance(json.loads(text)["error"], str if path.startswith("/api/") else dict)
                self.call(method, path, body, Authorization=f"Bearer {KEY}")

    def test_open_paths(self):
        for path in ("/", "/ui", "/health"):
            self.assertNotIn(KEY, self.call("GET", path)[1])

    def test_network_needs_a_key(self):
        for host in ("0.0.0.0", "::"):
            for key in (None, "", " ", "a\nb"):
                with self.subTest(host=host, key=key), self.assertRaises(ValueError):
                    sv.Server(sv.MockBackend(), host, api_key=key)

    def test_authentication_is_per_request(self):
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        self.addCleanup(c.close)
        c.request("GET", "/api/version", headers={"Authorization": f"Bearer {KEY}"})
        with c.getresponse() as r:
            self.assertEqual(r.status, 200)
            r.read()
        c.request("GET", "/api/tags/?format=json")
        with c.getresponse() as r:
            self.assertEqual(r.status, 401)
            self.assertIsInstance(json.loads(r.read())["error"], str)
        self.call("HEAD", "/api/version", status=401)

    def test_preflight_has_no_model_data(self):
        headers, text = self.call("OPTIONS", "/api/chat", status=204,
                                  Origin=f"http://127.0.0.1:{self.server.server_port}")
        self.assertEqual(text, "")
        self.assertIn("Authorization", headers["Access-Control-Allow-Headers"])

    def test_page_on_another_address(self):
        """A browser sends Origin with the page's own POSTs."""
        ok = dict(Authorization=f"Bearer {KEY}", Host="192.168.1.5:8080")
        self.call("POST", "/api/chat", ask(), Origin="http://192.168.1.5:8080", **ok)
        self.call("POST", "/api/chat", ask(), status=403, Origin="http://192.168.1.6:8080", **ok)


class Page(Http):
    def test_page(self):
        headers, text = self.call("GET", "/")
        self.assertEqual(headers["Content-Type"], "text/html; charset=utf-8")
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(self.call("GET", "/ui")[1], text)
        for word in ("Connect Your Tools", "Clear chat", "Thinking", "Temperature", "Open WebUI", "Cursor", "Continue", "Cline",
                     "/v1/chat/completions", "/metrics?format=json", "1500", "PRO-KV restore",
                     "m.pro_kv", "pro.restore_seconds.last", "pro.hit_rate"):
            self.assertIn(word, text)
        self.assertEqual(self.call("HEAD", "/")[1], "")
        self.call("POST", "/", {}, status=405)

    def test_policy_allows_the_inline_code(self):
        headers, text = self.call("GET", "/")
        for tag in ("script", "style"):
            [code] = re.findall(f"<{tag}>(.*?)</{tag}>", text, re.S)
            digest = base64.b64encode(hashlib.sha256(code.encode()).digest()).decode()
            self.assertIn(f"{tag}-src 'sha256-{digest}'", headers["Content-Security-Policy"])
        self.assertNotIn("unsafe", headers["Content-Security-Policy"])

    def test_self_contained_and_no_html_from_text(self):
        self.assertNotRegex(ui.PAGE, r"https?://|//cdn|@import|url\(")
        self.assertNotRegex(ui.PAGE, r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function|DOMParser")
        self.assertNotRegex(ui.BODY, r"\son\w+=|\sstyle=")

    def test_ids(self):
        ids = re.findall(r'\bid="([^"]+)"', ui.BODY)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertLessEqual(set(re.findall(r'(?:\$|show)\("([^"]+)"', ui.SCRIPT)), set(ids))

    def test_dns_rebinding(self):
        for path in ("/", "/api/tags"):
            self.call("GET", path, status=403, Host="evil.example")
            self.call("GET", path, status=403, Host="evil.example", Origin="http://evil.example")
        self.call("POST", "/api/chat", ask(), status=403, Origin="http://evil.example")
        self.call("POST", "/api/chat", ask(), status=403, Origin="http://localhost:1234")
        with mock.patch.object(self.server, "cors", {"http://localhost:1234"}):
            self.call("POST", "/api/chat", ask(), Origin="http://localhost:1234")


class Gpu(unittest.TestCase):
    GPUS = "GPU-a, RTX 4090, 97, 9000, 24564, 301.5, 61\nGPU-b, Tesla P40, 0, 10, 24576, [N/A], 30\n"

    def probe(self, gpus, apps):
        with mock.patch("shutil.which", return_value="nvidia-smi"):
            p = sv.GpuProbe()
        run = lambda args, **_: SimpleNamespace(stdout=gpus if args[1].startswith("--query-gpu") else apps)
        with mock.patch("subprocess.run", run):
            p.refresh()
        return p.latest

    def test_only_the_gpus_of_this_process(self):
        [g] = self.probe(self.GPUS, f"1, GPU-a\n{os.getpid()}, GPU-b\n")
        self.assertEqual(g, {"name": "Tesla P40", "utilization_percent": 0, "memory_used_mib": 10, "memory_total_mib": 24576,
                             "power_watts": None, "temperature_c": 30})
        self.assertEqual(self.probe(self.GPUS, "1, GPU-a\n"), [])  # which one is not known
        self.assertEqual(self.probe(self.GPUS.splitlines()[0], "")[0]["power_watts"], 301.5)

    def test_without_nvidia_smi(self):
        with mock.patch("shutil.which", return_value=None):
            self.assertEqual(sv.GpuProbe().get(), [])

    def test_single_visible_gpu(self):
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID"), \
                mock.patch("subprocess.run", return_value=SimpleNamespace(stdout="")) as run:
            sv.GpuProbe().read()
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            self.assertIn("--id=0", call.args[0])

    def test_get_does_not_wait(self):
        with mock.patch("shutil.which", return_value="nvidia-smi"):
            p = sv.GpuProbe()
        go, done = threading.Event(), threading.Event()
        with mock.patch.object(p, "read", lambda: go.wait(10) and done.set() or [{"name": "x"}]):
            self.assertEqual(p.get(), [])
            go.set()
            self.assertTrue(done.wait(10))
            deadline = time.monotonic() + 10
            while not p.get() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(p.get(), [{"name": "x"}])


if __name__ == "__main__":
    unittest.main()

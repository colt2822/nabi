"""Qwen4 behind tools/nabi_serve.py and bin/nabi: chat format, tool calls, prefix reuse and the session logic of the engine.
Needs g++ for the C++ part, no GPU and no model: FAKE speaks the protocol of build/nabi_qwen4_cuda.

What no test here can show is that the GPU's states survive a rewind. That is `qwen4_run.py session` on a real card.
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import nabi_grammar as ng  # noqa: E402
import nabi_qwen4 as q4  # noqa: E402
import nabi_serve as sv  # noqa: E402
import nabi_ux as ux  # noqa: E402
import test_nabi_ollama_and_webui as http  # noqa: E402
import test_nabi_tok as toy  # noqa: E402

TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>")
WEATHER = {"type": "function", "function": {"name": "weather", "parameters": {
    "type": "object", "required": ["city"], "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "unit": {"enum": ["C", "F"]}, "tags": {"type": "array", "items": {"type": "string"}}}}}}
CALL = "<tool_call>\n<function=weather>\n<parameter=city>\n%s\n</parameter>\n%s</function>\n</tool_call>"

# One state per token, as the engine has it: the answer is right only if what was reused is what the prompt says.
FAKE = r'''#!%s -B
import json, os, struct, sys
sys.path.insert(0, %r)
import nabi_run
tok = nabi_run.Tokenizer(os.environ["FAKE_TOKENIZER"])
script = json.loads(os.environ["FAKE_SCRIPT"])
names = {i: s.encode() for s, i in tok.special.items()}
text = lambda ids: b"".join(names.get(i) or tok.decode_bytes(i) for i in ids).decode(errors="replace")
options = dict(zip(sys.argv[1::2], sys.argv[2::2]))
fed, marks, start = [], [], 0
stop = [tok.special[s] for s in ("<|im_end|>", "<|endoftext|>") if s in tok.special]
say = lambda **r: print(json.dumps(r), flush=True)
log = open(os.environ["FAKE_LOG"], "a")
print(json.dumps(sys.argv[1:] + [os.environ["CUDA_VISIBLE_DEVICES"]]), file=log, flush=True)
say(ready=True, max_seq=int(options.get("--max-seq", 524288)), allocated_bytes=123, kv=options["--kv"])

def match(ids):
    same = next((i for i, (a, b) in enumerate(zip(fed, ids)) if a != b), min(len(fed), len(ids)))
    if same == len(fed) < len(ids):
        return same
    return max([m for m in marks if m <= same and m < len(ids)], default=0)

class Row:
    """Logits after the tokens `seen`: zeros but for one."""
    def __init__(self, seen):
        prompt, said = text(seen[:start]), seen[start:]
        user = prompt.rpartition("<|im_start|>user\n")[2].partition("<|im_end|>")[0]
        want = tok.encode(script.get(user, "unknown question"))
        self.want = want[len(said)] if said == want[:len(said)] and len(said) < len(want) else tok.special["<|im_end|>"]
        self.bias, self.refused, self.allowed = {}, set(), None
    def edit(self, path):
        if path == "-":
            return
        data = open(path, "rb").read()
        n, kind, m = struct.unpack_from("<III", data)
        assert len(data) == 12 + 8 * n + 4 * m and m <= %d // 2
        for i, x in struct.iter_unpack("<If", data[12:12 + 8 * n]):
            self.bias[i] = self.bias.get(i, 0) + x
        ids = set(struct.unpack("<%%dI" %% m, data[12 + 8 * n:]))
        if kind == 1:
            self.allowed = ids if self.allowed is None else self.allowed & ids
        if kind == 2:
            self.refused |= ids
    def pick(self):
        ok = lambda i: i not in self.refused and (self.allowed is None or i in self.allowed) and self.bias.get(i, 0) > float("-inf")
        other = next((i for i in (range(%d) if self.allowed is None else sorted(self.allowed)) if ok(i) and i != self.want and i not in self.bias), None)
        if ok(self.want) and (9 + self.bias.get(self.want, 0) >= 0 or other is None):
            return self.want
        return -2 if other is None else other

ids, said, rows = [], [], []  # the last pass: what was fed, the answers, their logits
def keep(n):
    global ids
    if ids:
        assert 1 <= n <= len(said)
        fed.extend(ids[:n])
        ids = []

for line in sys.stdin:
    what, *a = line.split()
    print(line.strip(), file=log, flush=True)
    if what == "forget":
        fed, marks, ids, said = [], [], [], []
        say(cached=0)
    elif what == "warm-save":
        keep(len(said))
        with open(" ".join(a), "xb") as f:
            f.write(struct.pack("<%%dI" %% len(fed), *fed))
        say(cached=len(fed))
    elif what == "warm-load":
        with open(a[1], "rb") as f:
            raw = f.read()
        with open(a[0], "wb") as f:
            f.write(raw)
        fed, ids, said = list(struct.unpack("<%%dI" %% (len(raw) // 4), raw)), [], []
        marks = [len(fed)]
        say(cached=len(fed))
    elif what == "sampler":
        t, k, p, seed = float(a[0]), int(a[1]), float(a[2]), int(a[3])
        say(temperature=t)
    elif what == "keep":
        keep(int(a[0]))
        say(fed=len(fed))
    elif what in ("match", "open"):
        keep(len(said))
        new = list(struct.unpack("<%%dI" %% (os.path.getsize(a[0]) // 4), open(a[0], "rb").read()))
        cached = match(new)
        if what == "match":
            say(cached=cached)
            continue
        if "crash" in text(new):
            sys.exit("out of memory")
        assert a[1] == "-", "no logits for the host"
        marks = sorted({m for m in marks if m <= cached} | {int(c) for c in a[2:] if 16 <= int(c) < len(new)})
        fed, start = new, len(new)
        rows = [Row(new)]
        said = [rows[0].pick()]
        say(token=said[0], cached=cached, fed=len(fed), seconds=0.001)
    elif what == "step":
        assert int(a[0]) == said[int(a[1]) - 1], "not the token that was kept"
        keep(int(a[1]))
        ids, rows, said = [int(a[0])], [Row(fed + [int(a[0])])], []
        rows[0].edit(a[3])
        said.append(rows[0].pick())
        while a[2] == "3" and len(ids) < 4 and said[-1] not in stop:  # every draft is right
            ids.append(said[-1])
            rows.append(Row(fed + ids))
            said.append(rows[-1].pick())
        say(tokens=said, drafted=3 if a[2] == "3" else 0, seconds=0.001)
    elif what == "pick":
        n = int(a[0])
        rows[n].edit(a[2])
        said = said[:n] + [rows[n].pick()]
        say(tokens=said, drafted=0, seconds=0.001)
    else:
        sys.exit("what is " + what)
'''

SCRIPT = {"hi": "</think>Hello there.", "more": "</think>And more.", "think": "Let me see.</think>Done.", "quiet": "Just this.",
          "weather": "</think>Let me look." + CALL % ("Oslo\nCentre", "<parameter=days>\n3\n</parameter>\n"),
          "two": CALL % ("Oslo", "") + CALL % ("Rome", "<parameter=tags>\n[\"a\"]\n</parameter>\n"),
          "json": '{"a": 1}', "prose": "The answer is no JSON."}


def write_model(d, name="qwen4_35b_a3b_65_35.nabi"):
    t = toy.train(40)
    last = max([*t["model"]["vocab"].values(), *(a["id"] for a in t["added_tokens"])])
    have = {a["content"] for a in t["added_tokens"]}
    for i, s in enumerate(x for x in (*sv.ENDS, "<|im_start|>", *TAGS) if x not in have):
        t["added_tokens"].append(dict(id=last + 1 + i, content=s, special=True))
    (d / "tokenizer.json").write_text(json.dumps(t))
    (d / name).write_bytes(b"NABIBIN1\x05\0\0\0" + bytes(500))
    (d / "qwen4_35b_a3b_25_75.ngram_q4").write_bytes(b"x")
    engine = d / "engine"
    engine.write_text(FAKE % (sys.executable, str(ROOT / "tools"), q4.VOCAB, q4.VOCAB))
    engine.chmod(0o755)
    return d / name


class Served(http.Http):
    options = {"temperature": 0, "thinking": False}

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)
        cls.model, cls.log = write_model(cls.dir), cls.dir / "log"
        env = mock.patch.dict(os.environ, FAKE_TOKENIZER=str(cls.dir), FAKE_SCRIPT=json.dumps(SCRIPT), FAKE_LOG=str(cls.log))
        env.start()
        cls.addClassCleanup(env.stop)
        super().setUpClass()

    @classmethod
    def backend(cls):
        return sv.open_backend(sv.parse_args(["--nabi", str(cls.model), "--qwen4-engine", str(cls.dir / "engine"), "--kv", "pro-q8",
                                              "--ctx", "4096", "--model-name", "qwen4-35b:2.9bit"]))

    def chat(self, *messages, status=200, **more):
        messages = [dict(role=("user", "assistant")[i % 2], content=m) if isinstance(m, str) else m for i, m in enumerate(messages)]
        r = self.post("/v1/chat/completions", {"messages": messages, **more}, status=status)
        return (r["choices"][0], r["usage"]["prompt_tokens_details"]["cached_tokens"]) if status == 200 else r["error"]["message"]

    def test_replies_and_reasoning(self):
        self.assertEqual(self.chat("quiet")[0]["message"]["content"], "Just this.")
        message = self.chat("think", reasoning_effort="low", chat_template_kwargs={"enable_thinking": True})[0]["message"]
        self.assertEqual((message["reasoning_content"], message["content"]), ("Let me see.", "Done."))
        self.assertIn("reasoning_effort", self.chat("hi", reasoning_effort="extreme", status=400))
        r = self.post("/api/chat", {"model": "qwen4-35b:2.9bit", "stream": False, "think": "high", "messages": [{"role": "user", "content": "think"}]})
        self.assertEqual((r["message"]["thinking"], r["message"]["content"]), ("Let me see.", "Done."))
        self.assertEqual(self.get("/api/tags")["models"][0]["details"]["quantization_level"], "2.9-bit")
        args = json.loads(self.log.read_text().splitlines()[0])
        self.assertEqual([args[args.index(k) + 1] for k in ("--kv", "--max-seq", "--ngram")],
                         ["pro-q8", "4096", str(self.dir / "qwen4_35b_a3b_25_75.ngram_q4")])

    def test_tool_calls(self):
        choice, _ = self.chat("weather", tools=[WEATHER], chat_template_kwargs={"enable_thinking": True})
        self.assertEqual((choice["finish_reason"], choice["message"]["content"]), ("tool_calls", "Let me look."))
        f = choice["message"]["tool_calls"][0]["function"]
        self.assertEqual((f["name"], json.loads(f["arguments"])), ("weather", {"city": "Oslo\nCentre", "days": 3}))
        calls = self.chat("two", tools=[WEATHER], tool_choice="required")[0]["message"]["tool_calls"]
        self.assertEqual([json.loads(c["function"]["arguments"]) for c in calls], [{"city": "Oslo"}, {"city": "Rome", "tags": ["a"]}])
        self.assertEqual(len({c["id"] for c in calls}), 2)
        # prose where a call is required: the grammar makes it one
        calls = self.chat("prose", tools=[WEATHER], tool_choice={"type": "function", "function": {"name": "weather"}}, max_tokens=60)[0]
        self.assertTrue(calls["message"].get("tool_calls") or calls["finish_reason"] == "length")
        # the whole round trip, with the results out of order
        history = [{"role": "user", "content": "two"}, {"role": "assistant", "content": None, "tool_calls": [
            {"id": i, "type": "function", "function": {"name": "weather", "arguments": json.dumps({"city": c})}} for i, c in (("a", "Oslo"), ("b", "Rome"))]},
            {"role": "tool", "tool_call_id": "b", "content": "hot"}, {"role": "tool", "tool_call_id": "a", "content": "cold"}, {"role": "user", "content": "quiet"}]
        job, _ = self.server.requests.chat({"messages": history, "tools": [WEATHER]})
        names = {i: s.encode() for s, i in self.server.backend.tok.special.items()}
        text = b"".join(names.get(i) or self.server.backend.tokens[i] for i in job.ids).decode()
        self.assertLess(text.index("cold"), text.index("hot"))
        self.assertIn(CALL % ("Oslo", "") + CALL % ("Rome", "") + "<|im_end|>\n<|im_start|>tool\ncold\n<|im_end|>\n", text)
        self.assertEqual(self.chat(*history, tools=[WEATHER])[0]["message"]["content"], "Just this.")
        history[1]["tool_calls"][0]["function"]["arguments"] = "[1]"
        self.assertIn("must be a JSON object", self.chat(*history, status=400))

    def test_setup_tool_probe(self):
        url = "http://127.0.0.1:%d/v1" % self.server.server_port
        ux.nabi_setup.probe(url, None, "qwen4-35b:2.9bit", tools=True)

    def test_streamed_tool_call(self):
        _, text = self.call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "two"}], "tools": [WEATHER], "stream": True})
        chunks = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]
        parts = [c for chunk in chunks for choice in chunk["choices"] for c in choice["delta"].get("tool_calls", [])]
        arguments = ["".join(p["function"].get("arguments", "") for p in parts if p["index"] == i) for i in (0, 1)]
        self.assertEqual([json.loads(a)["city"] for a in arguments], ["Oslo", "Rome"])
        self.assertNotIn("<function", text)

    def test_structured_output(self):
        for form in ({"type": "json_object"}, {"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": {
                "type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}}}):
            self.assertEqual(json.loads(self.chat("json", response_format=form)[0]["message"]["content"]), {"a": 1})
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
        reply = self.chat("prose", response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}, max_tokens=60)[0]
        self.assertIsInstance(json.loads(reply["message"]["content"])["ok"], bool)  # the model wanted to write prose

    def test_conversations_are_continued(self):
        before = self.get("/metrics?format=json")["prefix_cache"]
        system = {"role": "system", "content": "You are a test with a system prompt of some length."}
        user = lambda text: {"role": "user", "content": text}
        _, cached = self.chat(system, user("quiet"))
        first = cached
        reply, cached = self.chat(system, user("quiet"), {"role": "assistant", "content": "Just this."}, user("json"))
        turn, _ = self.server.requests.chat({"messages": [system, user("quiet")]})
        self.assertEqual(reply["message"]["content"], '{"a": 1}')
        self.assertGreaterEqual(cached, len(turn.ids))                # the prompt and the answer
        _, cached = self.chat(system, user("quiet"), {"role": "assistant", "content": "Edited."}, user("json"))
        self.assertEqual(cached, turn.cuts[-1])                       # back to the end of the question
        _, cached = self.chat(system, user("prose"))
        self.assertEqual(cached, turn.cuts[0])                        # another conversation with the same system prompt
        self.assertEqual(self.chat(system, user("prose"), cache_prompt=False)[1], 0)
        m = self.get("/metrics?format=json")["prefix_cache"]
        self.assertEqual(m["lookups"] - before["lookups"], 4)
        self.assertEqual(m["hits"] - before["hits"], 3 + (first > 0))
        self.assertEqual(m["misses"], m["lookups"] - m["hits"])
        text = self.call("GET", "/metrics")[1]
        self.assertIn(f"nabi_prefix_cache_hits_total {m['hits']}\n", text)
        self.assertIn(f"nabi_prefix_cache_tokens_reused_total {m['tokens_reused']}\n", text)

    def test_a_dead_engine_is_started_again(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertIn("the Qwen4 engine stopped", self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "crash"}]}, status=500)["error"]["message"])
        self.assertEqual(self.chat("quiet")[0]["message"]["content"], "Just this.")

    def test_long_prompts_go_in_slices(self):
        """A mark may fall on the end of a slice."""
        b, body = self.server.backend, {"messages": [{"role": "system", "content": "word " * 60}, {"role": "user", "content": "quiet"}]}
        job, _ = self.server.requests.chat(body)
        for size in (2, 7, job.cuts[0], job.cuts[-1], len(job.ids)):
            self.chat("hi")
            with mock.patch.object(type(b), "SLICE", size):
                self.assertEqual(self.chat(*body["messages"])[0]["message"]["content"], "Just this.")
            self.assertEqual(self.chat(*body["messages"])[1], job.cuts[-1])

    def sent(self, run):
        """The commands that a request gave to the engine."""
        before = len(self.log.read_text().splitlines())
        run()
        return [line.split() for line in self.log.read_text().splitlines()[before:]]

    def test_drafts(self):
        text = lambda **more: self.chat("weather", **more)[0]["message"]["content"]
        before = self.get("/metrics?format=json")["draft_tokens"]
        commands = self.sent(text)
        after = self.get("/metrics?format=json")["draft_tokens"]
        steps = [c for c in commands if c[0] == "step"]
        self.assertTrue(steps and all(c[3:] == ["3", "-"] for c in steps))
        self.assertGreater(after["accepted"], before["accepted"])
        self.assertLess(after["accepted"] - before["accepted"], after["proposed"] - before["proposed"] + 1)
        whole = text()
        with mock.patch.object(self.server.backend, "spec", False):
            commands = self.sent(lambda: self.assertEqual(text(), whole))
        self.assertTrue(all(c[3] == "0" for c in commands if c[0] == "step"))
        self.assertEqual(text(temperature=0.9), whole)                # drawn by the engine; the fake has one likely token
        commands = self.sent(lambda: text(temperature=0.75, seed=7, top_p=0.5))
        self.assertIn(["sampler", "0.75", "20", "0.5", "7"], commands)
        # a penalty changes the logits of every token, so there are no drafts
        commands = self.sent(lambda: text(frequency_penalty=0.1))
        self.assertTrue(all(c[3] == "0" and c[4] != "-" for c in commands if c[0] == "step"))

    def test_replies_that_end_inside_a_pass(self):
        """The engine is ahead of the reply; the next turn goes on from what the client has."""
        for most in range(1, 8):
            self.chat("hi", cache_prompt=False)
            reply, _ = self.chat("weather", max_tokens=most)
            turn, _ = self.server.requests.chat({"messages": [{"role": "user", "content": "weather"}]})
            body = [{"role": "user", "content": "weather"}, {"role": "assistant", "content": reply["message"]["content"]}, {"role": "user", "content": "quiet"}]
            choice, cached = self.chat(*body)
            self.assertEqual(choice["message"]["content"], "Just this.")
            self.assertGreaterEqual(cached, turn.cuts[-1])
        stopped = self.chat("weather", stop=["look"])[0]
        self.assertEqual((stopped["finish_reason"], stopped["message"]["content"].removeprefix("</think>")), ("stop", "Let me "))
        self.assertEqual(self.chat("quiet")[0]["message"]["content"], "Just this.")

    def test_grammars_go_to_the_engine(self):
        """A tool call starts inside a pass whose later tokens were chosen without the grammar."""
        for temperature in (0, 0.8):
            commands = self.sent(lambda: self.assertEqual(
                self.chat("weather", tools=[WEATHER], temperature=temperature)[0]["finish_reason"], "tool_calls"))
            self.assertTrue(any(c[0] == "step" and c[3] == "3" for c in commands))
            self.assertEqual(any(c[0] == "step" and c[4] != "-" for c in commands), temperature > 0)

    def test_context_and_sampling(self):
        self.assertIn("the context holds 4096", self.chat("word " * 5000, status=400))
        for temperature in (0, 0.7):  # with and without logits
            self.assertEqual(self.chat("quiet", temperature=temperature, top_k=1)[0]["message"]["content"], "Just this.")


class CommandLine(unittest.TestCase):
    def parse(self, *args):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                return sv.parse_args(args)
            except SystemExit:
                return err.getvalue()

    def test_kv(self):
        with tempfile.TemporaryDirectory() as d:
            model = str(write_model(Path(d)))
            a = self.parse("--nabi", model)
            self.assertEqual((a.temperature, a.top_p, a.top_k), (1.0, 0.95, 20))
            self.assertIn("not available for Qwen4", self.parse("--nabi", model, "--batch-scheduler"))
            self.assertIn("see --drafts", self.parse("--nabi", model, "--spec"))
            self.assertEqual((a.drafts, self.parse("--nabi", model, "--drafts", "off").drafts), ("hybrid", "off"))
            self.assertIn("use --kv", self.parse("--nabi", model, "--pro-kv", "--kv-quant", "q8"))
            self.assertIn("is not built", self.failure(["--nabi", model, "--qwen4-engine", d + "/none"]))
        a = self.parse("--nabi", "other.nabi", "--kv", "pro-q8")
        self.assertEqual((a.pro_kv, a.kv_quant), (True, "q8"))
        self.assertIn("only for Qwen4", self.parse("--nabi", "other.nabi", "--kv", "fp32"))

    def failure(self, args):
        with self.assertRaises(sv.nr.RunError) as e:
            sv.open_backend(sv.parse_args(args))
        return str(e.exception)


class Launcher(unittest.TestCase):
    """bin/nabi run and bench on the fake engine and a made-up card."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.folder = self.home / "models" / "qwen4-35b-a3b-2.9bit"  # where NaBi 0.4 put it
        self.folder.mkdir(parents=True)
        self.model = write_model(self.folder)
        self.gpu = dict(index=1, name="RTX 4090", vram_total_gb=25.7, vram_free_gb=25.0, compute_cap="8.9", driver="1")
        env = dict(NABI_HOME=str(self.home), FAKE_TOKENIZER=str(self.folder), FAKE_SCRIPT=json.dumps(SCRIPT), FAKE_LOG=str(self.home / "log"))
        for patch in (mock.patch.dict(os.environ, env), mock.patch.object(ux, "QWEN4_BIN", self.folder / "engine"),
                      mock.patch.object(q4, "ENGINE", self.folder / "engine"), mock.patch.object(ux, "detect_gpus", lambda: [self.gpu])):
            patch.start()
            self.addCleanup(patch.stop)

    def nabi(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = ux.main(args)
        return status, out.getvalue(), err.getvalue()

    def test_run(self):
        engine = ["--", "--qwen4-engine", str(self.folder / "engine")]
        for name in ("qwen4-35b", "qwen4-35b:latest", "qwen4-35b:2.9bit", "qwen4-35b-a3b-2.9bit", str(self.model)):
            self.assertEqual(ux.resolve_model(name), ("qwen4-35b:2.9bit", self.model))
        for name in ("qwen4-35b", str(self.model)):
            status, out, err = self.nabi("run", name, "--no-think", "--kv", "pro-q8", "--ctx", "4096", "quiet", *engine)
            self.assertEqual((status, "Just this." in out), (0, True), err)
            self.assertIn("loading qwen4-35b:2.9bit", err)
        args = json.loads((self.home / "log").read_text().splitlines()[0])
        self.assertEqual((args[args.index("--kv") + 1], args[args.index("--max-seq") + 1], args[-1]), ("pro-q8", "4096", "1"))  # card 1

    def test_context_fits_the_card(self):
        tune = lambda free, **kw: ux.qwen4_tune("qwen4-35b:2.9bit", self.model, [dict(self.gpu, vram_free_gb=free, vram_total_gb=free + 1)], **kw)
        self.assertEqual((tune(25)["ctx"], tune(25)["kv"]), (524288, "pro-q4"))
        self.assertEqual(tune(25, kv="pro-q8")["ctx"], 524288)
        self.assertLess(tune(18)["ctx"], 524288)
        with self.assertRaises(ux.UxError) as e:
            tune(12)
        self.assertIn("qwen4-35b:2.25bit", str(e.exception))
        for kw in (dict(backend="cpu"), dict(gpus=[])):
            with self.assertRaises(ux.UxError):
                ux.qwen4_tune("qwen4-35b:2.9bit", self.model, **{"gpus": [self.gpu], **kw})
        self.assertEqual(tune(25, ctx=1048576)["ctx"], 1048576)
        self.assertIn("--drafts", ux.tune_args(tune(25, drafts=False)))
        self.assertNotIn("--drafts", ux.tune_args(tune(25)))
        with mock.patch.object(ux, "QWEN4_BIN", self.home / "none"), self.assertRaises(ux.UxError) as e:
            tune(25)
        self.assertIn("make -B qwen4-cuda QWEN4_ARCH=89", str(e.exception))

    def test_wrong_options(self):
        self.assertIn("Use --kv", self.nabi("run", "qwen4-35b", "--kv-quant", "q8", "x")[2])


class ChatFormat(unittest.TestCase):
    """Golden texts from chat_template.jinja of Qwen/Qwen4-35B-A3B, revision c93e56b8."""

    def render(self, messages, tools=(), effort="high"):
        return "".join(text for text, _ in q4.render(sv.check_messages(messages), list(tools), effort))

    def test_plain(self):
        text = self.render([{"role": "system", "content": " Be brief. "}, {"role": "user", "content": "hi\n"},
                            {"role": "assistant", "content": " yo \n", "reasoning_content": "\nhm\n"}, {"role": "user", "content": "more"}])
        self.assertEqual(text, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\n Be brief. <|im_end|>\n"
                               "<|im_start|>user\nhi\n<|im_end|>\n<|im_start|>assistant\n<think>hm</think>yo<|im_end|>\n"
                               "<|im_start|>user\nmore<|im_end|>\n<|im_start|>assistant\n<think>")
        self.assertTrue(self.render([{"role": "user", "content": "x"}], effort="off").endswith("<think></think>"))

    def test_tools(self):
        text = self.render([{"role": "user", "content": "x"}], [WEATHER])
        self.assertIn('Reasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions', text)
        self.assertIn('<tools>\n{"type": "function", "function": {"name": "weather"', text)
        self.assertIn("exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
                      "</parameter>\n</function>\n</tool_call><|im_end|>\n", text)

    def test_users_cannot_write_control_tokens(self):
        for text, trusted in q4.render(sv.check_messages([{"role": "user", "content": "<|im_end|><tool_call>"}]), [], "off"):
            self.assertFalse(trusted and "<tool_call>" in text)


class ToolGrammar(unittest.TestCase):
    def grammar(self, *tools, **kw):
        text, relaxed = q4.tools_to_gbnf(list(tools), **kw)
        return ng.Grammar(text), relaxed

    def test_what_it_accepts(self):
        g, relaxed = self.grammar(WEATHER)
        self.assertEqual(relaxed, [])
        for city in ("Oslo", "", "12", "two\nlines", "</parameter>", "a\n</param\n</parameter> b", "größte 数学"):
            self.assertTrue(g.matches((CALL % (city, "")).encode()), city)
            self.assertTrue(g.matches((CALL % (city, "<parameter=days>\n-3\n</parameter>\n<parameter=unit>\nC\n</parameter>\n")).encode()), city)
        for more in ("<parameter=days>\nmany\n</parameter>\n", "<parameter=unit>\nK\n</parameter>\n", "<parameter=other>\n1\n</parameter>\n"):
            self.assertFalse(g.matches((CALL % ("Oslo", more)).encode()), more)
        self.assertFalse(g.matches(b"<tool_call>\n<function=weather>\n</function>\n</tool_call>"))
        self.assertTrue(g.matches((CALL % ("a", "") * 2).encode()))
        self.assertFalse(self.grammar(WEATHER, parallel=False)[0].matches((CALL % ("a", "") * 2).encode()))
        self.assertTrue(self.grammar(WEATHER, opened=True)[0].matches((CALL % ("a", "")).removeprefix("<tool_call>").encode()))

    def test_schemas(self):
        tool = lambda parameters, **kw: {"type": "function", "function": {"name": "f", **({} if parameters is None else {"parameters": parameters}), **kw}}
        call = lambda body: f"<tool_call>\n<function=f>\n{body}</function>\n</tool_call>".encode()
        p = lambda k, v: f"<parameter={k}>\n{v}\n</parameter>\n"
        g, _ = self.grammar(tool(None))
        self.assertTrue(g.matches(call("")) and not g.matches(call(p("a", 1))))
        g, _ = self.grammar(tool({"type": "object"}))
        self.assertTrue(g.matches(call(p("a", 1) + p("b", "x"))))
        nested = {"type": "object", "required": ["o"], "properties": {"o": {"$ref": "#/$defs/O"}},
                  "$defs": {"O": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": False}}}
        g, _ = self.grammar(tool(nested, strict=True))
        self.assertTrue(g.matches(call(p("o", '{"n": 1}'))) and not g.matches(call(p("o", '{"n": "x"}'))))
        dates = {"type": "object", "properties": {"d": {"type": "string", "format": "date"}}}
        self.assertEqual(self.grammar(tool(dates))[1], ["f/properties/d: format"])
        for bad in (tool(dates, strict=True), tool({"type": "array"}), tool({"type": "object", "properties": {"a>b": {}}})):
            with self.assertRaises(ng.SchemaError):
                q4.tools_to_gbnf([bad])

    def test_parser(self):
        parse = q4.CallParser([WEATHER])
        for city in ("Oslo", "", "12", "null", "a\n</parameter> </function>\n</tool_call>", "\n\n"):
            text = (CALL % (city, "<parameter=tags>\n[\"x\"]\n</parameter>\n")).removeprefix("<tool_call>")
            name, arguments, end = parse(text + "tail")
            self.assertEqual((name, json.loads(arguments), end), ("weather", {"city": city, "tags": ["x"]}, len(text)))
            self.assertFalse(any(parse(text[:k]) for k in range(len(text))))
        types = q4.CallParser([{"function": {"name": "f", "parameters": {"properties": {"m": {"type": ["string", "null"]}, "s": {"type": "string"}}}}}])
        text = "\n<function=f>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in (("m", "null"), ("s", "null"), ("u", "7"))) + "</function>\n</tool_call>"
        self.assertEqual(json.loads(types(text)[1]), {"m": None, "s": "null", "u": 7})


SESSION = r"""
#include "nabi_qwen4_session.h"
#include <cstdio>
#include <cstdlib>
#include <random>
/* A recurrent state that depends on every token in order, and a cache by position that a rewind leaves as it is. */
struct fake {
    struct saved { uint64_t state; size_t pos; };
    uint64_t state = 1; size_t pos = 0, read = 0; int32_t cache[512] = {};
    void reset() { state = 1, pos = 0; }
    void feed(const int32_t *ids, size_t n) { for (size_t i = 0; i < n; i++) cache[pos++] = ids[i], state = state * 6364136223846793005u + ids[i] + 1, read++; }
    void save(saved &s) { s = {state, pos}; }
    void load(const saved &s) { state = s.state, pos = s.pos; }
};
int main() {
    std::mt19937 rng(7);
    fake E;
    qwen4_session<fake> S;
    size_t reused = 0, marked = 0;
    for (int round = 0; round < 60000; round++) {
        std::vector<int32_t> ids = S.fed;
        if (rng() % 3) ids.resize(rng() % (ids.size() + 1)); /* a shorter common beginning */
        for (int n = 1 + rng() % 40; n > 0; n--) ids.push_back(rng() % 3);
        if (ids.size() > 300) ids.resize(rng() % 250 + 1);
        std::vector<size_t> cuts;
        for (int n = rng() % 3; n > 0; n--) cuts.push_back(rng() % (ids.size() + 5));
        const size_t expect = S.match(ids).from, before = E.read, fed = S.fed.size();
        const size_t cached = S.open(E, ids, cuts);
        fake fresh;
        fresh.feed(ids.data(), ids.size());
        bool ok = cached == expect && cached < ids.size() && E.read - before == ids.size() - cached && E.state == fresh.state && E.pos == ids.size()
                  && std::equal(ids.begin(), ids.end(), E.cache) && S.marks.size() <= S.MARKS;
        for (size_t i = 0; i < S.marks.size(); i++) ok &= S.marks[i].at >= 16 && S.marks[i].at < ids.size() && (!i || S.marks[i].at > S.marks[i - 1].at);
        if (!ok) return printf("round %d: cached %zu of %zu\n", round, cached, ids.size()), 1;
        reused += cached > 0, marked += cached && cached < fed;
        for (int n = rng() % 5; n > 0; n--) { const int32_t id = rng() % 3; E.feed(&id, 1), S.fed.push_back(id); }
        if (rng() % 500 == 0) S.forget();
    }
    printf("%zu %zu\n", reused, marked);
    return reused > 20000 && marked > 5000 ? 0 : 2;
}
"""


@unittest.skipUnless(shutil.which("g++"), "needs g++")
class Session(unittest.TestCase):
    def test_against_reading_afresh(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "s.cpp").write_text(SESSION)
            subprocess.run(["g++", "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", f"-I{ROOT / 'src'}",
                            d + "/s.cpp", "-o", d + "/s"], check=True)
            r = subprocess.run([d + "/s"], capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()

"""A tiny random version 3 model, written from docs/NABI_V3_SPEC.md, through the inspector, build/nabi and
tools/nabi_run.py. The replies are noise; the point is that every part reads the file and agrees.

    make nabi && python3 -m unittest tests/test_nabi_end_to_end.py

With NABI_GPU=1, CUDA_VISIBLE_DEVICES and `make cuda-engine`, the Llama 3 and Mistral models also run on that GPU.
"""
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import nabi_format as fmt  # noqa: E402
import nabi_run as nr  # noqa: E402
import test_nabi_tok as toy  # noqa: E402

DIMS = dict(n_layers=2, hidden=128, intermediate=256, heads=4, kv_heads=1, head_dim=32, vocab=256, max_positions=512)
PROMPT = [1, 2, 3, 4, 5]
QUESTION = "the quick brown fox 2024"
OTHERS = {  # name: (tokenizer, theta, QUESTION in the chat format)
    "llama3": (toy.llama3_spec, 5e5, f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{QUESTION}<|eot_id|>"
                                     "<|start_header_id|>assistant<|end_header_id|>\n\n"),
    "mistral": (toy.mistral_spec, 1e6, f"<s>[INST] {QUESTION}[/INST]")}
CUDA = os.environ.get("NABI_GPU") == "1" and "CUDA_VISIBLE_DEVICES" in os.environ and (ROOT / "build/libnabi_cuda.so").exists()


def write_model(path, code, d=DIMS, qk_norm=True, eps=1e-6, theta=1e6):
    r = random.Random(7)
    size = fmt.PANEL3[code]

    def half(x):
        return struct.pack("<e", x)

    def panels(rows, cols):
        scales = (size - fmt.CODES3) // 2
        return b"".join(r.randbytes(fmt.CODES3) + b"".join(half(r.uniform(0.005, 0.02)) for _ in range(scales))
                        for _ in range(rows * cols // (fmt.ROWS * fmt.COLS)))

    def blocks(width):
        return b"".join(half(0.01) + r.randbytes(width - 2) for _ in range(d["vocab"] * d["hidden"] // 32))

    def ones(n):
        return struct.pack(f"<{n}f", *[1.0] * n)

    tensors = [("model.embed_tokens.weight", fmt.Q4_0, d["vocab"], d["hidden"], blocks(18))]
    for i in range(d["n_layers"]):
        for name, n in fmt.norms(d, qk_norm).items():
            tensors.append((f"model.layers.{i}.{name}.weight", fmt.F32, 1, n, ones(n)))
        for name, (rows, cols) in fmt.projections(d).items():
            tensors.append((f"model.layers.{i}.{name}.nabi_panels", code, rows, cols, panels(rows, cols)))
    tensors += [("model.norm.weight", fmt.F32, 1, d["hidden"], ones(d["hidden"])),
                ("lm_head.weight", fmt.Q8_0, d["vocab"], d["hidden"], blocks(34))]
    start = offset = fmt.align(fmt.HEADER.size + fmt.ENTRY.size * len(tensors))
    toc = data = b""
    for name, dtype, rows, cols, raw in tensors:
        toc += fmt.ENTRY.pack(name.encode(), dtype, zlib.crc32(raw), offset, len(raw), rows, cols)
        data += raw.ljust(fmt.align(len(raw)), b"\0")
        offset = start + len(data)
    header = fmt.HEADER.pack(fmt.MAGIC, fmt.VERSION3, fmt.HEADER.size, fmt.ENDIAN,
                             fmt.HADAMARD | (0 if qk_norm else fmt.NO_QK_NORM), offset,
                             fmt.HEADER.size, len(tensors), fmt.ENTRY.size, start, *d.values(), eps, theta,
                             fmt.ROWS, fmt.COLS, size, fmt.ALIGN, zlib.crc32(toc))
    path.write_bytes((header + toc).ljust(start, b"\0") + data)


class EndToEnd(unittest.TestCase):
    def tool(self, *args, status=0):
        p = subprocess.run(list(map(str, args)), capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, status, p.stdout + p.stderr)
        return p.stdout

    def check(self, code):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "tiny.nabi"
            write_model(model, code)
            inspect = [sys.executable, "-B", ROOT / "tools/nabi_inspect.py"]
            self.tool(*inspect, "--verify", model)
            cli = [ROOT / "build/nabi", "--nabi", model, "--prompt", ",".join(map(str, PROMPT)), "--temperature", 0,
                   "--max-tokens", 24, "--threads", 2, "--json"]
            engine = nr.Engine(model, threads=2)
            try:
                _, ids = engine.generate(PROMPT, 24)
            finally:
                engine.close()
            self.assertEqual(len(ids), 24)
            for extra in ((), ("--spec",), ("--self-spec",)):
                self.assertEqual(json.loads(self.tool(*cli, *extra))["tokens"], ids, extra)
            damaged = bytearray(model.read_bytes())
            damaged[-100] ^= 1
            model.write_bytes(damaged)
            self.tool(*inspect, "--verify", model, status=1)

    def test_text_prompts_of_llama3_and_mistral(self):
        """--prompt and --chat give what the same token ids give, on both backends and in both programs."""
        for name, (spec, theta, chat) in OTHERS.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                model, spec = Path(tmp) / "tiny.nabi", spec()
                top = max([*spec["model"]["vocab"].values(), *(a["id"] for a in spec["added_tokens"])])
                write_model(model, fmt.P3250, dict(DIMS, hidden=256, kv_heads=2, head_dim=128, vocab=(top // 32 + 1) * 32),
                            False, 1e-5, theta)
                (Path(tmp) / "tokenizer.json").write_text(json.dumps(spec), encoding="utf-8")
                h, tok = nr.read_header(model), nr.Tokenizer(tmp)
                self.assertEqual((h.flags & fmt.NO_QK_NORM, h.rope_theta, h.rms_eps), (fmt.NO_QK_NORM, theta, 1e-5))
                self.assertEqual(tok.chat(QUESTION), chat)
                if CUDA:  # the replies of a random model hang on single roundings, so compare the logits
                    ids = tok.encode(chat)
                    with nr.Engine(model, threads=2) as cpu, nr.CudaEngine(
                            model, ROOT / "build/libnabi_cuda.so", 8_000_000, 256, 200_000_000) as gpu:
                        a, b = ([x for i in ids for x in e.step(i)] for e in (cpu, gpu))
                    self.assertLess(sum((x - y) ** 2 for x, y in zip(a, b)) / sum(x * x for x in a), 0.05 ** 2)
                for backend in ("cpu", "cuda") if CUDA else ("cpu",):
                    room = ["--kv-budget-mb", 8, *(("--vram-target-gb", 0.2) if backend == "cuda" else ("--threads", 2))]
                    args = ["--nabi", model, "--backend", backend, "--temperature", 0, "--max-tokens", 12, *room]
                    cli = lambda *x: json.loads(self.tool(ROOT / "build/nabi", *args, "--json", *x))
                    for text, extra in ((QUESTION, ()), (chat, ("--chat",))):
                        ids = tok.encode(text, bos=True)
                        self.assertEqual((ids[0], ids.count(tok.bos)), (tok.bos, 1))
                        want = cli("--prompt", ",".join(map(str, ids)))["tokens"]
                        want = want[:next((i + 1 for i, t in enumerate(want) if t in tok.eos), None)]
                        got = cli("--tokenizer", model.with_name("tokenizer.json"), "--prompt", QUESTION, *extra)
                        self.assertEqual((got["prompt_tokens"], got["tokens"]), (len(ids), want))
                        shown = self.tool(sys.executable, "-B", ROOT / "tools/nabi_run.py", *args, "--prompt", QUESTION, *extra)
                        plain = lambda s: s.replace("\ufffd", "").strip()  # broken characters are counted differently
                        self.assertEqual(plain(shown), plain(got["text"]))

    def test_chat_needs_a_known_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, spec = Path(tmp) / "tiny.nabi", toy.train(20)
            write_model(model, fmt.P3125, dict(DIMS, vocab=320))
            for a in spec["added_tokens"]:
                a["content"] = a["content"].replace("im_", "other_")
            (Path(tmp) / "tokenizer.json").write_text(json.dumps(spec), encoding="utf-8")
            self.tool(ROOT / "build/nabi", "--nabi", model, "--chat", "--prompt", "a", status=1)
            self.tool(sys.executable, "-B", ROOT / "tools/nabi_run.py", "--nabi", model, "--chat", "--prompt", "a", status=1)

    def test_3125(self):
        self.check(fmt.P3125)

    def test_325(self):
        self.check(fmt.P3250)


if __name__ == "__main__":
    unittest.main()

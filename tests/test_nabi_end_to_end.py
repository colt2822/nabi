"""A tiny random version 3 model, written from docs/NABI_V3_SPEC.md, through the inspector, build/nabi and
tools/nabi_run.py. The replies are noise; the point is that every part reads the file and agrees.

    make nabi && python3 -m unittest tests/test_nabi_end_to_end.py
"""
import json
import random
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import nabi_format as fmt  # noqa: E402
import nabi_run as nr  # noqa: E402

DIMS = dict(n_layers=2, hidden=128, intermediate=256, heads=4, kv_heads=1, head_dim=32, vocab=256, max_positions=512)
PROMPT = [1, 2, 3, 4, 5]


def write_model(path, code):
    r, d = random.Random(7), DIMS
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
        for name, n in fmt.norms(d).items():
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
    header = fmt.HEADER.pack(fmt.MAGIC, fmt.VERSION3, fmt.HEADER.size, fmt.ENDIAN, fmt.HADAMARD, offset,
                             fmt.HEADER.size, len(tensors), fmt.ENTRY.size, start, *d.values(), 1e-6, 1e6,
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

    def test_3125(self):
        self.check(fmt.P3125)

    def test_325(self):
        self.check(fmt.P3250)


if __name__ == "__main__":
    unittest.main()

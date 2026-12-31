#!/usr/bin/env python3
"""Stream a Qwen4 BF16 sidecar to per-row symmetric INT4 with FP16 scales.

    python3 tools/qwen4_quantize_ngram.py --ngram MODEL.ngram [--out MODEL.ngram_q4]
    python3 tools/qwen4_quantize_ngram.py --verify MODEL.ngram_q4

Only NumPy is needed. The input and output have the same shard and row order.
See docs/QWEN4_NABI_V5.md for the on-disk layout.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import zlib

import numpy as np


PAGE, PARTS, DIM = 4096, 128, 128
HEADER = struct.Struct("<8s4I3Q")
CRCS = struct.Struct(f"<{PARTS}I")
# Magic, dtype, bytes per row. Q4 has one scale for all 128 values, unlike Q4_0.
BF16 = (b"NABINGR1", 4, DIM * 2)
Q4 = (b"NABINGQ4", 12, 2 + DIM // 2)


def read_header(f, fmt):
    magic, dtype, stride = fmt
    page = f.read(PAGE)
    end = HEADER.size + CRCS.size
    if len(page) != PAGE or struct.unpack_from("<I", page, end)[0] != zlib.crc32(page[:end]):
        raise ValueError(f"{f.name}: bad header CRC or short header")
    tag, version, parts, dim, code, rows, height, offset = HEADER.unpack_from(page)
    if ((tag, version, parts, dim, code, offset) != (magic, 1, PARTS, DIM, dtype, PAGE)
            or not height or rows != PARTS * height):
        raise ValueError(f"{f.name}: expected a {magic.decode()} sidecar")
    if os.fstat(f.fileno()).st_size != PAGE + rows * stride:
        raise ValueError(f"{f.name}: incorrect file size")
    return height, CRCS.unpack_from(page, HEADER.size)


def quantize_rows(raw):
    """Return [rows, 66] bytes, squared error and input energy. Even columns use the low nibble."""
    bits = np.frombuffer(raw, "<u2").reshape(-1, DIM).astype(np.uint32)
    bits <<= 16
    x = bits.view(np.float32)
    peak = np.abs(x).max(axis=1)
    if not np.isfinite(peak).all() or (peak > 7 * 65504).any():
        raise ValueError("non-finite BF16 or value exceeds INT4 * FP16 range")

    # Try a few clipping levels as well as absmax / 7. Compare the actual
    # errors after rounding the scale to FP16, independently for each row.
    best = np.full(len(x), np.inf, dtype=np.float32)
    scales = np.zeros(len(x), dtype="<f2")
    codes = np.empty(x.shape, dtype=np.int8)
    for divisor in (7, 7.5, 8, 8.5, 9):
        scale = np.maximum(peak / divisor, 2.0 ** -24).astype("<f2")
        s = scale.astype(np.float32)[:, None]
        q = x / s
        np.rint(q, out=q)
        np.clip(q, -7, 7, out=q)
        diff = q * s - x
        error = np.einsum("ij,ij->i", diff, diff)
        take = error < best
        codes[take] = q[take]
        scales[take] = scale[take]
        best[take] = error[take]

    scales[peak == 0] = 0
    packed = np.empty((len(x), Q4[2]), dtype=np.uint8)
    packed[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    u = codes.view(np.uint8)
    packed[:, 2:] = (u[:, ::2] & 15) | (u[:, 1::2] << 4)
    return packed, best.sum(dtype=np.float64), np.einsum("ij,ij->i", x, x).sum(dtype=np.float64)


def chunks(f, part, height, expected, stride, chunk_rows):
    crc = 0
    for start in range(0, height, chunk_rows):
        size = min(chunk_rows, height - start) * stride
        data = f.read(size)
        if len(data) != size:
            raise ValueError(f"{f.name}: short read in part {part}")
        crc = zlib.crc32(data, crc)
        yield data
    if crc != expected:
        raise ValueError(f"{f.name}: CRC mismatch in part {part}")


def convert(src, dst, height, crcs, chunk_rows, workers):
    started = time.monotonic()
    dst.seek(PAGE)
    out_crcs = []
    error = energy = 0.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part, expected in enumerate(crcs):
            # Executor.map can eagerly queue the entire input. Keep at most
            # one chunk per worker in flight, and write in submission order.
            pending = deque()
            crc = 0
            data = chunks(src, part, height, expected, BF16[2], chunk_rows)
            while True:
                while len(pending) < workers:
                    raw = next(data, None)
                    if raw is None:
                        break
                    pending.append(pool.submit(quantize_rows, raw))
                if not pending:
                    break
                packed, err, norm = pending.popleft().result()
                dst.write(packed)
                crc = zlib.crc32(packed, crc)
                error += err
                energy += norm
            out_crcs.append(crc)
            if hasattr(os, "posix_fadvise"):
                size = height * BF16[2]
                os.posix_fadvise(src.fileno(), PAGE + part * size, size, os.POSIX_FADV_DONTNEED)
            if (part + 1) % 8 == 0:
                print(f"[{time.monotonic() - started:.1f}s] {part + 1}/{PARTS} parts", file=sys.stderr, flush=True)

    header = HEADER.pack(Q4[0], 1, PARTS, DIM, Q4[1], PARTS * height, height, PAGE) + CRCS.pack(*out_crcs)
    dst.seek(0)
    dst.write(header + struct.pack("<I", zlib.crc32(header)))
    dst.flush()
    os.fsync(dst.fileno())
    return (error / energy) ** .5 if energy else 0.


def quantize(path, out, chunk_rows=8192, workers=4):
    path, out = Path(path), Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    if chunk_rows < 1 or workers < 1:
        raise ValueError("chunk-rows and workers must be positive")
    with path.open("rb") as src:
        height, crcs = read_header(src, BF16)
        # Publish only after validating every source CRC and flushing the full
        # file. A concurrent converter cannot overwrite an existing result.
        with tempfile.NamedTemporaryFile(dir=out.parent, prefix=out.name + ".", suffix=".tmp") as dst:
            rel = convert(src, dst, height, crcs, chunk_rows, workers)
            os.link(dst.name, out)
    return dict(output=str(out), rows=height * PARTS, bytes=out.stat().st_size, relative_l2=rel)


def verify(path):
    with Path(path).open("rb") as src:
        height, crcs = read_header(src, Q4)
        for part, expected in enumerate(crcs):
            for _ in chunks(src, part, height, expected, Q4[2], 1 << 17):
                pass
    return dict(verified=str(path), rows=height * PARTS, parts=PARTS)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ngram", type=Path, help="input .ngram from qwen4_export.py sidecar")
    mode.add_argument("--verify", type=Path, help="check the header and every payload CRC of a .ngram_q4")
    p.add_argument("--out", type=Path, help="defaults to the input path plus _q4")
    p.add_argument("--chunk-rows", type=int, default=8192)
    p.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 4))
    a = p.parse_args()
    if a.verify and a.out:
        p.error("--out requires --ngram")
    t = time.monotonic()
    try:
        result = verify(a.verify) if a.verify else quantize(a.ngram, a.out or str(a.ngram) + "_q4", a.chunk_rows, a.workers)
    except (OSError, ValueError) as e:
        p.exit(1, f"error: {e}\n")
    print(json.dumps(dict(result, seconds=round(time.monotonic() - t, 3))))


if __name__ == "__main__":
    main()

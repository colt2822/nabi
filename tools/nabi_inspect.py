#!/usr/bin/env python3
"""Inspect and audit .nabi files.

    python3 tools/nabi_inspect.py arch --list
    python3 tools/nabi_inspect.py arch llama-3.1-8b --context 8192 --json
    python3 tools/nabi_inspect.py arch config.json
    python3 tools/nabi_inspect.py --verify model.nabi     # integrity checks without weight histograms
    python3 tools/nabi_inspect.py model.nabi              # ASCII report
    python3 tools/nabi_inspect.py model.nabi --json       # the same as JSON
    python3 tools/nabi_inspect.py model.nabi --no-data    # header and tensor table only

Exit status: 0 no errors, 1 at least one file has errors, 2 bad usage or unreadable file.

A v1 weight is gamma[row] * {-3,-1,+1,+3}: the panel codes have four levels and no zero. The
report therefore gives the four levels, and a ternary view (negative / zero / positive) in which
a weight is zero exactly when the gamma of its row is zero. In the same way
    zero row     a row of a panel whose gamma is 0
    zero panel   all 32 gammas are 0; its product is always 0
    zero slice   every panel that reads one group of 128 input channels is a zero panel

Version 3 and 4 files use 3-bit panels: scale * {-7,-5,-3,-1,+1,+3,+5,+7}, with one scale per row and 128 inputs
(3.125 bits) or per 64 inputs (3.25 bits). Their reports have eight levels. There a weight is zero when its own
scale is zero, and a zero row is one whose scales in the panel are all 0.

CRC32 values are stored in the file and compared. They cover the tensor table and the tensors,
but not the header or the padding. The format stores no SHA-256: the digests are reported, and
--expect-sha256 compares the one of the whole file. Needs only the standard library.
"""
import argparse
import functools
import hashlib
import json
import math
import os
import re
import stat
import struct
import sys
import zlib
from array import array
from collections import Counter

import nabi_arch
from nabi_format import (ALIGN, BF16, CODES3, COLS, ENDIAN, ENTRY, F16, F32, HADAMARD, HEADER, MAGIC, MOE_AT, MOE_FIELDS,
                         MOE_HEADER, NO_QK_NORM, P3125, P3250, PANEL3, PANEL_BYTES, PANELS, Q4_0, Q8_0, ROWS, TIED_EMBED,
                         VERSION, VERSION3, VERSION_MOE, YARN, YARN_AT, YARN_FIELDS, YARN_FLAG, align, norms, projections, routers,
                         valid_v3_count, yarn_problem)

DTYPE_NAMES = {PANELS: "PANELS", P3125: "P3125", P3250: "P3250", F32: "F32", F16: "F16", BF16: "BF16", Q4_0: "Q4_0", Q8_0: "Q8_0"}
FLOATS = {F32: (4, 0x7F800000), F16: (2, 0x7C00), BF16: (2, 0x7F80)}  # width, exponent mask
BLOCK_BYTES = {Q4_0: 18, Q8_0: 34}
CODE_BYTES = PANEL_BYTES - 2 * ROWS
LEVELS = ("-3", "-1", "+1", "+3")  # code = s + 2t
LEVELS3 = tuple(f"{v:+d}" for v in range(-7, 8, 2))
MATRICES = {PANELS: PANEL_BYTES, **PANEL3}  # bytes per panel
CHUNK_PANELS = 256
READ = 1 << 20
MAX_TOP_K, MAX_EXPERTS = 8, 65535  # NABI_MOE_TOP_K_MAX, NABI_MOE_EXPERTS_MAX
CAP = 1 << 24  # largest dimension nabi_file_open() accepts
HEADER_FIELDS = ("version header_bytes endian flags file_bytes toc_offset n_tensors tensor_bytes data_offset "
                 "n_layers hidden intermediate heads kv_heads head_dim vocab max_positions rms_eps rope_theta "
                 "panel_rows panel_cols panel_bytes align toc_crc32").split()
EMBED, HEAD = "model.embed_tokens.weight", "lm_head.weight"


# ---- structure -------------------------------------------------------------------------------

def has_3bit(h):
    return h["version"] in (VERSION3, VERSION_MOE)


def check_header(h, size):
    """Error messages for a header dict. The limits are those of nabi_file_open()."""
    three, moe = has_3bit(h), h["version"] == VERSION_MOE
    panel_bytes = h["panel_bytes"] if three and h["panel_bytes"] in PANEL3.values() else PANEL3[P3125] if three else PANEL_BYTES
    fixed = dict(version=h["version"] if three else VERSION, header_bytes=HEADER.size, endian=ENDIAN, tensor_bytes=ENTRY.size,
                 toc_offset=HEADER.size, panel_rows=ROWS, panel_cols=COLS, panel_bytes=panel_bytes, align=ALIGN)
    out = [f"header: {k} is {h[k]}, want {v}" for k, v in fixed.items() if h[k] != v]
    if h["file_bytes"] != size:
        out.append(f"header: file_bytes is {h['file_bytes']} but the file has {size} (truncated or trailing data)")
    end = HEADER.size + ENTRY.size * h["n_tensors"]
    if h["data_offset"] % ALIGN or not end <= h["data_offset"] <= size:
        out.append(f"header: data_offset {h['data_offset']} is misaligned or outside [{end}, {size}]")
    if three and not valid_v3_count(h["n_layers"], h["n_tensors"], not h["flags"] & NO_QK_NORM):
        out.append(f"header: invalid v{h['version']} tensor count {h['n_tensors']} for {h['n_layers']} layers")
    if not h["n_tensors"]:
        out.append("header: no tensors")
    dims = ("n_layers", "hidden", "intermediate", "heads", "kv_heads", "head_dim", "vocab")
    att = h["heads"] * h["head_dim"]
    bad = [k for k in dims if not h[k]] + [k for k in dims[1:4] + dims[5:6] if h[k] > CAP]
    if bad or att > CAP:
        out.append(f"header: dimension is zero or too large: {', '.join(bad) or 'heads * head_dim'}")
    elif (h["hidden"] % COLS or h["intermediate"] % COLS or att % COLS or h["heads"] % h["kv_heads"]
          or h["head_dim"] % 2 or h["kv_heads"] * h["head_dim"] % ROWS):
        out.append(f"header: dimensions do not fit {ROWS}x{COLS} panels")
    if not 0 <= h["rms_eps"] < math.inf or not 0 < h["rope_theta"] < math.inf:
        out.append(f"header: bad rms_eps {h['rms_eps']} or rope_theta {h['rope_theta']}")
    if h["flags"] & YARN_FLAG and h["version"] == VERSION_MOE:
        out.append("header: YaRN and experts need the same header fields")
    if h.get("yarn"):
        problem = yarn_problem(h["yarn"]) or (None if h["rope_theta"] > 1 else "YaRN needs rope_theta above 1")
        if problem:
            out.append(f"header: {problem}")
    if moe:
        n, top_k, inter = (h[k] for k in MOE_FIELDS)
        if not 1 <= top_k <= min(n, MAX_TOP_K) or n > MAX_EXPERTS:
            out.append(f"header: bad number of experts: {n}, {top_k} per token")
        if not inter or inter % COLS or top_k * inter != h["intermediate"]:
            out.append(f"header: bad expert size: {top_k} x {inter}, intermediate is {h['intermediate']}")
    return out


def check_entry(t, h, size):
    """Error messages for one tensor table entry."""
    out = []
    rows, cols, dtype = t["rows"], t["cols"], t["dtype_code"]
    if t["offset"] % ALIGN or t["offset"] < h["data_offset"] or t["offset"] + t["bytes"] > size:
        out.append(f"data [{t['offset']}, +{t['bytes']}) is out of bounds or misaligned")
    if not 0 < rows < 1 << 32 or not 0 < cols < 1 << 30:
        return out + [f"bad shape {rows}x{cols}"]
    if dtype in MATRICES:
        fits, want = rows % ROWS == 0 and cols % COLS == 0, rows * cols // (ROWS * COLS) * MATRICES[dtype]
        if dtype in PANEL3 and not (has_3bit(h) and h["panel_bytes"] == PANEL3[dtype]):
            out.append(f"{t['dtype']} does not match version {h['version']} with panels of {h['panel_bytes']} bytes")
    elif dtype in BLOCK_BYTES:
        fits, want = cols % 32 == 0, rows * (cols // 32) * BLOCK_BYTES[dtype]
    elif dtype in FLOATS:
        fits, want = True, rows * cols * FLOATS[dtype][0]
    else:
        return out + [f"unknown dtype {dtype}"]
    if not fits:
        out.append(f"shape {rows}x{cols} does not fit {t['dtype']}")
    elif want != t["bytes"]:
        out.append(f"{t['bytes']} bytes, but {t['dtype']} {rows}x{cols} needs {want}")
    return out


def check_inventory(h, tensors):
    """Compare names, kinds and shapes with what the exporter writes. Returns (errors, warnings)."""
    errors, warnings = [], []
    qk = not h["flags"] & NO_QK_NORM
    count = h["n_layers"] * (11 if qk else 9)
    if count > len(tensors):  # also bounds the loop below
        return [f"{h['n_layers']} layers need {count} tensors, the table has {len(tensors)}"], []
    want = {}
    panels = next((c for c, n in PANEL3.items() if n == h["panel_bytes"]), PANELS) if has_3bit(h) else PANELS
    for i in range(h["n_layers"]):
        for part, n in norms(h, qk).items():
            want[f"model.layers.{i}.{part}.weight"] = ((F32,), 1, n)
        for part, shape in projections(h).items():
            want[f"model.layers.{i}.{part}.nabi_panels"] = ((panels,), *shape)
        for part, shape in routers(h).items():
            want[f"model.layers.{i}.{part}.weight"] = ((BF16,), *shape)
    table = (tuple(set(DTYPE_NAMES) - set(MATRICES)), h["vocab"], h["hidden"])
    optional = {"model.norm.weight": ((F32,), 1, h["hidden"]), EMBED: table, HEAD: table}
    names = {t["name"]: t for t in tensors}
    missing = [n for n in want if n not in names]
    if missing:
        errors.append(f"{len(missing)} tensors are missing: {', '.join(missing[:4])}")
    extra = [n for n in names if n not in want and n not in optional]
    if not qk and any(n.endswith((".q_norm.weight", ".k_norm.weight")) for n in extra):
        errors.append("the no-QK-norm flag is set but the file has q_norm or k_norm tensors")
    if extra:
        warnings.append(f"{len(extra)} unexpected tensors: {', '.join(extra[:4])}")
    for name, (dtypes, rows, cols) in {**want, **optional}.items():
        t = names.get(name)
        if t and (t["dtype_code"] not in dtypes or (t["rows"], t["cols"]) != (rows, cols)):
            errors.append(f"{name}: {t['dtype']} {t['rows']}x{t['cols']} does not match the header ({rows}x{cols})")
    tied = bool(h["flags"] & TIED_EMBED)
    if tied and EMBED not in names:
        errors.append(f"the tied-embedding flag is set but {EMBED} is absent")
    if tied and HEAD in names:
        warnings.append(f"the tied-embedding flag is set, so {HEAD} is unused")
    absent = [n for n in optional if n not in names and not (tied and n == HEAD)]
    if absent:
        warnings.append(f"not a complete model, absent: {', '.join(absent)}")
    return errors, warnings


# ---- tensor contents -------------------------------------------------------------------------

@functools.lru_cache(maxsize=8)
def plane_mask(panels):
    """Selects the s bytes (even code bytes) of consecutive panels read as one little-endian integer."""
    return int.from_bytes((b"\xff\0" * (CODE_BYTES // 2) + bytes(2 * ROWS)) * panels, "little")


def count_codes(data, mask, weights):
    """[count of code 0, 1, 2, 3] in the (s byte, t byte) pairs that mask, with `weights` bits set, selects."""
    x = int.from_bytes(data, "little")
    s, t = x & mask, (x >> 8) & mask
    ns, nt, both = s.bit_count(), t.bit_count(), (s & t).bit_count()
    return [weights - ns - nt + both, ns - both, nt - both, both]


def halves(data):
    a = array("H", data)
    if sys.byteorder == "big":
        a.byteswap()
    return a


@functools.lru_cache(maxsize=None)
def half_value(bits):
    return struct.unpack("<e", bits.to_bytes(2, "little"))[0]


def scale_stats(raw, signed=False):
    """Exact statistics of a Counter of binary16 bit patterns, over the magnitudes of the non-zero finite ones."""
    values, zero, negative, invalid = Counter(), 0, 0, 0
    for bits, n in raw.items():
        if bits & 0x7C00 == 0x7C00 or (bits >= 0x8000 and not signed):
            invalid += n
        elif not bits & 0x7FFF:
            zero += n
        else:
            values[half_value(bits & 0x7FFF)] += n
            negative += n if bits >= 0x8000 else 0
    out = dict(count=sum(raw.values()), zero=zero, negative=negative, invalid=invalid)
    n = sum(values.values())
    if not n:
        return dict(out, min=None, p01=None, median=None, p99=None, max=None, mean=None, log2_histogram={})
    ordered, hist = sorted(values.items()), Counter()
    for v, c in ordered:
        hist[math.frexp(v)[1] - 1] += c  # v is in [2^e, 2^(e+1))

    def quantile(q):  # nearest rank
        left = max(1, math.ceil(q * n))
        for v, c in ordered:
            left -= c
            if left <= 0:
                return v

    return dict(out, min=ordered[0][0], p01=quantile(0.01), median=quantile(0.5), p99=quantile(0.99),
                max=ordered[-1][0], mean=math.fsum(v * c for v, c in ordered) / n,
                log2_histogram={str(e): hist[e] for e in range(min(hist), max(hist) + 1)})


def panel_tails(data, size):
    """Scale bytes after each panel's packed codes, including both 64-input groups for P3250."""
    start = CODE_BYTES if size == PANEL_BYTES else CODES3
    return [data[i:i + size - start] for i in range(start, len(data), size)]


class PanelStats:
    """Mergeable totals of panel tensors."""
    LEVELS = LEVELS

    def __init__(self):
        self.codes, self.zero_codes = [0] * len(self.LEVELS), [0] * len(self.LEVELS)  # zero_codes: codes whose gamma is 0
        self.gammas = Counter()
        self.panels = self.zero_panels = self.zero_rows = self.slices = self.zero_slices = 0

    def merge(self, o):
        self.codes = [a + b for a, b in zip(self.codes, o.codes)]
        self.zero_codes = [a + b for a, b in zip(self.zero_codes, o.zero_codes)]
        self.gammas.update(o.gammas)
        for k in ("panels", "zero_panels", "zero_rows", "slices", "zero_slices"):
            setattr(self, k, getattr(self, k) + getattr(o, k))

    def scan(self, chunks, panels_per_slice):
        """chunks: whole panels in file order, [cols/128][rows/32]."""
        zero_in_slice = Counter()
        row_mask = int.from_bytes(b"\xff\0" * 16, "little")
        for data in chunks:
            n = len(data) // PANEL_BYTES
            self.codes = [a + b for a, b in zip(self.codes, count_codes(data, plane_mask(n), n * ROWS * COLS))]
            tails = panel_tails(data, PANEL_BYTES)
            gammas = Counter(halves(b"".join(tails)))
            self.gammas.update(gammas)
            for p in range(n) if gammas[0] else ():
                rows = [r for r, g in enumerate(halves(tails[p])) if g == 0]
                if not rows:
                    continue
                start = p * PANEL_BYTES
                self.zero_rows += len(rows)
                if len(rows) == ROWS:
                    self.zero_panels += 1
                    zero_in_slice[(self.panels + p) // panels_per_slice] += 1
                    found = [count_codes(data[start:start + PANEL_BYTES], plane_mask(1), ROWS * COLS)]
                else:
                    found = []
                    for r in rows:  # st[r >> 4][octet][r & 15][s|t]
                        at = start + 512 * (r >> 4) + 2 * (r & 15)
                        pairs = bytearray(32)
                        pairs[0::2], pairs[1::2] = data[at:at + 512:32], data[at + 1:at + 512:32]
                        found.append(count_codes(pairs, row_mask, COLS))
                for counts in found:
                    self.zero_codes = [a + b for a, b in zip(self.zero_codes, counts)]
            self.panels += n
        self.slices += self.panels // panels_per_slice
        self.zero_slices += sum(c == panels_per_slice for c in zero_in_slice.values())

    def report(self):
        total = sum(self.codes)
        live = [a - b for a, b in zip(self.codes, self.zero_codes)]
        share = [c / total for c in self.codes] if total else [0.0] * len(live)
        half = len(live) // 2
        return dict(
            weights=total, codes=dict(zip(self.LEVELS, self.codes)), code_fractions=dict(zip(self.LEVELS, share)),
            code_entropy_bits=max(0.0, -sum(p * math.log2(p) for p in share if p)),
            ternary=dict(negative=sum(live[:half]), zero=sum(self.zero_codes), positive=sum(live[half:])),
            sparsity=dict(panels=self.panels, zero_panels=self.zero_panels,
                          zero_panel_fraction=self.zero_panels / self.panels if self.panels else 0.0,
                          rows=self.panels * ROWS, zero_rows=self.zero_rows,
                          slices=self.slices, zero_slices=self.zero_slices),
            scales=scale_stats(self.gammas))


@functools.lru_cache(maxsize=None)
def masks3(size, panels, row=None, half=None):
    """Bit 0 of the bytes that count_codes3() looks at, for all weights of consecutive panels or for one row and
    64 inputs, and the number of those weights. See nabi3_panel in src/nabi3_cuda_ops.cuh: a row has four groups of
    three words, `first` is the word that a group starts with."""
    def mask(words):
        one = bytearray(size)
        for w in words:
            for r in range(ROWS) if row is None else (row,):
                at = 512 * (w >> 2) + 64 * (r & 7) + 16 * (r >> 3) + 4 * (w & 3)
                one[at:at + 4] = b"\1\1\1\1"
        return int.from_bytes(one * panels, "little")

    firsts = [0, 3, 6, 9] if half is None else [6 * half, 6 * half + 3]

    def split(k):  # {distance in bits of word k of a group from the first: mask of the first words}
        out = {}
        for f in firsts:
            distance = 512 * ((f + k >> 2) - (f >> 2)) + 4 * ((f + k & 3) - (f & 3))
            out.setdefault(8 * distance, []).append(f)
        return [(d, mask(w)) for d, w in out.items()]
    rows = ROWS if row is None else 1
    return mask(range(firsts[0], firsts[-1] + 3)), mask(firsts), split(1), split(2), panels * rows * 32 * len(firsts)


def count_codes3(data, masks):
    """[count of level -7, -5, .. +7]. Codes 0-5 of eight are in the upper six bits of the three bytes of a group.
    Codes 6 and 7 are in the lower two of each."""
    every, first, second, third, weights = masks
    x = int.from_bytes(data, "little")
    a, b, c = x, sum(x >> d & 3 * m for d, m in second), sum(x >> d & 3 * m for d, m in third)
    fields = every * 0x24
    triples = ((x >> 2 & fields, x >> 1 & fields, x & fields),
               (a & first * 2 | b & first, (a & first) << 1 | c >> 1 & first, b & first * 2 | c & first))
    out = [0] * 8
    for (h, m, l), n in zip(triples, (weights // 4 * 3, weights // 4)):
        hm, hl, ml = h & m, h & l, m & l
        nh, nm, nl, nhm, nhl, nml, all3 = (v.bit_count() for v in (h, m, l, hm, hl, ml, hm & l))
        counts = (n - nh - nm - nl + nhm + nhl + nml - all3, nl - nhl - nml + all3, nm - nhm - nml + all3, nml - all3,
                  nh - nhm - nhl + all3, nhl - all3, nhm - all3, all3)
        for code, k in enumerate(counts):  # two's complement: codes 4-7 are levels -7 .. -1
            out[(code + 4) % 8] += k
    return out


class PanelStats3(PanelStats):
    """The same for 3-bit panels of `size` bytes."""
    LEVELS = LEVELS3

    def scan(self, chunks, panels_per_slice, size):
        spans, zero_in_slice = (size - CODES3) // (2 * ROWS), Counter()
        for data in chunks:
            n = len(data) // size
            self.codes = [a + b for a, b in zip(self.codes, count_codes3(data, masks3(size, n)))]
            scales = halves(b"".join(panel_tails(data, size)))
            raw = Counter(scales)
            self.gammas.update(raw)
            for p in range(n) if raw[0] else ():
                mine = scales[p * spans * ROWS:(p + 1) * spans * ROWS]
                zero = [i for i, g in enumerate(mine) if g == 0]
                panel = data[p * size:(p + 1) * size]
                for i in zero:
                    for half in (0, 1) if spans == 1 else (i // ROWS,):
                        found = count_codes3(panel, masks3(size, 1, i % ROWS, half))
                        self.zero_codes = [a + b for a, b in zip(self.zero_codes, found)]
                self.zero_rows += sum(k == spans for k in Counter(i % ROWS for i in zero).values())
                if len(zero) == len(mine):
                    self.zero_panels += 1
                    zero_in_slice[(self.panels + p) // panels_per_slice] += 1
            self.panels += n
        self.slices += self.panels // panels_per_slice
        self.zero_slices += sum(c == panels_per_slice for c in zero_in_slice.values())


def count_nonfinite(data, width, exponent):
    """Number of little-endian floats whose exponent bits are all ones."""
    n = len(data) // width
    lanes = lane_ones(n, width)
    x = int.from_bytes(data, "little") & lanes * exponent
    low = exponent & -exponent  # adding it carries into the (cleared) sign bit only if every bit is set
    return ((x + lanes * low) & lanes * (exponent + low)).bit_count()


@functools.lru_cache(maxsize=8)
def lane_ones(n, width):
    return int.from_bytes((b"\1" + bytes(width - 1)) * n, "little")


def read_chunks(f, offset, length, size):
    """Yield bytes of [offset, offset + length); stops early if the file shrank."""
    f.seek(offset)
    while length:
        data = f.read(min(length, size))
        if not data:
            return
        length -= len(data)
        yield data


def audit_tensor(f, t, sha, verify):
    """Read one tensor. Adds its results to t; returns (error messages, PanelStats or None)."""
    dtype, errors = t["dtype_code"], []
    crc, seen, digest = 0, 0, hashlib.sha256() if sha else None
    unit = MATRICES.get(dtype) or BLOCK_BYTES.get(dtype, 4)

    def chunks(size):
        nonlocal crc, seen
        for data in read_chunks(f, t["offset"], t["bytes"], size):
            crc = zlib.crc32(data, crc)
            seen += len(data)
            if digest:
                digest.update(data)
            yield data[:len(data) - len(data) % unit] if dtype not in FLOATS else data

    stats = None
    if dtype in MATRICES:
        panels = chunks(CHUNK_PANELS * unit)
        if verify:
            raw = Counter()
            for data in panels:
                raw.update(halves(b"".join(panel_tails(data, unit))))
            scales = t["panel_scales"] = scale_stats(raw)
        else:
            stats = PanelStats() if dtype == PANELS else PanelStats3()
            stats.scan(panels, t["rows"] // ROWS, *([] if dtype == PANELS else [unit]))
            t["panels"] = stats.report()
            scales = t["panels"]["scales"]
        if scales["invalid"]:
            errors.append(f"{t['dtype']} panel scales (gammas): {scales['invalid']} negative or not finite "
                          "(expected binary16 scales from +0 to 65504)")
    elif dtype in BLOCK_BYTES:
        raw = Counter()
        for data in chunks(READ // unit * unit):
            pairs = bytearray(len(data) // unit * 2)
            pairs[0::2], pairs[1::2] = data[0::unit], data[1::unit]
            raw.update(halves(bytes(pairs)))
        t["scales"] = scale_stats(raw, signed=True)
        if t["scales"]["invalid"]:
            errors.append(f"{t['scales']['invalid']} block scales are not finite")
    else:
        t["nonfinite"] = sum(count_nonfinite(data, *FLOATS[dtype]) for data in chunks(READ))
        if t["nonfinite"]:
            errors.append(f"values not finite (NaN or Inf): {t['nonfinite']}")
    t["crc32_actual"] = f"{crc:08x}"
    t["crc_ok"] = seen == t["bytes"] and crc == int(t["crc32"], 16)
    if digest:
        t["sha256"] = digest.hexdigest()
    if not t["crc_ok"]:
        errors.insert(0, f"CRC32 mismatch: stored {t['crc32']}, computed {crc:08x}")
    return errors, stats


# ---- report ----------------------------------------------------------------------------------

def printable(raw):
    return "".join(chr(b) if 32 <= b < 127 and b != 92 else f"\\x{b:02x}" for b in raw)


def file_sha256(f):
    digest = hashlib.sha256()
    f.seek(0)
    while data := f.read(READ):
        digest.update(data)
    return digest.hexdigest()


def inspect(path, data=True, sha=True, expect_sha256=None, *, verify=False):
    """Audit one file and return the report as a dict; report["ok"] means no errors.

    With verify=True, check panel scales and checksums without computing weight statistics.
    Damage is reported, never raised. OSError means that the file could not be read."""
    if verify and not data:
        raise ValueError("verification requires tensor data")
    with open(path, "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise OSError(f"{path}: not a regular file")
        report = dict(file=str(path), file_bytes=info.st_size, ok=False, data_checked=False, errors=[], warnings=[])
        if sha or expect_sha256:
            report["sha256"] = file_sha256(f)
            if expect_sha256 and report["sha256"] != expect_sha256.lower():
                report["errors"].append(f"SHA-256 is {report['sha256']}, expected {expect_sha256.lower()}")
        audit(f, info.st_size, report, data, sha, verify)
    report["ok"] = not report["errors"]
    return report


def audit(f, size, report, data, sha, verify):
    errors, warnings = report["errors"], report["warnings"]
    f.seek(0)
    head = f.read(HEADER.size)
    if head[:8] != MAGIC:
        errors.append(f"not a .nabi file: magic is '{printable(head[:8])}', want '{MAGIC.decode()}'")
        return
    if len(head) < HEADER.size:
        errors.append(f"header is truncated to {len(head)} bytes")
        return
    h = report["header"] = dict(zip(HEADER_FIELDS, HEADER.unpack(head)[1:]))
    moe = h["version"] == VERSION_MOE
    if moe:
        h.update(zip(MOE_FIELDS, MOE_HEADER.unpack_from(head, MOE_AT)))
    report["flags"] = [n for bit, n in ((HADAMARD, "hadamard"), (TIED_EMBED, "tied_embed"), (NO_QK_NORM, "no_qk_norm"),
                                       (YARN_FLAG, "yarn")) if h["flags"] & bit]
    if h["flags"] & YARN_FLAG and not moe:
        h["yarn"] = dict(zip(YARN_FIELDS, YARN.unpack_from(head, YARN_AT)))
    header_errors = check_header(h, size)
    errors += header_errors
    if h["flags"] & ~(HADAMARD | TIED_EMBED | NO_QK_NORM | YARN_FLAG):
        warnings.append(f"header: unknown flags {h['flags']:#x}")
    if moe and any(head[MOE_AT + MOE_HEADER.size:]):
        errors.append("header: reserved bytes are not zero")  # nabi_file_open() refuses them in version 4
    elif not moe and any(head[YARN_AT + (YARN.size if "yarn" in h else 0):]):
        warnings.append("header: reserved bytes are not zero")
    if h["version"] not in (VERSION, VERSION3, VERSION_MOE) or (h["endian"], h["header_bytes"], h["tensor_bytes"]) != (ENDIAN, HEADER.size, ENTRY.size):
        return  # the table cannot be interpreted
    report["format"] = dict(bits_per_weight=8 * h["panel_bytes"] / (ROWS * COLS), activation_max=127 if has_3bit(h) else 31)
    toc_end = HEADER.size + ENTRY.size * h["n_tensors"]
    if toc_end > size:
        errors.append(f"tensor table: {h['n_tensors']} entries do not fit the file")
        return

    toc = f.read(toc_end - HEADER.size)
    crc = zlib.crc32(toc)
    report["toc_crc_ok"] = crc == h["toc_crc32"]
    if not report["toc_crc_ok"]:
        errors.append(f"tensor table: CRC32 mismatch: stored {h['toc_crc32']:08x}, computed {crc:08x}")
    tensors, sound, names = [], [], set()
    for i, (raw, dtype, crc, offset, length, rows, cols) in enumerate(ENTRY.iter_unpack(toc)):
        name = printable(raw.split(b"\0")[0])
        t = dict(name=name, dtype=DTYPE_NAMES.get(dtype, f"?{dtype}"), dtype_code=dtype, rows=rows, cols=cols,
                 offset=offset, bytes=length, crc32=f"{crc:08x}")
        bad = check_entry(t, h, size)
        if b"\0" not in raw or not name:
            bad.append("name is empty or not terminated")
        if name in names:
            bad.append("duplicate name")
        names.add(name)
        if any(raw[len(raw.split(b"\0")[0]):]) or any(toc[i * ENTRY.size + 104:(i + 1) * ENTRY.size]):
            warnings.append(f"tensor {i} ({name}): reserved bytes are not zero")
        errors += [f"tensor {i} ({name}): {e}" for e in bad]
        tensors.append(t)
        if not bad:
            sound.append(t)
    report["tensors"] = tensors

    # Overlapping tensors are not read, so the work is bounded by the file size.
    readable, gaps, pos = [], [], toc_end
    for t in sorted(sound, key=lambda t: t["offset"]):
        if t["offset"] < pos:
            errors.append(f"{t['name']}: overlaps the tensor before it")
            continue
        gaps.append((pos, t["offset"]))
        pos = t["offset"] + t["bytes"]
        readable.append(t)
    gaps.append((pos, size))
    if not header_errors:
        more, notes = check_inventory(h, tensors)
        errors += more
        warnings += notes
    if len(readable) == len(tensors):  # otherwise a gap may be a damaged tensor
        if any(end - begin >= ALIGN for begin, end in gaps) or align(pos) != size:
            warnings.append("unused space between or after the tensors")
        if any(any(chunk) for begin, end in gaps for chunk in read_chunks(f, begin, end - begin, READ)):
            warnings.append("padding is not zero")
    if not data:
        return

    report["data_checked"] = len(readable) == len(tensors)
    kind = PanelStats3 if has_3bit(h) else PanelStats
    layers, total = {}, kind()
    for t in readable:
        bad, stats = audit_tensor(f, t, sha, verify)
        errors += [f"{t['name']}: {e}" for e in bad]
        if type(stats) is kind:
            m = re.match(r"model\.layers\.(\d{1,9})\.", t["name"])
            layers.setdefault(int(m[1]) if m else -1, kind()).merge(stats)
            total.merge(stats)
    if verify:
        return
    report["layers"] = [dict(layer=i if i >= 0 else None, **s.report()) for i, s in sorted(layers.items())]
    report["totals"] = total.report()


def to_json(reports):
    """Strict JSON: a header can hold NaN or infinity, which become null."""
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return None if isinstance(x, float) and not math.isfinite(x) else x
    return json.dumps(clean(reports), indent=1, allow_nan=False)


def bar(n, largest, width=40):
    return "#" * (max(1, round(width * n / largest)) if n else 0)


def histogram(scales):
    s = scales
    out = [f"  {s['count']} scales: {s['zero']} zero, {s['negative']} negative, {s['invalid']} invalid"]
    if s["max"] is not None:
        out.append("  magnitude: " + "  ".join(f"{k} {s[k]:.4g}" for k in ("min", "p01", "median", "p99", "max", "mean")))
        largest = max(s["log2_histogram"].values())
        out += [f"  2^{e:<4}{n:>12} {bar(n, largest)}".rstrip() for e, n in s["log2_histogram"].items()]
    return out


def to_ascii(r, per_tensor=False):
    out = [f"{printable(os.fsencode(r['file']))}: {r['file_bytes']} bytes"]
    if "sha256" in r:
        out.append(f"SHA-256 {r['sha256']}")
    if "header" in r:
        h = r["header"]
        out += ["", "HEADER", f"  version {h['version']}, flags {'+'.join(r['flags']) or 'none'}, "
                f"{h['n_tensors']} tensors, data at {h['data_offset']}",
                "  " + ", ".join(f"{k} {h[k]}" for k in HEADER_FIELDS[9:15]),
                "  " + ", ".join(f"{k} {h[k]}" for k in HEADER_FIELDS[15:19])]
        if h.get("num_experts"):
            out.append("  " + ", ".join(f"{k} {h[k]}" for k in MOE_FIELDS))
        if "yarn" in h:
            out.append("  YaRN: " + ", ".join(f"{k} {v:g}" for k, v in h["yarn"].items()))
        if "format" in r:
            f = r["format"]
            out.append(f"  {f['bits_per_weight']:g} bits per weight, activations rounded to [-{f['activation_max']}, {f['activation_max']}]")
    if "tensors" in r:
        kinds = {}
        for t in r["tensors"]:
            count, size = kinds.get(t["dtype"], (0, 0))
            kinds[t["dtype"]] = count + 1, size + t["bytes"]
        checked = [t for t in r["tensors"] if "crc_ok" in t]
        out += ["", "TENSORS"] + [f"  {k:<8}{n:>6} tensors {size:>15} bytes" for k, (n, size) in kinds.items()]
        out.append(f"  CRC32: table {'ok' if r['toc_crc_ok'] else 'BAD'}, "
                   + (f"{sum(t['crc_ok'] for t in checked)} of {len(r['tensors'])} tensors ok" if checked or r["data_checked"]
                      else "tensors not checked"))
        if per_tensor:
            out.append(f"  {'crc32':<9}{'':<5}{'dtype':<8}{'shape':>14}{'offset':>14}{'bytes':>13}  name")
            for t in r["tensors"]:
                state = {True: "ok", False: "BAD", None: "-"}[t.get("crc_ok")]
                shape = f"{t['rows']}x{t['cols']}"
                out.append(f"  {t['crc32']:<9}{state:<5}{t['dtype']:<8}{shape:>14}{t['offset']:>14}{t['bytes']:>13}"
                           f"  {t['name']}")
    if r.get("layers"):
        levels = tuple(r["totals"]["codes"])
        out += ["", "CODES (% of weights) AND ZERO PANELS",
                "  layer" + "".join(f"{x:>7}" for x in levels) + "  bits |    neg   zero    pos |"
                "    zero panels    zero rows  zero slices | median gamma"]
        for x in r["layers"] + [dict(r["totals"], layer="all")]:
            n, tern, sp, med = x["weights"] or 1, x["ternary"], x["sparsity"], x["scales"]["median"]
            out.append(f"  {'other' if x['layer'] is None else x['layer']:>5}"
                       + "".join(f"{100 * x['code_fractions'][k]:7.2f}" for k in levels)
                       + f"{x['code_entropy_bits']:6.3f} |"
                       + "".join(f"{100 * tern[k] / n:7.2f}" for k in ("negative", "zero", "positive"))
                       + f" |{sp['zero_panels']:>7}/{sp['panels']:<7}{sp['zero_rows']:>13}"
                         f"{sp['zero_slices']:>6}/{sp['slices']:<6}| " + (f"{med:.4g}" if med is not None else "-"))
        out += ["", "PANEL SCALES (gamma), bins [2^e, 2^(e+1))"] + histogram(r["totals"]["scales"])
    for t in r.get("tensors", ()):
        if "scales" in t:
            out += ["", f"BLOCK SCALES of {t['name']} ({t['dtype']})"] + histogram(t["scales"])
    out.append("")
    out += [f"WARNING {w}" for w in r["warnings"]] + [f"ERROR   {e}" for e in r["errors"]]
    scope = "" if r["data_checked"] else " (tensor data not fully checked)"
    out.append(f"RESULT  {'OK' if r['ok'] else 'DAMAGED'}: {len(r['errors'])} errors, "
               f"{len(r['warnings'])} warnings{scope}")
    return "\n".join(out)


def arch_main(argv):
    ap = argparse.ArgumentParser(prog="nabi_inspect.py arch", description="Plan .nabi v3 or v4 memory usage")
    ap.add_argument("source", nargs="?", help="profile, HF config.json, model directory or v3/v4 file")
    ap.add_argument("--list", action="store_true", help="list built-in profiles")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--context", type=int, help="tokens per sequence (default up to 4096)")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--kv-bytes", type=int, choices=(1, 2, 4), default=2)
    ap.add_argument("--panel-bytes", type=int, choices=tuple(PANEL3.values()))
    a = ap.parse_args(argv)
    if a.list:
        if a.source:
            ap.error("--list takes no source")
        print(json.dumps(list(nabi_arch.PROFILES)) if a.json else "\n".join(nabi_arch.PROFILES))
        return 0
    if not a.source:
        ap.error("provide a source or --list")
    try:
        if a.source.endswith(".nabi"):
            report = inspect(a.source, data=False, sha=False)
            if report["errors"]:
                ap.error("; ".join(report["errors"]))
            h = report["header"]
            if not has_3bit(h) or a.panel_bytes:
                ap.error("expected a v3 or v4 file without a panel size override")
            # A window policy cannot be recovered from a binary header, nor a scaling other than YaRN.
            meta = dict(header=h, qk_norm=not h["flags"] & NO_QK_NORM, candidates=nabi_arch.matching_profiles(h),
                        cache_policy="full context (window unknown)")
            weights = sum(t["bytes"] for t in report["tensors"])
            context = min(4096, h["max_positions"] or 4096) if a.context is None else a.context
            budget = nabi_arch.resident_budget(h, weights, context, a.kv_bytes, a.batch, h["panel_bytes"])
            meta["warnings"] = report["warnings"]
        else:
            arch = nabi_arch.load_arch(a.source)
            meta = arch.metadata()
            context = min(4096, arch.max_positions) if a.context is None else a.context
            budget = nabi_arch.memory_budget(arch, context, a.kv_bytes,
                                             a.panel_bytes or PANEL3[P3125], a.batch)
    except (ValueError, OSError) as e:
        ap.error(str(e))
    result = dict(**meta, budget=budget)
    if a.json:
        print(json.dumps(result))
    else:
        for key, value in result.items():
            if key == "layer_types" and value:
                value = dict(Counter(value))
            if isinstance(value, dict):
                print(key)
                for field, number in value.items():
                    print(f"  {field:24} {number}")
            else:
                print(f"{key:26} {value}")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "arch":
        return arch_main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 epilog="Use arch --help for architecture profiles and memory budgets.")
    ap.add_argument("files", nargs="+", metavar="FILE", help=".nabi file")
    ap.add_argument("--json", action="store_true", help="print a JSON list with one report per file")
    ap.add_argument("--tensors", action="store_true", help="list every tensor in the ASCII report")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true",
                      help="check header, shapes, CRCs, NaN/Inf and panel scale ranges without decoding weights")
    mode.add_argument("--no-data", action="store_true", help="skip tensor contents: no tensor CRC32, codes or scales")
    ap.add_argument("--no-sha", action="store_true", help="skip SHA-256")
    ap.add_argument("--expect-sha256", metavar="HEX", help="fail unless the (single) file has this SHA-256")
    a = ap.parse_args(argv)
    if a.expect_sha256 and (len(a.files) > 1 or not re.fullmatch("[0-9a-fA-F]{64}", a.expect_sha256)):
        ap.error("--expect-sha256 needs 64 hex digits and exactly one file")
    reports, unreadable = [], False
    for path in a.files:
        try:
            reports.append(inspect(path, not a.no_data, not a.no_sha, a.expect_sha256, verify=a.verify))
        except OSError as e:
            unreadable = True
            print(f"error: {e}", file=sys.stderr)
    print(to_json(reports) if a.json else "\n\n".join(to_ascii(r, a.tensors) for r in reports))
    return 2 if unreadable else int(not all(r["ok"] for r in reports))


if __name__ == "__main__":
    sys.exit(main())

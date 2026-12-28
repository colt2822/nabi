"""src/nabi_tok.c against a plain Python BPE. Standard library only.

    /usr/bin/python3 -m unittest tests/test_nabi_tok.py

Most tests use a small tokenizer trained here. RealQwen3 needs Qwen3's tokenizer.json, from
$NABI_TOKENIZER (file or directory) or the Hugging Face cache, and is skipped without it.
"""
import ctypes as C
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QWEN3_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
               r"|\s*[\r\n]+|\s+(?!\S)|\s+")
ADDED = [("<|endoftext|>", True), ("<|im_start|>", True), ("<|im_end|>", True), ("<tool_call>", False),
         ("<think>", False), ("</think>", False)]
CORPUS = ("the quick brown fox doesn't jump over the lazy dog; they'll say it's 2024.\n"
          "def main(args):\n    return [x ** 2 for x in range(100)]\n\n"
          "Le café est très élégant. Größe über alles. Привет, мир! 日本語のテキスト。 한국어 문장 हिन्दी 👩‍👩‍👧\n") * 3
SAMPLES = [
    "", " ", "\n", "a", "Hello, world!", "  two  spaces   three ", "tabs\t\tand\r\n\r\nlines \n \n x", "trailing   ",
    "it's IT'S we'LL they'Re I'\u017f 'x ''s '", "x=1234567890;", "cafe\u0301 café ệ e\u0323\u0302 e\u0302\u0323",
    "\u1112\u1161\u11ab \uac00\u11a8 \ud55c\u11ab", "\u0958 \U0001d15e \u212b \u0344", "日本語、한국어 हिन्दी Привет ²½Ⅷ",
    "👩‍👩‍👧 🇩🇪 \ufe0f", "nul\x00 \x1c\x1d\x85\xa0\u3000\u2028end", "<|im_start|>user\nhi<|im_end|>\n",
    "<think>\n\n</think>\n\nok<|endoftext|>", "<|im_start <think <<think>>", " <think> ", "e<think>\u0301",
]
# Ids from tokenizers 0.23.3 with the tokenizer.json of Qwen3-0.6B.
GOLDEN = [
    ("Hello, world!", [9707, 11, 1879, 0]),
    ("  leading and   inner spaces  \n\n\tend ", [220, 6388, 323, 256, 9179, 12621, 18611, 6246, 220]),
    ("I'LL say it'\u017f DON'T", [40, 6, 4086, 1977, 432, 6, 144815, 44273, 17323]),
    ("caf\xe9 cafe\u0301 \u1112\u1161\u11ab", [924, 58858, 51950, 61298]),
    ("日本語のテキスト 12345", [101059, 102819, 15767, 56833, 61803, 70534, 220, 16, 17, 18, 19, 20]),
    ("\u0915\u093c\u0958 \U0001d15e", [64704, 5502, 120, 64704, 5502, 120, 81250, 227, 245, 128242, 98]),
    ("👩‍👩‍👧 \x1c\x85\x00", [145233, 378, 235, 145233, 378, 235, 145665, 220, 216, 126, 227, 188]),
    ("<|im_start|>user\nhi<|im_end|>\n<think>\n\n</think><|endoftext|>",
     [151644, 872, 198, 6023, 151645, 198, 151667, 271, 151668, 151643]),
    ("<|im_start <think", [27, 91, 318, 4906, 366, 26865]),
    ("def f(x):\n    return x ** 2\r\n", [750, 282, 2075, 982, 262, 470, 856, 3070, 220, 17, 319]),
]
PLAIN, SKIP_SPECIAL = 1, 1
ENOMEM, EINVAL = -1, -2


# ---- the Python reference ---------------------------------------------------------------------------

def byte_alphabet():
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in plain]
    return {b: chr(b) for b in plain} | {b: chr(256 + i) for i, b in enumerate(rest)}


ALPHABET = byte_alphabet()


def char_class(kind):
    out, last = [], -2
    for c in range(sys.maxunicode + 1):
        if unicodedata.category(chr(c))[0] == kind:
            if c == last + 1:
                out[-1][1] = c
            else:
                out.append([c, c])
            last = c
    return "".join(f"\\U{a:08x}-\\U{b:08x}" for a, b in out)


def compile_split():
    space = r"\t-\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"  # White_Space; re's \s has more
    letter, number = char_class("L"), char_class("N")
    p = QWEN3_SPLIT.replace(r"[^\r\n\p{L}\p{N}]", f"[^\\r\\n{letter}{number}]")
    p = p.replace(r"[^\s\p{L}\p{N}]", f"[^{space}{letter}{number}]")
    p = p.replace(r"\p{L}", f"[{letter}]").replace(r"\p{N}", f"[{number}]")
    return re.compile(p.replace(r"\S", f"[^{space}]").replace(r"\s", f"[{space}]"))


SPLIT = compile_split()


def merge(parts, pair):
    out, i = [], 0
    while i < len(parts):
        if tuple(parts[i:i + 2]) == pair:
            out.append(pair[0] + pair[1])
            i += 2
        else:
            out.append(parts[i])
            i += 1
    return out


class PythonBPE:
    def __init__(self, spec):
        self.vocab = spec["model"]["vocab"]
        pairs = (m.split(" ") if isinstance(m, str) else m for m in spec["model"]["merges"])
        self.ranks = {tuple(p): i for i, p in enumerate(pairs)}
        self.added = {a["content"]: a["id"] for a in spec["added_tokens"]}
        self.special = {a["id"] for a in spec["added_tokens"] if a["special"]}
        names = sorted(self.added, key=len, reverse=True)
        self.splitter = re.compile("(" + "|".join(map(re.escape, names)) + ")")
        undo = {c: b for b, c in ALPHABET.items()}
        self.bytes = {i: bytes(undo[c] for c in s) for s, i in self.vocab.items()}
        self.bytes |= {i: s.encode() for s, i in self.added.items()}
        self.cache = {}

    def word(self, word):
        if word not in self.cache:
            parts = [ALPHABET[b] for b in word.encode()]
            while len(parts) > 1:
                pair = min(zip(parts, parts[1:]), key=lambda p: self.ranks.get(p, 1 << 40))
                if pair not in self.ranks:
                    break
                parts = merge(parts, pair)
            self.cache[word] = [self.vocab[p] for p in parts]
        return self.cache[word]

    def encode(self, text, plain=False):
        out = []
        for piece in [text] if plain else self.splitter.split(text):
            if piece in self.added and not plain:
                out.append(self.added[piece])
            else:
                for word in SPLIT.findall(unicodedata.normalize("NFC", piece)):
                    out += self.word(word)
        return out

    def decode(self, ids, skip_special=False):
        return b"".join(self.bytes.get(i, b"") for i in ids if not (skip_special and i in self.special))


def train(n_merges=400):
    """A small tokenizer.json with everything Qwen3's has."""
    noise = "".join(random.Random(4).choices("etaoinsh é日 ", k=6000))  # merges that compete
    words = Counter(SPLIT.findall(CORPUS + noise))
    words = {w: ([ALPHABET[b] for b in w.encode()], n) for w, n in words.items()}
    vocab = {ALPHABET[b]: i for i, b in enumerate(random.Random(0).sample(range(256), 256))}
    merges = []
    while len(merges) < n_merges:
        pairs = Counter()
        for parts, n in words.values():
            for p in zip(parts, parts[1:]):
                pairs[p] += n
        best = max(pairs, key=lambda p: (pairs[p], p))
        merges.append(list(best))
        vocab.setdefault(best[0] + best[1], len(vocab))
        words = {w: (merge(parts, best), n) for w, (parts, n) in words.items()}
    flags = dict(single_word=False, lstrip=False, rstrip=False, normalized=False)
    level = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=False, use_regex=False)
    return {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [dict(id=len(vocab) + 3 + i, content=s, special=sp, **flags) for i, (s, sp) in enumerate(ADDED)],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN3_SPLIT}, "behavior": "Isolated", "invert": False}, level]},
        "post_processor": level, "decoder": level,
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                  "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": merges},
    }


# ---- the C library ----------------------------------------------------------------------------------

class Call(C.Structure):
    _fields_ = [("name", C.c_char_p), ("arguments", C.c_char_p)]


class Message(C.Structure):
    _fields_ = [("role", C.c_char_p), ("content", C.c_char_p), ("reasoning", C.c_char_p),
                ("calls", C.POINTER(Call)), ("n_calls", C.c_size_t)]


class Options(C.Structure):
    _fields_ = [("tools", C.POINTER(C.c_char_p)), ("n_tools", C.c_size_t),
                ("add_generation_prompt", C.c_int), ("no_thinking", C.c_int)]


class CTok:
    def __init__(self, path):
        err = C.create_string_buffer(512)
        self.p = LIB.nabi_tok_load(os.fsencode(path), err, len(err))
        if not self.p:
            raise ValueError(err.value.decode())

    def close(self):
        LIB.nabi_tok_free(self.p)
        self.p = None

    def encode(self, text, flags=0):
        data = text.encode() if isinstance(text, str) else text
        ids = (C.c_uint32 * (3 * len(data) + 1))()
        n = LIB.nabi_tok_encode(self.p, data, len(data), flags, ids, len(ids))
        assert 0 <= n <= 3 * len(data), n
        return ids[:n]

    def decode(self, ids, flags=0):
        arr = (C.c_uint32 * len(ids))(*ids)
        n = LIB.nabi_tok_decode(self.p, arr, len(ids), flags, None, 0)
        out = C.create_string_buffer(n + 1)
        assert LIB.nabi_tok_decode(self.p, arr, len(ids), flags, out, n) == n
        return out.raw[:n]


def chat(messages, tools=(), generate=False, thinking=True):
    b = lambda s: None if s is None else s.encode()
    arr = (Message * max(1, len(messages)))()
    for m, d in zip(arr, messages):
        calls = [Call(b(name), b(args)) for name, args in d.get("calls", ())]
        m.role, m.content, m.reasoning = b(d["role"]), b(d.get("content")), b(d.get("reasoning"))
        m.calls, m.n_calls = (Call * len(calls))(*calls), len(calls)
    options = Options((C.c_char_p * len(tools))(*map(b, tools)), len(tools), generate, not thinking)
    n = LIB.nabi_tok_chat(arr, len(messages), options, None, 0)
    if n < 0:
        return n
    out = C.create_string_buffer(n + 1)
    assert LIB.nabi_tok_chat(arr, len(messages), options, out, n) == n
    return out.raw[:n].decode()


def setUpModule():
    global LIB, SPEC, TMP
    tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(tmp.cleanup)
    TMP = Path(tmp.name)
    so = TMP / "libnabi_tok.so"
    subprocess.run(["gcc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
                    str(ROOT / "src/nabi_tok.c"), f"-I{ROOT / 'include'}", "-o", str(so)], check=True)
    LIB = C.CDLL(str(so))
    ptr, size, i64 = C.c_void_p, C.c_size_t, C.c_int64
    for name, result, args in [
        ("load", ptr, [C.c_char_p, C.c_char_p, size]), ("free", None, [ptr]), ("size", C.c_uint32, [ptr]),
        ("id", i64, [ptr, C.c_char_p, size]), ("bytes", ptr, [ptr, C.c_uint32, C.POINTER(size)]),
        ("encode", i64, [ptr, C.c_char_p, size, C.c_int, ptr, size]),
        ("decode", i64, [ptr, ptr, size, C.c_int, ptr, size]),
        ("chat", i64, [C.POINTER(Message), size, C.POINTER(Options), ptr, size]),
    ]:
        f = getattr(LIB, f"nabi_tok_{name}")
        f.restype, f.argtypes = result, args
    SPEC = train()


def write(spec, name="tokenizer.json", **kw):
    path = TMP / name
    path.write_text(spec if isinstance(spec, str) else json.dumps(spec, **kw), encoding="utf-8")
    return path


def random_text(r, added):
    atoms = [*added, *SAMPLES, "'s", "'LL", "\u017f", " ", "  ", "\n", "\r\n", "\u0301", "\u0327", "<|", "the", "7"]
    ranges = [(0, 0x80), (0, 0x3000), (0x300, 0x370), (0xAC00, 0xD7A4), (0xE000, 0x20000)]
    # Unassigned code points are left out: their class depends on the Unicode version.
    char = lambda: next(c for c in iter(lambda: chr(r.randrange(*r.choice(ranges))), None) if agreed(c))
    return "".join(r.choice(atoms) if r.random() < 0.6 else char() for _ in range(r.randrange(1, 25)))


# The 108 combining marks added after Unicode 9. The NFC of `tokenizers`, and so ours, does not reorder them.
NEWER_MARKS = {c for r in """
    7FD 898-89F 8CA-8D3 9FE C3C D3B-D3C EBA 1715 1ABF-1ACE 1DF6-1DFA A82C 10D24-10D27 10EAB-10EAC
    10EFD-10EFF 10F46-10F50 10F82-10F85 11070 1133B 1145E 11839-1183A 1193D-1193E 11943 119E0 11A34
    11A47 11A99 11D42 11D44-11D45 11D97 11F41-11F42 16FF0-16FF1 1E08F 1E130-1E136 1E2AE 1E2EC-1E2EF
    1E4EC-1E4EF
""".split() for a, _, b in [r.partition("-")] for c in range(int(a, 16), int(b or a, 16) + 1)}


def agreed(c):
    """Characters on which Python's Unicode 15 and the C tables must agree."""
    return unicodedata.category(c) not in ("Cn", "Cs") and ord(c) not in NEWER_MARKS


# ---- tests ------------------------------------------------------------------------------------------

class Parity:
    """Shared by the small and the real tokenizer; needs self.c and self.py."""

    def check(self, text):
        ids = self.py.encode(text)
        self.assertEqual(self.c.encode(text), ids, ascii(text))
        data = self.c.decode(ids)
        self.assertEqual(data, self.py.decode(ids), ascii(text))
        parts = self.py.splitter.split(text)
        self.assertEqual(data.decode(), "".join(unicodedata.normalize("NFC", p) for p in parts), ascii(text))
        self.assertEqual(self.c.decode(ids, SKIP_SPECIAL), self.py.decode(ids, True), ascii(text))
        self.assertEqual(self.c.encode(text, PLAIN), self.py.encode(text, True), ascii(text))

    def test_samples(self):
        for s in SAMPLES + [CORPUS]:
            self.check(s)

    def test_random_text(self):
        r = random.Random(1)
        for _ in range(3000):
            self.check(random_text(r, self.py.added))

    def test_source_files(self):
        for path in [*sorted((ROOT / "src").glob("nabi_*.c")), *sorted(ROOT.glob("*.md"))]:
            self.check(path.read_bytes().decode())

    def test_every_token(self):
        for i in range(LIB.nabi_tok_size(self.c.p) + 3):
            n = C.c_size_t(9)
            p = LIB.nabi_tok_bytes(self.c.p, i, n)
            want = self.py.bytes.get(i)
            self.assertEqual(C.string_at(p, n.value) if p else None, want)
            self.assertEqual(self.c.decode([i]), want or b"")
            if want is not None:
                self.assertEqual(LIB.nabi_tok_id(self.c.p, want, len(want)), i)
        self.assertEqual(LIB.nabi_tok_id(self.c.p, b"no such token", 13), -1)


class SmallTokenizer(Parity, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, cls.py = CTok(write(SPEC)), PythonBPE(SPEC)
        cls.addClassCleanup(cls.c.close)

    def test_every_code_point(self):
        block = []
        for o in range(sys.maxunicode + 1):
            c = chr(o)
            if agreed(c):
                block.append(f"a{c}b {c}1{c}{c}\u0301\u0327 {c}\n'{c}")
            if len(block) == 4096 or o == sys.maxunicode:
                text = "<think>".join(block)
                if self.c.encode(text) != self.py.encode(text):
                    for s in block:
                        self.assertEqual(self.c.encode(s), self.py.encode(s), ascii(s))
                block = []

    def test_invalid_utf8_survives(self):
        r = random.Random(2)
        for data in [b"\xff", b"a\xc3", b"\xe2\x82 x", b"\xed\xa0\x80", b"\xc0\xaf", b"\xf4\x90\x80\x80", b"\xf0\x9f\x91"]:
            self.assertEqual(self.c.decode(self.c.encode(data)), data)
        for _ in range(2000):
            data = bytes(r.choice(b"a \n'<\x80\xbf\xc3\xe2\xf0\xff") for _ in range(r.randrange(30)))
            if all(c < 0x300 for c in map(ord, data.decode("utf-8", "ignore"))):
                self.assertEqual(self.c.decode(self.c.encode(data)), data)

    def test_short_buffers(self):
        text = "the quick <think> fox".encode()
        ids = self.c.encode(text)
        out = (C.c_uint32 * 4)(*[77] * 4)
        self.assertEqual(LIB.nabi_tok_encode(self.c.p, text, len(text), 0, out, 3), len(ids))
        self.assertEqual(out[:], ids[:3] + [77])
        self.assertEqual(LIB.nabi_tok_encode(self.c.p, text, len(text), 0, None, 0), len(ids))
        buf = C.create_string_buffer(b"#" * 8)
        arr = (C.c_uint32 * len(ids))(*ids)
        self.assertEqual(LIB.nabi_tok_decode(self.c.p, arr, len(ids), 0, buf, 5), len(text))
        self.assertEqual(buf.raw[:8], text[:5] + b"###")

    def test_long_runs_are_not_quadratic(self):
        for s in ("a" * 10**6, " " * 10**6, "e" + "\u0301\u0327" * 300_000, "the" * 300_000):
            ids = self.c.encode(s)
            self.assertEqual(self.c.decode(ids).decode(), unicodedata.normalize("NFC", s))

    def test_file_variants(self):
        spec = json.loads(json.dumps(SPEC))
        spec["model"]["merges"] = [" ".join(m) for m in spec["model"]["merges"]]  # the older format
        spec = dict(reversed(spec.items()))
        for path in (write(spec, "old.json", ensure_ascii=False), write(spec, "ascii.json", indent=2)):
            t = CTok(path)
            for s in SAMPLES:
                self.assertEqual(t.encode(s), self.py.encode(s))
            t.close()

    def test_bad_files_are_refused(self):
        def change(path, value):
            spec = json.loads(json.dumps(SPEC))
            at = spec
            for k in path[:-1]:
                at = at[k]
            at[path[-1]] = value
            return spec
        split = ("pre_tokenizer", "pretokenizers", 0)
        for spec, why in [
            (change((*split, "pattern", "Regex"), QWEN3_SPLIT.replace(r"\p{N}|", r"\p{N}{1,3}|")), "pre-tokenizer"),
            (change((*split, "invert"), True), "pre-tokenizer"),
            (change(("pre_tokenizer",), None), "pre-tokenizer"),
            (change(("normalizer",), {"type": "NFKC"}), "normalizer"),
            (change(("model", "type"), "Unigram"), "BPE"),
            (change(("model", "vocab"), {}), "vocabulary"),
            (change(("model", "vocab"), {"a": 0}), "reuses|single byte"),
            (change(("model", "vocab", "the"), 1 << 30), "token id"),
            (change(("model", "merges", 5), ["zq", "zq"]), "merge"),
            (change(("model", "merges", 5), "ab"), "merge"),
            (change(("added_tokens", 0, "lstrip"), True), "lstrip"),
            (change(("added_tokens", 0, "id"), 0), "reuses"),
            ("[]", ""), ("", "JSON"), ("{}x", "JSON"), ("[" * 10**5, "JSON"), ('{"a": "\\ud800"}', "JSON"),
        ]:
            with self.assertRaisesRegex(ValueError, why):
                CTok(write(spec, "bad.json"))
        with self.assertRaisesRegex(ValueError, "cannot read"):
            CTok(TMP / "missing.json")

    def test_truncated_and_damaged_files_do_not_crash(self):
        text, r = json.dumps(SPEC), random.Random(3)
        for _ in range(300):
            i = r.randrange(len(text))
            with self.assertRaises(ValueError):
                CTok(write(text[:i], "bad.json"))
            try:
                CTok(write(text[:i] + r.choice('"{}[],:\\0n x') + text[i + 1:], "bad.json")).close()
            except ValueError:
                pass


class ChatTemplate(unittest.TestCase):
    """The expected texts are what Qwen3's own Jinja template renders."""

    def test_plain(self):
        ms = [dict(role="system", content="Be brief."), dict(role="user", content="Hi")]
        head = "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
        self.assertEqual(chat(ms), head)
        self.assertEqual(chat(ms, generate=True), head + "<|im_start|>assistant\n")
        self.assertEqual(chat(ms, generate=True, thinking=False),
                         head + "<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def test_only_the_last_answer_keeps_its_reasoning(self):
        a = dict(role="assistant", content="<think>\nhm\n</think>\n\nYes")
        b = dict(role="assistant", content="No", reasoning="well")
        u = dict(role="user", content="Q")
        q, end = "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n", "<|im_end|>\n"
        self.assertEqual(chat([u, a, u, b]), f"{q}Yes{end}{q}<think>\nwell\n</think>\n\nNo{end}")
        self.assertEqual(chat([u, b, u, a]), f"{q}No{end}{q}<think>\nhm\n</think>\n\nYes{end}")
        self.assertEqual(chat([u, b, u]), f"{q}No{end}<|im_start|>user\nQ{end}")

    def test_tools(self):
        ms = [dict(role="user", content="Q"), dict(role="assistant", content="", calls=[("f", '{"a": 1}'), ("g", "{}")]),
              dict(role="tool", content="1"), dict(role="tool", content="2")]
        out = chat(ms, tools=['{"name": "f"}'])
        self.assertTrue(out.startswith("<|im_start|>system\n# Tools\n\nYou may call one or more functions"))
        self.assertIn('XML tags:\n<tools>\n{"name": "f"}\n</tools>\n\nFor each function call', out)
        self.assertTrue(out.endswith(
            '</tool_call><|im_end|>\n<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n'
            '<tool_call>\n{"name": "f", "arguments": {"a": 1}}\n</tool_call>\n'
            '<tool_call>\n{"name": "g", "arguments": {}}\n</tool_call><|im_end|>\n<|im_start|>user\n'
            '<tool_response>\n1\n</tool_response>\n<tool_response>\n2\n</tool_response><|im_end|>\n'))

    def test_errors(self):
        self.assertEqual(chat([]), EINVAL)
        self.assertEqual(chat([dict(role="developer", content="x")]), EINVAL)


def find_qwen3():
    given = os.environ.get("NABI_TOKENIZER")
    if given:
        return Path(given) / "tokenizer.json" if Path(given).is_dir() else Path(given)
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    return next(hub.glob("models--Qwen--Qwen3-*/snapshots/*/tokenizer.json"), None)


QWEN3 = find_qwen3()


@unittest.skipUnless(QWEN3, "no Qwen3 tokenizer.json; set NABI_TOKENIZER")
class RealQwen3(Parity, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, cls.py = CTok(QWEN3), PythonBPE(json.loads(QWEN3.read_text(encoding="utf-8")))
        cls.addClassCleanup(cls.c.close)

    def test_golden_ids(self):
        for text, ids in GOLDEN:
            self.assertEqual(self.c.encode(text), ids, ascii(text))
            self.assertEqual(self.py.encode(text), ids, ascii(text))

    def test_qwen3_control_tokens(self):
        for i, s in {151643: "<|endoftext|>", 151644: "<|im_start|>", 151645: "<|im_end|>",
                     151667: "<think>", 151668: "</think>"}.items():
            self.assertEqual(self.c.encode(s), [i])
            self.assertEqual(self.c.decode([i, 151900]), s.encode())  # 151900: only in lm_head


if __name__ == "__main__":
    unittest.main()

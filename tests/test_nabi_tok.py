"""src/nabi_tok.c against a plain Python BPE. Standard library only.

    /usr/bin/python3 -m unittest tests/test_nabi_tok.py

Most tests use small tokenizers trained here. RealQwen3 needs Qwen3's tokenizer.json, from
$NABI_TOKENIZER (file or directory) or the Hugging Face cache, and is skipped without it. So are the tests
with the files of Llama 3 and Mistral 7B v0.3, from $NABI_TOKENIZER_LLAMA3 and $NABI_TOKENIZER_MISTRAL.
"""
import ctypes as C
import functools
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
sys.path.insert(0, str(ROOT / "tools"))
import nabi_run as nr  # noqa: E402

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
# The same for Llama 3 8B and Mistral 7B v0.3, with the first token that these files add.
GOLDEN_LLAMA3 = [
    ("Hello, world! 12345", [128000, 9906, 11, 1917, 0, 220, 4513, 1774]),
    ("  two  spaces\n\tend ", [128000, 220, 1403, 220, 12908, 198, 6379, 220]),
    ("caf\xe9 cafe\u0301 \U0001f9ff", [128000, 936, 59958, 42030, 54939, 11410, 100, 123]),
    ("def f(x):\r\n    return x ** 2", [128000, 755, 282, 2120, 5903, 262, 471, 865, 3146, 220, 17]),
    ("<|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>", [128000, 128006, 882, 128007, 271, 6151, 128009]),
]
GOLDEN_MISTRAL = [
    ("Hello, world! 12345", [1, 23325, 29493, 2294, 29576, 29473, 29508, 29518, 29538, 29549, 29550]),
    ("  two  spaces\n\tend ", [1, 29473, 1757, 29473, 11367, 781, 780, 1184, 29473]),
    ("caf\xe9 cafe\u0301 \U0001f9ff", [1, 29113, 8681, 2280, 29717, 29473, 1011, 930, 938, 962]),
    ("def f(x):\r\n    return x ** 2", [1, 1569, 1053, 29500, 29512, 21126, 781, 3055, 1372, 2086, 1387, 29473, 29518]),
    ("[INST] hi[/INST] yo</s>", [1, 3, 12782, 4, 24702, 2]),
]
PLAIN, SKIP_SPECIAL, BOS = 1, 1, 2
QWEN3_CHAT, LLAMA3_CHAT, MISTRAL_CHAT = 1, 2, 3
BLANK = "\u2581"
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


def first_token(name, i):
    """The post-processor that puts one token in front of a text."""
    return {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": name, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [], "special_tokens": {name: {"id": name, "ids": [i], "tokens": [name]}}}


def added(i, name):
    return dict(id=i, content=name, special=True, single_word=False, lstrip=False, rstrip=False, normalized=False)


def llama3_spec(base=None):
    """The small tokenizer in the manner of Llama 3: up to three digits a word, whole words first, no NFC."""
    spec = json.loads(json.dumps(base or train()))
    vocab, model = spec["model"]["vocab"], spec["model"]
    for a, b in (("1", "2"), ("12", "3"), ("123", "4")):  # the last one can never be used
        model["merges"].append([a, b])
        vocab.setdefault(a + b, len(vocab))
    vocab["zqzq"] = len(vocab)  # no merges lead there
    names = ["<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]
    spec["added_tokens"] = [added(len(vocab) + i, s) for i, s in enumerate(names)]
    spec["normalizer"], model["ignore_merges"] = None, True
    split = spec["pre_tokenizer"]["pretokenizers"][0]
    split["pattern"]["Regex"] = QWEN3_SPLIT.replace(r"|\p{N}|", r"|\p{N}{1,3}|")
    spec["post_processor"] = {"type": "Sequence", "processors": [spec["decoder"], first_token(names[0], len(vocab))]}
    return spec


def mistral_spec(n_merges=200):
    """A sentencepiece vocabulary in the manner of Mistral 7B v0.3."""
    names = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]"]
    words = Counter(re.findall(f"{BLANK}*[^{BLANK}]+", CORPUS.replace(" ", BLANK)))
    words = {w: (list(w), n) for w, n in words.items()}
    vocab = {s: i for i, s in enumerate([*names, *(f"<0x{b:02X}>" for b in range(256))])}
    merges = []
    while len(merges) < n_merges:
        pairs = Counter()
        for parts, n in words.values():
            for p in zip(parts, parts[1:]):
                pairs[p] += n
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], p))
        merges.append(" ".join(best))
        vocab.setdefault(best[0] + best[1], len(vocab))
        words = {w: (merge(parts, best), n) for w, (parts, n) in words.items()}
    for c in sorted(set(CORPUS.replace(" ", BLANK)) - {"\n", "日"}):  # these two become bytes
        vocab.setdefault(c, len(vocab))
    merges = [m for m in merges if all(x in vocab for x in m.split(" "))]
    return {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [added(i, s) for i, s in enumerate(names)],
        "normalizer": None,
        "pre_tokenizer": {"type": "Metaspace", "replacement": BLANK, "prepend_scheme": "first", "split": False},
        "post_processor": first_token("<s>", 1),
        "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": BLANK}, "content": " "},
                                                       {"type": "ByteFallback"}, {"type": "Fuse"},
                                                       {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
        "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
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
        ids = (C.c_uint32 * (3 * len(data) + 2))()
        n = LIB.nabi_tok_encode(self.p, data, len(data), flags, ids, len(ids))
        assert 0 <= n <= len(ids), n
        return ids[:n]

    def decode(self, ids, flags=0):
        arr = (C.c_uint32 * len(ids))(*ids)
        n = LIB.nabi_tok_decode(self.p, arr, len(ids), flags, None, 0)
        out = C.create_string_buffer(n + 1)
        assert LIB.nabi_tok_decode(self.p, arr, len(ids), flags, out, n) == n
        return out.raw[:n]


def chat(messages, tools=(), generate=False, thinking=True, form=None):
    b = lambda s: None if s is None else s.encode()
    arr = (Message * max(1, len(messages)))()
    for m, d in zip(arr, messages):
        calls = [Call(b(name), b(args)) for name, args in d.get("calls", ())]
        m.role, m.content, m.reasoning = b(d["role"]), b(d.get("content")), b(d.get("reasoning"))
        m.calls, m.n_calls = (Call * len(calls))(*calls), len(calls)
    options = Options((C.c_char_p * len(tools))(*map(b, tools)), len(tools), generate, not thinking)
    call = LIB.nabi_tok_chat if form is None else functools.partial(LIB.nabi_tok_chat_as, form)
    n = call(arr, len(messages), options, None, 0)
    if n < 0:
        return n
    out = C.create_string_buffer(n + 1)
    assert call(arr, len(messages), options, out, n) == n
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
        ("chat_as", i64, [C.c_int, C.POINTER(Message), size, C.POINTER(Options), ptr, size]),
        ("chat_format", C.c_int, [ptr]), ("eos", size, [ptr, ptr]),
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
            (change((*split, "pattern", "Regex"), QWEN3_SPLIT.replace(r"|\p{N}|", r"|\p{N}{1,4}|")), "pre-tokenizer"),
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


class OtherModels(unittest.TestCase):
    """Llama 3 and Mistral: the C code, the Python code of tools/nabi_run.py and expectations written by hand."""

    @classmethod
    def setUpClass(cls):
        cls.tok = {}
        legacy, always = mistral_spec(), mistral_spec()
        always["pre_tokenizer"]["prepend_scheme"] = "always"
        legacy["pre_tokenizer"] = None
        legacy["normalizer"] = {"type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": BLANK}, {"type": "Replace", "pattern": {"String": " "}, "content": BLANK}]}
        for name, spec in (("llama3", llama3_spec(SPEC)), ("mistral", mistral_spec()), ("always", always), ("legacy", legacy)):
            path = write(spec, name + ".json")
            cls.tok[name] = CTok(path), nr.Tokenizer(path), spec
            cls.addClassCleanup(cls.tok[name][0].close)

    def names(self, name, text, flags=0):
        c, py, _ = self.tok[name]
        ids = c.encode(text, flags)
        self.assertEqual(py.encode(text, bos=bool(flags & BOS)), ids, ascii(text))
        return [py.names_special.get(i, py.names.get(i)) for i in ids]

    def test_c_and_python_agree(self):
        r = random.Random(6)
        for name, (c, py, _) in self.tok.items():
            texts = [*SAMPLES, CORPUS, BLANK, f"{BLANK}a {BLANK}", "1234567 12", *(random_text(r, py.special) for _ in range(1500))]
            for text in texts:
                if re.search("[\x1c-\x1f]", text):  # Python's \\s has these, that of `tokenizers` does not
                    continue
                ids = c.encode(text)
                self.assertEqual(py.encode(text), ids, (name, ascii(text)))
                self.assertEqual(py.encode(text, bos=True), c.encode(text, BOS), (name, ascii(text)))
                raw = b"".join(map(py.decode_bytes, ids))
                self.assertEqual(c.decode(ids), raw.removeprefix(b" ") if py.spm else raw, (name, ascii(text)))
                if name in ("llama3", "mistral"):
                    lost = name == "mistral" and text.startswith((" ", BLANK))  # its blank is taken for the added one
                    self.assertEqual(c.decode(ids).decode(), (text[lost:]).replace(BLANK, " ") if py.spm else text)

    def test_llama3(self):
        self.assertEqual(self.names("llama3", "1234567"), ["123", "4", "5", "6", "7"])
        self.assertEqual(self.names("llama3", "zqzq"), ["zqzq"])
        self.assertNotIn("zqzq", self.names("llama3", "zqzqz"))
        self.assertEqual(self.names("llama3", "1", BOS), ["<|begin_of_text|>", "1"])
        self.assertEqual(self.names("llama3", "<|begin_of_text|>1", BOS), ["<|begin_of_text|>", "1"])
        self.assertEqual(self.tok["llama3"][0].encode("e\u0301"), self.tok["llama3"][0].encode(b"e\xcc\x81"))

    def test_mistral(self):
        for name, start, after in (("mistral", [BLANK], []), ("always", [BLANK], [BLANK]), ("legacy", [BLANK], [BLANK])):
            self.assertEqual(self.names(name, "4[INST]4"), [*start, "4", "[INST]", *after, "4"])
        self.assertEqual(self.names("mistral", " 4"), [BLANK, "4"])
        self.assertEqual(self.names("legacy", " 4"), [BLANK * 2, "4"])
        self.assertEqual(self.names("mistral", "[INST]\n日", BOS), ["<s>", "[INST]", "<0x0A>", "<0xE6>", "<0x97>", "<0xA5>"])
        c = self.tok["mistral"][0]
        self.assertEqual(c.decode(c.encode(b"[INST]\xff\xe6x")), b"[INST]\xff\xe6x")
        self.assertEqual(LIB.nabi_tok_id(c.p, b"\n", 1), 5 + 10)
        self.assertEqual(LIB.nabi_tok_id(c.p, b" ", 1), self.tok["mistral"][2]["model"]["vocab"][BLANK])
        self.assertEqual(c.decode(c.encode("a" * 10**6)), b"a" * 10**6)

    def test_end_tokens_and_chat_formats(self):
        ids = (C.c_uint32 * 6)()
        for name, ends, form, label in (("llama3", ["<|eot_id|>", "<|end_of_text|>"], LLAMA3_CHAT, "llama3"),
                                        ("mistral", ["</s>"], MISTRAL_CHAT, "mistral")):
            c, py, _ = self.tok[name]
            self.assertEqual([py.names_special[i] for i in ids[:LIB.nabi_tok_eos(c.p, ids)]], ends)
            self.assertEqual([py.names_special[i] for i in py.eos], ends)
            self.assertEqual((LIB.nabi_tok_chat_format(c.p), py.chat_format), (form, label))
        c = CTok(write(SPEC))
        self.assertEqual(ids[:LIB.nabi_tok_eos(c.p, ids)], [c.encode("<|im_end|>")[0], c.encode("<|endoftext|>")[0]])
        self.assertEqual(LIB.nabi_tok_chat_format(c.p), QWEN3_CHAT)
        self.assertEqual(c.encode("the", BOS), c.encode("the"))
        c.close()

    def test_other_files_are_refused(self):
        def change(spec, path, value):
            spec = at = json.loads(json.dumps(spec))
            for k in path[:-1]:
                at = at[k]
            at[path[-1]] = value
            return spec
        llama3, mistral = self.tok["llama3"][2], self.tok["mistral"][2]
        single = ("post_processor", "single")
        ends = [*mistral["post_processor"]["single"], {"SpecialToken": {"id": "</s>", "type_id": 0}}]
        for spec, why in [
            (change(mistral, ("pre_tokenizer", "split"), True), "pre-tokenizer"),
            (change(mistral, ("pre_tokenizer", "prepend_scheme"), "last"), "pre-tokenizer"),
            (change(mistral, ("pre_tokenizer", "replacement"), "_"), "pre-tokenizer"),
            (change(mistral, ("model", "byte_fallback"), False), "byte fallback"),
            (change(mistral, single, ends), "post-processor"),
            (change(mistral, (*single, 0, "SpecialToken", "id"), "<z>"), "unknown token"),
            (change(self.tok["legacy"][2], ("normalizer", "normalizers", 1, "content"), "_"), "normalizer"),
            (change(llama3, ("post_processor", "processors", 1, "type"), "BertProcessing"), "post-processor"),
        ]:
            path = write(spec, "bad.json")
            with self.assertRaisesRegex(ValueError, why):
                CTok(path)
            with self.assertRaises(nr.RunError):
                nr.Tokenizer(path)

    def test_chat(self):
        """The expected texts are what the official Jinja templates render."""
        say = lambda *turns: [dict(role=r, content=c) for r, c in turns]
        talk = say(("system", "Be brief. "), ("user", "a"), ("assistant", " b\n"), ("user", "c "))
        turn = "<|start_header_id|>{}<|end_header_id|>\n\n{}".format
        llama3 = "<|begin_of_text|>" + "<|eot_id|>".join(
            [turn("system", "Be brief."), turn("user", "a"), turn("assistant", "b"), turn("user", "c"), ""])
        self.assertEqual(chat(talk, form=LLAMA3_CHAT), llama3)
        self.assertEqual(chat(talk, form=LLAMA3_CHAT, generate=True), llama3 + turn("assistant", ""))
        self.assertEqual(chat(talk, form=MISTRAL_CHAT, generate=True), "<s>[INST] a[/INST] b</s>[INST] Be brief. \n\nc [/INST]")
        for name, form in (("llama3", LLAMA3_CHAT), ("mistral", MISTRAL_CHAT)):
            self.assertEqual(self.tok[name][1].chat(" Hi\n"), chat(say(("user", " Hi\n")), form=form, generate=True))
        self.assertEqual(chat(talk, form=QWEN3_CHAT), chat(talk))
        for form in (LLAMA3_CHAT, MISTRAL_CHAT):
            self.assertEqual(chat(say(("user", "a")), tools=["{}"], form=form), EINVAL)
            self.assertEqual(chat(say(("tool", "a")), form=form), EINVAL)
            self.assertEqual(chat([], form=form), EINVAL)
        for turns in (("assistant",), ("user", "user"), ("system",), ("user", "system")):
            self.assertEqual(chat(say(*((r, "a") for r in turns)), form=MISTRAL_CHAT), EINVAL)
        self.assertEqual(chat(talk, form=0), EINVAL)

    def test_real_files(self):
        for key, golden in (("NABI_TOKENIZER_LLAMA3", GOLDEN_LLAMA3), ("NABI_TOKENIZER_MISTRAL", GOLDEN_MISTRAL)):
            with self.subTest(key):
                if not os.environ.get(key):
                    self.skipTest(f"set {key}")
                path = Path(os.environ[key])
                path = path / "tokenizer.json" if path.is_dir() else path
                c, py = CTok(path), nr.Tokenizer(path)
                for text, ids in golden:
                    self.assertEqual(c.encode(text, BOS), ids, ascii(text))
                    self.assertEqual(py.encode(text, bos=True), ids, ascii(text))
                c.close()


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

#!/usr/bin/env python3
"""OpenAI- and Ollama-compatible HTTP server for NABI models, with a chat page. Standard library only.

    /usr/bin/python3 tools/nabi_serve.py --nabi model.nabi --tokenizer DIR
    /usr/bin/python3 tools/nabi_serve.py --nabi model.nabi --backend cuda     # the whole model on a GPU
    /usr/bin/python3 tools/nabi_serve.py --mock          # deterministic fake model, no files needed

    POST /v1/chat/completions   GET /v1/models   GET /health
    POST /v1/completions        GET /metrics     (Prometheus text; ?format=json)
    POST /api/chat              GET /api/tags    GET /api/version
    POST /api/generate          POST /api/show   GET / and /ui (the chat page, tools/nabi_webui.py)

One worker thread owns the engine and serves requests in order. Up to --max-queue requests wait;
further ones get 503 with Retry-After. A client that disconnects stops its request at the next
token, also during the prompt. The KV cache is kept between requests: a prompt pays only
for what follows its longest common beginning with the previous conversation, or with a snapshot of an earlier one.
usage.prompt_tokens_details.cached_tokens and the nabi_prefix_cache_* metrics say how much that was.
"cache_prompt": false, as in llama-server, reads the whole prompt again, for measurements.

Output is constrained by tools/nabi_grammar.py for response_format, tools and the llama-server
extension "grammar" (GBNF). Structure is guaranteed unless max_tokens or an explicit stop string cuts the reply off.
Stop strings apply to content only. With thinking on, the constraint starts after </think>; turn
thinking off with "chat_template_kwargs": {"enable_thinking": false} or "reasoning_effort": "none".

Schema keywords that the grammar cannot enforce are an error with "strict": true. Otherwise they
are ignored and named in the X-Nabi-Relaxed-Schema response header.

--backend cuda is described in tools/nabi_run.py. It runs 2.125-bit, 3.125-bit and 3.25-bit files. Tokens are
sampled on the GPU, except under a grammar or a penalty, which need the logits in host RAM.

--batch-scheduler decodes up to --batch-size requests at a time, with tools/nabi_batch_scheduler.py: a
request joins as soon as a slot is free, by deadline (arrival + --ttft-ms, shifted by the request's
"priority" from -10 to 10), and every round gives each request one token. A slot is an engine with a KV
cache of its own, so --kv-budget-mb counts per slot. CPU slots share the mapped weights; CUDA slots each
hold them in VRAM, and --vram-target-gb counts per slot too. The engine calls of a round run one after
another: this shares the machine fairly but does not add up to more tokens per second. A radix tree over
the slots' tokens finds the longest cached prefix of a prompt. CPU slots copy it from each other, CUDA
slots only continue or rewind their own.

--spec uses prompt lookup on the CPU or on CUDA. --draft-model FILE uses a second CUDA engine with the
same token IDs. Both preserve target choices. Requests with a grammar or a penalty skip speculative
verification. Single-slot chat keeps up to four temporary prompt snapshots on CPU (128-wide heads with
FP16, Q8 or Q4 KV) and on CUDA with --pro-kv. Explicit vault paths and KV tiering disable automatic snapshots.
--kv-quant q8 and q4, and --kv-vault-save / --kv-vault-load, work on both backends.

A Qwen4 file (.nabi version 5) runs in build/nabi_qwen4_cuda, one request at a time; see tools/nabi_qwen4.py. --kv pro-q4,
pro-q8 or fp32 is its KV cache, for other models short for --pro-kv --kv-quant q4 or q8. Tokens are
chosen on the card, with up to three drafts per pass that do not change the reply: a seed gives the same one with --drafts off.

The /api/chat and /api/generate endpoints stream Ollama NDJSON unless "stream" is false. A name other
than the loaded model's is a 404; no name means the loaded model. The options temperature, top_p, top_k,
min_p (0 only), seed, stop, num_predict, presence_penalty and frequency_penalty work. Others, such as
num_ctx and repeat_penalty, have no effect and are named in the X-Nabi-Ignored-Options header.
"think" turns thinking on or off, "format" takes "json" or a JSON Schema. keep_alive is ignored: the
model stays loaded. Models cannot be pulled, created or deleted. The digest in /api/tags identifies the
file by name, size and time; it is not a hash of its contents.

The server listens on 127.0.0.1. A non-loopback bind needs --api-key (or NABI_API_KEY). With a key, every
endpoint wants "Authorization: Bearer KEY", all of /v1, /api and /metrics included. Only /health and the
page at / and /ui are open: the page is static, holds no data and asks for the key itself.
Other browser origins need --cors-origin, and without a key the server refuses Host headers that do not
name this machine (DNS rebinding).
"""
import argparse
import contextlib
import codecs
import collections
import copy
import ctypes as C
import gc
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, SimpleQueue

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nabi_batch_scheduler as nb  # noqa: E402
import nabi_format as fmt  # noqa: E402
import nabi_grammar as ng  # noqa: E402
import nabi_qwen4 as q4  # noqa: E402
import nabi_run as nr  # noqa: E402
import nabi_warm  # noqa: E402
import nabi_webui  # noqa: E402

MAX_BODY = 16 << 20
REUSE = 16  # a shorter common beginning is only the chat template
THINKERS = ("qwen3", "qwen4")  # chat formats with reasoning and tools
OLLAMA_VERSION = "0.4.1-nabi"
PAGE = nr.PAGE_TOKENS
THINK, END_THINK, CALL, END_CALL = nr.THINK, nr.END_THINK, "<tool_call>", "</tool_call>"
ENDS = ("<|im_end|>", "<|endoftext|>")
END_OF_TURN = {"qwen3": "<|im_end|>", "qwen4": "<|im_end|>", "llama3": "<|eot_id|>", "mistral": "</s>"}


class ApiError(Exception):
    def __init__(self, status, message, param=None, code=None):
        super().__init__(message)
        self.status, self.param, self.code = status, param, code

    def body(self):
        kind = {401: "authentication_error", 403: "permission_error", 503: "overloaded_error"}.get(
            self.status, "server_error" if self.status >= 500 else "invalid_request_error")
        return {"error": {"message": str(self), "type": kind, "param": self.param, "code": self.code}}


# ---- backends ----------------------------------------------------------------------------------------
#
# tokens[id]: bytes, or None for control tokens. eos, context (positions), kind, model.
# encode(parts): token ids of [(text, trusted)]; only trusted text can produce control tokens.
# begin(ids): prepare for a prompt and return how many of its tokens are cached.
# feed(token, last): decode a token; False if the KV cache is full. sample(params, constraint): next id.
# memory(): bytes by component. kv: counters. pages(): (written, resident).
#
# For --batch-scheduler: sibling(engine): another one with its own KV cache. memory(False): without what
# siblings share. copy_prefix(source, n): hold the first n tokens of source's history; source is self
# unless `copies`.

def common_encode(parts, special, encode_text):
    """Join the parts as a template would, but keep control tokens out of untrusted text."""
    splitter = re.compile("(" + "|".join(map(re.escape, sorted(special, key=len, reverse=True))) + ")")
    out, text = [], ""
    for part, trusted in parts:
        for piece in splitter.split(part) if trusted else [part]:
            if trusted and piece in special:
                out += encode_text(text) + [special[piece]]
                text = ""
            else:
                text += piece
    return out + encode_text(text)


class ChatVault:
    """Private, bounded snapshots for one engine, owned by its decoding thread."""

    CAPACITY = 4

    def __init__(self):
        self.directory = None
        self.entries = collections.OrderedDict()

    def find(self, ids):
        return max((p for p in self.entries if len(p) < len(ids) and tuple(ids[:len(p)]) == p), key=len, default=None)

    def restore(self, engine, ids):
        prefix = self.find(ids)
        if prefix is None:
            return 0
        path = self.entries[prefix]
        try:
            cached = engine.vault_load(path, ids[:-1])
        except (nr.RunError, OSError):
            # A missing or damaged automatic snapshot is a cold miss.
            del self.entries[prefix]
            engine.reset()
            return 0
        self.entries.move_to_end(prefix)
        return cached

    def save(self, engine, history):
        try:
            if self.directory is None:
                self.directory = tempfile.TemporaryDirectory(prefix="nabi-chat-")
            if len(self.entries) == self.CAPACITY:
                self.entries.popitem(last=False)
            # Reuse a free slot even after a failed load or write.
            paths = (Path(self.directory.name) / f"{i}.nabi_kv" for i in range(self.CAPACITY))
            path = next(p for p in paths if p not in self.entries.values())
            engine.vault_save(path)
            self.entries[tuple(history)] = path
        except (nr.RunError, OSError):
            # Temporary storage is optional. Explicit --kv-vault-save still raises.
            return

    def close(self):
        if self.directory is not None:
            self.directory.cleanup()


def common_prefix(a, b):
    """How many tokens two lists start with in common."""
    n = min(len(a), len(b))
    return n if a[:n] == b[:n] else next(i for i in range(n) if a[i] != b[i])


class NabiBackend:
    """tools/nabi_run.py's engine. The tokenizer is nabi_run's, or has .special, .encode_text and
    .decode_bytes."""
    copies = True

    def __init__(self, engine, tokenizer, model, kind="cpu", spec=False, vault_load=None, vault_save=None):
        self.tok, self.model, self.kind = tokenizer, model, kind
        self.spec, self.vault_load, self.vault_save = spec, vault_load, vault_save
        size = engine.info.vocab
        control = {i for s, i in tokenizer.special.items() if s.startswith("<|") and s.endswith("|>")}
        control |= getattr(tokenizer, "control", set())
        self.tokens = [None if i in control else tokenizer.decode_bytes(i) or None for i in range(size)]
        self.eos = tuple(tokenizer.special[s] for s in nr.END_TOKENS if s in tokenizer.special)
        self.chat_format = getattr(tokenizer, "chat_format", "qwen3")
        if not self.eos:
            raise nr.RunError("the tokenizer has no end token")
        self.nothing = (C.c_float * size)(*[-math.inf] * size)
        self.start(engine)

    def start(self, engine):
        """What belongs to one engine."""
        self.engine = engine
        self.measure(engine.memory())
        self.logits = (C.c_float * engine.info.vocab)()
        self.history = []  # tokens in the KV cache; None after an error
        self.kv = {"hits": 0, "evictions": 0, "prefetches": 0}
        self.seen = (0, 0)
        self.stats = engine.stats()
        self.ready, self.ahead, self.held, self.generating = collections.deque(), 0, False, False
        self.draft = {"proposed": 0, "accepted": 0}
        self.save_at = None
        self.pro_kv = bool(engine.options.pro_kv)
        self.rewinds = not (self.vault_load or self.vault_save or getattr(engine, "hot_tokens", 0) or getattr(self, "mount", None)
                            or self.kind == "cpu" and engine.options.kv_hook)
        self.chat_vault = None
        if not (self.vault_load or self.vault_save) and engine.info.head_dim == 128:
            if self.kind == "cpu":
                automatic = not engine.options.kv_hook and engine.options.kv_dtype in (nr.F16, nr.Q8_0, nr.Q4_0)
            else:
                automatic = self.pro_kv and not (self.mount or engine.hot_tokens)
            if automatic:
                self.chat_vault = ChatVault()
        self.rows = (C.c_float * (4 * engine.info.vocab))()

    def sibling(self, engine):
        other = copy.copy(self)
        other.start(engine)
        return other

    def measure(self, m):
        self.context = self.engine.options.max_seq or m.kv_tokens
        self.device, self.host, self.own = m.device, m.host, m.kv + m.scratch

    def encode_text(self, text, first=False):
        """Text in which control tokens mean nothing. first: nothing comes before it."""
        if not text:
            return []
        if hasattr(self.tok, "encode_text"):
            return self.tok.encode_text(text)
        return self.tok.encode_piece(text, first)

    def encode(self, parts):
        first = [True]  # the first piece starts the text, even if it is empty
        ids = common_encode(parts, self.tok.special, lambda text: self.encode_text(text, bool(first and first.pop())))
        return self.tok.with_bos(ids) if hasattr(self.tok, "with_bos") else ids

    def reset_context(self):
        self.drop_spec()
        self.engine.reset()

    def drop_spec(self):
        """Bring a CPU speculative request back to ordinary decoded KV."""
        if self.kind != "cpu":
            return
        self.ready.clear()
        if self.ahead and self.history is not None:
            self.engine.rewind(len(self.history))
        self.ahead = 0
        if self.held and self.history:
            logits = self.engine.step(self.history[-1])
            if logits is None:
                raise nr.RunError("the KV cache is full")
            C.memmove(self.logits, logits, C.sizeof(self.logits))
        self.held = False

    def begin(self, ids, vault_at=None, on_restore=None):
        self.drop_spec()
        self.generating = False
        self.save_at = len(ids) - 1 if self.vault_save else vault_at
        h = self.history
        if h and len(h) < len(ids) and ids[:len(h)] == h:
            if vault_at is not None and vault_at <= len(h):
                self.save_at = None
            return len(h)
        keep = self.reusable(ids)
        if keep:
            self.copy_prefix(self, keep)
            if vault_at is not None and vault_at <= keep:
                self.save_at = None
            return keep
        self.reset_context()
        self.history, self.seen, self.stats = [], (0, 0), self.engine.stats()
        cached = 0
        if self.vault_load or vault_at is not None:
            # A live continuation above (including a batch slot's prefix) does no vault lookup.
            start = time.monotonic()
            try:
                if self.vault_load:
                    cached = self.engine.vault_load(self.vault_load, ids[:-1])
                else:
                    cached = self.chat_vault.restore(self.engine, ids)
            finally:
                if on_restore:
                    on_restore(cached, time.monotonic() - start)
            if vault_at is not None and cached >= vault_at:
                self.save_at = None
        self.history = list(ids[:cached])
        return cached

    def forget(self):
        """The next prompt starts from nothing. --kv-vault-load still applies."""
        if self.history is not None:
            self.history = []

    def reusable(self, ids):
        """Tokens at the start of the live history worth rewinding to: the answer was edited, or came back without its
        reasoning. 0 if that is not possible or a snapshot has more."""
        if not self.rewinds or not self.history:
            return 0
        n = min(common_prefix(self.history, ids), len(ids) - 1)  # the last token is decoded again for its logits
        return n if n >= REUSE and n >= len(self.chat_vault and self.chat_vault.find(ids) or ()) else 0

    def save_prefix(self, history):
        if self.vault_save:
            self.engine.vault_save(self.vault_save)
        else:
            self.chat_vault.save(self.engine, history)
        self.save_at = None

    def copy_prefix(self, source, n):
        source.drop_spec()
        self.drop_spec()
        history, self.history = source.history[:n], None
        self.engine.copy_prefix(source.engine, n)
        self.history, self.stats = history, self.engine.stats()
        self.seen = self.stats.evicted, self.stats.prefetched

    def feed(self, token, last):
        e = self.engine
        history, self.history = self.history, None
        if self.kind == "cpu" and self.spec and self.generating:
            if self.ahead:
                self.ahead -= 1
            else:
                self.held = True
            self.history = history
            history.append(token)
            return True
        if len(history) == self.save_at:
            self.save_prefix(history)
        full = e.check(e.lib.nabi_run_step(e.run, token, self.logits if last else None)) == nr.KV_FULL
        self.history = history
        if full:
            return False
        e.pos += 1
        history.append(token)
        s = self.stats = e.stats()
        self.kv["hits"] += s.resident
        self.kv["evictions"] += s.evicted - self.seen[0]
        self.kv["prefetches"] += s.prefetched - self.seen[1]
        self.seen = s.evicted, s.prefetched
        return True

    def feed_batch(self, tokens, cancelled=None):
        """Prefill CPU batches until cancelled. Return False only for a full KV cache."""
        if not tokens:
            return True
        e = self.engine
        history, self.history = self.history, None
        width = 16 if e.info.version in (nr.VERSION_3BIT, nr.VERSION_MOE) else 4
        i, n = 0, len(tokens)
        while i < n:
            if cancelled is not None and cancelled.is_set():
                break
            if len(history) == self.save_at:
                self.save_prefix(history)
            # End the chunk exactly at the snapshot boundary.
            end = n if self.save_at is None or self.save_at <= len(history) else min(n, i + (self.save_at - len(history)))
            k = min(width, end - i)
            chunk = tokens[i:i + k]
            if not e.step_k(chunk, self.logits if i + k == n else None, last_only=True):
                self.history = history
                return False
            history.extend(chunk)
            i += k
            s = self.stats = e.stats()
            self.kv["hits"] += s.resident
            self.kv["evictions"] += s.evicted - self.seen[0]
            self.kv["prefetches"] += s.prefetched - self.seen[1]
            self.seen = s.evicted, s.prefetched
        self.history = history
        return True

    def sample(self, params, constraint):
        """Mask before top-k/top-p sampling. Greedy can try the best logits first."""
        self.generating = True
        if self.ready:
            return self.ready.popleft()
        unconstrained = constraint is None and not (params["presence_penalty"] or params["frequency_penalty"])
        if self.spec and unconstrained:
            if self.held:
                return self.speculate(params["sampler"])
            return self.pick(params["sampler"])
        if self.held:
            self.drop_spec()
        logits, s = self.logits, params["sampler"]
        for token, n in params["counts"].items():
            logits[token] -= params["presence_penalty"] + n * params["frequency_penalty"]
        if constraint is None:
            return self.pick(s)
        # Free phases have no mask. Check tokens spanning the trigger individually.
        # For greedy decoding, avoid building a mask if a top logit already works.
        mask_at = 0 if s.temperature > 0 else 8
        for tries in range(len(logits)):
            if tries == mask_at and (mask := constraint.mask()) is not None:
                if not mask:
                    break
                self.apply(mask)
            token = self.pick(s)
            if logits[token] == -math.inf:
                break
            if constraint.allows(token):
                return token
            logits[token] = -math.inf
        raise nr.RunError("the grammar allows no token of this vocabulary")

    def pick(self, sampler):
        token = self.engine.lib.nabi_run_sample(self.engine.run, self.logits, C.byref(sampler))
        if token < 0:
            raise nr.RunError("the model produced NaN logits")
        return token

    def apply(self, mask):
        """Set refused logits to -inf, by the shorter of the two lists."""
        logits = self.logits
        if 2 * len(mask) > len(logits):
            for i in mask.refused(len(logits)):
                logits[i] = -math.inf
            return
        allowed = [(i, logits[i]) for i in mask.allowed]
        C.memmove(logits, self.nothing, C.sizeof(logits))
        for i, x in allowed:
            logits[i] = x

    def memory(self, shared=True):
        """Bytes the engine stores."""
        return {"vram": 0, "ram": (self.device + self.host if shared else self.own) + self.stats.host_bytes}

    def pages(self):
        return self.stats.pages, self.stats.resident

    def speculate(self, sampler):
        """Verify prompt-lookup drafts against the held token. Extra matches wait in `ready`."""
        history = self.history
        pending = history[-1]
        vocab, kmax = self.engine.info.vocab, 4
        cfg = nr.NgramConfig(capacity=max(self.context, len(history)) + kmax, min_match=1, max_draft=kmax - 1)
        ng = self.engine.lib.nabi_ngram_new(C.byref(cfg))
        if not ng:
            raise nr.RunError("cannot set up speculative decoding: out of memory or too many tokens")
        try:
            if self.engine.lib.nabi_ngram_append(ng, (nr.i32 * len(history))(*history), len(history)):
                raise nr.RunError("cannot index the prompt for speculative decoding")
            room = kmax - 1
            draft = (nr.i32 * room)()
            g = self.engine.lib.nabi_ngram_draft(ng, draft, room, None)
            tokens = [pending, *[draft[t] for t in range(g)]]
            k = len(tokens)
            while not self.engine.step_k(tokens[:k], self.rows):
                if k == 1:
                    raise nr.RunError("the KV cache is full")
                k -= 1
                g = k - 1
                tokens = tokens[:k]
            self.draft["proposed"] += g
            keep = []
            for t in range(k):
                row = (C.c_float * vocab).from_buffer(self.rows, t * vocab * C.sizeof(C.c_float))
                C.memmove(self.logits, row, C.sizeof(self.logits))
                chosen = self.pick(sampler)
                keep.append(chosen)
                if t + 1 == k or chosen != tokens[t + 1]:
                    break
            self.draft["accepted"] += max(len(keep) - 1, 0)
            if len(keep) < k:
                self.engine.rewind(self.engine.pos - (k - len(keep)))
            self.held, self.ahead = False, len(keep) - 1
            self.ready.extend(keep[1:])
            s = self.stats = self.engine.stats()
            self.kv["hits"] += s.resident
            return keep[0]
        finally:
            self.engine.lib.nabi_ngram_free(ng)

    def close(self):
        self.engine.close()
        if self.chat_vault:
            self.chat_vault.close()


class SampleConfig(C.Structure):  # include/nabi_sample.h
    _fields_ = [("vocab", nr.u32), ("top_k", nr.u32), ("temperature", C.c_float), ("top_p", C.c_float), ("min_p", C.c_float),
                ("penalty_window", nr.u32), ("repeat_penalty", C.c_float), ("frequency_penalty", C.c_float),
                ("presence_penalty", C.c_float), ("mirostat", nr.u32), ("mirostat_tau", C.c_float), ("mirostat_eta", C.c_float),
                ("reject_neg_inf", nr.u32), ("seed", nr.u64)]


def load_sampler():
    inc = nr.ROOT / "include"
    lib = C.CDLL(str(nr.compile_library("libnabi_sample", [nr.ROOT / "src" / "nabi_sample.c"], [f"-I{inc}", "-lm"],
                                        [inc / "nabi_sample.h"])))
    lib.nabi_sample_defaults.restype, lib.nabi_sample_defaults.argtypes = SampleConfig, [nr.u32]
    lib.nabi_sample_bytes.restype, lib.nabi_sample_bytes.argtypes = C.c_size_t, [C.POINTER(SampleConfig)]
    lib.nabi_sample_init.restype = C.c_void_p
    lib.nabi_sample_init.argtypes = [C.c_void_p, C.c_size_t, C.POINTER(SampleConfig)]
    lib.nabi_sample.restype, lib.nabi_sample.argtypes = nr.i32, [C.c_void_p, C.c_void_p]
    return lib


class CudaBackend(NabiBackend):
    """nr.CudaEngine. A fed token waits until it is known what to do with it: up to PREFILL_KMAX prompt
    tokens go to the GPU in one call, and the last one goes with the sampler. Waiting tokens are in the history.

    With spec, one pass can choose several tokens. Those after the first are `ready` for the next calls of
    sample(). `ahead` counts tokens that are decoded already but not fed yet, so not in the history."""
    copies = False

    def __init__(self, engine, tokenizer, model, spec=False, vault_load=None, vault_save=None,
                 mount=None, offsets=None):
        self.mount, self.offsets, self.prefix = mount, offsets, 0
        self.vault_load, self.vault_save = vault_load, vault_save
        self.sampling, self.spec = load_sampler(), spec or bool(engine.draft)
        super().__init__(engine, tokenizer, model, "cuda", self.spec, vault_load, vault_save)
        if mount:
            self.prefix = engine.vault_mount(mount, offsets)
            self.context = engine.mount_room
            if not self.context:
                raise nr.RunError("mounted documents leave no room for a query")
        self.ends = (nr.u32 * len(self.eos))(*self.eos)

    def start(self, engine):
        super().start(engine)
        self.waiting, self.host_sampler = [], (None, None, None)
        self.guess, self.ready, self.ahead = None, collections.deque(), 0
        self.draft = {"proposed": 0, "accepted": 0}

    def measure(self, m):  # nothing changes later, and the metrics must not call into the engine
        self.context, self.vram, self.host = self.engine.context, m.total, m.embed_host
        if self.engine.draft:
            draft = self.engine.draft.memory()
            self.vram += draft.total
            self.host += draft.embed_host

    def reset_context(self):
        self.waiting = []
        if not self.mount:
            return super().reset_context()
        if self.history is not None:
            # Only the suffix changed. Keep the packed prefix in its original frames.
            self.engine.rewind(self.prefix)
        else:
            self.engine.reset()
            restored = self.engine.vault_mount(self.mount, self.offsets)
            if restored != self.prefix or self.engine.mount_room != self.context:
                raise nr.RunError("mounted document length changed, restart server")

    def begin(self, ids, vault_at=None, on_restore=None):
        self.drop_guess()
        return super().begin(ids, vault_at, on_restore)

    def copy_prefix(self, source, n):
        """Only within this engine: the other one's pages could come over through a vault file at best."""
        if source is not self:
            raise nr.RunError("CUDA slots cannot copy a KV prefix from each other")
        self.drop_guess()
        decoded = len(self.history) - len(self.waiting)
        history, self.history = self.history[:n], None
        self.waiting = self.waiting[:max(n - decoded, 0)]
        if n < decoded:
            self.engine.rewind(n)
        self.history = history

    def drop_guess(self):
        """Forget what the last request decoded beyond its end."""
        if self.guess:
            self.guess.close()
        ahead, self.guess, self.ahead = self.ahead, None, 0
        self.ready.clear()
        if ahead and self.history is not None:
            history, self.history = self.history, None
            self.engine.rewind(self.engine.pos - ahead)
            self.history = history

    def run(self, *args):
        """Decode the waiting tokens. The history is lost if that fails."""
        history, self.history = self.history, None
        tokens, self.waiting = self.waiting, []
        if not (self.engine.decode(tokens, *args) if args else self.engine.prefill(tokens)):
            raise nr.RunError("the KV cache is full")  # feed() has checked that it is not
        self.history = history
        if self.engine.hot_tokens:
            s = self.stats = self.engine.stats()
            self.kv["evictions"] += s.evicted - self.seen[0]
            self.kv["prefetches"] += s.prefetched - self.seen[1]
            self.seen = s.evicted, s.prefetched

    def feed(self, token, last):
        if len(self.history) >= self.context:
            return False
        if self.ahead:
            self.ahead -= 1
        else:
            snapshot = len(self.history) == self.save_at
            # The history includes queued tokens. Flush through the snapshot boundary first.
            if len(self.waiting) >= self.engine.prefill_room() or self.waiting and (last or snapshot):
                self.run()
            if snapshot:
                self.save_prefix(self.history)
            self.waiting.append(token)
        self.history.append(token)
        pages = -(-(self.prefix + len(self.history)) // self.engine.PAGE_TOKENS)
        if not self.engine.hot_tokens:
            self.stats = nr.Stats(pages=pages, resident=pages)
        self.kv["hits"] += self.stats.resident
        return True

    def sample(self, params, constraint):
        if self.ready:
            return self.ready.popleft()
        if self.spec and constraint is None and not (params["presence_penalty"] or params["frequency_penalty"]):
            return self.speculate(params["sampler"])
        if constraint is None and not params["counts"]:
            chosen = (nr.u32 * 1)()
            self.run(None, C.byref(params["sampler"]), chosen)
            return chosen[0]
        self.run(self.logits)
        return super().sample(params, constraint)

    def speculate(self, sampler):
        """The only waiting token is the last one of the history."""
        history, self.history = self.history, None
        if not self.guess:
            self.guess = self.engine.speculator(history, self.context + self.engine.KMAX - len(history))
        before = self.guess.stats()
        tokens = self.guess.next(self.engine.KMAX, sampler, self.ends)
        if tokens is None:
            raise nr.RunError("the KV cache is full")  # as in run()
        after = self.guess.stats()
        self.draft["proposed"] += after.drafted - before.drafted
        self.draft["accepted"] += after.accepted - before.accepted
        self.waiting, self.history, self.ahead = [], history, len(tokens) - 1
        self.ready.extend(tokens[1:])
        return tokens[0]

    def close(self):
        if self.guess:
            self.guess.close()
        self.guess = None
        super().close()

    def pick(self, sampler):
        """nabi_run_sample() needs a nabi_run; src/nabi_sample.c keeps the same tokens without one."""
        if self.host_sampler[0] is not sampler:  # a new request
            c = self.sampling.nabi_sample_defaults(len(self.logits))
            c.temperature, c.top_p, c.top_k, c.seed = sampler.temperature, sampler.top_p, sampler.top_k, sampler.seed
            size = self.sampling.nabi_sample_bytes(C.byref(c))
            memory = (nr.u64 * (size // 8 + 1))()
            state = self.sampling.nabi_sample_init(memory, C.sizeof(memory), C.byref(c)) if size else None
            if not state:
                raise nr.RunError("the sampler settings are invalid")
            self.host_sampler = sampler, memory, state
        token = self.sampling.nabi_sample(self.host_sampler[2], self.logits)
        if token == -3:  # NABI_SAMPLE_EMPTY
            raise nr.RunError("the grammar allows no token of this vocabulary")
        if token < 0:
            raise nr.RunError("the model produced NaN logits")
        return token

    def memory(self, shared=True):
        return {"vram": self.vram, "ram": (self.host if shared else 0) + self.stats.host_bytes}


class Qwen4Backend(NabiBackend):
    """build/nabi_qwen4_cuda through nabi_qwen4.Engine, which keeps the conversation and knows what it can reuse.

    The engine chooses the tokens, up to four in a pass with its own drafts. `ready` has those that sample() did not return
    yet, `used` counts the others of the last answer. A grammar or a penalty goes to the engine as an edit of the logits."""
    kind, copies, chat_format, pro_kv, chat_vault, held = "cuda", False, "qwen4", False, None, False
    whole_prompt = True  # feed_batch() takes it
    SLICE = 16384        # prompt tokens between two looks at `cancelled`
    TRIES = 4            # greedy tokens that a grammar may refuse before its mask is made

    def __init__(self, engine, tokenizer, model, spec=True):
        self.engine, self.tok, self.model, self.spec = engine, tokenizer, model, spec
        self.warm_ids = engine.prefix
        self.context = engine.info["max_seq"]
        # Tags of the chat format are text here; what the template alone may write is not.
        hidden = {i for s, i in tokenizer.special.items() if s.startswith("<|")}
        names = {**tokenizer.names, **tokenizer.names_special}
        self.tokens = [None if i in hidden or i not in names else tokenizer.decode_bytes(i) or None for i in range(q4.VOCAB)]
        self.eos = tuple(tokenizer.special[s] for s in ENDS)
        self.kv, self.draft = {"hits": 0, "evictions": 0, "prefetches": 0}, {"proposed": 0, "accepted": 0}
        self.ready, self.used, self.sampler = collections.deque(), 0, None
        self.history, self.waiting, self.cuts = [], None, ()

    def call(self, what, *args):
        try:
            return what(*args)
        except q4.EngineError as e:
            self.history = None
            raise nr.RunError(str(e)) from None

    def begin(self, ids, cuts=()):
        """cuts: positions at which a later prompt may leave this one."""
        if not self.engine.alive():  # one bad request must not end the service
            self.call(self.engine.start)
            self.used = 0
        if self.used:  # the last reply may have ended before the last token of a pass
            self.call(self.engine.keep, self.used)
        self.ready.clear()
        self.waiting, self.used, self.sampler = None, 0, None
        self.cuts = [len(self.warm_ids), *cuts] if self.warm_ids else cuts
        cached = self.call(self.engine.match, ids)
        self.history = list(ids[:cached])
        return cached

    def forget(self):
        if self.engine.alive():
            self.call(self.engine, "forget")
        self.used = 0

    def feed_batch(self, tokens, cancelled=None):
        history = self.history
        if len(history) + len(tokens) > self.context:
            return False
        at, n = 0, len(tokens)
        while at < n and not (cancelled is not None and cancelled.is_set()):
            now = min(self.SLICE, n - at)
            if now > 1 and at + now < n and len(history) + now in self.cuts:
                now -= 1  # the engine marks positions inside a slice only
            ids = history + tokens[at:at + now]
            first = self.call(self.engine.open, ids, [c for c in self.cuts if len(history) < c < len(ids)])["token"]
            at, history = at + now, ids
            self.history = history
            self.ready, self.used = collections.deque([first]), 0
        return True

    def feed(self, token, last):
        if len(self.history) >= self.context:
            return False
        self.waiting = None if self.ready else token
        self.history.append(token)
        return True

    def sample(self, params, constraint):
        """Masks and penalties come before top-k and top-p, as in nabi_sample.c."""
        s, e = params["sampler"], self.engine
        greedy = s.temperature == 0 or s.top_k == 1
        bias = {token: -(params["presence_penalty"] + n * params["frequency_penalty"]) for token, n in params["counts"].items()}
        # A greedy token that the grammar takes is the best of those it takes, so the mask can wait.
        mask = constraint.mask() if constraint is not None and not greedy else None
        if mask is not None and not mask:
            raise nr.RunError("the grammar allows no token of this vocabulary")
        edit = e.write_edit(bias, mask)
        fresh, self.sampler = self.sampler is not s, s
        if fresh:
            self.call(e.sampler, s.temperature, s.top_k, s.top_p, s.seed)
        if self.waiting is not None:
            token, self.waiting = self.waiting, None
            r = self.call(e.step, token, self.used, q4.SPEC["hybrid" if self.spec and edit == "-" else "off"], edit)
            self.ready, self.used = collections.deque(r["tokens"]), 0
            self.draft["proposed"] += r["drafted"]
            self.draft["accepted"] += len(r["tokens"]) - 1
        elif edit != "-" or fresh and not greedy:  # the engine did not know this when it chose
            self.ready = collections.deque([self.call(e.pick, self.used, 0, edit)])
        for tries in range(1, q4.VOCAB):
            token = self.ready.popleft()
            if token < 0:
                raise nr.RunError("the grammar allows no token of this vocabulary" if token == -2 else "the model produced NaN logits")
            if constraint is None or constraint.allows(token):
                self.used += 1
                return token
            if mask is None and tries >= self.TRIES and (mask := constraint.mask()) is not None:
                edit = e.write_edit(None, mask)
            else:
                edit = e.write_edit({token: -math.inf})
            self.ready = collections.deque([self.call(e.pick, self.used, tries, edit)])
        raise nr.RunError("the grammar allows no token of this vocabulary")

    def drop_spec(self):
        pass

    def memory(self, shared=True):
        return {"vram": self.engine.info["allocated_bytes"], "ram": 0}

    def pages(self):
        pages = -(-len(self.history or ()) // PAGE)
        return pages, pages


class MockBackend:
    """Replays a scripted reply through a small byte vocabulary, so that the whole server can be tested
    without a model. script: {last user message: reply}. When a constraint refuses the next scripted
    token, the first allowed one of a fixed order is taken; it prefers tokens that close things."""

    WORDS = ['{"', '": ', '", "', '"}', '": "', "}\n", "\n\n", "the ", " mock", "ing "]
    kind, copies, chat_format = "mock", True, "qwen3"

    def __init__(self, script=None, model="nabi-mock", delay=0.0, context=8192, frames=64):
        self.script, self.model, self.delay, self.context, self.frames = script or {}, model, delay, context, frames
        names = [*ENDS, "<|im_start|>", THINK, END_THINK, CALL, END_CALL]
        self.special = {s: 256 + i for i, s in enumerate(names)}
        self.tokens = [bytes([i]) for i in range(256)]
        self.tokens += [None if s.startswith("<|") else s.encode() for s in names] + [w.encode() for w in self.WORDS]
        self.eos = tuple(self.special[s] for s in ENDS)
        order = [*self.eos[:1], *b'"}]>,:0\n', *range(32, 127), *range(256)]
        self.order = list(dict.fromkeys([*order, *range(len(self.tokens))]))
        self.by_text = {t: i for i, t in enumerate(self.tokens) if t}
        self.start()

    def start(self):
        self.kv = {"hits": 0, "evictions": 0, "prefetches": 0}
        self.history, self.evicted, self.reply = [], 0, []

    def sibling(self, engine=None):
        other = copy.copy(self)
        other.start()
        return other

    def copy_prefix(self, source, n):
        self.history, self.evicted = source.history[:n], 0

    def encode_text(self, text):
        data, out, i = text.encode("utf-8", "replace"), [], 0
        while i < len(data):
            n = next(n for n in range(12, 0, -1) if data[i:i + n] in self.by_text and len(data) - i >= n)
            out.append(self.by_text[data[i:i + n]])
            i += n
        return out

    def encode(self, parts):
        return common_encode(parts, self.special, self.encode_text)

    def answer(self, ids):
        names = {i: s.encode() for s, i in self.special.items()}
        prompt = b"".join(names.get(i) or self.tokens[i] for i in ids).decode(errors="replace")
        user = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prompt, re.S)
        if not user:
            return self.script.get(prompt, " mock completion")
        reply = self.script.get(user[-1])
        if reply is None:
            reply = f"{THINK}\nThis is the mock backend.\n{END_THINK}\n\nMock reply to: {user[-1][:200]}"
        if prompt.endswith(f"{THINK}\n"):
            return reply.removeprefix(f"{THINK}\n") if THINK in reply else f"{END_THINK}\n\n{reply}"
        return reply.split(END_THINK)[-1].lstrip("\n") if prompt.endswith(f"{END_THINK}\n\n") else reply

    def forget(self):
        self.history = []

    def begin(self, ids):
        self.reply = common_encode([(self.answer(ids), True)], self.special, self.encode_text)[::-1]
        if self.history and len(self.history) < len(ids) and ids[:len(self.history)] == self.history:
            return len(self.history)
        keep = min(common_prefix(self.history or [], ids), len(ids) - 1)
        self.history, self.evicted = self.history[:keep] if keep >= REUSE else [], 0
        return len(self.history)

    def feed(self, token, last):
        if len(self.history) >= self.context:
            return False
        if self.delay:
            time.sleep(self.delay)
        self.history.append(token)
        pages, resident = self.pages()
        if resident > self.frames:
            self.evicted += 1
            self.kv["evictions"] += 1
        self.kv["hits"] += self.pages()[1]
        return True

    def sample(self, params, constraint):
        want = self.reply[-1] if self.reply else self.eos[0]
        if constraint is None or constraint.allows(want):
            if self.reply:
                self.reply.pop()
            return want
        for token in self.order:
            if constraint.allows(token):
                return token
        raise nr.RunError("the grammar allows no token of this vocabulary")

    def memory(self, shared=True):
        return {"vram": 0, "ram": 0}

    def pages(self):
        pages = -(-len(self.history) // PAGE)
        return pages, pages - self.evicted

    def close(self):
        pass


class Slots:
    """Siblings that decode different requests, seen by the server as one backend."""

    def __init__(self, backends):
        self.backends, first = backends, backends[0]
        self.tokens, self.eos, self.kind, self.model, self.encode = first.tokens, first.eos, first.kind, first.model, first.encode
        self.context, self.chat_format = min(b.context for b in backends), first.chat_format
        self.pro_kv = getattr(first, "pro_kv", False)

    def total(self, name):
        return dict(sum((collections.Counter(getattr(b, name)) for b in self.backends), collections.Counter()))

    @property
    def kv(self):
        return {"hits": 0, "evictions": 0, "prefetches": 0, **self.total("kv")}

    @property
    def draft(self):
        return {"proposed": 0, "accepted": 0, **(self.total("draft") if hasattr(self.backends[0], "draft") else {})}

    def memory(self):
        parts = [b.memory(shared=not i) for i, b in enumerate(self.backends)]
        return {k: sum(p[k] for p in parts) for k in parts[0]}

    def pages(self):
        return tuple(map(sum, zip(*(b.pages() for b in self.backends))))

    def close(self):
        for b in self.backends:
            b.close()


# ---- chat templates --------------------------------------------------------------------------------

def content_text(content, where):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ApiError(400, "content must be a string or a list of parts", where)
    out = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") not in ("text", "input_text", "refusal"):
            kind = part.get("type") if isinstance(part, dict) else type(part).__name__
            raise ApiError(400, f"content parts of type {kind!r} are not supported; this is a text model", where)
        text = part.get("text", part.get("refusal"))
        if not isinstance(text, str):
            raise ApiError(400, "a text part needs a string", where)
        out.append(text)
    return "\n".join(out)


def dump(x):
    return json.dumps(x, ensure_ascii=False)


def check_messages(messages):
    """Plain dicts: role, content and, for the assistant, reasoning and calls [(name, arguments text)]."""
    if not isinstance(messages, list) or not messages:
        raise ApiError(400, "messages must be a list with at least one message", "messages")
    out = []
    for i, m in enumerate(messages):
        where = f"messages[{i}]"
        if not isinstance(m, dict):
            raise ApiError(400, "a message must be an object", where)
        role = m.get("role")
        if not isinstance(role, str):
            raise ApiError(400, "role must be a string", f"{where}.role")
        role = {"developer": "system", "function": "tool"}.get(role, role)
        if role not in ("system", "user", "assistant", "tool"):
            raise ApiError(400, f"unknown role {role!r}", f"{where}.role")
        new = {"role": role, "content": content_text(m.get("content"), f"{where}.content"), "calls": [], "reasoning": None}
        if role == "tool":
            new["call_id"] = m.get("tool_call_id")
        if role == "assistant":
            reasoning = m.get("reasoning_content", m.get("reasoning"))
            if not isinstance(reasoning, str):
                new["reasoning"], new["content"] = nr.split_think(new["content"])
            else:
                new["reasoning"] = reasoning
                if new["content"].lstrip().startswith(THINK):  # the client sent it twice
                    new["content"] = nr.split_think(new["content"])[1]
            calls, new["call_ids"] = m.get("tool_calls"), []
            if calls is not None and not isinstance(calls, list):
                raise ApiError(400, "tool_calls must be a list", f"{where}.tool_calls")
            for call in calls or []:
                f = call.get("function") if isinstance(call, dict) else None
                if not isinstance(f, dict) or not isinstance(f.get("name"), str):
                    raise ApiError(400, "a tool call needs function.name", f"{where}.tool_calls")
                a = f.get("arguments", "{}")
                new["calls"].append((f["name"], a if isinstance(a, str) else dump(a)))
                new["call_ids"].append(call.get("id"))
        out.append(new)
    return out


def render_simple(messages, tools, chat_format):
    """The templates of Llama 3 and of Mistral 7B v0.3, for text without tools."""
    if chat_format is None:
        raise ApiError(400, "the tokenizer has no known chat format; use /v1/completions", "messages")
    if tools or any(m["role"] == "tool" or m["calls"] for m in messages):
        raise ApiError(400, "tools are only supported with Qwen3's chat format", "tools")
    if chat_format == "llama3":
        out = [("<|begin_of_text|>", True)]
        for m in messages:
            out += [(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n", True), (m["content"].strip(), False), ("<|eot_id|>", True)]
        return out + [("<|start_header_id|>assistant<|end_header_id|>\n\n", True)]
    system = messages[0]["content"] if messages[0]["role"] == "system" else None
    turns = messages[system is not None:]
    if len(turns) % 2 == 0 or any(m["role"] != ("assistant" if i % 2 else "user") for i, m in enumerate(turns)):
        raise ApiError(400, "after an optional system message this model wants user and assistant in turn, user last", "messages")
    out = [("<s>", True)]
    for i, m in enumerate(turns):
        if i % 2:
            out += [(" ", True), (m["content"].strip(), False), ("</s>", True)]
        else:  # the system message goes into the last question
            text = m["content"] if system is None or i < len(turns) - 1 else f"{system}\n\n{m['content']}"
            out += [("[INST] ", True), (text, False), ("[/INST]", True)]
    return out


def render_qwen4(messages, tools, effort):
    for i, m in enumerate(messages):
        for k, (name, arguments) in enumerate(m["calls"]):
            try:
                if not isinstance(json.loads(arguments.strip() or "{}"), dict):
                    raise ValueError
            except ValueError:
                raise ApiError(400, f"the arguments of {name!r} must be a JSON object", f"messages[{i}].tool_calls[{k}]") from None
            m["calls"][k] = name, arguments.strip() or "{}"
    return q4.render(messages, tools, effort)


def render_chat(messages, tools, thinking, chat_format="qwen3"):
    """The chat template as [(text, trusted)]. thinking is Qwen3's: None leaves it to the model, True opens
    <think>, False writes an empty one. Qwen4 has an effort instead, see render_qwen4()."""
    if chat_format != "qwen3":
        return render_simple(messages, tools, chat_format)
    out = []
    say = lambda text, trusted=True: out.append((text, trusted))
    if tools:
        say("<|im_start|>system\n")
        if messages[0]["role"] == "system":
            say(messages[0]["content"] + "\n\n", False)
        say("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
        for tool in tools:
            say("\n" + dump(tool), False)
        say("\n</tools>\n\nFor each function call, return a json object with function name and arguments within ")
        say(f"{CALL}{END_CALL} XML tags:\n{CALL}\n")
        say('{"name": <function-name>, "arguments": <args-json-object>}')
        say(f"\n{END_CALL}<|im_end|>\n")
    elif messages[0]["role"] == "system":
        say("<|im_start|>system\n")
        say(messages[0]["content"], False)
        say("<|im_end|>\n")
    last_query = max((i for i, m in enumerate(messages) if m["role"] == "user"
                      and not (m["content"].startswith("<tool_response>") and m["content"].endswith("</tool_response>"))),
                     default=len(messages) - 1)
    for i, m in enumerate(messages):
        role, content = m["role"], m["content"]
        if role == "user" or role == "system" and i:
            say(f"<|im_start|>{role}\n")
            say(content, False)
            say("<|im_end|>\n")
        elif role == "assistant":
            say("<|im_start|>assistant\n")
            reasoning = m["reasoning"] or ""
            if i > last_query and (i == len(messages) - 1 or reasoning):
                say(f"{THINK}\n")
                say(reasoning.strip("\n"), False)
                say(f"\n{END_THINK}\n\n")
                content = content.lstrip("\n")
            say(content, False)
            for k, (name, arguments) in enumerate(m["calls"]):
                say(("\n" if k or content else "") + f'{CALL}\n{{"name": "')
                say(name, False)
                say('", "arguments": ')
                say(arguments, False)
                say(f"}}\n{END_CALL}")
            say("<|im_end|>\n")
        elif role == "tool":
            if not i or messages[i - 1]["role"] != "tool":
                say("<|im_start|>user")
            say("\n<tool_response>\n")
            say(content, False)
            say("\n</tool_response>")
            if i == len(messages) - 1 or messages[i + 1]["role"] != "tool":
                say("<|im_end|>\n")
    say("<|im_start|>assistant\n")
    if thinking is not None:
        say(f"{THINK}\n" if thinking else f"{THINK}\n\n{END_THINK}\n\n")
    return out


# ---- output text -> reasoning, content, tool calls ----------------------------------------------------------

def held(text, tags):
    """Length of the longest end of the text that could be the beginning of a tag."""
    longest = 0
    for tag in tags:
        for n in range(min(len(tag) - 1, len(text)), longest, -1):
            if text.endswith(tag[:n]):
                longest = n
                break
    return longest


class Splitter:
    """Feeds on pieces of text and returns events: ("reasoning", text), ("content", text) and
    ("tool", name, arguments). No piece of a tag or stop string ever leaks out."""

    def __init__(self, mode="start", tools=False, stop=(), json_reply=False, drop_blank=False, parse=None):
        """parse: reads a call after <tool_call>, as nabi_qwen4.CallParser; None: Qwen3's JSON."""
        self.parse = parse or self.parse_json
        self.json_reply, self.drop_blank = json_reply, drop_blank  # drop_blank: a space at the very start
        self.mode, self.tools, self.stop = mode, tools, tuple(stop)
        self.buf, self.stopped = "", False

    def feed(self, text, final=False):
        if self.stopped:
            return []
        if self.drop_blank and text:
            text, self.drop_blank = text.removeprefix(" "), False
        self.buf += text
        out = []
        while not self.stopped and getattr(self, "in_" + self.mode)(out, final):
            pass
        return out

    def in_start(self, out, final):
        text = self.buf.lstrip()
        if text.startswith(THINK):
            self.mode, self.buf = "think", text[len(THINK):]
        elif not final and THINK.startswith(text):
            return False
        else:
            self.mode = "content"
        return True

    def in_think(self, out, final):
        """Line breaks around the reasoning are not part of it."""
        if self.buf[:1] == "\n":
            self.buf = self.buf.lstrip("\n")
        return self.reasoning(out, final)

    in_thinking = lambda self, out, final: self.reasoning(out, final)

    def reasoning(self, out, final):
        text, tag, rest = self.buf.partition(END_THINK)
        if tag:
            if text.rstrip("\n"):
                out.append(("reasoning", text.rstrip("\n")))
            self.mode, self.buf = "gap", rest
            return True
        keep = 0 if final else held(text, [END_THINK])
        ready = text[:len(text) - keep].rstrip("\n")
        if ready:
            out.append(("reasoning", ready))
            self.mode, self.buf = "thinking", self.buf[len(ready):]
        return False

    def in_gap(self, out, final):
        """Line breaks after </think> and </tool_call>."""
        self.buf = self.buf.lstrip("\n")
        if self.buf:
            self.mode = "content"
        return bool(self.buf)

    def in_content(self, out, final):
        # A constrained answer starts with JSON or a tool call. Once JSON starts,
        # a literal <tool_call> in a string must stay ordinary streamed content.
        if self.tools and self.json_reply and self.buf and not self.buf.startswith("<"):
            self.tools = False
        tags = ((CALL,) if self.tools else ()) + self.stop
        if not tags:
            if self.buf:
                out.append(("content", self.buf))
                self.buf = ""
            return False
        # Match as if fed one character at a time, even for a multi-byte BPE token.
        # First completed marker wins. At the same end position hide the longest.
        found = [(pos + len(t), pos, t) for t in tags if (pos := self.buf.find(t)) >= 0]
        if found:
            _, at, tag = min(found)
            text = self.buf[:at]
            if tag == CALL and tag not in self.stop:
                self.mode, self.buf = "call", self.buf[at + len(tag):]
                text = text.rstrip("\n")
            else:
                self.stopped, self.buf = True, ""
            if text:
                out.append(("content", text))
            return not self.stopped
        ready = self.buf
        if not final:
            ready = ready[:len(ready) - held(ready, tags)]
            if self.tools:
                ready = ready.rstrip("\n")
        if ready:
            out.append(("content", ready))
            self.buf = self.buf[len(ready):]
        return False

    def in_call(self, out, final):
        if END_CALL in self.buf and (call := self.parse(self.buf)):  # may also occur inside an argument
            out.append(("tool", *call[:2]))
            self.mode, self.buf = "gap", self.buf[call[2]:]
            return True
        if final:  # cut off by max_tokens
            out.append(("content", CALL + self.buf))
            self.buf = ""
        return False

    @staticmethod
    def parse_json(text):
        at = len(text) - len(text.lstrip())
        try:
            call, end = json.JSONDecoder().raw_decode(text, at)
            end += len(text[end:]) - len(text[end:].lstrip())
            if text.startswith(END_CALL, end) and isinstance(call["name"], str):
                return call["name"], dump(call.get("arguments", {})), end + len(END_CALL)
        except (ValueError, KeyError, TypeError):
            pass
        return None


# ---- requests -----------------------------------------------------------------------------------------------

class Job:
    def __init__(self, ids, max_new, params, constraint, splitter):
        self.ids, self.max_new, self.params, self.constraint, self.splitter = ids, max_new, params, constraint, splitter
        self.events, self.cancelled, self.arrived = SimpleQueue(), threading.Event(), time.monotonic()
        self.fresh = False  # do not reuse the KV cache
        self.vault_at, self.cuts = None, None  # where begin() should keep a snapshot
        self.cached = self.generated = 0
        self.begun = self.prefilled = self.latest = None  # times: prompt started, prompt decoded, newest token
        self.priority, self.reason, self.error = 0, None, None  # for --batch-scheduler

    def usage(self):
        return {"prompt_tokens": len(self.ids), "completion_tokens": self.generated,
                "total_tokens": len(self.ids) + self.generated, "prompt_tokens_details": {"cached_tokens": self.cached}}


def number(body, key, default, lo, hi, integer=False):
    x = body.get(key)
    if x is None:
        return default
    if isinstance(x, float) and integer and x.is_integer():
        x = int(x)
    if isinstance(x, bool) or not isinstance(x, int if integer else (int, float)) or not lo <= x <= hi:
        raise ApiError(400, f"{key} must be {'an integer' if integer else 'a number'} from {lo} to {hi}", key)
    return x


class Requests:
    """Turns request bodies into jobs."""

    def __init__(self, backend, defaults):
        self.backend, self.defaults = backend, defaults
        self.vocab = ng.Vocab(backend.tokens, backend.eos)
        self.grammars, self.lock = collections.OrderedDict(), threading.Lock()

    def grammar(self, text):
        with self.lock:
            g = self.grammars.pop(text, None) or ng.Grammar(text)
            self.grammars[text] = g
            while len(self.grammars) > 32:
                self.grammars.popitem(last=False)
            return g

    def job(self, body, ids, constraint, splitter, *, default_limit=None):
        for key in ("logprobs", "top_logprobs", "logit_bias", "echo", "suffix"):
            if body.get(key):
                raise ApiError(400, f"{key} is not supported", key)
        for key in ("n", "best_of"):
            value = body.get(key)
            if isinstance(value, bool) or value not in (None, 1):
                raise ApiError(400, f"{key} must be 1", key)
        # All chat, completion and Ollama requests see the same immutable prefix.
        # Charge its tokens to the context even when reusing the native state.
        if prefix := getattr(self.backend, "warm_ids", None):
            ids = prefix + ids
        room = self.backend.context - len(ids) + 1  # the last new token is not decoded
        if room < 1:
            raise ApiError(400, f"the prompt has {len(ids)} tokens; the context holds {self.backend.context}",
                           "messages" if "messages" in body else "prompt", "context_length_exceeded")
        key = "max_completion_tokens" if body.get("max_completion_tokens") is not None else "max_tokens"
        if default_limit is None:
            default_limit = self.defaults["max_tokens"] or room
        limit = number(body, key, default_limit, 1, 1 << 31, True)
        seed = number(body, "seed", None, -(1 << 63), (1 << 64) - 1, True)
        d = self.defaults
        if number(body, "min_p", d["min_p"], 0, 1):
            raise ApiError(400, "min_p must be 0; the engines do not have it", "min_p")
        sampler = nr.Sampler(number(body, "temperature", d["temperature"], 0, 2), number(body, "top_p", d["top_p"], 0, 1),
                             number(body, "top_k", d["top_k"], 0, 1 << 31, True),
                             secrets.randbits(63) if seed is None else seed % (1 << 64))
        params = {"sampler": sampler, "counts": {},
                  "presence_penalty": number(body, "presence_penalty", 0, -2, 2),
                  "frequency_penalty": number(body, "frequency_penalty", 0, -2, 2)}
        cache = body.get("cache_prompt")
        if cache is not None and not isinstance(cache, bool):
            raise ApiError(400, "cache_prompt must be a boolean", "cache_prompt")
        job = Job(ids, min(limit, room), params, constraint, splitter)
        job.fresh = cache is False
        return job

    @staticmethod
    def stops(body):
        stop = body.get("stop")
        if stop is None:
            return []
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or len(stop) > 16 or not all(isinstance(s, str) and s for s in stop):
            raise ApiError(400, "stop must be a string or a list of up to 16 non-empty strings", "stop")
        return stop

    def completion(self, body):
        prompt = body.get("prompt")
        if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
            prompt = prompt[0]
        if isinstance(prompt, str):
            ids = self.backend.encode([(prompt, True)])
        elif isinstance(prompt, list) and prompt and all(type(i) is int and 0 <= i < len(self.backend.tokens) for i in prompt):
            ids = prompt
        else:
            raise ApiError(400, "prompt must be one string or one list of token ids", "prompt")
        if not ids:
            raise ApiError(400, "the prompt is empty", "prompt")
        format_, relaxed = self.format(body)
        constraint = ng.Constraint(self.vocab, [("grammar", self.grammar(format_), None)]) if format_ else None
        return self.job(body, ids, constraint, Splitter("content", stop=self.stops(body)), default_limit=16), relaxed

    def format(self, body):
        """(GBNF or None, dropped keywords)"""
        f, grammar = body.get("response_format"), body.get("grammar")
        if grammar is not None:
            if f is not None or not isinstance(grammar, str) or not grammar.strip():
                raise ApiError(400, "grammar must be GBNF text, without response_format", "grammar")
            return grammar, []
        if f is None:
            return None, []
        kind = f.get("type") if isinstance(f, dict) else None
        if kind == "text":
            return None, []
        if kind == "json_object":
            return ng.schema_to_gbnf(f.get("schema", ng.JSON_OBJECT), False)
        if kind != "json_schema":
            raise ApiError(400, "response_format.type must be text, json_object or json_schema", "response_format")
        spec = f.get("json_schema")
        if not isinstance(spec, dict) or "schema" not in spec:
            raise ApiError(400, "response_format.json_schema.schema is missing", "response_format")
        if not isinstance(spec.get("strict", False), bool):
            raise ApiError(400, "json_schema.strict must be a boolean", "response_format")
        return ng.schema_to_gbnf(spec["schema"], spec.get("strict", False))

    def tools(self, body):
        """(tools for the prompt, tools that may be called, must one be called)"""
        tools, choice = body.get("tools"), body.get("tool_choice")
        if tools is None:
            tools = []
        if not isinstance(tools, list):
            raise ApiError(400, "tools must be a list", "tools")
        for t in tools:
            f = t.get("function") if isinstance(t, dict) and t.get("type", "function") == "function" else None
            if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not re.fullmatch(r"[\w.-]{1,128}", f["name"]):
                raise ApiError(400, "a tool needs type 'function' and a function.name of letters, digits, _ . -", "tools")
            if f.get("parameters") is not None and not isinstance(f["parameters"], dict):
                raise ApiError(400, "function.parameters must be a JSON Schema object", "tools")
        names = [t["function"]["name"] for t in tools]
        if len(set(names)) < len(names):
            raise ApiError(400, "two tools have the same name", "tools")
        if choice in (None, "auto"):
            return tools, tools, False
        if choice == "none":
            return [], [], False
        if choice == "required":
            chosen = tools
        else:
            function = choice.get("function") if isinstance(choice, dict) else None
            name = function.get("name") if isinstance(function, dict) else None
            chosen = [t for t in tools if t["function"]["name"] == name]
        if not chosen:
            raise ApiError(400, "tool_choice must be none, auto, required or name one of the tools", "tool_choice")
        return tools, chosen, True

    def chat(self, body):
        messages = check_messages(body.get("messages"))
        shown, callable_, must = self.tools(body)
        parallel = body.get("parallel_tool_calls") is not False
        text, relaxed = (None, []) if must else self.format(body)
        kwargs = body.get("chat_template_kwargs") or {}
        if not isinstance(kwargs, dict):
            raise ApiError(400, "chat_template_kwargs must be an object", "chat_template_kwargs")
        wish = kwargs.get("enable_thinking", body.get("enable_thinking"))
        thinking = bool(wish) if wish is not None else body.get("reasoning_effort") not in ("none", "off") and self.defaults["thinking"]
        chat_format = self.backend.chat_format
        thinking = thinking and chat_format in THINKERS
        new = chat_format == "qwen4"
        to_gbnf = q4.tools_to_gbnf if new else ng.tools_to_gbnf

        phases = []
        if callable_ and (must or text):
            calls, more = to_gbnf(callable_, parallel)
            relaxed = relaxed + more
            if text:  # an answer in the wanted format or tool calls
                text = "root ::= c-root | f-root\n" + ng.prefix_rules(calls, "c-") + ng.prefix_rules(text, "f-")
            else:
                text = calls
        if text:
            phases = [("grammar", self.grammar(text), None)]
        elif callable_:
            calls, more = to_gbnf(callable_, opened=True)
            relaxed = relaxed + more
            phases = [("free", CALL.encode(), 1, True), ("grammar", self.grammar(calls), 0 if parallel else None)]
        if phases and thinking:
            moved = [(*p[:2], None if p[2] is None else p[2] + 1, *p[3:]) for p in phases]
            phases = [("free", END_THINK.encode(), 1, not text), *moved]
        constraint = ng.Constraint(self.vocab, phases) if phases else None

        # Without a constraint the model opens <think> itself, as the official template has it.
        opened = thinking and (new or bool(phases))  # Qwen4's template always opens it
        if new:
            text_ = render_qwen4(messages, shown, self.effort(body, thinking))
        else:
            text_ = render_chat(messages, shown, None if thinking and not opened else opened, chat_format)
        ids = self.backend.encode(text_)
        json_reply = bool(text and not must and not body.get("grammar"))
        splitter = Splitter("think" if opened else "start", bool(callable_), self.stops(body), json_reply,
                            drop_blank=chat_format == "mistral", parse=q4.CallParser(callable_) if new else None)
        job = self.job(body, ids, constraint, splitter)
        if new:
            # Where later prompts may differ: after the system messages, and after the last complete message.
            end = self.backend.tok.special[END_OF_TURN[chat_format]]
            offset = len(job.ids) - len(ids)
            ends = [offset + i + 1 for i, t in enumerate(ids) if t == end]
            system = next((i for i, m in enumerate(messages) if m["role"] != "system"), len(messages))
            job.cuts = sorted({ends[min(system, len(ends) - 1)], ends[-1]})
        if getattr(self.backend, "chat_vault", None) and not job.fresh:
            # Prior assistant turns omit the thinking preamble. Snapshot through
            # the last complete message, leaving at least one token for logits.
            end = self.backend.tok.special.get(END_OF_TURN[chat_format])
            job.vault_at = next((i + 1 for i in range(len(ids) - 2, -1, -1) if ids[i] == end),
                                len(ids) - 1 or None)
        return job, relaxed

    @staticmethod
    def effort(body, thinking):
        """Qwen4's reasoning effort. OpenAI's other names get the nearest one."""
        wish = body.get("reasoning_effort")
        if wish is not None and wish not in q4.EFFORTS:
            raise ApiError(400, f"reasoning_effort must be one of {', '.join(q4.EFFORTS)}", "reasoning_effort")
        effort = q4.EFFORTS.get(wish, "high")
        return "off" if not thinking else "high" if effort == "off" else effort

    # Ollama's bodies, translated into those above

    OLLAMA_OPTIONS = ("temperature", "top_p", "top_k", "min_p", "seed", "stop", "presence_penalty", "frequency_penalty")

    def ollama(self, body):
        """What /api/chat and /api/generate have in common."""
        options = body.get("options")
        if options is None:
            options = {}
        if not isinstance(options, dict):
            raise ApiError(400, "options must be an object", "options")
        for key in ("logprobs", "top_logprobs"):
            if body.get(key):
                raise ApiError(400, f"{key} is not supported", key)
        out = {k: options[k] for k in self.OLLAMA_OPTIONS if options.get(k) is not None}
        limit = number(options, "num_predict", 0, -2, 1 << 31, True)
        if limit > 0:  # otherwise as much as fits, or --max-tokens
            out["max_tokens"] = limit
        think = body.get("think")
        if think is not None:
            if not isinstance(think, bool) and think not in ("low", "medium", "high", "max"):
                raise ApiError(400, "think must be a boolean or one of low, medium, high, max", "think")
            if think and self.backend.chat_format not in THINKERS:
                raise ApiError(400, f"{self.backend.model!r} does not support thinking", "think")
            out["enable_thinking"] = bool(think)
            if isinstance(think, str) and self.backend.chat_format == "qwen4":
                out["reasoning_effort"] = think
        wanted = body.get("format")
        if wanted == "json":
            out["response_format"] = {"type": "json_object"}
        elif isinstance(wanted, dict):
            out["response_format"] = {"type": "json_schema", "json_schema": {"schema": wanted}}
        elif wanted not in (None, ""):
            raise ApiError(400, 'format must be "json" or a JSON Schema object', "format")
        return out

    def ollama_chat(self, body):
        out = self.ollama(body)
        messages = body.get("messages")
        if messages is not None and not isinstance(messages, list):
            raise ApiError(400, "messages must be a list", "messages")
        if not messages:
            return None, []  # a load request
        for i, m in enumerate(messages):
            if isinstance(m, dict) and m.get("images"):
                raise ApiError(400, "images are not supported; this is a text model", f"messages[{i}].images")
            if isinstance(m, dict) and m.get("thinking") is not None and not isinstance(m["thinking"], str):
                raise ApiError(400, "thinking must be a string", f"messages[{i}].thinking")
        messages = [{**m, "reasoning_content": m["thinking"]} if isinstance(m, dict) and m.get("thinking") else m for m in messages]
        return self.chat({**out, "messages": messages, "tools": body.get("tools")})

    def ollama_generate(self, body):
        for key in ("images", "context", "suffix", "template"):
            if body.get(key):
                raise ApiError(400, f"{key} is not supported", key)
        prompt, system, raw = body.get("prompt"), body.get("system"), body.get("raw")
        if prompt is not None and not isinstance(prompt, str):
            raise ApiError(400, "prompt must be a string", "prompt")
        if system is not None and not isinstance(system, str):
            raise ApiError(400, "system must be a string", "system")
        if raw is not None and not isinstance(raw, bool):
            raise ApiError(400, "raw must be a boolean", "raw")
        out = self.ollama(body)
        if not prompt:
            return None, []  # a load request
        if raw:
            if system:
                raise ApiError(400, "system has no effect with raw; put it into the prompt", "system")
            return self.completion({"max_tokens": self.defaults["max_tokens"] or 1 << 31, **out, "prompt": prompt})
        messages = [{"role": "system", "content": system}] if system else []
        return self.chat({**out, "messages": [*messages, {"role": "user", "content": prompt}]})


# ---- metrics --------------------------------------------------------------------------------------------------

def quantile(values, q):
    """Nearest rank; None without values."""
    v = sorted(values)
    return v[max(0, math.ceil(q * len(v)) - 1)] if v else None


class GpuProbe:
    """What nvidia-smi says about the GPUs this process uses. It runs in the background, at most once a
    second and only while somebody asks, so that /metrics never waits for it."""

    FIELDS = ("uuid", "name", "utilization.gpu", "memory.used", "memory.total", "power.draw", "temperature.gpu")
    NAMES = ("utilization_percent", "memory_used_mib", "memory_total_mib", "power_watts", "temperature_c")

    def __init__(self, pid=os.getpid):
        self.pid = pid  # of the process that has the GPU
        self.program, self.lock = shutil.which("nvidia-smi"), threading.Lock()
        self.latest, self.asked, self.busy = [], -math.inf, False

    def query(self, *args):
        # nvidia-smi ignores CUDA_VISIBLE_DEVICES. Restrict both queries when the launcher
        # selected a physical index in PCI order.
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and visible.isdecimal():
            args = (*args, "--id=" + visible)
        p = subprocess.run([self.program, *args, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=5, check=True, stdin=subprocess.DEVNULL)
        return [[x.strip() for x in line.split(",")] for line in p.stdout.splitlines() if line.strip()]

    def read(self):
        gpus = [row for row in self.query("--query-gpu=" + ",".join(self.FIELDS)) if len(row) == len(self.FIELDS)]
        mine = {row[1] for row in self.query("--query-compute-apps=pid,gpu_uuid") if row[0] == str(self.pid())}
        if not mine and len(gpus) > 1:
            return []  # as in a container, which hides the process ids: do not guess which one it is

        def value(text):
            try:
                reading = float(text)
                return reading if math.isfinite(reading) else None
            except ValueError:  # [N/A]
                return None
        return [{"name": row[1], **dict(zip(self.NAMES, map(value, row[2:])))} for row in gpus if not mine or row[0] in mine]

    def refresh(self):
        try:
            latest = self.read()
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            latest = []
        with self.lock:
            self.latest, self.busy = latest, False

    def get(self):
        """The latest reading, empty at first."""
        if not self.program:
            return []
        with self.lock:
            now = time.monotonic()
            if not self.busy and now - self.asked >= 1:
                self.asked, self.busy = now, True
                threading.Thread(target=self.refresh, name="nabi-gpu-probe", daemon=True).start()
            return self.latest


def kv_tokens(backend, pages):
    """Positions of the KV cache in use, in whole pages, and how many there are, over all slots."""
    slots = getattr(backend, "backends", [backend])
    page = getattr(getattr(slots[0], "engine", None), "PAGE_TOKENS", PAGE)
    capacity = sum(b.context for b in slots)
    return {"used": min(pages * page, capacity), "capacity": capacity}


class Timings:
    """Rolling quantiles and lifetime totals, protected by the enclosing Metrics lock."""

    def __init__(self):
        self.recent = collections.deque(maxlen=1024)
        self.count, self.total = 0, 0.0

    def add(self, seconds):
        self.recent.append(seconds)
        self.count += 1
        self.total += seconds

    def snapshot(self):
        return {"p50": quantile(self.recent, 0.5), "p95": quantile(self.recent, 0.95),
                "last": self.recent[-1] if self.recent else None, "count": self.count, "sum": self.total}


class Metrics:
    def __init__(self):
        self.lock, self.started = threading.Lock(), time.time()
        self.requests = collections.Counter()  # by outcome
        self.prompt = self.cached = self.generated = 0
        self.ttft, self.restores = Timings(), Timings()
        self.vault_lookups = 0
        self.prefixes = collections.Counter()  # lookups, hits, tokens, prompt
        self.stamps = collections.deque(maxlen=64)  # new tokens of the current or latest request

    def count(self, outcome):
        with self.lock:
            self.requests[outcome] += 1

    def first_token(self, seconds):
        with self.lock:
            self.ttft.add(seconds)

    def prefix_lookup(self, cached, prompt):
        """A prompt has started, and its first `cached` tokens are in the KV cache."""
        with self.lock:
            self.prefixes.update(lookups=1, hits=int(cached > 0), tokens=cached, prompt=prompt)

    def pro_kv_lookup(self, cached, seconds):
        """Count every attempted lookup, but time only successful, nonempty restores."""
        with self.lock:
            self.vault_lookups += 1
            if cached > 0:
                self.restores.add(seconds)

    def snapshot(self, server):
        b, s = server.backend, server.scheduler
        defaults = server.requests.defaults
        gpus = server.gpu.get() if server.gpu else []
        (depth, active), batch = s.load(), s.batch()  # may wait for a lock under which requests are counted
        with self.lock:
            stamps = list(self.stamps)
            pages, resident = b.pages()
            memory = b.memory()
            rss = 0
            try:
                rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            except (OSError, ValueError, IndexError):
                pass
            return {
                "tokens_per_second": (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 and stamps[-1] > stamps[0] else 0.0,
                "ttft_seconds": self.ttft.snapshot(),
                "pro_kv": {"enabled": getattr(b, "pro_kv", False), "lookups": self.vault_lookups,
                           "hits": self.restores.count, "hit_rate": self.restores.count / max(1, self.vault_lookups),
                           "restore_seconds": self.restores.snapshot()},
                "prefix_cache": {"lookups": self.prefixes["lookups"], "hits": self.prefixes["hits"],
                                 "misses": self.prefixes["lookups"] - self.prefixes["hits"],
                                 "hit_rate": self.prefixes["hits"] / max(1, self.prefixes["lookups"]),
                                 "tokens_reused": self.prefixes["tokens"],
                                 "token_hit_rate": self.prefixes["tokens"] / max(1, self.prefixes["prompt"])},
                "requests": {k: self.requests[k] for k in ("completed", "cancelled", "failed", "rejected")},
                "tokens": {"prompt": self.prompt, "prompt_cached": self.cached, "generated": self.generated},
                "queue": {"depth": depth, "limit": s.limit, "active": active},
                "memory_bytes": {**memory, "process_rss": rss},
                "kv_pages": {**b.kv, "written": pages, "resident": resident},
                "kv_tokens": kv_tokens(b, pages),
                "draft_tokens": dict(getattr(b, "draft", {"proposed": 0, "accepted": 0})),
                "defaults": {"temperature": defaults["temperature"],
                             "thinking": defaults["thinking"] if b.chat_format in THINKERS else None},
                "backend": b.kind, "model": b.model, "uptime_seconds": time.time() - self.started,
                **({"batch": batch} if batch else {}),
                **({"gpu": gpus} if gpus else {}),
            }


METRIC_HELP = [
    ("tokens_per_second", "gauge", "Decode speed over the last 64 new tokens of the current or latest request"),
    ("requests_total", "counter", "Finished requests by outcome; rejected means 503"),
    ("tokens_total", "counter", "Tokens by kind; prompt_cached is the part of prompt found in the KV cache"),
    ("draft_tokens_total", "counter", "Speculative guesses; accepted ones each saved a pass"),
    ("queue_depth", "gauge", "Requests waiting"),
    ("queue_limit", "gauge", "Requests that may wait"),
    ("requests_active", "gauge", "Requests being decoded"),
    ("memory_bytes", "gauge", "vram and ram: what the engine stores; process_rss: resident set of the process"),
    ("kv_page_hits_total", "counter", "Resident pages (64 tokens, with cuda 16) read by attention, summed over tokens"),
    ("kv_page_evictions_total", "counter", "Pages moved out of the KV budget"),
    ("kv_page_prefetches_total", "counter", "Pages brought back"),
    ("kv_pages", "gauge", "Pages of the current sequence"),
    ("prefix_cache_lookups_total", "counter", "Prompts compared with the KV cache of earlier requests"),
    ("prefix_cache_hits_total", "counter", "Prompts of which some tokens were reused"),
    ("prefix_cache_misses_total", "counter", "Prompts read from their first token"),
    ("prefix_cache_tokens_reused_total", "counter", "Prompt tokens that were not read again"),
    ("prefix_cache_hit_rate", "gauge", "Fraction of prompts that hit"),
    ("prefix_cache_token_hit_rate", "gauge", "Fraction of prompt tokens that were reused"),
    ("pro_kv_lookups_total", "counter", "PRO-KV vault lookups, including misses and rejected loads"),
    ("pro_kv_hits_total", "counter", "PRO-KV vault lookups that restored one or more tokens"),
    ("pro_kv_hit_rate", "gauge", "Fraction of PRO-KV vault lookups that hit"),
    ("uptime_seconds", "gauge", "Seconds since the start"),
]

BATCH_HELP = [  # with --batch-scheduler
    ("slots", "gauge", "Requests that can be decoded at a time"),
    ("rounds_total", "counter", "Scheduler rounds; each gives every active request one token"),
    ("peak_size", "gauge", "Most requests in one round"),
    ("prefix_lookups_total", "counter", "Prompts looked up in the prefix radix tree"),
    ("prefix_hits_total", "counter", "Prompts of which some tokens were reused, if only those of the chat template"),
    ("prefix_cached_tokens_total", "counter", "Prompt tokens reused"),
    ("prefix_hit_rate", "gauge", "prefix_hits_total / prefix_lookups_total"),
    ("ttft_target_seconds", "gauge", "--ttft-ms, the deadline by which requests are ordered"),
    ("ttft_misses_total", "counter", "First tokens after that target"),
]


def prometheus(m):
    values = {
        "tokens_per_second": {"": m["tokens_per_second"]},
        "requests_total": {f'{{outcome="{k}"}}': v for k, v in m["requests"].items()},
        "tokens_total": {f'{{kind="{k}"}}': v for k, v in m["tokens"].items()},
        "draft_tokens_total": {f'{{kind="{k}"}}': v for k, v in m["draft_tokens"].items()},
        "queue_depth": {"": m["queue"]["depth"]}, "queue_limit": {"": m["queue"]["limit"]},
        "requests_active": {"": m["queue"]["active"]},
        "memory_bytes": {f'{{kind="{k}"}}': v for k, v in m["memory_bytes"].items()},
        **{f"kv_page_{k}_total": {"": m["kv_pages"][k]} for k in ("hits", "evictions", "prefetches")},
        "kv_pages": {f'{{state="{k}"}}': m["kv_pages"][k] for k in ("written", "resident")},
        **{f"prefix_cache_{k}_total": {"": m["prefix_cache"][k]} for k in ("lookups", "hits", "misses", "tokens_reused")},
        **{f"prefix_cache_{k}": {"": m["prefix_cache"][k]} for k in ("hit_rate", "token_hit_rate")},
        "pro_kv_lookups_total": {"": m["pro_kv"]["lookups"]},
        "pro_kv_hits_total": {"": m["pro_kv"]["hits"]},
        "pro_kv_hit_rate": {"": m["pro_kv"]["hit_rate"]},
        "uptime_seconds": {"": m["uptime_seconds"]},
    }
    out = []
    for name, kind, text in METRIC_HELP:
        out += [f"# HELP nabi_{name} {text}", f"# TYPE nabi_{name} {kind}"]
        out += [f"nabi_{name}{labels} {value!r}" for labels, value in values[name].items()]
    for name, t, help_text in (
            ("nabi_ttft_seconds", m["ttft_seconds"], "From the arrival of a request to its first token, last 1024 requests"),
            ("nabi_pro_kv_restore_seconds", m["pro_kv"]["restore_seconds"], "Successful PRO-KV vault restores, last 1024 hits")):
        out += [f"# HELP {name} {help_text}", f"# TYPE {name} summary"]
        out += [f'{name}{{quantile="{q}"}} {"NaN" if t[k] is None else repr(t[k])}' for q, k in (("0.5", "p50"), ("0.95", "p95"))]
        out += [f"{name}_sum {t['sum']!r}", f"{name}_count {t['count']}"]
    for name, kind, text in BATCH_HELP if "batch" in m else ():
        out += [f"# HELP nabi_batch_{name} {text}", f"# TYPE nabi_batch_{name} {kind}", f"nabi_batch_{name} {m['batch'][name]!r}"]
    return "\n".join(out) + "\n"


# ---- scheduler ---------------------------------------------------------------------------------------------------

class Decoding:
    """One job on one backend."""

    def __init__(self, backend, metrics, job):
        self.backend, self.metrics, self.job = backend, metrics, job
        self.utf8, self.called = codecs.getincrementaldecoder("utf-8")("replace"), False

    def emit(self, text, final=False):
        for e in self.job.splitter.feed(text, final):
            self.called |= e[0] == "tool"
            self.job.events.put(e)

    def prefill(self):
        """False if the job was cancelled."""
        b, m, job = self.backend, self.metrics, self.job
        job.begun = time.monotonic()
        options = {}
        if job.vault_at is not None:
            options["vault_at"] = job.vault_at
        if getattr(b, "pro_kv", False):
            options["on_restore"] = m.pro_kv_lookup
        if job.cuts is not None:
            options["cuts"] = job.cuts
        if job.fresh:
            b.forget()
        job.cached = b.begin(job.ids, **options)
        if not job.fresh:
            m.prefix_lookup(job.cached, len(job.ids))
        with m.lock:
            m.cached += job.cached
            m.prompt += job.cached
        if (getattr(b, "kind", None) == "cpu" or getattr(b, "whole_prompt", False)) and job.cached < len(job.ids):
            fits = b.feed_batch(job.ids[job.cached:], job.cancelled)
            # Earlier batches remain cached even if the next batch does not fit.
            with m.lock:
                m.prompt += len(b.history) - job.cached
            if not fits:
                raise ApiError(400, "the prompt does not fit in the KV cache", code="context_length_exceeded")
            return not job.cancelled.is_set()
        for i in range(job.cached, len(job.ids)):
            if job.cancelled.is_set():
                return False
            if not b.feed(job.ids[i], i + 1 == len(job.ids)):
                raise ApiError(400, "the prompt does not fit in the KV cache", code="context_length_exceeded")
            with m.lock:
                m.prompt += 1
        return True

    def step(self):
        """One more token. Returns the finish reason after the last one, otherwise None."""
        b, m, job, constraint = self.backend, self.metrics, self.job, self.job.constraint
        if job.prefilled is None:
            job.prefilled = time.monotonic()
        token = b.sample(job.params, constraint)
        now = job.latest = time.monotonic()
        job.generated += 1
        if job.generated == 1:
            m.first_token(now - job.arrived)
        with m.lock:
            m.generated += 1
            m.stamps.append(now)
        if constraint and not constraint.accept(token):
            raise RuntimeError("the sampler returned a token that the grammar refuses")
        if token in b.eos:
            return self.finish("stop")
        counts = job.params["counts"]
        if job.params["presence_penalty"] or job.params["frequency_penalty"]:
            counts[token] = counts.get(token, 0) + 1
        self.emit(self.utf8.decode(b.tokens[token] or b""))
        if job.splitter.stopped or constraint and constraint.finished:
            return self.finish("stop")
        if job.generated >= job.max_new:
            return self.finish("length")
        if job.cancelled.is_set():
            return "cancelled"
        return None if b.feed(token, True) else self.finish("length")

    def finish(self, reason):
        self.emit(self.utf8.decode(b"", True), True)
        if self.job.splitter.stopped:
            reason = "stop"
        return "tool_calls" if self.called and reason == "stop" else reason


def failure(e, backend):
    """The error for the client. The engine is reset by the next request."""
    if isinstance(e, ApiError):
        return e
    print(f"request failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    backend.history = None
    return ApiError(500, f"{type(e).__name__}: {e}" if isinstance(e, nr.RunError) else "internal error")


class Scheduler:
    """One request at a time, in order."""

    def __init__(self, backend, metrics, limit):
        self.backend, self.metrics, self.limit = backend, metrics, limit
        self.waiting, self.active, self.closing = collections.deque(), None, False
        self.changed = threading.Condition()
        self.thread = threading.Thread(target=self.work, name="nabi-engine", daemon=True)
        self.thread.start()

    def load(self):
        """(waiting, active) requests"""
        return len(self.waiting), int(self.active is not None)

    def batch(self):
        return None

    def count(self, outcome):
        self.metrics.count(outcome)

    def submit(self, job):
        with self.changed:
            if not self.closing and len(self.waiting) < self.limit + (self.active is None):
                self.waiting.append(job)
                self.changed.notify()
                return
        self.count("rejected")
        raise ApiError(503, "the server is busy; try again later", code="queue_full")

    def cancel(self, job):
        job.cancelled.set()
        with self.changed:
            if job not in self.waiting:
                return  # the worker sees the flag, or is done
            self.waiting.remove(job)
        self.count("cancelled")

    def work(self):
        while True:
            with self.changed:
                self.active = None
                self.changed.wait_for(lambda: self.waiting or self.closing)
                if self.closing:
                    return
                job = self.active = self.waiting.popleft()
            try:
                reason = self.generate(job)
            except Exception as e:
                reason, error = None, failure(e, self.backend)
            self.count("cancelled" if reason == "cancelled" else "completed" if reason else "failed")
            job.events.put(("done", reason) if reason else ("error", error))

    def generate(self, job):
        """Returns the finish reason."""
        if job.cancelled.is_set():
            return "cancelled"
        with self.metrics.lock:
            self.metrics.stamps.clear()
        run = Decoding(self.backend, self.metrics, job)
        if not run.prefill():
            return "cancelled"
        while (reason := run.step()) is None:
            pass
        return reason

    def close(self):
        with self.changed:
            self.closing = True
            jobs = [*self.waiting, *([self.active] if self.active else [])]
            self.changed.notify()
        for job in jobs:
            job.cancelled.set()
        self.thread.join(30)
        for job in jobs:
            job.events.put(("error", ApiError(503, "the server is shutting down")))


# ---- continuous batching --------------------------------------------------------------------------------------------

class Cancelled(Exception):
    pass


class Slot:
    def __init__(self, backend):
        self.backend, self.key, self.run = backend, None, None  # key: its entry in the radix tree


class SlotEngine(nb.Backend):
    """Decodes the jobs of nabi_batch_scheduler.Scheduler, whose worker makes all calls. The snapshots in
    its radix tree are the slots themselves. Each has at most one entry, for tokens at the start of its
    history, and loses it before its KV cache is changed."""

    def __init__(self, backends, metrics):
        self.free, self.metrics, self.cache = [Slot(b) for b in backends], metrics, None  # least recently used first

    def encode(self, request):
        return request.prompt.ids

    def choose(self, source, n):
        """(slot, tokens to reuse). A cached conversation is not cut down to less than half for another one
        while there is a choice."""
        oldest = self.free[0]
        if n and source in self.free and (source is oldest or 2 * n >= len(source.backend.history)):
            return source, n
        return oldest, n if n and oldest.backend.copies else 0

    def forget(self, slot):
        if slot.key and self.cache.entries.get(slot.key) is slot:
            self.cache.remove(slot.key)
        slot.key = None

    def give_back(self, slot):
        self.forget(slot)
        slot.run = None
        if slot.backend.history:
            slot.key = tuple(slot.backend.history)
            self.cache.put(slot.key, slot)
            self.free.append(slot)
        else:
            self.free.insert(0, slot)

    def prefill(self, request, ids, source, matched):
        job = request.prompt
        held = source.backend.history if source else None
        n = matched if held and not job.fresh and held[:matched] == job.ids[:matched] else 0
        slot, n = self.choose(source, n)
        b = slot.backend
        self.free.remove(slot)
        self.forget(slot)
        try:
            if not n:
                b.history = []
            elif slot is not source or n < len(held):
                b.copy_prefix(source.backend, n)
            slot.run = Decoding(b, self.metrics, job)
            if not slot.run.prefill():
                raise Cancelled  # what was decoded stays cached
        except Exception as e:
            if not isinstance(e, Cancelled):
                job.error = failure(e, b)
            self.give_back(slot)
            raise
        slot.key = ids[:-1]  # the scheduler enters it
        return slot, slot, job.cached

    def step(self, batch):
        return [self.advance(request.prompt, request.state) for request in batch]

    def advance(self, job, slot):
        """The text goes to job.events. The scheduler only needs to know whether there is more: "" or None."""
        if job.cancelled.is_set():
            return None
        try:
            job.reason = slot.run.step()
        except Exception as e:  # the other requests go on
            job.error = failure(e, slot.backend)
        return None if job.reason or job.error else ""

    def release(self, request):
        self.give_back(request.state)


class BatchScheduler(nb.Scheduler):
    """The interface of Scheduler on nabi_batch_scheduler's continuous batching."""

    def __init__(self, slots, metrics, limit, ttft_ms=250):
        n = len(slots.backends)
        self.metrics, self.limit = metrics, limit
        engine = SlotEngine(slots.backends, metrics)
        super().__init__(engine, slots.model, n, n, ttft_ms, limit + n)
        engine.cache, self.thread = self.cache, self.worker

    def load(self):
        with self.cv:
            return len(self.pending), len(self.active)

    def batch(self):
        s = nb.Scheduler.metrics(self)
        return {"slots": self.batch_size, "rounds_total": s["batches_total"], "peak_size": s["peak_batch_size"],
                "prefix_lookups_total": s["prefix_lookups_total"], "prefix_hits_total": s["prefix_hits_total"],
                "prefix_cached_tokens_total": s["cached_tokens_total"], "prefix_hit_rate": s["prefix_hit_rate"],
                "ttft_target_seconds": self.target, "ttft_misses_total": s["ttft_misses_total"]}

    def submit(self, job):
        with self.cv:
            if not self.closed and len(self.pending) < self.limit + self.batch_size - len(self.active):
                if not self.live:  # the speed is that of the latest busy period
                    with self.metrics.lock:
                        self.metrics.stamps.clear()
                request = super().submit(job, job.max_new, priority=job.priority)
                request.cancelled, job.request = job.cancelled, request.id
                return
        self.metrics.count("rejected")
        raise ApiError(503, "the server is busy; try again later", code="queue_full")

    def cancel(self, job):
        return super().cancel(job.request if isinstance(job, Job) else job)

    def _finish(self, request, reason):
        super()._finish(request, reason)
        job = request.prompt
        if job.cancelled.is_set():
            self.metrics.count("cancelled")
            job.events.put(("error", ApiError(503, "the server is shutting down")) if self.closed else ("done", "cancelled"))
        elif job.reason:
            self.metrics.count("completed")
            job.events.put(("done", job.reason))
        else:
            self.metrics.count("failed")
            job.events.put(("error", job.error or ApiError(500, "internal error")))


# ---- HTTP -------------------------------------------------------------------------------------------------------------

class Disconnected(Exception):
    pass


LOCAL = {"localhost", "127.0.0.1", "::1"}
PUBLIC = {"/", "/ui", "/health"}  # GET and HEAD only


def check_listener(host, port, key):
    """Apply the same checks to direct Server users and to command-line startup."""
    if not host or any(c.isspace() for c in host):
        raise ValueError("--host must be an address or a hostname")
    if not 0 <= port <= 65535:
        raise ValueError("--port must be between 0 and 65535")
    if host not in LOCAL and not key:
        raise ValueError(f"listening on {host} needs an API key; set --api-key or NABI_API_KEY")
    if key and not re.fullmatch(r"[!-~]+", key):
        raise ValueError("the API key must contain only printable ASCII characters without spaces")


def rfc3339(seconds):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(seconds)) + f".{int(seconds % 1 * 1e6):06d}Z"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "nabi-serve", ""
    timeout = 120  # idle connections and slow senders
    disable_nagle_algorithm = True
    KEEP_ALIVE = 10.0

    def log_message(self, format, *args):
        if self.server.verbose:
            super().log_message(format, *args)

    # responses

    def headers_for(self, status, kind, extra=()):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("X-Content-Type-Options", "nosniff")
        origin = self.headers.get("Origin")
        if origin and self.origin_ok(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        for k, v in extra:
            self.send_header(k, v)

    def send(self, status, body, kind="application/json", extra=()):
        data = body.encode() if isinstance(body, str) else json.dumps(body, ensure_ascii=False).encode("utf-8", "replace")
        self.headers_for(status, kind, [*extra, ("Content-Length", str(len(data)))])
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def fail(self, e):
        extra = [("Retry-After", "1")] if e.status == 503 else []
        if e.status == 401:
            extra.append(("WWW-Authenticate", "Bearer"))
        if not self.body_read:  # what is left of the body must not be taken for the next request
            self.close_connection = True
            extra.append(("Connection", "close"))
        ollama = self.path.startswith("/api/")
        self.send(e.status, {"error": str(e)} if ollama else e.body(), extra=extra)

    # requests

    def origin_ok(self, origin):
        """Also true for our own page. guard() has checked the Host header, unless a key protects the server."""
        if not origin.isprintable():
            return False
        allowed = self.server.cors
        scheme, _, address = origin.lower().partition("://")
        own = scheme in ("http", "https") and address == (self.headers.get("Host") or "").lower()
        return own or origin in allowed or "*" in allowed

    def guard(self):
        s = self.server
        host = self.headers.get("Host", "")
        if len(self.headers.get_all("Host", [])) > 1 or len(self.headers.get_all("Origin", [])) > 1:
            raise ApiError(400, "duplicate Host or Origin header")
        if not s.api_key and not re.fullmatch(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?", host, re.I):
            raise ApiError(403, "the Host header does not name this machine")
        origin = self.headers.get("Origin")
        if origin and not self.origin_ok(origin):
            raise ApiError(403, "requests from this origin are not allowed; see --cors-origin")

    def authorize(self):
        key = self.server.api_key
        if key:
            values = self.headers.get_all("Authorization", [])
            scheme, _, given = (values[0] if len(values) == 1 else "").partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(given.strip().encode(), key.encode()):
                raise ApiError(401, "a valid API key is needed: Authorization: Bearer KEY", code="invalid_api_key")

    def check_empty_body(self):
        if "Transfer-Encoding" in self.headers or self.headers.get_all("Content-Length", ["0"]) != ["0"]:
            raise ApiError(400, f"{self.command} requests must have an empty body")
        self.body_read = True

    def route(self, handlers):
        self.body_read = False
        try:
            self.guard()
            if not self.path.startswith("/"):
                raise ApiError(400, "expected a request path starting with /")
            url = urllib.parse.urlsplit(self.path)
            path = url.path.rstrip("/") or "/"
            if self.command not in ("GET", "HEAD") or path not in PUBLIC:
                self.authorize()
            if self.command != "POST":
                self.check_empty_body()
            handler = handlers.get(path)
            if handlers is self.GET and path.startswith("/v1/models/"):
                handler = Handler.one_model
            if handler is None:
                known = path in self.GET or path in self.POST
                raise ApiError(405 if known else 404, f"{self.command} {path} is not available")
            handler(self, urllib.parse.parse_qs(url.query))
        except ApiError as e:
            self.fail(e)
        except (Disconnected, ConnectionError, TimeoutError):
            self.close_connection = True

    def do_GET(self):
        self.route(self.GET)

    do_HEAD = do_GET

    def do_POST(self):
        self.route(self.POST)

    def do_OPTIONS(self):
        # A browser's CORS preflight carries no credentials and returns no API data.
        self.body_read = False
        try:
            self.guard()
            self.check_empty_body()
        except ApiError as e:
            return self.fail(e)
        self.headers_for(204, "text/plain", [("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
                                             ("Access-Control-Allow-Headers", "Authorization, Content-Type")])
        self.end_headers()

    def read_body(self):
        if "Transfer-Encoding" in self.headers:
            raise ApiError(411, "send a Content-Length; chunked requests are not supported")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) > 1 or lengths and not re.fullmatch("[0-9]+", lengths[0]):
            raise ApiError(400, "expected a single decimal Content-Length")
        try:
            size = int(self.headers.get("Content-Length") or "")
        except ValueError:
            size = -1
        if size < 0:
            raise ApiError(411, "Content-Length is missing")
        if size > MAX_BODY:
            raise ApiError(413, f"the body is larger than {MAX_BODY} bytes")
        data = self.rfile.read(size)
        if len(data) < size:
            raise Disconnected
        self.body_read = True

        def finite_float(literal):
            value = float(literal)
            if not math.isfinite(value):
                raise ValueError(f"invalid JSON number {literal}")
            return value

        try:
            body = json.loads(data, parse_constant=finite_float, parse_float=finite_float)
        except (ValueError, RecursionError) as e:
            raise ApiError(400, f"the body is not JSON: {e}") from None
        if not isinstance(body, dict):
            raise ApiError(400, "the body must be a JSON object")
        return body

    # GET

    def model_entry(self):
        b = self.server.backend
        return {"id": b.model, "object": "model", "created": int(self.server.metrics.started), "owned_by": "nabi",
                "meta": {"backend": b.kind, "n_ctx": b.context, "n_vocab": len(b.tokens)}}

    def models(self, _):
        self.send(200, {"object": "list", "data": [self.model_entry()]})

    def one_model(self, _):
        name = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path.rstrip("/")[len("/v1/models/"):])
        if name != self.server.backend.model:
            raise ApiError(404, f"the model {name!r} is not loaded", "model", "model_not_found")
        self.send(200, self.model_entry())

    def health(self, _):
        alive = self.server.scheduler.thread.is_alive()
        b = self.server.backend
        self.send(200 if alive else 503, {"status": "ok" if alive else "error", "model": b.model, "backend": b.kind})

    def show_metrics(self, query):
        m = self.server.metrics.snapshot(self.server)
        if query.get("format") == ["json"]:
            self.send(200, m)
        else:
            self.send(200, prometheus(m), "text/plain; version=0.0.4; charset=utf-8")

    def page(self, _):
        self.send(200, nabi_webui.PAGE, "text/html; charset=utf-8", [
            ("Content-Security-Policy", nabi_webui.CSP),
            ("Referrer-Policy", "no-referrer"), ("Cache-Control", "no-cache")])

    # POST

    def gone(self):
        """The client has closed its side. Pipelined data does not count."""
        try:
            return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)
        except (OSError, ValueError):
            return True

    def events(self, job, idle=None):
        """Events of a job until it ends; cancels it if the client leaves or the caller stops."""
        looked = beat = time.monotonic()
        try:
            while True:
                try:
                    e = job.events.get(timeout=0.05)
                except Empty:
                    e = None
                now = time.monotonic()
                if now - looked >= 0.05:
                    looked = now
                    if self.gone():
                        raise Disconnected
                if e is None:
                    if idle and now - beat >= self.KEEP_ALIVE:
                        beat = now
                        idle()
                    continue
                beat = now
                yield e
                if e[0] in ("done", "error"):
                    return
        finally:
            self.server.scheduler.cancel(job)

    def chat(self, _):
        self.answer(self.server.requests.chat, "chat.completion", "chatcmpl-")

    def completion(self, _):
        self.answer(self.server.requests.completion, "text_completion", "cmpl-")

    def answer(self, make_job, kind, prefix):
        body = self.read_body()
        if not isinstance(body.get("stream", False), bool):
            raise ApiError(400, "stream must be a boolean", "stream")
        options = body.get("stream_options")
        if options is not None:
            if not body.get("stream") or not isinstance(options, dict):
                raise ApiError(400, "stream_options requires stream=true and an object", "stream_options")
            if not isinstance(options.get("include_usage", False), bool):
                raise ApiError(400, "include_usage must be a boolean", "stream_options.include_usage")
        job = self.submit(make_job, body)
        base = {"id": prefix + secrets.token_hex(12), "object": kind, "created": int(time.time()),
                "model": self.server.backend.model}
        (self.stream if body.get("stream") else self.collect)(job, body, base)

    def submit(self, make_job, body):
        try:
            job, relaxed = make_job(body)
        except ng.GrammarError as e:
            raise ApiError(400, str(e), "tools" if body.get("tools") else "response_format", "invalid_schema") from None
        self.extra = [("X-Nabi-Relaxed-Schema", "; ".join(relaxed).encode("ascii", "backslashreplace").decode()
                       .replace("\n", " ").replace("\r", " ")[:2000])] if relaxed else []
        if job is None:  # Ollama load request, the model is already resident
            return None
        if isinstance(self.server.scheduler, BatchScheduler):
            job.priority = number(body, "priority", 0, -10, 10, True)
        self.server.scheduler.submit(job)
        return job

    def start_stream(self, kind):
        self.chunked = self.request_version != "HTTP/1.0"
        self.close_connection |= not self.chunked
        self.headers_for(200, kind, [
            *self.extra, ("Cache-Control", "no-cache, no-transform"), ("X-Accel-Buffering", "no"),
            ("Transfer-Encoding", "chunked") if self.chunked else ("Connection", "close")])
        self.end_headers()

    def write_part(self, text):
        data = text.encode("utf-8", "replace")
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data) if self.chunked else data)
        self.wfile.flush()

    def end_stream(self):
        if self.chunked:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    @staticmethod
    def tool_call(name, arguments):
        return {"id": "call_" + secrets.token_hex(12), "type": "function", "function": {"name": name, "arguments": arguments}}

    def collect(self, job, body, base):
        text, calls = {"content": [], "reasoning": []}, []
        for e in self.events(job):
            if e[0] == "error":
                raise e[1]
            if e[0] == "tool":
                calls.append(self.tool_call(*e[1:]))
            elif e[0] != "done":
                text[e[0]].append(e[1])
        content = "".join(text["content"])
        choice = {"index": 0, "finish_reason": e[1], "logprobs": None}
        if base["object"] == "chat.completion":
            message = choice["message"] = {"role": "assistant", "content": None if calls and not content else content}
            if text["reasoning"]:
                message["reasoning_content"] = "".join(text["reasoning"])
            if calls:
                message["tool_calls"] = calls
        else:
            choice["text"] = content
        self.send(200, {**base, "choices": [choice], "usage": job.usage()}, extra=self.extra)

    def stream(self, job, body, base):
        chat = base["object"] == "chat.completion"
        if chat:
            base["object"] = "chat.completion.chunk"
        with_usage = (body.get("stream_options") or {}).get("include_usage", False)
        started, calls = False, 0

        def write(text):
            nonlocal started
            if not started:
                started = True
                self.start_stream("text/event-stream; charset=utf-8")
                if chat:
                    delta({"role": "assistant", "content": ""})
            self.write_part(text)

        def data(obj):
            write(f"data: {obj if isinstance(obj, str) else json.dumps(obj)}\n\n")

        def chunk(choices, usage=None):
            data({**base, "choices": choices, **({"usage": usage} if with_usage else {})})

        def delta(d, reason=None):
            chunk([{"index": 0, "delta": d, "logprobs": None, "finish_reason": reason} if chat else
                   {"index": 0, "text": d.get("content", ""), "logprobs": None, "finish_reason": reason}])

        for e in self.events(job, lambda: write(": keep-alive\n\n")):
            if e[0] == "error":
                if not started:
                    raise e[1]
                data(e[1].body())
            elif e[0] == "done":
                delta({}, e[1])
                if with_usage:
                    chunk([], job.usage())
            elif e[0] == "tool":
                call = self.tool_call(*e[1:])
                arguments = call["function"]["arguments"]
                call["function"]["arguments"] = ""
                delta({"tool_calls": [{"index": calls, **call}]})
                delta({"tool_calls": [{"index": calls, "function": {"arguments": arguments}}]})
                calls += 1
            else:
                delta({"reasoning_content" if e[0] == "reasoning" else "content": e[1]})
        data("[DONE]")
        self.end_stream()

    # Ollama's protocol

    def ollama_name(self):
        """Ollama's names have a tag, and some clients add ":latest" to those without."""
        name = self.server.backend.model
        return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"

    def ollama_model(self, body):
        """The model name to answer with."""
        name = body.get("model")
        if name is None or name == "":
            name = body.get("name")
        if name is None or name == "":
            return self.ollama_name()
        if not isinstance(name, str):
            raise ApiError(400, "model must be a string", "model")
        tagged = self.ollama_name().lower()
        if name.lower() not in (tagged, tagged.removesuffix(":latest")):
            raise ApiError(404, f"model {name!r} not found; this server has {self.ollama_name()!r}", "model")
        return name

    def ollama_about(self):
        """(fields of the /api/tags entry, model_info of /api/show)"""
        b, started = self.server.backend, self.server.metrics.started
        about = getattr(b, "about", {})
        family = {"qwen3": "qwen3", "qwen4": "qwen4moe", "llama3": "llama", "mistral": "llama"}.get(b.chat_format, "nabi")
        if about.get("shape", {}).get("expert_count") and family == "qwen3":
            family = "qwen3moe"
        size, modified, count = about.get("size", 0), about.get("modified", started), about.get("parameters", 0)
        entry = {"modified_at": rfc3339(modified), "size": size,
                 "digest": hashlib.sha256(f"{b.model}\0{size}\0{modified}".encode("utf-8", "replace")).hexdigest(),
                 "details": {"parent_model": "", "format": "nabi", "family": family, "families": [family],
                             "parameter_size": f"{count / 1e9:.1f}B" if count >= 1e9 else f"{count / 1e6:.1f}M" if count else "",
                             "quantization_level": about.get("quantization", "")}}
        info = {"general.architecture": family, "general.basename": b.model, "general.parameter_count": count,
                f"{family}.context_length": b.context, f"{family}.vocab_size": len(b.tokens),
                **{f"{family}.{k}": v for k, v in about.get("shape", {}).items()}}
        return entry, info

    def ollama_version(self, _):
        self.send(200, {"version": OLLAMA_VERSION})

    def ollama_tags(self, _):
        name = self.ollama_name()
        self.send(200, {"models": [{"name": name, "model": name, **self.ollama_about()[0]}]})

    def ollama_show(self, _):
        body = self.read_body()
        self.ollama_model(body)
        if body.get("verbose") is not None and not isinstance(body["verbose"], bool):
            raise ApiError(400, "verbose must be a boolean", "verbose")
        b, d = self.server.backend, self.server.requests.defaults
        entry, info = self.ollama_about()
        values = [(k, d[k]) for k in ("temperature", "top_p", "top_k")]
        values += [("num_ctx", b.context), ("num_predict", d["max_tokens"] or -1)]
        self.send(200, {
            "modelfile": f"# Served by nabi_serve.py\nFROM {b.model}\n" + "".join(f"PARAMETER {k} {v}\n" for k, v in values),
            "parameters": "\n".join(f"{k:<30} {v}" for k, v in values),
            "template": "{{ .Prompt }}",  # the server applies the model's own chat template
            "details": entry["details"], "model_info": info, "modified_at": entry["modified_at"],
            **({"thinking": {"values": [False, True], "default": d["thinking"]}} if b.chat_format in THINKERS else {}),
            "capabilities": ["completion", *(("tools", "thinking") if b.chat_format in THINKERS else ())]})

    def ollama_chat(self, _):
        self.ollama_answer(self.server.requests.ollama_chat,
                           lambda content="", **more: {"message": {"role": "assistant", "content": content, **more}})

    def ollama_generate(self, _):
        self.ollama_answer(self.server.requests.ollama_generate,
                           lambda content="", **more: {"response": content, **more})

    def ollama_answer(self, make_job, piece):
        """piece(content, thinking=, tool_calls=): the part in which /api/chat and /api/generate differ."""
        body = self.read_body()
        name, stream = self.ollama_model(body), body.get("stream")
        if stream is None:
            stream = True
        if not isinstance(stream, bool):
            raise ApiError(400, "stream must be a boolean", "stream")

        def line(part, done=False, **more):
            return {"model": name, "created_at": rfc3339(time.time()), **part, "done": done, **more}

        job = self.submit(make_job, body)
        options = body.get("options") or {}
        ignored = sorted(k for k, v in options.items() if v is not None and k not in (*Requests.OLLAMA_OPTIONS, "num_predict"))
        if ignored:
            self.extra.append(("X-Nabi-Ignored-Options", re.sub(r"[^\w, .-]", "?", ", ".join(ignored), flags=re.A)[:500]))
        if job is None:
            loaded = line(piece(), True, done_reason="load")
            if stream:
                return self.send(200, json.dumps(loaded) + "\n", "application/x-ndjson", self.extra)
            return self.send(200, loaded, extra=self.extra)

        def last(part, reason):
            ns = lambda a, b: max(int(((b or 0) - (a or 0)) * 1e9), 1)  # clients divide by these
            return line(part, True, done_reason="stop" if reason == "tool_calls" else reason,
                        total_duration=ns(job.arrived, time.monotonic()), load_duration=0,
                        prompt_eval_count=len(job.ids), prompt_eval_duration=ns(job.begun, job.prefilled),
                        eval_count=job.generated, eval_duration=ns(job.prefilled, job.latest))

        def call(e):
            return {"function": {"name": e[1], "arguments": json.loads(e[2])}}

        if not stream:
            text, calls = {"content": [], "reasoning": []}, []
            for e in self.events(job):
                if e[0] == "error":
                    raise e[1]
                if e[0] == "tool":
                    calls.append(call(e))
                elif e[0] != "done":
                    text[e[0]].append(e[1])
            more = {"thinking": "".join(text["reasoning"])} if text["reasoning"] else {}
            if calls:
                more["tool_calls"] = calls
            return self.send(200, last(piece("".join(text["content"]), **more), e[1]), extra=self.extra)

        started = False

        def write(obj):
            nonlocal started
            if not started:
                started = True
                self.start_stream("application/x-ndjson")
            self.write_part(json.dumps(obj) + "\n")

        for e in self.events(job, lambda: write(line(piece()))):  # NDJSON has no comments: an empty piece keeps alive
            if e[0] == "error":
                if not started:
                    raise e[1]
                write({"error": str(e[1])})
            elif e[0] == "done":
                write(last(piece(), e[1]))
            elif e[0] == "tool":
                write(line(piece(tool_calls=[call(e)])))
            else:
                write(line(piece(thinking=e[1]) if e[0] == "reasoning" else piece(e[1])))
        self.end_stream()

    GET = {"/": page, "/ui": page, "/health": health, "/metrics": show_metrics, "/v1/models": models,
           "/api/version": ollama_version, "/api/tags": ollama_tags}
    POST = {"/v1/chat/completions": chat, "/v1/completions": completion, "/api/show": ollama_show,
            "/api/chat": ollama_chat, "/api/generate": ollama_generate}


class Server(ThreadingHTTPServer):
    """backend: Slots for continuous batching."""
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, backend, host="127.0.0.1", port=0, max_queue=16, api_key=None, cors=(), verbose=False,
                 temperature=None, top_p=None, top_k=None, max_tokens=0, thinking=True, ttft_ms=250):
        check_listener(host, port, api_key)
        if host == "localhost":  # bind to loopback independently of host name resolution
            host = "127.0.0.1"
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self.backend, self.api_key, self.cors, self.verbose = backend, api_key, set(cors), verbose
        engine = getattr(backend, "engine", None)
        self.gpu = None if backend.kind != "cuda" else GpuProbe(lambda: engine.p.pid) if isinstance(engine, q4.Engine) else GpuProbe()
        given = {k: v for k, v in dict(temperature=temperature, top_p=top_p, top_k=top_k).items() if v is not None}
        recommended = q4.SAMPLING if backend.chat_format == "qwen4" else {}
        self.requests = Requests(backend, {**nr.QWEN3_THINKING, **recommended, **given, "max_tokens": max_tokens, "thinking": thinking})
        super().__init__((host, port), Handler)
        try:
            self.metrics = Metrics()
            self.scheduler = (BatchScheduler(backend, self.metrics, max_queue, ttft_ms) if isinstance(backend, Slots)
                              else Scheduler(backend, self.metrics, max_queue))
        except BaseException:
            self.server_close()
            raise

    def server_bind(self):  # without HTTPServer's reverse DNS lookup
        socket.socket.setsockopt(self.socket, socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(self.server_address)
        self.server_address = self.socket.getsockname()
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        e = sys.exc_info()[1]
        if self.verbose or not isinstance(e, (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)

    def close(self):
        """After serve_forever() has returned."""
        self.scheduler.close()
        self.server_close()
        if not self.scheduler.thread.is_alive():
            self.backend.close()


# ---- command line ---------------------------------------------------------------------------------------------------------

def open_backend(a):
    if a.mock:
        script = json.loads(Path(a.mock_script).read_text(encoding="utf-8")) if a.mock_script else None
        return batched(MockBackend(script, a.model_name or "nabi-mock", a.mock_delay_ms / 1e3), a)
    if q4.is_v5(a.nabi):
        return open_qwen4(a)
    header = nr.read_header(a.nabi)
    tok = nr.Tokenizer(a.tokenizer or Path(a.nabi).parent)
    limit = min(header.max_positions or nr.BITRIP_MAX_TOKENS, nr.BITRIP_MAX_TOKENS)
    if a.hot_tokens and header.max_positions:
        limit = min(nr.CudaEngine.MAX_STRETCH * header.max_positions, 65535 * nr.CudaEngine.PAGE_TOKENS)
    if a.ctx and a.ctx > limit:
        raise nr.RunError(f"--ctx is above the {limit} positions of this model")
    name = a.model_name or Path(a.nabi).stem
    if a.backend == "cuda":
        def engine():
            return nr.open_cuda(a, a.ctx)
    else:
        def engine():
            kv_dtype = {"q4": nr.Q4_0, "q8": nr.Q8_0}.get(a.kv_quant, nr.F16 if a.kv_dtype == "f16" else nr.F32)
            return nr.Engine(a.nabi, a.embed, a.head, int(a.kv_budget_mb * 1e6),
                             min(a.ctx or 32768, limit) if a.bitrip_kv else a.ctx,
                             kv_dtype, True, bool(a.bitrip_kv),
                             bitrip=nr.build_bitrip(a.bitrip_kv) if a.bitrip_kv else None, threads=a.threads, pro_kv=a.pro_kv)
    if a.backend == "cuda":
        first = CudaBackend(engine(), tok, name, a.spec, a.kv_vault_load, a.kv_vault_save, a.kv_vault_mount, a.kv_vault_offsets)
    else:
        first = NabiBackend(engine(), tok, name, spec=a.spec, vault_load=a.kv_vault_load, vault_save=a.kv_vault_save)
    backend = batched(first, a, engine)
    backend.about = describe(a.nabi, header)
    return backend


def open_qwen4(a):
    tok = nr.Tokenizer(a.tokenizer or Path(a.nabi).parent)
    missing = [s for s in (*ENDS, THINK, END_THINK, CALL, END_CALL) if s not in tok.special]
    if missing:
        raise nr.RunError(f"the tokenizer is not Qwen4's: it has no {missing[0]}")
    if a.ctx and not 64 <= a.ctx <= q4.POSITIONS:
        raise nr.RunError(f"--ctx must be from 64 to {q4.POSITIONS} for Qwen4")
    try:
        snapshot = contextlib.nullcontext()
        if a.warm is not None:
            a.kv = a.kv or nabi_warm.metadata(a.warm)["kv"]
            snapshot = nabi_warm.load(a.warm, a.nabi, a.tokenizer, a.ngram, a.kv, a.ctx)
        with snapshot as warm:
            engine = q4.Engine(a.nabi, a.ngram, a.qwen4_engine, a.kv or "pro-q4", a.ctx, drafts=a.drafts == "hybrid", warm=warm)
    except (q4.EngineError, nabi_warm.UxError) as e:
        raise nr.RunError(str(e)) from None
    backend = Qwen4Backend(engine, tok, a.model_name or Path(a.nabi).stem, a.drafts == "hybrid")
    st = os.stat(a.nabi)
    bits = re.search(r":([\d.]+)bit$", backend.model)
    backend.about = {"size": st.st_size, "modified": st.st_mtime, "quantization": f"{bits[1]}-bit" if bits else "mixed 2.25/3.25-bit",
                     "shape": {"block_count": 40, "embedding_length": 2048, "expert_count": 256, "expert_used_count": 8}}
    return backend


def describe(path, h):
    """The model file for /api/tags and /api/show."""
    st = os.stat(path)
    dims = {k: getattr(h, k) for k in ("hidden", "intermediate", "heads", "kv_heads", "head_dim")}
    flags = getattr(h, "flags", 0)
    experts = {}
    if getattr(h, "version", None) == nr.VERSION_MOE:
        dims.update({k: getattr(h, k) for k in fmt.MOE_FIELDS})
        experts = {"expert_count": h.num_experts, "expert_used_count": h.num_experts_per_tok,
                   "expert_feed_forward_length": h.moe_intermediate}
    layer = sum(rows * cols for rows, cols in fmt.projections(dims).values())
    layer += sum(rows * cols for rows, cols in fmt.routers(dims).values())
    layer += sum(fmt.norms(dims, not flags & fmt.NO_QK_NORM).values())
    tables = h.vocab * h.hidden * (1 if flags & fmt.TIED_EMBED else 2)
    return {"size": st.st_size, "modified": st.st_mtime, "quantization": f"{nr.weight_bits(h):g}-bit",
            "parameters": h.n_layers * layer + tables + h.hidden,
            "shape": {"block_count": h.n_layers, "embedding_length": h.hidden, "feed_forward_length": h.intermediate,
                      "attention.head_count": h.heads, "attention.head_count_kv": h.kv_heads, **experts}}


def batched(first, a, engine=lambda: None):
    if not a.batch_scheduler:
        return first
    slots = [first]
    try:
        while len(slots) < a.batch_size:
            slots.append(first.sibling(engine()))
    except nr.RunError as e:
        for b in slots:
            b.close()
        raise nr.RunError(f"slot {len(slots) + 1} of --batch-size {a.batch_size}: {e}") from None
    return Slots(slots)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--nabi", help=".nabi model file")
    what.add_argument("--mock", action="store_true", help="a deterministic fake model for tests")
    ap.add_argument("--mock-script", metavar="JSON", help="{last user message: reply}")
    ap.add_argument("--mock-delay-ms", type=float, default=0, help="time per token")
    ap.add_argument("--tokenizer", metavar="PATH", help="tokenizer.json or its directory (default: next to --nabi)")
    ap.add_argument("--embed", metavar="PATH", help="embedding table outside the model file, as for nabi_run.py")
    ap.add_argument("--head", metavar="PATH", help="lm_head table outside the model file")
    ap.add_argument("--kv-budget-mb", type=float, default=240, help="hard limit of the KV cache (default 240)")
    ap.add_argument("--kv-dtype", choices=("f16", "f32"), default="f16")
    ap.add_argument("--ctx", "--max-seq", dest="ctx", type=int, default=0, help="positions (default: what the budget holds, or 32768 with --bitrip-kv)")
    ap.add_argument("--hot-tokens", type=int, default=0,
                    help="CUDA automatic tiering, replaces --kv-budget-mb: attention reads at most this many positions, "
                         "e.g. 2048. Set --max-seq for logical positions "
                         "(YaRN above the model limit, up to 8x)")
    ap.add_argument("--bitrip-kv", nargs="?", metavar="DIR", const=str(Path.home() / "bitrip" / "kv_controller"),
                    help="page KV to host RAM with Bitrip-KV; DIR holds kv_kernel.c (default %(const)s)")
    ap.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--cuda-lib", metavar="SO", default=str(nr.CUDA_LIB),
                    help="the GPU engine, from `make cuda-engine` (default %(default)s)")
    ap.add_argument("--kv-vault-mount", metavar="DOC1,DOC2", help="indexed snapshot paths in prompt order, all of the --kv-quant format")
    ap.add_argument("--kv-vault-offsets", metavar="N,M", help="optional absolute RoPE starts in mount order")
    ap.add_argument("--kv-vault-save", metavar="PATH", help="save prompt KV before the last token")
    ap.add_argument("--kv-vault-load", metavar="PATH", help="restore KV for a matching prompt prefix")
    ap.add_argument("--pro-kv", action="store_true", help="center the keys of a q8 or q4 cache before RoPE")
    ap.add_argument("--kv-quant", choices=("fp16", "q8", "q4"), default="fp16",
                    help="KV cache: q8 holds 1.88 times the tokens in the same memory, q4 3.56 "
                         "times, but neither is bit-exact and q4 loses more (default fp16)")
    ap.add_argument("--kv", choices=q4.KV, help="Qwen4: KV cache, centered with 4 or 8 bits, or FP32 (default pro-q4). Other models: "
                                                "pro-q4 and pro-q8 stand for --pro-kv --kv-quant q4 and q8")
    ap.add_argument("--ngram", metavar="FILE", help="Qwen4: the n-gram table (default: the .ngram_q4 file next to --nabi)")
    ap.add_argument("--warm", metavar="NAME", help="restore the Qwen4 repository prefix created with nabi warm")
    ap.add_argument("--qwen4-engine", metavar="PROGRAM", default=str(q4.ENGINE), help="from `make qwen4-cuda` (default %(default)s)")
    ap.add_argument("--drafts", choices=q4.SPEC, default="hybrid", help="Qwen4: up to three guesses per pass, from the model's own draft layer "
                    "and from copies of the text. They change the speed, not the replies (default hybrid)")
    ap.add_argument("--draft-model", metavar="FILE", help="small CUDA .nabi model with the same token IDs, up to three guesses per pass")
    ap.add_argument("--spec", action="store_true", help="speculative decoding by prompt lookup: the same replies, "
                                                        "faster where they repeat the conversation")
    ap.add_argument("--vram-target-gb", type=float,
                    help="hard limit of --backend cuda, without the CUDA context; 0 is off (defaults: v1 4.6, v3 7.2, v4 MoE 17)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1", help="default 127.0.0.1; network access needs an API key")
    ap.add_argument("--port", type=int, default=8080, help="0 picks a free one")
    ap.add_argument("--api-key", default=os.environ.get("NABI_API_KEY"),
                    help="ask for this bearer token (prefer NABI_API_KEY to keep the key out of the command line)")
    ap.add_argument("--cors-origin", action="append", default=[], metavar="ORIGIN", help="web origin that may send requests")
    ap.add_argument("--max-queue", type=int, default=16, help="requests that may wait (default 16)")
    ap.add_argument("--batch-scheduler", action="store_true",
                    help="decode several requests at a time and reuse the KV of common prompt prefixes")
    ap.add_argument("--batch-size", type=int, help="slots of --batch-scheduler, each with a KV cache of --kv-budget-mb "
                                                   "(default 4; 1 with --backend cuda, where each also holds the weights)")
    ap.add_argument("--ttft-ms", type=int, help="--batch-scheduler: target for the first token, orders the queue (default 250)")
    ap.add_argument("--metrics", action="store_true", help="print the address of /metrics, which is always served")
    ap.add_argument("--model-name", help="id in /v1/models (default: the file's name)")
    ap.add_argument("--temperature", type=float, help="defaults for requests that do not say (default: what the model's authors recommend)")
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--max-tokens", type=int, default=0, help="0: up to the end of the context")
    ap.add_argument("--no-think", action="store_true", help="thinking off unless a request asks for it")
    ap.add_argument("--verbose", action="store_true", help="log requests")
    a = ap.parse_args(argv)
    qwen4 = bool(a.nabi) and q4.is_v5(a.nabi)
    if a.warm is not None and (not qwen4 or a.kv == "fp32"):
        ap.error("--warm needs a Qwen4 v5 model with pro-q4 or pro-q8")
    recommended = q4.SAMPLING if qwen4 else nr.QWEN3_THINKING
    for k in ("temperature", "top_p", "top_k"):
        if getattr(a, k) is None:
            setattr(a, k, recommended[k])
    if not 0 <= a.temperature <= 2 or not 0 <= a.top_p <= 1 or not 0 <= a.top_k <= 1 << 31:
        ap.error("expected --temperature in [0, 2], --top-p in [0, 1] and a nonnegative --top-k up to 2^31")
    if not math.isfinite(a.mock_delay_ms) or a.mock_delay_ms < 0:
        ap.error("--mock-delay-ms must be finite and nonnegative")
    if a.max_queue < 0 or a.ctx < 0 or a.max_tokens < 0 or not 0 < a.kv_budget_mb < math.inf:
        ap.error("--max-queue, --ctx and --max-tokens must not be negative, --kv-budget-mb must be positive")
    if qwen4:
        other = ("batch_scheduler", "draft_model", "kv_vault_mount", "kv_vault_load", "kv_vault_save", "bitrip_kv", "hot_tokens", "spec", "pro_kv")
        if wrong := [k for k in other if getattr(a, k)]:
            ap.error(f"--{wrong[0].replace('_', '-')} is not available for Qwen4" + {"pro_kv": "; use --kv", "spec": "; see --drafts"}.get(wrong[0], ""))
    elif a.kv == "fp32" or a.kv and a.mock:
        ap.error("--kv fp32 is only for Qwen4; see --kv-dtype" if not a.mock else "--kv needs a real model")
    elif a.kv:
        a.pro_kv, a.kv_quant = True, a.kv.removeprefix("pro-")
    nr.validate_vault_args(ap, a)
    nr.validate_spec_args(ap, a)
    if a.batch_scheduler:
        if a.bitrip_kv or a.hot_tokens or a.kv_vault_mount or a.kv_vault_load or a.kv_vault_save:
            ap.error("--batch-scheduler cannot be combined with --bitrip-kv, --hot-tokens or --kv-vault-*")
        a.batch_size = (1 if a.backend == "cuda" else 4) if a.batch_size is None else a.batch_size
        a.ttft_ms = 250 if a.ttft_ms is None else a.ttft_ms
        if a.batch_size < 1 or a.ttft_ms < 1:
            ap.error("--batch-size and --ttft-ms must be positive")
    elif a.batch_size is not None or a.ttft_ms is not None:
        ap.error("--batch-size and --ttft-ms need --batch-scheduler")
    if not 0 <= (a.vram_target_gb or 0) < 1e9:
        ap.error("--vram-target-gb is out of range")
    try:
        check_listener(a.host, a.port, a.api_key)
    except ValueError as e:
        ap.error(str(e))
    return a


def main(argv=None):
    a = parse_args(argv)
    try:
        server = Server(open_backend(a), a.host, a.port, a.max_queue, a.api_key, a.cors_origin, a.verbose,
                        a.temperature, a.top_p, a.top_k, a.max_tokens, not a.no_think, a.ttft_ms or 250)
    except (nr.RunError, OSError, ValueError, KeyError) as e:
        sys.exit(f"error: {e if isinstance(e, (nr.RunError, OSError)) else f'{type(e).__name__}: {e}'}")
    gc.collect()
    gc.freeze()  # the vocabulary tables live for ever; keep the collector from scanning them
    host = f"[{a.host}]" if ":" in a.host else a.host
    print(f"{server.backend.model} ({server.backend.kind}) on http://{host}:{server.server_port}/v1, "
          f"context {server.backend.context}" + (f", {a.batch_size} slots" if a.batch_scheduler else ""), file=sys.stderr, flush=True)
    print(f"chat page on http://{host}:{server.server_port}/, Ollama API on http://{host}:{server.server_port}",
          file=sys.stderr, flush=True)
    if a.metrics:
        print(f"metrics on http://{host}:{server.server_port}/metrics", file=sys.stderr, flush=True)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: threading.Thread(target=server.shutdown).start())
    server.serve_forever(poll_interval=0.2)
    server.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

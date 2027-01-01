"""Native token-ID adapters. The parent runs one short-lived worker per pack and context."""

import http.client
import json
import math
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from nabi_qwen4 import VOCAB

EOS = (248044, 248046)  # Qwen4 end-of-text and end-of-turn


class NaBi:
    def __init__(self, lane, ctx):
        import qwen4_run as q

        self.spec = q.SPEC["hybrid" if lane["mode"] == "hybrid" else "off"]
        self.engine = q.Engine(SimpleNamespace(
            engine=lane["binary"], nabi=lane["weights"], ngram=lane["ngram"], kv=lane["kv"], max_seq=ctx,
            prewarm_ngram=True, keep_cached=True, rows=None))
        self.info = self.engine.info
        if self.info["max_seq"] != ctx or self.info["kv"] != lane["kv"]:
            raise ValueError("NaBi loaded a different context or KV format")

    def generate(self, ids, n, fixed, seed):
        r = self.engine.generate(ids, n, spec=self.spec, bench=fixed)
        return dict(ids=r["ids"], prompt_tokens=r["prompt"], tokens=r["tokens"], prefill_s=r["prefill_s"],
                    decode_s=r["wall_decode_s"], accepted=r["accepted"], drafted=r["drafted"])

    def close(self):
        self.engine.close()


class Llama:
    """Own an ephemeral loopback server. Never borrow a process left on a previous port."""

    def __init__(self, lane, ctx):
        self.ctx = ctx
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        alias = "bakeoff-" + secrets.token_hex(12)
        split = lane["mode"] == "split"
        args = ["-m", lane["weights"], "-c", str(ctx), "-np", "1", "--host", "127.0.0.1", "--port", str(self.port),
                "--alias", alias, "--fit", "on" if split else "off", "-fa", "on", "-ctk", lane["kv"], "-ctv", lane["kv"],
                "--cache-ram", "0", "-ctxcp", "0", "--no-ui", "--no-cache-prompt",
                "-lv", "4",  # llama.cpp logs the GPU layer count at trace verbosity
                "--no-context-shift", "--load-mode", "mmap"]
        if not split:
            args += ["-ngl", "99", "-ot", "per_layer_token_embd=CPU"]
        self.log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen([lane["binary"], *args], stdout=self.log, stderr=subprocess.STDOUT,
                                     env={k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")})
        try:
            while self.proc.poll() is None:
                try:
                    status, _ = self.http("/health")
                    if status == 200:
                        break
                except (OSError, http.client.HTTPException):
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError("llama-server stopped during startup")
            status, result = self.http("/v1/models")
            if status != 200 or result["data"][0]["id"] != alias or self.proc.poll() is not None:
                raise RuntimeError("wrong llama-server on loopback port")
            status, props = self.http("/props")
            if status != 200 or props["default_generation_settings"]["n_ctx"] != ctx or props["total_slots"] != 1:
                raise RuntimeError("llama-server changed the context or slot count")
            loaded = re.search(r"offloaded (\d+)/(\d+) layers to GPU", self.log_text())
            self.info = dict(offloaded=list(map(int, loaded.groups())) if loaded else None, fit=split,
                             build=props.get("build_info"), context=ctx, slots=1)
        except BaseException:
            self.close()
            raise

    def log_text(self):
        size = os.fstat(self.log.fileno()).st_size
        return os.pread(self.log.fileno(), 65536, max(0, size - 65536)).decode(errors="replace")

    def http(self, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2400 if body else 5)
        try:
            conn.request("POST" if body else "GET", path, json.dumps(body) if body else None,
                         {"Content-Type": "application/json"})
            with conn.getresponse() as r:
                return r.status, json.load(r)
        finally:
            conn.close()

    def generate(self, ids, n, fixed, seed):
        if self.proc.poll() is not None:
            raise RuntimeError("llama-server exited")
        status, r = self.http("/completion", dict(prompt=ids, n_predict=n, temperature=0, seed=seed, top_k=1,
                                                  repeat_penalty=1.0, ignore_eos=fixed, cache_prompt=False, return_tokens=True))
        if status != 200:
            raise RuntimeError(f"llama-server HTTP {status}: {str(r.get('error'))[:240]}")
        t = r["timings"]
        # With --no-context-shift llama.cpp sets "truncated" BEFORE checking n_predict
        # when the last requested token exactly fills the slot. Check both counters.
        if r.get("truncated") and not (len(ids) + n == self.ctx and len(ids) == r.get("tokens_evaluated") == t["prompt_n"]
                                       and n == r.get("tokens_predicted") == t["predicted_n"] == len(r["tokens"])):
            raise RuntimeError("llama-server truncated the request")
        if self.proc.poll() is not None:
            raise RuntimeError("llama-server exited")
        if t.get("cache_n") or t.get("draft_n"):
            raise RuntimeError("llama-server used prompt caching or draft tokens")
        return dict(ids=r["tokens"], prompt_tokens=t["prompt_n"], tokens=t["predicted_n"],
                    prefill_s=t["prompt_ms"] / 1000, decode_s=t["predicted_ms"] / 1000, stop=r.get("stop_type"))

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if sys.exc_info()[0] is not None:
            print(self.log_text(), file=sys.stderr)
        self.log.close()


class EXL3:
    def __init__(self, lane, ctx):
        import exllamav3 as ex
        import torch

        self.ex, self.torch, self.serial = ex, torch, 0
        config = ex.Config.from_directory(lane["weights"])
        self.model = ex.Model.from_config(config)
        bits = int(lane["kv"])
        options = {} if bits == 16 else dict(layer_type=ex.CacheLayer_quant, k_bits=bits, v_bits=bits)
        # Job reserves a position beyond max_new_tokens. The cache allocates whole 256-token pages.
        capacity = (ctx // 256 + 1) * 256
        cache = ex.Cache(self.model, max_num_tokens=capacity, max_batch_size=1, sysmem=False, **options)
        self.model.load(device="cuda:0")
        self.gen = ex.Generator(model=self.model, cache=cache, tokenizer=ex.Tokenizer.from_config(config),
                                max_batch_size=1, max_chunk_size=1024)
        self.info = dict(cache_capacity=capacity, max_chunk_size=1024, torch=torch.__version__, cuda=torch.version.cuda)

    def generate(self, ids, n, fixed, seed):
        self.serial += 1
        job = self.ex.Job(input_ids=self.torch.tensor([ids], dtype=self.torch.long), max_new_tokens=n,
                          sampler=self.ex.GreedySampler(), seed=seed, stop_conditions=[] if fixed else list(EOS),
                          cache_salt=str(self.serial))
        self.torch.cuda.synchronize()
        start = time.monotonic()
        self.gen.enqueue(job)
        first = None
        while self.gen.num_remaining_jobs():
            events = self.gen.iterate()
            if first is None and job.new_tokens > 0:
                first = time.monotonic()
            for r in events:
                if not r.get("eos"):
                    continue
                end = time.monotonic()
                if r["cached_tokens"] or first is None:
                    raise RuntimeError("EXL3 reused a prompt or produced no tokens")
                # The sequence includes the EOS token, which is omitted from the text events.
                out = job.sequences[0].sequence_ids.torch_slice(len(ids), None).flatten().tolist()
                return dict(ids=out, prompt_tokens=r["prompt_tokens"], tokens=r["new_tokens"],
                            prefill_s=first - start, decode_s=end - first, stop=r["eos_reason"])
        raise RuntimeError("EXL3 ended without a final event")

    def close(self):
        self.gen.close()
        self.model.unload()


ADAPTERS = {"nabi": NaBi, "llama.cpp": Llama, "exl3": EXL3}


def validate(r, prompt_len, n, fixed):
    if r["prompt_tokens"] != prompt_len:
        raise ValueError(f"prompt mismatch: expected {prompt_len}, got {r['prompt_tokens']} (cached or truncated?)")
    out = r["ids"]
    if (not isinstance(out, list) or len(out) != r["tokens"] or not 0 < len(out) <= n
            or any(type(i) is not int or not 0 <= i < VOCAB for i in out)):
        raise ValueError("invalid generated token count or ID")
    if len(out) != n and (fixed or out[-1] not in EOS and r.get("stop") != "eos"):
        raise ValueError(f"unexpected early stop at {len(out)} of {n} tokens")
    p, d = r["prefill_s"], r["decode_s"]
    if not math.isfinite(p) or not math.isfinite(d) or p <= 0 or d < 0 or (len(out) > 1 and not d):
        raise ValueError("invalid engine timings")


def run(lane, ctx, prompts, tokens, fixed, repeats, seed, warmup):
    started = time.monotonic()
    with closing(ADAPTERS[lane["engine"]](lane, ctx)) as engine:
        loaded = time.monotonic()
        if lane["engine"] == "llama.cpp" and lane["mode"] != "split":
            layers = engine.info["offloaded"]
            if not layers or not layers[0] or layers[0] != layers[1]:
                raise RuntimeError("llama.cpp did not confirm all layers on the GPU")
        if warmup:
            prefix = prompts[0][:128]
            validate(engine.generate(prefix, 16, True, seed), len(prefix), 16, True)
        samples = []
        for ids in prompts:
            for _ in range(repeats):
                begin = time.monotonic()
                r = engine.generate(ids, tokens, fixed, seed)
                r.update(begin=begin, end=time.monotonic())
                validate(r, len(ids), tokens, fixed)
                samples.append(r)
        return dict(info=engine.info, load_s=loaded - started, samples=samples)


if __name__ == "__main__":
    # Loading EXL3 initializes CUDA, and an OOM can kill a native process. Never reuse this worker.
    result = run(**json.loads(Path(sys.argv[1]).read_text()))
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False))

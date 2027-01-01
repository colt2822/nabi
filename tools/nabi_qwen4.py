"""Qwen4-35B-A3B for tools/nabi_serve.py: its chat format, its tool calls and the engine process. Standard library only.

The model (.nabi version 5) runs in build/nabi_qwen4_cuda, which src/nabi_qwen4_cuda.cu describes. A server uses its commands
match, open, step, pick and keep: the engine keeps the state of the conversation, so a prompt that goes on where the last one
stopped, or that shares its first messages, only pays for what is new. Tokens are chosen on the card. No logits come to the host;
a grammar or a penalty goes to the card instead.

The chat format is that of encoding_qwen4.py next to the original weights. Unlike Qwen3, every prompt starts with the reasoning
effort, reasoning of earlier turns stays in the prompt if the client sends it, and a tool call is

    <tool_call>
    <function=NAME>
    <parameter=KEY>
    VALUE
    </parameter>
    </function>
    </tool_call>

where VALUE is the bare text of a string and JSON for everything else.
"""
import ctypes as C
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path

import nabi_grammar as ng

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "build" / "nabi_qwen4_cuda"
VOCAB, POSITIONS = 248320, 1048576  # the positions the model declares
SPEC = {"off": 0, "hybrid": 3}
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20)  # generation_config.json
KV = ("pro-q4", "pro-q8", "fp32")
THINK, END_THINK, CALL, END_CALL = "<think>", "</think>", "<tool_call>", "</tool_call>"
EFFORTS = {"none": "off", "off": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}


def is_v5(path):
    try:
        with open(path, "rb") as f:
            return f.read(12) == b"NABIBIN1\x05\0\0\0"
    except OSError:
        return False


def sidecar(path):
    """The n-gram table next to a v5 file. The 65/35 model uses the table of the 25/75 one, under its name."""
    path = Path(path)
    same = path.with_suffix(".ngram_q4")
    tables = sorted(path.parent.glob("*.ngram_q4"))
    return tables[0] if not same.is_file() and len(tables) == 1 else same


# ---- chat format -----------------------------------------------------------------------------------------------------------

def dump(x):
    return json.dumps(x, ensure_ascii=False)


def in_order(messages):
    """Results of one round of tool calls in the order of the calls, if every one of them names its call."""
    out, run, ids = [], [], []

    def flush():
        known = all(m.get("call_id") in ids for m in run)
        out.extend(sorted(run, key=lambda m: ids.index(m["call_id"])) if known else run)
        run.clear()
    for m in messages:
        if m["role"] == "tool":
            run.append(m)
            continue
        flush()
        if m["role"] == "assistant":
            ids = [i for i in m.get("call_ids", ()) if i is not None]
        out.append(m)
    flush()
    return out


def render(messages, tools, effort):
    """[(text, trusted)] of nabi_serve's messages. Only trusted text can produce control tokens. effort: off, low, high or xhigh."""
    out = []
    say = lambda text, trusted=True: out.append((text, trusted))
    say(f"<|im_start|>system\nReasoning effort is set to {effort}.")
    if tools:
        say("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
        for tool in tools:
            say(dump(tool if tool.get("type") == "function" else {"type": "function", "function": tool["function"]}) + "\n", False)
        say("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            f"{CALL}\n<function={{function-name}}>\n<parameter={{parameter-name}}>\n{{parameter-value}}\n</parameter>\n</function>\n{END_CALL}")
    say("<|im_end|>\n")
    for m in in_order(messages):
        role = m["role"]
        say(f"<|im_start|>{role}\n")
        if role != "assistant":
            say(m["content"], False)
            say("\n<|im_end|>\n" if role == "tool" else "<|im_end|>\n")
            continue
        say(THINK)
        say((m["reasoning"] or "").strip(), False)
        say(END_THINK)
        say(m["content"].strip(), False)
        for name, arguments in m["calls"]:
            say(f"{CALL}\n")
            say(f"<function={name}>\n" + "".join(f"<parameter={k}>\n{v if isinstance(v, str) else dump(v)}\n</parameter>\n"
                                                 for k, v in json.loads(arguments).items()) + "</function>\n", False)
            say(END_CALL)
        say("<|im_end|>\n")
    say(f"<|im_start|>assistant\n{THINK}" + (END_THINK if effort == "off" else ""))
    return out


# ---- tool calls ------------------------------------------------------------------------------------------------------------

CLOSE = "\n</parameter>\n"
TEXT_KEYS = ("pattern", "minLength", "maxLength", "format")


def raw_rules():
    """Any text up to and with the first CLOSE. Rule raw-N has seen N characters of it; only its first one can start it anew."""
    out = []
    for n, c in enumerate(CLOSE):
        name, then = f"raw-{n}" if n else "raw", f" raw-{n + 1}" if n + 1 < len(CLOSE) else ""
        again = ' | "\\n" raw-1' if c != "\n" else ""
        out.append(f"{name} ::= {ng.literal(c).replace(chr(92) + 'u000a', chr(92) + 'n')}{then}{again} | [^\\n{'' if c == chr(10) else c}] raw")
    return "\n".join(out) + "\n"


def choices(compiler, schema):
    """The values of an enum or const, or None. Follows $ref."""
    for _ in range(20):
        if not (isinstance(schema, dict) and "$ref" in schema):
            break
        schema = compiler.resolve(schema["$ref"])
    if not isinstance(schema, dict) or not ("enum" in schema or "const" in schema):
        return None
    values = [schema["const"]] if "const" in schema else schema["enum"]
    if not isinstance(values, list) or not values:
        raise ng.SchemaError("enum: not a list of values")
    return values


def object_schema(function):
    """(compiler, properties, required) of the parameters. properties is None if any key is possible."""
    schema = function.get("parameters") or {"type": "object", "properties": {}}
    c = ng.SchemaCompiler(schema, bool(function.get("strict")))
    for _ in range(20):
        if "$ref" in schema:
            schema = c.resolve(schema["$ref"])
        elif "allOf" in schema:
            schema = c.merge(schema, "")
    if "type" in schema and c.kinds(schema) != {"object"}:
        raise ng.SchemaError(f"the parameters of {function['name']} are not an object")
    for key in ("anyOf", "oneOf", "not", "if", "patternProperties"):
        if key in schema:
            c.drop("", key)
    properties, required = schema.get("properties", {}), schema.get("required", [])
    if not isinstance(properties, dict) or not isinstance(required, list) or not all(isinstance(k, str) for k in required):
        raise ng.SchemaError(f"the parameters of {function['name']} have bad properties or required")
    properties = {**properties, **{k: True for k in required if k not in properties}}
    if any(not k or set(k) & set(">\n") for k in properties):
        raise ng.SchemaError(f"a parameter name of {function['name']} cannot be written in Qwen4's format")
    anything = not properties and schema.get("additionalProperties", "parameters" in function) is not False
    return c, None if anything else properties, required


def tools_to_gbnf(tools, parallel=True, opened=False):
    """nabi_grammar.tools_to_gbnf() for this format. Properties come in the order of the schema."""
    calls, rules, relaxed = [], [], []
    for i, tool in enumerate(tools):
        f = tool["function"]
        try:
            c, properties, required = object_schema(f)
            body = [ng.literal(f"<function={f['name']}>\n")]
            if properties is None:
                body.append('("<parameter=" [^>\\n]+ ">\\n" raw)*')
            for j, (key, schema) in enumerate((properties or {}).items()):
                values, kinds = choices(c, schema), c.kinds(schema)
                if values is not None:
                    texts = [v if isinstance(v, str) else ng.dumps(v) for v in values]
                    value = "(" + " | ".join(map(ng.literal, texts)) + f") {ng.literal(CLOSE)}"
                elif "string" in kinds:
                    value = "raw"
                    if isinstance(schema, dict):
                        for k in TEXT_KEYS:
                            if k in schema:
                                c.drop(f"/properties/{key}", k)
                        if kinds != {"string"}:  # the text may be JSON of another type, which is not checked
                            c.drop(f"/properties/{key}", "types next to string")
                else:
                    sub = ng.SchemaCompiler(c.schema, c.strict)  # $ref starts at the parameters
                    rules.append(ng.prefix_rules(sub.text(sub.visit(schema, f"/properties/{key}")), f"t{i}-{j}-"))
                    c.relaxed += sub.relaxed
                    value = f"t{i}-{j}-root {ng.literal(CLOSE)}"
                item = f"{ng.literal(f'<parameter={key}>' + chr(10))} {value}"
                body.append(item if key in required else f"({item})?")
        except (RecursionError, TypeError, AttributeError) as e:
            raise ng.SchemaError(f"malformed parameters of {f['name']}: {e}") from None
        relaxed += [f"{f['name']}{x}" for x in c.relaxed]
        rules.append(f"t{i} ::= {' '.join(body)}\n")
        calls.append(f"t{i}")
    body = f'"\\n" ({" | ".join(calls)}) "</function>\\n{END_CALL}"'
    root = body if opened else f'"{CALL}" {body}' + (f' ("{CALL}" {body})*' if parallel else "")
    return f"root ::= {root}\n" + "".join(rules) + raw_rules(), relaxed


def value_of(text, schema, compiler):
    """A parameter as the schema means it: the text of a string, otherwise JSON."""
    try:
        value = json.loads(text)
    except ValueError:
        return text
    if schema is None:
        return value
    values = choices(compiler, schema)
    if values is not None:
        return text if text in [v for v in values if isinstance(v, str)] else value
    kinds = compiler.kinds(schema)
    if "string" not in kinds or not isinstance(value, str) and kinds != {"string"} and any(ng.has_type(value, t) for t in kinds):
        return value
    return text


class CallParser:
    """Reads what follows <tool_call>: (name, arguments as JSON, characters read), or None while it is incomplete."""
    HEAD = re.compile(r"\s*<function=([^>\n]+)>\n")
    PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n(.*?)\n</parameter>\n", re.S)
    END = re.compile(r"\s*</function>\s*</tool_call>")

    def __init__(self, tools):
        self.functions = {t["function"]["name"]: t["function"] for t in tools}

    def __call__(self, text):
        m = self.HEAD.match(text)
        if not m:
            return None
        name, arguments = m[1], {}
        compiler, properties = None, None
        if name in self.functions:
            compiler, properties, _ = object_schema(dict(self.functions[name], strict=False))
        at = m.end()
        while p := self.PARAMETER.match(text, at):
            arguments[p[1]] = value_of(p[2], (properties or {}).get(p[1]), compiler)
            at = p.end()
        end = self.END.match(text, at)
        return (name, dump(arguments), end.end()) if end else None


# ---- engine ----------------------------------------------------------------------------------------------------------------

class EngineError(Exception):
    pass


def find_cublas():
    """The directory of pip's nvidia-cublas-cu12, or None. The engine finds the cuBLAS of a toolkit by itself."""
    for base in sys.path:
        if base and (Path(base) / "nvidia" / "cublas" / "lib" / "libcublas.so.12").is_file():
            return str(Path(base) / "nvidia" / "cublas" / "lib")
    return None


class Engine:
    """build/nabi_qwen4_cuda as a child process. It answers every line with a line of JSON; its messages go to our stderr."""

    def __init__(self, nabi, ngram=None, program=ENGINE, kv="pro-q4", max_seq=None, prewarm=True, env=None, drafts=True, warm=None):
        if not Path(program).is_file():
            raise EngineError(f"{program} is not built; see docs/QWEN4_NABI_V5.md")
        ngram = Path(ngram or sidecar(nabi))
        if not ngram.is_file():
            raise EngineError(f"{ngram}: the n-gram table of the model is missing")
        self.command = [str(program), "--nabi", str(nabi), "--ngram", str(ngram), "--kv", kv, "--prewarm-ngram", str(int(prewarm)),
                        *(["--max-seq", str(max_seq)] if max_seq else []), *([] if drafts else ["--drafts", "0"])]
        # /dev/shm: prompts, and with a grammar a list of token ids per token
        self.work = tempfile.TemporaryDirectory(prefix="nabi-qwen4-", dir="/dev/shm" if os.access("/dev/shm", os.W_OK) else None)
        self.prompt, self.row, self.edit = (os.path.join(self.work.name, name) for name in ("prompt.u32", "logits.f32", "edit"))
        self.p, self.env = None, dict(os.environ if env is None else env)
        self.env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        self.env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        if "NABI_CUBLAS" not in self.env and (cublas := find_cublas()):
            self.env["NABI_CUBLAS"] = cublas
        # Pin the verified inode for restarts even if the name is replaced or removed.
        self.warm_fd, self.prefix = None, []
        try:
            if warm:
                stream, self.prefix_size = warm
                self.warm_fd = os.dup(stream.fileno())
            self.start()
        except BaseException:
            self.close()
            raise

    def start(self):
        self.stop()
        fds = () if self.warm_fd is None else (self.warm_fd,)
        self.p = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=self.env, pass_fds=fds)
        try:
            self.info = self.read()
            if fds:
                loaded = self("warm-load", self.prompt, f"/proc/self/fd/{self.warm_fd}")
                if loaded.get("cached") != self.prefix_size or os.path.getsize(self.prompt) != self.prefix_size * 4:
                    raise EngineError("the restored prefix does not match the warm snapshot")
                ids = array("I")
                with open(self.prompt, "rb") as f:
                    ids.fromfile(f, self.prefix_size)
                self.prefix = ids.tolist()
        except BaseException:
            self.stop()
            raise

    def alive(self):
        return self.p is not None and self.p.poll() is None

    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise EngineError(f"the Qwen4 engine stopped with code {self.p.wait()}")
        return json.loads(line.replace("nan", "NaN").replace("inf", "Infinity"))

    def __call__(self, *words):
        try:
            self.p.stdin.write(" ".join(map(str, words)) + "\n")
            self.p.stdin.flush()
        except (BrokenPipeError, ValueError):
            raise EngineError(f"the Qwen4 engine stopped with code {self.p.wait()}") from None
        return self.read()

    def write(self, ids):
        with open(self.prompt, "wb") as f:
            array("I", ids).tofile(f)

    def match(self, ids):
        """Tokens of this prompt that the engine would not have to read again."""
        self.write(ids)
        return self("match", self.prompt)["cached"]

    def open(self, ids, cuts=(), logits=None):
        self.write(ids)
        return self.answer(self("open", self.prompt, self.row if logits is not None else "-", *cuts), logits)

    def save_warm(self, ids, path):
        if "\n" in str(path) or "\r" in str(path):
            raise EngineError("a warm snapshot path cannot contain a newline")
        self.open(ids)
        if self("warm-save", path).get("cached") != len(ids):
            raise EngineError("the engine did not save the complete warm prefix")

    def next(self, token, logits=None):
        return self.answer(self("next", token, self.row if logits is not None else "-"), logits)

    def sampler(self, temperature, top_k, top_p, seed):
        """For step() and pick(). The engine draws by seed and position, so a seed gives the same text with and without drafts."""
        self("sampler", repr(float(temperature)), min(top_k, VOCAB), repr(float(top_p)), seed)

    def write_edit(self, bias=None, mask=None):
        """bias: {token: what to add to its logit}; mask: a nabi_grammar.Mask, sent as the shorter of its two lists. Returns the
        word for a command."""
        if not bias and mask is None:
            return "-"
        kind, ids = (0, array("I")) if mask is None else (1, mask.allowed) if 2 * len(mask) <= VOCAB else (2, mask.refused(VOCAB))
        with open(self.edit, "wb") as f:
            f.write(struct.pack("<III", len(bias or ()), kind, len(ids)) + b"".join(struct.pack("<If", i, x) for i, x in (bias or {}).items()))
            ids.tofile(f)
        return self.edit

    def step(self, token, keep, spec=3, edit="-"):
        """Feeds `token`, the last of the `keep` tokens that were right of the last answer. Answers with 1 to 4 tokens."""
        return self("step", token, keep, spec, edit)

    def pick(self, keep, attempt=0, edit="-"):
        """Another choice for the token after the first `keep` ones of the last answer."""
        return self("pick", keep, attempt, edit)["tokens"][-1]

    def keep(self, count):
        self("keep", count)

    def answer(self, r, logits):
        """logits: c_float array to fill. Without it the engine's own choice, the most likely token, is all there is."""
        if logits is not None:
            with open(self.row, "rb") as f:
                if f.readinto(logits) != C.sizeof(logits):
                    raise EngineError("the Qwen4 engine wrote a short row of logits")
        return r

    def bench(self, ids, tokens, spec=3):
        self.write(ids)
        return self("bench", tokens, 1, spec, self.prompt)

    def stop(self):
        if self.p is not None:
            try:
                self.p.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.p.wait(20)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
            self.p.stdout.close()
            self.p = None

    def close(self):
        self.stop()
        if self.warm_fd is not None:
            os.close(self.warm_fd)
            self.warm_fd = None
        self.work.cleanup()

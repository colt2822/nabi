"""The Qwen4 HumanEval protocol. Only the explicitly requested grader executes answers."""

import gzip
import hashlib
import json
import re
import secrets
import subprocess
import tempfile

CONTEXT, LIMIT = 4096, 2048
# openai/human-eval b9453e8f, normalized for JSON whitespace and gzip metadata.
DATASET = "62eeaa082ca375405caa318234d2eadb3536c69ab5a5cbf7a70138aac686645c"
ASK = ("Complete the following Python function. Reply with only the complete function, "
       "including any imports it needs, in one ```python code block.\n\n```python\n%s\n```")


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    canonical = json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != DATASET:
        raise ValueError("HumanEval data differs from OpenAI's 164 problems (see docs/BAKEOFF.md)")
    return tasks


def prompt(task):
    # Same one-turn, thinking-off template as qwen4_run.chat_ids().
    user = ASK % task["prompt"].rstrip()
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think></think>"


def program(task, answer):
    """Keep imports and helpers from the prompt. Accept a full definition or a continuation."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", answer, re.S | re.I)
    definition = re.compile(rf"^\s*(?:async\s+)?def\s+{re.escape(task['entry_point'])}\b", re.M)
    code = next((b for b in blocks if definition.search(b)), blocks[-1] if blocks else answer)
    return task["prompt"] + ("\n\n" if definition.search(code) else "") + code


# Linux x86-64, system Python. No mounts of the working tree, host /tmp, home, network or GPU.
# Fail closed when user namespaces are disabled. Run even this on a disposable evaluation host.
SANDBOX = [
    "bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent", "--new-session",
    "--cap-drop", "ALL", "--clearenv", "--ro-bind", "/usr/bin/python3", "/usr/bin/python3",
    "--ro-bind", "/usr/lib", "/usr/lib", "--symlink", "usr/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
    "--dev", "/dev", "--size", "16777216", "--tmpfs", "/tmp", "--chdir", "/tmp",
    "--", "/usr/bin/python3", "-ISB", "-c", """
import resource as r, sys
for kind, n in [(r.RLIMIT_CPU, 12), (r.RLIMIT_AS, 1 << 30), (r.RLIMIT_FSIZE, 1 << 20),
                (r.RLIMIT_CORE, 0), (r.RLIMIT_NPROC, 1), (r.RLIMIT_NOFILE, 32)]:
    r.setrlimit(kind, (n, n))
print("ready", flush=True)
exec(sys.stdin.buffer.read(), {"__name__": "__main__"})
"""]


def grade(task, answer, timeout=15):
    # A successful exit alone (e.g. sys.exit(0)) does not mean check() completed.
    mark = secrets.token_hex(16)
    src = f"{program(task, answer)}\n\n{task['test']}\n\ncheck({task['entry_point']})\nprint('\\n{mark}')\n"
    with tempfile.TemporaryFile() as out:
        try:
            r = subprocess.run(SANDBOX, input=src.encode(), stdout=out, stderr=subprocess.DEVNULL,
                               timeout=timeout, env={"PATH": "/usr/bin:/bin"})
        except subprocess.TimeoutExpired:
            return "timeout"
        out.seek(0)
        if out.readline(16) != b"ready\n":
            raise ValueError("HumanEval sandbox did not start. Check bubblewrap and user namespaces.")
        ok = r.returncode == 0 and out.read(1 << 20).rstrip().endswith(mark.encode())
        return "pass" if ok else "fail"


def check_sandbox():
    task = dict(prompt="def echo(n):\n", entry_point="echo", test="def check(f): assert f(8) == 8")
    if grade(task, "    return n") != "pass" or grade(task, "    return 0") != "fail":
        raise ValueError("HumanEval isolation self-test failed. Check bubblewrap and user namespaces or grade offline.")

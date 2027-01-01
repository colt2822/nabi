"""Generate client settings offline or verify them against NaBi's OpenAI API."""

import http.client
import json
import os
import re
import urllib.parse
from pathlib import Path

from nabi_pull import UxError, canonical, say

CLIENTS = ("cursor", "cline", "aider", "openclaw")
LOCAL = ("localhost", "127.0.0.1", "::1")
DEFAULT_URL = "http://127.0.0.1:8080/v1"
TIMEOUT = 600  # allow time for a cold, long prefill


def add_options(p):
    p.add_argument("client", choices=CLIENTS)
    p.add_argument("--base-url", default=DEFAULT_URL, help="OpenAI base URL (default %(default)s)")
    p.add_argument("--model", help="model ID (offline default qwen4-35b:2.9bit)")
    p.add_argument("--ctx", type=int, help="client context in tokens (offline default 32768)")
    p.add_argument("--check", action="store_true", help="discover model and context, then test a chat request")
    p.add_argument("--check-tools", action="store_true", help="also check a function call and return a fixed tool result")
    p.add_argument("--key-env", metavar="NAME", help="name of the API key variable for checks (loopback default NABI_API_KEY)")
    p.add_argument("--json", action="store_true", help="JSON, including for UI fields and Aider")
    p.add_argument("--output", "-o", type=Path, help="create a new file instead of printing the settings")


def base_url(value):
    try:
        u = urllib.parse.urlsplit(value)
        if (u.scheme in ("http", "https") and u.hostname and u.port != 0 and u.username is None
                and not re.search(r"[\s\\?#{}$\x00-\x1f\x7f]", value) and not u.netloc.endswith(":")
                and (not u.netloc.startswith("[") or re.fullmatch(r"\[[^\]]+\](?::\d+)?", u.netloc))
                and not u.path.rstrip("/").endswith(("/models", "/completions", "/v1/v1"))):
            path = u.path.rstrip("/").removesuffix("/v1") + "/v1"
            return f"{u.scheme}://{u.netloc}{path}", u.hostname in LOCAL
    except ValueError:
        pass
    raise UxError("Invalid OpenAI base URL.", "Use an http(s) server URL without credentials, query or fragment, e.g. " + DEFAULT_URL)


def request(url, path, key, body=None):
    """One request, without redirects or credentials in errors."""
    u = urllib.parse.urlsplit(url)
    connect = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = connect(u.hostname, u.port, timeout=TIMEOUT if body else 10)
    headers = {"Content-Type": "application/json"}
    if key:
        if not key.isascii() or not key.isprintable():
            raise UxError("Invalid bearer token.", "Check the API key environment variable.")
        headers["Authorization"] = "Bearer " + key
    try:
        conn.request("POST" if body else "GET", u.path + path, json.dumps(body) if body else None, headers)
        with conn.getresponse() as r:
            if r.status != 200:
                raise UxError(f"{path} returned HTTP {r.status}.", "Check the base URL, server log and --key-env.")
            answer = json.loads(r.read(1024 * 1024))
            if not isinstance(answer, dict):
                raise ValueError()
            return answer
    except (OSError, http.client.HTTPException, ValueError, RecursionError) as e:
        raise UxError(f"Cannot read {path} ({type(e).__name__}).", "Start nabi serve and check --base-url.") from None
    finally:
        conn.close()


def probe(url, key, model, tools):
    """Check the same Chat Completions protocol used by all four configurations."""
    messages = [{"role": "user", "content": "Call nabi_ping once." if tools else "Reply with OK."}]

    def chat(**extra):
        body = dict(model=model, messages=messages, max_tokens=128, temperature=0, reasoning_effort="none", **extra)
        result = request(url, "/chat/completions", key, body)
        if result["model"] != model:
            raise ValueError()
        choice = result["choices"][0]
        if choice["message"]["role"] != "assistant":
            raise ValueError()
        return choice

    if tools:
        ping = dict(name="nabi_ping", parameters=dict(type="object", properties={}, additionalProperties=False))
        choice = chat(tools=[dict(type="function", function=ping)], tool_choice="required", parallel_tool_calls=False)
        msg = choice["message"]
        call, = msg["tool_calls"]
        if (choice["finish_reason"] != "tool_calls" or call["type"] != "function"
                or not isinstance(call["id"], str) or not call["id"].strip()
                or call["function"]["name"] != "nabi_ping" or json.loads(call["function"]["arguments"]) != {}):
            raise ValueError()
        messages.extend([msg, dict(role="tool", tool_call_id=call["id"], content="OK")])
    msg = chat()["message"]
    if msg.get("tool_calls") or not isinstance(msg["content"], str) or not msg["content"].strip():
        raise ValueError()


def settings(client, url, model, ctx, secret):
    """Cursor and Cline have UI fields. Aider and OpenClaw accept config files."""
    key = f"enter the key from {secret}" if secret else "nabi-local"
    limit = min(4096, ctx // 4)
    if client == "cursor":
        return {"OpenAI API Key": key, "Override OpenAI Base URL": url, "Add Model": model}
    if client == "cline":
        return {"API Provider": "OpenAI Compatible", "Base URL": url, "API Key": key, "Model ID": model,
                "Context Window": ctx, "Max Output Tokens": limit, "Supports Images": False}
    if client == "aider":
        config = {"model": "openai/" + model, "openai-api-base": url, "timeout": TIMEOUT}
        if not secret:
            config["openai-api-key"] = key
        return config
    provider = dict(api="openai-completions", baseUrl=url, apiKey=("${" + secret + "}") if secret else key,
                    timeoutSeconds=TIMEOUT, models=[dict(id=model, name=model, reasoning=False, input=["text"],
                                                         contextWindow=ctx, maxTokens=limit)])
    return dict(models=dict(mode="merge", providers=dict(nabi=provider)),
                agents=dict(defaults=dict(model=dict(primary="nabi/" + model), timeoutSeconds=TIMEOUT)))


def cmd_setup(a):
    url, local = base_url(a.base_url)
    checking = a.check or a.check_tools
    if a.key_env and not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", a.key_env):
        raise UxError("Invalid --key-env.", "Supply a variable name, never the API key itself.")
    secret = a.key_env or ("NABI_API_KEY" if not local or os.getenv("NABI_API_KEY") else None)
    model = canonical(a.model)
    ctx = a.ctx
    if checking:
        # A custom URL must not receive an ambient credential by accident.
        key = os.getenv(secret) if secret and (local or a.key_env) else None
        if a.key_env and not key:
            raise UxError(f"{a.key_env} is empty.", "Set it in the environment of the setup command.")
        if key and not local and not url.startswith("https://"):
            raise UxError("Refusing to send a key over remote HTTP.", "Use HTTPS or a local port forward.")
        try:
            rows = request(url, "/models", key)["data"]
            entry, = [row for row in rows if model is None or row["id"] == model]
            model, served = entry["id"], entry["meta"]["n_ctx"]
            if type(served) is not int or served < 64:
                raise ValueError()
        except (ValueError, KeyError, TypeError) as e:
            raise UxError("Expected one matching NaBi model and its context in /v1/models.",
                          "Check --model against the server's advertised id.") from e
        if ctx is None:
            ctx = served
        elif ctx > served:
            raise UxError(f"The server has only {served} positions.", "Reduce --ctx or restart nabi serve with a larger context.")
    elif model is None:
        model = canonical("qwen4-35b")
    ctx = 32768 if ctx is None else ctx
    if not isinstance(model, str) or not re.fullmatch(r"[\w][\w./:-]*", model):
        raise UxError("Invalid model ID.", "Use the id in /v1/models.")
    if ctx < 64 or model.startswith("qwen4-35b:") and ctx > 524288:
        raise UxError("Context is outside the supported range.", "Match --ctx to the server (64 to 524288 for Qwen4).")
    if checking:
        try:
            probe(url, key, model, a.check_tools)
        except (ValueError, KeyError, IndexError, TypeError, RecursionError) as e:
            raise UxError("The server failed the chat or tool check.", "Check the model, chat format and server logs.") from e
        what = "chat and tool round trip" if a.check_tools else "chat"
        say(f"Verified {what} at {url} for {model} ({served} positions).")
    if a.client == "cursor":
        say("Cursor Settings > Models. Hosted requests need a reachable, authenticated HTTPS URL. Loopback only tests NaBi here.")
    elif a.client == "aider" and secret:
        say(f"Set OPENAI_API_KEY from {secret} in Aider's environment.")
    config = settings(a.client, url, model, ctx, secret)
    if a.json or a.client == "openclaw":
        text = json.dumps(config, indent=2)
    elif a.client == "aider":
        text = "\n".join(f"{k}: {json.dumps(v)}" for k, v in config.items())
    else:
        text = "\n".join(f"{k}: {v}" for k, v in config.items())
    if a.output:
        try:
            with a.output.open("x", encoding="utf-8") as f:
                print(text, file=f)
        except OSError as e:
            raise UxError(f"Cannot create {a.output} ({e.strerror}).", "Choose an unused path in a writable directory.") from e
    else:
        print(text)
    return 0

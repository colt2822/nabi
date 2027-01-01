# Connect a coding client to NaBi

Start one server and leave it running. For the Qwen4 build and model, follow
[the 4090 quickstart](../README.md#run-qwen4-on-one-gpu). For a connectivity
test without a download, use `./bin/nabi serve --mock`. The mock has a smaller
context and canned answers.

```bash
./bin/nabi serve qwen4-35b --ctx 524288 --no-think
```

In another terminal, choose one command.

```bash
./bin/nabi setup cline --check-tools
./bin/nabi setup aider --check --output nabi.aider.yml
./bin/nabi setup openclaw --check-tools --output nabi.openclaw.json
./bin/nabi setup cursor --base-url https://your-gateway.example/v1 --key-env NABI_API_KEY --check-tools
```

By default `setup` just prints settings. It never edits client profiles.
`--output FILE` creates a **new** file and refuses to replace an existing one.
`--json` emits JSON, including for the two lists of UI fields. Status messages go
to stderr. The default URL is `http://127.0.0.1:8080/v1`. A server root also
works. Include any reverse proxy prefix before `/v1`.

| Mode | How the settings are chosen |
|---|---|
| Offline | Defaults to `qwen4-35b:2.9bit` and 32,768 positions. Pass `--model` and `--ctx` to match your server. Catalog names resolve just as in `nabi serve`. |
| `--check` | Reads the ID and `meta.n_ctx` from `GET /v1/models`, then sends a short `POST /v1/chat/completions`. An explicit ID must match. An explicit window may be smaller. |
| `--check-tools` | Also requires a structured call and sends back a fixed result. The check never executes a proposed tool. |

The check runs **from the machine running the command**. It verifies NaBi's
API, including the tool exchange below when requested. A client behind a
different proxy, in a container or on a hosted backend needs its own route
to the server. A larger client setting cannot allocate more server memory.
Leave room in the context for system instructions, tools and the reply.

## Credentials

On unauthenticated loopback, `nabi-local` satisfies clients that require a
nonempty API key. If you set `NABI_API_KEY` when starting NaBi, set it in the
setup shell too. The generated settings never contain its value. UI fields
tell you where to enter it, Aider uses `OPENAI_API_KEY` and OpenClaw gets an
environment reference.

For a remote endpoint use a trusted, authenticated HTTPS gateway or forward
the port to loopback. A remote check sends a key only with an explicit
`--key-env NAME`. Pass the environment variable **name**. Never paste a
secret into the URL or command line. Remote configurations assume
`NABI_API_KEY` unless you select another name. Keep secrets out of Git.

## Cursor

In **Cursor Settings → Models**, enable your own OpenAI key, enter the three
printed fields, add the exact model ID and select it for chat. The output
is a checklist for the UI. Cursor's [base URL override](https://forum.cursor.com/t/add-an-option-to-add-local-model-in-the-same-machine-or-lan-with-just-the-ip-and-http/148311)
can route through its servers, which cannot reach a laptop's loopback
address. Use an authenticated HTTPS endpoint reachable from that backend
and check your organization's data policy. Never publish an open NaBi port.
The override applies to chat and agent requests that use your OpenAI key
and can affect other OpenAI models. Subscription models and
[Tab completion](https://cursor.com/docs/settings/api-keys) still use Cursor's backend.

## Cline

Select [OpenAI Compatible](https://docs.cline.bot/provider-config/openai-compatible)
in Cline settings. Copy **Base URL**, **API Key** and **Model ID**. Under
Model Configuration use **Context Window** and **Max Output Tokens** from
the output, with image input off. If Plan and Act use separate providers,
set both. For coding start with at least 32K when the server can hold it.
Check the URL from the machine that hosts the extension.

The same fields also work with Cline CLI 3.0.77. For an **unprotected
loopback server only**, the default settings correspond to this command.
It updates Cline's selected provider. For a real key, use its interactive
settings so the value stays out of command history.

```bash
cline auth --provider openai-compatible --baseurl http://127.0.0.1:8080/v1 \
  --modelid qwen4-35b:2.9bit --apikey nabi-local
```

## Aider

```bash
# Only for a key-protected endpoint, in the same shell as Aider
export OPENAI_API_KEY="$NABI_API_KEY"
aider --config nabi.aider.yml
```

For an unprotected server run just the `aider` line. The
[YAML file](https://aider.chat/docs/config/aider_conf.html) sets the
[`openai/` provider prefix](https://aider.chat/docs/llms/openai-compat.html),
API base and a 600-second timeout. You can merge these settings into
`.aider.conf.yml`. Aider may warn about unknown prices or context limits for
custom models. Its model metadata is separate from the server's allocation.

## OpenClaw

Merge the JSON into `~/.openclaw/openclaw.json`, preserving other providers
and agent settings. The fragment sets `agents.defaults.model.primary` to
`nabi/<served-id>`. If you use a model allowlist, add that ID too. Make
sure the gateway process can read any referenced key. Run
`openclaw config validate` and `openclaw models list --provider nabi` before
starting a fresh session. To test from OpenClaw itself, use
`openclaw models status --probe --probe-provider nabi --probe-timeout 120000`.

The [custom provider](https://docs.openclaw.ai/gateway/config-tools/custom-providers)
uses `openai-completions` and a base ending in `/v1`. Its
[request and agent timeouts](https://docs.openclaw.ai/concepts/model-providers/custom-providers)
are both 600 seconds to accommodate long prefills. The native Ollama provider
speaks a different protocol and takes a server root without `/v1`.

## What the tool check verifies

A successful exchange looks like this, abbreviated with an example call ID.

```json
{"role":"assistant","content":null,"tool_calls":[{"id":"call_example","type":"function","function":{"name":"nabi_ping","arguments":"{}"}}]}
{"role":"tool","tool_call_id":"call_example","content":"OK"}
{"role":"assistant","content":"OK"}
```

The check requests exactly one `nabi_ping` with no arguments, validates the
call and its ID, returns `OK` and requires a nonempty text reply. Real model
wording can vary. A 401 usually means the key is missing or different. If the
model ID or context check fails, compare `--model` and `--ctx` with the
server's `/v1/models` entry. For long requests, increase the client's timeout
and check that the server has finished the previous request. Qwen4 serves
one request at a time.

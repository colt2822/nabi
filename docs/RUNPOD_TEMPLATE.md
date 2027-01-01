# NaBi on RunPod · one RTX 4090, 24 GB, 512K

Save this private Pod template once. Each deployment starts the server, downloads
and verifies missing model files, and opens the chat page and OpenAI-compatible
API on port 8080. The image contains the Linux x86-64 Qwen4 runner with kernels for RTX 30, 40 and 50.
No compiler, notebook or startup script is needed on the Pod.

## Save a one-click template

Use a published [NaBi container tag](https://github.com/colt2822/nabi/pkgs/container/nabi)
from the `v*` workflow. The examples use `latest`, which follows stable releases.
Pin a specific tag or digest for repeatable deployments. If the package is
private, configure a read-only registry credential in RunPod.

1. Generate a bearer token locally with `openssl rand -hex 32`. Keep it in a
   password manager and add it as a [RunPod secret](https://docs.runpod.io/pods/templates/secrets)
   named `nabi_api_key`. This is the NaBi client credential. Keep your RunPod
   account API key separate.
2. Open [My Templates](https://www.console.runpod.io/user/templates), choose
   **New Template**, and save the settings below. RunPod documents the
   [template fields and secret references](https://docs.runpod.io/pods/templates/manage-templates).

| Setting | Value |
|---|---|
| Name and visibility | NaBi Qwen4 512K · private Pod template |
| Compute | NVIDIA GPU |
| Container image | `ghcr.io/colt2822/nabi:latest` |
| Container start command | Leave blank to keep the image entrypoint and command |
| Container disk | 20 GB |
| Persistent volume | 60 GB at `/data`, writable by UID and GID 1000 |
| HTTP ports | `8080` |
| TCP ports | Leave empty |
| `NABI_API_KEY` | `{{ RUNPOD_SECRET_nabi_api_key }}` |
| `NABI_MODEL` | `qwen4-35b:2.9bit` |
| `NABI_CTX` | `524288` |
| `NABI_KV` | `pro-q4` |

3. On the [Pods page](https://www.console.runpod.io/pods), choose **Deploy**,
   select **one NVIDIA GeForce RTX 4090** with 24 GB VRAM, at least 32 GB of
   host RAM and CUDA 12.8 support, then select the saved template. Confirm the
   hourly rate and click **Deploy On-Demand**. The image defaults to
   `--no-think`. No further shell commands are needed on the Pod.

For repeat launches with the same hardware, RunPod also accepts the saved
[template ID in a Pod request](https://docs.runpod.io/pods/manage-pods).
The following optional command **creates a billable Pod**. Supply
`RUNPOD_API_KEY` and `TEMPLATE_ID` in your local shell.

```bash
curl -fsS https://api.runpod.io/v2/pods \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
  -d "{\"name\":\"nabi-512k\",\"templateId\":\"$TEMPLATE_ID\",\"gpu\":{\"id\":\"NVIDIA GeForce RTX 4090\",\"count\":1}}"
```

## Check readiness and connect

First boot downloads about **25.57 GB** to `/data/.nabi/models`. Watch the Pod
logs for verification and model startup. The n-gram table uses host memory.
A running Pod can still be loading weights. After startup, open **Connect →
HTTP Services → 8080** or use the Pod ID and your NaBi bearer token locally.

```bash
export BASE="https://${POD_ID}-8080.proxy.runpod.net"
curl -fsS "$BASE/health"
curl -fsS "$BASE/v1/models" -H "Authorization: Bearer $NABI_API_KEY"
curl -fsS -N "$BASE/v1/chat/completions" \
  -H "Authorization: Bearer $NABI_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b:2.9bit","messages":[{"role":"user","content":"Reply with ready."}],"max_tokens":16,"stream":true}'
```

Point [coding clients](CLIENTS.md) at `$BASE/v1`. The page and `/health` are
public. Model calls and metrics require the bearer token. The
[RunPod HTTPS proxy](https://docs.runpod.io/pods/configuration/expose-ports)
can time out after 100 seconds without a response. Try a small request first.
For a large repository, [warm it once](../README.md#persistent-repository-warmup)
on the same volume before serving. Set `NABI_WARM` to the saved name. Every
client of that server can query the repository.

## Storage and troubleshooting

- The 524,288 positions include the repository, conversation, chat delimiters
  and generated tokens. A full window leaves no room for a reply. If memory
  is tight, try `NABI_CTX=262144` or `NABI_MODEL=qwen4-35b:2.25bit`.
  Rebuild warm snapshots after changing weights or KV formats.
- If a pull is interrupted, restart with the same volume to resume. For a
  permission error, check ownership of the mounted directory for UID 1000.
  Model and warm caches live under `/data/.nabi` and `/data/.cache/nabi/warm`.
- A 401 usually means the client bearer token differs from the RunPod secret.
  For a 502, check the logs, HTTP port, volume and blank start command. For a
  CUDA startup failure, check the selected GPU model and host driver.
- Stop the Pod when finished. Copy needed snapshots off a Pod-local volume
  before terminating it. Use a [network volume](https://docs.runpod.io/storage/network-volumes)
  to reuse files across Pod lifetimes. Retained storage can continue to incur charges.

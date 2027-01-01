#!/bin/sh
# With arguments, the image is also a regular NaBi CLI.
set -eu
if [ "$#" -gt 1 ] || [ "${1:-serve}" != serve ]; then
    exec nabi "$@"
fi
: "${NABI_API_KEY:?Set NABI_API_KEY to a private bearer token before starting the server}"
: "${NABI_MODEL:=qwen4-35b:2.9bit}"
umask 077
# Resume incomplete pulls. A complete model can start with no network access.
kit=$(dirname "$(dirname "$(readlink -f "$(command -v nabi)")")")
if ! python3 "$kit/tools/nabi_pull.py" path "$NABI_MODEL" >/dev/null 2>&1; then
    nabi pull "$NABI_MODEL"
fi
set -- serve "$NABI_MODEL" --backend cuda --host 0.0.0.0 --port 8080 --no-think
if [ -n "${NABI_CTX:-}" ]; then set -- "$@" --ctx "$NABI_CTX"; fi
if [ -n "${NABI_KV:-}" ]; then set -- "$@" --kv "$NABI_KV"; fi
if [ -n "${NABI_WARM:-}" ]; then set -- "$@" --warm "$NABI_WARM"; fi
exec nabi "$@"

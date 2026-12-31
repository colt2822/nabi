# Local NaBi endpoints on main

Each systemd **user** instance owns one loopback listener. The instance number sets the port.
The unit requires CUDA and uses the launcher's q8 KV cache and speculative decoding.

| Instance | Listener | Card on main | Model alias |
| --- | --- | --- | --- |
| `nabi-server@8081` | `127.0.0.1:8081` | GPU 0, RTX 3060 Ti, 8 GiB | `qwen3-14b` |
| `nabi-server@8082` | `127.0.0.1:8082` | GPU 1, Tesla P40, 24 GiB | `qwen3-32b` |

## Prepare the account on main

Run these steps as the account that will keep the models. Use a CUDA release built with
`sm_86` and `sm_61` (`./install.sh --cuda` next to the archives). The CPU tarball alone
cannot serve these instances. For a source install, build `make -j2 nabi-cuda` with CUDA 12.x
in a permanent checkout and symlink its `bin/nabi` to `~/.local/bin/nabi`. Keep the checkout
in place. Check which card each process will see before starting either service.

```sh
nvidia-smi --query-gpu=index,name,uuid,memory.free --format=csv
CUDA_VISIBLE_DEVICES=0 ~/.local/bin/nabi doctor
CUDA_VISIBLE_DEVICES=1 ~/.local/bin/nabi doctor
~/.local/bin/nabi list
```

Both checks should show the expected card and a ready GPU engine. With the optional `hf`
downloader available, use `~/.local/bin/nabi pull qwen3-14b` and `~/.local/bin/nabi pull qwen3-32b`
for missing models. Alternatively, set `NABI_MODEL` to an absolute `.nabi` path with its
`tokenizer.json` alongside. An existing model store can be selected with `NABI_HOME`.
Environment files use literal values and do not expand `~` or shell variables.

## Install and enable

Run from the checkout or the extracted CUDA release. The loop preserves any existing
instance settings, including keys. Inspect those settings before enabling the services.

```sh
install -d -m 700 ~/.config/nabi ~/.config/systemd/user
install -m 644 deploy/nabi-server@.service ~/.config/systemd/user/
for port in 8081 8082; do
    file="$HOME/.config/nabi/$port.env"
    test -e "$file" || install -m 600 "deploy/$port.env.example" "$file"
done
```

Check `CUDA_VISIBLE_DEVICES` in each file. Use the corresponding full `GPU-…` UUID from
`nvidia-smi` to pin the card across index changes. Loopback is accessible to other local users.
For a shared machine, put a distinct `NABI_API_KEY` in each private mode-0600 file and configure
clients with the corresponding bearer token. Keep keys out of unit files and version control.

```sh
systemd-analyze --user verify ~/.config/systemd/user/nabi-server@.service
systemctl --user daemon-reload
systemctl --user enable --now nabi-server@8081.service nabi-server@8082.service
loginctl enable-linger "$USER"
loginctl show-user "$USER" -p Linger
```

Lingering starts the user manager at boot and keeps it after logout. The host may require an
administrator to enable it. Wait for the weights to load. A running process alone does not
establish readiness.

```sh
for port in 8081 8082; do
    curl -fsS "http://127.0.0.1:$port/health"
    echo
done
systemctl --user status nabi-server@8081 nabi-server@8082
journalctl --user -u nabi-server@8081 -u nabi-server@8082 -n 60 --no-pager
```

Expect `status=ok`, the selected model and `backend=cuda` on each port. The Web UI is at
`/`, OpenAI clients use `/v1`, and Ollama clients use the server root. The health endpoint
is public even with a key. Keep the bind address on loopback. For remote use, an SSH tunnel
such as `ssh -N -L 8081:127.0.0.1:8081 -L 8082:127.0.0.1:8082 main` preserves that boundary.

Restart the affected instance after editing its environment or upgrading the release.
Run `systemctl --user daemon-reload` after unit edits. If a bad model path or exhausted
VRAM trips the restart limit, fix it, run `systemctl --user reset-failed nabi-server@8081`,
then `systemctl --user restart nabi-server@8081`. Substitute 8082 for the P40.

To remove both endpoints, run
`systemctl --user disable --now nabi-server@8081.service nabi-server@8082.service`.
Remove the copied unit and run `systemctl --user daemon-reload`. Retain the model store
and private configuration as needed. Disable lingering only if no other service relies on it.

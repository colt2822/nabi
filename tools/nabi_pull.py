#!/usr/bin/env python3
"""The model store: names and tags, download, verification. `nabi pull`, `nabi list` and `nabi rm` are this module.

    python3 tools/nabi_pull.py pull qwen4-35b            the default tag, qwen4-35b:2.9bit
    python3 tools/nabi_pull.py pull qwen4-35b:2.25bit    1.6 GB less, for cards with 20 GB or for more context
    python3 tools/nabi_pull.py pull qwen4-35b:3.25bit    the best score on HumanEval, 1 GB more GPU memory than 2.9bit
    python3 tools/nabi_pull.py path qwen4-35b            the .nabi file of a downloaded model
    python3 tools/nabi_pull.py list
    python3 tools/nabi_pull.py rm qwen4-35b:2.25bit

A name is MODEL or MODEL:TAG, as in Ollama. The names of NaBi 0.4, qwen4-35b-a3b (2.25 bits) and qwen4-35b-a3b-2.9bit, still
work and share their downloads with the tags. Models are kept in ~/.nabi/models; NABI_HOME replaces ~/.nabi.
Python standard library only.
"""
import argparse
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
ALIAS = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")  # one path component that cannot be "..", hidden or an option
INCOMPLETE = ".pull-incomplete"

# The v5 model and its host table must come from the same conversion.
QWEN4_FILES = {
    "qwen4_35b_a3b_25_75.nabi": "8d9c37fd4716c67f332d0aab2a70de21f770521b388b0e9164a84d0b48b7c8c9",
    "qwen4_35b_a3b_25_75.ngram_q4": "f8b4b4f8b548316576006582dfb7696f9933d46a2984f8eb254989a730acf19c",
    "tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
}

# 65% of the routed experts at 3.25 bits instead of 25%. The host table and the tokenizer are the same files.
QWEN4_29_FILES = {
    "qwen4_35b_a3b_65_35.nabi": "ddba08fbf246eec58d4dc37988afe92eb98d6ba3877d0a041ee33ebb6e6eee0b",
    **{name: sha for name, sha in QWEN4_FILES.items() if not name.endswith(".nabi")},
}

# All routed experts at 3.25 bits.
QWEN4_325_FILES = {
    "qwen4_35b_a3b_100_0.nabi": "65001458dd6292c46cb58ea4d2f6a81ebb94ac6eac3c1eec5735fc6beb77b34e",
    **{name: sha for name, sha in QWEN4_FILES.items() if not name.endswith(".nabi")},
}

# size_gb: the download. device_gb: GPU memory with the default KV cache; for Qwen4 that of 524,288 positions.
# repo None: there is no public file yet, so the model can be listed but not pulled.
# folder: where the files are, if not under the name itself.
MODELS = {
    "qwen3-14b": dict(name="Qwen3-14B, 3.25-bit", repo="colt2822/Qwen3-14B-NABI-3.25bit", tokenizer="Qwen/Qwen3-14B",
                      size="6.63 GB", size_gb=6.63, device_gb=6.01,
                      sha256="d214e3bee9b9bb15b45fc5aee91988c404d55ce413e49abd0aa5f0d1ea37bff4"),
    "devstral-24b": dict(name="Devstral Small 2 24B, 3.25-bit", repo="colt2822/Devstral-Small-2-24B-NABI-3.25bit",
                         tokenizer="colt2822/Devstral-Small-2-24B-NABI-3.25bit", size="10.12 GB", size_gb=10.12, device_gb=9.99,
                         sha256="e8e2f24c1c6f13121ca3cf25f3ac5609a2770083be1f43acaab77dcd056fa0ab"),
    "qwen3-32b": dict(name="Qwen3-32B, 3.25-bit", repo="colt2822/Qwen3-32B-NABI-3.25bit", tokenizer="Qwen/Qwen3-32B",
                      size="13.94 GB", size_gb=13.94, device_gb=12.83,
                      sha256="b44af15f7e4e76ca6057eae36c01142e408b68df491d17b418af4b43cbd1cfb2"),
    "qwen3-30b-a3b": dict(name="Qwen3-30B-A3B, 3.25-bit MoE", repo=None, tokenizer="Qwen/Qwen3-30B-A3B",
                          size="12.68 GB", size_gb=12.68, device_gb=12.76, sha256=None),
    "qwen4-35b:2.25bit": dict(name="Qwen4-35B-A3B, 25% of experts at 3.25 bits", repo="colt2822/Qwen4-35B-A3B-NABI-2.25bit",
                              size="23.96 GB", size_gb=23.96, device_gb=17.73, v5=QWEN4_FILES, folder="qwen4-35b-a3b"),
    "qwen4-35b:2.9bit": dict(name="Qwen4-35B-A3B, 65% of experts at 3.25 bits", repo="colt2822/Qwen4-35B-A3B-NABI-2.9bit",
                             size="25.57 GB", size_gb=25.57, device_gb=19.71, v5=QWEN4_29_FILES, folder="qwen4-35b-a3b-2.9bit"),
    "qwen4-35b:3.25bit": dict(name="Qwen4-35B-A3B, all experts at 3.25 bits", repo="colt2822/Qwen4-35B-A3B-NABI-3.25bit",
                              size="26.98 GB", size_gb=26.98, device_gb=20.77, v5=QWEN4_325_FILES, folder="qwen4-35b-a3b-3.25bit"),
}
DEFAULT_TAG = {"qwen4-35b": "2.9bit"}
OLD_NAMES = {"qwen4-35b-a3b": "qwen4-35b:2.25bit", "qwen4-35b-a3b-2.9bit": "qwen4-35b:2.9bit"}


class UxError(Exception):
    """A problem and what to do about it. Without fix, problem is the finished text of explain_error()."""

    def __init__(self, problem, fix=None):
        super().__init__(problem if fix is None else two_lines(problem, fix))


def two_lines(problem, fix):
    return "\n".join(f"{k}: {' '.join(str(v).split())}" for k, v in (("Problem", problem), ("Fix", fix)))


def say(*text):
    print(*text, file=sys.stderr, flush=True)


# ---- model store ----------------------------------------------------------------------------------------

def models_dir():
    return Path(os.environ.get("NABI_HOME") or Path.home() / ".nabi").expanduser().absolute() / "models"


def check_alias(alias):
    """The alias, if it is a plain name. Everything that builds a path in the store goes through here."""
    if not isinstance(alias, str) or len(alias) > 64 or not ALIAS.fullmatch(alias):
        raise UxError(f"{alias!r} is not a model name.", "Use a name from `nabi list`: lowercase letters and digits separated by . _ or -.")
    return alias


def canonical(name):
    """The name under which MODELS has a model: with its tag if it comes in several, without ":latest" otherwise. Names that
    are not in MODELS can be folders of the user's own, and stay as they are."""
    if not isinstance(name, str):
        return name
    name = OLD_NAMES.get(name, name)
    base, colon, tag = name.partition(":")
    if base in DEFAULT_TAG:
        name = f"{base}:{DEFAULT_TAG[base] if tag in ('', 'latest') else tag}"
        if name not in MODELS:
            tags = ", ".join(m for m in MODELS if m.startswith(base + ":"))
            raise UxError(f"{base} has no tag {tag!r}.", f"Choose one of: {tags}.")
    elif colon and base in MODELS:
        if tag != "latest":
            raise UxError(f"{base} has no tags.", f"Use the name alone: {base}")
        name = base
    return name


def model_path(alias):
    alias = canonical(alias)
    return models_dir() / check_alias(MODELS.get(alias, {}).get("folder", alias))


def folder_name(folder):
    """The canonical name of a model folder."""
    return next((k for k, m in MODELS.items() if m.get("folder", k) == folder.name), folder.name)


def nabi_file(folder):
    """The only .nabi file of a folder, or None."""
    files = sorted(p for p in Path(folder).glob("*.nabi") if p.is_file())
    if len(files) > 1:
        raise UxError(f"{folder} has {len(files)} .nabi files.", "Give the path of one of them.")
    return files[0] if files else None


def resolve_model(what):
    """(name, path of the .nabi file) of a name, a file or a folder."""
    what = canonical(what)
    if "/" in what or what.endswith(".nabi") or what in (".", "..") or (
            what and Path(what).is_dir() and not (models_dir() / what).is_dir()):
        path = Path(what).expanduser().absolute()
        found = nabi_file(path) if path.is_dir() else path if path.suffix == ".nabi" and path.is_file() else None
        if not found:
            raise UxError(f"There is no .nabi file at {what}.", "Check the path, or give a model name from `nabi list`.")
        return next((k for k, m in MODELS.items() if found.name in m.get("v5", ())), found.stem), found
    folder = model_path(what)
    if (folder / INCOMPLETE).exists():
        raise UxError(f"The download of {what} is incomplete.", f"Run `nabi pull {what}` to finish verification.")
    found = nabi_file(folder)
    if found:
        absent = [name for name in MODELS.get(what, {}).get("v5", ()) if not (folder / name).is_file()]
        if absent:
            raise UxError(f"The download of {what} lacks {absent[0]}.", f"Run `nabi pull {what}` again.")
        return what, found
    m = MODELS.get(what)
    if not m:
        raise UxError(f"There is no model called {what}.", f"Choose one of: {', '.join(k for k in MODELS if MODELS[k]['repo'])}.")
    if not m["repo"]:
        raise unpublished(what)
    raise UxError(f"{what} is not downloaded yet.", f"nabi pull {what} ({m['size']}), or try `nabi run --mock` without a model.")


def unpublished(alias):
    return UxError(f"{alias} has no public download yet.",
                   "Use a local v4 file with `nabi run /path/to/model.nabi` and tokenizer.json beside it.")


def installed():
    try:
        return sorted(p for p in models_dir().iterdir() if p.is_dir() and len(p.name) <= 64 and ALIAS.fullmatch(p.name))
    except OSError:
        return []


def cmd_list(a):
    folders = installed()
    if folders:
        print(f"{'NAME':20} {'SIZE':>10}  STATUS")
    for d in folders:
        files = [p for p in d.glob("*.nabi") if p.is_file()]
        status = "incomplete, run nabi pull again" if not files or (d / INCOMPLETE).exists() else \
                 "multiple .nabi files, specify a path" if len(files) > 1 else \
                 "ready" if (d / "tokenizer.json").is_file() else "tokenizer.json is missing"
        name = folder_name(d)
        if "v5" in MODELS.get(name, {}):
            bundle = [d / file for file in MODELS[name]["v5"]]
            if status == "ready":
                status = "ready, needs a GPU" if all(p.is_file() for p in bundle) else "incomplete, run nabi pull again"
            files = [p for p in bundle if p.is_file()]
        print(f"{name:20} {sum(p.stat().st_size for p in files) / 1e9:>7.2f} GB  {status}")
    if not folders:
        print(f"No models in {models_dir()}.")
    have = {folder_name(d) for d in folders}
    print("\nAvailable:")
    for alias, m in MODELS.items():
        if alias not in have:
            base, _, tag = alias.partition(":")
            note = " (default tag)" if DEFAULT_TAG.get(base) == tag else ""
            print(f"  {alias:20} {m['size']:>13}  {'nabi pull ' + alias if m['repo'] else 'not published yet'}{note}")
    return 0


def cmd_rm(a):
    target = model_path(a.alias)
    # Keep the store open throughout deletion. A link at the alias is itself removable.
    try:
        store = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            mode = os.stat(target.name, dir_fd=store, follow_symlinks=False).st_mode
            if stat.S_ISLNK(mode):
                os.unlink(target.name, dir_fd=store)
            elif not stat.S_ISDIR(mode):
                raise UxError(f"{a.alias} is not a model directory.", "Check the contents of the model store.")
            elif sys.version_info >= (3, 11):
                shutil.rmtree(target.name, dir_fd=store)
            else:  # Python 3.10 on Linux lacks rmtree(dir_fd=...)
                shutil.rmtree(Path(f"/proc/self/fd/{store}") / target.name)
        finally:
            os.close(store)
    except FileNotFoundError:
        raise UxError(f"{a.alias} is not downloaded.", "`nabi list` shows what is.") from None
    except NotADirectoryError:
        raise UxError("The model store must be a real directory.", "Check NABI_HOME and its models directory.") from None
    print(f"removed {a.alias}")
    return 0


def downloader():
    """The start of a command that takes the arguments of `hf download`, or None."""
    exe = shutil.which("hf") or shutil.which("huggingface-cli")
    if exe:
        return [exe, "download"]
    for module in ("huggingface_hub.cli.hf", "huggingface_hub.commands.huggingface_cli"):
        try:
            __import__(module)
        except ImportError:
            continue
        return [sys.executable, "-m", module, "download"]
    return None


def pull_commands(alias, folder, tool=("hf", "download")):
    m = MODELS[alias]
    if "v5" in m:
        return [[*tool, m["repo"], *m["v5"], "LICENSE", "SHA256SUMS", "--local-dir", str(folder)]]
    return [[*tool, m["repo"], "--include", "*.nabi", "--local-dir", str(folder)],
            [*tool, m["tokenizer"], "tokenizer.json", "--local-dir", str(folder)]]


def cmd_pull(a):
    a.alias = canonical(a.alias)
    folder = model_path(a.alias)
    if a.alias not in MODELS:
        raise UxError(f"There is no model called {a.alias} to download.", "`nabi list` shows the available ones.")
    m = MODELS[a.alias]
    if not m["repo"]:
        raise unpublished(a.alias)
    verify = ["--expect-sha256", m["sha256"], "--verify"] if "v5" not in m else []
    if a.dry_run:
        print(f"{a.alias}: {m['name']}, {m['size']}, to {folder}")
        for cmd in pull_commands(a.alias, folder):
            print("  " + shlex.join(cmd))
        if "v5" in m:
            print(f"  (cd {shlex.quote(str(folder))} && sha256sum -c SHA256SUMS)")
            print("Dry run: nothing was downloaded.")
            return 0
        check = shlex.join(["python3", str(TOOLS / "nabi_inspect.py"), *verify])
        print(f"  {check} {shlex.quote(str(folder))}/*.nabi\nDry run: nothing was downloaded.")
        return 0
    tool = downloader()
    if not tool:
        raise UxError("The Hugging Face downloader is not installed.",
                      f"pipx install huggingface_hub (or pip install -U huggingface_hub), then: nabi pull {a.alias}")
    if folder.parent.is_symlink() or folder.is_symlink():
        raise UxError("Cannot download through a model directory symlink.", "Set NABI_HOME to the desired storage location.")
    folder.mkdir(parents=True, exist_ok=True)
    have = 0
    for p in folder.rglob("*"):
        if p.is_symlink():
            raise UxError(f"The download directory contains a symlink at {p}.", "Use a clean model directory.")
        if p.is_file():
            have += p.stat().st_size
    free = shutil.disk_usage(folder).free
    if free + have < m["size_gb"] * 1e9 + 2e8:
        raise UxError(f"{folder} has {free / 1e9:.1f} GB free, and {a.alias} needs {m['size']}.",
                      "Free some disk space, or set NABI_HOME to a folder on a bigger disk.")
    print(f"Downloading {a.alias} ({m['size']}) to {folder}", flush=True)
    # Keep interrupted downloads resumable, but never advertise an unchecked file as ready.
    marker = folder / INCOMPLETE
    marker.touch()
    env = os.environ.copy()
    env.pop("NABI_API_KEY", None)
    for cmd in pull_commands(a.alias, folder, tool):
        if subprocess.run(cmd, env=env).returncode:
            raise UxError(f"The download of {cmd[len(tool)]} failed.",
                          f"Check the network connection and run `nabi pull {a.alias}` again; it continues where it stopped.")
    path = nabi_file(folder)
    if not path or not (folder / "tokenizer.json").is_file():
        raise UxError("The download finished, but files are missing.", f"nabi rm {a.alias}, then nabi pull {a.alias}")
    print("Verifying...", flush=True)
    if "v5" in m:
        from nabi_inspect import file_sha256
        for name, expected in m["v5"].items():
            file = folder / name
            if not file.is_file() or file.is_symlink():
                raise UxError(f"Missing regular file {name}.", f"Run `nabi pull {a.alias}` again.")
            with file.open("rb") as f:
                if file_sha256(f) != expected:
                    raise UxError(f"{name} differs from the published file.", f"nabi rm {a.alias}, then nabi pull {a.alias}")
        marker.unlink()
        print(f"All three files verified. {a.alias} is ready. Next: nabi run {a.alias}")
        return 0
    r = subprocess.run([sys.executable, "-B", str(TOOLS / "nabi_inspect.py"), *verify, str(path)], capture_output=True, text=True)
    if r.returncode:
        say((r.stdout + r.stderr).strip()[-2000:])
        raise UxError(f"{path.name} is damaged or differs from the published file.", f"nabi rm {a.alias}, then nabi pull {a.alias}")
    marker.unlink()
    print(f"{a.alias} is ready. Next: nabi run {a.alias}")
    return 0


def cmd_path(a):
    print(resolve_model(a.alias)[1])
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", metavar="COMMAND", required=True)
    for name, function in (("pull", cmd_pull), ("path", cmd_path), ("rm", cmd_rm), ("list", cmd_list)):
        p = sub.add_parser(name)
        p.set_defaults(function=function)
        if name != "list":
            p.add_argument("alias", metavar="MODEL[:TAG]")
        if name == "pull":
            p.add_argument("--dry-run", action="store_true", help="show what would be downloaded")
    a = ap.parse_args(argv)
    try:
        return a.function(a)
    except UxError as e:
        say(e)
    except OSError as e:
        say(two_lines(e, "Check the model store and its free space."))
    except KeyboardInterrupt:
        return 130
    return 1


if __name__ == "__main__":
    sys.exit(main())

"""Pinned public inputs for the Qwen4 comparison. Downloads are always explicit."""

import hashlib
import json
import re
import urllib.request
from array import array
from pathlib import Path

import nabi_humaneval as he
from nabi_pull import QWEN4_29_FILES
from nabi_qwen4 import VOCAB

MODELS = Path(__file__).with_name("nabi_bakeoff_models.json")
TOKENIZER = QWEN4_29_FILES["tokenizer.json"]
WIKI = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"
WIKI_IDS = "7522d105106ff1ee40ceab03fc0a48b13ed725275f3594d1ca60d4eedbcb851e"
HE_GZIP = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path, expected=None):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    value = h.hexdigest()
    if expected is not None and value != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: expected {expected}, got {value}")
    return value


def checked_write(path, data, expected):
    if sha(data) != expected:
        raise ValueError(f"SHA-256 mismatch preparing {path.name}")
    with path.open("xb") as f:
        f.write(data)


def prepare_data(root):
    """Recreate the 700k-token WikiText-2 train stream from the original 2,000-row batches."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    root.mkdir(exist_ok=True, parents=True)

    def fetch(name, url, expected):
        path = root / name
        if path.exists():
            digest(path, expected)
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "NaBi-bakeoff/1"})
            with urllib.request.urlopen(req, timeout=180) as r:
                checked_write(path, r.read(32 << 20), expected)
        return path

    fetch("HumanEval.jsonl.gz", "https://raw.githubusercontent.com/openai/human-eval/"
          "b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz", HE_GZIP)
    tokenizer = fetch("tokenizer.json", "https://huggingface.co/colt2822/Qwen4-35B-A3B-NABI-2.9bit/resolve/"
                      "53bccd985864bfc5bd8e02d25f70e9e66b984209/tokenizer.json", TOKENIZER)
    wiki = fetch("train.parquet", "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
                 "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet", WIKI)
    out = root / "wikitext.u32"
    if out.exists():
        digest(out, WIKI_IDS)
        return
    tok = Tokenizer.from_file(str(tokenizer))
    rows = pq.read_table(wiki, columns=["text"])["text"].to_pylist()
    ids = array("I")
    for i in range(0, len(rows), 2000):
        ids.extend(tok.encode("".join(rows[i:i + 2000]), add_special_tokens=False).ids)
        if len(ids) >= 700000:
            break
    checked_write(out, ids[:700000].tobytes(), WIKI_IDS)


def packs(path, only):
    models = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(models, list) or not models:
        raise ValueError("expected a nonempty model list")
    selected = []
    for m in models:
        if not isinstance(m, dict) or not all(isinstance(m.get(k), str) and m[k].strip()
                                              for k in ("id", "engine", "directory", "kv")):
            raise ValueError("missing pack ID, engine, directory or KV format in manifest")
        if only and m["engine"] != only:
            continue
        pins = m["sha256"]
        if (not isinstance(pins, dict) or not pins
                or any(Path(f).is_absolute() or ".." in Path(f).parts for f in [m["directory"], *pins])
                or any(not isinstance(v, str) or not re.fullmatch("[a-f0-9]{64}", v) for v in pins.values())):
            raise ValueError("invalid model path or SHA-256 in manifest")
        if "tokenizer.json" in pins and pins["tokenizer.json"] != TOKENIZER:
            raise ValueError("model has a different tokenizer")
        if m["engine"] == "nabi":
            required = {m["weights"], m["ngram"], "tokenizer.json"}
        elif m["engine"] == "llama.cpp":
            name = m["weights"]
            split = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", name)
            if split and (int(split[2]) != 1 or int(split[3]) < 1):
                raise ValueError("use the first GGUF shard as the entry point")
            required = ({f"{split[1]}-{i:05}-of-{split[3]}.gguf" for i in range(1, int(split[3]) + 1)}
                        if split else {name})
        elif m["engine"] == "exl3":
            if m["kv"] not in ("2", "3", "4", "5", "6", "7", "8", "16") or "weights" in m:
                raise ValueError("use an EXL3 directory and a KV bit depth of 2..8 or 16")
            required = {"config.json", "tokenizer.json"}
            if not any(f.endswith(".safetensors") for f in pins):
                raise ValueError("no EXL3 weights in manifest")
        else:
            raise ValueError("unknown engine in manifest")
        if not required <= pins.keys() or m["id"] in [p["id"] for p in selected]:
            raise ValueError(f"missing hash or duplicate pack ID for {m['id']}")
        selected.append(m)
    if not selected:
        raise ValueError("no matching pack in manifest")
    return selected


def fetch_models(root, models):
    from huggingface_hub import snapshot_download

    for m in models:
        if not re.fullmatch(r"[0-9a-f]{40}", m["revision"]):
            raise ValueError("model downloads require a full pinned Hub revision")
        try:
            snapshot_download(repo_id=m["repo"], revision=m["revision"], local_dir=root / m["directory"],
                              allow_patterns=list(m["sha256"]))
        except Exception as e:
            # Exceptions from Hub download backends can contain signed URLs.
            raise ValueError(f"model download failed for {m['id']} ({type(e).__name__})") from None


def verify_pack(root, m):
    directory = root / m["directory"]
    if m["engine"] == "exl3":
        extra = {p.name for p in directory.glob("*.safetensors")} - m["sha256"].keys()
        if extra:
            raise ValueError(f"unverified EXL3 weights: {sorted(extra)}")
    for name, expected in m["sha256"].items():
        digest(directory / name, expected)
    if m["engine"] == "exl3":
        config = json.loads((directory / "config.json").read_text())
        if config.get("quantization_config", {}).get("quant_method") != "exl3":
            raise ValueError("expected an EXL3 model directory")


def load_ids(path, count, expected=None):
    file_hash = digest(path, expected)
    if path.stat().st_size % 4 or path.stat().st_size < count * 4:
        raise ValueError(f"{path.name} needs at least {count} little-endian uint32 tokens. Short prompts are never repeated.")
    ids = array("I")
    with path.open("rb") as f:
        ids.fromfile(f, count)
    if max(ids) >= VOCAB:
        raise ValueError("prompt contains an ID outside the Qwen4 vocabulary")
    return file_hash, ids


def humaneval_prompts(tok, path, limit):
    tasks = he.load(path)[:limit]
    prompts = [tok.encode(he.prompt(task), add_special_tokens=False).ids for task in tasks]
    if any(not ids or len(ids) + he.LIMIT > he.CONTEXT or max(ids) >= VOCAB for ids in prompts):
        raise ValueError("invalid HumanEval prompt for the Qwen4 4K protocol")
    return tasks, prompts

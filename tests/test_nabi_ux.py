"""The nabi command: tools/nabi_ux.py and bin/nabi. Needs no GPU, no model and no network. Standard library only.

    python3 -B -m unittest tests/test_nabi_ux.py
"""
import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import nabi_format as fmt  # noqa: E402
import nabi_serve as sv  # noqa: E402
import nabi_pull as pull  # noqa: E402
import nabi_ux as ux  # noqa: E402
import test_nabi_end_to_end as e2e  # noqa: E402

NABI = ROOT / "bin" / "nabi"


def gpu(name="RTX 3060 Ti", total=8.59, free=8.3, cap="8.6", index=0):
    return dict(index=index, uuid=f"GPU-{index}", name=name, vram_total_gb=total, vram_free_gb=free, compute_cap=cap, driver="550.1")


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve() / "home"
        self.models = self.home / "models"
        self.models.mkdir(parents=True)
        env = mock.patch.dict(os.environ, NABI_HOME=str(self.home))
        env.start()
        self.addCleanup(env.stop)
        for name in ("NABI_API_KEY", "CUDA_VISIBLE_DEVICES"):
            os.environ.pop(name, None)
        for s in (signal.SIGTERM, signal.SIGHUP):  # main() replaces them
            self.addCleanup(signal.signal, s, signal.getsignal(s))

    def nabi(self, *args, status=0, stdin=""):
        p = subprocess.run([str(NABI), *args], capture_output=True, text=True, timeout=120, input=stdin)
        self.assertEqual(p.returncode, status, p.stdout + p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        return p.stdout, p.stderr

    def main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = ux.main(args)
        return status, out.getvalue(), err.getvalue()

    def add(self, alias="qwen3-14b", tokenizer=True, data=b"x" * 100):
        d = self.models / alias
        d.mkdir()
        (d / "m.nabi").write_bytes(data)
        if tokenizer:
            (d / "tokenizer.json").write_text("{}")
        return d


class Doctor(Case):
    def test_json(self):
        p = subprocess.run([str(NABI), "doctor", "--json"], capture_output=True, text=True, timeout=60)
        r = json.loads(p.stdout)
        self.assertEqual(p.returncode, 0 if r["ready"] else 1)
        self.assertLessEqual({"avx2", "fma", "f16c", "cores", "ram_total_gb"}, set(r["cpu"]))
        self.assertGreater(r["cpu"]["cores"], 0)
        self.assertEqual(r["build"]["nabi"], (ROOT / "build/nabi").exists())
        self.assertEqual({m["alias"] for m in r["models"]}, set(ux.MODELS))

    def report(self, gpus, lib=True, ram=32):
        cpu = dict(name="cpu", arch="x86_64", cores=8, avx2=True, fma=True, f16c=True, ok=True, ram_total_gb=ram, ram_available_gb=ram)
        so = self.home / "lib.so"
        if lib:
            so.touch()
        with mock.patch.object(ux, "detect_cpu", return_value=cpu), mock.patch.object(ux, "detect_gpus", return_value=gpus), \
                mock.patch.object(ux, "CUDA_LIB", so):
            return ux.doctor_report()

    def test_models_for_the_hardware(self):
        where = lambda r: {m["alias"]: m["runs_on"] for m in r["models"]}
        r = self.report([gpu()], ram=8)
        self.assertEqual((where(r)["qwen3-14b"], where(r)["qwen3-32b"], r["gpu_ready"]), ("gpu", None, True))
        self.assertEqual(r["recommended"], ["qwen3-14b"])
        r = self.report([gpu("RTX 4090", 25.77, 25, "8.9")])
        self.assertEqual(r["recommended"], ["qwen3-14b", "devstral-24b", "qwen3-32b"])  # never a model without a download
        self.assertEqual(where(r)["qwen4-35b:2.9bit"], "gpu")
        cpu = self.report([], ram=128)
        self.assertEqual(where(cpu)["qwen3-14b"], "cpu")
        self.assertIsNone(where(cpu)["qwen4-35b:2.9bit"])

    def test_fixes(self):
        fixes = lambda *a, **k: " ".join(f["problem"] + f["fix"] for f in self.report(*a, **k)["fixes"])
        self.assertIn("make -j2 cuda-engine", fixes([gpu()], lib=False))
        self.assertIn("code=sm_75", fixes([gpu("RTX 2080", cap="7.5")]))
        self.assertIn("older than Pascal", fixes([gpu("GTX 980", cap="5.2")]))

    def test_nvidia_smi(self):
        tool = self.home / "nvidia-smi"
        tool.write_text("#!/bin/sh\necho '0, GPU-aa, GeForce GT 710, 2048, 1900, 3.5, 470.1'\n"
                        "echo '1, GPU-bb, Tesla P40, 24576, 24000, 6.1, 550.1'\n")
        tool.chmod(0o755)
        with mock.patch.dict(os.environ, PATH=str(self.home) + os.pathsep + os.environ["PATH"]):
            gpus = ux.detect_gpus()
            self.assertEqual([g["name"] for g in gpus], ["GeForce GT 710", "Tesla P40"])
            self.assertEqual((gpus[1]["vram_total_gb"], gpus[1]["compute_cap"], gpus[1]["driver"]), (25.77, "6.1", "550.1"))
            self.assertEqual(ux.best_gpu(gpus)["index"], 1)
            for visible, want in (("", []), ("-1", []), ("0", [0]), ("GPU-bb,0", [1, 0])):
                with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES=visible):
                    self.assertEqual([g["index"] for g in ux.detect_gpus()], want)

    def test_nvidia_smi_respects_pinned_device(self):
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID"), \
                mock.patch("shutil.which", return_value="nvidia-smi"), \
                mock.patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout="")) as run:
            ux.detect_gpus()
        self.assertIn("--id=0", run.call_args.args[0])


class Store(Case):
    def test_list(self):
        self.assertIn("nabi pull qwen3-14b", self.nabi("list")[0])
        self.add()
        self.add("qwen3-32b", tokenizer=False)
        out = self.nabi("list")[0]
        self.assertRegex(out, r"qwen3-14b .* ready")
        self.assertRegex(out, r"qwen3-32b .* tokenizer.json is missing")
        self.assertNotIn("nabi pull qwen3-14b", out)

    def test_rm(self):
        d = self.add()
        self.nabi("rm", "qwen3-14b")
        self.assertFalse(d.exists())
        self.assertTrue(self.models.exists())
        self.nabi("rm", "qwen3-14b", status=1)

    def test_rm_never_leaves_the_store(self):
        self.add()
        outside = self.home / "keep"
        outside.mkdir()
        (outside / "file").touch()
        for bad in ("..", ".", "", "/", "../keep", str(outside), "qwen3-14b/../../keep", "qwen3-14b/..", "a/b", "a\\b", "~", "*",
                    ".hidden", "a..b", "qwen3-14b\n", "qwen3-14b\0", "QWEN3-14B", "x" * 65):
            with self.subTest(bad):
                status, _, err = self.main("rm", bad)
                self.assertEqual(status, 1)
                self.assertIn("not a model name", err)
        self.assertTrue((outside / "file").exists())
        self.assertTrue((self.models / "qwen3-14b" / "m.nabi").exists())

    def test_rm_removes_a_link_but_not_its_target(self):
        outside = self.home / "keep"
        outside.mkdir()
        (outside / "file").touch()
        (self.models / "link").symlink_to(outside)
        self.assertEqual(self.main("rm", "link")[0], 0)
        self.assertFalse((self.models / "link").is_symlink())
        self.assertTrue((outside / "file").exists())

    def test_rm_keeps_nested_link_targets_and_refuses_a_linked_store(self):
        outside = self.home / "keep"
        outside.mkdir()
        keep = outside / "file"
        keep.touch()
        (self.add() / "data").symlink_to(outside)
        self.nabi("rm", "qwen3-14b")
        self.assertTrue(keep.exists())
        self.models.rmdir()
        self.models.symlink_to(self.home)
        self.nabi("rm", "keep", status=1)
        self.assertTrue(keep.exists())

    def test_pull_dry_run(self):
        out = self.nabi("pull", "qwen3-14b", "--dry-run")[0]
        for text in ("colt2822/Qwen3-14B-NABI-3.25bit", "Qwen/Qwen3-14B tokenizer.json", "--verify", str(self.models / "qwen3-14b")):
            self.assertIn(text, out)
        self.assertEqual(list(self.models.iterdir()), [])

    def test_pull_commands_quote_the_store(self):
        folder = self.home / "a user's files & models"
        with mock.patch.dict(os.environ, NABI_HOME=str(folder)):
            out = self.nabi("pull", "qwen3-14b", "--dry-run")[0]
        model = folder / "models" / "qwen3-14b"
        lines = out.splitlines()
        self.assertEqual([shlex.split(line) for line in lines[1:3]], pull.pull_commands("qwen3-14b", model))
        self.assertEqual(shlex.split(lines[3])[-1], str(model / "*.nabi"))
        self.assertFalse(folder.exists())

    def test_pull_refuses_a_linked_directory(self):
        outside = self.home / "keep"
        outside.mkdir()
        (self.models / "qwen3-14b").symlink_to(outside)
        ran, (status, _, err) = self.pull()
        self.assertEqual((status, ran, list(outside.iterdir())), (1, [], []))
        self.assertIn("symlink", err)

    def test_pull_refuses(self):
        for alias, text in (("qwen3-30b-a3b", "no public download"),
                            ("llama", "no model called"), ("../x", "not a model name")):
            self.assertIn(text, self.nabi("pull", alias, "--dry-run", status=1)[1])

    def test_qwen4_tags(self):
        for alias, name, folder, repo, table in (
                ("qwen4-35b:2.25bit", "qwen4-35b:2.25bit", "qwen4-35b-a3b", "colt2822/Qwen4-35B-A3B-NABI-2.25bit", ux.QWEN4_FILES),
                ("qwen4-35b", "qwen4-35b:2.9bit", "qwen4-35b-a3b-2.9bit", "colt2822/Qwen4-35B-A3B-NABI-2.9bit", ux.QWEN4_29_FILES),
                ("qwen4-35b:3.25bit", "qwen4-35b:3.25bit", "qwen4-35b-a3b-3.25bit", "colt2822/Qwen4-35B-A3B-NABI-3.25bit", pull.QWEN4_325_FILES)):
            with self.subTest(alias):
                self.qwen4_pull(alias, name, self.models / folder, repo, table)
        same = {"qwen4-35b": "2.9bit", "qwen4-35b:latest": "2.9bit", "qwen4-35b-a3b": "2.25bit", "qwen4-35b-a3b-2.9bit": "2.9bit"}
        for alias, tag in same.items():
            self.assertEqual(pull.canonical(alias), "qwen4-35b:" + tag)
        self.assertEqual((pull.canonical("qwen3-14b:latest"), pull.canonical("my-own")), ("qwen3-14b", "my-own"))
        for alias, text in (("qwen4-35b:9bit", "no tag '9bit'"), ("qwen3-14b:x", "no tags"),
                            ("qwen4-35b:../x", "no tag"), ("other:tag", "not a model name")):
            self.assertIn(text, self.nabi("pull", alias, "--dry-run", status=1)[1])

    def test_published_files_of_0_5_1(self):
        """Names and digests as in the SHA256SUMS of the two repositories."""
        self.assertEqual(pull.MODELS["qwen4-35b:3.25bit"]["v5"], {
            "qwen4_35b_a3b_100_0.nabi": "65001458dd6292c46cb58ea4d2f6a81ebb94ac6eac3c1eec5735fc6beb77b34e",
            "qwen4_35b_a3b_25_75.ngram_q4": "f8b4b4f8b548316576006582dfb7696f9933d46a2984f8eb254989a730acf19c",
            "tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"})
        sha = "e8e2f24c1c6f13121ca3cf25f3ac5609a2770083be1f43acaab77dcd056fa0ab"
        self.assertEqual(pull.MODELS["devstral-24b"]["sha256"], sha)
        dry = self.nabi("pull", "devstral-24b", "--dry-run")[0]
        for text in ("colt2822/Devstral-Small-2-24B-NABI-3.25bit --include '*.nabi'",
                     "colt2822/Devstral-Small-2-24B-NABI-3.25bit tokenizer.json", sha, str(self.models / "devstral-24b")):
            self.assertIn(text, dry)

    def qwen4_pull(self, alias, name, folder, repo, table):
        dry = self.nabi("pull", alias, "--dry-run")[0]
        self.assertIn(repo, dry)
        self.assertIn(name, dry)
        self.assertFalse(folder.exists())
        files = {n: b"NABIBIN1\x05\0\0\0" if n.endswith(".nabi") else n.encode() for n in table}
        hashes = {n: hashlib.sha256(data).hexdigest() for n, data in files.items()}
        sidecar = next(n for n in files if n.endswith(".ngram_q4"))

        def download(cmd, **kw):
            for name, data in files.items():
                self.assertIn(name, cmd)
                (folder / name).write_bytes(data)
            return subprocess.CompletedProcess(cmd, 0)

        with mock.patch.dict(table, hashes), mock.patch.object(pull, "downloader", return_value=["hf", "download"]), \
                mock.patch.object(ux.shutil, "disk_usage", return_value=mock.Mock(free=10**12)), \
                mock.patch.object(subprocess, "run", download):
            with mock.patch.dict(files, {sidecar: b"corrupt"}):
                status, _, error = self.main("pull", alias)
                self.assertEqual(status, 1)
                self.assertIn(sidecar, error)
                self.assertTrue((folder / ux.INCOMPLETE).exists())
            status, out, _ = self.main("pull", alias)
            self.assertEqual(status, 0)
            self.assertIn(f"{name} is ready. Next: nabi run {name}", out)
            self.assertFalse((folder / ux.INCOMPLETE).exists())
        self.assertRegex(self.nabi("list")[0], re.escape(name) + r" .* ready, needs a GPU")
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
            for cmd in (["run", alias, "Hello"], ["bench", str(folder)], ["serve", str(ux.nabi_file(folder))]):
                self.assertIn(f"{name} needs an NVIDIA GPU", self.nabi(*cmd, status=1)[1])
        (folder / sidecar).unlink()
        self.assertRegex(self.nabi("list")[0], re.escape(name) + r" .* incomplete")
        self.assertIn(f"lacks {sidecar}", self.nabi("run", alias, "Hello", status=1)[1])

    def pull(self, verify=0):
        """Pull with a fake downloader. The commands that ran, and what main() returned."""
        ran = []

        def run(cmd, **_):
            ran.append(cmd)
            if cmd[0] == "hf":
                name = "tokenizer.json" if "tokenizer.json" in cmd else "m.nabi"
                (Path(cmd[cmd.index("--local-dir") + 1]) / name).touch()
            return subprocess.CompletedProcess(cmd, 0 if cmd[0] == "hf" else verify, "", "")

        with mock.patch.object(pull, "downloader", return_value=["hf", "download"]), mock.patch.object(subprocess, "run", run), \
                mock.patch.object(ux.shutil, "disk_usage", return_value=mock.Mock(free=10**12)):
            return ran, self.main("pull", "qwen3-14b")

    def test_pull(self):
        ran, (status, out, _) = self.pull()
        self.assertEqual((status, len(ran)), (0, 3))
        self.assertEqual(ran[2][-4:-2], ["--expect-sha256", ux.MODELS["qwen3-14b"]["sha256"]])
        self.assertEqual(ran[2][-2:], ["--verify", str(self.models / "qwen3-14b" / "m.nabi")])
        self.assertIn("ready", out)

    def test_pull_reports_damage(self):
        _, (status, _, err) = self.pull(verify=1)
        self.assertEqual(status, 1)
        self.assertIn("damaged", err)
        self.assertIn("incomplete", self.nabi("list")[0])
        with self.assertRaisesRegex(ux.UxError, "incomplete"):
            ux.resolve_model("qwen3-14b")
        self.assertEqual(self.pull()[1][0], 0)
        self.assertIn("ready", self.nabi("list")[0])

    def test_pull_without_a_downloader(self):
        with mock.patch.object(pull, "downloader", return_value=None):
            status, _, err = self.main("pull", "qwen3-14b")
        self.assertEqual(status, 1)
        self.assertIn("huggingface_hub", err)

    def test_resolve(self):
        d = self.add()
        for what in ("qwen3-14b", str(d), str(d / "m.nabi")):
            self.assertEqual(ux.resolve_model(what)[1], d / "m.nabi")
        for what, text in (("qwen3-32b", "nabi pull"), ("nothing", "no model called"), ("./no.nabi", "no .nabi file")):
            with self.assertRaisesRegex(ux.UxError, text):
                ux.resolve_model(what)

    def test_local_folder_and_ambiguous_store(self):
        d = self.add("local")
        with mock.patch.dict(os.environ, NABI_HOME=str(self.home / "other")):
            previous = Path.cwd()
            try:
                os.chdir(d.parent)
                self.assertEqual(ux.resolve_model("local")[1], d / "m.nabi")
            finally:
                os.chdir(previous)
        (d / "second.nabi").touch()
        self.assertIn("multiple .nabi files", self.nabi("list")[0])
        with self.assertRaisesRegex(ux.UxError, "2 .nabi files"):
            ux.resolve_model("local")
        with self.assertRaisesRegex(ux.UxError, "no .nabi file"):
            ux.resolve_model(str(d / "tokenizer.json"))


class Tune(Case):
    def tune(self, gpus, name="qwen3-14b", lib=True, **k):
        so = self.home / "lib.so"
        if lib:
            so.touch()
        return ux.auto_tune(name, None, gpus=gpus, cuda_lib=so, **k)

    def test_gpu(self):
        t = self.tune([gpu()])
        self.assertEqual(ux.tune_args(t), ["--backend", "cuda", "--kv-quant", "q8", "--vram-target-gb", "7.9", "--spec"])
        self.assertEqual(t["notes"], [])
        t = self.tune([gpu(), gpu("P40", 25.77, 25.6, "6.1", index=1)], "qwen3-32b")
        self.assertEqual((t["backend"], ux.child_env(t)["CUDA_VISIBLE_DEVICES"]), ("cuda", "1"))

    def test_cpu_says_why(self):
        self.assertEqual(ux.tune_args(self.tune([])), ["--backend", "cpu", "--kv-quant", "q8", "--spec"])
        for gpus, k, text in (([gpu()], dict(name="qwen3-32b"), "needs about"), ([gpu(free=3)], {}, "3.0 GB free"),
                              ([gpu(cap="5.2")], {}, "Pascal")):
            t = self.tune(gpus, **k)
            self.assertEqual(t["backend"], "cpu")
            self.assertIn(text, t["notes"][0])
        (self.home / "lib.so").unlink()
        self.assertIn("not built", self.tune([gpu()], lib=False)["notes"][0])

    def test_choices_are_kept(self):
        t = self.tune([gpu()], backend="cuda", vram_target_gb=0, kv_quant="q4", spec=False)
        self.assertEqual(ux.tune_args(t), ["--backend", "cuda", "--kv-quant", "q4", "--vram-target-gb", "0"])


class Run(Case):
    def test_incomplete_reply_is_an_error(self):
        response = mock.MagicMock(status=200)
        response.__iter__.return_value = [b'data: {"choices":[{"delta":{"content":"short"}}]}\n']
        with mock.patch.object(ux.http.client, "HTTPConnection") as conn:
            conn.return_value.getresponse.return_value = response
            with self.assertRaisesRegex(RuntimeError, "ended the reply"):
                ux.chat(mock.Mock(port=1), "key", [], 128, lambda *_: None)
            conn.return_value.close.assert_called_once()

    def test_mock(self):
        out, err = self.nabi("run", "qwen3-14b", "Hello there", "--mock")
        self.assertEqual(out, "Mock reply to: Hello there\n")
        self.assertIn("mock mode", err)
        self.assertEqual(self.nabi("run", "qwen3-14b", "--mock", "--no-think", "Hello there")[0], out)
        self.assertEqual(self.nabi("run", "--mock", "Hello there")[0], out)
        self.assertEqual(self.nabi("run", "--mock", stdin="Hello there\n")[0], out)
        self.assertEqual(self.nabi("run", "--mock")[0], "Mock reply to: Hello\n")

    def test_repl(self):
        lines = iter(["Hello", "/clear", "", "/what", "Again", "/bye"])
        out = io.StringIO()
        with ux.ServerProcess(ux.build_serve_args(name="m", port=0, mock=True), ux.child_env(None, "k")) as server, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ux.repl(server, "k", "m", 100, read=lambda _: next(lines)), 0)
        for text in ("Mock reply to: Hello", "Started over", "Commands:", "Mock reply to: Again"):
            self.assertIn(text, out.getvalue())
        self.assertIsNotNone(server.proc.poll())

    def test_no_model(self):
        self.assertIn("nabi pull qwen3-14b", self.nabi("run", "qwen3-14b", "Hello", status=1)[1])
        self.assertIn("--mock", self.nabi("run", status=1, stdin="Hello")[1])

    def test_missing_tokenizer_is_explained(self):
        self.add(tokenizer=False)
        e2e.write_model(self.models / "qwen3-14b" / "m.nabi", fmt.P3250)
        err = self.nabi("run", "qwen3-14b", "Hello", "--backend", "cpu", status=1)[1]
        self.assertIn("Problem: tokenizer.json is missing", err)

    def test_a_tiny_model(self):
        """run and bench through the real engine on the CPU, with random weights."""
        spec, theta, _ = e2e.OTHERS["llama3"]
        spec = spec()
        top = max([*spec["model"]["vocab"].values(), *(a["id"] for a in spec["added_tokens"])])
        d = self.add()
        e2e.write_model(d / "m.nabi", fmt.P3250, dict(e2e.DIMS, hidden=256, kv_heads=2, head_dim=128, vocab=(top // 32 + 1) * 32),
                        False, 1e-5, theta)
        (d / "tokenizer.json").write_text(json.dumps(spec), encoding="utf-8")
        self.nabi("run", "qwen3-14b", "Hello", "--backend", "cpu", "--max-tokens", "4", "--", "--threads", "2")
        r = json.loads(self.nabi("bench", "--json", "--backend", "cpu", "--max-tokens", "8")[0])
        self.assertEqual((r["model"], r["backend"], r["new_tokens"], r["gpu"]), ("qwen3-14b", "cpu", 8, None))
        self.assertGreater(r["decode_tok_s"], 0)
        self.assertRegex(r["verification"]["sha256"], "^[0-9a-f]{64}$")
        self.assertEqual((r["verification"]["ok"], r["verification"]["published"]), (True, False))


class Serve(Case):
    def test_arguments(self):
        tune = dict(backend="cuda", kv_quant="q8", vram_target_gb=7.9, spec=True, gpu=gpu(), notes=[])
        a = sv.parse_args(ux.build_serve_args("/m/x.nabi", tune, "qwen3-14b", port=9000, no_think=True, extra=["--ctx", "2048"]))
        self.assertEqual((a.nabi, a.backend, a.kv_quant, a.vram_target_gb, a.spec), ("/m/x.nabi", "cuda", "q8", 7.9, True))
        self.assertEqual((a.model_name, a.host, a.port, a.no_think, a.ctx), ("qwen3-14b", "127.0.0.1", 9000, True, 2048))
        a = sv.parse_args(ux.build_serve_args("x.nabi", tune, extra=["--hot-tokens", "4096"]))
        self.assertEqual((a.spec, a.hot_tokens), (False, 4096))
        a = sv.parse_args(ux.build_serve_args(name="nabi-mock", port=0, mock=True))
        self.assertEqual((a.mock, a.port), (True, 0))

    def test_pro_kv(self):
        model = self.add() / "m.nabi"
        for cmd in ("run", "serve"):
            args = ux.parse_args([cmd, str(model), "--backend", "cpu", "--pro-kv"])
            name, path, tune = ux.prepare(args)
            a = sv.parse_args(ux.build_serve_args(path, tune, name))
            self.assertEqual((a.pro_kv, a.kv_quant), (True, "q8"))
            self.assertIn("--pro-kv", self.nabi(cmd, str(model), "--pro-kv", "--kv-quant", "fp16", status=2)[1])

    def test_urls(self):
        self.assertEqual(ux.serve_urls("0.0.0.0", 80), {"Web UI": "http://localhost:80/", "OpenAI": "http://localhost:80/v1",
                                                        "Ollama": "http://localhost:80"})
        self.assertEqual(ux.serve_urls("::1", 80)["Ollama"], "http://[::1]:80")

    def test_the_network_needs_a_key(self):
        self.assertIn("NABI_API_KEY", self.nabi("serve", "--mock", "--host", "0.0.0.0", status=1)[1])
        self.assertIn("API key", self.nabi("serve", "--mock", "--host", "::", "--api-key", " ", status=1)[1])
        self.assertIn("--port", self.nabi("serve", "--mock", "--port", "65536", status=1)[1])

    def test_launch_settings_cannot_be_overridden_after_separator(self):
        for args in (["--host", "localhost"], ["--port=1"], ["--api-key=example"], ["--nabi", "other.nabi"]):
            with self.subTest(args=args), self.assertRaisesRegex(ux.UxError, "managed by the launcher"):
                ux.build_serve_args(mock=True, extra=args)

    def test_mock_server_until_sigterm(self):
        p = subprocess.Popen([str(NABI), "serve", "--mock", "--port", "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            text = ""
            while "Ctrl-C" not in text:
                line = p.stdout.readline()
                self.assertTrue(line, text)
                text += line
            port = int(re.search(r"OpenAI +http://127\.0\.0\.1:(\d+)/v1\n", text)[1])
            self.assertIn("Web UI", text)
            self.assertIn("Ollama", text)
            self.assertTrue(ux.reachable(port, "/v1/models", "127.0.0.1", None))
            p.terminate()
            p.communicate(timeout=20)
            self.assertEqual(p.returncode, 0)
            self.assertFalse(ux.reachable(port, "/v1/models", "127.0.0.1", None))  # the child is gone too
        finally:
            p.kill()
            p.communicate()


class Bench(Case):
    def test_mock(self):
        r = json.loads(self.nabi("bench", "--mock", "--json")[0])
        self.assertEqual((r["mock"], r["backend"], r["verification"]["ok"], r["gpu"]), (True, "mock", True, None))
        self.assertGreater(r["new_tokens"], 1)
        self.assertIn("MOCK", self.nabi("bench", "--mock")[0])

    def test_power_counts_only_the_decoding(self):
        m = ux.PowerMeter(gpu())
        m.samples = [(0, 30), (10, 170), (11, 180)]
        self.assertEqual(m.average(9.5, 11.5), 175)
        self.assertIsNone(m.average(20, 30))


class Errors(unittest.TestCase):
    def test_cases(self):
        serve = "error: "
        for text, card, problem, fix in (
                (serve + "CUDA engine: device 0 has 3000000000 bytes free, 6010000000 are needed", gpu(free=3.0),
                 "does not fit in GPU memory (3.0 of 8.6 GB free on RTX 3060 Ti)", "--backend cpu"),
                ("CUDA engine: cudaMalloc(&p, n): out of memory", None, "does not fit in GPU memory", "nvidia-smi"),
                ("nabi: CUDA: unsupported model or insufficient VRAM or --kv-budget-mb for one page", None, "GPU memory", "smaller"),
                (serve + "[Errno 2] No such file or directory: '/m/tokenizer.json'", None, "tokenizer.json is missing", "nabi pull"),
                (serve + "--prompt needs --tokenizer (or use --prompt-ids)", None, "tokenizer.json is missing", "nabi pull"),
                (serve + "--backend cuda needs /x/build/libnabi_cuda.so, which does not exist. Build it with `make cuda-engine` (...)",
                 gpu(), "libnabi_cuda.so is missing", "make -j2 cuda-engine"),
                (serve + "/m/tokenizer.json: not the tokenizer of a Qwen, Llama 3 or Mistral 7B model", None, "not supported", "qwen3-14b"),
                (serve + "CUDA engine: unsupported dimensions: head_dim must be 128", None, "not supported", "supported model"),
                (serve + "CUDA engine: device 0 is sm_52; sm_61 is needed", gpu("GTX 980", cap="5.2"), "GTX 980 is sm_52", "--backend cpu"),
                ("no kernel image is available for execution on the device", gpu("RTX 2080", cap="7.5"), "7.5", "code=sm_75"),
                ("OSError: [Errno 98] Address already in use", None, "port", "--port"),
                ("out of memory", None, "RAM", "smaller"),
                ("Traceback\nerror: something odd", None, "something odd", "nabi doctor"),
                ("", None, "without a message", "nabi doctor")):
            with self.subTest(text):
                lines = ux.explain_error(text, card).splitlines()
                self.assertEqual([x.split(":")[0] for x in lines], ["Problem", "Fix"])
                self.assertIn(problem, lines[0])
                self.assertIn(fix, lines[1])


if __name__ == "__main__":
    unittest.main()

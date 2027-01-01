"""Relocatable release, user unit and streaming comparisons. CPU and loopback only."""
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import nabi_bench_compare as bc  # noqa: E402
import nabi_serve as sv  # noqa: E402
import nabi_ux as ux  # noqa: E402
import test_nabi_end_to_end as e2e  # noqa: E402
import test_nabi_moe as moe  # noqa: E402


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def command(self, *args, status=0, env=None):
        p = subprocess.run(args, cwd=self.tmp, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, status, p.stdout + p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        return p


@unittest.skipUnless(sys.platform == "linux" and platform.machine() == "x86_64", "Linux x86-64 release")
class Release(Case):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dist = Path(tmp.name) / "distribution files"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", SOURCE_DATE_EPOCH="1700000000")
        # A CPU-built placeholder only exercises explicit bundling and switching.
        # It is never loaded, and the CPU archive must remain independent of it.
        cls.placeholder = Path(tmp.name) / "fixture.so"
        subprocess.run([os.environ.get("CC", "cc"), "-shared", "-fPIC", "-x", "c", "-", "-o", cls.placeholder],
                       input=b"void nabi_cuda_create(void) {}\n", check=True)
        # This one is started, as the real engine is, to ask for its cards.
        cls.engine = Path(tmp.name) / "engine"
        subprocess.run([os.environ.get("CC", "cc"), "-x", "c", "-", "-o", cls.engine], check=True, input=b"""#include <stdio.h>
            static const char built_for[] = "NABI_QWEN4_ARCHS=80 86 89 120";
            int main(int n, char **v) { (void)v; return n == 2 ? puts(built_for + 17) < 0 : 1; }""")
        p = subprocess.run([ROOT / "scripts/build_release.sh", "--version", "test-1", "--out-dir", cls.dist,
                            "--cuda-lib", cls.placeholder, "--qwen4-engine", cls.engine],
                           env=env, capture_output=True, text=True, timeout=180)
        if p.returncode:
            raise AssertionError(p.stdout + p.stderr)
        cls.archive, = cls.dist.glob("*-cpu.tar.gz")
        cls.name = cls.archive.name.removesuffix(".tar.gz")

    def isolated(self, command, *args, status=0):
        # Only Python on PATH. No compiler, pre-existing cache, CUDA or checkout imports.
        python = self.tmp / "python3"
        if not python.exists():
            python.symlink_to(sys.executable)
        env = dict(PATH=str(self.tmp), HOME=str(self.tmp), OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")
        p = self.command(command, *args, "--json", env=env, status=status)
        self.assertNotIn("built without OpenMP", p.stderr)
        self.assertFalse((self.tmp / ".cache/nabi_run").exists())
        return json.loads(p.stdout)

    def test_archive_relocation_and_real_cpu_inference(self):
        subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], cwd=self.dist, check=True)
        with tarfile.open(self.archive) as tar:
            for item in tar:
                self.assertTrue(item.name == self.name or item.name.startswith(self.name + "/"))
                self.assertTrue(item.isfile() or item.isdir())
                self.assertEqual((item.uid, item.gid, item.mtime), (0, 0, 1700000000))
                self.assertNotRegex(item.name, r"(/src/|/include/|__pycache__|/\.env$|\.nabi$|libnabi_cuda\.so|nabi_qwen4_cuda$)")
        self.command("tar", "-xzf", self.archive)
        root = self.tmp / "new location"
        (self.tmp / self.name).rename(root)
        nabi = root / "bin/nabi"
        doctor = self.isolated(nabi, "doctor")
        self.assertTrue(doctor["ready"])
        self.assertFalse(doctor["build"]["compiler"])
        self.assertTrue(self.isolated(nabi, "bench", "--mock")["verification"]["ok"])
        self.assertEqual(self.isolated(nabi, "setup", "aider")["model"], "openai/qwen4-35b:2.9bit")
        self.command(sys.executable, "-B", root / "tools/nabi_bakeoff.py", "--mock", "--contexts", "4K", "--out", "demo")
        self.assertEqual(json.loads((self.tmp / "demo.json").read_text())["mode"], "mock")
        model = self.tmp / "tiny.nabi"
        e2e.write_model(model, e2e.fmt.P3250, dict(e2e.DIMS, vocab=320))
        (self.tmp / "tokenizer.json").write_text(json.dumps(e2e.toy.train(20)))
        run = self.isolated(nabi, "bench", model, "--backend", "cpu", "--max-tokens", "6")
        self.assertEqual((run["backend"], run["new_tokens"], run["verification"]["ok"]), ("cpu", 6, True))
        (root / "build/libnabi_sample.so").unlink()
        self.assertFalse(self.isolated(nabi, "doctor", status=1)["ready"])

    def test_packaged_moe_with_pro_kv(self):
        self.command("tar", "-xzf", self.archive)
        root = self.tmp / self.name
        for spec in ("NABI_V3_SPEC.md", "NABI_V4_SPEC.md", "QWEN4_NABI_V5.md"):
            self.assertTrue((root / "docs" / spec).is_file())
        dims = moe.moe_dims(4, 2, 128)
        model = moe.write_model(self.tmp / "tiny-moe.nabi", dims, moe.make_tensors(dims))
        # Cross the 16-token calibration window in the relocated native CLI.
        prompt = ",".join(map(str, range(1, 18)))
        run = self.isolated(root / "build/nabi", "--nabi", model, "--backend", "cpu", "--prompt", prompt,
                            "--kv-quant", "q4", "--pro-kv", "--threads", "2", "--max-tokens", "5")
        self.assertEqual((run["version"], run["num_experts"], run["num_experts_per_tok"]), (4, 4, 2))
        self.assertEqual((run["kv_quant"], run["pro_kv"], run["new_tokens"]), ("q4", True, 5))

    def test_one_command_install_repeat_and_tamper(self):
        prefix = self.tmp / "some prefix"
        for _ in range(2):
            self.command(self.dist / "install.sh", "--prefix", prefix.name)
        self.assertTrue(self.isolated(prefix / "bin/nabi", "doctor")["ready"])
        copy = self.tmp / "copy"
        shutil.copytree(self.dist, copy)
        with (copy / self.archive.name).open("ab") as f:
            f.write(b"corruption")
        self.command(copy / "install.sh", "--prefix", self.tmp / "bad", status=1)
        self.assertFalse((self.tmp / "bad").exists())
        self.command("tar", "-xzf", self.archive)
        root = self.tmp / self.name
        (root / ".env").write_text("unrelated local file")
        self.command(root / "install.sh", "--prefix", self.tmp / "second")
        self.assertFalse(list((self.tmp / "second").rglob(".env")))
        (root / "bin/nabi").write_text("broken")
        self.command(root / "install.sh", "--prefix", prefix, status=1)
        self.assertTrue(self.isolated(prefix / "bin/nabi", "doctor")["ready"])

    def test_installer_preserves_unrelated_files(self):
        (self.tmp / "bin").mkdir()
        other = self.tmp / "bin/nabi"
        other.write_text("keep")
        self.command(self.dist / "install.sh", "--prefix", self.tmp, status=1)
        self.assertEqual(other.read_text(), "keep")

    def test_explicit_cuda_bundle_and_rollback(self):
        env = dict(os.environ, HOME=str(self.tmp), PREFIX="")
        link = self.tmp / ".local/bin/nabi"
        self.command(self.dist / "install.sh", env=env)
        cpu = link.resolve()
        self.assertFalse((cpu.parents[1] / "build/libnabi_cuda.so").exists())
        self.assertFalse((cpu.parents[1] / "build/nabi_qwen4_cuda").exists())
        self.command(self.dist / "install.sh", "--cuda", env=env)
        self.assertEqual((link.resolve().parents[1] / "build/libnabi_cuda.so").read_bytes(), self.placeholder.read_bytes())
        self.assertEqual((link.resolve().parents[1] / "build/nabi_qwen4_cuda").read_bytes(), self.engine.read_bytes())
        self.assertTrue((link.resolve().parents[1] / "tools/qwen4_run.py").is_file())
        self.assertIn("MANIFEST", self.command(link, "warm", "--list", env=env).stdout)
        self.command(self.dist / "install.sh", env=env)
        self.assertEqual(link.resolve(), cpu)
        self.assertFalse((cpu.parents[1] / "build/nabi_qwen4_cuda").exists())
        self.assertTrue(self.isolated(link, "doctor")["ready"])
        self.command(ROOT / "scripts/build_release.sh", "--cuda-lib", self.archive, "--out-dir", self.tmp, status=1)
        # an engine for one card is not for a release
        self.assertIn("80 86 89 120", self.command(ROOT / "scripts/build_release.sh", "--qwen4-engine", self.placeholder, "--out-dir", self.tmp, status=1).stderr)


class DockerEntrypoint(Case):
    """Run the actual entrypoint and model lookup against an isolated CLI stand-in."""

    def setUp(self):
        super().setUp()
        kit = self.tmp / "release kit"
        (kit / "bin").mkdir(parents=True)
        (kit / "tools").mkdir()
        shutil.copy(ROOT / "tools/nabi_pull.py", kit / "tools")
        cli = kit / "bin/nabi"
        cli.write_text("#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
        cli.chmod(0o755)
        (self.tmp / "nabi").symlink_to(cli)
        self.entry = ROOT / "scripts/docker-entrypoint.sh"
        self.env = dict(PATH=f"{self.tmp}:{os.environ['PATH']}", HOME=str(self.tmp), NABI_HOME=str(self.tmp / ".nabi"))

    def test_requires_key_before_pull_and_preserves_cli_arguments(self):
        p = self.command(self.entry, "serve", env=self.env, status=2)
        self.assertIn("NABI_API_KEY", p.stderr)
        self.assertFalse(p.stdout)
        args = ["run", "--mock", "two words"]
        self.assertEqual(json.loads(self.command(self.entry, *args, env=self.env).stdout), args)

    def test_startup_resumes_an_incomplete_model_and_starts_offline_when_ready(self):
        self.env.update(NABI_MODEL="qwen4-35b:2.9bit", NABI_API_KEY="test-only", NABI_KV="pro-q4", NABI_CTX="524288", NABI_WARM="saved")
        def start():
            result = self.command(self.entry, "serve", env=self.env)
            self.assertNotIn(self.env["NABI_API_KEY"], result.stdout + result.stderr)
            return [json.loads(line) for line in result.stdout.splitlines()]
        alias = self.env["NABI_MODEL"]
        pull = ["pull", alias]
        serve = ["serve", alias, "--backend", "cuda", "--host", "0.0.0.0", "--port", "8080", "--no-think",
                 "--ctx", "524288", "--kv", "pro-q4", "--warm", "saved"]
        self.assertEqual(start(), [pull, serve])
        folder = Path(self.env["NABI_HOME"]) / "models" / ux.MODELS[alias]["folder"]
        folder.mkdir(parents=True)
        for name in ux.MODELS[alias]["v5"]:
            (folder / name).touch()
        self.assertEqual(start(), [serve])
        (folder / ux.INCOMPLETE).touch()
        self.assertEqual(start(), [pull, serve])


class Service(Case):
    def test_instances_use_the_launcher_and_loopback(self):
        unit = ROOT / "deploy/nabi-server@.service"
        text = unit.read_text()
        self.assertIn("EnvironmentFile=%h/.config/nabi/%i.env", text)
        self.assertIn("WantedBy=default.target", text)
        line, = [s.split("=", 1)[1] for s in text.splitlines() if s.startswith("ExecStart=")]
        for port, index, model in [("8081", "0", "qwen3-14b"), ("8082", "1", "qwen3-32b")]:
            example = (unit.parent / f"{port}.env.example").read_text()
            env = dict(s.split("=", 1) for s in example.splitlines() if s and not s.startswith("#"))
            self.assertEqual((env["CUDA_VISIBLE_DEVICES"], env["NABI_MODEL"]), (index, model))
            argv = shlex.split(line.replace("%i", port).replace("${NABI_MODEL}", model))
            self.assertEqual(argv[0], "%h/.local/bin/nabi")
            args = ux.parse_args(argv[1:])
            self.assertEqual((args.command, args.model, args.host, args.port, args.backend),
                             ("serve", model, "127.0.0.1", int(port), "cuda"))



class Streams(unittest.TestCase):
    def test_ttft_reasoning_usage_and_decode_window(self):
        stream = [b": keep-alive", b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}',
                  b'data: {"choices":[{"delta":{"reasoning_content":"x"}}]}',
                  b'data: {"choices":[{"delta":{"content":" answer"}}]}',
                  b'data: {"choices":[{"finish_reason":"stop"}]}',
                  b'data: {"choices":[],"usage":{"completion_tokens":11,"prompt_tokens":6,'
                  b'"prompt_tokens_details":{"cached_tokens":4}}}', b"data: [DONE]"]
        times = iter([0.01, 0.02, 0.125, 0.625, 0.7, 1.0, 1.5])
        run = bc.read_stream(stream, False, 0, times.__next__)
        self.assertEqual((run["ttft_ms"], run["decode_ms"], run["elapsed_ms"], run["tok_s"]), (125, 500, 1500, 20))
        self.assertEqual((run["prompt_tokens"], run["cached_tokens"], run["completion_tokens"]), (6, 4, 11))
        self.assertEqual(run["output_sha256"], hashlib.sha256(b"x answer").hexdigest())

    def test_ollama_uses_eval_count_and_llama_can_report_timings(self):
        stream = [b'{"message":{"content":""}}', b'{"message":{"thinking":"abc"}}',
                  b'{"message":{"content":"def"}}', b'{"done":true,"eval_count":5,"prompt_eval_count":9}']
        run = bc.read_stream(stream, True, 0, iter([0.1, 0.25, 0.5, 1]).__next__)
        self.assertEqual((run["ttft_ms"], run["tok_s"], run["prompt_tokens"]), (250, 16, 9))
        stream = [b'data:{"choices":[{"delta":{"content":"text"}}],"timings":{"predicted_n":1}}',
                  b'data: {"timings":{"predicted_n":4}}', b'data: [DONE]']
        run = bc.read_stream(stream, False, 0, iter([0.1, 0.2, 0.3]).__next__)
        self.assertEqual(run["completion_tokens"], 4)
        self.assertIsNone(run["tok_s"])  # only one content chunk

    def test_rejects_truncation_stream_errors_and_missing_counts(self):
        text = b'data: {"choices":[{"delta":{"content":"x"}}]}'
        for ollama, stream in [(False, [text]), (False, [text, b"data: [DONE]"]),
                               (True, [b'{"done":true,"error":"upstream failure"}']),
                               (True, [b'{"message":{"content":"x"}}']), (True, [b'{"eval_count":2,"done":true}'])]:
            with self.subTest(stream=stream), self.assertRaises(ValueError):
                bc.read_stream(stream, ollama, 0)

    def test_peak_memory_and_only_live_decode_watts(self):
        meter = bc.GpuMeter("1", 0.1)
        meter.samples = [(-1, 9999, 500), (0.1, 7000, 30), (0.3, 6900, 150), (0.4, None, None),
                         (0.6, 6000, 0), (0.7, 6800, 170), (0.9, 6100, 50), (1.1, 9900, 900)]
        run = dict(ttft_ms=250, decode_ms=500, elapsed_ms=1000, tok_s=80)
        meter.report(run, 0)
        self.assertEqual((run["vram_mib"], run["power_samples"], run["watts"], run["tok_s_per_w"]),
                         (7000, 2, 160, 0.5))
        meter.report(run, 3)
        self.assertIsNone(run["tok_s_per_w"])
        self.assertIsNone(run["vram_mib"])
        for bad in ["[N/A]", "nan", "inf", "-100"]:
            self.assertIsNone(bc.smi_value(bad))

    def test_no_gpu_tool_is_optional(self):
        with mock.patch.object(bc.subprocess, "run", side_effect=FileNotFoundError):
            meter = bc.GpuMeter("0", 0.01)
            meter.poll()
        self.assertEqual(meter.samples, [])


class Compare(Case):
    def tool(self, *args, **kwargs):
        return self.command(sys.executable, "-I", "-B", ROOT / "tools/nabi_bench_compare.py", *args, **kwargs)

    def test_mock_is_reproducible_and_explicit(self):
        for prefix in ("one", "two"):
            self.tool("--mock", "--runs", "2", "--seed", "19", "--out", prefix, env=dict(PATH=str(self.tmp)))
        for ext in ("json", "md"):
            self.assertEqual((self.tmp / f"one.{ext}").read_bytes(), (self.tmp / f"two.{ext}").read_bytes())
        data = json.loads((self.tmp / "one.json").read_text())
        self.assertTrue(data["mock"])
        self.assertEqual(data["order"], [["NaBi", "Ollama", "llama.cpp"], ["Ollama", "llama.cpp", "NaBi"]])
        self.assertTrue(all(r["summary"]["watts"] is None for r in data["results"]))
        md = (self.tmp / "one.md").read_text()
        for word in ("MOCK", "TTFT", "VRAM", "Watts", "tok/s/W", "PRO-KV"):
            self.assertIn(word, md)

    def start_server(self, backend, key):
        server = sv.Server(backend, api_key=key)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(server.close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def test_authenticated_http_both_protocols_and_fake_smi(self):
        # A local NaBi mock handles both /v1/chat/completions and /api/chat.
        prompt, answer, key = "¿Por qué?", "0123456789" * 5, "test-only-value"
        base = self.start_server(sv.MockBackend({prompt: answer}, delay=0.004), key)
        smi = self.tmp / "nvidia-smi"
        smi.write_text("#!/bin/sh\n[ \"$1\" = '--id=1' ] || exit 2\n"
                       "echo '0, GPU-aa, wrong, 500, 9999, 500'\n"
                       "echo '1, GPU-bb, test, 500, 6000, 125'\n")
        smi.chmod(0o755)
        env = dict(PATH=str(self.tmp), NABI_API_KEY=key, OLLAMA_API_KEY=key, LLAMA_CPP_API_KEY=key)
        self.tool("--nabi-url", base + "/v1/", "--nabi-model", "nabi-mock", "--ollama-url", base,
                  "--llama-url", base + "/v1/chat/completions", "--runs", "1", "--warmup", "0",
                  "--prompt", prompt, "--gpu", "1", "--sample-ms", "10", "--out", "live", env=env)
        for ext in ("md", "json"):
            self.assertNotIn(key, (self.tmp / f"live.{ext}").read_text())
        data = json.loads((self.tmp / "live.json").read_text())
        self.assertFalse(data["mock"])
        self.assertEqual(len(data["results"]), 3)
        for result in data["results"]:
            run, = result["runs"]
            self.assertEqual((run["gpu"]["index"], run["vram_mib"], run["watts"]), ("1", 6000, 125))
            self.assertAlmostEqual(run["tok_s_per_w"], run["tok_s"] / 125)
            self.assertGreater(run["ttft_ms"], 0)
            self.assertEqual(run["output_sha256"], hashlib.sha256(answer.encode()).hexdigest())
            request = result["request"]
            self.assertEqual(request["messages"], [{"role": "user", "content": prompt}])
            settings = request.get("options", request)
            self.assertEqual((settings["temperature"], settings["seed"]), (0, 42))
        p = self.tool("--nabi-url", base, "--out", "unauthorized", env=dict(PATH=str(self.tmp)), status=1)
        self.assertIn("HTTP 401", p.stderr)
        self.assertFalse((self.tmp / "unauthorized.json").exists())

    def test_prokv_import_filters_baselines_and_recomputes_ratios(self):
        path = self.tmp / "timings.json"
        cpu = dict(kv="q4-pro", tokens=4096, prefill_s=30, first_s=60, disk_s=3, ram_s=[0.25, 1, 0.5],
                   bit_exact=True, speedup_disk=999)
        gpu = dict(quant="q8", tokens=8192, cold_median_s=24, disk_s=4, ram_s=2, bit_exact=True)
        path.write_text(json.dumps(dict(rows=[dict(cpu, kv="q4"), cpu, gpu])))
        self.tool("--mock", "--prokv-json", path, "--out", "imported")
        source, = json.loads((self.tmp / "imported.json").read_text())["prokv"]
        self.assertEqual(source["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        c, g = source["rows"]
        self.assertEqual((c["first_speedup"], c["disk_speedup"], c["ram_speedup"]), (0.5, 10, 60))
        self.assertEqual((g["disk_speedup"], g["ram_speedup"]), (6, 12))
        for bad in (dict(cpu, bit_exact=False), dict(cpu, ram_s=[]), dict(cpu, disk_s=0), dict(cpu, kv="fp16")):
            path.write_text(json.dumps(dict(rows=[bad])))
            with self.assertRaises(ValueError):
                bc.prokv_receipt(path)

    def test_prokv_endpoint_needs_matched_uncached_and_restored_runs(self):
        cold = dict(prompt_tokens=120, cached_tokens=0, model="m", output_sha256="a")
        hit = dict(cold, cached_tokens=119)
        base = dict(summary=dict(ttft_ms=100), runs=[cold])
        other = dict(summary=dict(ttft_ms=5), runs=[hit])
        self.assertEqual(bc.prokv_ttft(base, other), 20)
        for bad in (dict(hit, cached_tokens=0), dict(hit, output_sha256="b"), dict(hit, model="x")):
            with self.assertRaises(ValueError):
                bc.prokv_ttft(base, dict(other, runs=[bad]))

    def test_paired_prokv_http_measurements(self):
        class Restored(sv.MockBackend):
            def begin(self, ids):
                super().begin(ids)
                self.history = ids[:-1]
                return len(self.history)

        cold = self.start_server(sv.MockBackend(), "cold-key")
        hit = self.start_server(Restored(), "hit-key")
        env = dict(PATH=str(self.tmp), NABI_API_KEY="cold-key", NABI_PROKV_API_KEY="hit-key")
        self.tool("--nabi-url", cold, "--prokv-url", hit, "--nabi-model", "nabi-mock",
                  "--runs", "2", "--out", "paired", env=env)
        data = json.loads((self.tmp / "paired.json").read_text())
        base, restore = (r["summary"] for r in data["results"])
        self.assertEqual(restore["cached_tokens"], base["prompt_tokens"] - 1)
        self.assertAlmostEqual(data["prokv_ttft_speedup"], base["ttft_ms"] / restore["ttft_ms"])
        self.assertIn("Check prompt lengths", (self.tmp / "paired.md").read_text())
        self.tool("--nabi-url", cold, "--prokv-url", cold + "/v1", status=1)

    def test_separate_servers_merge_offline_with_matching_controls(self):
        url = self.start_server(sv.MockBackend(), None)
        env = dict(PATH=str(self.tmp))
        for name, option in (("nabi", "--nabi-url"), ("ollama", "--ollama-url"), ("llama.cpp", "--llama-url")):
            self.tool("--only", name, option, url, "--nabi-model", "nabi-mock",
                      "--runs", "1", "--warmup", "0", "--out", name, env=env)
        self.tool("--merge", "ollama.json", "nabi.json", "llama.cpp.json", "--out", "merged", env=env)
        merged = json.loads((self.tmp / "merged.json").read_text())
        self.assertEqual([r["name"] for r in merged["results"]], ["NaBi", "Ollama", "llama.cpp"])
        self.assertEqual(merged["results"][0]["source"]["sha256"],
                         hashlib.sha256((self.tmp / "nabi.json").read_bytes()).hexdigest())
        self.assertIn("Separate server runs", (self.tmp / "merged.md").read_text())
        other = json.loads((self.tmp / "ollama.json").read_text())
        for change in (dict(seed=99), dict(prompt_sha256="different"), dict(mock=True), dict(gpu="1")):
            (self.tmp / "bad.json").write_text(json.dumps(dict(other, **change)))
            with self.assertRaises(ValueError):
                bc.merge([self.tmp / "nabi.json", self.tmp / "bad.json"])

    def test_bad_inputs(self):
        for args in (["--runs", "0"], ["--timeout", "nan"], ["--json", "same", "--markdown", "same"],
                     ["--mock", "--gpu", "0"]):
            self.tool(*args, status=2)
        p = self.tool("--nabi-url", "http://user:private@localhost", status=1)
        self.assertNotIn("private", p.stderr)


if __name__ == "__main__":
    unittest.main()

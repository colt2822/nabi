"""No network, models or GPU needed. Test the receipt protocol and the native adapters."""
import contextlib
import io
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import nabi_bakeoff as bench
import nabi_bakeoff_data as data
import nabi_bakeoff_engines as engines
import nabi_humaneval as he

CARD = {"uuid": "GPU-1", "name": "fixture", "memory.total": "24576", "driver_version": "test"}


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.out = self.tmp / "report"

    def run_bench(self, *args, status=0):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            code = bench.main(["--out", str(self.out), "--root", str(self.tmp), *map(str, args)])
        self.assertEqual(code, status, err.getvalue())
        contents = self.out.with_suffix(".json").read_text()
        self.assertNotIn("NaN", contents)
        return json.loads(contents), self.out.with_suffix(".md").read_text()


class Plans(Case):
    def test_mock_is_reproducible(self):
        report, md = self.run_bench("--mock")
        self.assertEqual(self.run_bench("--mock"), (report, md))
        self.assertIn("OFFLINE MOCK", md)
        self.assertFalse(report["verified"])
        self.assertEqual({r["engine"] for r in report["rows"]}, {"nabi", "llama.cpp", "exl3"})
        for ctx in (4096, 65536, 262144, 524288):
            rows = [r for r in report["rows"] if r["suite"] == "ladder" and r["context"] == ctx]
            self.assertEqual(len(rows), 5)
            self.assertEqual({r["prompt_tokens"] for r in rows}, {ctx - 512})
            self.assertEqual({r["repeats"] for r in rows}, {3 if ctx <= 65536 else 1})
            self.assertEqual(len({r["prompt_sha256"] for r in rows}), 1)
            self.assertTrue(all(r["status"] == "mock" and "decode_tok_s" not in r for r in rows))
        quality = [r for r in report["rows"] if r["suite"] == "humaneval"]
        self.assertEqual(len(quality), 4)
        self.assertTrue(all(r["samples"] == quality[0]["samples"] and "passed" not in r for r in quality))

    def test_exact_real_token_bytes(self):
        path = self.tmp / "input.u32"
        ids = array("I", range(9000))
        path.write_bytes(ids.tobytes())
        r, md = self.run_bench("--dry-run", "--suite", "ladder", "--ids", path, "--contexts", "4k", "8192",
                               "--tokens", "128", "--runs", "2", "--only", "exl3")
        self.assertIn("DRY RUN", md)
        self.assertEqual(len(r["rows"]), 2)
        self.assertEqual(r["rows"][1]["prompt_sha256"], data.sha(ids[:8192-128].tobytes()))
        self.assertEqual(r["inputs"]["ids_sha256"], data.sha(path.read_bytes()))
        self.assertFalse(r["verified"])
        for bad in (b"", b"abc", ids[:2048].tobytes(), array("I", [engines.VOCAB] * 4096).tobytes()):
            path.write_bytes(bad)
            r, md = self.run_bench("--dry-run", "--suite", "ladder", "--ids", path, "--contexts", "4K", status=1)
            self.assertFalse(r["rows"])
            self.assertEqual(r["status"], "failed")

    def test_input_guards(self):
        for args in (["--contexts", "512K", "4K"], ["--tokens", "4096"], ["--he-limit", "165"], ["--runs", "0"],
                     ["--allow-code", "--mock"], ["--grade", "missing"], ["--mock", "--prepare-data"],
                     ["--grade", "bakeoff.json", "--allow-code"]):
            with self.subTest(args=args), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                bench.parse_args(args)

    def test_same_visible_gpu(self):
        query = "2, GPU-ab12, example, 1.2, 24576, 2500, 330\n"
        with mock.patch.dict(bench.os.environ, CUDA_VISIBLE_DEVICES="2"), \
                mock.patch.object(subprocess, "check_output", return_value=query) as smi:
            self.assertEqual(bench.device(None)["uuid"], "GPU-ab12")
            self.assertIn("--id=2", smi.call_args.args[0])
        with mock.patch.dict(bench.os.environ, CUDA_VISIBLE_DEVICES="0"), \
                mock.patch.object(subprocess, "check_output", return_value=query):
            with self.assertRaisesRegex(ValueError, "outside"):
                bench.device("2")
        with mock.patch.object(subprocess, "check_output", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(ValueError, "nvidia-smi"):
                bench.device("0")

    def test_missing_inputs_do_not_initiate_downloads(self):
        with mock.patch.object(data, "fetch_models") as fetch:
            r, md = self.run_bench("--fetch-models", status=1)
            self.assertIn("--prepare-data", md)
            self.assertEqual(r["rows"], [])
            fetch.assert_not_called()

    def test_no_results_on_missing_or_mismatched_hash(self):
        packs = data.packs(data.MODELS, "llama.cpp")
        m = packs[0]
        path = self.tmp / "manifest.json"
        last, = set(m["sha256"]) - {m["weights"]}
        first, m["weights"] = m["weights"], last
        path.write_text(json.dumps([m]))
        with self.assertRaisesRegex(ValueError, "first GGUF"):
            data.packs(path, None)
        m["weights"] = first
        del m["sha256"][last]
        path.write_text(json.dumps([m]))
        with self.assertRaisesRegex(ValueError, "missing hash"):
            data.packs(path, None)
        m["weights"] = "gguf"
        m["sha256"] = {"gguf": data.sha(b"correct")}
        path.write_text(json.dumps([m]))
        (self.tmp / m["directory"]).mkdir()
        (self.tmp / m["directory"] / "gguf").write_bytes(b"changed")
        corpus = self.tmp / "prompt.u32"
        corpus.write_bytes(bytes(4096 * 4))
        with mock.patch.object(bench, "device", return_value=CARD), mock.patch.object(bench, "measure") as run:
            r, md = self.run_bench("--suite", "ladder", "--contexts", "4K", "--manifest", path, "--ids", corpus, status=1)
        self.assertIn("SHA-256 mismatch", md)
        self.assertFalse(r["verified"] or r["rows"])
        run.assert_not_called()

    def test_split_retry_is_separate_and_only_after_oom(self):
        corpus = self.tmp / "ids"
        corpus.write_bytes(bytes(4096 * 4))
        with mock.patch.object(bench, "device", return_value=CARD), \
                mock.patch.object(data, "verify_pack"), mock.patch.object(bench, "measure", side_effect=[
                    dict(status="oom", error="allocation failed"), dict(status="timeout", error="time limit"),
                    dict(status="error", error="unrelated")]):
            r, md = self.run_bench("--suite", "ladder", "--only", "llama.cpp", "--llama-server", sys.executable,
                                   "--contexts", "4K", "--ids", corpus, "--split-on-oom", status=1)
        self.assertEqual([(v["mode"], v["status"]) for v in r["rows"]],
                         [("plain", "oom"), ("split", "timeout"), ("plain", "error")])
        self.assertIn("incomplete", md)
        self.assertIn("OOM", md)
        self.assertEqual(len({x["prompt_sha256"] for x in r["rows"]}), 1)


class Adapters(Case):
    def test_request_memory_and_decode_power(self):
        meter = bench.GpuMeter("GPU-1", 0.1)
        # Ignore load and teardown. Count prefill memory but exclude prefill power.
        meter.samples = [(1, 21500, 350), (3, 18500, 330), (4.5, 17500, 240),
                         (4.75, 17500, 260), (5.1, 21600, 350)]
        sample = dict(begin=2, end=5, tokens=176, decode_s=1)
        bench.telemetry(meter, sample)
        self.assertEqual((sample["board_samples"], sample["power_samples"]), (3, 2))
        self.assertEqual((sample["vram_mib"], sample["watts"], sample["tok_s_per_w"]), (18500, 250, 0.7))
        eos = dict(begin=2, end=3, tokens=1, decode_s=0)
        bench.telemetry(meter, eos)
        self.assertIsNone(eos["tok_s_per_w"])

    def test_timing_and_guards(self):
        case = bench.Workload("ladder", 4096, [[7] * 4092], 4, 2)
        sample = dict(ids=[3, 1, 4, 1], prompt_tokens=4092, tokens=4, prefill_s=2, decode_s=0.5, watts=242, vram_mib=18000)
        engines.validate(sample, 4092, 4, True)
        for change in (dict(tokens=3), dict(prompt_tokens=4091), dict(prefill_s=float("nan")), dict(decode_s=0),
                       dict(ids=[-1, 0, 1, 2]), dict(ids=[2, 3], tokens=2)):
            with self.assertRaises(ValueError):
                engines.validate(dict(sample, **change), 4092, 4, True)
        row = dict(samples=[sample, dict(sample, decode_s=1, vram_mib=19000, watts=None)])
        bench.summarize(row, case, case.describe()["prompts"], None)
        self.assertEqual((row["prefill_tok_s"], row["decode_tok_s"], row["watts"], row["peak_mib"]),
                         (2046, 4.5, 242, 19000))
        self.assertEqual(bench.worker_status("CUDA out of memory")[0], "oom")
        self.assertEqual(bench.worker_status("invalid model")[0], "error")

    def test_llama_token_protocol(self):
        adapter = engines.Llama.__new__(engines.Llama)
        adapter.ctx = 5
        adapter.proc = mock.Mock()
        adapter.proc.poll.return_value = None
        reply = dict(timings=dict(prompt_n=3, predicted_n=2, prompt_ms=25, predicted_ms=8), tokens=[7, 8])
        adapter.http = mock.Mock(return_value=(200, reply))
        r = adapter.generate([4, 5, 6], 2, True, 42)
        endpoint, body = adapter.http.call_args.args
        self.assertEqual((endpoint, body["prompt"], body["n_predict"]), ("/completion", [4, 5, 6], 2))
        self.assertEqual((body["cache_prompt"], body["ignore_eos"], body["temperature"]), (False, True, 0))
        self.assertEqual((r["prefill_s"], r["decode_s"]), (0.025, 0.008))
        reply["timings"]["cache_n"] = 1
        with self.assertRaisesRegex(RuntimeError, "caching"):
            adapter.generate([4, 5, 6], 2, True, 42)
        reply["timings"]["cache_n"] = 0
        reply.update(truncated=True, tokens_predicted=2, tokens_evaluated=3)
        self.assertEqual(adapter.generate([4, 5, 6], 2, True, 42)["ids"], [7, 8])
        reply.update(tokens_evaluated=2)
        with self.assertRaises(RuntimeError):
            adapter.generate([4, 5, 6], 2, True, 42)
        reply.update(tokens_evaluated=3, tokens_predicted=1)
        with self.assertRaises(RuntimeError):
            adapter.generate([4, 5, 6], 2, True, 42)

    def test_exl3_ids_stop_and_cache(self):
        adapter = engines.EXL3.__new__(engines.EXL3)
        adapter.ex, adapter.torch, adapter.gen, adapter.serial = mock.Mock(), mock.Mock(), mock.Mock(), 0
        adapter.ex.Job.return_value.new_tokens = 2
        seq = mock.Mock()
        seq.sequence_ids.torch_slice.return_value.flatten.return_value.tolist.return_value = [7, 248046]
        adapter.ex.Job.return_value.sequences = [seq]
        adapter.gen.num_remaining_jobs.return_value = 1
        event = dict(eos=True, cached_tokens=0, prompt_tokens=2, new_tokens=2, eos_reason="stop_token")
        adapter.gen.iterate.return_value = [event]
        r = adapter.generate([5, 6], 8, False, 42)
        self.assertEqual(adapter.torch.tensor.call_args.args[0], [[5, 6]])
        self.assertEqual(adapter.ex.Job.call_args.kwargs["stop_conditions"], list(engines.EOS))
        self.assertEqual(r["ids"], [7, 248046])
        event["cached_tokens"] = 1
        with self.assertRaisesRegex(RuntimeError, "reused"):
            adapter.generate([5, 6], 8, True, 42)
        self.assertEqual(adapter.ex.Job.call_args.kwargs["stop_conditions"], [])
        self.assertEqual([call.kwargs["cache_salt"] for call in adapter.ex.Job.call_args_list], ["1", "2"])

    def test_worker_timeout(self):
        worker = self.tmp / "slow.py"
        worker.write_text("import time\ntime.sleep(60)\n")
        a = bench.parse_args(["--timeout", "1"])
        case = bench.Workload("ladder", 4096, [[1] * 4092], 4)
        with mock.patch.object(bench, "WORKER", worker), mock.patch.object(bench.GpuMeter, "poll"):
            r = bench.measure({}, case, a, "GPU-1")
        self.assertEqual(r["status"], "timeout")

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Qwen4 runner requires numpy")
    def test_pinned_nabi_subprocess(self):
        runner = self.tmp / "fixture"
        runner.write_text(r"""#!/usr/bin/env python3
import json, sys, os
opts = dict(zip(sys.argv[1::2], sys.argv[2::2]))
assert opts['--prewarm-ngram'] == opts['--keep-cached'] == '1'
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-1'
print(json.dumps(dict(max_seq=int(opts['--max-seq']), kv=opts['--kv'])), flush=True)
for line in sys.stdin:
    command, n, graph, spec, path = line.split()
    assert command == 'bench' and graph == '1' and spec in ('0', '3')
    size = os.path.getsize(path) // 4
    assert size in (128, 4088)
    print(json.dumps(dict(prompt=size, tokens=int(n), ids=list(range(int(n))), prefill_s=2,
                          wall_decode_s=0.5, accepted=0, drafted=0)), flush=True)
""")
        runner.chmod(0o755)
        files = {"model.nabi": b"weight", "table.ngram_q4": b"table", "tokenizer.json": b"{}"}
        for name, content in files.items():
            (self.tmp / name).write_bytes(content)
        m = dict(id="fixture", engine="nabi", directory=".", weights="model.nabi", ngram="table.ngram_q4",
                 kv="pro-q4", sha256={k: data.sha(v) for k, v in files.items()})
        manifest = self.tmp / "pack.json"
        manifest.write_text(json.dumps([m]))
        ids = self.tmp / "input.u32"
        ids.write_bytes(bytes(4096 * 4))
        with mock.patch.object(data, "TOKENIZER", data.sha(b"{}")), mock.patch.object(bench, "device", return_value=CARD), \
                mock.patch.object(bench.GpuMeter, "poll"):
            r, md = self.run_bench("--manifest", manifest, "--nabi-engine", runner, "--suite", "ladder",
                                   "--ids", ids, "--contexts", "4K", "--runs", "2", "--tokens", "8")
        self.assertTrue(r["verified"])
        plain, hybrid = r["rows"]
        self.assertEqual(plain["decode_tok_s"], 14)
        self.assertEqual(plain["prefill_tok_s"], 2044)
        self.assertIsNone(plain["peak_mib"])
        self.assertTrue(hybrid["matches_plain"])
        self.assertEqual(plain["prompt_sha256"], hybrid["prompt_sha256"])
        self.assertIn("2,044.0", md)


class HumanEval(Case):
    def setUp(self):
        super().setUp()
        self.task = dict(task_id="test", prompt="def f(x):\n    '''Add one.'''\n", entry_point="f",
                         test="def check(f): assert f(0) == 1")

    def test_input_and_extraction(self):
        self.assertIn("def f(x)", he.prompt(self.task))
        self.assertNotIn(self.task["test"], he.prompt(self.task))
        self.assertTrue(he.prompt(self.task).endswith("<think></think>"))
        body = "    return x + 1"
        full = "def f(x):\n" + body + "\n"
        self.assertEqual(he.program(self.task, body), self.task["prompt"] + body)
        answer = f"```python\n{full}```\n```py\nother code\n```"
        self.assertEqual(he.program(self.task, answer), self.task["prompt"] + "\n\n" + full)
        path = self.tmp / "invalid.jsonl"
        path.write_text(json.dumps(self.task))
        with self.assertRaisesRegex(ValueError, "differs"):
            he.load(path)

    def test_generation_never_executes_by_default(self):
        case = bench.Workload("humaneval", 4096, [[1]], 2048, tasks=[self.task])
        result = dict(ids=[5, 248046], vram_mib=None)
        row = dict(samples=[result])
        tok = mock.Mock()
        tok.decode.return_value = "    return 1"
        with mock.patch.object(he, "grade", return_value="pass") as grader:
            bench.summarize(row, case, case.describe()["prompts"], tok)
            grader.assert_not_called()
            self.assertNotIn("passed", row)
            bench.score(row, [self.task])
            self.assertEqual((row["passed"], row["pass_at_1"]), (1, 1.0))
            result["answer"] = "modified"
            with self.assertRaisesRegex(ValueError, "digest"):
                bench.score(row, [self.task])
            grader.assert_called_once()

    def test_grade_receipt_checks_inputs_and_preserves_source(self):
        plan = bench.Workload("humaneval", 4096, [[1]], 2048, tasks=[self.task]).describe()
        sample = dict(plan["prompts"][0], answer="    return x + 1")
        sample["answer_sha256"] = data.sha(sample["answer"].encode())
        row = dict(pack="fixture", kv="4", status="ok", suite="humaneval", total=1, samples=[sample])
        src = self.tmp / "generation.json"
        report = dict(schema=bench.SCHEMA, mode="live", status="complete", inputs=dict(humaneval_sha256=he.DATASET),
                      controls=dict(he_limit=1), verified=True, rows=[row], workloads=[plan])
        src.write_text(json.dumps(report))
        before = src.read_bytes()
        with mock.patch.object(he, "check_sandbox") as sandbox, mock.patch.object(he, "load", return_value=[self.task]), \
                mock.patch.object(he, "grade", return_value="pass") as grader:
            result, md = self.run_bench("--grade", src, "--allow-code")
            sandbox.assert_called_once()
            self.assertEqual(result["generation_sha256"], data.sha(before))
            self.assertEqual(src.read_bytes(), before)
            self.assertIn("100.0%", md)
            self.assertNotIn("return x", md)
            self.assertEqual(result["rows"][0]["samples"][0]["verdict"], "pass")
            sample["prompt_sha256"] = data.sha(b"other")
            with self.assertRaisesRegex(ValueError, "generation plan"):
                bench.grade_rows(report, [self.task])
            grader.assert_called_once()

    def test_grader_fails_closed(self):
        with mock.patch.object(subprocess, "run", side_effect=FileNotFoundError("bwrap")) as run:
            with self.assertRaises(FileNotFoundError):
                he.check_sandbox()
            self.assertEqual(run.call_count, 1)
        with mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 1)):
            with self.assertRaisesRegex(ValueError, "sandbox did not start"):
                he.grade(self.task, "    return x + 1")

        def early_exit(*args, stdout, **kwargs):
            stdout.write(b"ready\n")
            return subprocess.CompletedProcess([], 0)

        with mock.patch.object(subprocess, "run", side_effect=early_exit):
            self.assertEqual(he.grade(self.task, "    raise SystemExit(0)"), "fail")
        with mock.patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("bwrap", 1)):
            self.assertEqual(he.grade(self.task, "    while True: pass"), "timeout")


if __name__ == "__main__":
    unittest.main()

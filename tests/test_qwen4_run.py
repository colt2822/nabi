"""Qwen4 runner integration without a checkpoint or a GPU."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("needs numpy")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import qwen4_run as run


class RunnerTest(unittest.TestCase):
    engine = ["--engine", "runner", "--nabi", "model.nabi", "--ngram", "model.ngram_q4"]

    def invoke(self, command, *args):
        with mock.patch.object(sys, "argv", ["qwen4_run.py", command, *self.engine, *args]), contextlib.redirect_stdout(io.StringIO()):
            run.main()

    def test_gpu_default_and_explicit_selection(self):
        args = SimpleNamespace(engine="runner", nabi="model.nabi", ngram="model.ngram_q4", max_seq=None, rows=None)
        for value in (None, "2", "1,0", "GPU-abcdef", ""):
            env = {} if value is None else {"CUDA_VISIBLE_DEVICES": value, "CUDA_DEVICE_ORDER": "FASTEST_FIRST"}
            with self.subTest(value=value), mock.patch.dict(run.os.environ, env, clear=True), \
                    mock.patch.object(run.subprocess, "Popen") as popen:
                popen.return_value.stdout.readline.return_value = '{"ready":true}'
                engine = run.Engine(args)
                engine.close()
                child = popen.call_args.kwargs["env"]
                self.assertEqual(child["CUDA_VISIBLE_DEVICES"], "0" if value is None else value)
                self.assertEqual(child["CUDA_DEVICE_ORDER"], env.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID"))
                self.assertEqual(dict(run.os.environ), env)

    def test_memory_follows_the_engine_pid(self):
        with mock.patch.object(run.subprocess, "run", return_value=SimpleNamespace(stdout="12, 9908\n123, 13000\n")) as smi:
            self.assertEqual(run.card_memory(123), 13000)
            self.assertIsNone(run.card_memory(45))
            self.assertNotIn("-i", smi.call_args.args[0])

    def test_probes_require_opt_in_to_execute_generated_python(self):
        judge = mock.Mock(return_value=True)
        with mock.patch.object(run, "PROBES", [("code-test", "example", judge)]), \
                mock.patch.object(run, "Engine") as engine, mock.patch.object(run, "tokenizer"):
            engine.return_value.generate.return_value = dict(ids=[1], tokens=1, tok_s=1, tok_s_without_ngram=1,
                                                             wall_tok_s=1, wall_decode_s=1, ngram_s=0)
            self.invoke("probes", "--tokenizer", "tok")
            judge.assert_not_called()
            self.invoke("probes", "--tokenizer", "tok", "--allow-code")
            judge.assert_called_once()

    def test_unified_speed_protocol(self):
        # A short source must wrap to the requested context and the graph modes
        # must use the same tokens, even when one mode drafts several at once.
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(run.subprocess, "Popen") as popen, \
                mock.patch.object(run, "card_memory", return_value=16384):
            ids, output = Path(tmp, "test.u32"), Path(tmp, "speed.json")
            np.arange(7, dtype="<u4").tofile(ids)
            proc = popen.return_value
            proc.stdout.readline.side_effect = [
                json.dumps({"max_seq": 524288, "kv": "pro-q4", "index": "int8", "ngram_format": "q4"}),
                *(json.dumps(dict(ids=[42, 17], wall_tok_s=68, ngram_s=0.001, median_pass_ms=16,
                                  accepted=0, drafted=d, passes=1)) for d in (0, 3)),
            ]
            inputs = []
            proc.stdin.write.side_effect = lambda line: inputs.append(np.fromfile(line.split()[-1], "<u4"))
            with mock.patch.dict(run.os.environ, TMPDIR=tmp):
                self.invoke("speed", "--ids", str(ids), "--out", str(output), "--max-seq", "524288", "--kv", "pro-q4",
                            "--prewarm-ngram", "--contexts", "2048", "--spec", "off", "hybrid", "--tokens", "2", "--repeats", "0")
            argv = popen.call_args.args[0]
            self.assertEqual(argv[0], "runner")
            self.assertEqual(dict(zip(argv[1::2], argv[2::2])), {
                "--nabi": "model.nabi", "--ngram": "model.ngram_q4", "--kv": "pro-q4", "--flow": "1",
                "--max-seq": "524288", "--prewarm-ngram": "1"})
            self.assertEqual([c.args[0].split()[:4] for c in proc.stdin.write.call_args_list],
                             [["bench", "2", "1", "0"], ["bench", "2", "1", "3"]])
            for prompt in inputs:
                np.testing.assert_array_equal(prompt, np.arange(2048) % 7)
            rows = json.loads(output.read_text())["runs"]
            self.assertTrue(rows[-1]["identical_tokens"])
            self.assertEqual([r["case"] for r in rows[:-1]], ["graph", "graph+hybrid"])
            self.assertEqual(rows[1]["card_mib"], 16384)
            self.assertEqual(rows[1]["wall_tok_s"], 68)

    def test_chat_and_probe_draft_flags(self):
        for command in ("chat", "probes"):
            args = ["--tokenizer", "tok"]
            if command == "chat":
                args.extend(["--prompt", "hello"])
            with mock.patch.object(run, command + "_command") as handler, contextlib.redirect_stderr(io.StringIO()):
                cases = [((), "hybrid"), (("--mtp",), "mtp"), (("--mtp", "0"), "off"), (("--mtp", "1"), "mtp")]
                cases.extend((("--spec", mode), mode) for mode in run.SPEC)
                for flags, expected in cases:
                    with self.subTest(command=command, flags=flags):
                        self.invoke(command, *args, *flags)
                        self.assertEqual(handler.call_args.args[0].spec, expected)
                with self.assertRaises(SystemExit):
                    self.invoke(command, *args, "--mtp", "--spec", "hybrid")

    def test_needle_modes_and_legacy_mtp(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(run, "Engine") as engine, \
                mock.patch.object(run, "tokenizer") as tok, mock.patch.object(run, "card_memory"), mock.patch.object(run, "needle_prompt") as prompt:
            ids = Path(tmp, "test.u32")
            ids.write_bytes(b"\0" * 4)
            prompt.return_value = ([1], {"Oslo": "1234567"}, {"Oslo": 1})
            tok.return_value.decode.return_value = "Oslo 1234567"
            engine.return_value.generate.return_value = dict(ids=[2], prompt=1, prefill_s=1, tok_s=1, tok_s_without_ngram=1, median_pass_ms=1)
            for flag, modes in (("--mtp", ["0", "1"]), ("--spec", ["ngram", "hybrid"])):
                self.invoke("needle", "--tokenizer", "tok", "--ids", str(ids), "--contexts", "524288", flag, *modes)
                self.assertEqual(engine.call_args.args[0].max_seq, 524288)
            self.assertEqual([c.kwargs["spec"] for c in engine.return_value.generate.call_args_list], [0, 1, 2, 3])

    def test_prokv_q8_and_prefill_math_reach_the_engine(self):
        for kv in ("pro-q4", "pro-q8", "fp32"):
            for math in ("gemm", "full", "int"):
                with self.subTest(kv=kv, math=math), mock.patch.object(run, "tokenizer") as tok, mock.patch.object(run.subprocess, "Popen") as popen:
                    tok.return_value.encode.return_value.ids = [1, 2]
                    tok.return_value.decode.return_value = "hi"
                    popen.return_value.stdout.readline.side_effect = [json.dumps({"kv": kv}), json.dumps({"ids": [3]})]
                    with contextlib.redirect_stderr(io.StringIO()):
                        self.invoke("chat", "--tokenizer", "tok", "--prompt", "hello", "--kv", kv, "--prefill-chunk", "1024", "--prefill-math", math)
                    argv = popen.call_args.args[0]
                    got = dict(zip(argv[1::2], argv[2::2]))
                    self.assertEqual([got[k] for k in ("--kv", "--prefill-chunk", "--prefill-math")], [kv, "1024", math])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.invoke("chat", "--tokenizer", "tok", "--prompt", "hello", "--kv", "pro-q6")

    def test_device_comes_from_the_caller(self):
        # The engine inherits the environment of the launcher, which used to pin card 1.
        seen = []
        def handler(a):
            seen.append(run.os.environ.get("CUDA_VISIBLE_DEVICES"))
        args = ["--tokenizer", "tok", "--prompt", "hello"]
        with mock.patch.object(run, "chat_command", side_effect=handler):
            for before, flags in (("3", []), ("3", ["--device", "0"]), (None, ["--device", "2"]), (None, [])):
                with mock.patch.dict(run.os.environ):
                    run.os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                    if before:
                        run.os.environ["CUDA_VISIBLE_DEVICES"] = before
                    self.invoke("chat", *args, *flags)
        self.assertEqual(seen, ["3", "0", "2", None])

    def test_import_leaves_the_visible_devices_alone(self):
        code = f"import sys, os; sys.path.insert(0, {str(Path(run.__file__).parent)!r}); import qwen4_run; print(os.environ.get('CUDA_VISIBLE_DEVICES'))"
        for value in ("0", "GPU-abc", None):
            env = {k: v for k, v in run.os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
            if value:
                env["CUDA_VISIBLE_DEVICES"] = value
            out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
            self.assertEqual(out.strip(), str(value))

    def test_prokv_projection_uses_packed_rows(self):
        self.assertEqual(run.pass_bytes(1, 2048) - run.pass_bytes(1, 2048, kv="pro-q4"), 10 * 2048 * (4096 - 576))
        self.assertEqual(run.pass_bytes(4, 8192, kv="pro-q4") - run.pass_bytes(4, 4096, kv="pro-q4"), 10 * 1024 * 136)
        self.assertEqual(run.pass_bytes(1, 2048) - run.pass_bytes(1, 2048, kv="pro-q8"), 10 * 2048 * (4096 - 1088))
        self.assertEqual(run.pass_bytes(4, 8192, kv="pro-q8") - run.pass_bytes(4, 4096, kv="pro-q8"), 10 * 1024 * 136)


if __name__ == "__main__":
    unittest.main()

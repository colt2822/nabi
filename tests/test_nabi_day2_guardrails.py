"""Production guardrails of tools/nabi_run.py and tools/nabi_serve.py: Qwen3 sampling defaults, no reasoning
in the history, and no silent CPU fallback or PCIe spillover. Needs no GPU and no model. Standard library only.

    /usr/bin/python3 -m unittest tests/test_nabi_day2_guardrails.py
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import nabi_run as nr  # noqa: E402
import nabi_serve as sv  # noqa: E402

GB = 10**9
RUN = ["--nabi", "x.nabi", "--prompt-ids", "1"]


class Sampling(unittest.TestCase):
    def test_profile(self):
        self.assertEqual(nr.QWEN3_THINKING, dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0))

    def test_command_line_defaults(self):
        for a in (nr.parse_args(RUN), sv.parse_args(["--mock"])):
            self.assertEqual((a.temperature, a.top_p, a.top_k), (0.6, 0.95, 20))
        a = nr.parse_args([*RUN, "--temperature", "0", "--top-p", "1", "--top-k", "0"])
        self.assertEqual((a.temperature, a.top_p, a.top_k), (0, 1, 0))


class Requests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = sv.Server(sv.MockBackend())
        cls.addClassCleanup(cls.server.close)

    def sampler(self, **body):
        job, _ = self.server.requests.chat({"messages": [{"role": "user", "content": "q"}], **body})
        return job.params["sampler"]

    def test_defaults_reach_the_sampler(self):
        s = self.sampler()
        self.assertAlmostEqual(s.temperature, 0.6, places=6)
        self.assertAlmostEqual(s.top_p, 0.95, places=6)
        self.assertEqual(s.top_k, 20)

    def test_a_request_overrides_them(self):
        s = self.sampler(temperature=0, top_p=0.5, top_k=3, min_p=0)
        self.assertEqual((s.temperature, s.top_p, s.top_k), (0, 0.5, 3))

    def test_min_p_is_not_silently_ignored(self):
        with self.assertRaises(sv.ApiError) as e:
            self.sampler(min_p=0.05)
        self.assertIn("min_p must be 0", str(e.exception))


class History(unittest.TestCase):
    def test_split_think(self):
        for text, want in (("plain", (None, "plain")),
                           ("<think>\nhm\n</think>\n\nyes", ("hm", "yes")),
                           ("hm\n</think>\n\nyes", ("hm", "yes")),  # the template opened the block
                           ("<think>\n\n</think>\n\nyes", ("", "yes")),
                           ("<think>\ncut off", ("cut off", "")),
                           ("<think>a</think>\n<think>cut off", ("a", "")),
                           ("Use the <think> tag.", (None, "Use the <think> tag.")),
                           ("", (None, ""))):
            with self.subTest(text=text):
                self.assertEqual(nr.split_think(text), want)

    def render(self, *messages):
        return "".join(t for t, _ in sv.render_chat(sv.check_messages(list(messages)), [], None))

    def test_earlier_turns_lose_their_reasoning(self):
        want = ("<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\nyes<|im_end|>\n"
                "<|im_start|>user\nmore<|im_end|>\n<|im_start|>assistant\n")
        for reply in ({"content": "<think>\nSECRET\n</think>\n\nyes"}, {"content": "yes", "reasoning_content": "SECRET"},
                      {"content": "<think>\nSECRET\n</think>\n\nyes", "reasoning_content": "SECRET"}):
            with self.subTest(reply=reply):
                self.assertEqual(self.render({"role": "user", "content": "q"}, {"role": "assistant", **reply},
                                             {"role": "user", "content": "more"}), want)
        cut = self.render({"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>\nSECRET"},
                          {"role": "user", "content": "more"})
        self.assertEqual(cut, want.replace("yes", ""))

    def test_a_tool_loop_keeps_its_reasoning(self):
        """As the official template: the reasoning since the last user message is still in use."""
        text = self.render({"role": "user", "content": "q"},
                           {"role": "assistant", "content": "<think>\nneeds f\n</think>\n\n",
                            "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]},
                           {"role": "tool", "content": "1"})
        self.assertIn("<think>\nneeds f\n</think>", text)

    def test_user_text_is_not_touched(self):
        self.assertIn("<think>x</think>y", self.render({"role": "user", "content": "<think>x</think>y"}))


def engine(draft=0, hot_tokens=0, context=4096, **vram):
    m = nr.CudaVram(**{**dict(panels=4 * GB, norms=1, head=GB, kv=GB, total=6 * GB, device_total=8 * GB, device_free=GB), **vram})
    return SimpleNamespace(memory=lambda: m, hot_tokens=hot_tokens, context=context, close=mock.Mock(),
                           draft=SimpleNamespace(memory=lambda: nr.CudaVram(total=draft)) if draft else None)


class Cuda(unittest.TestCase):
    def test_whole_model_on_the_card(self):
        e = engine()
        nr.assert_cuda(e)
        self.assertEqual(nr.cuda_spillover(e), [])

    def test_partial_offload_is_an_error(self):
        for name in ("panels", "norms", "head", "kv", "total", "device_total"):
            with self.subTest(name=name), self.assertRaisesRegex(nr.RunError, f"no GPU memory for .*{name}"):
                nr.assert_cuda(engine(**{name: 0}))

    def test_more_than_the_card_holds_is_an_error(self):
        for e in (engine(total=9 * GB), engine(draft=3 * GB)):
            with self.assertRaisesRegex(nr.RunError, "9.00 GB .* card of 8.00 GB"):
                nr.assert_cuda(e)

    def test_spillover_warnings(self):
        for e, text in ((engine(device_free=5 * GB), "only 3.00 GB in use"), (engine(draft=GB + 1), "possible PCIe spillover"),
                        (engine(hot_tokens=2048), "beyond 2048 hot tokens")):
            with self.subTest(text=text):
                found = nr.cuda_spillover(e)
                self.assertEqual(len(found), 1)
                self.assertIn(text, found[0])
        self.assertEqual(nr.cuda_spillover(engine(hot_tokens=4096)), [])  # everything stays hot

    def open(self, e):
        err = io.StringIO()
        with mock.patch.object(nr, "CudaEngine", return_value=e), contextlib.redirect_stderr(err):
            try:
                return nr.open_cuda(nr.parse_args([*RUN, "--backend", "cuda"])), err.getvalue()
            except nr.RunError as error:
                return error, err.getvalue()

    def test_open_cuda_checks(self):
        e = engine()
        self.assertEqual(self.open(e), (e, ""))
        e = engine(device_free=5 * GB)
        got, err = self.open(e)
        self.assertIs(got, e)
        self.assertTrue(err.startswith("warning: possible PCIe spillover"))
        e = engine(panels=0)
        self.assertIsInstance(self.open(e)[0], nr.RunError)
        e.close.assert_called_once()

    def test_a_failing_gpu_never_becomes_the_cpu(self):
        with (mock.patch.object(nr, "read_header", return_value=nr.Header(vocab=10)), mock.patch.object(nr, "Engine") as cpu,
              mock.patch.object(nr, "CudaEngine", side_effect=nr.RunError("no CUDA device")),
              self.assertRaisesRegex(SystemExit, "no CUDA device")):
            nr.main([*RUN, "--backend", "cuda"])
        cpu.assert_not_called()


class CpuFallback(unittest.TestCase):
    def test_unused_gpu(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            find = lambda: nr.unused_gpu(d, Path(d) / "libcuda.so.1")
            (Path(d) / "nvidiactl").touch()
            self.assertFalse(find())
            (Path(d) / "nvidia0").touch()
            self.assertTrue(find())
            for hidden in ("", "-1"):
                os.environ["CUDA_VISIBLE_DEVICES"] = hidden
                self.assertFalse(find())
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            (Path(d) / "nvidia0").unlink()
            (Path(d) / "libcuda.so.1").touch()
            self.assertTrue(find())

    def warned(self, gpu, *args):
        err = io.StringIO()
        with (mock.patch.object(nr, "read_header", return_value=nr.Header(vocab=10)), mock.patch.object(nr, "unused_gpu", return_value=gpu),
              mock.patch.object(nr, "Engine", side_effect=nr.RunError("stop here")), contextlib.redirect_stderr(err),
              self.assertRaisesRegex(SystemExit, "stop here")):
            nr.main([*RUN, *args])
        return "running on the CPU although" in err.getvalue()

    def test_warning(self):
        self.assertTrue(self.warned(True))
        self.assertFalse(self.warned(False))
        self.assertFalse(self.warned(True, "--backend", "cpu"))  # asked for


if __name__ == "__main__":
    unittest.main()

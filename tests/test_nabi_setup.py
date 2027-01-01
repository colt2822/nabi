"""Exercise the CLI and its wire checks on loopback, without installed clients."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import nabi_setup as setup
import test_nabi_ollama_and_webui as http


class Setup(http.Http):
    options = {"api_key": http.KEY}

    def run_setup(self, *args, status=0, **env):
        result = subprocess.run([ROOT / "bin/nabi", "setup", *args], timeout=30, capture_output=True, text=True,
                                env={**os.environ, "NABI_API_KEY": "", **env})
        self.assertEqual(result.returncode, status, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn(http.KEY, result.stdout + result.stderr)
        if status:
            self.assertEqual(result.stdout, "")
        return result

    def test_offline(self):
        def fields(client):
            return json.loads(self.run_setup(client, "--json").stdout)

        self.assertEqual(fields("cursor")["Override OpenAI Base URL"], setup.DEFAULT_URL)
        self.assertEqual(fields("cline")["API Provider"], "OpenAI Compatible")
        self.assertEqual(fields("aider")["model"], "openai/qwen4-35b:2.9bit")
        self.assertEqual(fields("openclaw")["agents"]["defaults"]["model"]["primary"], "nabi/qwen4-35b:2.9bit")
        cursor = self.run_setup("cursor", "--model", "qwen4-35b-a3b", "--base-url", "https://example.org/ai/v1/")
        self.assertIn("Add Model: qwen4-35b:2.25bit", cursor.stdout)
        self.assertIn("https://example.org/ai/v1\n", cursor.stdout)
        self.assertIn("HTTPS", cursor.stderr)
        self.assertIn("Context Window: 524288", self.run_setup("cline", "--ctx", "524288").stdout)

    def test_aider_yaml_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "aider.yml"
            self.assertEqual(self.run_setup("aider", "--output", out).stdout, "")
            yaml = out.read_text()
            self.assertIn('model: "openai/qwen4-35b:2.9bit"', yaml)
            self.assertIn('openai-api-base: "http://127.0.0.1:8080/v1"', yaml)
            self.assertIn('openai-api-key: "nabi-local"', yaml)
            self.run_setup("openclaw", "-o", out, status=1)
            self.assertEqual(out.read_text(), yaml)

    def test_protected_config(self):
        a = self.run_setup("aider", "--key-env", "MY_TOKEN", MY_TOKEN=http.KEY)
        self.assertNotIn("openai-api-key", a.stdout)
        self.assertIn("OPENAI_API_KEY", a.stderr)
        config = json.loads(self.run_setup("openclaw", "--ctx", "524288", NABI_API_KEY=http.KEY).stdout)
        provider = config["models"]["providers"]["nabi"]
        self.assertEqual(provider["api"], "openai-completions")
        self.assertEqual(provider["apiKey"], "${NABI_API_KEY}")
        self.assertEqual(provider["baseUrl"], setup.DEFAULT_URL)
        self.assertEqual(provider["models"][0]["contextWindow"], 524288)
        self.assertGreater(provider["timeoutSeconds"], 100)

    def test_model_discovery_chat_and_tools(self):
        url = f"http://127.0.0.1:{self.server.server_port}"
        for client in setup.CLIENTS:
            result = self.run_setup(client, "--check-tools", "--base-url", url, "--json", NABI_API_KEY=http.KEY)
            self.assertIn("tool round trip", result.stderr)
            self.assertIn(url + "/v1", result.stdout)
            self.assertIn("nabi-mock", result.stdout)
            if client == "cline":
                self.assertEqual(json.loads(result.stdout)["Context Window"], self.server.backend.context)
        opts = ["cline", "--check", "--base-url", url + "/v1"]
        self.assertIn("401", self.run_setup(*opts, status=1).stderr)
        self.run_setup(*opts, "--ctx", "9000", NABI_API_KEY=http.KEY, status=1)
        self.run_setup(*opts, "--model", "qwen3-14b", NABI_API_KEY=http.KEY, status=1)
        self.run_setup(*opts, "--key-env", "MY_KEY", MY_KEY=http.KEY)

    def test_invalid_input(self):
        for url in ("file:///tmp/a", "https://user:password@example.net/v1", "http://host:0", "http://x:bad",
                    "http://[::1]evil", "http://localhost/${API_KEY}",
                    "http://[", "https://x?key=a", "http://x/#y", "https://x/v1/chat/completions", "http://x/v1/v1"):
            with self.subTest(url=url), self.assertRaises(setup.UxError):
                setup.base_url(url)
        for args in (("--ctx", "0"), ("--ctx", "524289"), ("--key-env", "key=SECRET"), ("--model", "x\ny"),
                     ("--base-url", "http://192.0.2.1", "--check", "--key-env", "NABI_API_KEY")):
            self.run_setup("cline", *args, status=1, NABI_API_KEY=http.KEY)

    def test_checks_require_actual_protocol(self):
        msg = {"role": "assistant", "content": "OK"}
        choice = {"message": msg}
        with patch.object(setup, "request", return_value={"model": "x", "choices": [choice]}):
            with self.assertRaises(KeyError):
                setup.probe(setup.DEFAULT_URL, "", "x", tools=True)
            with self.assertRaises(ValueError):
                setup.probe(setup.DEFAULT_URL, "", "wrong", tools=False)
            call = dict(id=42, type="function", function=dict(name="nabi_ping", arguments="{}"))
            msg["tool_calls"] = [call]
            choice["finish_reason"] = "tool_calls"
            with self.assertRaises(ValueError):
                setup.probe(setup.DEFAULT_URL, "", "x", tools=True)
            call["id"] = "tool_1"
            call["function"]["name"] = "unexpected"
            with self.assertRaises(ValueError):
                setup.probe(setup.DEFAULT_URL, "", "x", tools=True)


if __name__ == "__main__":
    unittest.main()

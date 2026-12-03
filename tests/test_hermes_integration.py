"""The Infer profile inside a real Hermes: discovery, the request Hermes builds, the picker list.

Skipped when Hermes is not importable. Run them with the Python of a Hermes install:

    <hermes python> -m unittest discover -s tests -v

The plugin is copied into a temporary HERMES_HOME and found by Hermes' own provider discovery.
Network access is blocked while the tests run.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import shutil
import socket
import tempfile
import unittest
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent
FEATURED = [
    "infer/claude-opus-5-5:low-cost",
    "infer/claude-sonnet-5-5:low-cost",
    "infer/claude-fable-5-2:low-cost",
    "infer/gpt-6.2-astra:low-cost",
    "infer/gpt-6.2-sol:low-cost",
    "infer/grok-4.7:low-cost",
]
# An opaque replay entry: the test only needs it to come back unchanged.
RECORD = [{"type": "reasoning.text", "text": "Read the file first.", "signature": "sig-test-1"}]
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
HISTORY = [
    {"role": "system", "content": "You are a test."},
    {"role": "user", "content": "Read a.txt."},
    {"role": "assistant", "content": "", "reasoning": "Read the file first.",
     "reasoning_content": "Read the file first.", "reasoning_details": RECORD,
     "tool_calls": [{"id": "call_1", "type": "function",
                     "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "hello"},
]

_saved_env: dict[str, str | None] = {}
_home: str | None = None
_real_connect = socket.socket.connect


def _no_network(self, address):
    if isinstance(address, str):  # AF_UNIX
        return _real_connect(self, address)
    raise OSError(f"network access blocked in tests: {address!r}")


def setUpModule():
    global _home
    _home = tempfile.mkdtemp(prefix="hermes-infer-test-")
    target = Path(_home) / "plugins" / "model-providers" / "infer"
    target.mkdir(parents=True)
    for name in ("__init__.py", "plugin.yaml"):
        shutil.copy2(PLUGIN_DIR / name, target / name)
    for name, value in (("HERMES_HOME", _home), ("INFER_API_KEY", None), ("INFER_BASE_URL", None)):
        _saved_env[name] = os.environ.get(name)
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    socket.socket.connect = _no_network


def tearDownModule():
    socket.socket.connect = _real_connect
    for name, value in _saved_env.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    if _home:
        shutil.rmtree(_home, ignore_errors=True)


try:
    import providers  # noqa: F401  (Hermes' provider registry)
    from agent.transports.chat_completions import ChatCompletionsTransport
except ImportError:  # Hermes is not installed in this Python
    providers = None


@unittest.skipIf(providers is None, "Hermes is not importable in this Python")
class InsideHermes(unittest.TestCase):
    def setUp(self):
        self.profile = providers.get_provider_profile("infer")
        self.assertIsNotNone(self.profile, "Hermes did not discover the plugin")

    def _wire(self, profile=None, model="infer/claude-opus-5-5:low-cost", **params):
        profile = profile or self.profile
        history = copy.deepcopy(HISTORY)
        kwargs = ChatCompletionsTransport().build_kwargs(
            model, history, TOOLS, provider_profile=profile, base_url=profile.base_url,
            provider_name=profile.name, session_id="test-session", cache_scope_id="test-scope", **params)
        self.assertEqual(history, HISTORY, "Hermes must not change the stored history")
        return kwargs

    def test_discovered_from_the_user_plugin_directory(self):
        self.assertEqual(type(self.profile).__name__, "InferProfile")
        self.assertEqual(self.profile.base_url, "https://infer.flow7.org/v1")
        self.assertEqual(list(self.profile.fallback_models), FEATURED)

    def test_reasoning_record_goes_back_unchanged(self):
        kwargs = self._wire()
        assistant = kwargs["messages"][2]
        self.assertEqual(assistant["reasoning_details"], RECORD)
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_1")
        self.assertNotIn("reasoning", assistant)

    def test_without_the_declared_type_hermes_drops_the_record(self):
        # Why the profile declares native_reasoning_details_type: without it this route gets
        # reasoning_content only. If this starts failing, Hermes replays the record on its own.
        plain = dataclasses.replace(self.profile, name="infer-test-plain", native_reasoning_details_type=None)
        providers.register_provider(plain)
        assistant = self._wire(profile=plain)["messages"][2]
        self.assertNotIn("reasoning_details", assistant)

    def test_reasoning_effort_only_when_configured(self):
        unset = self._wire()
        self.assertNotIn("reasoning_effort", unset)
        self.assertNotIn("reasoning", unset.get("extra_body", {}))
        self.assertEqual(self._wire(reasoning_config={"enabled": True, "effort": "high"})["reasoning_effort"], "high")
        # Off sends nothing: Hermes asks for it on its own title requests, and Infer documents no
        # off switch on this wire.
        self.assertNotIn("reasoning_effort", self._wire(reasoning_config={"enabled": False}))

    def test_session_affinity_and_no_extra_fields(self):
        kwargs = self._wire()
        relay = kwargs["extra_body"]["relay"]
        self.assertEqual(set(relay), {"session_id"})
        self.assertTrue(relay["session_id"].startswith("hermes-"))
        self.assertNotIn("test-scope", relay["session_id"])
        self.assertNotIn("prompt_cache_key", kwargs)

    def test_picker_puts_featured_models_first(self):
        from hermes_cli.models import merge_profile_catalog

        live = ["infer/gpt-6.2-sol:balanced", "infer/claude-opus-5-5:low-cost"]
        rows = merge_profile_catalog("infer", self.profile, live)
        self.assertEqual(list(rows), FEATURED + ["infer/gpt-6.2-sol:balanced"])

    def test_context_window_follows_the_catalog_for_any_route(self):
        from agent.model_metadata import get_model_context_length

        for model, expected in (("infer/gpt-6.2-sol:balanced", 271_999), ("infer/grok-4.7:official", 199_999),
                                ("infer/claude-opus-5-5:low-cost", 1_000_000)):
            self.assertEqual(get_model_context_length(model, provider="infer"), expected, model)


if __name__ == "__main__":
    unittest.main()

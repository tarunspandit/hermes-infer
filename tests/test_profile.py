"""Unit tests for the Infer profile that run without Hermes installed.

``providers`` and ``hermes_cli`` are replaced with small stand-ins, so these tests cover the
plugin's own logic: model IDs, the model-list filter, the request extras and the declared data.
``test_hermes_integration.py`` runs the same profile inside a real Hermes.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import io
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

PLUGIN_DIR = Path(__file__).resolve().parent.parent
REGISTERED: list = []


@dataclasses.dataclass
class _StubProfile:
    """Stand-in for providers.base.ProviderProfile with the fields the plugin sets."""

    name: str
    api_mode: str = "chat_completions"
    display_name: str = ""
    description: str = ""
    signup_url: str = ""
    env_vars: tuple = ()
    base_url: str = ""
    hostname: str = ""
    auth_type: str = "api_key"
    native_reasoning_details_type: str | None = None
    fallback_models: tuple = ()
    model_capabilities: dict = dataclasses.field(default_factory=dict)


def _load_plugin(name: str = "infer_plugin_under_test") -> types.ModuleType:
    """Import ../__init__.py with stand-in ``providers`` modules."""
    providers = types.ModuleType("providers")
    providers.register_provider = REGISTERED.append
    base = types.ModuleType("providers.base")
    base.ProviderProfile = _StubProfile
    with mock.patch.dict(sys.modules, {"providers": providers, "providers.base": base}):
        spec = importlib.util.spec_from_file_location(name, PLUGIN_DIR / "__init__.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


plugin = _load_plugin()


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _hermes_cli_stubs(open_url):
    """Stand-ins for the two public Hermes helpers fetch_models imports."""
    security = types.ModuleType("hermes_cli.urllib_security")
    security.open_credentialed_url = open_url
    version = types.ModuleType("hermes_cli.version_info")
    version.hermes_user_agent = lambda product="hermes-cli": f"{product}/0.0-test"
    return {"hermes_cli": types.ModuleType("hermes_cli"), "hermes_cli.urllib_security": security,
            "hermes_cli.version_info": version}


MODEL_LIST = {"object": "list", "data": [
    {"id": "infer/claude-opus-5-5:low-cost", "object": "model",
     "relay": {"kind": "exact", "tier": "low-cost", "generation": None}},
    {"id": "infer/gpt-6.2-sol:balanced", "object": "model", "relay": {"kind": "exact", "tier": "balanced"}},
    {"id": "infer/example-video:stable", "object": "model",
     "relay": {"kind": "video_generation", "tier": "stable", "generation": {"unit": "generated_second"}}},
    {"id": "infer/example-image:stable", "object": "model",
     "relay": {"kind": "image_generation", "tier": "stable", "generation": {"unit": "image"}}},
    {"id": "", "object": "model"},
    "not a row",
]}


class ModelIds(unittest.TestCase):
    def test_slug_of_each_form(self):
        self.assertEqual(plugin.model_slug("infer/claude-opus-5-5:low-cost"), "claude-opus-5-5")
        self.assertEqual(plugin.model_slug("claude-opus-5-5:official"), "claude-opus-5-5")
        self.assertEqual(plugin.model_slug("infer/gpt-6.2-sol"), "gpt-6.2-sol")
        self.assertEqual(plugin.model_slug("infer/qwen3:8b"), "qwen3:8b")
        self.assertIsNone(plugin.model_slug(""))
        self.assertIsNone(plugin.model_slug(None))

    def test_context_window_covers_every_route_of_a_known_model(self):
        for route in plugin.ROUTES:
            self.assertEqual(plugin.infer.get_model_context_length(f"infer/gpt-6.2-astra:{route}"), 271_999)
        self.assertIsNone(plugin.infer.get_model_context_length("infer/not-a-model:low-cost"))

    def test_generation_models_are_left_out_of_the_list(self):
        self.assertEqual(plugin.chat_model_ids(MODEL_LIST),
                         ["infer/claude-opus-5-5:low-cost", "infer/gpt-6.2-sol:balanced"])
        self.assertEqual(plugin.chat_model_ids(MODEL_LIST["data"]),
                         ["infer/claude-opus-5-5:low-cost", "infer/gpt-6.2-sol:balanced"])
        self.assertEqual(plugin.chat_model_ids({"data": "nope"}), [])
        self.assertEqual(plugin.chat_model_ids(None), [])


class RequestExtras(unittest.TestCase):
    def test_no_reasoning_field_unless_configured(self):
        self.assertIsNone(plugin.reasoning_effort_for(None))
        self.assertIsNone(plugin.reasoning_effort_for({}))
        self.assertIsNone(plugin.reasoning_effort_for({"enabled": True}))
        self.assertIsNone(plugin.reasoning_effort_for({"enabled": True, "effort": "ultra"}))
        self.assertIsNone(plugin.reasoning_effort_for({"enabled": False}))
        self.assertIsNone(plugin.reasoning_effort_for({"enabled": False, "effort": "none"}))
        self.assertEqual(plugin.reasoning_effort_for({"enabled": True, "effort": "High"}), "high")

    def test_extras(self):
        body, top = plugin.infer.build_api_kwargs_extras(reasoning_config=None, model="m")
        self.assertEqual((body, top), ({}, {}))
        body, top = plugin.infer.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "low"}, session_id="s", cache_scope_id="scope")
        self.assertEqual(top, {"reasoning_effort": "low"})
        self.assertEqual(body, {"relay": {"session_id": plugin.session_key("scope")}})

    def test_session_key_is_a_stable_hash(self):
        key = plugin.session_key("20261203_120000_abcdef")
        self.assertEqual(key, plugin.session_key("20261203_120000_abcdef"))
        self.assertNotIn("20261203", key)
        self.assertTrue(key.startswith("hermes-") and len(key) == len("hermes-") + 32)
        self.assertIsNone(plugin.session_key("  "))


class FetchModels(unittest.TestCase):
    def _fetch(self, payload=MODEL_LIST, **kwargs):
        seen = {}

        def open_url(request, *, timeout):
            seen.update(url=request.full_url, timeout=timeout, headers=dict(request.header_items()))
            if isinstance(payload, Exception):
                raise payload
            raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            return _Response(raw)

        with mock.patch.dict(sys.modules, _hermes_cli_stubs(open_url)):
            return plugin.infer.fetch_models(**kwargs), seen

    def test_lists_chat_models_with_the_key_hermes_passes(self):
        ids, seen = self._fetch(api_key="test-key")
        self.assertEqual(ids, ["infer/claude-opus-5-5:low-cost", "infer/gpt-6.2-sol:balanced"])
        self.assertEqual(seen["url"], "https://infer.flow7.org/v1/models")
        self.assertEqual(seen["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(seen["headers"]["User-agent"], "hermes-cli/0.0-test")

    def test_custom_base_url(self):
        _, seen = self._fetch(api_key="k", base_url="https://proxy.example/v1/")
        self.assertEqual(seen["url"], "https://proxy.example/v1/models")

    def test_falls_back_to_none(self):
        self.assertEqual(self._fetch(api_key=None), (None, {}))
        self.assertIsNone(self._fetch(OSError("down"), api_key="k")[0])
        self.assertIsNone(self._fetch(b"<html>", api_key="k")[0])
        self.assertIsNone(self._fetch({"data": []}, api_key="k")[0])
        with mock.patch.object(plugin, "MAX_MODEL_LIST_BYTES", 10):
            self.assertIsNone(self._fetch(api_key="k")[0])


class DeclaredData(unittest.TestCase):
    def test_profile(self):
        self.assertIn(plugin.infer, REGISTERED)
        self.assertEqual(plugin.infer.name, "infer")
        self.assertEqual(plugin.infer.base_url, "https://infer.flow7.org/v1")
        self.assertEqual(plugin.infer.env_vars, ("INFER_API_KEY", "INFER_BASE_URL"))
        self.assertEqual(plugin.infer.api_mode, "chat_completions")
        self.assertEqual(plugin.infer.native_reasoning_details_type, "infer.native_assistant")

    def test_featured_models(self):
        self.assertEqual(plugin.infer.fallback_models, tuple(plugin.FEATURED_MODELS))
        self.assertTrue(plugin.FEATURED_MODELS)
        for model_id, (tools, vision) in plugin.FEATURED_MODELS.items():
            self.assertRegex(model_id, r"^infer/[a-z0-9._-]+:(low-cost|balanced|stable|official)$")
            caps = plugin.infer.model_capabilities[model_id]
            self.assertEqual(caps["context_window"], plugin.CONTEXT_WINDOWS[plugin.model_slug(model_id)])
            self.assertEqual((caps["supports_tools"], caps["supports_vision"]), (tools, vision))
            self.assertTrue(tools)

    def test_manifest_matches(self):
        manifest = (PLUGIN_DIR / "plugin.yaml").read_text(encoding="utf-8")
        self.assertIn("name: infer\n", manifest)
        self.assertIn("kind: model-provider\n", manifest)
        self.assertIn("- name: INFER_API_KEY\n", manifest)


class GeneratedBlock(unittest.TestCase):
    """scripts/update_catalog.py rewrites only its block and refuses unusable featured routes."""

    def setUp(self):
        spec = importlib.util.spec_from_file_location("update_catalog", PLUGIN_DIR / "scripts" / "update_catalog.py")
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)

    def _catalog(self, **tier_overrides):
        tier = {"available": True, "runtime": {"tools": True, "vision": False},
                "market": {"discounts": {"input_percent": 50, "output_percent": 50}}}
        tier.update(tier_overrides)
        models = [{"slug": slug, "kind": "exact", "runtime": {"max_context_tokens": 1000},
                   "tiers": {route: tier}} for slug, route in self.script.FEATURED]
        models.append({"slug": "example-video", "kind": "video_generation",
                       "runtime": {"video_generation": True, "max_context_tokens": 1}, "tiers": {}})
        return {"environment": "live", "simulated": False, "updated_at": "2026-12-03T00:00:00Z", "models": models}

    def test_render_matches_the_committed_shape(self):
        models = self.script.chat_models(self._catalog())
        self.assertNotIn("example-video", models)
        block = self.script.render(self.script.context_windows(models), self.script.featured_routes(models),
                                   "2026-12-03")
        self.assertTrue(block.startswith(self.script.BEGIN) and block.endswith(self.script.END))
        namespace: dict = {}
        exec(block, namespace)  # the block is plain literals
        self.assertEqual(list(namespace["FEATURED_MODELS"]),
                         [f"infer/{slug}:{route}" for slug, route in self.script.FEATURED])

    def test_refuses_a_route_priced_at_or_above_list(self):
        models = self.script.chat_models(
            self._catalog(market={"discounts": {"input_percent": -25, "output_percent": 10}}))
        with self.assertRaises(SystemExit):
            self.script.featured_routes(models)

    def test_refuses_an_unavailable_route(self):
        with self.assertRaises(SystemExit):
            self.script.featured_routes(self.script.chat_models(self._catalog(available=False)))

    def test_committed_block_is_present_once(self):
        source = (PLUGIN_DIR / "__init__.py").read_text(encoding="utf-8")
        self.assertEqual(source.count(self.script.BEGIN), 1)
        self.assertEqual(source.count(self.script.END), 1)


if __name__ == "__main__":
    unittest.main()

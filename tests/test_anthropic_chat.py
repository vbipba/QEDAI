"""Anthropic-format client (Kimi K3.1 Pro through the OpenMathOS gateway's /v1/messages)."""

import asyncio
import json
import os
import unittest
from unittest.mock import patch

import httpx

from backend.src.utils.anthropic_chat import AnthropicAPIError, AnthropicMessagesChat
from backend.src.utils.config import AIConfig
from backend.src.utils.llm_usage import LLMUsageTracker

# The shape the gateway returned on the HPC (2026-11-22): a thinking block, then text.
REPLY = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-openmathos-k3-1-pro",
    "content": [{"type": "thinking", "thinking": "The user wants one word."}, {"type": "text", "text": "ready"}],
    "stop_reason": "end_turn",
    "usage": {"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "input_tokens": 92, "output_tokens": 38},
}


class Recorder:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status, body = self.responses.pop(0)
        return httpx.Response(status, json=body, headers={"retry-after": "0"} if status != 200 else {})

    def body(self, index=-1):
        return json.loads(self.requests[index].content)


def client(recorder, **settings):
    values = dict(model="claude-openmathos-k3-1-pro", base_url="https://os.openmathmodel.org/v1",
                  api_key="team-key", temperature=1.0, max_tokens=32768, max_retries=2)
    values.update(settings)
    chat = AnthropicMessagesChat(**values)
    chat._transport = httpx.MockTransport(recorder)
    return chat


class TestRequest(unittest.TestCase):
    def test_messages_headers_and_settings(self):
        recorder = Recorder([(200, REPLY)])
        chat = client(recorder, extra_body={"metadata": {"user_id": "qedai"}})
        asyncio.run(chat.ainvoke(
            [("system", "You are a Lean prover."), ("user", "Prove it."), ("user", "Lean says: error"),
             ("assistant", "proof 1"), ("user", "Try again.")],
            max_tokens=2048,
        ))
        request = recorder.requests[0]
        self.assertEqual(str(request.url), "https://os.openmathmodel.org/v1/messages")
        self.assertEqual(request.headers["x-api-key"], "team-key")
        self.assertEqual(request.headers["authorization"], "Bearer team-key")
        self.assertEqual(request.headers["anthropic-version"], "2023-06-01")
        body = recorder.body()
        self.assertEqual(body["system"], "You are a Lean prover.")
        self.assertEqual([m["role"] for m in body["messages"]], ["user", "assistant", "user"])
        self.assertEqual(body["messages"][0]["content"], "Prove it.\n\nLean says: error")
        self.assertEqual(body["max_tokens"], 2048)        # the per-request limit wins
        self.assertEqual(body["temperature"], 1.0)
        self.assertNotIn("top_p", body)                   # never sent unless set
        self.assertEqual(body["metadata"], {"user_id": "qedai"})
        self.assertNotIn("team-key", repr(chat))

    def test_a_conversation_must_start_with_the_user(self):
        recorder = Recorder([(200, REPLY)])
        asyncio.run(client(recorder).ainvoke([("assistant", "draft")]))
        self.assertEqual(recorder.body()["messages"][0]["role"], "user")

    def test_the_anthropic_api_gets_the_key_header_only_and_no_sampling_fields(self):
        # Claude Opus 5.5 rejects temperature and top_p (400); its reasoning depth is
        # output_config.effort, which comes through extra_body.
        recorder = Recorder([(200, REPLY)])
        chat = client(recorder, base_url="https://api.anthropic.com/v1", model="claude-opus-5-5", temperature=None,
                      extra_body={"output_config": {"effort": "high"}})
        asyncio.run(chat.ainvoke([("user", "Sketch it.")], temperature=0.7, top_p=0.9, max_tokens=32768))
        request = recorder.requests[0]
        self.assertEqual(str(request.url), "https://api.anthropic.com/v1/messages")
        self.assertEqual(request.headers["x-api-key"], "team-key")
        self.assertNotIn("authorization", request.headers)
        body = recorder.body()
        self.assertNotIn("temperature", body)
        self.assertNotIn("top_p", body)
        self.assertEqual(body["output_config"], {"effort": "high"})
        self.assertEqual((body["model"], body["max_tokens"]), ("claude-opus-5-5", 32768))
        # A gateway keeps both headers and the per-call temperature.
        recorder = Recorder([(200, REPLY)])
        asyncio.run(client(recorder).ainvoke([("user", "hi")], temperature=0.5))
        self.assertIn("authorization", recorder.requests[0].headers)
        self.assertEqual(recorder.body()["temperature"], 0.5)


class TestResponse(unittest.TestCase):
    def test_only_text_is_the_reply_and_usage_is_counted(self):
        recorder = Recorder([(200, REPLY)])
        tracker = LLMUsageTracker()
        answer = asyncio.run(client(recorder).ainvoke([("user", "hi")], config={"callbacks": [tracker]}))
        self.assertEqual(answer.content, "ready")
        self.assertEqual(answer.additional_kwargs["reasoning_content"], "The user wants one word.")
        self.assertEqual(answer.response_metadata["stop_reason"], "end_turn")
        snapshot = tracker.snapshot()
        self.assertEqual((snapshot.calls, snapshot.input_tokens, snapshot.output_tokens), (1, 92, 38))

    def test_rate_limits_and_overload_are_retried(self):
        recorder = Recorder([(529, {"error": "overloaded"}), (429, {"error": "slow down"}), (200, REPLY)])
        answer = asyncio.run(client(recorder).ainvoke([("user", "hi")]))
        self.assertEqual(answer.content, "ready")
        self.assertEqual(len(recorder.requests), 3)

    def test_other_errors_raise_with_the_response_text(self):
        recorder = Recorder([(404, {"error": {"message": "model not found or disabled"}})])
        with self.assertRaises(AnthropicAPIError) as caught:
            asyncio.run(client(recorder).ainvoke([("user", "hi")]))
        self.assertEqual(caught.exception.status, 404)
        self.assertIn("model not found", str(caught.exception))
        self.assertNotIn("team-key", str(caught.exception))
        self.assertEqual(len(recorder.requests), 1)

    def test_synchronous_calls_work_too(self):
        recorder = Recorder([(200, REPLY)])
        self.assertEqual(client(recorder).invoke([("user", "hi")]).content, "ready")


class TestWiring(unittest.TestCase):
    def test_kimi_prover_uses_the_anthropic_client(self):
        from backend.src.steps.whole_proof import WholeProofStep
        from tests.test_kimi_api_prover import kimi_config

        step = WholeProofStep(kimi_config(prover_api_format="anthropic", prover_extra_body=""))
        llm = step.llm
        self.assertIsInstance(llm, AnthropicMessagesChat)
        self.assertEqual((llm.model, llm.base_url), ("claude-openmathos-k3-1-pro", "https://os.openmathmodel.org/v1"))
        self.assertEqual((llm.temperature, llm.top_p, llm.max_tokens, llm.max_retries), (1.0, None, 32768, 4))
        self.assertEqual(llm.timeout, 1500.0)
        recorder = Recorder([(200, REPLY)])
        llm._transport = httpx.MockTransport(recorder)
        response = asyncio.run(llm.ainvoke([("user", "Complete the proof.")], max_tokens=30000))
        self.assertEqual(response.content, "ready")
        self.assertEqual(recorder.body()["max_tokens"], 30000)

    def test_openai_stays_the_default(self):
        from backend.src.steps.whole_proof import WholeProofStep
        from tests.test_kimi_api_prover import kimi_config

        config = kimi_config(prover_extra_body="")
        self.assertNotIsInstance(WholeProofStep(config).llm, AnthropicMessagesChat)

    def test_claude_prover_sends_no_temperature(self):
        from backend.src.steps.whole_proof import WholeProofStep
        from tests.test_kimi_api_prover import kimi_config

        step = WholeProofStep(kimi_config(
            prover_model_name="claude-opus-5-5", prover_endpoint="https://api.anthropic.com/v1",
            prover_api_format="anthropic", prover_temperature=None, prover_max_retries=6,
            prover_extra_body='{"output_config": {"effort": "high"}}'))
        llm = step.llm
        self.assertIsInstance(llm, AnthropicMessagesChat)
        self.assertEqual((llm.temperature, llm.max_retries), (None, 6))
        recorder = Recorder([(200, REPLY)])
        llm._transport = httpx.MockTransport(recorder)
        asyncio.run(llm.ainvoke([("user", "Prove it.")], temperature=1.0))
        body = recorder.body()
        self.assertNotIn("temperature", body)
        self.assertEqual(body["output_config"], {"effort": "high"})
        self.assertNotIn("authorization", recorder.requests[0].headers)

    def test_temperature_none_in_the_settings(self):
        from backend.src.utils.config import temperature_setting

        self.assertEqual(temperature_setting("", 0.1), 0.1)
        self.assertEqual(temperature_setting("0.6"), 0.6)
        for word in ("none", "None", "off", "no", "default"):
            self.assertIsNone(temperature_setting(word, 1.0))
        env = {"QEDAI_PROVER_TEMPERATURE": "none", "QEDAI_MODEL_TEMPERATURE": "", "QEDAI_SKETCH_TEMPERATURE": "none",
               "QEDAI_SKETCH_MAX_RETRIES": "6", "QEDAI_SKETCH_MODEL_NAME": "claude-opus-5-5", "QEDAI_DPPS_MODEL_NAME": "",
               "QEDAI_PROVER2_MODEL_NAME": "claude-opus-5-5", "QEDAI_PROVER2_ENDPOINT": "https://api.anthropic.com/v1",
               "QEDAI_PROVER2_TEMPERATURE": "None"}
        with patch.dict(os.environ, env, clear=False):
            for name in ("QEDAI_PROVER3_MODEL_NAME", "QEDAI_PROVER4_MODEL_NAME", "QEDAI_DPPS_TEMPERATURE",
                         "QEDAI_MODEL_MAX_RETRIES", "QEDAI_DPPS_MAX_RETRIES"):
                os.environ.pop(name, None)
            config = AIConfig(prover_model_name="goedel", prover_endpoint="http://g.invalid/v1")
            self.assertIsNone(config.prover_temperature)
            self.assertEqual(config.model_temperature, 0.1)
            self.assertEqual([item.prover_temperature for item in config.prover_configs()], [None, None])
            sketch = config.for_role("sketch")
            self.assertEqual((sketch.model_temperature, sketch.model_max_retries), (None, 6))
            self.assertEqual(config.for_role("dpps").model_max_retries, 2)

    def test_sketch_role_and_portfolio_settings(self):
        from backend.src.formalizer.llm_formalizer import LLMFormalizer

        env = {
            "QEDAI_MODEL_NAME": "glm-4.6", "QEDAI_MODEL_ENDPOINT": "http://localhost:1/v1", "OPENAI_API_KEY": "EMPTY",
            "QEDAI_SKETCH_MODEL_NAME": "claude-openmathos-k3-1-pro",
            "QEDAI_SKETCH_MODEL_ENDPOINT": "https://os.openmathmodel.org/v1", "QEDAI_SKETCH_API_KEY": "team-key",
            "QEDAI_SKETCH_TEMPERATURE": "1.0", "QEDAI_SKETCH_TIMEOUT": "1800", "QEDAI_SKETCH_API_FORMAT": "anthropic",
            "QEDAI_SKETCH_EXTRA_BODY": "{}", "QEDAI_DPPS_MODEL_NAME": "", "QEDAI_MODEL_API_FORMAT": "",
            "QEDAI_PROVER2_MODEL_NAME": "claude-openmathos-k3-1-pro",
            "QEDAI_PROVER2_ENDPOINT": "https://os.openmathmodel.org/v1", "QEDAI_PROVER2_API_FORMAT": "anthropic",
        }
        with patch.dict(os.environ, env, clear=False):
            for name in ("QEDAI_PROVER3_MODEL_NAME", "QEDAI_PROVER4_MODEL_NAME", "QEDAI_PROVER_API_FORMAT"):
                os.environ.pop(name, None)
            config = AIConfig(prover_model_name="goedel", prover_endpoint="http://g.invalid/v1")
            self.assertEqual(config.for_role("dpps").model_api_format, "openai")
            sketch = LLMFormalizer(config.for_role("sketch"))
            self.assertEqual([item.prover_api_format for item in config.prover_configs()], ["openai", "anthropic"])
        llm = sketch.llm
        self.assertIsInstance(llm, AnthropicMessagesChat)
        self.assertEqual((llm.temperature, llm.timeout, llm.api_key, llm.max_retries), (1.0, 1800.0, "team-key", 2))
        recorder = Recorder([(200, REPLY)])
        llm._transport = httpx.MockTransport(recorder)
        text = asyncio.run(sketch.complete("Write a sketch.", system_prompt="You sketch.", max_tokens=32768))
        self.assertEqual(text, "ready")
        self.assertEqual((recorder.body()["system"], recorder.body()["max_tokens"]), ("You sketch.", 32768))
        self.assertEqual(sketch.usage_tracker.snapshot().output_tokens, 38)


if __name__ == "__main__":
    unittest.main()

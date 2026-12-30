"""A hosted API model (Kimi K3.1 Pro) as whole-proof prover: retries and request settings."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.src.steps.whole_proof import GENERIC_PROFILE, WholeProofStep
from backend.src.utils.config import AIConfig


def kimi_config(**overrides):
    values = dict(
        prover_model_name="claude-openmathos-k3-1-pro",
        prover_endpoint="https://os.openmathmodel.org/v1",
        prover_key="test-key",
        prover_samples=8,
        prover_revisions=2,
        prover_max_tokens=32768,
        prover_context_tokens=262144,
        prover_temperature=1.0,
        prover_time_budget=1500.0,
        prover_verify_parallelism=2,
        prover_prompt_profile="generic",
        prover_extra_body='{"reasoning_effort": "high"}',
        prover_max_retries=4,
        model_endpoint="http://main.invalid/v1",
        model_key="k",
    )
    values.update(overrides)
    config = SimpleNamespace(**values)
    config.prover_extra_body_dict = lambda: AIConfig(
        model_name="m", prover_extra_body=config.prover_extra_body
    ).prover_extra_body_dict()
    return config


class TestKimiProverClient(unittest.TestCase):
    def test_client_uses_the_api_settings(self):
        step = WholeProofStep(kimi_config())
        self.assertIs(step.profile, GENERIC_PROFILE)
        client = step.llm
        self.assertEqual(client.max_retries, 4)
        self.assertEqual(client.temperature, 1.0)  # the API's fixed value; anything else is an error
        self.assertEqual(client.top_p, 0.95)       # likewise fixed by the API
        self.assertEqual(client.extra_body, {"reasoning_effort": "high"})
        self.assertEqual(str(client.openai_api_base), "https://os.openmathmodel.org/v1")

    def test_local_servers_keep_one_retry_by_default(self):
        config = kimi_config(prover_extra_body="")
        del config.prover_max_retries
        self.assertEqual(WholeProofStep(config).llm.max_retries, 1)

    def test_retry_setting_from_the_environment(self):
        env = {"QEDAI_PROVER_MAX_RETRIES": "4", "QEDAI_PROVER2_MODEL_NAME": "kimi",
               "QEDAI_PROVER2_ENDPOINT": "https://os.openmathmodel.org/v1", "QEDAI_PROVER2_MAX_RETRIES": "6"}
        with patch.dict(os.environ, env, clear=False):
            for name in ("QEDAI_PROVER3_MODEL_NAME", "QEDAI_PROVER4_MODEL_NAME"):
                os.environ.pop(name, None)
            config = AIConfig(model_name="main", prover_model_name="goedel", prover_endpoint="http://g.invalid/v1")
            self.assertEqual(config.prover_max_retries, 4)
            self.assertEqual([item.prover_max_retries for item in config.prover_configs()], [4, 6])
            self.assertEqual(config.to_dict()["prover_max_retries"], 4)

    def test_the_key_also_goes_in_x_api_key(self):
        # The OpenMathOS gateway reads its team key (nuc_ak_...) from x-api-key.
        self.assertEqual(WholeProofStep(kimi_config()).llm.default_headers, {"x-api-key": "test-key"})
        local = WholeProofStep(kimi_config(prover_key="EMPTY", prover_extra_body=""))
        self.assertFalse(local.llm.default_headers)

    def test_sketch_model_client_gets_the_header_and_its_timeout(self):
        from backend.src.formalizer.llm_formalizer import LLMFormalizer

        env = {
            "QEDAI_MODEL_NAME": "glm-4.6", "QEDAI_MODEL_ENDPOINT": "http://localhost:1/v1", "OPENAI_API_KEY": "EMPTY",
            "QEDAI_SKETCH_MODEL_NAME": "claude-openmathos-k3-1-pro",
            "QEDAI_SKETCH_MODEL_ENDPOINT": "https://os.openmathmodel.org/v1",
            "QEDAI_SKETCH_API_KEY": "team-key", "QEDAI_SKETCH_TEMPERATURE": "1.0", "QEDAI_SKETCH_TIMEOUT": "1800",
            "QEDAI_SKETCH_EXTRA_BODY": "{}", "QEDAI_DPPS_MODEL_NAME": "", "QEDAI_MODEL_TIMEOUT": "",
        }
        with patch.dict(os.environ, env, clear=False):
            config = AIConfig()
            sketch = LLMFormalizer(config.for_role("sketch")).llm
            main = LLMFormalizer(config.for_role("dpps")).llm
        self.assertEqual(sketch.default_headers, {"x-api-key": "team-key"})
        self.assertEqual(sketch.request_timeout, 1800.0)
        self.assertEqual(sketch.temperature, 1.0)
        self.assertEqual(str(sketch.openai_api_base), "https://os.openmathmodel.org/v1")
        self.assertFalse(main.default_headers)          # local vLLM: no key, no header
        self.assertIsNone(main.request_timeout)          # library default


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


try:
    import torch  # noqa: F401
    import torch_geometric  # noqa: F401

    HAS_HEAT_DEPENDENCIES = True
except ImportError:
    HAS_HEAT_DEPENDENCIES = False


@unittest.skipUnless(HAS_HEAT_DEPENDENCIES, "torch and torch-geometric are unavailable")
class TestHEATProofGraphEncoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dpps = _load_module(
            "qedai_dpps_heat_test",
            ROOT / "backend" / "src" / "steps" / "dpps.py",
        )
        cls.heat = _load_module(
            "qedai_heat_encoder_test",
            ROOT / "backend" / "src" / "encoder" / "heat_encoder.py",
        )

    def _proof_context(self):
        package = self.dpps.SubgoalPackage.from_mapping(
            {
                "subgoal_id": 7,
                "natural_language_statement": "prove that one equals one",
                "formal_statement": "1 = 1",
                "hypotheses": [],
                "dependencies": [3],
                "imports": ["Mathlib"],
                "lemmas": [
                    {
                        "id": "Eq.refl",
                        "statement": "a = a",
                        "relevance_score": 0.95,
                        "type_compatibility": 1.0,
                    }
                ],
                "tactics": ["rfl"],
                "compute_budget": 16.0,
            },
            0,
        )
        search = self.dpps.DistributedParallelProofSearch(None)
        graph = search._initial_graph(package)
        state = self.dpps.SearchState(
            state_hash="initial",
            goals=("\u22a2 1 = 1",),
            actions=(),
            score_vector=(0.0,) * len(self.dpps.DPPS_OBJECTIVES),
            scalar_score=0.0,
            verifier_distance=1.0,
            total_cost=1.0,
            depth=0,
        )
        search._record_state(graph, package, state, "verified")
        return graph, state, package

    def test_real_heat_forward_scores_every_action(self):
        graph, state, package = self._proof_context()
        encoder = self.heat.HEATProofGraphEncoder(
            checkpoint_path=None,
            input_dim=32,
            hidden_dim=32,
            heads=4,
            device="cpu",
            allow_untrained=True,
        )

        node_ids, _, edge_index, _, edge_type, edge_attr = encoder._graph_tensors(graph)
        self.assertIn(f"proof-state:{package.subgoal_id}:{state.state_hash}", node_ids)
        self.assertEqual(edge_index.shape[1], len(graph.edges) * 2)
        self.assertEqual(edge_type.shape[0], edge_index.shape[1])
        self.assertEqual(tuple(edge_attr.shape), (edge_index.shape[1], 4))

        actions = ["rfl", "exact Eq.refl"]
        scores = encoder.score_actions(graph, state, actions, package)
        self.assertEqual(set(scores), set(actions))
        self.assertTrue(all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in scores.values()))

    def test_schema_checked_checkpoint_activates_heat_profile(self):
        graph, state, package = self._proof_context()
        encoder = self.heat.HEATProofGraphEncoder(
            checkpoint_path=None,
            input_dim=32,
            hidden_dim=32,
            heads=4,
            device="cpu",
            allow_untrained=True,
        )
        payload = encoder.checkpoint_payload(
            {"purpose": "unit-test-smoke-checkpoint"}
        )

        with (
            mock.patch.object(Path, "is_file", return_value=True),
            mock.patch.object(torch, "load", return_value=payload),
        ):
            search = self.dpps.DistributedParallelProofSearch(
                None,
                architecture_profile="premium_heat",
                heat_checkpoint_path="mock-qedai-heat.pt",
                allow_encoder_fallback=False,
            )
            self.assertEqual(type(search.graph_encoder).__name__, "HEATProofGraphEncoder")
            self.assertTrue(search.graph_encoder.trained)
            scores = search._score_actions(graph, state, ["rfl"], package)
            self.assertIn("rfl", scores)

    def test_runtime_failure_uses_explicit_fallback(self):
        class BrokenEncoder:
            def score_actions(self, graph, state, actions, package):
                return {action: float("nan") for action in actions}

        graph, state, package = self._proof_context()
        search = self.dpps.DistributedParallelProofSearch(
            None,
            graph_encoder=BrokenEncoder(),
            allow_encoder_fallback=True,
        )
        scores = search._score_actions(graph, state, ["rfl"], package)
        self.assertTrue(0.0 <= scores["rfl"] <= 1.0)
        self.assertTrue(any("inference failed" in warning for warning in search.encoder_warnings))


if __name__ == "__main__":
    unittest.main()

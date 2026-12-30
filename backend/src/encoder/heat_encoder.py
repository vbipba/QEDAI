"""Edge-aware heterogeneous graph ranking for verifier-guided DPPS.

The model in this module is deliberately independent of the DPPS search
engine.  It consumes the proof graph through its public, duck-typed fields and
implements ``score_actions``.  A checkpoint is mandatory for production use;
random weights are allowed only for explicit smoke tests.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


NODE_KINDS = (
    "unknown",
    "subgoal_NL",
    "subgoal_Lean",
    "hypothesis",
    "mathlib_module",
    "lemma",
    "tactic",
    "proof_state",
    "Lean_error",
    "repair",
    "verifier_result",
)

BASE_EDGE_KINDS = (
    "aligned_with",
    "applies_to",
    "depends_on",
    "provides_context",
    "retrieves",
    "has_state",
    "transforms_to",
    "fails_with",
    "repaired_by",
    "verifies",
)

# HEATConv is directional.  Explicit inverse relation types let retrieved
# evidence influence a state while also letting state/error information flow
# back toward the formal subgoal and the rest of the graph.
EDGE_KINDS = (
    "unknown",
    *BASE_EDGE_KINDS,
    *(f"reverse:{kind}" for kind in BASE_EDGE_KINDS),
)

DEFAULT_MODEL_CONFIG = {
    "input_dim": 128,
    "hidden_dim": 128,
    "heads": 4,
}


def _hashed_text_features(text: str, dimension: int) -> list[float]:
    """Dependency-free, deterministic text features suitable for checkpoint IO.

    A production checkpoint may replace this with learned NL/Lean embeddings,
    but a stable featurizer keeps graph conversion reproducible and testable.
    """
    vector = [0.0] * dimension
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_'.]*|[^\s]", text.lower())
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dimension
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[bucket] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return default
    return converted if math.isfinite(converted) else default


class HEATProofGraphEncoder:
    """PyG HEATConv action ranker implementing DPPS ``ProofGraphEncoder``.

    The checkpoint contains the graph encoder and action-ranking head.  It must
    be trained from Lean transition traces; merely loading PyG supplies the
    architecture, not theorem-proving knowledge.
    """

    checkpoint_format = "qedai-heat-v1"

    def __init__(
        self,
        checkpoint_path: str | None,
        input_dim: int | None = None,
        hidden_dim: int | None = None,
        heads: int | None = None,
        device: str | None = None,
        allow_untrained: bool = False,
    ) -> None:
        if not checkpoint_path and not allow_untrained:
            raise ValueError("A trained QEDAI-HEAT checkpoint is required")

        try:
            import torch
            from torch import nn
            from torch_geometric.nn import HEATConv
        except ImportError as exc:  # pragma: no cover - depends on deployment
            raise RuntimeError("QEDAI-HEAT requires torch and torch-geometric") from exc

        payload = None
        if checkpoint_path:
            path = Path(checkpoint_path).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"QEDAI-HEAT checkpoint not found: {path}")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self._validate_checkpoint_payload(payload)

        checkpoint_config = payload.get("model_config", {}) if payload else {}
        resolved_config = {
            "input_dim": int(
                input_dim if input_dim is not None
                else checkpoint_config.get("input_dim", DEFAULT_MODEL_CONFIG["input_dim"])
            ),
            "hidden_dim": int(
                hidden_dim if hidden_dim is not None
                else checkpoint_config.get("hidden_dim", DEFAULT_MODEL_CONFIG["hidden_dim"])
            ),
            "heads": int(
                heads if heads is not None
                else checkpoint_config.get("heads", DEFAULT_MODEL_CONFIG["heads"])
            ),
        }
        if payload and checkpoint_config and resolved_config != {
            key: int(checkpoint_config[key]) for key in DEFAULT_MODEL_CONFIG
        }:
            raise ValueError("QEDAI-HEAT constructor dimensions do not match the checkpoint")
        if resolved_config["input_dim"] < 8:
            raise ValueError("input_dim must be at least 8")
        if resolved_config["hidden_dim"] <= 0 or resolved_config["heads"] <= 0:
            raise ValueError("hidden_dim and heads must be positive")
        if resolved_config["hidden_dim"] % resolved_config["heads"]:
            raise ValueError("hidden_dim must be divisible by heads")

        input_dim = resolved_config["input_dim"]
        hidden_dim = resolved_config["hidden_dim"]
        heads = resolved_config["heads"]

        class _HEATActionRanker(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.heat1 = HEATConv(
                    input_dim,
                    hidden_dim // heads,
                    len(NODE_KINDS),
                    len(EDGE_KINDS),
                    edge_type_emb_dim=16,
                    edge_dim=4,
                    edge_attr_emb_dim=16,
                    heads=heads,
                    concat=True,
                    dropout=0.1,
                )
                self.heat2 = HEATConv(
                    hidden_dim,
                    hidden_dim,
                    len(NODE_KINDS),
                    len(EDGE_KINDS),
                    edge_type_emb_dim=16,
                    edge_dim=4,
                    edge_attr_emb_dim=16,
                    heads=1,
                    concat=False,
                    dropout=0.1,
                )
                self.action_encoder = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
                )
                self.rank_head = nn.Sequential(
                    nn.Linear(hidden_dim * 3, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, 1),
                )

            def encode(self, x, edge_index, node_type, edge_type, edge_attr):
                h = torch.nn.functional.gelu(
                    self.heat1(x, edge_index, node_type, edge_type, edge_attr)
                )
                return torch.nn.functional.gelu(
                    self.heat2(h, edge_index, node_type, edge_type, edge_attr)
                )

            def rank(self, state_embedding, graph_embedding, action_features):
                action_embedding = self.action_encoder(action_features)
                state_batch = state_embedding.expand(action_embedding.shape[0], -1)
                graph_batch = graph_embedding.expand(action_embedding.shape[0], -1)
                return self.rank_head(
                    torch.cat((state_batch, graph_batch, action_embedding), dim=-1)
                ).squeeze(-1)

        self.torch = torch
        self.model_config = resolved_config
        self.input_dim = input_dim
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = _HEATActionRanker().to(self.device)
        self.trained = False

        if payload:
            self.model.load_state_dict(payload["state_dict"], strict=True)
            self.trained = True
        self.model.eval()

    @classmethod
    def _validate_checkpoint_payload(cls, payload: Any) -> None:
        if not isinstance(payload, Mapping) or "state_dict" not in payload:
            raise ValueError("Invalid QEDAI-HEAT checkpoint: expected a state_dict payload")
        if payload.get("format") != cls.checkpoint_format:
            raise ValueError(f"Unsupported QEDAI-HEAT checkpoint format: {payload.get('format')!r}")
        if tuple(payload.get("node_kinds", ())) != NODE_KINDS:
            raise ValueError("QEDAI-HEAT checkpoint node schema does not match this runtime")
        if tuple(payload.get("edge_kinds", ())) != EDGE_KINDS:
            raise ValueError("QEDAI-HEAT checkpoint edge schema does not match this runtime")
        model_config = payload.get("model_config")
        if not isinstance(model_config, Mapping) or any(key not in model_config for key in DEFAULT_MODEL_CONFIG):
            raise ValueError("QEDAI-HEAT checkpoint is missing model_config metadata")

    def save_checkpoint(
        self,
        path: str | Path,
        training_metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Persist weights together with the graph schema required to load them."""
        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.torch.save(self.checkpoint_payload(training_metadata), destination)
        return destination

    def checkpoint_payload(
        self,
        training_metadata: Mapping[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Build the portable, schema-versioned checkpoint representation."""
        return {
            "format": self.checkpoint_format,
            "model_config": dict(self.model_config),
            "node_kinds": NODE_KINDS,
            "edge_kinds": EDGE_KINDS,
            "state_dict": self.model.state_dict(),
            "training_metadata": dict(training_metadata or {}),
        }

    def _graph_tensors(self, graph: Any):
        torch = self.torch
        node_ids = list(graph.nodes)
        if not node_ids:
            raise ValueError("QEDAI-HEAT cannot encode an empty proof graph")
        node_index = {node_id: index for index, node_id in enumerate(node_ids)}
        node_kind = {kind: index for index, kind in enumerate(NODE_KINDS)}
        edge_kind = {kind: index for index, kind in enumerate(EDGE_KINDS)}

        features = []
        node_types = []
        for node_id in node_ids:
            node = graph.nodes[node_id]
            vector = _hashed_text_features(f"{node.kind} {node.provenance} {node.label}", self.input_dim)
            vector[0] = _finite_float(node.confidence, 1.0)
            vector[1] = min(1.0, len(node.label) / 2048.0)
            features.append(vector)
            node_types.append(node_kind.get(node.kind, 0))

        edges = list(graph.edges)
        if not edges:
            # HEAT requires message-passing edges. A typed self-loop is neutral
            # and keeps isolated preflight graphs encodable.
            edge_pairs = [[0], [0]]
            edge_types = [0]
            edge_attributes = [[1.0, 0.0, 0.0, 0.0]]
        else:
            sources = []
            targets = []
            edge_types = []
            edge_attributes = []
            for edge in edges:
                extras = list(getattr(edge, "attributes", ()))[:3]
                attributes = [
                    _finite_float(edge.confidence, 1.0),
                    *(_finite_float(value) for value in extras),
                    *([0.0] * (3 - len(extras))),
                ]
                source = node_index[edge.source]
                target = node_index[edge.target]
                sources.extend((source, target))
                targets.extend((target, source))
                edge_types.extend((
                    edge_kind.get(edge.kind, 0),
                    edge_kind.get(f"reverse:{edge.kind}", 0),
                ))
                edge_attributes.extend((attributes, attributes))
            edge_pairs = [sources, targets]

        return (
            node_ids,
            torch.tensor(features, dtype=torch.float32, device=self.device),
            torch.tensor(edge_pairs, dtype=torch.long, device=self.device),
            torch.tensor(node_types, dtype=torch.long, device=self.device),
            torch.tensor(edge_types, dtype=torch.long, device=self.device),
            torch.tensor(edge_attributes, dtype=torch.float32, device=self.device),
        )

    def score_actions(self, graph: Any, state: Any, actions: Sequence[str], package: Any) -> Dict[str, float]:
        if not actions:
            return {}
        torch = self.torch
        node_ids, x, edge_index, node_type, edge_type, edge_attr = self._graph_tensors(graph)
        expected_state_id = f"proof-state:{package.subgoal_id}:{state.state_hash}"
        state_id = expected_state_id if expected_state_id in node_ids else f"subgoal-lean:{package.subgoal_id}"
        state_index = node_ids.index(state_id) if state_id in node_ids else 0
        action_features = torch.tensor(
            [_hashed_text_features(action, self.input_dim) for action in actions],
            dtype=torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            embeddings = self.model.encode(x, edge_index, node_type, edge_type, edge_attr)
            logits = self.model.rank(embeddings[state_index], embeddings.mean(dim=0), action_features)
            probabilities = torch.sigmoid(logits).cpu().tolist()
        return {action: float(score) for action, score in zip(actions, probabilities)}

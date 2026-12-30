"""
QEDAI - AI Mathematical Proof Assistant

Main package for the QEDAI system that converts natural language mathematical problems
into formal Lean 4 proofs with human-readable explanations.

Components:
- LLM Formalizer: Converts natural language to Lean 4 skeletons
- Proof Planner: Decomposes goals into subgoals using neuro-symbolic planning
- GNN Encoder: Encodes proof graphs using Graph Neural Networks
- Vector Database: Retrieves relevant lemmas using semantic similarity
- Lean Verifier: Validates proofs using Lean 4 theorem prover
- Web Interface: REST API and web interface for interactive use
"""

__version__ = "1.0.0"
__author__ = "QEDAI Team"
__description__ = "AI system for converting natural language mathematical problems into formal Lean 4 proofs"

from .utils.config import AIConfig


def __getattr__(name):
    """Lazily expose the canonical orchestrator without import side effects."""

    if name in {"QEDAI", "QEDAIOrchestrator", "QEDAIResult"}:
        from .core.qedai_orchestrator import QEDAIOrchestrator, QEDAIResult

        exports = {
            # Backward-compatible public name. It intentionally resolves to
            # the paper-aligned orchestrator, never the pre-PGTM legacy path.
            "QEDAI": QEDAIOrchestrator,
            "QEDAIOrchestrator": QEDAIOrchestrator,
            "QEDAIResult": QEDAIResult,
        }
        return exports[name]
    raise AttributeError(name)

# Re-export main classes for easy import
__all__ = [
    "AIConfig",
    "QEDAI",
    "QEDAIOrchestrator",
    "QEDAIResult",
]

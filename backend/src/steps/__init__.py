"""Lazy exports for the ordered QEDAI proof pipeline.

Keeping this package initializer side-effect free lets isolated PGTM, DPPS,
Pareto, and verifier tests run without loading every optional LLM provider.
"""

from importlib import import_module


_EXPORT_MODULES = {
    "AutoformalizeStep": ".autoformalization",
    "AutoformalizeResult": ".autoformalization",
    "ProofPlanningStep": ".proof_planner",
    "ProofPlanningResult": ".proof_planner",
    "ParallelGlobalTacticsManager": ".pgtm",
    "PGTMResult": ".pgtm",
    "DistributedParallelProofSearch": ".dpps",
    "DPPSResult": ".dpps",
    "ConvergenceMatcher": ".convergence_matcher",
    "ConvergenceResult": ".convergence_matcher",
    "ParetoFrontierFilter": ".pareto_filter",
    "ParetoResult": ".pareto_filter",
    "LeanVerificationStep": ".lean_verification",
    "LeanVerificationResult": ".lean_verification",
    "ErrorRepairModule": ".error_repair",
    "ErrorRepairResult": ".error_repair",
    "RepairRoute": ".error_repair",
    "RetryDirective": ".error_repair",
    "RobustSERAVGPController": ".error_repair",
    "StopReason": ".error_repair",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)
    return getattr(import_module(module_name, __name__), name)

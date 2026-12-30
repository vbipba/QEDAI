"""
QEDAI Main Orchestrator - Refactored Architecture

Orchestrates the complete neuro-symbolic theorem proving pipeline:
1. Autoformalization
2. Proof Planning
3. PGTM - Parallel Global Tactics Manager
4. DPPS - Distributed Parallel Proof Search
5. Convergence Matching
6. Pareto Frontier Filtering
7. Lean4 Verification
8. Error Repair with Replanning
"""

import asyncio
import copy
import logging
import os
import re
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

# Import pipeline steps
from ..steps.autoformalization import AutoformalizeStep, AutoformalizeResult
from ..steps.proof_planner import ProofPlanningStep, ProofPlanningResult
from ..steps.pgtm import ParallelGlobalTacticsManager, PGTMResult
from ..steps.dpps import (
    modernize_lean_syntax as _modernize,
    root_binders as _root_binders,
    subgoal_proposition as _subgoal_proposition,
)
from ..steps.dpps import (
    DistributedParallelProofSearch,
    DPPSResult,
    ReplLeanExecutor,
    SubgoalPackage,
    SubprocessLeanExecutor,
)
from ..steps.convergence_matcher import (
    ConvergenceMatcher,
    ConvergenceResult,
    ReplAssemblyVerifier,
    SubprocessAssemblyVerifier,
    build_partial_scaffold,
    root_prelude as _root_prelude,
)
from ..steps.proof_completion import (
    COMPLETION_SYSTEM_PROMPT,
    CompletionResult,
    PartialProofCompleter,
)
from ..verifier.lean_repl import LeanReplPool
from ..steps.pareto_filter import ParetoFrontierFilter, ParetoResult
from ..steps.lean_verification import LeanVerificationStep
from ..steps.whole_proof import FAILED_CANDIDATES_KEPT, WholeProofStep
from ..steps.sketch_prove import (
    INFORMAL_PROOF_SYSTEM_PROMPT,
    SKETCH_SYSTEM_PROMPT,
    SketchProver,
    SketchProveResult,
)
from ..steps.grounding import NameIndex, library_context
from ..steps.refinement import (
    LOOP_SYSTEM_PROMPT,
    REFINE_SYSTEM_PROMPT,
    PlainLoop,
    PlainLoopResult,
    RefinementLoop,
    RefinementResult,
    notes_for_replan,
)
from ..steps.error_repair import (
    ErrorAnalysis,
    ErrorRepairModule,
    RepairRoute,
    dependency_descendants,
    merge_subgoal_candidate_cache,
)

# Import existing components
from ..formalizer.llm_formalizer import LLMFormalizer
from ..planner.proof_planner import ProofPlanner
from ..vector_db.lemma_retrieval import LemmaRetriever
from ..verifier.lean_verifier import LeanVerifier, forbidden_trust_tokens
from ..utils.logger import proof_logger, lean_logger, ai_logger, configure_global_loggers
from ..utils.config import AIConfig, ProofConfig, LeanConfig
from ..utils.llm_usage import LLMUsageSnapshot, combine_usage
from .agent_roles import MathAgentRunner

# QEDAI_PIPELINE_MODE values: the full pipeline, or the model-alone baseline
# that runs only the whole-proof prover(s).
# full: the pipeline; prover-only: the model alone (STEP 1b and nothing else);
# loop: the plain edit-and-recompile baseline of docs/ARCHITECTURE_V2.md.
PIPELINE_MODES = ("full", "prover-only", "loop")


def resolve_pipeline_mode(mode: Optional[str], prover_count: int) -> str:
    """Validated pipeline mode; "prover-only" needs at least one prover."""

    value = str(mode or "full").strip().lower() or "full"
    if value not in PIPELINE_MODES:
        raise ValueError(f"QEDAI_PIPELINE_MODE={value!r}; choose one of {', '.join(PIPELINE_MODES)}")
    if value == "prover-only" and prover_count < 1:
        raise ValueError(
            "QEDAI_PIPELINE_MODE=prover-only needs a whole-proof prover; set QEDAI_PROVER_MODEL_NAME"
        )
    return value


# QEDAI_FALLBACK values: what runs after the whole-proof prover fails.
FALLBACK_STRATEGIES = ("classic", "sketch", "sketch+classic")


def resolve_fallback_strategy(value: Optional[str], prover_count: int) -> str:
    """Validated fallback strategy; sketch-and-prove needs a whole-proof prover for the gaps."""

    strategy = str(value or "classic").strip().lower() or "classic"
    if strategy not in FALLBACK_STRATEGIES:
        raise ValueError(f"QEDAI_FALLBACK={strategy!r}; choose one of {', '.join(FALLBACK_STRATEGIES)}")
    if strategy != "classic" and prover_count < 1:
        raise ValueError(
            f"QEDAI_FALLBACK={strategy} needs a whole-proof prover for the gaps; set QEDAI_PROVER_MODEL_NAME"
        )
    return strategy


@dataclass
class QEDAIResult:
    """Complete result from QEDAI system"""
    lean_proof: str
    formalized_code: str
    explanation: str
    subgoals: List[Dict[str, Any]]
    proof_steps: List[str]
    strategy: Dict[str, Any]
    confidence: float
    verification_time: float
    total_time: float
    components_used: List[str]
    success: bool
    iterations: int  # Number of error repair iterations
    error_message: Optional[str] = None
    lean_output: Optional[str] = None   # Raw Lean compiler stdout/stderr from last verification
    llm_calls: int = 0
    llm_usage_reported_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    component_metrics: Dict[str, Any] = None


class QEDAIOrchestrator:
    """Main QEDAI system orchestrator following the new architecture"""
    
    def __init__(self, config: AIConfig, proof_schwarz_encoder: Optional[Any] = None):
        """Initialize QEDAI with all pipeline components"""
        self.config = config
        self.proof_config = ProofConfig()
        self.lean_config = LeanConfig()
        self.lean_config.lean_executable = config.lean_executable
        self.lean_config.server_timeout = max(1, int(config.lean_timeout))
        self.proof_schwarz_encoder = proof_schwarz_encoder
        
        # Configure logging
        configure_global_loggers(config)
        self.logger = logging.getLogger(__name__)
        
        # Initialize all pipeline components
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize all pipeline components"""
        
        # LLM Formalizer. Each job (formalizer, planner, DPPS) may run on its
        # own model via QEDAI_<ROLE>_MODEL_NAME; unset roles share the main one.
        self.formalizer = LLMFormalizer(self.config.for_role("formalizer"))
        dpps_config = self.config.for_role("dpps")
        self.dpps_formalizer = (
            self.formalizer
            if dpps_config == self.config.for_role("formalizer")
            else LLMFormalizer(dpps_config)
        )
        # Sketch-and-prove may write its sketches with its own model
        # (QEDAI_SKETCH_*, e.g. Kimi K3.1 Pro); unset, it uses the DPPS model.
        sketch_config = self.config.for_role("sketch")
        self.sketch_formalizer = (
            self.dpps_formalizer if sketch_config == dpps_config else LLMFormalizer(sketch_config)
        )
        
        # Agent Runner for Multi-Agent Specialization
        self.agent_runner = MathAgentRunner(self.formalizer)
        
        # Vector Database for retrieval (needed by AutoformalizeStep)
        self.lemma_retriever = LemmaRetriever(
            db_path=self.config.vector_db_path,
            embedding_model_name=self.config.embedding_model,
            similarity_threshold=self.config.similarity_threshold,
            premise_similarity_threshold=self.config.premise_similarity_threshold,
        )
        
        # Step 1: Autoformalization
        self.autoformalize_step = AutoformalizeStep(self.formalizer, lemma_retriever=self.lemma_retriever)
        
        # Step 2: Proof Planning
        self.proof_planner = ProofPlanner(
            self.config.for_role("planner"), self.proof_config
        )
        self.planning_step = ProofPlanningStep(self.proof_planner)
        
        # Step 3: Parallel Global Tactics Manager
        self.pgtm = ParallelGlobalTacticsManager(
            lemma_retriever=self.lemma_retriever,
            pareto_alpha=0.1,
            ucb_exploration_weight=1.414
        )
        
        # Search-time Lean checks. With a REPL binary configured, DPPS and
        # convergence share a pool of persistent Lean processes that import
        # Mathlib once; otherwise every check is a fresh process.
        self.lean_repl_pool: Optional[LeanReplPool] = None
        if self.config.lean_repl_binary:
            self.lean_repl_pool = LeanReplPool.from_binary(
                self.config.lean_repl_binary,
                workspace_dir=os.getcwd(),
                size=self.config.lean_repl_pool_size,
                max_commands=self.config.lean_repl_max_commands,
            )
            lean_executor = ReplLeanExecutor(
                self.lean_repl_pool, timeout_seconds=self.lean_config.server_timeout
            )
            assembly_verifier = ReplAssemblyVerifier(
                self.lean_repl_pool, timeout_seconds=self.lean_config.server_timeout
            )
            self.logger.info(
                "Search-time Lean checks use the REPL at %s (pool size %d)",
                self.config.lean_repl_binary,
                self.config.lean_repl_pool_size,
            )
        else:
            lean_executor = SubprocessLeanExecutor(
                timeout_seconds=self.lean_config.server_timeout,
            )
            assembly_verifier = SubprocessAssemblyVerifier(
                timeout_seconds=self.lean_config.server_timeout,
            )

        # Sketch-and-prove compiles sketches (with `sorry`) through the same checker.
        self.lean_executor = lean_executor
        # Counterexample checks of sketch gaps: the same Lean, a short timeout.
        refute_timeout = max(1.0, float(getattr(self.config, "sketch_refute_timeout", 60.0) or 60.0))
        self.refute_executor = (
            ReplLeanExecutor(self.lean_repl_pool, timeout_seconds=refute_timeout)
            if self.lean_repl_pool is not None
            else SubprocessLeanExecutor(timeout_seconds=refute_timeout)
        )

        # Step 4: Distributed Parallel Proof Search
        self.dpps = DistributedParallelProofSearch(
            llm_formalizer=self.dpps_formalizer,
            num_candidates=3,
            beam_size=8,
            iteration_limit=12,
            lean_executor=lean_executor,
            feedback_callback=self._record_dpps_feedback,
            retrieval_refresh_callback=self._refresh_dpps_retrieval,
            architecture_profile=self.config.dpps_architecture_profile,
            heat_checkpoint_path=self.config.heat_checkpoint_path,
            proof_schwarz_encoder=self.proof_schwarz_encoder,
            allow_encoder_fallback=self.config.allow_encoder_fallback,
        )
        
        # Step 5: Convergence Matcher
        self.convergence_matcher = ConvergenceMatcher(
            max_chains_to_generate=10,
            verifier=assembly_verifier,
        )
        
        # Step 6: Pareto Frontier Filter
        self.pareto_filter = ParetoFrontierFilter()
        
        # Step 7: Lean Verifier and Verification Step
        self.lean_verifier = LeanVerifier(self.lean_config)
        self.lean_verification_step = LeanVerificationStep(
            self.lean_verifier,
            timeout_per_proof=self.lean_config.server_timeout,
        )
        
        # Step 8: Error Repair Module
        self.error_repair = ErrorRepairModule()

        # Optional whole-proof prover (e.g. Goedel-Prover-V2), tried on the
        # root theorem before planning. Disabled unless a prover model is set.
        # The portfolio is the first prover plus QEDAI_PROVER2_* ... (config).
        prover_configs = getattr(self.config, "prover_configs", None)
        configs = (
            prover_configs() if callable(prover_configs)
            else ([self.config] if self.config.prover_model_name else [])
        )
        self.whole_proof_steps: List[WholeProofStep] = [WholeProofStep(item) for item in configs]
        self.whole_proof_step: Optional[WholeProofStep] = (
            self.whole_proof_steps[0] if self.whole_proof_steps else None
        )
        for step in self.whole_proof_steps:
            self.logger.info(
                "Whole-proof prover %s (prompt profile %s)", step.model_name, step.profile.name
            )

        # "prover-only" is the model-alone baseline: the configured prover(s)
        # attack the theorem exactly as in STEP 1b and nothing else runs.
        self.pipeline_mode = resolve_pipeline_mode(
            getattr(self.config, "pipeline_mode", "full"), len(self.whole_proof_steps)
        )

        self.fallback_strategy = resolve_fallback_strategy(
            getattr(self.config, "fallback_strategy", "classic"), len(self.whole_proof_steps)
        )

        self.logger.info("QEDAI Orchestrator initialized with all pipeline components")

    def reset_adaptive_state(self) -> None:
        """Reset verifier-feedback learning between independent benchmark tasks."""

        self.pgtm.round = 0
        self.pgtm.memory.clear()
        self.error_repair.repair_counter = 0
        self.error_repair.repair_memory.clear()
        self.error_repair.begin_problem()

    def _usage_trackers(self):
        trackers = []
        for formalizer in (
            self.formalizer,
            getattr(self, "dpps_formalizer", None),
            getattr(self, "sketch_formalizer", None),
            getattr(self.proof_planner, "llm_formalizer", None),
            *(getattr(self, "whole_proof_steps", None) or [getattr(self, "whole_proof_step", None)]),
        ):
            tracker = getattr(formalizer, "usage_tracker", None)
            if tracker is not None and all(id(tracker) != id(item) for item in trackers):
                trackers.append(tracker)
        return trackers

    def _reset_llm_usage(self) -> None:
        for tracker in self._usage_trackers():
            tracker.reset()

    def _llm_usage(self) -> LLMUsageSnapshot:
        return combine_usage(*(tracker.snapshot() for tracker in self._usage_trackers()))

    def _usage_result_fields(self) -> Dict[str, int]:
        usage = self._llm_usage()
        return {
            "llm_calls": usage.calls,
            "llm_usage_reported_calls": usage.reported_calls,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
        }

    def progress_snapshot(self) -> Dict[str, Any]:
        """What the running (or last) ``solve_problem`` call has done so far.

        For a caller that gives up on the call -- the benchmark's wall-clock
        timeout cancels it -- so its record still says which steps ran, their
        counters and the tokens spent, instead of nothing."""

        components_used, component_metrics = getattr(self, "_live_progress", ([], {}))
        return {
            "components_used": list(components_used),
            "component_metrics": copy.deepcopy(component_metrics),
            **self._usage_result_fields(),
        }

    @staticmethod
    def _empty_component_metrics() -> Dict[str, Any]:
        """Create paper-facing telemetry without requiring log parsing."""

        return {
            "planner": {
                "calls": 0, "rejected_subgoals": 0, "repaired_subgoals": 0, "seconds": 0.0,
            },
            "pgtm": {
                "calls": 0, "subgoals": 0, "retrieval_seconds": 0.0,
                "lemmas_retrieved": 0, "tactics_retrieved": 0,
                "avg_relevance": 0.0, "selected_arms": 0, "gap_flags": 0,
            },
            "dpps": {
                "calls": 0, "subgoals": 0, "proofs_generated": 0,
                "verified_subgoals": 0, "verification_calls": 0,
                "search_seconds": 0.0, "graph_nodes": 0, "graph_edges": 0,
                "budget_exhausted_subgoals": 0, "failure_count": 0,
                "action_outcomes": {}, "error_samples": {}, "preflight_samples": {},
            },
            "sketch": {
                "calls": 0, "sketches_generated": 0, "sketches_valid": 0, "sketch_checks": 0,
                "holes": 0, "holes_proved": 0, "lemma_samples": 0, "lemma_lean_checks": 0,
                "recursive_sketches": 0, "final_checks": 0, "verified": 0, "seconds": 0.0,
                "refutation_checks": 0, "holes_refuted": 0, "holes_refuted_certified": 0,
                "resketches": 0, "name_hints_given": 0, "library_declarations": 0,
                "informal_proofs": 0, "steps_described": 0, "holes_searched": 0, "holes_proved_by_search": 0,
                "gap_proofs": 0, "assemblies_built": 0, "complete_proofs_checked": 0, "complete_proofs_verified": 0,
            },
            "completion": {
                "calls": 0, "islands": 0, "holes": 0, "samples_generated": 0,
                "verification_calls": 0, "rejected_candidates": 0,
                "revision_rounds": 0, "verified": 0, "seconds": 0.0,
            },
            "refinement": {
                "calls": 0, "candidates": 0, "rule_repairs": 0, "rule_verified": 0,
                "model_rounds": 0, "model_verified": 0, "truncated": 0, "lean_checks": 0,
                "replans": 0, "replan_verified": 0, "verified": 0, "seconds": 0.0,
            },
            "plain_loop": {
                "calls": 0, "drafts": 0, "truncated": 0, "rounds": 0, "lean_checks": 0, "verified": 0,
                "seconds": 0.0,
            },
            "convergence": {
                "calls": 0, "chains_generated": 0, "combinations_explored": 0,
                "prefix_verification_calls": 0, "full_verification_calls": 0,
                "pruned_prefixes": 0, "matching_seconds": 0.0,
            },
            "pareto": {
                "calls": 0, "candidates_evaluated": 0, "frontier_size": 0,
                "filtered_count": 0, "dominated_count": 0,
                "hard_rejected_count": 0, "deduplicated_count": 0,
                "filtering_seconds": 0.0, "selected_verified": 0,
            },
            "sera": {
                "calls": 0, "verification_calls": 0, "repair_attempts": 0,
                "successful_repairs": 0, "repair_seconds": 0.0,
                "recovered": 0, "failure_count": 0,
            },
            "whole_proof": {
                "calls": 0, "samples_generated": 0, "verification_calls": 0,
                "rejected_candidates": 0, "truncated_replies": 0, "revision_rounds": 0,
                "verified": 0, "seconds": 0.0,
            },
        }

    @staticmethod
    def _provided_formalization(
        natural_language_problem: str,
        formal_statement: str,
    ) -> AutoformalizeResult:
        """Build a trusted benchmark root from an externally supplied statement."""

        source = str(formal_statement or "").strip()
        if not source:
            raise ValueError("Provided formal statement is empty")
        if not re.search(r"(?m)^\s*(?:theorem|lemma|example)\b", source):
            raise ValueError("Provided formal statement contains no theorem declaration")
        forbidden = forbidden_trust_tokens(source)
        if forbidden:
            raise ValueError(
                "Provided formal statement contains forbidden proof constructs: "
                + ", ".join(forbidden)
            )
        required_imports = [
            line.strip()[len("import ") :].strip()
            for line in source.splitlines()
            if line.strip().startswith("import ")
        ]
        return AutoformalizeResult(
            natural_language_statement=natural_language_problem,
            formal_statement=source,
            lean_skeleton=source,
            required_imports=list(dict.fromkeys(required_imports)),
            confidence_score=1.0,
            formalization_time=0.0,
            llm_model_used="provided-reference",
            formalization_strategy="provided_formal_statement",
            success=True,
        )

    def _record_dpps_feedback(self, event: Dict[str, Any]) -> None:
        """Route accepted Lean transitions back into PGTM's bandit memory."""
        fingerprint = event.get("fingerprint", "")
        arm_keys = event.get("arm_keys", [])
        vector = list(event.get("score_vector", []))
        if not fingerprint or not arm_keys:
            return
        # DPPS and PGTM share the white paper's seven proof-quality objectives.
        # Execution cost is enforced as a hard budget and deterministic
        # tie-breaker rather than promoted to a competing quality objective.
        if len(vector) < 7:
            accepted = 1.0 if event.get("accepted") else 0.0
            vector = [accepted, 0.0, 0.0, 0.0, accepted, 0.5, 0.5]
        for arm_key in arm_keys:
            self.pgtm.update(fingerprint, arm_key, vector[:7])

    async def _refresh_dpps_retrieval(self, package, goals):
        """Refresh premises from the current Lean state after beam stagnation."""
        if not goals:
            return []
        query = "\n".join(goals)
        try:
            results = await asyncio.to_thread(self.lemma_retriever.batch_retrieve, [query], 8)
        except Exception as exc:
            self.logger.warning("DPPS retrieval refresh failed: %s", exc)
            return []
        if not results:
            return []
        result = results[0]
        return [
            {
                "id": lemma.id,
                "statement": lemma.statement,
                "relevance_score": float(score),
                "source": lemma.source,
            }
            for lemma, score in zip(result.lemmas, result.scores)
        ]

    async def _targeted_sera_repair(
        self,
        proof_code: str,
        analysis: ErrorAnalysis,
        subgoal_candidates: Dict[int, List[Any]],
        model_name: Optional[str],
    ) -> List[str]:
        """Ask the proof model for a final, tightly-scoped local repair.

        SERA-VGP validates the returned source, limits its diff, rejects trust
        bypasses, and sends it back through Lean.  Consequently this method is
        only a proposal source and is never a verifier substitute.
        """

        affected = ", ".join(str(item) for item in analysis.affected_subgoal_ids) or "unknown"
        prompt = f"""You are repairing one Lean 4 compiler failure.
Return either the complete Lean source with only the failed line/local block changed,
or at most two replacement tactic lines. Preserve the theorem statement and imports.
Do not use sorry, admit, axioms, unsafe declarations, or native_decide.

Affected QEDAI subgoals: {affected}
Error category: {analysis.error_type}
Failed line: {analysis.line or 'unknown'}
Failed tactic: {analysis.failed_tactic or 'unknown'}
Lean diagnostic:
{analysis.error_message[:2400]}

Lean source:
```lean
{proof_code}
```
"""
        try:
            result = await self.formalizer.formalize_problem(
                prompt,
                mode="skeleton_only",
                model_name=model_name,
            )
        except Exception as exc:
            self.logger.warning("Targeted SERA-VGP model repair failed: %s", exc)
            return []
        proposal = str(getattr(result, "lean_skeleton", "") or "").strip()
        return [proposal] if proposal else []
    
    @staticmethod
    def _prover_slug(model_name: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", str(model_name).split("/")[-1].lower()).strip("_") or "prover"

    async def _run_whole_proof_portfolio(
        self,
        autoformalize_result: AutoformalizeResult,
        informal: str,
        verifier,
        component_metrics: Dict[str, Any],
    ):
        """STEP 1b: every configured prover attacks the root theorem at once.

        Provers run concurrently on their own servers; the first proof Lean
        verifies wins and the others are cancelled.  Returns ``(result, step)``
        for the winner, or ``(last finished result, None)``.
        """
        steps = list(getattr(self, "whole_proof_steps", None) or [self.whole_proof_step])
        metrics = component_metrics["whole_proof"]
        metrics["calls"] += 1
        started = time.time()

        async def run(step):
            return await step.prove(
                autoformalize_result.formal_statement,
                verifier,
                fallback_imports=autoformalize_result.required_imports,
                informal=informal,
            )

        tasks = {asyncio.ensure_future(run(step)): step for step in steps}
        finished: List[tuple] = []
        winner = None
        try:
            pending = set(tasks)
            while pending and winner is None:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    step = tasks[task]
                    try:
                        result = task.result()
                    except Exception as exc:  # one prover's failure must not stop the others
                        self.logger.warning("Whole-proof prover %s failed: %s", step.model_name, exc)
                        continue
                    finished.append((step, result))
                    if result.success and winner is None:
                        winner = (step, result)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        for step, result in finished:
            slug = self._prover_slug(step.model_name)
            metrics["samples_generated"] += result.samples_generated
            metrics["verification_calls"] += result.verification_calls
            metrics["rejected_candidates"] += result.rejected_candidates
            metrics["truncated_replies"] = int(metrics.get("truncated_replies", 0)) + int(
                getattr(result, "truncated_replies", 0) or 0
            )
            metrics["revision_rounds"] += result.revision_rounds
            for key, value in (
                ("samples", result.samples_generated),
                ("lean_checks", result.verification_calls),
                ("verified", int(result.success)),
            ):
                name = f"prover_{slug}_{key}"
                metrics[name] = int(metrics.get(name, 0)) + int(value)
        metrics["cancelled_provers"] = int(metrics.get("cancelled_provers", 0)) + (
            len(steps) - len(finished)
        )
        metrics["verified"] += int(winner is not None)
        metrics["seconds"] += time.time() - started
        if winner is not None:
            return winner[1], winner[0]
        messages = "; ".join(
            f"{step.model_name}: {result.error_message}" for step, result in finished if result.error_message
        )
        last = finished[-1][1] if finished else None
        if last is not None:
            # The refinement loop starts from the closest misses of every prover.
            pooled = [
                item for _step, result in finished for item in (getattr(result, "failed_candidates", None) or [])
            ]
            pooled.sort(key=lambda item: int(item.get("errors", 0) or 0))
            last.failed_candidates = pooled[:FAILED_CANDIDATES_KEPT]
        if last is not None and messages:
            last.error_message = messages
        return last, None

    async def _run_sketch_prove(
        self,
        autoformalize_result: AutoformalizeResult,
        informal: str,
        model_name: Optional[str],
        component_metrics: Dict[str, Any],
        time_budget: Optional[float] = None,
    ) -> SketchProveResult:
        """STEP 1c: the planner model sketches, Lean checks, the prover fills the gaps.

        ``time_budget`` overrides the configured one (the replan of stage 9 is shorter).
        """

        metrics = component_metrics.setdefault("sketch", self._empty_component_metrics()["sketch"])
        prover = self.whole_proof_steps[0]
        sketcher = getattr(self, "sketch_formalizer", None) or self.dpps_formalizer
        # A request's model name selects among the main-model clients; a
        # dedicated sketch model (QEDAI_SKETCH_MODEL_NAME) keeps its own.
        sketch_model_name = model_name if sketcher is self.dpps_formalizer else None

        sketch_tokens = int(getattr(self.config, "sketch_max_tokens", 8192) or 8192)

        async def generate(prompt: str) -> str:
            return await sketcher.complete(
                prompt,
                system_prompt=SKETCH_SYSTEM_PROMPT,
                model_name=sketch_model_name,
                max_tokens=sketch_tokens,
            )

        async def write_informal_proof(prompt: str) -> str:
            return await sketcher.complete(
                prompt,
                system_prompt=INFORMAL_PROOF_SYSTEM_PROMPT,
                model_name=sketch_model_name,
                max_tokens=int(getattr(self.config, "sketch_informal_max_tokens", 0) or 0) or sketch_tokens,
            )

        async def verifier(proof_id: int, proof_code: str):
            return await self.lean_verification_step._verify_single_proof(
                proof_id=proof_id, proof_code=proof_code, original_code=proof_code,
            )

        async def prove_lemma(lemma_source: str, time_budget: float, samples: int, informal: str = "", collect: int = 1):
            # The step in words goes to the prover as the lemma's informal statement;
            # `collect` asks for several verified proofs (stages 6 and 7 choose among them).
            words: Dict[str, Any] = {"informal": informal} if informal else {}
            if collect > 1:
                words["collect"] = collect
            return await prover.prove(lemma_source, verifier, time_budget=time_budget, samples=samples, **words)

        gap_ids = iter(range(1, 10**6))

        async def search_gap(statement: str, informal: str, context: str, budget: float):
            return await self._search_gap(
                next(gap_ids), statement, informal, context, budget, model_name, component_metrics
            )

        can_search = (
            getattr(self.config, "sketch_search_gaps", False)
            and getattr(self, "pgtm", None) is not None
            and getattr(self, "dpps", None) is not None
        )

        config = self.config
        library = ""
        if getattr(config, "sketch_library", False):
            imports = "".join(f"import {module}\n" for module in autoformalize_result.required_imports or ())
            try:
                library = library_context(
                    imports + (autoformalize_result.formal_statement or ""),
                    os.getcwd(),
                    limit=max(1, int(getattr(config, "sketch_library_limit", 40) or 40)),
                )
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                self.logger.warning("Sketch library context unavailable: %s", exc)
            metrics["library_declarations"] = int(metrics.get("library_declarations", 0)) + library.count("\n- `")
        refute_executor = getattr(self, "refute_executor", None)
        # Stages 6 and 7 on the gaps: the Convergence Matcher and the Pareto
        # selector of the classic loop, on several verified proofs per gap.
        select = bool(getattr(config, "sketch_select", False))
        step = SketchProver(
            generate,
            self.lean_executor._run_lean,
            prove_lemma,
            verifier,
            sketch_samples=getattr(config, "sketch_samples", 4),
            sketch_revisions=getattr(config, "sketch_revisions", 1),
            max_sketches=getattr(config, "sketch_max_sketches", 2),
            min_holes=getattr(config, "sketch_min_holes", 1),
            max_holes=getattr(config, "sketch_max_holes", 8),
            max_depth=getattr(config, "sketch_depth", 1),
            time_budget=(
                float(time_budget) if time_budget is not None else getattr(config, "sketch_time_budget", 1500.0)
            ),
            hole_samples=getattr(config, "sketch_hole_samples", 4),
            hole_time_budget=getattr(config, "sketch_hole_time_budget", 600.0),
            hole_parallelism=getattr(config, "sketch_hole_parallelism", 3),
            name_index=self._name_index(),
            refute=(
                refute_executor._run_lean
                if refute_executor is not None and getattr(config, "sketch_refute", False)
                else None
            ),
            informal_prover=(
                write_informal_proof if getattr(config, "sketch_informal_proof", False) else None
            ),
            search_gap=search_gap if can_search else None,
            search_time_budget=getattr(config, "sketch_search_time_budget", 300.0),
            gap_proofs=getattr(config, "sketch_gap_proofs", 1),
            matcher=getattr(self, "convergence_matcher", None) if select else None,
            selector=getattr(self, "pareto_filter", None) if select else None,
            assembly_calls=getattr(config, "sketch_assembly_calls", 16),
            assembly_beam=getattr(config, "sketch_assembly_beam", 2),
            assembly_chains=getattr(config, "sketch_assembly_chains", 3),
            assembly_checks=getattr(config, "sketch_assembly_checks", 3),
            assembly_time_budget=getattr(config, "sketch_assembly_time_budget", 240.0),
        )
        try:
            result = await step.solve(
                autoformalize_result.formal_statement,
                informal,
                autoformalize_result.required_imports,
                library=library,
            )
        except Exception as exc:  # the step must never take the pipeline down
            self.logger.exception("Sketch-and-prove failed")
            result = SketchProveResult(success=False, error_message=f"Sketch-and-prove error: {exc}")
        metrics["calls"] += 1
        for key in (
            "sketches_generated", "sketches_valid", "sketch_checks", "holes", "holes_proved",
            "lemma_samples", "lemma_lean_checks", "recursive_sketches", "final_checks",
            "refutation_checks", "holes_refuted", "holes_refuted_certified", "resketches", "name_hints_given",
            "informal_proofs", "steps_described", "holes_searched", "holes_proved_by_search",
            "gap_proofs", "assemblies_built", "complete_proofs_checked", "complete_proofs_verified",
        ):
            metrics[key] = int(metrics.get(key, 0)) + int(getattr(result, key, 0) or 0)
        metrics["verified"] += int(result.success)
        metrics["seconds"] += float(result.seconds or 0.0)
        for reason, count in result.sketch_rejections.items():
            key = f"refusal_{reason}"
            metrics[key] = int(metrics.get(key, 0)) + int(count)
        # Stages 6 and 7 ran on the gaps: count them where the classic loop counts them.
        empty = self._empty_component_metrics()
        if result.convergence:
            convergence = component_metrics.setdefault("convergence", empty["convergence"])
            for source_key, target_key in (
                ("calls", "calls"), ("chains", "chains_generated"), ("combinations", "combinations_explored"),
                ("prefix_checks", "prefix_verification_calls"), ("full_checks", "full_verification_calls"),
                ("pruned", "pruned_prefixes"), ("seconds", "matching_seconds"),
            ):
                convergence[target_key] = convergence.get(target_key, 0) + result.convergence.get(source_key, 0)
        if result.pareto:
            pareto = component_metrics.setdefault("pareto", empty["pareto"])
            for source_key, target_key in (
                ("calls", "calls"), ("evaluated", "candidates_evaluated"), ("frontier", "frontier_size"),
                ("filtered", "filtered_count"), ("dominated", "dominated_count"),
                ("hard_rejected", "hard_rejected_count"), ("deduplicated", "deduplicated_count"),
                ("seconds", "filtering_seconds"),
            ):
                pareto[target_key] = pareto.get(target_key, 0) + result.pareto.get(source_key, 0)
            if result.success and result.assembly_rank:
                pareto["selected_verified"] = pareto.get("selected_verified", 0) + 1
        return result

    async def _run_refinement(
        self,
        autoformalize_result: AutoformalizeResult,
        informal: str,
        model_name: Optional[str],
        component_metrics: Dict[str, Any],
        candidates: List[Dict[str, Any]],
    ) -> RefinementResult:
        """V2 stage 9, levels 1 and 2: repair the closest candidates by rule, then by the model."""

        metrics = component_metrics.setdefault("refinement", self._empty_component_metrics()["refinement"])
        config = getattr(self, "config", None)
        verification_step = getattr(self, "lean_verification_step", None)
        if verification_step is None:
            return RefinementResult(success=False, error_message="Refinement skipped: no verifier")
        dpps_formalizer = getattr(self, "dpps_formalizer", None)
        sketcher = getattr(self, "sketch_formalizer", None) or dpps_formalizer
        repair_model_name = model_name if sketcher is dpps_formalizer else None
        max_tokens = int(getattr(config, "refine_max_tokens", 0) or 0) or int(
            getattr(config, "sketch_max_tokens", 8192) or 8192
        )

        async def repair_model(prompt: str) -> str:
            return await sketcher.complete(
                prompt, system_prompt=REFINE_SYSTEM_PROMPT, model_name=repair_model_name, max_tokens=max_tokens
            )

        async def verifier(proof_id: int, proof_code: str):
            return await verification_step._verify_single_proof(
                proof_id=proof_id, proof_code=proof_code, original_code=proof_code,
            )

        # QEDAI_REFINE_MODEL=prover: the arm's whole-proof prover repairs, one
        # self-correction turn per round in its own format.
        prover = next(iter(getattr(self, "whole_proof_steps", None) or []), None)
        repair_turn = None
        if str(getattr(config, "refine_model", "sketch") or "sketch").lower() == "prover" and prover is not None:
            async def repair_turn(source: str, lean_output: str):
                return await prover.repair(
                    autoformalize_result.formal_statement, source, lean_output,
                    autoformalize_result.required_imports, informal,
                )

        try:
            loop = RefinementLoop(
                repair_model if sketcher is not None else None,
                verifier,
                getattr(self, "error_repair", None),
                rule_repairs=getattr(config, "refine_rule_repairs", 4),
                rounds=getattr(config, "refine_rounds", 6),
                candidates=getattr(config, "refine_candidates", 2),
                time_budget=getattr(config, "refine_time_budget", 600.0),
                repair_turn=repair_turn,
            )
            result = await loop.refine(
                autoformalize_result.formal_statement, candidates, informal, autoformalize_result.required_imports
            )
        except Exception as exc:  # the stage must never take the pipeline down
            self.logger.exception("Refinement loop failed")
            result = RefinementResult(success=False, error_message=f"Refinement error: {exc}")
        metrics["calls"] += 1
        metrics["candidates"] += int(result.candidates_in)
        for key in ("rule_repairs", "rule_verified", "model_rounds", "model_verified", "truncated", "lean_checks"):
            metrics[key] = int(metrics.get(key, 0)) + int(getattr(result, key, 0) or 0)
        metrics["verified"] += int(result.success)
        metrics["seconds"] += float(result.seconds or 0.0)
        return result

    async def _run_plain_loop(
        self,
        autoformalize_result: AutoformalizeResult,
        informal: str,
        model_name: Optional[str],
        component_metrics: Dict[str, Any],
    ) -> PlainLoopResult:
        """QEDAI_PIPELINE_MODE=loop: the sketch model alone, editing and recompiling."""

        metrics = component_metrics.setdefault("plain_loop", self._empty_component_metrics()["plain_loop"])
        config = getattr(self, "config", None)
        dpps_formalizer = getattr(self, "dpps_formalizer", None)
        model = getattr(self, "sketch_formalizer", None) or dpps_formalizer
        loop_model_name = model_name if model is dpps_formalizer else None
        max_tokens = int(getattr(config, "loop_max_tokens", 0) or 0) or int(
            getattr(config, "sketch_max_tokens", 8192) or 8192
        )

        async def complete(prompt: str) -> str:
            return await model.complete(
                prompt, system_prompt=LOOP_SYSTEM_PROMPT, model_name=loop_model_name, max_tokens=max_tokens
            )

        async def verifier(proof_id: int, proof_code: str):
            return await self.lean_verification_step._verify_single_proof(
                proof_id=proof_id, proof_code=proof_code, original_code=proof_code,
            )

        try:
            if model is None:
                raise RuntimeError("no model for the plain loop (QEDAI_SKETCH_MODEL_NAME or the DPPS role)")
            loop = PlainLoop(
                complete, verifier,
                rounds=getattr(config, "loop_rounds", 30),
                time_budget=getattr(config, "loop_time_budget", 3000.0),
            )
            result = await loop.run(
                autoformalize_result.formal_statement, informal, autoformalize_result.required_imports
            )
        except Exception as exc:  # the mode must still return a record
            self.logger.exception("Plain loop failed")
            result = PlainLoopResult(success=False, error_message=f"Plain loop error: {exc}")
        metrics["calls"] += 1
        for key in ("drafts", "truncated", "rounds", "lean_checks"):
            metrics[key] = int(metrics.get(key, 0)) + int(getattr(result, key, 0) or 0)
        metrics["verified"] += int(result.success)
        metrics["seconds"] += float(result.seconds or 0.0)
        return result

    def _name_index(self) -> Optional[NameIndex]:
        """The environment's name index (QEDAI_NAME_INDEX), loaded once; ``None`` when unset."""

        path = str(getattr(self.config, "name_index_path", "") or "")
        if not path:
            return None
        cache = getattr(self, "_name_index_cache", None)
        if cache is None or cache[0] != path:
            try:
                index: Optional[NameIndex] = NameIndex.load(path)
                self.logger.info("Name index %s: %d names", path, len(index))
            except (OSError, UnicodeDecodeError) as exc:
                self.logger.warning("Name index %s unavailable, no name hints: %s", path, exc)
                index = None
            cache = (path, index)
            self._name_index_cache = cache
        return cache[1]

    def _completion_generator(self, model_name: Optional[str]):
        """Text generator for partial completion.

        The whole-proof prover is preferred when configured: it was trained on
        "Complete the following Lean 4 code" and the scaffold is exactly that.
        Otherwise the DPPS model answers through the shared formalizer client.
        """
        step = getattr(self, "whole_proof_step", None)
        if step is not None:
            async def generate_with_prover(prompt: str) -> str:
                response = await step.llm.ainvoke(
                    [("user", prompt)], config={"callbacks": [step.usage_tracker]}
                )
                content = getattr(response, "content", response)
                if isinstance(content, list):  # provider content blocks
                    content = "".join(
                        block.get("text", "") if isinstance(block, dict) else str(block)
                        for block in content
                    )
                return str(content or "")
            return generate_with_prover

        async def generate_with_dpps_model(prompt: str) -> str:
            # A whole proof plus a short plan needs more than the client's
            # 4000-token default; a cut-off reply has no code block to graft.
            return await self.dpps_formalizer.complete(
                prompt,
                system_prompt=COMPLETION_SYSTEM_PROMPT,
                model_name=model_name,
                max_tokens=int(getattr(self.config, "completion_max_tokens", 8192) or 8192),
            )
        return generate_with_dpps_model

    async def _repair_rejected_subgoals(
        self,
        autoformalize_result: AutoformalizeResult,
        rejected: Dict[int, Any],
        planner_subgoals: Dict[int, Dict[str, Any]],
        model_name: Optional[str],
        component_metrics: Dict[str, Any],
    ) -> Dict[int, Dict[str, Any]]:
        """Plan-level repair for subgoals Lean rejected at their first check.

        The planner restates them with the Lean error in hand; the orchestrator
        swaps the new statement and hypotheses in, drops the stale PGTM package
        and lets the next iteration search them again.
        """
        metrics = component_metrics.setdefault("planner", self._empty_component_metrics()["planner"])
        failures = {
            int(subgoal_id): (str(pair[0]), str(pair[1]))
            for subgoal_id, pair in rejected.items()
            if int(subgoal_id) in planner_subgoals
        }
        if not failures:
            return {}
        started = time.time()
        metrics["calls"] += 1
        metrics["rejected_subgoals"] += len(failures)
        try:
            repaired = await self.proof_planner.repair_subgoals(
                autoformalize_result, failures, planner_subgoals, model_name=model_name
            )
        except Exception as exc:  # the planner is a proposal source; never fatal
            self.logger.warning("Subgoal repair failed: %s", exc)
            repaired = {}
        metrics["repaired_subgoals"] += len(repaired)
        metrics["seconds"] += time.time() - started
        for subgoal_id, fields in repaired.items():
            self.logger.info(
                "Planner restated subgoal %s after Lean rejected it: %s",
                subgoal_id, str(fields.get("formal_statement", ""))[:160],
            )
        return repaired

    async def _complete_partial_proof(
        self,
        autoformalize_result: AutoformalizeResult,
        candidate_cache: Dict[int, List[Any]],
        planner_subgoals: Dict[int, Dict[str, Any]],
        model_name: Optional[str],
        component_metrics: Dict[str, Any],
        lean_feedback_history: List[str],
    ) -> Optional[CompletionResult]:
        """STEP 4b: finish the root theorem around the verified subgoal islands.

        Convergence only runs when every subgoal is proved.  This step keeps the
        proved subgoals as ``have`` blocks, leaves the rest as ``sorry`` and asks
        the proof model to complete the code; Lean checks the whole theorem.
        """
        metrics = component_metrics.setdefault(
            "completion",
            self._empty_component_metrics()["completion"],
        )
        try:
            scaffold = build_partial_scaffold(
                autoformalize_result.formal_statement,
                candidate_cache,
                autoformalize_result.required_imports,
                planner_subgoals,
            )
        except ValueError as exc:
            self.logger.warning("Partial completion skipped: %s", exc)
            return None
        if not scaffold.proved_ids:
            return None
        self.logger.info(
            "STEP 4b: Partial completion with %d verified subgoals and %d holes",
            len(scaffold.proved_ids), len(scaffold.hole_ids),
        )

        async def completion_verifier(proof_id: int, proof_code: str):
            return await self.lean_verification_step._verify_single_proof(
                proof_id=proof_id,
                proof_code=proof_code,
                original_code=proof_code,
            )

        completer = PartialProofCompleter(
            self._completion_generator(model_name),
            completion_verifier,
            code_only=getattr(self, "whole_proof_step", None) is None,
            samples=int(getattr(self.config, "completion_samples", 4) or 4),
            revisions=int(getattr(self.config, "completion_revisions", 1) or 0),
            time_budget=float(getattr(self.config, "completion_time_budget", 600.0) or 600.0),
            verify_parallelism=max(1, int(getattr(self.config, "prover_verify_parallelism", 2) or 2)),
        )
        result = await completer.complete(
            scaffold,
            autoformalize_result.formal_statement,
            autoformalize_result.required_imports,
        )
        metrics["calls"] += 1
        metrics["islands"] += result.islands
        metrics["holes"] += result.holes
        metrics["samples_generated"] += result.samples_generated
        metrics["verification_calls"] += result.verification_calls
        metrics["rejected_candidates"] += result.rejected_candidates
        metrics["revision_rounds"] += result.revision_rounds
        metrics["verified"] += int(result.success)
        metrics["seconds"] += result.seconds
        for reason, count in result.rejection_reasons.items():
            key = f"refusal_{reason}"
            metrics[key] = int(metrics.get(key, 0)) + int(count)
        if not result.success:
            self.logger.warning("Partial completion did not verify: %s", result.error_message)
            lean_feedback_history.extend(result.failure_evidence[-4:])
        return result

    async def solve_problem(
        self,
        natural_language_problem: str,
        max_iterations: int = 3,
        enable_pareto_filtering: bool = True,
        model_name: Optional[str] = None,
        use_multi_agent: bool = True,
        formal_statement: Optional[str] = None,
    ) -> QEDAIResult:
        """
        Main entry point: solve a mathematical problem end-to-end.
        
        Args:
            natural_language_problem: The problem in natural language
            max_iterations: Maximum error-repair iterations
            enable_pareto_filtering: Whether to use Pareto filtering
            model_name: Optional custom model name to use
            use_multi_agent: Whether to use specialized Architect/Specifier agents
            formal_statement: Optional trusted Lean root. This bypasses only
                autoformalization and is intended for formal theorem benchmarks.
            
        Returns:
            QEDAIResult with complete solution
        """
        start_time = time.time()
        self._reset_llm_usage()
        max_iterations = max(1, int(max_iterations))
        components_used = []
        current_iteration = 0
        last_error = None
        last_lean_output = None   # raw compiler stdout from last failed verification
        lean_feedback_history = []
        component_metrics = self._empty_component_metrics()
        # Shared with progress_snapshot(): the steps fill both in place, so a caller
        # that cancels this call still sees what ran.
        self._live_progress = (components_used, component_metrics)

        try:
            # ========== STEP 1: AUTOFORMALIZATION ==========
            self.logger.info("="*60)
            self.logger.info("STEP 1: AUTOFORMALIZATION")
            self.logger.info("="*60)
            
            if formal_statement is not None:
                autoformalize_result = self._provided_formalization(
                    natural_language_problem,
                    formal_statement,
                )
                components_used.append("ProvidedFormalization")
                self.logger.info("[STEP 1] Using locked benchmark formal statement.")
            elif use_multi_agent:
                self.logger.info("[STEP 1] Running multi-agent formalization pipeline (Architect + Specifier)...")
                try:
                    # 1. Architect defines core data structures
                    architect_code = await self.agent_runner.run_architect(
                        natural_language_problem, 
                        model_name=model_name
                    )
                    
                    # 2. Specifier writes the theorem declaration
                    specifier_code = await self.agent_runner.run_specifier(
                        natural_language_problem,
                        structures_code=architect_code,
                        model_name=model_name
                    )
                    
                    import_lines = [l for l in specifier_code.split("\n") if l.strip().startswith("import ")]
                    required_imports = [imp.replace("import ", "").strip() for imp in import_lines]
                    
                    autoformalize_result = AutoformalizeResult(
                        natural_language_statement=natural_language_problem,
                        formal_statement=specifier_code,
                        lean_skeleton=specifier_code,
                        required_imports=required_imports,
                        confidence_score=0.95,
                        formalization_time=time.time() - start_time,
                        llm_model_used=model_name or self.config.model_name,
                        formalization_strategy="multi_agent",
                        success=True
                    )
                    components_used.append("MathAgentRunner")
                    self.logger.info("[STEP 1] Multi-agent formalization succeeded.")
                except Exception as agent_err:
                    self.logger.warning(
                        f"[STEP 1] Multi-agent formalization failed: {agent_err}. "
                        f"Falling back to monolithic autoformalization."
                    )
                    autoformalize_result = await self.autoformalize_step.formalize(
                        natural_language_problem,
                        model_name=model_name
                    )
                    components_used.append("AutoformalizeStep")
            else:
                autoformalize_result = await self.autoformalize_step.formalize(
                    natural_language_problem,
                    model_name=model_name
                )
                components_used.append("AutoformalizeStep")
            
            if not autoformalize_result.success:
                raise ValueError(f"Autoformalization failed: {autoformalize_result.error_message}")
            
            proof_logger.log_formalization(
                autoformalize_result.formal_statement,
                autoformalize_result.confidence_score
            )
            
            # ========== STEP 1b: WHOLE-PROOF PROVER (optional) ==========
            # A specialised prover attempts the root theorem in one piece.
            # Its candidates pass the same Lean verification as every other
            # proof; when none verifies, the search pipeline runs as usual.
            # ========== PLAIN LOOP (QEDAI_PIPELINE_MODE=loop) ==========
            # The baseline QEDAI is measured against: one model editing and
            # recompiling with Lean's messages and notes, nothing else.
            if getattr(self, "pipeline_mode", "full") == "loop":
                self.logger.info("="*60)
                self.logger.info("PLAIN LOOP: one model, edit and recompile")
                self.logger.info("="*60)
                loop_result = await self._run_plain_loop(
                    autoformalize_result, natural_language_problem, model_name, component_metrics
                )
                components_used.append("PlainLoop")
                return QEDAIResult(
                    lean_proof=loop_result.proof_source,
                    formalized_code=autoformalize_result.formal_statement,
                    explanation=(
                        "## Solution Explanation\n\n"
                        f"**Problem**: {natural_language_problem}\n\n"
                        "The model wrote a proof and repaired it with Lean's messages, round after round, "
                        "until Lean verified it."
                        if loop_result.success else "Plain loop: the model found no proof Lean verified."
                    ),
                    subgoals=[],
                    proof_steps=[],
                    strategy={
                        "planning_strategy": "plain_loop",
                        "iterations": loop_result.rounds,
                        "loop_drafts": loop_result.drafts,
                        "loop_rounds": loop_result.rounds,
                    },
                    confidence=autoformalize_result.confidence_score if loop_result.success else 0.0,
                    verification_time=0.0,
                    total_time=time.time() - start_time,
                    components_used=components_used,
                    success=loop_result.success,
                    iterations=loop_result.rounds,
                    error_message=None if loop_result.success else (loop_result.error_message or "Plain loop: no verified proof"),
                    lean_output=(
                        None if loop_result.success
                        else "\n\n".join([f"[Loop] {note}" for note in loop_result.notes[-8:]] + loop_result.failure_evidence[-4:]) or None
                    ),
                    component_metrics=component_metrics,
                    **self._usage_result_fields(),
                )

            whole_proof = None
            if getattr(self, "whole_proof_steps", None) or self.whole_proof_step is not None:
                self.logger.info("="*60)
                self.logger.info("STEP 1b: WHOLE-PROOF PROVER")
                self.logger.info("="*60)

                async def whole_proof_verifier(proof_id: int, proof_code: str):
                    return await self.lean_verification_step._verify_single_proof(
                        proof_id=proof_id,
                        proof_code=proof_code,
                        original_code=proof_code,
                    )

                whole_proof, winning_step = await self._run_whole_proof_portfolio(
                    autoformalize_result,
                    natural_language_problem,
                    whole_proof_verifier,
                    component_metrics,
                )
                components_used.append("WholeProofStep")

                if whole_proof is not None and whole_proof.success and winning_step is not None:
                    self.logger.info(
                        "SUCCESS: whole-proof prover %s output verified by Lean",
                        winning_step.model_name,
                    )
                    return QEDAIResult(
                        lean_proof=whole_proof.proof_source,
                        formalized_code=autoformalize_result.formal_statement,
                        explanation=(
                            "## Solution Explanation\n\n"
                            f"**Problem**: {natural_language_problem}\n\n"
                            f"The whole-proof prover ({winning_step.model_name}) "
                            "produced a complete proof that Lean 4 verified, so the "
                            "subgoal search was not needed."
                        ),
                        subgoals=[],
                        proof_steps=[],
                        strategy={
                            "planning_strategy": "whole_proof",
                            "iterations": 0,
                            "whole_proof_model": winning_step.model_name,
                            "whole_proof_samples": whole_proof.samples_generated,
                            "whole_proof_revision_rounds": whole_proof.revision_rounds,
                        },
                        confidence=autoformalize_result.confidence_score,
                        verification_time=whole_proof.verification_time,
                        total_time=time.time() - start_time,
                        components_used=components_used,
                        success=True,
                        iterations=0,
                        component_metrics=component_metrics,
                        **self._usage_result_fields(),
                    )
                prover_error = getattr(whole_proof, "error_message", None) or "no prover finished"
                if getattr(self, "pipeline_mode", "full") == "prover-only":
                    self.logger.info(
                        "Prover-only mode: no verified whole proof (%s); stopping before planning",
                        prover_error,
                    )
                    return QEDAIResult(
                        lean_proof="",
                        formalized_code=autoformalize_result.formal_statement,
                        explanation="Prover-only mode: the whole-proof prover found no verified proof.",
                        subgoals=[],
                        proof_steps=[],
                        strategy={
                            "planning_strategy": "prover_only",
                            "iterations": 0,
                            "whole_proof_samples": getattr(whole_proof, "samples_generated", 0),
                            "whole_proof_revision_rounds": getattr(whole_proof, "revision_rounds", 0),
                        },
                        confidence=0.0,
                        verification_time=float(getattr(whole_proof, "verification_time", 0.0) or 0.0),
                        total_time=time.time() - start_time,
                        components_used=components_used,
                        success=False,
                        iterations=0,
                        error_message=f"Prover-only mode: {prover_error}",
                        # Each failed sample's Lean errors (or refusal reason), so the
                        # record's lean_output_tail shows why the model alone failed.
                        lean_output="\n\n".join(getattr(whole_proof, "failure_evidence", None) or []) or None,
                        component_metrics=component_metrics,
                        **self._usage_result_fields(),
                    )
                self.logger.warning(
                    "Whole-proof prover did not verify a proof (%s); "
                    "continuing with the search pipeline",
                    prover_error,
                )

            # ========== STEP 1c: SKETCH-AND-PROVE (QEDAI_FALLBACK) ==========
            # Lean checks a proof sketch first; the prover then fills its gaps.
            fallback_strategy = getattr(self, "fallback_strategy", "classic")
            if fallback_strategy != "classic":
                self.logger.info("="*60)
                self.logger.info("STEP 1c: SKETCH-AND-PROVE")
                self.logger.info("="*60)
                sketch_result = await self._run_sketch_prove(
                    autoformalize_result, natural_language_problem, model_name, component_metrics
                )
                components_used.append("SketchProveStep")
                if sketch_result.convergence:
                    components_used.append("ConvergenceMatcher")   # stage 6 ran on the gap proofs
                if sketch_result.pareto:
                    components_used.append("ParetoFilter")         # stage 7 ordered the assemblies
                if sketch_result.success:
                    self.logger.info("SUCCESS: sketch-and-prove output verified by Lean")
                    return QEDAIResult(
                        lean_proof=sketch_result.proof_source,
                        formalized_code=autoformalize_result.formal_statement,
                        explanation=(
                            "## Solution Explanation\n\n"
                            f"**Problem**: {natural_language_problem}\n\n"
                            "A proof sketch was checked by Lean, its gaps were proved one by one "
                            "by the whole-proof prover, and Lean verified the assembled proof."
                        ),
                        subgoals=list(sketch_result.subgoals),
                        proof_steps=[],
                        strategy={
                            "planning_strategy": "sketch_prove",
                            "iterations": 0,
                            "sketch_holes": sketch_result.holes,
                            "sketch_recursive_sketches": sketch_result.recursive_sketches,
                            "sketch_informal_proofs": sketch_result.informal_proofs,
                            "sketch_gap_proofs": sketch_result.gap_proofs,
                            "sketch_assembly_rank": sketch_result.assembly_rank,
                        },
                        confidence=autoformalize_result.confidence_score,
                        verification_time=0.0,
                        total_time=time.time() - start_time,
                        components_used=components_used,
                        success=True,
                        iterations=0,
                        component_metrics=component_metrics,
                        **self._usage_result_fields(),
                    )
                # ========== STEP 9: REFINEMENT LOOP (V2) ==========
                # The closest misses of the prover and the sketch stage are repaired
                # by rule, then by the reasoning model with notes; if that fails the
                # notes go back to the sketch stage once.
                refinement = None
                settings = getattr(self, "config", None)
                if getattr(settings, "refine_enabled", False):
                    self.logger.info("="*60)
                    self.logger.info("STEP 9: REFINEMENT LOOP")
                    self.logger.info("="*60)
                    candidates = list(getattr(whole_proof, "failed_candidates", None) or []) + list(
                        sketch_result.partial_candidates
                    )
                    refinement = await self._run_refinement(
                        autoformalize_result, natural_language_problem, model_name, component_metrics, candidates
                    )
                    components_used.append("RefinementLoop")
                    if refinement.success:
                        self.logger.info("SUCCESS: the refinement loop repaired a proof Lean verified")
                        return QEDAIResult(
                            lean_proof=refinement.proof_source,
                            formalized_code=autoformalize_result.formal_statement,
                            explanation=(
                                "## Solution Explanation\n\n"
                                f"**Problem**: {natural_language_problem}\n\n"
                                "A candidate proof that Lean had rejected was repaired "
                                f"({'by rule' if refinement.rule_verified else 'by the model, guided by notes on earlier failures'}) "
                                "and Lean verified the result."
                            ),
                            subgoals=list(sketch_result.subgoals),
                            proof_steps=[],
                            strategy={
                                "planning_strategy": "refinement",
                                "iterations": refinement.model_rounds,
                                "rule_repairs": refinement.rule_repairs,
                                "model_rounds": refinement.model_rounds,
                            },
                            confidence=autoformalize_result.confidence_score,
                            verification_time=0.0,
                            total_time=time.time() - start_time,
                            components_used=components_used,
                            success=True,
                            iterations=refinement.model_rounds,
                            component_metrics=component_metrics,
                            **self._usage_result_fields(),
                        )
                    if getattr(settings, "refine_replan", False) and refinement.notes:
                        self.logger.info("STEP 9, level 3: sketching again with the failure notes")
                        component_metrics.setdefault("refinement", self._empty_component_metrics()["refinement"])
                        component_metrics["refinement"]["replans"] += 1
                        replan = await self._run_sketch_prove(
                            autoformalize_result,
                            natural_language_problem + notes_for_replan(refinement.notes),
                            model_name,
                            component_metrics,
                            time_budget=getattr(settings, "replan_time_budget", 600.0),
                        )
                        sketch_result.subgoals.extend(replan.subgoals)
                        sketch_result.failure_evidence.extend(replan.failure_evidence[-6:])
                        if replan.success:
                            component_metrics["refinement"]["replan_verified"] += 1
                            self.logger.info("SUCCESS: the replanned sketch was verified by Lean")
                            return QEDAIResult(
                                lean_proof=replan.proof_source,
                                formalized_code=autoformalize_result.formal_statement,
                                explanation=(
                                    "## Solution Explanation\n\n"
                                    f"**Problem**: {natural_language_problem}\n\n"
                                    "After the first sketches and repairs failed, a new sketch written with "
                                    "notes on those failures was checked by Lean, its gaps proved, and the "
                                    "assembled proof verified."
                                ),
                                subgoals=list(sketch_result.subgoals),
                                proof_steps=[],
                                strategy={
                                    "planning_strategy": "sketch_prove_replan",
                                    "iterations": 1,
                                    "sketch_holes": replan.holes,
                                    "refinement_notes": len(refinement.notes),
                                },
                                confidence=autoformalize_result.confidence_score,
                                verification_time=0.0,
                                total_time=time.time() - start_time,
                                components_used=components_used,
                                success=True,
                                iterations=1,
                                component_metrics=component_metrics,
                                **self._usage_result_fields(),
                            )
                    sketch_result.failure_evidence.extend(
                        [f"[Refine] {note}" for note in refinement.notes[-4:]] + refinement.failure_evidence[-2:]
                    )
                if fallback_strategy == "sketch":
                    return QEDAIResult(
                        lean_proof="",
                        formalized_code=autoformalize_result.formal_statement,
                        explanation="Sketch-and-prove found no verified proof.",
                        subgoals=list(sketch_result.subgoals),
                        proof_steps=[],
                        strategy={"planning_strategy": "sketch_prove", "iterations": 0},
                        confidence=0.0,
                        verification_time=0.0,
                        total_time=time.time() - start_time,
                        components_used=components_used,
                        success=False,
                        iterations=0,
                        error_message=sketch_result.error_message or "Sketch-and-prove: no verified proof",
                        lean_output="\n\n".join(sketch_result.failure_evidence[-12:]) or None,
                        component_metrics=component_metrics,
                        **self._usage_result_fields(),
                    )
                self.logger.warning(
                    "Sketch-and-prove did not verify a proof (%s); continuing with the classic search",
                    sketch_result.error_message,
                )

            # ========== STEP 2: PROOF PLANNING ==========
            self.logger.info("="*60)
            self.logger.info("STEP 2: PROOF PLANNING")
            self.logger.info("="*60)
            
            planning_result = await self.planning_step.plan_proof(autoformalize_result, model_name=model_name)
            components_used.append("ProofPlanningStep")
            
            subgoals = planning_result.subgoal_dicts
            if not planning_result.success or not subgoals:
                raise ValueError(
                    f"Proof planning failed: {planning_result.error_message or 'no subgoals generated'}"
                )
            self.logger.info(f"Decomposed into {len(subgoals)} subgoals")
            
            proof_logger.log_decomposition(
                [sg["statement"] for sg in subgoals],
                planning_result.strategy.value
            )
            
            # Cache verifier-accepted subgoal proofs and PGTM retrieval evidence.
            # SERA invalidates only the affected dependency subgraph.
            self.error_repair.begin_problem()
            candidate_cache: Dict[int, List[Any]] = {}
            pgtm_candidate_cache: Dict[int, Any] = {}
            retry_subgoal_ids: Optional[set[int]] = None
            refresh_pgtm_ids: set[int] = set()
            blacklisted_tactics: set[str] = set()
            previous_search_signature: Optional[tuple] = None
            stagnant_search_rounds = 0
            completed_islands: frozenset = frozenset()

            # ========== MAIN ERROR-REPAIR LOOP ==========
            for iteration in range(max_iterations):
                current_iteration = iteration
                self.logger.info("="*60)
                self.logger.info(f"PROOF SEARCH ITERATION {iteration + 1}/{max_iterations}")
                self.logger.info("="*60)

                planner_subgoals = {
                    int(item.get("id", item.get("subgoal_id", index))): item
                    for index, item in enumerate(subgoals)
                }
                # Convergence stitches each subgoal as
                #   have qedai_sg_k : <proposition> := by <tactics>
                # inside the root proof, so DPPS must search it under the root
                # theorem's binders plus the subgoals it depends on.
                context_binders = _modernize(
                    _root_binders(str(getattr(autoformalize_result, "lean_skeleton", "") or ""))
                )
                prelude = _root_prelude(str(autoformalize_result.formal_statement or ""))
                for subgoal_id, item in planner_subgoals.items():
                    item["prelude"] = prelude
                    # Old big-operator syntax from the model (`∑ k in s`) fails
                    # every Lean check downstream; fix it once, at the source.
                    for key in ("formal_statement", "statement"):
                        if item.get(key):
                            item[key] = _modernize(str(item[key]))
                    if item.get("hypotheses"):
                        item["hypotheses"] = [_modernize(str(h)) for h in item["hypotheses"]]
                    item["context_binders"] = context_binders
                    needed: set = set()
                    frontier = [int(d) for d in (item.get("dependencies") or []) if int(d) in planner_subgoals]
                    while frontier:
                        dependency = frontier.pop()
                        if dependency in needed or dependency == subgoal_id:
                            continue
                        needed.add(dependency)
                        frontier.extend(
                            int(d) for d in (planner_subgoals[dependency].get("dependencies") or [])
                            if int(d) in planner_subgoals
                        )
                    item["dependency_hypotheses"] = [
                        f"qedai_sg_{dependency} : {_subgoal_proposition(str(planner_subgoals[dependency].get('formal_statement') or planner_subgoals[dependency].get('statement') or ''))}"
                        for dependency in sorted(needed)
                        if _subgoal_proposition(str(planner_subgoals[dependency].get('formal_statement') or planner_subgoals[dependency].get('statement') or ''))
                    ]
                all_subgoal_ids = set(planner_subgoals)
                active_ids = set(retry_subgoal_ids or all_subgoal_ids) & all_subgoal_ids
                if not active_ids:
                    active_ids = set(all_subgoal_ids)
                if iteration == 0:
                    refresh_pgtm_ids = set(active_ids)
                refresh_pgtm_ids |= {
                    subgoal_id for subgoal_id in active_ids
                    if subgoal_id not in pgtm_candidate_cache
                }

                # ========== STEP 3: PGTM SCHEDULING ==========
                pgtm_result: Optional[PGTMResult] = None
                ids_to_refresh = active_ids & refresh_pgtm_ids
                if ids_to_refresh:
                    self.logger.info(
                        "STEP 3: PGTM - refreshing subgoals %s", sorted(ids_to_refresh)
                    )
                    pgtm_result = await self.pgtm.schedule_and_retrieve(
                        [
                            {
                                **planner_subgoals[item],
                                "required_imports": autoformalize_result.required_imports,
                            }
                            for item in sorted(ids_to_refresh)
                        ],
                        total_compute_budget=max(
                            60.0,
                            float(getattr(self.config, "dpps_compute_budget", 600.0))
                            * len(ids_to_refresh) / max(1, len(all_subgoal_ids)),
                        ),
                        top_k=5,
                    )
                    pgtm_metrics = component_metrics["pgtm"]
                    pgtm_metrics["calls"] += 1
                    pgtm_metrics["subgoals"] += len(pgtm_result.subgoal_candidates)
                    pgtm_metrics["retrieval_seconds"] += float(pgtm_result.retrieval_time or 0.0)
                    pgtm_metrics["lemmas_retrieved"] += int(pgtm_result.total_lemmas_retrieved or 0)
                    pgtm_metrics["tactics_retrieved"] += int(pgtm_result.total_tactics_retrieved or 0)
                    pgtm_metrics["avg_relevance"] = max(
                        float(pgtm_metrics["avg_relevance"]),
                        float(pgtm_result.avg_relevance_score or 0.0),
                    )
                    pgtm_metrics["selected_arms"] += sum(
                        len(package.selected_arm_keys)
                        for package in pgtm_result.subgoal_candidates
                    )
                    pgtm_metrics["gap_flags"] += sum(
                        1 for package in pgtm_result.subgoal_candidates if package.gap_flag
                    )
                    components_used.append("PGTM")
                    if not pgtm_result.success:
                        self.logger.warning("PGTM failed: %s", pgtm_result.error_message)
                    for package in pgtm_result.subgoal_candidates:
                        pgtm_candidate_cache[int(package.subgoal_id)] = package
                    refresh_pgtm_ids -= ids_to_refresh
                else:
                    self.logger.info(
                        "STEP 3: PGTM - reusing cached retrieval for subgoals %s",
                        sorted(active_ids),
                    )

                missing_pgtm = active_ids - set(pgtm_candidate_cache)
                if missing_pgtm:
                    last_error = f"PGTM produced no package for subgoals {sorted(missing_pgtm)}"
                    refresh_pgtm_ids |= missing_pgtm
                    retry_subgoal_ids = set(missing_pgtm)
                    self.logger.warning(last_error)
                    continue

                feedback_pgtm_result = PGTMResult(
                    subgoal_candidates=[
                        pgtm_candidate_cache[subgoal_id]
                        for subgoal_id in sorted(active_ids)
                    ],
                    budget_distribution={
                        subgoal_id: float(
                            pgtm_candidate_cache[subgoal_id].compute_budget
                        )
                        for subgoal_id in active_ids
                    },
                    total_budget=sum(
                        float(pgtm_candidate_cache[subgoal_id].compute_budget)
                        for subgoal_id in active_ids
                    ),
                    success=True,
                )

                # ========== STEP 4: DPPS - PROOF SEARCH ==========
                self.logger.info(
                    "STEP 4: DPPS - searching affected subgoals %s", sorted(active_ids)
                )
                # DPPS has two explicit inputs, matching the white paper:
                #   1. structural subgoals directly from Proof Planner;
                #   2. retrieval/scheduling evidence from PGTM.
                # The merge validates identity and keeps Planner authoritative
                # after SERA replanning, even when PGTM packages are cached.
                subgoals_with_candidates = [
                    SubgoalPackage.from_planner_and_pgtm(
                        planner_subgoals[subgoal_id],
                        pgtm_candidate_cache[subgoal_id],
                        fallback_imports=autoformalize_result.required_imports,
                    )
                    for subgoal_id in sorted(active_ids)
                ]
                
                dpps_result = await self.dpps.search_proofs(
                    subgoals_with_candidates,
                    lean_feedback_history=lean_feedback_history,
                    model_name=model_name
                )
                dpps_metrics = component_metrics["dpps"]
                dpps_metrics["calls"] += 1
                dpps_metrics["subgoals"] += int(dpps_result.total_subgoals_processed or 0)
                dpps_metrics["proofs_generated"] += int(dpps_result.total_proofs_generated or 0)
                dpps_metrics["verified_subgoals"] += int(
                    dpps_result.subgoals_with_successful_generation or 0
                )
                dpps_metrics["verification_calls"] += int(
                    dpps_result.total_verification_calls or 0
                )
                dpps_metrics["search_seconds"] += float(dpps_result.search_time or 0.0)
                dpps_metrics["graph_nodes"] += sum(
                    int(item.get("nodes", 0) or 0)
                    for item in dpps_result.graph_statistics.values()
                )
                dpps_metrics["graph_edges"] += sum(
                    int(item.get("edges", 0) or 0)
                    for item in dpps_result.graph_statistics.values()
                )
                dpps_metrics["budget_exhausted_subgoals"] += len(
                    dpps_result.budget_exhausted_subgoals
                )
                dpps_metrics["failure_count"] += sum(
                    len(items) for items in dpps_result.structured_failures.values()
                )
                outcome_counts = dpps_metrics.setdefault("action_outcomes", {})
                for key, count in (getattr(dpps_result, "action_outcomes", {}) or {}).items():
                    outcome_counts[key] = int(outcome_counts.get(key, 0)) + int(count)
                preflight_samples = dpps_metrics.setdefault("preflight_samples", {})
                for message, header in (
                    getattr(dpps_result, "preflight_rejections", {}) or {}
                ).values():
                    sample = f"{message[:90]} | {header[:120]}"
                    if sample in preflight_samples or len(preflight_samples) < 40:
                        preflight_samples[sample] = int(preflight_samples.get(sample, 0)) + 1
                components_used.append("DPPS")
                
                if not dpps_result.success:
                    self.logger.warning("DPPS partial failure: %s", dpps_result.error_message)

                candidate_cache = merge_subgoal_candidate_cache(
                    candidate_cache,
                    dpps_result.subgoal_proofs,
                    refreshed_subgoal_ids=active_ids,
                    max_candidates_per_subgoal=8,
                    blacklist_tactics=blacklisted_tactics,
                )

                dpps_feedback: List[str] = []
                retrieval_failure_ids: set[int] = set()
                for subgoal_id, failures in dpps_result.structured_failures.items():
                    for failure in failures:
                        category = str(getattr(failure, "category", "unknown_error"))
                        key = f"failures_{category}"
                        dpps_metrics[key] = int(dpps_metrics.get(key, 0)) + 1
                        first_line = str(getattr(failure, "message", "") or "").strip().splitlines()
                        if first_line:
                            # Keep the message text only (no file position), bounded
                            # in length and in the number of distinct samples.
                            sample = first_line[0].split("error:")[-1].strip()[:100]
                            samples = dpps_metrics.setdefault("error_samples", {})
                            if sample in samples or len(samples) < 40:
                                samples[sample] = int(samples.get(sample, 0)) + 1
                    for failure in failures[-4:]:
                        category = str(getattr(failure, "category", "unknown_error"))
                        message = str(
                            getattr(failure, "raw_output", "")
                            or getattr(failure, "message", "")
                            or failure
                        )
                        dpps_feedback.append(
                            f"[DPPS:{subgoal_id}:{category}] {message[:1000]}"
                        )
                        if category in {
                            "unknown_identifier",
                            "import_error",
                            "missing_instance",
                            "premise_gap",
                        }:
                            retrieval_failure_ids.add(int(subgoal_id))
                lean_feedback_history.extend(dpps_feedback[-12:])

                # ========== STEP 4a: PLAN-LEVEL REPAIR ==========
                # Subgoals that Lean rejected before any tactic ran are not
                # search failures but planning failures; restate them once per
                # iteration and search the new statement next round.
                rejected = dict(getattr(dpps_result, "preflight_rejections", {}) or {})
                if rejected and iteration < max_iterations - 1:
                    repaired = await self._repair_rejected_subgoals(
                        autoformalize_result, rejected, planner_subgoals, model_name, component_metrics
                    )
                    for subgoal_id, fields in repaired.items():
                        item = planner_subgoals[subgoal_id]
                        item["formal_statement"] = fields["formal_statement"]
                        item["statement"] = fields["formal_statement"]
                        item["hypotheses"] = list(fields.get("hypotheses") or [])
                        if fields.get("natural_language"):
                            item["natural_language"] = fields["natural_language"]
                        candidate_cache.pop(subgoal_id, None)
                        pgtm_candidate_cache.pop(subgoal_id, None)
                        refresh_pgtm_ids.add(subgoal_id)

                missing_candidates = all_subgoal_ids - set(candidate_cache)
                if missing_candidates:
                    # ========== STEP 4b: PARTIAL-CLOSURE COMPLETION ==========
                    # Convergence needs every subgoal proved.  Instead of leaving
                    # the verified subgoals idle until then, hand the root theorem
                    # with those `have` islands to the proof model once per new
                    # set of islands.
                    islands = frozenset(candidate_cache)
                    if islands and islands != completed_islands:
                        completed_islands = islands
                        completion = await self._complete_partial_proof(
                            autoformalize_result,
                            candidate_cache,
                            planner_subgoals,
                            model_name,
                            component_metrics,
                            lean_feedback_history,
                        )
                        if completion is not None:
                            components_used.append("PartialProofCompletion")
                        if completion is not None and completion.success:
                            self.logger.info("="*60)
                            self.logger.info(
                                "SUCCESS: partial completion verified by Lean "
                                "(%d verified subgoals, %d holes filled by the model)",
                                completion.islands, completion.holes,
                            )
                            self.logger.info("="*60)
                            self.pgtm.record_verifier_feedback(
                                feedback_pgtm_result,
                                success=True,
                                verifier_progress=1.0,
                                repairability=0.2,
                            )
                            return QEDAIResult(
                                lean_proof=completion.proof_source,
                                formalized_code=autoformalize_result.formal_statement,
                                explanation=self._generate_explanation(
                                    natural_language_problem,
                                    planning_result,
                                    True,
                                ),
                                subgoals=subgoals,
                                proof_steps=[sg["statement"] for sg in subgoals],
                                strategy={
                                    "planning_strategy": "partial_completion",
                                    "confidence": planning_result.confidence,
                                    "complexity": planning_result.estimated_complexity,
                                    "iterations": current_iteration + 1,
                                    "completion_islands": completion.islands,
                                    "completion_holes": completion.holes,
                                    "completion_samples": completion.samples_generated,
                                    "completion_revision_rounds": completion.revision_rounds,
                                },
                                confidence=(
                                    autoformalize_result.confidence_score
                                    * planning_result.confidence
                                ),
                                verification_time=completion.verification_time,
                                total_time=time.time() - start_time,
                                components_used=components_used,
                                success=True,
                                iterations=current_iteration + 1,
                                component_metrics=component_metrics,
                                **self._usage_result_fields(),
                            )
                    retry_ids = dependency_descendants(planner_subgoals, missing_candidates)
                    retry_subgoal_ids = set(retry_ids or missing_candidates)
                    if retrieval_failure_ids:
                        refresh_pgtm_ids |= retrieval_failure_ids
                        for subgoal_id in retrieval_failure_ids:
                            pgtm_candidate_cache.pop(subgoal_id, None)
                    last_error = (
                        f"DPPS has no verified candidate for subgoals "
                        f"{sorted(missing_candidates)}"
                    )
                    self.logger.warning(last_error)
                    continue
                
                # ========== STEP 5: CONVERGENCE MATCHING ==========
                self.logger.info("STEP 5: Convergence Matching")
                convergence_result = await self.convergence_matcher.match_and_stitch(
                    autoformalize_result.formal_statement,
                    candidate_cache,
                    autoformalize_result.required_imports,
                    subgoal_specs=planner_subgoals,
                )
                convergence_metrics = component_metrics["convergence"]
                convergence_metrics["calls"] += 1
                convergence_metrics["chains_generated"] += int(
                    convergence_result.total_chains_generated or 0
                )
                convergence_metrics["combinations_explored"] += int(
                    convergence_result.total_combinations_explored or 0
                )
                convergence_metrics["prefix_verification_calls"] += int(
                    convergence_result.prefix_verification_calls or 0
                )
                convergence_metrics["full_verification_calls"] += int(
                    convergence_result.full_verification_calls or 0
                )
                convergence_metrics["pruned_prefixes"] += int(
                    convergence_result.pruned_prefixes or 0
                )
                convergence_metrics["matching_seconds"] += float(
                    convergence_result.matching_time or 0.0
                )
                components_used.append("ConvergenceMatcher")
                
                proof_chains = convergence_result.proof_chains
                self.logger.info(f"Generated {len(proof_chains)} proof chains")
                
                if not proof_chains:
                    convergence_failures = convergence_result.structured_failures[-8:]
                    if convergence_failures:
                        lean_feedback_history.extend(convergence_failures)
                        last_error = "; ".join(convergence_failures)
                    else:
                        last_error = convergence_result.error_message
                    self.logger.warning(
                        "No proof chains generated: %s",
                        last_error or "no verifier-accepted convergence state",
                    )
                    search_signature = tuple(
                        (
                            subgoal_id,
                            tuple(
                                str(getattr(candidate, "lean_state_hash", ""))
                                or str(getattr(candidate, "proof_script", ""))
                                for candidate in candidates
                            ),
                        )
                        for subgoal_id, candidates in sorted(candidate_cache.items())
                    )
                    if search_signature == previous_search_signature:
                        stagnant_search_rounds += 1
                    else:
                        stagnant_search_rounds = 0
                        previous_search_signature = search_signature
                    if stagnant_search_rounds >= 2:
                        last_error = (
                            "STOP_NO_PROGRESS: convergence received the same verified "
                            "candidate states for three rounds"
                        )
                        self.logger.error(last_error)
                        break
                    retry_subgoal_ids = set(active_ids)
                    continue
                
                # ========== STEP 6: PARETO FRONTIER FILTERING ==========
                self.logger.info("STEP 6: Pareto Frontier Filtering")
                pareto_result: Optional[ParetoResult] = None
                if enable_pareto_filtering:
                    pareto_result = self.pareto_filter.filter_proofs(
                        proof_chains,
                        candidate_cache
                    )
                    pareto_metrics = component_metrics["pareto"]
                    pareto_metrics["calls"] += 1
                    pareto_metrics["candidates_evaluated"] += int(
                        pareto_result.total_candidates_evaluated or 0
                    )
                    pareto_metrics["frontier_size"] += len(
                        pareto_result.pareto_optimal_proofs
                    )
                    pareto_metrics["filtered_count"] += int(
                        pareto_result.filtered_count or 0
                    )
                    pareto_metrics["dominated_count"] += int(
                        pareto_result.dominated_count or 0
                    )
                    pareto_metrics["hard_rejected_count"] += int(
                        pareto_result.hard_rejected_count or 0
                    )
                    pareto_metrics["deduplicated_count"] += int(
                        pareto_result.deduplicated_count or 0
                    )
                    pareto_metrics["filtering_seconds"] += float(
                        pareto_result.filtering_time or 0.0
                    )
                    pareto_metrics["selected_verified"] += len(
                        pareto_result.pareto_optimal_proofs
                    )
                    components_used.append("ParetoFilter")
                    
                    selected_proofs = pareto_result.pareto_optimal_proofs
                    self.logger.info(f"Pareto frontier: {len(selected_proofs)} optimal proofs")
                    self.logger.debug(
                        "Adaptive Pareto verification shares: %s",
                        pareto_result.budget_allocations,
                    )
                else:
                    # Use all proofs if Pareto filtering disabled
                    selected_proofs = [(chain.chain_id, chain) for chain in proof_chains]
                
                if not selected_proofs:
                    last_error = (
                        pareto_result.error_message
                        if enable_pareto_filtering
                        else "No proofs available for final verification"
                    )
                    self.logger.warning(
                        "No proofs passed Pareto filtering: %s",
                        last_error or "all chains were hard-rejected or dominated",
                    )
                    continue
                
                # ========== STEPS 7-8: ROBUST SERA-VGP ==========
                # The controller verifies the Pareto portfolio before repair,
                # clean-rechecks every success, and re-Pareto-filters repaired
                # proofs before any result crosses the trust boundary.
                self.logger.info("STEPS 7-8: Lean verification + ROBUST-SERA-VGP")

                async def sera_verifier(proof_id: int, proof_code: str):
                    return await self.lean_verification_step._verify_single_proof(
                        proof_id=proof_id,
                        proof_code=proof_code,
                        original_code=proof_code,
                    )

                async def sera_llm_repair(
                    proof_code: str,
                    analysis: ErrorAnalysis,
                    candidates: Dict[int, List[Any]],
                ) -> List[str]:
                    return await self._targeted_sera_repair(
                        proof_code,
                        analysis,
                        candidates,
                        model_name,
                    )

                error_repair_result = await self.error_repair.verify_repair_portfolio(
                    proof_chains=proof_chains,
                    selected_proofs=selected_proofs,
                    subgoal_candidates=candidate_cache,
                    verifier=sera_verifier,
                    pareto_filter=self.pareto_filter if enable_pareto_filtering else None,
                    subgoal_specs=planner_subgoals,
                    llm_repair_callback=sera_llm_repair,
                )
                sera_metrics = component_metrics["sera"]
                sera_metrics["calls"] += 1
                sera_metrics["verification_calls"] += int(
                    error_repair_result.verification_calls or 0
                )
                sera_metrics["repair_attempts"] += len(
                    error_repair_result.repair_actions
                )
                sera_metrics["successful_repairs"] += int(
                    error_repair_result.successful_repairs_count or 0
                )
                sera_metrics["repair_seconds"] += float(
                    error_repair_result.repair_time or 0.0
                )
                sera_metrics["recovered"] += int(bool(error_repair_result.success))
                if not error_repair_result.success:
                    sera_metrics["failure_count"] += 1
                components_used.extend(("LeanVerificationStep", "RobustSERA-VGP"))

                if error_repair_result.success and error_repair_result.verified_proof:
                    self.logger.info("="*60)
                    self.logger.info(
                        "SUCCESS: proof passed verification and clean reconstruction"
                    )
                    self.logger.info("="*60)

                    self.pgtm.record_verifier_feedback(
                        feedback_pgtm_result,
                        success=True,
                        verifier_progress=1.0,
                        repairability=0.2,
                    )

                    verification_time = sum(
                        attempt.verification_time
                        for attempt in error_repair_result.verification_attempts
                    )
                    total_time = time.time() - start_time

                    return QEDAIResult(
                        lean_proof=error_repair_result.verified_proof,
                        formalized_code=autoformalize_result.formal_statement,
                        explanation=self._generate_explanation(
                            natural_language_problem,
                            planning_result,
                            True,
                        ),
                        subgoals=subgoals,
                        proof_steps=[sg["statement"] for sg in subgoals],
                        strategy={
                            "planning_strategy": planning_result.strategy.value,
                            "confidence": planning_result.confidence,
                            "complexity": planning_result.estimated_complexity,
                            "iterations": current_iteration + 1,
                            "sera_stop_reason": error_repair_result.stop_reason.value,
                            "sera_verification_calls": error_repair_result.verification_calls,
                            "sera_verified_chain_id": error_repair_result.verified_chain_id,
                            "sera_repaired": bool(
                                error_repair_result.successful_repairs_count
                            ),
                            "sera_repair_actions": len(
                                error_repair_result.repair_actions
                            ),
                        },
                        confidence=(
                            autoformalize_result.confidence_score
                            * planning_result.confidence
                        ),
                        verification_time=verification_time,
                        total_time=total_time,
                        components_used=components_used,
                        success=True,
                        iterations=current_iteration + 1,
                        component_metrics=component_metrics,
                        **self._usage_result_fields(),
                    )

                directive = error_repair_result.retry_directive
                last_error = error_repair_result.error_message or "SERA-VGP exhausted"
                if error_repair_result.failure_evidence:
                    last_lean_output = error_repair_result.failure_evidence[-1]
                lean_feedback_history.extend(error_repair_result.failure_evidence[-8:])
                if directive is not None:
                    lean_feedback_history.extend(directive.feedback)
                    blacklisted_tactics.update(directive.blacklist_tactics)

                self.pgtm.record_verifier_feedback(
                    feedback_pgtm_result,
                    success=False,
                    verifier_progress=0.0,
                    repairability=0.8 if error_repair_result.repair_actions else 0.4,
                )

                if directive is None or directive.route == RepairRoute.STOP:
                    self.logger.error("SERA-VGP stopped: %s", last_error)
                    break
                if iteration >= max_iterations - 1:
                    break

                self.logger.info(
                    "SERA-VGP route %s; invalidating subgoals %s",
                    directive.route.value,
                    list(directive.invalidate_subgoal_ids),
                )

                if directive.route == RepairRoute.FORMALIZATION_RECHECK:
                    refreshed_formalization = await self.autoformalize_step.formalize(
                        natural_language_problem,
                        model_name=model_name,
                    )
                    components_used.append("AutoformalizeStep:SERA-Recheck")
                    if not refreshed_formalization.success:
                        last_error = (
                            "SERA formalization recheck failed: "
                            f"{refreshed_formalization.error_message}"
                        )
                        break
                    autoformalize_result = refreshed_formalization
                    replanned = await self.planning_step.plan_proof(
                        autoformalize_result,
                        model_name=model_name,
                    )
                    components_used.append("ProofPlanningStep:SERA-Replan")
                    if not replanned.success or not replanned.subgoal_dicts:
                        last_error = f"SERA replanning failed: {replanned.error_message}"
                        break
                    planning_result = replanned
                    subgoals = replanned.subgoal_dicts
                    candidate_cache.clear()
                    pgtm_candidate_cache.clear()
                    completed_islands = frozenset()
                    retry_subgoal_ids = None
                    refresh_pgtm_ids = {
                        int(item.get("id", item.get("subgoal_id", index)))
                        for index, item in enumerate(subgoals)
                    }
                    previous_search_signature = None
                    stagnant_search_rounds = 0
                    continue

                if directive.route == RepairRoute.PLANNER_REPLAN:
                    replanned = await self.planning_step.plan_proof(
                        autoformalize_result,
                        model_name=model_name,
                    )
                    components_used.append("ProofPlanningStep:SERA-Replan")
                    if not replanned.success or not replanned.subgoal_dicts:
                        last_error = f"SERA replanning failed: {replanned.error_message}"
                        break
                    planning_result = replanned
                    subgoals = replanned.subgoal_dicts
                    candidate_cache.clear()
                    pgtm_candidate_cache.clear()
                    completed_islands = frozenset()
                    retry_subgoal_ids = None
                    refresh_pgtm_ids = {
                        int(item.get("id", item.get("subgoal_id", index)))
                        for index, item in enumerate(subgoals)
                    }
                    previous_search_signature = None
                    stagnant_search_rounds = 0
                    continue

                retry_subgoal_ids = set(
                    directive.invalidate_subgoal_ids
                    or directive.affected_subgoal_ids
                    or all_subgoal_ids
                ) & all_subgoal_ids
                for subgoal_id in retry_subgoal_ids:
                    candidate_cache.pop(subgoal_id, None)
                if directive.route == RepairRoute.PGTM_REFRESH:
                    refresh_pgtm_ids |= retry_subgoal_ids
                    for subgoal_id in retry_subgoal_ids:
                        pgtm_candidate_cache.pop(subgoal_id, None)
                # DPPS_RESUME intentionally reuses its PGTM evidence.
            
            # ========== ALL ITERATIONS EXHAUSTED ==========
            self.logger.error(f"Failed to verify proof after {max_iterations} iterations")
            
            return QEDAIResult(
                lean_proof="",
                formalized_code=autoformalize_result.formal_statement,
                explanation=f"Failed to generate verified proof after {max_iterations} iterations",
                subgoals=subgoals,
                proof_steps=[sg["statement"] for sg in subgoals],
                strategy={"planning_strategy": planning_result.strategy.value},
                confidence=0.0,
                verification_time=0.0,
                total_time=time.time() - start_time,
                components_used=components_used,
                success=False,
                iterations=current_iteration + 1,
                error_message=last_error or "Max iterations reached",
                lean_output=last_lean_output,
                component_metrics=component_metrics,
                **self._usage_result_fields(),
            )
            
        except Exception as e:
            self.logger.error(f"Critical error in QEDAI: {str(e)}")
            return QEDAIResult(
                lean_proof="",
                formalized_code="",
                explanation=f"System error: {str(e)}",
                subgoals=[],
                proof_steps=[],
                strategy={},
                confidence=0.0,
                verification_time=0.0,
                total_time=time.time() - start_time,
                components_used=components_used,
                success=False,
                iterations=current_iteration + 1,
                error_message=str(e),
                component_metrics=component_metrics,
                **self._usage_result_fields(),
            )
    
    def _generate_explanation(
        self,
        problem: str,
        planning_result,
        success: bool
    ) -> str:
        """Generate human-readable explanation"""
        
        explanation = f"""
## Solution Explanation

**Problem**: {problem}

### Approach

The proof was decomposed using a {planning_result.strategy.value} strategy into {len(planning_result.subgoals)} subgoals.

The QEDAI system employed:
1. **Autoformalization** - Converted natural language to Lean4 formal statement
2. **Proof Planning** - Decomposed goal into manageable subgoals
3. **PGTM** - Retrieved relevant lemmas and allocated compute budget
4. **DPPS** - Generated parallel candidate proofs using LLM
5. **Convergence Matching** - Stitched subgoal proofs into complete chains
6. **Pareto Filtering** - Selected optimal proofs by multi-objective criteria
7. **Lean Verification** - Verified proof correctness

### Result

{'✓ Proof successfully verified by Lean4' if success else '✗ Proof verification failed'}

### Confidence

Overall system confidence: {planning_result.confidence:.2f}
"""
        
        return explanation

    async def _search_gap(
        self,
        gap_id: int,
        statement: str,
        informal: str,
        context: str,
        budget: float,
        model_name: Optional[str],
        component_metrics: Dict[str, Any],
    ) -> Optional[List[str]]:
        """V2 stage 5 for one sketch gap: PGTM retrieval, then the DPPS tactic search.

        ``statement`` is the theorem Lean extracted for the gap (its binders carry
        the whole context), ``informal`` the step in words and ``context`` the
        Lean text that precedes the theorem (imports, definitions, ``open``s).
        Returns the tactic lines of a Lean-verified proof, or ``None``.
        """

        lines = context.splitlines()
        imports = [
            line.split(None, 1)[1].strip() for line in lines
            if line.strip().startswith("import ") and len(line.split(None, 1)) == 2
        ]
        prelude = "\n".join(line for line in lines if not line.strip().startswith("import ")).strip()
        # The planner's side of the pair: the extracted theorem stands as the
        # formal statement, so DPPS declares the gap exactly as the sketch will
        # paste it (no stitching context, no extra hypotheses).
        subgoal = {
            "id": gap_id, "subgoal_id": gap_id,
            "statement": statement, "formal_statement": statement,
            "natural_language": informal or _subgoal_proposition(statement),
            "natural_language_statement": informal or _subgoal_proposition(statement),
            "hypotheses": [], "dependencies": [],
            "context_binders": "", "dependency_hypotheses": [], "prelude": prelude,
            "required_imports": imports,
        }
        pgtm_result = await self.pgtm.schedule_and_retrieve(
            [subgoal], total_compute_budget=max(60.0, float(budget)), top_k=5
        )
        pgtm_metrics = component_metrics.setdefault("pgtm", self._empty_component_metrics()["pgtm"])
        pgtm_metrics["calls"] += 1
        pgtm_metrics["subgoals"] += len(pgtm_result.subgoal_candidates)
        pgtm_metrics["retrieval_seconds"] += float(getattr(pgtm_result, "retrieval_time", 0.0) or 0.0)
        pgtm_metrics["lemmas_retrieved"] += int(getattr(pgtm_result, "total_lemmas_retrieved", 0) or 0)
        pgtm_metrics["tactics_retrieved"] += int(getattr(pgtm_result, "total_tactics_retrieved", 0) or 0)
        pgtm_metrics["selected_arms"] += sum(len(p.selected_arm_keys) for p in pgtm_result.subgoal_candidates)
        pgtm_metrics["gap_flags"] += sum(1 for p in pgtm_result.subgoal_candidates if p.gap_flag)
        if not pgtm_result.subgoal_candidates:
            self.logger.warning("PGTM produced no package for sketch gap %s: %s", gap_id, pgtm_result.error_message)
            return None
        package = SubgoalPackage.from_planner_and_pgtm(
            subgoal, pgtm_result.subgoal_candidates[0], fallback_imports=imports
        )
        dpps_result = await self.dpps.search_proofs([package], model_name=model_name)
        dpps_metrics = component_metrics.setdefault("dpps", self._empty_component_metrics()["dpps"])
        dpps_metrics["calls"] += 1
        dpps_metrics["subgoals"] += int(dpps_result.total_subgoals_processed or 0)
        dpps_metrics["proofs_generated"] += int(dpps_result.total_proofs_generated or 0)
        dpps_metrics["verified_subgoals"] += int(dpps_result.subgoals_with_successful_generation or 0)
        dpps_metrics["verification_calls"] += int(dpps_result.total_verification_calls or 0)
        dpps_metrics["search_seconds"] += float(dpps_result.search_time or 0.0)
        dpps_metrics["budget_exhausted_subgoals"] += len(dpps_result.budget_exhausted_subgoals)
        dpps_metrics["failure_count"] += sum(len(items) for items in dpps_result.structured_failures.values())
        outcomes = dpps_metrics.setdefault("action_outcomes", {})
        for key, count in (dpps_result.action_outcomes or {}).items():
            outcomes[key] = int(outcomes.get(key, 0)) + int(count)
        candidates = sorted(
            (c for c in dpps_result.subgoal_proofs.get(gap_id, []) if getattr(c, "verified", True)),
            key=lambda c: (c.rank, -c.confidence_score),
        )
        try:
            self.pgtm.record_verifier_feedback(
                pgtm_result, success=bool(candidates), verifier_progress=1.0 if candidates else 0.0,
            )
        except Exception as exc:  # memory is a convenience, never a failure
            self.logger.warning("PGTM feedback for sketch gap %s failed: %s", gap_id, exc)
        if not candidates:
            return None
        return [str(line) for line in candidates[0].tactics if str(line).strip()]

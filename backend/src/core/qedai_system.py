"""
QEDAI System Orchestrator

Main system that coordinates all components:
- LLM Formalizer
- Proof Planner  
- GNN Encoder
- Vector Database
- Neuro-symbolic Tactic Bridge
- RL with HER
- MCTS
- Lean Verifier

Provides the main interface for converting natural language to Lean 4 proofs.
"""

import asyncio
import logging
import time
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from pathlib import Path

from ..utils.logger import proof_logger, lean_logger, ai_logger, configure_global_loggers
from ..utils.config import AIConfig, ProofConfig, LeanConfig
from ..formalizer.llm_formalizer import LLMFormalizer, FormalizationResult
from ..planner.proof_planner import ProofPlanner, PlanningResult
from ..encoder.gnn_encoder import ProofGraphEmbedder
from ..vector_db.lemma_retrieval import LemmaRetriever, SmartLemmaRetriever
from ..verifier.lean_verifier import LeanVerifier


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
    error_message: Optional[str] = None


class QEDAI:
    """Main QEDAI system orchestrator"""
    
    def __init__(self, config: AIConfig):
        self.config = config
        self.proof_config = ProofConfig()
        self.lean_config = LeanConfig()
        self.lean_config.lean_executable = config.lean_executable
        
        # Configure logging
        configure_global_loggers(config)
        
        # Initialize components
        self.formalizer = LLMFormalizer(config)
        self.planner = ProofPlanner(config, self.proof_config)
        self.lemma_retriever = SmartLemmaRetriever(
            LemmaRetriever(
                db_path=config.vector_db_path,
                embedding_model_name=config.embedding_model,
                similarity_threshold=config.similarity_threshold
            )
        )
        self.lean_verifier = LeanVerifier(self.lean_config)
        
        # Initialize GNN encoder
        encoder_config = {
            "input_dim": 256,
            "hidden_dim": 128,
            "output_dim": 64,
            "num_layers": 3,
            "num_heads": 4,
            "dropout": 0.1,
            "model_type": "gat"
        }
        
        # This would be initialized with actual embedding model
        # For now, we'll use a placeholder
        self.graph_embedder = ProofGraphEmbedder(encoder_config, None)
        
        self.logger = logging.getLogger(__name__)
        self.logger.info("QEDAI system initialized")
    
    async def solve_problem(
        self,
        natural_language_problem: str,
        enable_vector_db: bool = True,
        enable_rl: bool = True,
        enable_mcts: bool = True,
        model_name: Optional[str] = None
    ) -> QEDAIResult:
        """
        Main method to solve a mathematical problem
        
        Args:
            natural_language_problem: The problem in natural language
            enable_vector_db: Whether to use vector database for lemma retrieval
            enable_rl: Whether to use reinforcement learning for tactic selection
            enable_mcts: Whether to use MCTS for proof exploration
            model_name: Optional custom model name to use
            
        Returns:
            QEDAIResult with complete solution
        """
        start_time = time.time()
        components_used = []
        
        try:
            self.logger.info(f"System solve_problem started for problem: {natural_language_problem[:50]}...")
            proof_logger.log_proof_start(natural_language_problem, self.config.to_dict())
            
            # Step 1: Formalize the problem
            self.logger.info(f"Step 1: Formalizing problem with LLM (model: {model_name})")
            formalization_result = await self.formalizer.formalize_problem(
                natural_language_problem,
                model_name=model_name
            )
            components_used.append("LLM Formalizer")
            
            if not formalization_result.lean_skeleton:
                error_msg = f"Failed to formalize problem: {formalization_result.error_message or 'Unknown error'}"
                raise ValueError(error_msg)
            
            proof_logger.log_formalization(
                formalization_result.lean_skeleton,
                formalization_result.confidence_score
            )
            
            # Step 2: Plan the proof
            self.logger.info("Step 2: Planning proof decomposition")
            planning_result = await self.planner.plan_proof(formalization_result, model_name=model_name)
            components_used.append("Proof Planner")
            
            proof_logger.log_decomposition(
                [sg["statement"] for sg in planning_result.subgoals],
                planning_result.strategy.value
            )
            
            # Step 3: Retrieve relevant lemmas
            if enable_vector_db:
                self.logger.info("Step 3: Retrieving relevant lemmas from vector database")
                subgoal_queries = [sg["statement"] for sg in planning_result.subgoals]
                #lemma_results = self.lemma_retriever.batch_retrieve(subgoal_queries, top_k=5)
                lemma_results = self.lemma_retriever.retriever.batch_retrieve(subgoal_queries, top_k=5)
                components_used.append("Vector Database")
                
                # Attach lemmas to subgoals
                for i, result in enumerate(lemma_results):
                    if i < len(planning_result.subgoals):
                        planning_result.subgoals[i]["relevant_lemmas"] = [
                            {"id": lemma.id, "statement": lemma.statement, "score": score}
                            for lemma, score in zip(result.lemmas, result.scores)
                        ]
            
            # Step 4: Generate tactics for each subgoal
            self.logger.info("Step 4: Generating tactics for subgoals")
            tactics_results = await self._generate_tactics(planning_result, enable_rl, enable_mcts, model_name=model_name)
            components_used.append("Tactic Generator")
            
            # Step 5: Stitch together the complete proof
            self.logger.info("Step 5: Stitching together complete proof components")
            lean_proof = self._stitch_proof(formalization_result, planning_result, tactics_results)
            components_used.append("Proof Stitcher")
            self.logger.info(f"Proof stitching completed ({len(lean_proof.splitlines())} lines)")
            
            # Step 6: Verify the proof (with self-repair loop)
            self.logger.info("Step 6: Verifying proof with Lean (self-repair loop enabled)")
            
            max_repair_iterations = 3
            repair_iteration = 0
            verification_time = 0.0
            verification_result = None
            
            while repair_iteration < max_repair_iterations:
                self.logger.info(f"Step 6.x: Verifying proof with Lean (Iteration {repair_iteration + 1}/{max_repair_iterations})")
                verification_start = time.time()
                verification_result = await self.lean_verifier.verify_proof(lean_proof)
                iteration_time = time.time() - verification_start
                verification_time += iteration_time
                
                proof_logger.log_verification(
                    verification_result.success,
                    len(lean_proof.split('\n')),
                    iteration_time
                )
                self.logger.info(f"Proof verification result: {'SUCCESS' if verification_result.success else 'FAILED'} (Errors: {len(verification_result.errors)})")
                
                has_sorry = "sorry" in lean_proof.lower()
                error_count = len(verification_result.errors)
                
                # Exit early if zero errors and zero sorry placeholders
                if (verification_result.success or error_count == 0) and not has_sorry:
                    self.logger.info("Proof verified successfully with zero errors and no 'sorry' placeholders. Stopping self-repair loop.")
                    break
                    
                if repair_iteration >= max_repair_iterations - 1:
                    self.logger.info("Reached maximum self-repair iterations. Stopping loop.")
                    break
                    
                # If code has more than 3 errors or contains any sorry placeholders, send to formalizer to fix
                if error_count > 3 or has_sorry:
                    self.logger.info(f"Proof has {error_count} errors or contains 'sorry'. Sending to formalizer for repair...")
                    components_used.append("Self-Repair LLM")
                    
                    repair_prompt = f"""
                    You are an expert in Lean 4 proof repair.
                    The following Lean 4 code failed verification or contains 'sorry' placeholders.
                    
                    ### NATURAL LANGUAGE PROBLEM:
                    {natural_language_problem}
                    
                    ### CURRENT LEAN 4 CODE:
                    ```lean
                    {lean_proof}
                    ```
                    
                    ### VERIFICATION ERRORS:
                    """
                    for i, err in enumerate(verification_result.errors[:5]):
                        repair_prompt += f"{i+1}. Line {err.get('line', 0)}, Col {err.get('column', 0)}: {err.get('message', 'Unknown error')}\n"
                    
                    repair_prompt += """
                    Please fix the Lean 4 code by:
                    1. Resolving the listed verification errors.
                    2. Replacing any 'sorry' or 'admit' placeholders with valid, executable Lean 4 tactics or proof chains.
                    3. Paying close attention to type mismatches (e.g., coercing Nat variables like `n` to `ℤ` using `(n : ℤ)` or `↑n` when interacting with integer polynomials or division).
                    4. Using mathematical logical operators (like `∨` or `∧`) in propositions rather than programming boolean operators (like `||` or `&&`).
                    
                    Output the fully repaired and complete Lean 4 code inside a single ```lean ... ``` code block.
                    Do not add explanatory text outside the block.
                    """
                    
                    repair_result = await self.formalizer.formalize_problem(
                        repair_prompt,
                        model_name=model_name
                    )
                    
                    if repair_result.lean_skeleton:
                        self.logger.info("Formalizer successfully returned repaired proof. Updating lean_proof.")
                        lean_proof = repair_result.lean_skeleton
                        # Keep formalized_code in sync
                        formalization_result.lean_skeleton = repair_result.lean_skeleton
                    else:
                        self.logger.warning("Formalizer returned empty repaired proof. Stopping self-repair loop.")
                        break
                else:
                    self.logger.info("Proof has 3 or fewer errors and no 'sorry' placeholders. Stopping self-repair loop.")
                    break
                
                repair_iteration += 1
                
            # Step 7: Generate explanation
            self.logger.info("Step 7: Generating human-readable explanation")
            explanation = self._generate_explanation(
                natural_language_problem,
                planning_result,
                tactics_results,
                verification_result.success if verification_result else False
            )
            components_used.append("Explanation Generator")
            self.logger.info("Explanation generation complete")
            
            total_time = time.time() - start_time
            
            result = QEDAIResult(
                lean_proof=lean_proof,
                formalized_code=formalization_result.lean_skeleton,
                explanation=explanation,
                subgoals=planning_result.subgoals,
                proof_steps=[sg["statement"] for sg in planning_result.subgoals],
                strategy={
                    "planning_strategy": planning_result.strategy.value,
                    "confidence": planning_result.confidence,
                    "complexity": planning_result.estimated_complexity
                },
                confidence=formalization_result.confidence_score * planning_result.confidence,
                verification_time=verification_time,
                total_time=total_time,
                components_used=list(set(components_used)),
                success=verification_result.success if verification_result else False,
                error_message=None if (verification_result and verification_result.success) else (verification_result.error_message if verification_result else "Verification did not run")
            )
            
            proof_logger.log_performance({
                "total_time": total_time,
                "verification_time": verification_time,
                "components_used": components_used,
                "success": verification_result.success
            })
            self.logger.info(f"Result - {result}")
            return result
            
        except Exception as e:
            self.logger.error(f"Error solving problem: {e}")
            proof_logger.log_error(e, "problem solving")
            
            return QEDAIResult(
                lean_proof="",
                formalized_code="",
                explanation=f"Error: {str(e)}",
                subgoals=[],
                proof_steps=[],
                strategy={},
                confidence=0.0,
                verification_time=0.0,
                total_time=time.time() - start_time,
                components_used=components_used,
                success=False,
                error_message=str(e)
            )
    
    async def _generate_tactics(
        self,
        planning_result: PlanningResult,
        enable_rl: bool,
        enable_mcts: bool,
        model_name: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Generate tactics for each subgoal — all subgoal LLM calls run in parallel."""
        subgoals = planning_result.subgoals
        self.logger.info(
            f"Generating tactics for {len(subgoals)} subgoals "
            f"(parallel DeepSeek calls via asyncio.gather)"
        )

        # --- Fire all per-subgoal LLM calls at the same time ---
        # Each subgoal's base-tactic generation is independent: it only reads
        # its own statement + lemmas and writes to a local list, so there is
        # no shared mutable state between coroutines.
        async def _tactics_for_subgoal(subgoal: Dict[str, Any]) -> List[str]:
            relevant_lemmas = subgoal.get("relevant_lemmas", [])
            base_tactics = await self._generate_base_tactics(subgoal, relevant_lemmas, model_name=model_name)
            tactics = list(base_tactics)
            if enable_rl and self.config.enable_rl:
                tactics.extend(self._apply_rl_refinement(subgoal, base_tactics))
            if enable_mcts and self.config.enable_mcts:
                tactics.extend(self._apply_mcts_exploration(subgoal, tactics))
            return tactics

        # asyncio.gather preserves input order, so results[i] ↔ subgoals[i]
        all_tactics: List[List[str]] = await asyncio.gather(
            *[_tactics_for_subgoal(sg) for sg in subgoals]
        )

        tactics_results = [
            {
                "subgoal_id": i,
                "subgoal_statement": subgoal["statement"],
                "generated_tactics": tactics,
                "best_tactics": tactics[:3],  # Top 3 tactics
            }
            for i, (subgoal, tactics) in enumerate(zip(subgoals, all_tactics))
        ]

        return tactics_results
    
    async def _generate_base_tactics(
        self,
        subgoal: Dict[str, Any],
        relevant_lemmas: List[Dict[str, Any]],
        model_name: Optional[str] = None
    ) -> List[str]:
        """Generate base tactics using LLM and lemma information"""
        # Create prompt for tactic generation
        prompt = self._create_tactic_generation_prompt(subgoal, relevant_lemmas)
        
        # Use formalizer to generate tactics
        self.logger.info(f"Step 4.X: Requesting LLM tactic generation for subgoal: {subgoal['statement'][:30]}...")
        tactic_result = await self.formalizer.formalize_problem(prompt, mode="skeleton_only", model_name=model_name)
        
        # Parse tactics from response
        tactics = self._parse_tactics(tactic_result.lean_skeleton)
        
        return tactics
    
    def _create_tactic_generation_prompt(
        self,
        subgoal: Dict[str, Any],
        relevant_lemmas: List[Dict[str, Any]]
    ) -> str:
        """Create prompt for tactic generation"""
        prompt = f"""
        You are an expert in Lean 4 tactic generation and mathematical proof construction.

        Given the following subgoal:
        {subgoal['statement']}

        And the following relevant lemmas:
        """
        
        for i, lemma in enumerate(relevant_lemmas[:3]):  # Top 3 lemmas
            prompt += f"{i+1}. {lemma['statement']} (relevance: {lemma['score']:.2f})\n"
        
        prompt += """
            Please generate a sequence of Lean 4 tactics that would prove this subgoal.

            Focus on:
            1. Using the most relevant lemmas appropriately
            2. Creating a logical sequence of tactics
            3. Handling any dependencies or prerequisites
            4. Providing clear, executable Lean tactics

            Output only the tactic sequence, one tactic per line.
            """
        
        return prompt
    
    def _parse_tactics(self, response: str) -> List[str]:
        """Parse tactics from LLM response"""
        import re
        tactics = []
        lines = response.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Repeatedly remove leading numbers, bullets, or labels
            while True:
                old_line = line
                line = re.sub(r'^(\d+\.|-|\*|tactic:?|step\s*\d+:?)\s*', '', line, flags=re.IGNORECASE).strip()
                if line == old_line:
                    break
                    
            tactic = line
            
            # Extract tactic from line if it contains colon format (but preserve common tactics like `have`)
            if ':' in tactic and not any(k in tactic for k in [':=', 'have', 'show', 'let']):
                # Only split if it seems like a label: tactic format
                tactic = tactic.split(':', 1)[1].strip()
            
            # Clean up tactic artifacts like Markdown backticks or Lean line terminators
            tactic = tactic.replace('`', '').replace(';', '').strip()
            
            if tactic and len(tactic) > 1 and "tactic" not in tactic.lower() and "subgoal" not in tactic.lower():
                tactics.append(tactic)
        
        return tactics[:10]  # Limit to 10 tactics
    
    def _apply_rl_refinement(
        self,
        subgoal: Dict[str, Any],
        base_tactics: List[str]
    ) -> List[str]:
        """Apply RL-based refinement to tactics"""
        # This would integrate with the RL component
        # For now, return base tactics
        return base_tactics
    
    def _apply_mcts_exploration(
        self,
        subgoal: Dict[str, Any],
        current_tactics: List[str]
    ) -> List[str]:
        """Apply MCTS-based exploration to find better tactics"""
        # This would integrate with the MCTS component
        # For now, return current tactics
        return current_tactics
    
    @staticmethod
    def _deduplicate_theorems(skeleton_body: str) -> str:
        """
        Remove duplicate theorem declarations from the skeleton body.

        Strategy:
        1. Pre-pass: remove a bare ``sorry`` line when it sits right before the
           real proof term (e.g. ``  sorry\\n  Nat.add_zero n``).
        2. Find every ``theorem <name>`` block.
        3. If the same name appears more than once, keep **only the last**
           occurrence and drop all earlier ones.
        """
        import re

        # --- Pre-pass: strip "sorry" lines that are immediately followed by
        #     a real proof term on the next line (same indentation or deeper). ---
        skeleton_body = re.sub(
            r'^([ \t]*)sorry\s*\n([ \t]+\S)',
            r'\2',
            skeleton_body,
            flags=re.MULTILINE,
        )

        # Split the body into theorem-delimited blocks.
        block_pattern = re.compile(
            r'(theorem\s+(\w+)\b.*?)(?=\ntheorem\s|\Z)',
            re.DOTALL
        )

        blocks = list(block_pattern.finditer(skeleton_body))
        if not blocks:
            return skeleton_body

        # Map each theorem name to the index of its LAST block.
        name_to_last: dict = {}
        for idx, m in enumerate(blocks):
            name_to_last[m.group(2)] = idx

        preamble = skeleton_body[:blocks[0].start()]
        out_parts = [preamble] if preamble.strip() else []

        seen: set = set()
        for idx, m in enumerate(blocks):
            name = m.group(2)
            block_text = m.group(1).rstrip()

            if name in seen:
                # Already emitted a block for this name — drop this duplicate.
                continue
            elif name_to_last[name] != idx:
                # An earlier occurrence whose real proof appears later — drop.
                seen.add(name)
                continue

            seen.add(name)
            out_parts.append(block_text)

        return "\n".join(out_parts)

    def _stitch_proof(
        self,
        formalization_result: FormalizationResult,
        planning_result: PlanningResult,
        tactics_results: List[Dict[str, Any]]
    ) -> str:
        """Stitch together the complete Lean proof with proper syntax"""
        import re

        # 1. Collect all imports
        all_imports = set(formalization_result.required_imports)
        
        # Also extract imports from skeleton itself
        clean_skeleton_lines = []
        for line in formalization_result.lean_skeleton.splitlines():
            if line.strip().startswith('import '):
                all_imports.add(line.strip().replace('import ', '').strip())
            else:
                clean_skeleton_lines.append(line)
        
        # 2. Build final proof
        proof_parts = []
        
        # Add imports at the very top
        if all_imports:
            proof_parts.append("-- Required imports")
            for imp in sorted(list(all_imports)):
                proof_parts.append(f"import {imp}")
            proof_parts.append("")
        
        # 3. Process the skeleton body
        skeleton_body = "\n".join(clean_skeleton_lines)

        # 3a. Deduplicate theorem declarations (removes sorry stubs when a real proof follows)
        if skeleton_body.count("theorem") > 1:
            self.logger.info("Multiple theorem declarations found in skeleton — deduplicating.")
            skeleton_body = self._deduplicate_theorems(skeleton_body)
        
        # 4. Create the tactic block from results
        tactic_lines = []
        has_actual_tactics = False
        
        for i, tactics_result in enumerate(tactics_results):
            subgoal_tactics_count = 0
            sub_tactic_lines = []
            
            for tactic in tactics_result["best_tactics"]:
                # Clean up tactics (remove common LLM artifacts and improper imports)
                clean_tactic = tactic.strip().replace("..", "").strip()
                # Safety: LLMs sometimes hallucinate imports in the tactic block
                if clean_tactic and not any(clean_tactic.startswith(kw) for kw in ['import ', 'open ', 'namespace ']):
                    sub_tactic_lines.append(f"  {clean_tactic}")
                    subgoal_tactics_count += 1
            
            # Only append the subgoal comment and its tactics if there's actual code
            if subgoal_tactics_count > 0:
                tactic_lines.append(f"  -- Subgoal {i+1}: {tactics_result['subgoal_statement']}")
                tactic_lines.extend(sub_tactic_lines)
                has_actual_tactics = True
        
        # Final discharge if needed and if we have tactics
        if has_actual_tactics and not any("rfl" in line or "simp" in line or "exact" in line for line in tactic_lines):
            tactic_lines.append("  done")

        tactic_block = "\n".join(tactic_lines)
        
        # 5. Inject tactics into the skeleton
        # Replace the first 'sorry' or 'admit' with 'by <tactic_block>'
        if not has_actual_tactics:
            self.logger.warning("No actual tactics were generated. Preserving skeleton placeholders.")
            final_proof = skeleton_body
        else:
            if "sorry" in skeleton_body:
                if ":= sorry" in skeleton_body:
                    final_proof = skeleton_body.replace(":= sorry", f":= by\n{tactic_block}", 1)
                else:
                    final_proof = skeleton_body.replace("sorry", f"by\n{tactic_block}", 1)
            elif "admit" in skeleton_body:
                final_proof = skeleton_body.replace("admit", f"by\n{tactic_block}", 1)
            else:
                # If no placeholder is found, check if it already ends with a proof
                if "by" in skeleton_body or ":=" in skeleton_body:
                    self.logger.info("No sorry found; skeleton appears complete. Using as is.")
                    final_proof = skeleton_body
                else:
                    self.logger.warning("No sorry and no proof found. Appending generated proof to theorem.")
                    final_proof = skeleton_body + " := by\n" + tactic_block

        # 6. Final safety pass — if duplicate declarations slipped through, remove them now
        if final_proof.count("theorem") > 1:
            final_proof = self._deduplicate_theorems(final_proof)
            
        proof_parts.append(final_proof)
        
        return "\n".join(proof_parts)
    
    def _generate_explanation(
        self,
        natural_problem: str,
        planning_result: PlanningResult,
        tactics_results: List[Dict[str, Any]],
        verification_success: bool
    ) -> str:
        """Generate human-readable explanation of the proof"""
        explanation = f"""
## Solution Explanation

**Problem**: {natural_problem}

### Proof Strategy

The proof was decomposed into {len(planning_result.subgoals)} subgoals using a {planning_result.strategy.value} strategy with confidence {planning_result.confidence:.2f}.

### Subgoals and Approach

"""
        
        for i, subgoal in enumerate(planning_result.subgoals):
            explanation += f"""
**Subgoal {i+1}**: {subgoal['statement']}

**Approach**: 
"""
            
            if i < len(tactics_results):
                tactics_result = tactics_results[i]
                explanation += f"- Generated {len(tactics_result['generated_tactics'])} potential tactics\n"
                explanation += f"- Selected top {len(tactics_result['best_tactics'])} tactics for implementation\n"
                
                for j, tactic in enumerate(tactics_result['best_tactics']):
                    explanation += f"  {j+1}. {tactic}\n"
            
            explanation += "\n"
        
        explanation += f"""
### Verification Result

The proof {'was successfully verified' if verification_success else 'failed verification'} by the Lean 4 theorem prover.

### Confidence Assessment

Overall confidence in the solution: {planning_result.confidence * 0.8:.2f}

This confidence reflects the quality of formalization, planning strategy, and the availability of relevant mathematical lemmas.
"""
        
        return explanation
    
    def save_checkpoint(self, path: str):
        """Save system state to checkpoint"""
        checkpoint_data = {
            "config": self.config.to_dict(),
            "components_used": ["LLM Formalizer", "Proof Planner", "Vector Database", "Lean Verifier"]
        }
        
        import json
        with open(path, 'w') as f:
            json.dump(checkpoint_data, f, indent=2)
        
        self.logger.info(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """Load system state from checkpoint"""
        import json
        with open(path, 'r') as f:
            checkpoint_data = json.load(f)
        
        self.logger.info(f"Checkpoint loaded from {path}")
        return checkpoint_data

"""
Step 1: Autoformalization

Converts natural-language mathematical statements into Lean4 formal statements
while preserving semantic content.

Input: N (natural language problem)
Output: (N, F) - paired natural-language and formal Lean4 statement

This step forms the root theorem T = (N, F) that drives the entire pipeline.
"""

import logging
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple, Any, Dict
from ..formalizer.llm_formalizer import LLMFormalizer, FormalizationResult


@dataclass
class AutoformalizeResult:
    """Result from autoformalization step"""
    # Input
    natural_language_statement: str
    
    # Output
    formal_statement: str
    lean_skeleton: str
    required_imports: List[str]
    
    # Metadata
    confidence_score: float
    formalization_time: float = 0.0
    llm_model_used: str = ""
    formalization_strategy: str = ""  # e.g., "direct", "decomposition"
    
    # Status
    success: bool = True
    error_message: Optional[str] = None
    warnings: List[str] = None
    
    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


class AutoformalizeStep:
    """
    Step 1: Autoformalization
    
    Transforms natural language problem N into formal Lean4 statement F
    while preserving semantic meaning. The pair (N, F) forms the root theorem T = (N, F).
    
    Key responsibilities:
    - Parse natural language mathematical statements
    - Generate formal Lean4 representations
    - Extract required imports
    - Compute confidence scores
    """
    
    def __init__(self, formalizer: LLMFormalizer, lemma_retriever: Optional[Any] = None):
        """
        Initialize Autoformalization Step.
        
        Args:
            formalizer: LLM-based formalization engine
            lemma_retriever: Optional vector database to retrieve exemplars
        """
        self.formalizer = formalizer
        self.lemma_retriever = lemma_retriever
        self.logger = logging.getLogger(__name__)
    
    async def formalize(
        self,
        natural_language_problem: str,
        formalization_strategy: str = "direct",
        model_name: Optional[str] = None
    ) -> AutoformalizeResult:
        """
        Autoformalize a natural language problem into Lean4.
        
        Args:
            natural_language_problem: The mathematical problem in natural language
            formalization_strategy: Strategy for formalization ("direct", "decomposition", etc.)
            model_name: Optional custom model name to use
            
        Returns:
            AutoformalizeResult containing the formal statement and metadata
        """
        start_time = time.time()
        self.logger.info(
            f"[STEP 1] Autoformalization starting: {natural_language_problem[:60].strip()}..."
        )
        
        try:
            # Query vector database for semantic exemplars
            exemplars = []
            if self.lemma_retriever:
                self.logger.info("[STEP 1] Querying ChromaDB for few-shot mathematical exemplars...")
                try:
                    retrieved = self.lemma_retriever.retrieve_lemmas(natural_language_problem, top_k=2)
                    if retrieved and retrieved.lemmas:
                        for lemma in retrieved.lemmas:
                            exemplars.append({
                                "problem": lemma.id,
                                "lean_code": lemma.statement + "\n" + (lemma.proof if lemma.proof else "sorry")
                            })
                        self.logger.info(f"[STEP 1] Found {len(exemplars)} matching exemplars for context injection.")
                except Exception as ex_err:
                    self.logger.warning(f"[STEP 1] Exemplar retrieval failed: {ex_err}. Proceeding with default prompt.")
            
            # Call LLM to formalize the problem
            formalization_result: FormalizationResult = await self.formalizer.formalize_problem(
                natural_language_problem,
                model_name=model_name,
                exemplars=exemplars
            )
            
            formalization_time = time.time() - start_time
            
            # Check if formalization was successful
            if not formalization_result.lean_skeleton:
                error_msg = formalization_result.error_message or "Failed to generate Lean4 skeleton"
                self.logger.error(
                    f"[STEP 1] Autoformalization failed after {formalization_time:.2f}s: {error_msg}"
                )
                return AutoformalizeResult(
                    natural_language_statement=natural_language_problem,
                    formal_statement="",
                    lean_skeleton="",
                    required_imports=[],
                    confidence_score=0.0,
                    formalization_time=formalization_time,
                    formalization_strategy=formalization_strategy,
                    error_message=error_msg,
                    success=False
                )
            
            # Log success
            self.logger.info(
                f"[STEP 1] Autoformalization successful "
                f"(confidence: {formalization_result.confidence_score:.3f}, "
                f"time: {formalization_time:.2f}s, "
                f"imports: {len(formalization_result.required_imports)})"
            )
            
            # Collect warnings if any
            warnings = []
            if formalization_result.confidence_score < 0.7:
                warnings.append(f"Low confidence score: {formalization_result.confidence_score:.3f}")
            
            return AutoformalizeResult(
                natural_language_statement=natural_language_problem,
                formal_statement=formalization_result.lean_skeleton,
                lean_skeleton=formalization_result.lean_skeleton,
                required_imports=formalization_result.required_imports,
                confidence_score=formalization_result.confidence_score,
                formalization_time=formalization_time,
                llm_model_used=getattr(formalization_result, 'model_used', ''),
                formalization_strategy=formalization_strategy,
                success=True,
                warnings=warnings
            )
            
        except Exception as e:
            formalization_time = time.time() - start_time
            self.logger.error(
                f"[STEP 1] Autoformalization exception after {formalization_time:.2f}s: {str(e)}"
            )
            return AutoformalizeResult(
                natural_language_statement=natural_language_problem,
                formal_statement="",
                lean_skeleton="",
                required_imports=[],
                confidence_score=0.0,
                formalization_time=formalization_time,
                formalization_strategy=formalization_strategy,
                error_message=str(e),
                success=False
            )

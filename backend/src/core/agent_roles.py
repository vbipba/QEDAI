"""
Specialized Agent Roles for Math Formalization and Proof Assistance

Implements the Architect, Specifier, and Prover agent roles to divide the
mathematical translation task into modular, isolated steps.
"""

import re
import logging
from typing import Optional, Dict, List, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from ..utils.config import AIConfig

class MathAgentRunner:
    """Orchestrates specialized agent roles for step-by-step mathematical formalization"""

    def __init__(self, formalizer: Any):
        """
        Initialize the agent runner with a base LLMFormalizer to reuse its client setup.
        
        Args:
            formalizer: An instance of LLMFormalizer
        """
        self.formalizer = formalizer
        self.logger = logging.getLogger(__name__)
        self.parser = StrOutputParser()

    def _get_active_llm(self, model_name: Optional[str]) -> Any:
        """Resolve LLM client using formalizer helper"""
        if model_name:
            details = self.formalizer._get_model_details(model_name)
            if details:
                return self.formalizer._create_custom_llm(
                    details["model_name"], 
                    details.get("key", ""), 
                    details.get("url", "")
                )
        return self.formalizer.llm

    def _extract_lean_code(self, response: str) -> str:
        """Extract Lean code from <formal_lean> tags"""
        match = re.search(r"<formal_lean>\s*(.*?)\s*</formal_lean>", response, re.DOTALL)
        if match:
            return match.group(1).strip()
        # Fallback if tags are missing
        clean_response = re.sub(r"```[lL]ean\n?", "", response)
        clean_response = clean_response.replace("```", "")
        return clean_response.strip()

    async def run_architect(self, problem: str, model_name: Optional[str] = None) -> str:
        """
        Run the Architect Agent to define data structures and definitions.
        
        Args:
            problem: Mathematical problem description
            model_name: Optional LLM model selection
            
        Returns:
            Lean 4 definitions and imports block
        """
        self.logger.info("Invoking Architect Agent to define structures...")
        active_llm = self._get_active_llm(model_name)
        
        system_prompt = """
        You are the "Architect Agent", a specialized neuro-symbolic assistant for Lean 4.
        Your role is to analyze a natural language mathematical statement and define all required definitions, variables, and lightweight relations.
        
        CONSTRAINTS:
        - Write ONLY definitions, variables, and imports. Do NOT write theorem statements or proofs.
        - **LIGHTWEIGHT & PRAGMATIC STYLE**: Favor lightweight Lean 4 problem-solving idioms (using simple function variables, local variables, and standard hypotheses) over bureaucratic data wrappers or object structures.
        - For functional equations or calculus/analysis problems, do NOT create structures like `FeqFunction` or `ProblemData`. Instead, express functions as `f : ℝ → ℝ` and equations directly as predicates/hypotheses.
        - Only define custom `structure` types if representing complex algebraic objects (e.g. groups, rings, grids, plane coordinates) where packaging is mathematically standard.
        - Use snake_case for names, PascalCase for Types.
        - Use mathematical propositional logic (∧, ∨) instead of boolean operators (&&, ||).
        - Always wrap the Lean 4 code inside <formal_lean> tags.
        """
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "Define the mathematical structures and imports for this problem:\n\n{problem}")
        ])
        
        chain = prompt | active_llm | self.parser
        response = await chain.ainvoke(
            {"problem": problem},
            config={"callbacks": [self.formalizer.usage_tracker]},
        )
        return self._extract_lean_code(response)

    async def run_specifier(self, problem: str, structures_code: str, model_name: Optional[str] = None) -> str:
        """
        Run the Specifier Agent to formulate the theorem statement.
        
        Args:
            problem: Mathematical problem description
            structures_code: Definitions and types defined by the Architect
            model_name: Optional LLM model selection
            
            
        Returns:
            Lean 4 theorem statement skeleton
        """
        self.logger.info("Invoking Specifier Agent to declare theorem statement...")
        active_llm = self._get_active_llm(model_name)
        
        system_prompt = """
        You are the "Specifier Agent", a specialized neuro-symbolic assistant for Lean 4.
        Your role is to take the definitions, variables, and structures created by the Architect Agent and write the exact theorem statement representing the natural language problem.
        
        CONSTRAINTS:
        - Include the definitions/variables provided by the Architect.
        - Write the theorem statement, preconditions, and conclusion clearly in an idiomatic, lightweight Lean 4 style.
        - **Avoid Trivialization**: Do not write trivial or useless theorems (e.g. do not state that `True` is `True` under some assumptions). Ensure the theorem statement directly expresses the original mathematical goal (e.g., proving `∃ c : ℝ, ∀ x : ℝ, f x = c * x` under functional equation hypotheses).
        - Do not attempt to prove the theorem. Set the proof block as `:= by sorry`.
        - Use mathematical logic connectives (∧, ∨) inside Prop and theorem signatures. Avoid `&&` or `||`.
        - Always wrap the Lean 4 code inside <formal_lean> tags.
        """
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "Mathematical problem:\n{problem}\n\nArchitect Definitions:\n```lean\n{structures_code}\n```\n\nFormulate the complete theorem statement using these definitions:")
        ])
        
        chain = prompt | active_llm | self.parser
        response = await chain.ainvoke(
            {"problem": problem, "structures_code": structures_code},
            config={"callbacks": [self.formalizer.usage_tracker]},
        )
        return self._extract_lean_code(response)

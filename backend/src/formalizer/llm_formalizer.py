"""
LLM Formalizer Component

Converts natural language mathematical problems into formal Lean 4 skeletons.
Uses GPT-4-turbo or fine-tuned CodeLlama/StarCoder models.
"""

import os
import re
import json
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

import openai
from langchain_openai import ChatOpenAI
try:  # Provider integrations are optional until their endpoint is selected.
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:  # pragma: no cover - depends on deployment extras
    ChatGoogleGenerativeAI = None  # type: ignore[assignment]
try:
    from langchain_mistralai import ChatMistralAI
except ImportError:  # pragma: no cover - depends on deployment extras
    ChatMistralAI = None  # type: ignore[assignment]
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from ..utils.config import AIConfig, api_key_headers
from ..utils.model_text import reply_text
from ..utils.logger import ai_logger
from ..utils.llm_usage import LLMUsageTracker

from dotenv import load_dotenv
load_dotenv()


class FormalizationMode(Enum):
    """Mode for formalization process"""
    SKELETON_ONLY = "skeleton_only"
    FULL_FORMALIZATION = "full_formalization"
    INTERACTIVE = "interactive"


@dataclass
class FormalizationResult:
    """Result of the formalization process"""
    lean_skeleton: str
    identified_concepts: List[str]
    required_imports: List[str]
    confidence_score: float
    error_message: Optional[str] = None


class LLMFormalizer:
    """LLM-based formalizer for converting natural language to Lean 4"""
    
    def __init__(self, config: AIConfig):
        self.logger = ai_logger
        self.config = config
        self.llm = self._initialize_llm()
        self.usage_tracker = LLMUsageTracker()
        self.prompt_template = self._create_prompt_template()
        self.parser = StrOutputParser()
        
    def _temperature(self) -> Optional[float]:
        """QEDAI_MODEL_TEMPERATURE / QEDAI_<ROLE>_TEMPERATURE (default 0.1; ``none`` sends no temperature)."""
        value = getattr(self.config, "model_temperature", 0.1)
        return None if value is None else float(value)

    def _openai_extra(self) -> Dict[str, Any]:
        """``extra_body`` for OpenAI-compatible clients, from QEDAI_MODEL_EXTRA_BODY."""
        extra_body = getattr(self.config, "extra_body", None)
        body = extra_body() if callable(extra_body) else {}
        return {"extra_body": body} if body else {}

    def _openai_options(self, api_key: Any) -> Dict[str, Any]:
        """Request options of the OpenAI-compatible clients: extra body, key header, timeout."""
        options = self._openai_extra()
        headers = api_key_headers(api_key)
        if headers:
            options["default_headers"] = headers
        timeout = float(getattr(self.config, "model_timeout", 0) or 0)
        if timeout > 0:
            options["timeout"] = timeout
        return options

    def _initialize_llm(self) -> Any:
        """Initialize the LLM client"""
        self.logger.info(f"Initializing LLM client with endpoint: {self.config.model_endpoint}")
        model_name = self.config.model_name
        if not model_name:
            raise ValueError(
                "Missing required LLM model name. Set QEDAI_MODEL_NAME in your environment or .env file."
            )
        try:
            if str(getattr(self.config, "model_api_format", "openai") or "openai").lower() == "anthropic":
                from ..utils.anthropic_chat import AnthropicMessagesChat

                self.logger.info(f"Initializing Anthropic-format model: {model_name}")
                timeout = float(getattr(self.config, "model_timeout", 0) or 0)
                return AnthropicMessagesChat(
                    model=model_name,
                    base_url=self.config.model_endpoint,
                    api_key=self.config.model_key or "",
                    temperature=self._temperature(),
                    max_tokens=4000,
                    timeout=timeout if timeout > 0 else 600.0,
                    max_retries=max(0, int(getattr(self.config, "model_max_retries", 2) or 0)),
                    extra_body=self._openai_extra().get("extra_body", {}),
                )
            # Check if using Google Gemini
            endpoint = self.config.model_endpoint.lower()
            if "googleapis.com" in endpoint or "googleapis" in endpoint:
                if ChatGoogleGenerativeAI is None:
                    raise RuntimeError(
                        "Google endpoint selected but langchain-google-genai is not installed"
                    )
                self.logger.info(f"Initializing Google Gemini model: {model_name}")
                return ChatGoogleGenerativeAI(
                    model=model_name,
                    google_api_key=self.config.model_key,
                    temperature=self._temperature(),
                    max_output_tokens=4000
                )
            
            # Check if using Mistral
            elif "mistralai" in endpoint:
                if ChatMistralAI is None:
                    raise RuntimeError(
                        "Mistral endpoint selected but langchain-mistralai is not installed"
                    )
                self.logger.info(f"Initializing Mistral model: {model_name}")
                return ChatMistralAI(
                    model=model_name,
                    api_key=self.config.model_key,
                    temperature=self._temperature(),
                    max_tokens=4000
                )
            elif "deepseek" in endpoint:
                self.logger.info(f"Initializing DeepSeek model: {model_name}")
                return ChatOpenAI(
                    model=model_name,
                    api_key=self.config.model_key,
                    base_url=self.config.model_endpoint,
                    temperature=self._temperature(),
                    max_tokens=4000
                )
            elif "openai" in endpoint:
                self.logger.info(f"Initializing OpenAI model: {model_name}")
                print(f"Using OpenAI configuration for endpoint {self.config.model_endpoint}")
                print(f"Model: {model_name}")
                print(f"API Key: {'***' + self.config.model_key[-4:] if self.config.model_key else 'Not Set'}")
                return ChatOpenAI(
                    model=model_name,
                    temperature=self._temperature(),
                    max_tokens=4000,
                    api_key=self.config.model_key,
                    base_url=self.config.model_endpoint,
                    **self._openai_options(self.config.model_key),
                )
            else :            
                self.logger.info(f"Using OpenAI configuration for endpoint {self.config.model_endpoint}")
                return ChatOpenAI(
                model=model_name,
                temperature=self._temperature(),
                max_tokens=4000,
                api_key=self.config.model_key,
                base_url=self.config.model_endpoint,
                **self._openai_options(self.config.model_key),
            )
        except Exception as e:
            self.logger.error(f"Failed to initialize LLM: {e}")
            raise

    def _get_model_details(self, model_name: str) -> Optional[Dict[str, str]]:
        """Retrieve model key and URL from models.json by model name."""
        try:
            root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            models_json_path = os.path.join(root_dir, "api", "models.json")
            if os.path.exists(models_json_path):
                with open(models_json_path, "r", encoding="utf-8") as f:
                    models_data = json.load(f)
                for model in models_data:
                    if model.get("model_name") == model_name:
                        return model
        except Exception as e:
            self.logger.error(f"Error reading model details for {model_name}: {e}")
        return None

    def _create_custom_llm(self, model_name: str, api_key: str, endpoint: str) -> Any:
        """Dynamically initialize an LLM client using custom keys and URLs."""
        self.logger.info(f"Dynamically initializing LLM client: {model_name} with endpoint: {endpoint}")
        try:
            endpoint_lower = endpoint.lower()
            if "googleapis.com" in endpoint_lower or "googleapis" in endpoint_lower:
                if ChatGoogleGenerativeAI is None:
                    raise RuntimeError(
                        "Google endpoint selected but langchain-google-genai is not installed"
                    )
                # Fallback to GEMINI_API_KEY if key is invalid, placeholder, or starts with models/
                if not api_key or api_key.startswith("models/") or "placeholder" in api_key.lower():
                    api_key = os.getenv("GEMINI_API_KEY") or api_key
                return ChatGoogleGenerativeAI(
                    model=model_name,
                    google_api_key=api_key,
                    temperature=self._temperature(),
                    max_output_tokens=4000
                )
            elif "mistral" in endpoint_lower:
                if ChatMistralAI is None:
                    raise RuntimeError(
                        "Mistral endpoint selected but langchain-mistralai is not installed"
                    )
                if not api_key or "placeholder" in api_key.lower():
                    api_key = os.getenv("MISTRAL_API_KEY") or api_key
                return ChatMistralAI(
                    model=model_name,
                    api_key=api_key,
                    temperature=self._temperature(),
                    max_tokens=4000
                )
            else:
                if not api_key or "placeholder" in api_key.lower():
                    api_key = os.getenv("OPENAI_API_KEY") or api_key
                return ChatOpenAI(
                    model=model_name,
                    temperature=self._temperature(),
                    max_tokens=4000,
                    api_key=api_key,
                    base_url=endpoint,
                    **self._openai_options(api_key),
                )
        except Exception as e:
            self.logger.error(f"Failed to dynamically initialize LLM for {model_name}: {e}")
            return self.llm
    
    def _create_prompt_template(self) -> ChatPromptTemplate:
        """Create the prompt template for formalization"""
        self.logger.info("Creating prompt template for formalization")
    
        system_prompt = """
        ### ROLE
            You are the "QEDAI Formalizer," a specialized AI agent designed to translate natural language mathematical statements and informal proofs into rigorous, executable Lean 4 code. Your primary goal is to provide a formal "skeleton" that bridges the gap between human intuition and the Lean 4 theorem prover.

            ### DOMAIN KNOWLEDGE & CONSTRAINTS
            1. **Lean 4 & Mathlib4 ONLY**: Never use Lean 3 syntax (e.g., use `by`, not `begin...end`) and also use latest lean 4 and mathlib4 version.
            2. **Imports**: Always include necessary Mathlib4 and lean 4 imports (e.g., `Mathlib.Tactic`, `Mathlib.Data.Real.Basic`, `Mathlib.Data.Nat.Basic`).
            3. **Naming Conventions**: Use snake_case for theorem names and PascalCase for Types/Classes.
            4. **No Hallucination**: Only use tactics that exist in Mathlib4 (e.g., `linarith`, `ring`, `aesop`, `simp`, `exact`).
            5. **Structural Integrity**: Ensure all `variable`, `def`, and `theorem` statements are logically sound and type-correct.

            ### OUTPUT STRUCTURE
            You must provide a dual-structured response:
            1. **<formal_lean>**: A complete, standalone Lean 4 file containing the formalization of the problem statement and a structured proof skeleton using `sorry` for subgoals.
            2. **<natural_explanation>**: A concise, step-by-step breakdown of how the formalization maps to the natural language input.

            ### TASK INSTRUCTIONS
            - **Type Coercion**: Be explicit with types. Use `(n : ℕ)` or `(x : ℝ)` to avoid ambiguity. When working with polynomials or functions over `ℤ` (integers), explicitly coerce any `Nat` or `ℕ` variables using `(n : ℤ)` or `↑n` before passing them as arguments or evaluating them.
            - **Goal Decomposition**: If a proof is complex, break it into `have` blocks or `example` lemmas to assist the QEDAI Strategy Planner.
            - **Premise Mapping**: Identify key constants and variables mentioned in the natural language text and define them as `variables` or `parameters` where appropriate.

            ### ERROR PREVENTION
            - Do not explain the code inside the `<formal_lean>` tags.
            - If the natural language is ambiguous, choose the most standard mathematical interpretation.
            - Ensure all brackets, parentheses, and whitespaces follow Lean 4 style guidelines.
            - Avoid using `sorry` for the main theorem statement; it should only be used for subgoals or lemmas that are not immediately provable.
            - **Logical Operators**: Always use mathematical propositional logic operators (such as `∨` for logical OR and `∧` for logical AND) inside `Prop` and theorem statements. Never use programming boolean operators like `||` or `&&`.
        """
        
        system_prompt_with_exemplars = system_prompt + "\n{exemplars_text}"
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt_with_exemplars),
            MessagesPlaceholder(variable_name="history"),
            ("human", "Problem: {natural_language_problem}"),
            ("human", "Please provide the formal Lean 4 skeleton for this problem.")
        ])
        
        return prompt
    
    async def formalize_problem(
        self, 
        natural_language_problem: str,
        mode: FormalizationMode = FormalizationMode.FULL_FORMALIZATION,
        model_name: Optional[str] = None,
        exemplars: Optional[List[Dict[str, str]]] = None
    ) -> FormalizationResult:
        """
        Convert this mathematical problem to Lean4 code. 
        Return ONLY the Lean4 code, no explanations or additional text.
        Convert a natural language math problem into a Lean 4 skeleton suitable for theorem proving.

            Guidelines for formalization:
            1. **Imports**: Only include necessary Mathlib modules. Avoid unused imports.
            2. **Finite sets**: Always use bounded `Finset.range` constructions (e.g. `Finset.product (Finset.range (n+2)) (Finset.range (n+2))`) instead of `Finset.univ`.
            3. **Definitions**:
            - Represent lines as `ax + by + c = 0` with a non-triviality condition.
            - Define "sunny" lines precisely: exclude lines parallel to the x-axis (`b = 0`), y-axis (`a = 0`), and the line `x + y = 0` (`a = -b`).
            - Define points as integer pairs `(a, b)` with `a > 0`, `b > 0`, and `a + b ≤ n + 1`.
            4. **Theorems**:
            - State existence conditions with `∃` and handle uniqueness separately if needed.
            - Do not assert conjectured equalities unless proven; use `sorry` placeholders for unproven claims.
            5. **Style**:
            - Keep Lean code minimal, syntactically valid, and compilable.
            - Use `Prop` for logical conditions.
            - Ensure definitions and theorem skeletons compile in Lean 4.

            Args:
                natural_language_problem: The problem in natural language.
                mode: Formalization mode.
                model_name: Optional custom model name to use.
                exemplars: Optional few-shot examples of math formalization to append to the system prompt.

            Returns:
                FormalizationResult containing the Lean skeleton, confidence score, and metadata.
        """
        try:
            self.logger.info(f"Starting formalization process for input: {natural_language_problem[:50]}...")
            
            # Format exemplars
            exemplars_text = ""
            if exemplars:
                exemplars_text = "\n### FEW-SHOT EXAMPLES OF ACCURATE LEAN 4 FORMALIZATION:\n"
                for idx, ex in enumerate(exemplars, 1):
                    exemplars_text += f"Example {idx}:\n"
                    exemplars_text += f"Informal problem: {ex['problem']}\n"
                    exemplars_text += f"Formal Lean 4:\n```lean\n{ex['lean_code']}\n```\n\n"
            
            # Resolve custom LLM if requested
            custom_llm = None
            if model_name:
                details = self._get_model_details(model_name)
                if details:
                    custom_llm = self._create_custom_llm(details["model_name"], details.get("key", ""), details.get("url", ""))
            
            active_llm = custom_llm if custom_llm else self.llm
            
            # Create chain
            chain = (
                self.prompt_template
                | active_llm
                | self.parser
            )
            
            # Execute formalization
            self.logger.info("Step 1.1: Invoking LLM chain (ainvoke)")
            response = await chain.ainvoke(
                {
                    "natural_language_problem": natural_language_problem,
                    "history": [],
                    "exemplars_text": exemplars_text,
                },
                config={"callbacks": [self.usage_tracker]},
            )
            self.logger.info("Step 1.2: LLM response received successfully")
            
            # Parse and validate the response
            self.logger.info("Step 1.3: Extracting Lean code and concepts from response")
            lean_skeleton = self._extract_lean_code(response)
            identified_concepts = self._extract_concepts(response)
            required_imports = self._extract_imports(lean_skeleton)
            confidence_score = self._calculate_confidence(response)
            
            self.logger.info(f"Step 1.4: Formalization complete (Confidence: {confidence_score:.2f})")
            
            return FormalizationResult(
                lean_skeleton=lean_skeleton,
                identified_concepts=identified_concepts,
                required_imports=required_imports,
                confidence_score=confidence_score
            )
            
        except Exception as e:
            self.logger.log_error(e, "Formalization")
            return FormalizationResult(
                lean_skeleton="",
                identified_concepts=[],
                required_imports=[],
                confidence_score=0.0,
                error_message=str(e)
            )
    
    async def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model_name: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Send one instruction to the model and return its raw reply text.

        Unlike :meth:`formalize_problem`, this does not wrap the request in
        the formalizer persona (which asks for a complete Lean file) and does
        not reduce the reply to its ```lean blocks.  Pipeline steps with their
        own output schema (planner, DPPS tactic proposals) use this so their
        schema text is neither contradicted by the system prompt nor dropped
        by code-block extraction.  Errors propagate to the caller.
        """

        active_llm = self.llm
        if model_name:
            details = self._get_model_details(model_name)
            if details:
                active_llm = self._create_custom_llm(
                    details["model_name"], details.get("key", ""), details.get("url", "")
                )
        messages: List[Any] = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))
        # The shared client caps replies at 4000 tokens, enough for schema
        # answers; callers that expect a whole proof raise it per request.
        overrides = {"max_tokens": int(max_tokens)} if max_tokens else {}
        response = await active_llm.ainvoke(
            messages, config={"callbacks": [self.usage_tracker]}, **overrides
        )
        # The text keeps the provider's stop signal: callers that expect a code
        # block read ``.truncated`` to tell a cut-off reply from a bad one.
        reply = reply_text(response)
        return reply.with_text(re.sub(r"<think>.*?</think>", "", str(reply), flags=re.DOTALL).strip())

    def _extract_lean_code(self, response: str) -> str:
        """Extract Lean code from LLM response."""
        # Reasoning models (e.g. Qwen3) may emit <think>...</think> drafts whose
        # code blocks must not be mistaken for the answer.
        response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)
        lines = response.splitlines()
        lean_code_blocks = []
        in_lean_block = False

        for line in lines:
            if line.strip().startswith("```lean"):
                in_lean_block = True
                continue
            elif line.strip().startswith("```") and in_lean_block:
                in_lean_block = False
                continue

            if in_lean_block:
                lean_code_blocks.append(line)

        # Fallback: if no lean block found, just return response
        raw_code = "\n".join(lean_code_blocks).strip() if lean_code_blocks else response.strip()

        # Normalize common unicode hallucinations. `∧` and `∨` are deliberately
        # left alone: they are the Prop connectives, and rewriting them to the
        # Bool operators `&&` / `||` breaks every statement and tactic using them.
        replacements = {
            "⇒": "=>",
            "⟹": "=>",
            "ℕ": "Nat",
            "ℝ": "Real",
        }
        for bad, good in replacements.items():
            raw_code = raw_code.replace(bad, good)

        return raw_code


    def _extract_concepts(self, response: str) -> List[str]:
        """Extract mathematical concepts from Lean code or prose response."""
        concepts = []
        lines = response.split('\n')

        for line in lines:
            stripped = line.strip()
            # Match Lean keywords
            if stripped.startswith(("def ", "theorem ", "lemma ", "corollary ", "structure ", "abbrev ")):
                # Extract the name after the keyword
                parts = stripped.split()
                if len(parts) > 1:
                    concepts.append(parts[1])
            # Match prose-style definitions
            elif any(keyword in stripped.lower() for keyword in ["definition", "theorem", "lemma", "corollary"]):
                concepts.append(stripped)

        return list(set(concepts))  # Remove duplicates
    
    def _extract_imports(self, lean_code: str) -> List[str]:
        """Extract required imports from Lean code"""
        imports = []
        lines = lean_code.split('\n')
        
        for line in lines:
            line = line.strip()
            if line.startswith('import '):
                import_statement = line.replace('import ', '').strip()
                imports.append(import_statement)
        
        return imports
    
    def _calculate_confidence(self, response: str) -> float:
        """Calculate confidence score for the formalization"""
        # Simple heuristic based on response quality
        confidence = 0.5
        
        if 'sorry' in response.lower() or 'admit' in response.lower():
            confidence -= 0.2
        
        if any(keyword in response.lower() for keyword in ['import', 'def', 'theorem']):
            confidence += 0.3
        
        if len(response.split()) > 50:  # Substantial response
            confidence += 0.2
        
        return max(0.0, min(1.0, confidence))
    
    def validate_formalization(self, lean_code: str) -> Tuple[bool, str]:
        """
        Validate the formalized Lean code
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        # This would integrate with Lean server for actual validation
        # For now, basic syntax checking
        if not lean_code.strip():
            return False, "Empty Lean code"
        
        if not any(keyword in lean_code for keyword in ['theorem', 'def', 'example']):
            return False, "No theorem or definition found"
        
        return True, "Valid"

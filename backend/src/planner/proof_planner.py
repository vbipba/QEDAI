"""
Proof Strategy Planner

Implements neuro-symbolic planning for automated proof decomposition.
Uses LLM + heuristic/Mathlib graph for goal decomposition.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import networkx as nx

from ..utils.logger import proof_logger, ai_logger
from ..utils.config import AIConfig, ProofConfig
import os

if TYPE_CHECKING:
    from ..formalizer.llm_formalizer import FormalizationResult

from dotenv import load_dotenv
load_dotenv()

model_name = os.getenv("QEDAI_MODEL_NAME")

class PlanningStrategy(Enum):
    """Available planning strategies"""
    NEURO_SYMBOLIC = "neuro_symbolic"
    HEURISTIC = "heuristic"
    MATHLIB_GRAPH = "mathlib_graph"
    HYBRID = "hybrid"


@dataclass
class PlanningResult:
    """Result of proof planning"""
    subgoals: List[Dict[str, Any]]
    strategy: PlanningStrategy
    confidence: float
    dependencies: List[Tuple[int, int]]  # (from_subgoal, to_subgoal)
    estimated_complexity: int


PLANNER_SYSTEM_PROMPT = (
    "You are the QEDAI proof planner for Lean 4 with Mathlib. Decompose the given "
    "root theorem into subgoals and answer only in the requested SG schema, as plain "
    "text without code fences, proofs or commentary."
)

_SCHEMA_HEADER = re.compile(r"(?im)^\s*(?:#{1,6}\s*)?(?:SG|subgoal)\s*\d+")


class ProofPlanner:
    """Neuro-symbolic proof planner for goal decomposition"""
    
    def __init__(self, config: AIConfig, proof_config: ProofConfig):
        from ..formalizer.llm_formalizer import LLMFormalizer

        self.logger = logging.getLogger(__name__)
        self.config = config
        self.proof_config = proof_config
        self.llm_formalizer = LLMFormalizer(config)
        self.mathlib_graph = None
        self._build_mathlib_graph()
        
    def _build_mathlib_graph(self):
        """Build a graph representation of Mathlib dependencies"""
        # This would be populated with actual Mathlib data
        # For now, create an empty graph
        self.mathlib_graph = nx.DiGraph()
        
        # Example: Add some mathematical concepts and their dependencies
        concepts = [
            ("group_theory", ["algebra", "set_theory"]),
            ("ring_theory", ["group_theory", "algebra"]),
            ("field_theory", ["ring_theory", "group_theory"]),
            ("topology", ["set_theory", "analysis"]),
            ("analysis", ["calculus", "topology"]),
            ("calculus", ["algebra", "analysis"]),
        ]
        
        for concept, dependencies in concepts:
            self.mathlib_graph.add_node(concept)
            for dep in dependencies:
                self.mathlib_graph.add_node(dep)
                self.mathlib_graph.add_edge(dep, concept)
    
    async def plan_proof(
        self, 
        formalization_result: FormalizationResult,
        strategy: PlanningStrategy = PlanningStrategy.NEURO_SYMBOLIC,
        model_name: Optional[str] = None
    ) -> PlanningResult:
        """
        Plan the proof by decomposing the main goal into subgoals
        
        Args:
            formalization_result: Result from LLM formalization
            strategy: Planning strategy to use
            model_name: Optional custom model name to use
            
        Returns:
            PlanningResult with subgoals and dependencies
        """
        try:
            self.logger.info(f"Starting proof planning with strategy: {strategy.value}")
            proof_logger.log_proof_start(
                formalization_result.lean_skeleton[:100],
                self.proof_config.__dict__
            )
            
            if strategy == PlanningStrategy.NEURO_SYMBOLIC:
                return await self._neuro_symbolic_planning(formalization_result, model_name=model_name)
            elif strategy == PlanningStrategy.HEURISTIC:
                return self._heuristic_planning(formalization_result)
            elif strategy == PlanningStrategy.MATHLIB_GRAPH:
                return self._mathlib_graph_planning(formalization_result)
            else:
                return await self._hybrid_planning(formalization_result, model_name=model_name)
                
        except Exception as e:
            proof_logger.log_error(e, "proof planning")
            raise
    
    async def _neuro_symbolic_planning(self, formalization_result: FormalizationResult, model_name: Optional[str] = None) -> PlanningResult:
        """Neuro-symbolic planning using LLM + mathematical knowledge"""
        # Resolve target model name for metadata logging
        target_model = model_name if model_name else (self.config.model_name if self.config.model_name else "default-model")
        ai_logger.log_model_call(
            target_model,
            len(formalization_result.lean_skeleton.split()),
            0
        )
        
        # Create prompt for LLM-based planning
        self.logger.info("Step 2.1: Creating planning prompt for neuro-symbolic strategy")
        prompt = self._create_planning_prompt(formalization_result)
        
        # Use LLM to generate subgoals
        self.logger.info("Step 2.2: Invoking LLM for goal decomposition")
        try:
            response_text = await self.llm_formalizer.complete(
                prompt,
                system_prompt=PLANNER_SYSTEM_PROMPT,
                model_name=model_name,
            )
        except Exception as exc:
            raise RuntimeError(f"Proof Planner LLM failed: {exc}") from exc
        self.logger.info("Step 2.3: Goal decomposition LLM response received")
        
        # Parse LLM response into structured subgoals
        subgoals = self._parse_subgoals(
            response_text,
            fallback_statement=formalization_result.lean_skeleton,
        )
        cap = self._subgoal_cap()
        if _SCHEMA_HEADER.search(response_text) and len(subgoals) > cap:
            response_text, subgoals = await self._merge_oversized_plan(
                prompt, response_text, subgoals, cap, formalization_result, model_name
            )
        dependencies = self._analyze_dependencies(subgoals)
        if _SCHEMA_HEADER.search(response_text):
            confidence = 0.85
            ai_logger.info(
                f"Planner decomposed the root theorem into {len(subgoals)} schema subgoals"
            )
        else:
            confidence = 0.5
            ai_logger.info(
                "Planner reply did not follow the SG schema; the root theorem is used as "
                f"one subgoal. Reply starts: {response_text[:400]!r}"
            )
        
        result = PlanningResult(
            subgoals=subgoals,
            strategy=PlanningStrategy.NEURO_SYMBOLIC,
            confidence=confidence,
            dependencies=dependencies,
            estimated_complexity=len(subgoals)
        )
        
        proof_logger.log_decomposition(
            [sg["statement"] for sg in subgoals],
            "neuro-symbolic"
        )
        self.logger.info(f"Step 2.4: Neuro-symbolic planning complete ({len(subgoals)} subgoals, {len(dependencies)} dependencies)")
        
        return result
    
    def _subgoal_cap(self) -> int:
        """Largest decomposition the planner may return (``QEDAI_MAX_SUBGOALS``)."""
        try:
            return max(1, int(getattr(self.config, "max_subgoals", 6) or 6))
        except (TypeError, ValueError):
            return 6

    async def _merge_oversized_plan(
        self,
        prompt: str,
        response_text: str,
        subgoals: List[Dict[str, Any]],
        cap: int,
        formalization_result: FormalizationResult,
        model_name: Optional[str],
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Plan-level repair: ask once for a coarser decomposition.

        Convergence needs every subgoal proved, so a thirteen-step plan for an
        AIME problem (the average in run 11881) is a plan that can never close.
        The original plan is kept when the model does not comply.
        """
        self.logger.info(
            "Planner returned %d subgoals; asking for at most %d", len(subgoals), cap
        )
        merge_prompt = (
            f"{prompt}\n\nYour previous plan listed {len(subgoals)} subgoals, which is too "
            f"many. Merge them into at most {cap} substantial subgoals (each a real lemma, "
            "not a bookkeeping step), in the same schema."
        )
        try:
            retry_text = await self.llm_formalizer.complete(
                merge_prompt, system_prompt=PLANNER_SYSTEM_PROMPT, model_name=model_name
            )
        except Exception as exc:
            self.logger.warning(
                "Planner merge request failed (%s); keeping the %d-subgoal plan", exc, len(subgoals)
            )
            return response_text, subgoals
        retry = self._parse_subgoals(
            retry_text, fallback_statement=formalization_result.lean_skeleton
        )
        if _SCHEMA_HEADER.search(retry_text) and 1 <= len(retry) <= cap:
            self.logger.info("Planner merged the plan into %d subgoals", len(retry))
            return retry_text, retry
        self.logger.warning(
            "Planner merge did not yield at most %d subgoals; keeping the %d-subgoal plan",
            cap, len(subgoals),
        )
        return response_text, subgoals

    async def repair_subgoals(
        self,
        formalization_result: FormalizationResult,
        failures: Dict[int, Tuple[str, str]],
        subgoals: Dict[int, Dict[str, Any]],
        model_name: Optional[str] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """Plan-level repair: restate subgoals Lean rejected at their first check.

        ``failures`` maps a subgoal id to ``(lean message, theorem line tried)``.
        One model call restates all of them in the SG schema; the result maps
        each id to its new ``formal_statement``, ``hypotheses`` and
        ``natural_language``.  Unchanged or unparseable answers are dropped.
        Run 11883: 30 of 83 subgoal searches died at this first check.
        """
        if not failures:
            return {}
        blocks: List[str] = []
        for subgoal_id in sorted(failures):
            item = subgoals.get(subgoal_id, {})
            message, header = failures[subgoal_id]
            hypotheses = [str(h) for h in (item.get("hypotheses") or []) if str(h).strip()]
            blocks.append(
                f"SG{subgoal_id + 1}:\n"
                f"NL: {item.get('natural_language') or item.get('nl_description') or ''}\n"
                f"LEAN: {item.get('formal_statement') or item.get('statement') or ''}\n"
                f"HYPOTHESES: {' '.join(hypotheses) if hypotheses else 'none'}\n"
                f"Lean checked: {header}\n"
                f"Lean error: {message}"
            )
        prompt = f"""
            Root Lean 4 problem:

            {formalization_result.lean_skeleton}

            Lean rejected the following subgoals of your plan before any proof was
            attempted. For each one return a corrected block in the SG schema with
            the same SG number (NL, LEAN, HYPOTHESES, DEPENDS: unchanged, DIFFICULTY).
            Fix what the error names: every identifier in LEAN must be bound by the
            root theorem or declared with its type in HYPOTHESES as typed binders
            such as (p q : ℝ); LEAN is a single Lean 4 proposition over those
            variables, with no `let`, no `theorem` keyword and no proof; use Lean 4
            Mathlib syntax only (`∑ i ∈ s, f i`, `fun x => e`, `Nat.succ`).

            {chr(10).join(blocks)}
        """
        try:
            text = await self.llm_formalizer.complete(
                prompt, system_prompt=PLANNER_SYSTEM_PROMPT, model_name=model_name
            )
        except Exception as exc:
            self.logger.warning("Planner subgoal repair failed: %s", exc)
            return {}
        repaired: Dict[int, Dict[str, Any]] = {}
        for parsed in self._parse_subgoals(text, fallback_statement=""):
            external = parsed.get("external_id")
            if external is None:
                continue
            subgoal_id = int(external) - 1
            if subgoal_id not in failures:
                continue
            original = subgoals.get(subgoal_id, {})
            formal = str(parsed.get("formal_statement") or "").strip()
            hypotheses = [str(h) for h in parsed.get("hypotheses") or []]
            if not formal or formal == "True":
                continue
            same_statement = formal == str(original.get("formal_statement") or "").strip()
            same_hypotheses = hypotheses == [str(h) for h in (original.get("hypotheses") or [])]
            if same_statement and same_hypotheses:
                continue
            repaired[subgoal_id] = {
                "formal_statement": formal,
                "hypotheses": hypotheses,
                "natural_language": str(parsed.get("natural_language") or "").strip(),
            }
        self.logger.info(
            "Planner repaired %d of %d Lean-rejected subgoals", len(repaired), len(failures)
        )
        return repaired

    def _heuristic_planning(self, formalization_result: FormalizationResult) -> PlanningResult:
        """Heuristic-based planning using mathematical patterns"""
        self.logger.info("Step 2.1: Executing heuristic planning strategy")
        # Extract mathematical patterns from the formalization
        patterns = self._extract_mathematical_patterns(formalization_result.lean_skeleton)
        
        # Generate subgoals based on patterns
        subgoals = []
        for i, pattern in enumerate(patterns):
            subgoals.append({
                "id": i,
                "statement": f"Subgoal {i+1}: {pattern['description']}",
                "type": pattern["type"],
                "complexity": pattern["complexity"],
                "dependencies": []
            })
        
        dependencies = self._generate_heuristic_dependencies(subgoals)
        
        return PlanningResult(
            subgoals=subgoals,
            strategy=PlanningStrategy.HEURISTIC,
            confidence=0.7,
            dependencies=dependencies,
            estimated_complexity=len(subgoals)
        )
    
    def _mathlib_graph_planning(self, formalization_result: FormalizationResult) -> PlanningResult:
        """Planning based on Mathlib dependency graph"""
        # Analyze required mathematical concepts
        required_concepts = self._analyze_required_concepts(formalization_result.lean_skeleton)
        
        # Find relevant subgraphs in Mathlib
        subgoals = []
        for concept in required_concepts:
            if concept in self.mathlib_graph:
                # Find dependencies
                dependencies = list(self.mathlib_graph.predecessors(concept))
                subgoals.append({
                    "id": len(subgoals),
                    "statement": f"Prove {concept} properties",
                    "required_concepts": dependencies,
                    "type": "mathlib_dependency"
                })
        
        return PlanningResult(
            subgoals=subgoals,
            strategy=PlanningStrategy.MATHLIB_GRAPH,
            confidence=0.8,
            dependencies=[],
            estimated_complexity=len(subgoals)
        )
    
    async def _hybrid_planning(self, formalization_result: FormalizationResult, model_name: Optional[str] = None) -> PlanningResult:
        """Combine multiple planning strategies"""
        self.logger.info("Step 2.1: Executing hybrid planning strategy (combining multiple methods)")
        # Run multiple strategies and combine results
        strategies = [
            await self._neuro_symbolic_planning(formalization_result, model_name=model_name),
            self._heuristic_planning(formalization_result),
            self._mathlib_graph_planning(formalization_result)
        ]
        self.logger.info("Step 2.2: Merging results from multiple strategies")
        
        # Merge and deduplicate subgoals
        all_subgoals = []
        for strategy_result in strategies:
            all_subgoals.extend(strategy_result.subgoals)
        
        # Remove duplicates and merge similar subgoals
        merged_subgoals = self._merge_similar_subgoals(all_subgoals)
        
        # Calculate overall confidence as weighted average
        total_confidence = sum(sr.confidence for sr in strategies)
        avg_confidence = total_confidence / len(strategies)
        
        return PlanningResult(
            subgoals=merged_subgoals,
            strategy=PlanningStrategy.HYBRID,
            confidence=avg_confidence,
            dependencies=[],
            estimated_complexity=len(merged_subgoals)
        )
    
    def _create_planning_prompt(self, formalization_result: FormalizationResult) -> str:
        """Request the paper's paired natural-language/formal subgoal contract."""

        cap = self._subgoal_cap()
        return f"""
            You are an expert in mathematical proof planning and Lean 4 theorem proving.

            Root Lean 4 problem:

            {formalization_result.lean_skeleton}

            Decompose the root theorem into paired natural-language and Lean 4
            subgoals. Use at most {cap} subgoals: prefer a few substantial lemmas
            over many bookkeeping steps. Return only repeated blocks in this exact schema:

            SG1:
            NL: <faithful natural-language obligation>
            LEAN: <the Lean 4 proposition only, over the root theorem's variables and hypotheses; no theorem keyword, no binders>
            HYPOTHESES: <extra typed binders this subgoal needs beyond the root theorem's, e.g. (k : ℕ) (hk : 0 < k); or none. Never bare names, never SG identifiers>
            DEPENDS: <comma-separated SG identifiers, or none>
            DIFFICULTY: <integer from 1 to 5>

            Every LEAN field must correspond to its NL field. Dependencies must
            refer only to earlier SG identifiers and must be acyclic. Preserve
            the variables, hypotheses, namespaces, and semantics of the root
            theorem. Every identifier used in a LEAN field must be bound by the
            root theorem or declared with its type in HYPOTHESES. Use Lean 4
            Mathlib syntax only: `∑ i ∈ Finset.range n, f i` (never `∑ i in s`),
            `fun x => e` (never `λ x, e`), `Nat.succ` (never `nat.succ`). Do not
            include proof terms, sorry, admit, or commentary outside the schema.
        """

    def _parse_subgoals(
        self,
        llm_response: str,
        fallback_statement: str = "",
    ) -> List[Dict[str, Any]]:
        """Parse paired ``(NL, Lean)`` subgoals and normalize dependency IDs.

        The tagged schema is preferred. A numbered-list fallback remains for
        older model responses. Returned IDs and dependencies are zero-based
        before the package reaches PGTM.
        """

        header_pattern = re.compile(
            r"^(?:#{1,6}\s*)?(?:SG|subgoal)\s*(\d+)\s*[:.)-]?\s*(.*)$",
            re.IGNORECASE,
        )
        numbered_pattern = re.compile(r"^(\d+)[.)]\s+(.+)$")
        field_pattern = re.compile(
            r"^(?:[-*]\s*)?"
            r"(natural(?:[- ]language)?|nl|description|lean(?:\s+statement)?|"
            r"formal(?:\s+statement)?|statement|goal|hypotheses?|context|"
            r"depends?|dependencies|depends\s+on|difficulty|complexity)\s*:\s*(.*)$",
            re.IGNORECASE,
        )

        raw_blocks: List[Dict[str, Any]] = []
        current: Optional[Dict[str, Any]] = None
        active_field: Optional[str] = None

        def begin(external_id: int, heading: str = "") -> Dict[str, Any]:
            block = {
                "external_id": external_id,
                "heading": heading.strip().strip("`"),
                "natural_language": "",
                "formal_statement": "",
                "hypotheses_text": "",
                "dependencies_text": "",
                "complexity": 3,
            }
            raw_blocks.append(block)
            return block

        def append_field(block: Dict[str, Any], field: str, value: str) -> None:
            value = value.strip().strip("`")
            if not value:
                return
            previous = str(block.get(field, "")).strip()
            block[field] = f"{previous}\n{value}".strip() if previous else value

        for raw_line in str(llm_response or "").splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("```"):
                continue
            if stripped.lower().strip("# :") in {
                "solution",
                "proof plan",
                "subgoals",
            }:
                continue

            header = header_pattern.match(stripped)
            if header:
                current = begin(int(header.group(1)), header.group(2))
                active_field = None
                continue

            numbered = numbered_pattern.match(stripped)
            if numbered:
                current = begin(int(numbered.group(1)), numbered.group(2))
                active_field = None
                continue

            if current is None and stripped.startswith(
                ("lemma ", "theorem ", "def ", "example ")
            ):
                current = begin(len(raw_blocks) + 1)
                append_field(current, "formal_statement", stripped)
                active_field = "formal_statement"
                continue

            if current is None:
                continue

            field_match = field_pattern.match(stripped)
            if field_match:
                label = re.sub(r"[-\s]+", " ", field_match.group(1).lower()).strip()
                value = field_match.group(2)
                if label in {"natural language", "natural", "nl", "description"}:
                    active_field = "natural_language"
                    append_field(current, active_field, value)
                elif label in {
                    "lean",
                    "lean statement",
                    "formal",
                    "formal statement",
                    "statement",
                    "goal",
                }:
                    active_field = "formal_statement"
                    append_field(current, active_field, value)
                elif label in {"hypothesis", "hypotheses", "context"}:
                    active_field = "hypotheses_text"
                    append_field(current, active_field, value)
                elif label in {"depend", "depends", "dependencies", "depends on"}:
                    active_field = "dependencies_text"
                    append_field(current, active_field, value)
                else:
                    values = re.findall(r"\d+", value)
                    if values:
                        current["complexity"] = max(1, min(5, int(values[0])))
                    active_field = None
                continue

            if active_field:
                append_field(current, active_field, stripped)
            elif stripped.startswith(("lemma ", "theorem ", "def ", "example ")):
                append_field(current, "formal_statement", stripped)
                active_field = "formal_statement"
            elif not current["heading"]:
                current["heading"] = stripped.strip("`")

        if not raw_blocks:
            formal = str(fallback_statement or "").strip() or "True"
            return [{
                "id": 0,
                "statement": formal,
                "formal_statement": formal,
                "natural_language": "Prove the root theorem.",
                "nl_description": "Prove the root theorem.",
                "hypotheses": [],
                "dependencies": [],
                "complexity": 3,
                "difficulty": 0.6,
            }]

        external_to_internal = {
            int(block["external_id"]): index
            for index, block in enumerate(raw_blocks)
        }
        subgoals: List[Dict[str, Any]] = []
        for index, block in enumerate(raw_blocks):
            formal = str(block["formal_statement"] or block["heading"] or "").strip()
            natural = str(block["natural_language"] or block["heading"] or formal).strip()
            if not formal:
                formal = str(fallback_statement or "True").strip()

            dependencies: List[int] = []
            dependency_tokens = re.findall(
                r"(?:SG|subgoal)?\s*(\d+)",
                str(block["dependencies_text"]),
                flags=re.IGNORECASE,
            )
            for token in dependency_tokens:
                external = int(token)
                if external in external_to_internal:
                    dependency = external_to_internal[external]
                elif 0 <= external < len(raw_blocks):
                    dependency = external
                elif 1 <= external <= len(raw_blocks):
                    dependency = external - 1
                else:
                    continue
                if dependency != index and dependency not in dependencies:
                    dependencies.append(dependency)

            hypotheses_text = str(block["hypotheses_text"] or "").strip()
            hypotheses = [] if hypotheses_text.lower() in {"", "none", "n/a"} else [
                item.strip()
                for item in re.split(r"[;,\n]", hypotheses_text)
                if item.strip()
            ]
            complexity = int(block["complexity"])
            subgoals.append({
                "id": index,
                "external_id": int(block["external_id"]),
                "statement": formal,
                "formal_statement": formal,
                "natural_language": natural,
                "nl_description": natural,
                "hypotheses": hypotheses,
                "dependencies": dependencies,
                "complexity": complexity,
                "difficulty": complexity / 5.0,
            })

        return subgoals

    def _analyze_dependencies(self, subgoals: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
        """Analyze dependencies between subgoals (supports Lean-style names)."""
        dependencies = []
        for i, subgoal in enumerate(subgoals):
            for dep in subgoal.get("dependencies", []):
                dep_id = None
                if isinstance(dep, int):
                    dep_id = dep
                elif isinstance(dep, str):
                    # Try to match SG numbers
                    nums = re.findall(r'\d+', dep)
                    if nums:
                        external_id = int(nums[0])
                        dep_id = external_id - 1 if external_id > 0 else external_id

                if dep_id is not None and 0 <= dep_id < len(subgoals) and dep_id != i:
                    dependencies.append((dep_id, i))

        return dependencies
    
    def _extract_mathematical_patterns(self, lean_code: str) -> List[Dict[str, Any]]:
        """Extract mathematical patterns from Lean code"""
        patterns = []
        
        # Simple pattern matching for mathematical structures
        if "group" in lean_code.lower():
            patterns.append({
                "type": "group_theory",
                "description": "Group theory properties and operations",
                "complexity": 3
            })
        
        if "ring" in lean_code.lower():
            patterns.append({
                "type": "ring_theory", 
                "description": "Ring structure and properties",
                "complexity": 4
            })
        
        if "topology" in lean_code.lower():
            patterns.append({
                "type": "topology",
                "description": "Topological space properties",
                "complexity": 4
            })
        
        if "analysis" in lean_code.lower():
            patterns.append({
                "type": "analysis",
                "description": "Analytical properties and limits",
                "complexity": 5
            })
        
        return patterns
    
    def _generate_heuristic_dependencies(self, subgoals: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
        """Generate dependencies based on heuristic rules"""
        dependencies = []
        
        # Sort by complexity and create dependencies
        sorted_subgoals = sorted(subgoals, key=lambda x: x["complexity"])
        
        for i in range(1, len(sorted_subgoals)):
            dependencies.append((i-1, i))
        
        return dependencies
    
    def _analyze_required_concepts(self, lean_code: str) -> List[str]:
        """Analyze which mathematical concepts are required"""
        concepts = []
        
        # Map Lean keywords to mathematical concepts
        concept_map = {
            "Group": "group_theory",
            "Ring": "ring_theory", 
            "Field": "field_theory",
            "TopologicalSpace": "topology",
            "Continuous": "analysis",
            "Limit": "calculus"
        }
        
        for keyword, concept in concept_map.items():
            if keyword in lean_code:
                concepts.append(concept)
        
        return list(set(concepts))  # Remove duplicates
    
    def _merge_similar_subgoals(self, subgoals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge similar subgoals to avoid redundancy"""
        if not subgoals:
            return []
        
        merged = [subgoals[0]]
        
        for subgoal in subgoals[1:]:
            # Check if similar to any existing subgoal
            is_similar = False
            for existing in merged:
                if self._are_subgoals_similar(subgoal, existing):
                    # Merge the subgoals
                    existing["statement"] += f" AND {subgoal['statement']}"
                    is_similar = True
                    break
            
            if not is_similar:
                merged.append(subgoal)
        
        return merged
    
    def _are_subgoals_similar(self, sg1: Dict[str, Any], sg2: Dict[str, Any]) -> bool:
        """Check if two subgoals are similar enough to merge"""
        # Simple similarity check based on statement content
        stmt1 = sg1.get("statement", "").lower()
        stmt2 = sg2.get("statement", "").lower()
        
        # Check for common keywords
        keywords1 = set(stmt1.split())
        keywords2 = set(stmt2.split())
        
        common_keywords = keywords1.intersection(keywords2)
        total_keywords = len(keywords1.union(keywords2))
        
        if total_keywords == 0:
            return False
        
        similarity = len(common_keywords) / total_keywords
        return similarity > 0.5  # 50% overlap threshold

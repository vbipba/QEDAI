"""
Step 2: Proof Planning

Decomposes the root theorem T = (N, F) into paired subgoals:
G = {g1, ..., gm}, where gi = (Si, Si′)
- Si: natural-language subgoal
- Si′: corresponding Lean4 proof-state subgoal

Input: Autoformalization result (N, F)
Output: Decomposed subgoals with natural-language and formal representations

This step is critical for parallel proof search - good decomposition
enables efficient parallel exploration and tactic allocation.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum

from ..planner.proof_planner import ProofPlanner, PlanningResult as BasePlanningResult


class PlanningStrategy(str, Enum):
    """Strategies for decomposing proofs"""
    DIRECT = "direct"           # Atomic proof, no decomposition
    LINEAR = "linear"           # Sequential subgoals
    TREE = "tree"               # Hierarchical subgoals
    PARALLEL = "parallel"       # Independent subgoals
    HYBRID = "hybrid"           # Mix of strategies


@dataclass
class Subgoal:
    """Represents a single subgoal in the proof decomposition"""
    # Identifiers
    id: int
    parent_goal_id: Optional[int] = None
    
    # Content
    formal_statement: str = ""      # Lean4 formal proof goal
    natural_language: str = ""      # Natural language description
    statement: str = ""             # Full statement
    hypotheses: List[str] = field(default_factory=list)
    
    # Dependencies and relationships
    dependencies: List[int] = field(default_factory=list)  # IDs of subgoals this depends on
    dependent_subgoals: List[int] = field(default_factory=list)  # IDs of subgoals depending on this
    
    # Metadata
    priority: int = 0               # Lower = higher priority
    estimated_difficulty: float = 0.5  # [0, 1] estimate
    estimated_tactic_count: int = 0    # Expected tactic applications


@dataclass
class ProofPlanningResult:
    """Result from proof planning step"""
    # Output
    subgoals: List[Subgoal]
    subgoal_dicts: List[Dict[str, Any]]  # For compatibility with downstream steps
    
    # Metadata
    strategy: Any  # Strategy enum from original planner
    planning_time: float = 0.0
    
    # Quality metrics
    confidence: float = 0.0
    estimated_complexity: float = 0.0
    total_estimated_difficulty: float = 0.0
    max_dependency_depth: int = 0  # Longest dependency chain
    
    # Status
    success: bool = True
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


class ProofPlanningStep:
    """
    Step 2: Proof Planning
    
    Decomposes formalized theorem into paired natural-language/formal subgoals.
    Creates a dependency graph to enable optimal parallel proof search.
    
    Key responsibilities:
    - Analyze theorem structure
    - Identify key lemmas and intermediate goals
    - Generate natural language descriptions for each subgoal
    - Compute dependency relationships
    - Estimate complexity and difficulty
    """
    
    def __init__(self, proof_planner: ProofPlanner):
        """
        Initialize Proof Planning Step.
        
        Args:
            proof_planner: Base proof planner instance
        """
        self.planner = proof_planner
        self.logger = logging.getLogger(__name__)
    
    async def plan_proof(self, autoformalize_result, model_name: Optional[str] = None) -> ProofPlanningResult:
        """
        Plan and decompose a proof into subgoals.
        
        Args:
            autoformalize_result: Result from autoformalization step
            model_name: Optional custom model name to use
            
        Returns:
            ProofPlanningResult with subgoals and strategy
        """
        start_time = time.time()
        
        self.logger.info(
            f"[STEP 2] Proof Planning: decomposing {autoformalize_result.formal_statement[:60].strip()}..."
        )
        
        try:
            # Use the base proof planner
            base_result: BasePlanningResult = await self.planner.plan_proof(autoformalize_result, model_name=model_name)
            
            planning_time = time.time() - start_time
            
            # Transform subgoals into structured Subgoal objects
            subgoal_objects, subgoal_dicts = self._structure_subgoals(base_result.subgoals)
            
            # Analyze dependency structure
            max_depth = self._analyze_dependency_graph(subgoal_objects)
            
            # Compute total complexity
            total_difficulty = sum(sg.estimated_difficulty for sg in subgoal_objects) if subgoal_objects else 0.0
            
            # Log planning results
            strategy_name = getattr(base_result.strategy, 'value', str(base_result.strategy))
            self.logger.info(
                f"[STEP 2] Proof Planning successful: "
                f"{len(subgoal_objects)} subgoals, "
                f"strategy={strategy_name}, "
                f"confidence={base_result.confidence:.3f}, "
                f"max_depth={max_depth}, "
                f"time={planning_time:.2f}s"
            )
            
            # Check for potential issues
            warnings = []
            if len(subgoal_objects) == 0:
                warnings.append("No subgoals generated - proof may be atomic or strategy-specific")
            if base_result.confidence < 0.6:
                warnings.append(f"Low confidence score: {base_result.confidence:.3f}")
            if max_depth > 5:
                warnings.append(f"Deep dependency chain: {max_depth} levels")
            
            return ProofPlanningResult(
                subgoals=subgoal_objects,
                subgoal_dicts=subgoal_dicts,
                strategy=base_result.strategy,
                planning_time=planning_time,
                confidence=base_result.confidence,
                estimated_complexity=base_result.estimated_complexity,
                total_estimated_difficulty=total_difficulty,
                max_dependency_depth=max_depth,
                success=True,
                warnings=warnings
            )
            
        except Exception as e:
            planning_time = time.time() - start_time
            self.logger.error(
                f"[STEP 2] Proof Planning error after {planning_time:.2f}s: {str(e)}"
            )
            return ProofPlanningResult(
                subgoals=[],
                subgoal_dicts=[],
                strategy=None,
                planning_time=planning_time,
                confidence=0.0,
                estimated_complexity=0.0,
                success=False,
                error_message=str(e)
            )
    
    def _structure_subgoals(self, base_subgoals: List[Dict]) -> tuple[List[Subgoal], List[Dict]]:
        """
        Structure raw subgoals into Subgoal objects with metadata.
        
        Args:
            base_subgoals: Subgoals from base planner
            
        Returns:
            Tuple of (Subgoal objects, dictionary representations)
        """
        subgoal_objects = []
        subgoal_dicts = []
        
        for i, base_sg in enumerate(base_subgoals):
            # Create structured subgoal
            subgoal = Subgoal(
                id=i,
                parent_goal_id=base_sg.get("parent_goal", None),
                formal_statement=(
                    base_sg.get("formal_statement")
                    or base_sg.get("statement", "")
                ),
                natural_language=(
                    base_sg.get("natural_language")
                    or base_sg.get("nl_description")
                    or base_sg.get("statement", "")
                ),
                statement=(
                    base_sg.get("formal_statement")
                    or base_sg.get("statement", "")
                ),
                hypotheses=list(base_sg.get("hypotheses", [])),
                dependencies=base_sg.get("dependencies", []),
                priority=i,
                estimated_difficulty=base_sg.get(
                    "difficulty",
                    min(1.0, max(0.0, float(base_sg.get("complexity", 3))) / 5.0),
                ),
                estimated_tactic_count=base_sg.get("tactic_count", 0)
            )
            subgoal_objects.append(subgoal)
            
            # Create dict representation for downstream steps
            subgoal_dict = {
                "id": i,
                "subgoal_id": i,
                "statement": subgoal.statement,
                "formal_statement": subgoal.formal_statement,
                "natural_language": subgoal.natural_language,
                "hypotheses": subgoal.hypotheses,
                "parent_goal": subgoal.parent_goal_id,
                "dependencies": subgoal.dependencies,
                "priority": subgoal.priority,
                "estimated_difficulty": subgoal.estimated_difficulty,
                "estimated_tactic_count": subgoal.estimated_tactic_count,
            }
            subgoal_dicts.append(subgoal_dict)
        
        return subgoal_objects, subgoal_dicts
    
    def _analyze_dependency_graph(self, subgoals: List[Subgoal]) -> int:
        """
        Analyze the dependency graph to compute structural properties.
        
        Args:
            subgoals: List of Subgoal objects
            
        Returns:
            Maximum dependency depth
        """
        if not subgoals:
            return 0
        
        # Build adjacency structure
        dependency_graph = {sg.id: sg.dependencies for sg in subgoals}
        
        # Compute max depth using DFS
        max_depth = 0
        for start_id in dependency_graph:
            depth = self._compute_depth(start_id, dependency_graph, set())
            max_depth = max(max_depth, depth)
        
        return max_depth
    
    def _compute_depth(self, node_id: int, graph: Dict, visited: set) -> int:
        """
        Compute dependency depth for a single node.
        
        Args:
            node_id: Node to analyze
            graph: Dependency graph
            visited: Set of visited nodes (for cycle detection)
            
        Returns:
            Depth of node in dependency graph
        """
        if node_id in visited:
            return 0  # Cycle detected
        
        visited.add(node_id)
        
        if node_id not in graph or not graph[node_id]:
            return 0  # Leaf node
        
        max_dep_depth = 0
        for dep_id in graph[node_id]:
            dep_depth = self._compute_depth(dep_id, graph, visited.copy())
            max_dep_depth = max(max_dep_depth, dep_depth)
        
        return max_dep_depth + 1

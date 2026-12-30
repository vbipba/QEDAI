from fastapi import APIRouter, HTTPException, Request, Depends
from pydantic import BaseModel
import logging
import re
from typing import Optional, List, Dict, Any
from backend.src.core.qedai_orchestrator import QEDAIOrchestrator
from backend.src.utils.config import AIConfig

router = APIRouter(
    prefix="/api/solver",
    tags=["solver"]
)

logger = logging.getLogger("backend.solver")

class ProofRequest(BaseModel):
    problem: str

class CompileRequest(BaseModel):
    code: str

# Dependency provider function
def get_qedai_system():
    from backend.main import get_system
    return get_system()

@router.post("/solve")
async def solve_problem(request: Request, model_name: Optional[str] = None, system: QEDAIOrchestrator = Depends(get_qedai_system)):
    # Get the body as text since the previous implementation used request.body()
    problem_text = await request.body()
    if not problem_text:
        return {"status": "failed", "formalization": "", "steps": [], "error": "No problem provided in the request."}
    
    try:
        problem_text = problem_text.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="Invalid UTF-8 encoding")

    logger.info(f"Received proof request: {problem_text[:50]}... (Selected model: {model_name})")
    
    try:
        logger.info("Starting system.solve_problem")
        result = await system.solve_problem(problem_text, model_name=model_name)
        logger.info(f"Completed system.solve_problem with status: {'success' if result.success else 'failed'}")
        
        return {
            "status": "success" if result.success else "failed",
            # The editor must receive the exact source that crossed the Lean
            # trust boundary, not the unproved autoformalization skeleton.
            "formalization": (
                result.lean_proof
                if result.success
                else (result.lean_proof or result.formalized_code)
            ),
            "formalized_statement": result.formalized_code,
            "steps": result.proof_steps,
            "error": result.error_message,
            # Raw Lean compiler output from the last failed verification attempt.
            # Populated when success=False so the UI can show real compiler errors.
            "lean_output": result.lean_output or "",
            # The last attempted proof code (useful for debugging when no proof was found)
            "lean_proof": result.lean_proof or "",
            "components_used": result.components_used,
            "iterations": result.iterations,
            "strategy": result.strategy,
        }
    except Exception as e:
        logger.error(f"Error in solve_problem: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def _analyze_lean_code(lean_code: str) -> Dict[str, Any]:
    """Static analysis of Lean code without running the compiler."""
    lines = lean_code.split("\n")
    total_lines = len(lines)

    # Imports
    imports: List[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("import "):
            imports.append(stripped[len("import "):].strip())

    # Theorems and definitions
    theorem_count = sum(1 for l in lines if re.match(r'^\s*(theorem|lemma|proposition)\s', l))
    def_count = sum(1 for l in lines if re.match(r'^\s*(def|noncomputable def|abbrev|structure|class|instance)\s', l))

    # Sorry occurrences
    sorry_occurrences: List[Dict[str, Any]] = []
    for i, line in enumerate(lines, start=1):
        if re.search(r'\bsorry\b', line):
            # Grab the name of the surrounding declaration
            decl_name = None
            for j in range(i - 2, max(i - 30, -1), -1):
                m = re.match(r'^\s*(?:theorem|lemma|def|noncomputable def|proposition)\s+(\w+)', lines[j])
                if m:
                    decl_name = m.group(1)
                    break
            sorry_occurrences.append({
                "line": i,
                "declaration": decl_name or "(unknown)",
                "snippet": line.strip()[:80]
            })

    # Tactics used (simple heuristic)
    tactic_keywords = ["apply", "exact", "rewrite", "rw", "simp", "ring", "norm_num",
                       "induction", "cases", "intro", "intros", "constructor",
                       "refine", "use", "have", "obtain", "rcases", "linarith",
                       "omega", "decide", "tauto", "aesop", "trivial", "assumption"]
    tactics_found: List[str] = []
    for line in lines:
        stripped = line.strip()
        for tac in tactic_keywords:
            if re.match(rf'^{tac}\b', stripped) and tac not in tactics_found:
                tactics_found.append(tac)

    return {
        "total_lines": total_lines,
        "imports": imports,
        "theorem_count": theorem_count,
        "definition_count": def_count,
        "sorry_occurrences": sorry_occurrences,
        "tactics_found": tactics_found,
    }


@router.post("/compile")
async def compile_lean_code(body: CompileRequest, system: QEDAIOrchestrator = Depends(get_qedai_system)):
    """
    Compile and verify Lean 4 code.

    Returns a rich payload consumed by the Lean Info View:
      - status / errors / warnings / sorry_usage
      - import resolution
      - proof statistics (lines, theorems, defs, tactics)
      - raw compiler output
      - compile_time
    """
    lean_code = body.code
    if not lean_code or not lean_code.strip():
        raise HTTPException(status_code=400, detail="code must not be empty")

    logger.info("Compile request received (%d chars)", len(lean_code))

    # --- Static analysis (instant, no subprocess) ---
    analysis = _analyze_lean_code(lean_code)

    # --- Run verifier via the orchestrator's shared lean_verifier instance ---
    import time
    t0 = time.monotonic()
    result = await system.lean_verifier.verify_proof(lean_code, timeout=300)
    compile_time = round(time.monotonic() - t0, 2)

    # --- Build import resolution status ---
    raw_output = result.lean_output or ""
    resolved_imports: List[Dict[str, str]] = []
    for imp in analysis["imports"]:
        # If the import name appears in an error/warning line, flag it
        failed = any(
            imp.replace(".", "/") in line or imp in line
            for line in raw_output.split("\n")
            if "error" in line.lower() or "does not exist" in line.lower()
        )
        resolved_imports.append({"name": imp, "status": "error" if failed else "ok"})

    # --- Enrich sorry list with compiler confirmation ---
    sorry_list = analysis["sorry_occurrences"]
    # Also capture any warning lines about sorry from the compiler
    compiler_sorry_warnings = [
        line.strip() for line in raw_output.split("\n")
        if "sorry" in line.lower() and "warning" in line.lower()
    ]

    return {
        "status": "success" if result.success else "failed",
        "compile_time": compile_time,
        "errors": result.errors,
        "warnings": result.warnings,
        "sorry_usage": {
            "count": len(sorry_list),
            "occurrences": sorry_list,
            "compiler_warnings": compiler_sorry_warnings,
        },
        "imports": resolved_imports,
        "statistics": {
            "total_lines": analysis["total_lines"],
            "theorem_count": analysis["theorem_count"],
            "definition_count": analysis["definition_count"],
            "tactics_found": analysis["tactics_found"],
        },
        "raw_output": raw_output,
    }

from fastapi import APIRouter, HTTPException, Request
import logging
from backend.evaluator.leanInteract import leanEval

router = APIRouter(
    prefix="/api/lean4",
    tags=["lean"]
)

logger = logging.getLogger("backend.evaluator")

@router.post("/evaluate")
@router.post("/", name="create_item")
async def evaluate_lean(lean_code: str):
    """
    Evaluates Lean 4 code and returns the results.
    """
    logger.info(f"Evaluating Lean 4 code (create_item)...")
    try:
        # Assuming leanEval is a synchronous function that handles the interaction
        result = leanEval(lean_code=lean_code)
        logger.info("Lean 4 evaluation complete.")
        return result
    except Exception as e:
        logger.error(f"Error in evaluate_lean: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

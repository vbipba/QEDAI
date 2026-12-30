import os
import sys
import logging
import asyncio
import shutil
from pathlib import Path

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

# Add the project root to sys.path to allow absolute imports
root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_path not in sys.path:
    sys.path.append(root_path)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
import uvicorn

from backend.src.utils.logger import setup_logger
from backend.src.core.qedai_orchestrator import QEDAIOrchestrator
from backend.src.utils.config import AIConfig

# Load environment variables
load_dotenv()

# Setup logging
logger = setup_logger("backend", 
                      level=os.getenv("LOG_LEVEL", "INFO"), 
                      log_file="logs/backend.log")

# Global instances
_system_instance = None

PIPELINE_SEQUENCE = [
    "LLM autoformalization",
    "Proof Planner",
    "PGTM",
    "DPPS",
    "Convergence Matcher",
    "Global Pareto Frontier",
    "Strict Lean4 verification",
    "SERA-VGP repair loop",
]

def get_system():
    global _system_instance
    if _system_instance is None:
        logger.info("Initializing QEDAI Orchestrator system...")
        config = AIConfig.from_env()
        _system_instance = QEDAIOrchestrator(config)
        logger.info("QEDAI Orchestrator system initialized.")
    return _system_instance

app = FastAPI(title="QEDAI Backend API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import and include routers
from backend.api.solver import router as solver_router
from backend.api.evaluator import router as evaluator_router
from backend.api.llm import router as llm_router
from backend.api.models import router as models_router

# Include routers
app.include_router(solver_router)
app.include_router(evaluator_router)
app.include_router(llm_router)
app.include_router(models_router)

@app.get("/")
async def root():
    return {"message": "QEDAI Backend API is running"}

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "orchestrator": "QEDAIOrchestrator",
        "pipeline": PIPELINE_SEQUENCE,
        "strict_lean_verification": True,
        "model_configured": bool(
            os.getenv("QEDAI_MODEL_NAME") and os.getenv("OPENAI_API_KEY")
        ),
        "lean_available": bool(shutil.which("lean") and shutil.which("lake")),
    }


@app.get("/ready")
async def ready():
    """Fail-closed readiness for Docker and production routing."""

    state = await health()
    state["mathlib_available"] = Path(".lake/packages/mathlib").is_dir()
    blockers = [
        name
        for name, ready_value in (
            ("model configuration", state["model_configured"]),
            ("Lean/Lake executables", state["lean_available"]),
            ("pinned Mathlib package", state["mathlib_available"]),
        )
        if not ready_value
    ]
    if blockers:
        state["status"] = "not_ready"
        state["blockers"] = blockers
        return JSONResponse(state, status_code=503)
    state["status"] = "ready"
    return state

if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host=os.getenv("QEDAI_WEB_HOST", "0.0.0.0"),
        port=int(os.getenv("BACKEND_PORT", "7860")),
        reload=False,
    )

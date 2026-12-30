"""Compatibility entrypoint for the canonical QEDAI FastAPI application.

Historically this module created the legacy ``qedai_system.QEDAI`` pipeline.
Keeping it as a thin alias prevents ``python app.py`` from bypassing PGTM,
DPPS, convergence, global Pareto filtering, strict Lean verification, and the
SERA-VGP repair controller.
"""

import os

import uvicorn

from backend.main import app


if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host=os.getenv("QEDAI_WEB_HOST", "0.0.0.0"),
        port=int(os.getenv("BACKEND_PORT", "7860")),
        reload=False,
    )

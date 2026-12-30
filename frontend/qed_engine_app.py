"""Launch only the QEDAI Gradio client.

The FastAPI backend is a separate process owned by Docker Supervisor (or by
``python -m backend.main`` locally). This avoids starting a second backend on
the same port and guarantees that every UI request reaches the canonical
QEDAIOrchestrator pipeline.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.ui import demo


def run_ui() -> None:
    demo.launch(
        server_name=os.getenv("QEDAI_WEB_HOST", "0.0.0.0"),
        server_port=int(os.getenv("FRONTEND_PORT", "8080")),
        share=False,
        show_error=False,
        favicon_path=os.path.join(os.path.dirname(__file__), "favicon.ico"),
    )


if __name__ == "__main__":
    print("Starting QEDAI UI; backend URL is configured by QEDAI_BACKEND_URL.")
    run_ui()

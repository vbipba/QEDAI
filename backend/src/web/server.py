"""
Web Server for QEDAI System

FastAPI-based web server that provides REST API endpoints for the QEDAI system.
Includes WebSocket support for real-time updates and interactive proof development.
"""

import asyncio
import logging
import os
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn

from ..utils.config import AIConfig
from ..core.qedai_orchestrator import QEDAIOrchestrator, QEDAIResult


# Pydantic models for API
class ProblemRequest(BaseModel):
    natural_language_problem: str
    enable_vector_db: bool = True
    enable_rl: bool = True
    enable_mcts: bool = True
    timeout: Optional[int] = 300


class ProblemResponse(BaseModel):
    success: bool
    result: Optional[Dict] = None
    error: Optional[str] = None
    task_id: Optional[str] = None


class StatusResponse(BaseModel):
    task_id: str
    status: str  # pending, running, completed, failed
    progress: float
    result: Optional[Dict] = None
    error: Optional[str] = None


# Global variables
app = FastAPI(
    title="QEDAI API",
    description="AI system for converting natural language mathematical problems into formal Lean 4 proofs",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global QEDAI instance
qedai_system: Optional[QEDAIOrchestrator] = None
task_status: Dict[str, Dict] = {}


@app.on_event("startup")
async def startup_event():
    """Initialize the QEDAI system on startup"""
    global qedai_system
    
    # Load configuration
    config = AIConfig.from_env()
    
    # Initialize QEDAI system
    qedai_system = QEDAIOrchestrator(config)
    
    logging.info("QEDAI system started successfully")


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up on shutdown"""
    global qedai_system
    
    logging.info("QEDAI system shutdown complete")


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main web interface"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>QEDAI - AI Mathematical Proof Assistant</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }
            .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            h1 { color: #333; border-bottom: 3px solid #007bff; padding-bottom: 10px; }
            .form-group { margin-bottom: 20px; }
            label { display: block; margin-bottom: 5px; font-weight: bold; }
            textarea { width: 100%; height: 150px; padding: 10px; border: 1px solid #ddd; border-radius: 4px; font-family: monospace; }
            .options { display: flex; gap: 20px; margin-bottom: 20px; }
            .checkbox-group { display: flex; align-items: center; gap: 5px; }
            button { background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; font-size: 16px; }
            button:hover { background: #0056b3; }
            button:disabled { background: #ccc; cursor: not-allowed; }
            .result { margin-top: 30px; padding: 20px; background: #f8f9fa; border-radius: 4px; }
            .error { color: #dc3545; background: #f8d7da; border: 1px solid #f5c6cb; }
            .success { color: #155724; background: #d4edda; border: 1px solid #c3e6cb; }
            pre { background: #f8f9fa; padding: 15px; border-radius: 4px; overflow-x: auto; }
            .progress { margin-top: 20px; }
            .progress-bar { height: 20px; background: #e9ecef; border-radius: 10px; overflow: hidden; }
            .progress-fill { height: 100%; background: #007bff; width: 0%; transition: width 0.3s; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>QEDAI - AI Mathematical Proof Assistant</h1>
            <p>Convert natural language mathematical problems into formal Lean 4 proofs with human-readable explanations.</p>
            
            <form id="problemForm">
                <div class="form-group">
                    <label for="problem">Mathematical Problem:</label>
                    <textarea id="problem" name="problem" placeholder="Enter your mathematical problem in natural language..."></textarea>
                </div>
                
                <div class="options">
                    <div class="checkbox-group">
                        <input type="checkbox" id="enableVectorDB" checked>
                        <label for="enableVectorDB">Enable Vector DB</label>
                    </div>
                    <div class="checkbox-group">
                        <input type="checkbox" id="enableRL" checked>
                        <label for="enableRL">Enable RL</label>
                    </div>
                    <div class="checkbox-group">
                        <input type="checkbox" id="enableMCTS" checked>
                        <label for="enableMCTS">Enable MCTS</label>
                    </div>
                </div>
                
                <button type="submit" id="solveBtn">Solve Problem</button>
            </form>
            
            <div id="progress" class="progress" style="display: none;">
                <div class="progress-bar">
                    <div class="progress-fill" id="progressFill"></div>
                </div>
                <p id="progressText">Initializing...</p>
            </div>
            
            <div id="result" class="result" style="display: none;"></div>
        </div>

        <script>
            const form = document.getElementById('problemForm');
            const solveBtn = document.getElementById('solveBtn');
            const resultDiv = document.getElementById('result');
            const progressDiv = document.getElementById('progress');
            const progressFill = document.getElementById('progressFill');
            const progressText = document.getElementById('progressText');
            
            form.addEventListener('submit', async (e) => {
                e.preventDefault();
                
                const problem = document.getElementById('problem').value.trim();
                const enableVectorDB = document.getElementById('enableVectorDB').checked;
                const enableRL = document.getElementById('enableRL').checked;
                const enableMCTS = document.getElementById('enableMCTS').checked;
                
                if (!problem) {
                    alert('Please enter a mathematical problem');
                    return;
                }
                
                await solveProblem(problem, enableVectorDB, enableRL, enableMCTS);
            });
            
            async function solveProblem(problem, enableVectorDB, enableRL, enableMCTS) {
                solveBtn.disabled = true;
                solveBtn.textContent = 'Solving...';
                resultDiv.style.display = 'none';
                progressDiv.style.display = 'block';
                progressFill.style.width = '0%';
                progressText.textContent = 'Initializing...';
                
                try {
                    const response = await fetch('/api/solve', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            natural_language_problem: problem,
                            enable_vector_db: enableVectorDB,
                            enable_rl: enableRL,
                            enable_mcts: enableMCTS
                        })
                    });
                    
                    const data = await response.json();
                    
                    if (data.success) {
                        displayResult(data.result);
                    } else {
                        displayError(data.error || 'Unknown error occurred');
                    }
                } catch (error) {
                    displayError('Network error: ' + error.message);
                } finally {
                    solveBtn.disabled = false;
                    solveBtn.textContent = 'Solve Problem';
                }
            }
            
            function displayResult(result) {
                progressDiv.style.display = 'none';
                resultDiv.className = 'result success';
                resultDiv.style.display = 'block';
                
                resultDiv.innerHTML = `
                    <h3>✅ Solution Generated Successfully</h3>
                    <h4>Lean 4 Proof:</h4>
                    <pre>${result.lean_proof}</pre>
                    
                    <h4>Human-Readable Explanation:</h4>
                    <div>${result.explanation}</div>
                    
                    <h4>Proof Statistics:</h4>
                    <ul>
                        <li>Confidence: ${(result.confidence * 100).toFixed(1)}%</li>
                        <li>Total Time: ${result.total_time.toFixed(2)} seconds</li>
                        <li>Verification Time: ${result.verification_time.toFixed(2)} seconds</li>
                        <li>Components Used: ${result.components_used.join(', ')}</li>
                        <li>Subgoals: ${result.subgoals.length}</li>
                    </ul>
                `;
            }
            
            function displayError(error) {
                progressDiv.style.display = 'none';
                resultDiv.className = 'result error';
                resultDiv.style.display = 'block';
                resultDiv.innerHTML = `<h3>❌ Error</h3><p>${error}</p>`;
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.post("/api/solve", response_model=ProblemResponse)
async def solve_problem(request: ProblemRequest, background_tasks: BackgroundTasks):
    """
    Solve a mathematical problem and return the result.
    
    This endpoint processes the natural language problem through the QEDAI system
    and returns the generated Lean 4 proof with explanation.
    """
    global qedai_system
    
    if not qedai_system:
        raise HTTPException(status_code=500, detail="QEDAI system not initialized")
    
    try:
        # Generate task ID
        import uuid
        task_id = str(uuid.uuid4())
        
        # Store task status
        task_status[task_id] = {
            "status": "pending",
            "progress": 0.0,
            "result": None,
            "error": None
        }
        
        # Run in background
        background_tasks.add_task(
            process_problem,
            task_id,
            request.natural_language_problem,
            request.enable_vector_db,
            request.enable_rl,
            request.enable_mcts
        )
        
        return ProblemResponse(
            success=True,
            task_id=task_id
        )
        
    except Exception as e:
        logging.error(f"Error in solve_problem: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def process_problem(task_id: str, problem: str, enable_vector_db: bool, enable_rl: bool, enable_mcts: bool):
    """Process a problem in the background"""
    global qedai_system, task_status
    
    try:
        task_status[task_id]["status"] = "running"
        task_status[task_id]["progress"] = 0.1
        
        # Solve the problem
        result = await qedai_system.solve_problem(problem)
        
        task_status[task_id]["status"] = "completed"
        task_status[task_id]["progress"] = 1.0
        task_status[task_id]["result"] = result.__dict__
        
    except Exception as e:
        task_status[task_id]["status"] = "failed"
        task_status[task_id]["progress"] = 0.0
        task_status[task_id]["error"] = str(e)
        logging.error(f"Error processing problem {task_id}: {e}")


@app.get("/api/status/{task_id}", response_model=StatusResponse)
async def get_task_status(task_id: str):
    """Get the status of a background task"""
    if task_id not in task_status:
        raise HTTPException(status_code=404, detail="Task not found")
    
    status = task_status[task_id]
    return StatusResponse(
        task_id=task_id,
        status=status["status"],
        progress=status["progress"],
        result=status["result"],
        error=status["error"]
    )


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "QEDAI API"}


@app.get("/api/config")
async def get_config():
    """Get current configuration"""
    global qedai_system
    
    if not qedai_system:
        raise HTTPException(status_code=500, detail="QEDAI system not initialized")
    
    return {
        "config": qedai_system.config.to_dict(),
        "components": [
            "LLM Autoformalizer",
            "Proof Planner",
            "PGTM",
            "DPPS",
            "Convergence Matcher",
            "Global Pareto Filter",
            "Strict Lean4 Verifier",
            "SERA-VGP",
        ],
        "status": "ready"
    }


if __name__ == "__main__":
    # Run the server
    config = AIConfig.from_env()
    uvicorn.run(
        "backend.src.web.server:app",
        host=config.web_host,
        port=config.web_port,
        reload=True,
        log_level="info"
    )

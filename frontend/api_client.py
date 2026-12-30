import httpx
import logging
import asyncio
import os
from typing import Dict, Any, Optional

logger = logging.getLogger("frontend.api_client")

class QEDAIClient:
    def __init__(self, base_url: Optional[str] = None):
        self.base_url = (
            base_url
            or os.getenv("QEDAI_BACKEND_URL")
            or "http://localhost:7860"
        ).rstrip("/")
        self.timeout = httpx.Timeout(1800.0, connect=5.0)

    async def solve_problem(self, problem: str, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Calls the /api/solver/solve endpoint"""
        url = f"{self.base_url}/api/solver/solve"
        logger.info(f"Calling solver API: {url} with model_name: {model_name}")
        
        params = {"model_name": model_name} if model_name else {}
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                # Note: The backend expects raw body as per previous implementation
                response = await client.post(url, content=problem.encode('utf-8'), params=params)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as e:
                logger.error(f"HTTP error occurred: {e}")
                return {"status": "failed", "error": f"HTTP error: {e.response.status_code}"}
            except Exception as e:
                logger.error(f"Error calling solver API: {e}")
                return {"status": "failed", "error": str(e)}

    async def evaluate_lean(self, lean_code: str) -> Dict[str, Any]:
        """Calls the /api/lean4/evaluate endpoint"""
        url = f"{self.base_url}/api/lean4/evaluate"
        logger.info(f"Calling evaluator API: {url}")
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.post(url, params={"lean_code": lean_code})
                response.raise_for_status()
                return response.json()
            except Exception as e:
                logger.error(f"Error calling evaluator API: {e}")
                return {"error": str(e)}

    async def formalize_llm(self, problem: str, model_type: str = "gemini") -> Dict[str, Any]:
        """Calls the specific /api/llm/call_<model> endpoint"""
        url = f"{self.base_url}/api/llm/call_{model_type}"
        logger.info(f"Calling LLM API: {url}")
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.post(url, json={"problem": problem})
                response.raise_for_status()
                return response.json()
            except Exception as e:
                logger.error(f"Error calling LLM API: {e}")
                return {"success": False, "error": str(e)}

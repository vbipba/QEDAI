from fastapi import APIRouter, HTTPException

from pydantic import BaseModel
import logging
import aiohttp
from backend.qed_engine.llm_clients import (
    call_gemini, call_openai, call_anthropic,
    call_mistral, call_kimi, call_qedai
)
from backend.qed_engine.config import Config

router = APIRouter(
    prefix="/api/llm",
    tags=["llm"]
)

# Set up logger for this module
logger = logging.getLogger("backend.llm")

class LLMResponse(BaseModel):
    success: bool
    lean_code: str
    model: str
    response_time: float

class LLMRequest(BaseModel):
    problem: str

async def _handle_llm_call(problem: str, model_func, model_name: str):
    timeout = aiohttp.ClientTimeout(total=Config.TIMEOUT)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        try:
            result = await model_func(session, problem)
            return {
                "success": result.success,
                "lean_code": result.leanCode,
                "model": result.model,
                "response_time": result.responseTime
            }
        except Exception as e:
            logger.error(f"Error calling {model_name}: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

@router.post("/call_gemini", response_model=LLMResponse)
async def call_gemini_api(request: LLMRequest):
    return await _handle_llm_call(request.problem, call_gemini, "Gemini")

@router.post("/call_openai", response_model=LLMResponse)
async def call_openai_api(request: LLMRequest):
    return await _handle_llm_call(request.problem, call_openai, "OpenAI")

@router.post("/call_anthropic", response_model=LLMResponse)
async def call_anthropic_api(request: LLMRequest):
    return await _handle_llm_call(request.problem, call_anthropic, "Anthropic")

@router.post("/call_mistral", response_model=LLMResponse)
async def call_mistral_api(request: LLMRequest):
    return await _handle_llm_call(request.problem, call_mistral, "Mistral")

@router.post("/call_kimi", response_model=LLMResponse)
async def call_kimi_api(request: LLMRequest):
    return await _handle_llm_call(request.problem, call_kimi, "KIMI")

@router.post("/call_qedai", response_model=LLMResponse)
async def call_qedai_api(request: LLMRequest):
    return await _handle_llm_call(request.problem, call_qedai, "QEDAI")


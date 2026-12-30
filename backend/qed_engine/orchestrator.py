import asyncio
import aiohttp
from datetime import datetime
from .llm_clients import (
    call_gemini, call_openai, call_anthropic, 
    call_mistral, call_kimi, call_qedai,
    verify_lean_code
)
from .models import VerifyResponse
from .config import Config

import time

async def run_and_time(func, session, math_problem):
    start = time.time()
    try:
        res = await func(session, math_problem)
        # Also include verification in the response time
        v_res = await verify_lean_code(session, res.leanCode)
        end = time.time()
        
        res.responseTime = round(end - start, 2)
        res.totalErrors = v_res.get("TotalErrors", 0)
        res.totalWarnings = v_res.get("TotalWarnings", 0)
        res.totalSorries = v_res.get("TotalSorries", 0)
        res.errorDetails = v_res.get("ErrorDetails", [])
    except Exception as e:
        from .models import Result
        res = Result(leanCode=f"Execution Error: {str(e)}", model="Unknown", success=False, responseTime=round(time.time()-start, 2))
    return res

async def verify_math_problem(math_problem: str) -> VerifyResponse:
    timeout = aiohttp.ClientTimeout(total=Config.TIMEOUT)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # 1. LLM Generation & Timing
        llm_funcs = [
            call_gemini, call_openai, call_anthropic, 
            call_mistral, call_kimi, call_qedai
        ]
        
        tasks = [run_and_time(f, session, math_problem) for f in llm_funcs]
        final_results = await asyncio.gather(*tasks)
        
        return VerifyResponse(
            results=final_results,
            timestamp=datetime.now().isoformat()
        )

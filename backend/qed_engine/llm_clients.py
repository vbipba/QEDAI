import asyncio
import aiohttp
import json
#from qed_engine.config import Config
#from qed_engine.models import Result
from .config import Config
from .models import Result

PROMPT_TEMPLATE = "Convert this mathematical problem to Lean4 code. Return ONLY the Lean4 code, no explanations or additional text:\n\n{mathProblem}\n\nLean4 code:"

async def post_request(session, url, headers, payload, model_name, extractor):
    try:
        async with asyncio.timeout(Config.TIMEOUT):
            async with session.post(url, headers=headers, json=payload) as response:
                if response.status == 200:
                    data = await response.json()
                    return Result(leanCode=extractor(data), model=model_name, success=True)
                else:
                    text = await response.text()
                    return Result(leanCode=f"Error {response.status}: {text}", model=model_name, success=False)
    except asyncio.TimeoutError:
        return Result(leanCode="Error: Request timed out", model=model_name, success=False)
    except Exception as e:
        return Result(leanCode=f"Error: {str(e)}", model=model_name, success=False)

async def call_gemini(session, math_problem):
    if not Config.GEMINI_API_KEY:
        # Return a mock Lean code when no API key is provided (useful for local testing)
        return Result(leanCode="-- mock Lean code for Gemini", model="Gemini (mock)", success=True)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={Config.GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": [{"text": PROMPT_TEMPLATE.format(mathProblem=math_problem)}]}]
    }
    def extractor(data):
        return data['candidates'][0]['content']['parts'][0]['text'].strip()
    return await post_request(session, url, {}, payload, "Gemini 1.5 Flash", extractor)

async def call_openai(session, math_problem):
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {Config.OPENAI_API_KEY_1}"}
    payload = {
        "model": "gpt-5.5",
        "messages": [{"role": "user", "content": PROMPT_TEMPLATE.format(mathProblem=math_problem)}]
    }
    def extractor(data):
        return data['choices'][0]['message']['content'].strip()
    return await post_request(session, url, headers, payload, "GPT-4", extractor)

async def call_anthropic(session, math_problem):
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": Config.ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": "claude-opus-4-7",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": PROMPT_TEMPLATE.format(mathProblem=math_problem)}]
    }
    def extractor(data):
        return data['content'][0]['text'].strip()
    return await post_request(session, url, headers, payload, "Claude 3 Sonnet", extractor)

async def call_mistral_generic(session, math_problem, model_id, model_name):
    url = "https://api.mistral.ai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {Config.MISTRAL_API_KEY}"}
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": PROMPT_TEMPLATE.format(mathProblem=math_problem)}]
    }
    def extractor(data):
        return data['choices'][0]['message']['content'].strip()
    return await post_request(session, url, headers, payload, model_name, extractor)

async def call_mistral(session, math_problem):
    return await call_mistral_generic(session, math_problem, "mistral-large-latest", "Mistral Large")
    
async def call_kimi(session, math_problem):
    # Testing with a standard Llama model to see if the issue is model-specific
    account_id = Config.CLOUDFLARE_ACCOUNT_ID
    # model_id = "@cf/moonshotai/kimi-k2.6"
    model_id = "@cf/meta/llama-3-8b-instruct"
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model_id}"
    
    token = Config.KIMI_API_KEY.strip() if Config.KIMI_API_KEY else ""
    
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": "QEDengine/1.0"
    }
    
    payload = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Return 'test success'"}
        ]
    }

    print(f"DEBUG: KIMI Diagnostic Call - URL: {url}")
    print(f"DEBUG: Token Prefix: {token[:8]}...")

    def extractor(data):
        if "result" in data and "response" in data["result"]:
            return data["result"]["response"].strip()
        return f"Error: Unexpected format: {json.dumps(data)}"

    return await post_request(session, url, headers, payload, "KIMI K2", extractor)

"""
curl --location 'http://localhost:7860/api/solver/solve' \
--header 'Content-Type: text/plain' \
--data 'Let $P(x)$ be a polynomial with integer coefficients such that for every positive integer $n$, the number $2^n - 1$ is divisible by $P(n)$. 
Prove that $P(x)$ must be a constant polynomial of the form $P(x) = 1$ or $P(x) = -1$.'
"""
async def call_qedai(session, math_problem):
    url = Config.QEDAI_URL
    headers = {'Content-Type': 'text/plain'}
    try:
        async with asyncio.timeout(Config.TIMEOUT):
            async with session.post(url, headers=headers, data=math_problem) as response:
                if response.status == 200:
                    data = await response.json()
                    return Result(leanCode=data.get("formalization"), model="QEDAI", success=True)
                else:
                    return Result(leanCode=f"Error {response.status}", model="QEDAI", success=False)
    except Exception as e:
        return Result(leanCode=f"Error: {str(e)}", model="QEDAI", success=False)

async def verify_lean_code(session, lean_code):
    """
    Calls the local Lean4 verification service.
    """
    if not lean_code or lean_code.startswith("Error"):
        return {"TotalErrors": 1, "TotalWarnings": 0, "TotalSorries": 0, "ErrorDetails": ["No code to verify"]}
        
    url = "http://localhost:7860/api/lean4/evaluate"
    params = {"lean_code": lean_code}
    try:
        async with asyncio.timeout(30): # Verification can be slow
            async with session.post(url, params=params) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    return {"TotalErrors": 1, "TotalWarnings": 0, "TotalSorries": 0, "ErrorDetails": [f"Status {response.status}"]}
    except Exception as e:
        return {"TotalErrors": 1, "TotalWarnings": 0, "TotalSorries": 0, "ErrorDetails": [str(e)]}

from pydantic import BaseModel
from typing import List, Dict, Optional
from datetime import datetime

class Result(BaseModel):
    leanCode: str
    model: str
    success: bool
    responseTime: float = 0.0
    totalErrors: int = 0
    totalWarnings: int = 0
    totalSorries: int = 0
    errorDetails: List[str] = []

class VerifyRequest(BaseModel):
    mathProblem: str

class VerifyResponse(BaseModel):
    results: List[Result]
    timestamp: str

class FeedbackRequest(BaseModel):
    mathProblem: str
    results: List[Result]
    feedback: Dict[str, int]  # modelId -> rating (1-5)

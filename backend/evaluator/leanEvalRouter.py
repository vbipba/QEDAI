
from fastapi import FastAPI, HTTPException, Request
from fastapi import APIRouter
from backend.evaluator.leanInteract import leanEval

eval_router = APIRouter(
    prefix="/lean4",
    tags=["lean"]
)

@eval_router.post("/")
async def create_item(lean_code : str):
    return leanEval(lean_code=lean_code)

from fastapi import FastAPI, HTTPException
from .models import VerifyRequest, VerifyResponse, FeedbackRequest
from .orchestrator import verify_math_problem
import logging

app = FastAPI(title="QEDengine API")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@app.post("/api/verify", response_model=VerifyResponse)
async def verify(request: VerifyRequest):
    try:
        response = await verify_math_problem(request.mathProblem)
        return response
    except Exception as e:
        logger.error(f"Verification failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/feedback")
async def feedback(request: FeedbackRequest):
    # Logic to store feedback (e.g., Supabase, DB, or logs)
    # For now, we'll log it as per the "Human-in-the-Loop" requirement
    logger.info(f"Feedback received for problem: {request.mathProblem}")
    logger.info(f"Ratings: {request.feedback}")
    
    # Placeholder for actual DB storage logic
    # if Config.SUPABASE_URL:
    #     save_to_supabase(request)
    
    return {"status": "success", "message": "Feedback recorded"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

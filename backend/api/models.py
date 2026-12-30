from fastapi import APIRouter, HTTPException
import json
import os
import logging

router = APIRouter(
    prefix="/api/models",
    tags=["models"]
)

logger = logging.getLogger("backend.models")

@router.get("/list")
async def list_models():
    """
    Expose a JSON array of model names dynamically read from models.json.
    Exposes only 'model_name' to the UI/frontend, keeping 'key' and 'url' secure.
    """
    models_json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models.json")
    
    logger.info(f"Attempting to read models from: {models_json_path}")
    
    if not os.path.exists(models_json_path):
        logger.warning(f"models.json not found at {models_json_path}, using fallback list")
        return ["None"]
        
    try:
        with open(models_json_path, "r", encoding="utf-8") as f:
            models_data = json.load(f)
            
        if not isinstance(models_data, list):
            logger.error("models.json format is invalid (not a JSON array)")
            raise ValueError("models.json must contain a list of model objects")
            
        model_names = [model["model_name"] for model in models_data if "model_name" in model]
        logger.info(f"Successfully loaded {len(model_names)} model names from models.json")
        return model_names
        
    except Exception as e:
        logger.error(f"Error reading models.json: {str(e)}", exc_info=True)
        # Safe fallback in case of JSON parse error or other file read issues
        return ["QEDAI", "Gemini 1.5 Flash", "Claude 3 Sonnet", "Mistral Large", "KIMI K2"]

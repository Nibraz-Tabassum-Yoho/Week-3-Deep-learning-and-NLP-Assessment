from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from transformers import pipeline


# ==========================================
# 1. PROJECT PATHS
# ==========================================

# Task_4_App.py is inside src/
# parent = src/
# parent.parent = project root

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "reports" / "saved_models"

print("Project directory:", BASE_DIR)
print("Model directory:", MODEL_DIR)


# ==========================================
# 2. REQUEST AND RESPONSE MODELS
# ==========================================

class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        description="Customer feedback text"
    )


class PredictResponse(BaseModel):
    label: str
    confidence: float


# ==========================================
# 3. GLOBAL CLASSIFIER
# ==========================================

classifier = None


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

def load_classifier():
    global classifier

    if not MODEL_DIR.exists():
        raise RuntimeError(
            f"Model directory not found: {MODEL_DIR}"
        )

    if not (MODEL_DIR / "config.json").exists():
        raise RuntimeError(
            f"config.json not found inside: {MODEL_DIR}"
        )

    if not (MODEL_DIR / "model.safetensors").exists() and not (
        MODEL_DIR / "pytorch_model.bin"
    ).exists():
        raise RuntimeError(
            f"Trained model weights not found inside: {MODEL_DIR}"
        )

    classifier = pipeline(
        task="text-classification",
        model=str(MODEL_DIR),
        tokenizer=str(MODEL_DIR)
    )

    print("Classification model loaded successfully!")


# ==========================================
# 5. FASTAPI LIFESPAN
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Load model once when application starts
    load_classifier()

    yield

    # Release classifier when application shuts down
    global classifier
    classifier = None

    print("Application shutdown completed.")


# ==========================================
# 6. INITIALIZE FASTAPI
# ==========================================

app = FastAPI(
    title="Customer Feedback Classifier",
    description=(
        "API for classifying customer feedback "
        "using a fine-tuned DistilBERT model."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# ==========================================
# 7. HOME ROUTE - REDIRECT TO DOCS
# ==========================================

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


# ==========================================
# 8. HEALTH CHECK
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": classifier is not None
    }


# ==========================================
# 9. PREDICTION ROUTE
# ==========================================

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):

    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Classification model is not loaded."
        )

    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=422,
            detail="Text must not be empty or whitespace."
        )

    try:

        result = classifier(
            text,
            truncation=True
        )[0]

        return PredictResponse(
            label=result["label"],
            confidence=float(result["score"])
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


# ==========================================
# 10. RUN APPLICATION DIRECTLY
# ==========================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "Task_4_App:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )

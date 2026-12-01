from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "Models" / "best_model.joblib"
STATIC_DIR = BASE_DIR / "static"
ml_models = {}

ADULT_POP_INDIA = {
    1: 530_000_000,  # Calibrated adult male (18+) population in India
    2: 510_000_000,  # Calibrated adult female (18+) population in India
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    ml_models["partner"] = joblib.load(MODEL_PATH)
    yield
    ml_models.clear()

app = FastAPI(
    title="India Partner Probability API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

class PartnerQuery(BaseModel):
    sex_code: int = Field(2, ge=1, le=2)
    min_age: int = Field(22, ge=18, le=65)
    max_age: int = Field(28, ge=18, le=65)
    marital_code: int = Field(1, ge=0, le=2)
    min_height_cm: float = Field(156.0, ge=140.0, le=190.0)
    min_income_lpa: float = Field(6.0, ge=0.0, le=100.0)

class PredictionResponse(BaseModel):
    target_pct: float
    age_span: int
    one_in_x: int | None
    matching_people: int

def _query_block(query: PartnerQuery, block_start: int, block_end: int) -> float:
    if block_end < block_start:
        return 0.0
    features = pd.DataFrame([{
        "sex_code": query.sex_code,
        "min_age": block_start,
        "max_age": block_end,
        "age_span": block_end - block_start,
        "marital_code": query.marital_code,
        "min_height_cm": query.min_height_cm,
        "min_income_lpa": query.min_income_lpa,
    }])
    return float(ml_models["partner"].predict(features)[0])

def _predict_cumulative_pct(query: PartnerQuery, upper_age: int) -> float:
    if upper_age < 18:
        return 0.0
    total = _query_block(query, 18, min(upper_age, 37))
    if upper_age >= 38:
        total += _query_block(query, 38, min(upper_age, 57))
    if upper_age >= 58:
        total += _query_block(query, 46, min(upper_age, 65)) - _query_block(query, 46, 57)
    return float(np.clip(total, 0.0, 100.0))

@app.get("/")
def serve_ui():
    return FileResponse(STATIC_DIR / "index.html")

@app.post("/predict", response_model=PredictionResponse)
def predict_partner_pct(query: PartnerQuery):
    if query.min_age > query.max_age:
        raise HTTPException(status_code=400, detail="min_age cannot be greater than max_age")

    age_span = query.max_age - query.min_age
    pct_upper = _predict_cumulative_pct(query, query.max_age)
    pct_lower = _predict_cumulative_pct(query, query.min_age - 1) if query.min_age > 18 else 0.0

    target_pct = float(np.clip(pct_upper - pct_lower, 0.0, 100.0))
    one_in_x = round(100.0 / target_pct) if target_pct > 0 else None
    matching_people = round((target_pct / 100.0) * ADULT_POP_INDIA[query.sex_code])

    return PredictionResponse(
        target_pct=round(target_pct, 4),
        age_span=age_span,
        one_in_x=one_in_x,
        matching_people=matching_people,
    )
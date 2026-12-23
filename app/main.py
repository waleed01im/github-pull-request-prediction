import logging

import os
from fastapi.middleware.cors import CORSMiddleware

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app import db

import joblib
from pathlib import Path

from fastapi import HTTPException

from app.schemas import PredictionRequest, PredictionResponse
from ml.features import FEATURE_COLUMNS
from ml.predict_features import prepare_features


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app.main")

app = FastAPI(title="PR Merge Predictor API")

origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(db.DataSourceError)
async def data_source_error(request: Request, exc: db.DataSourceError):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.message})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    log.exception("Unexpected error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"error": "Something went wrong on our side."})

@app.get("/")
def root():
    return {"status": "ok", "message": "Backend is running!!"}

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats")
def stats():
    counts = db.get_pr_stats()
    return {**counts, "total": sum(counts.values())}

@app.get("/repos")
def get_repositories():
    return db.get_repos()


@app.get("/repos/{repo_id}/authors")
def get_authors(repo_id: int):
    repo = db.get_repo(repo_id)

    if repo is None:
        raise HTTPException(
            status_code=404,
            detail="Repository not found."
        )

    return db.get_repo_authors(repo_id)


@app.get("/repos/{repo_id}/authors/{user_login}/prs")
def get_author_pull_requests(repo_id: int, user_login: str):
    repo = db.get_repo(repo_id)

    if repo is None:
        raise HTTPException(
            status_code=404,
            detail="Repository not found."
        )

    return db.get_author_prs(repo_id, user_login)


MODEL_PATH = Path("models/model.joblib")

model = None


def get_model():
    global model

    if model is None:
        model = joblib.load(MODEL_PATH)

    return model


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):

    # 1. Get repository information
    repo = db.get_repo(request.repo_id)

    if repo is None:
        raise HTTPException(status_code=404, detail="Repository not found.")

    # 2. Get previous PR history
    history = db.get_resolved_history(
        request.repo_id,
        request.user_login,
        request.created_at.isoformat()
    )

    # 3. Prepare model features
    features = prepare_features(
        request.title,
        request.created_at,
        repo,
        history,
        request.user_login
    )

    # 4. Predict merge probability
    trained_model = get_model()

    probability = trained_model.predict_proba(
        features[FEATURE_COLUMNS]
    )[0][1]

    prediction = "merged" if probability >= 0.5 else "rejected"

    return {
        "prediction": prediction,
        "merge_probability": round(float(probability), 4),
        "rejection_probability": round(float(1 - probability), 4)
    }

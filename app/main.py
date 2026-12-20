import logging
import os

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import db, predictor
from app.schemas import ModelInfo, PredictRequest, PredictResponse, RepoInfo

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app.main")

app = FastAPI(title="PR Merge Predictor API")

# Which websites may call this API (the Vercel frontend URL goes here when deployed)
origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------- errors: every error is sent as {"error": "message"} ----------
@app.exception_handler(db.DataSourceError)
async def data_source_error(request: Request, exc: db.DataSourceError):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.message})


@app.exception_handler(predictor.ModelNotAvailable)
async def model_not_available(request: Request, exc: predictor.ModelNotAvailable):
    log.error("model not available: %s", exc)
    return JSONResponse(status_code=503, content={"error": "The model is not available right now."})


@app.exception_handler(predictor.UnknownRepo)
async def unknown_repo(request: Request, exc: predictor.UnknownRepo):
    return JSONResponse(status_code=422, content={"error": str(exc)})


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": "Repository and title must have at least 3 characters."})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    log.exception("Unexpected error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"error": "Something went wrong on our side."})


# ---------- endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats")
def stats():
    counts = db.get_pr_stats()
    return {**counts, "total": sum(counts.values())}


@app.get("/repos", response_model=list[RepoInfo])
def repos():
    return predictor.get_predictor().repos()


@app.get("/model-info", response_model=ModelInfo)
def model_info():
    return predictor.get_predictor().info()


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    return predictor.get_predictor().predict(request.repo, request.title, request.author, request.opened_at)
"""FastAPI application entrypoint."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.dependencies import predictor
from api.routes import predictions
from api.schemas import HealthResponse
from src import __version__
from src.config.settings import get_settings
from src.utils.exceptions import ModelNotFoundError, PredictionError, SPPSException
from src.utils.logger import get_logger, setup_logging

logger = get_logger("api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    setup_logging()
    settings = get_settings()
    logger.info("Starting API | env=%s", settings.app_env)
    try:
        predictor.load()
        logger.info("Model loaded successfully")
    except ModelNotFoundError as exc:
        logger.warning("%s — predictions will fail until model is trained", exc.message)
    yield
    logger.info("Shutting down API")


app = FastAPI(
    title="Student Performance Prediction API",
    description="Predict student letter grades from study habits and engagement metrics.",
    version=__version__,
    lifespan=lifespan,
)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predictions.router, prefix="/api/v1", tags=["predictions"])


@app.get("/health", response_model=HealthResponse)
def health_check():
    model_loaded = predictor._artifact is not None or predictor.model_path.exists()
    return HealthResponse(
        status="ok",
        model_loaded=model_loaded,
        app_name=settings.app_name,
        version=__version__,
    )


@app.exception_handler(SPPSException)
async def spps_exception_handler(_: Request, exc: SPPSException):
    status_code = 503 if isinstance(exc, ModelNotFoundError) else 400
    if isinstance(exc, PredictionError):
        status_code = 422
    logger.error("%s | details=%s", exc.message, exc.details)
    return JSONResponse(
        status_code=status_code,
        content={"error": exc.message, "details": exc.details},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception):
    logger.exception("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"error": "Internal server error"})

from datetime import datetime, date
from typing import Annotated, Optional, List, Dict, Any

import math
import os
import json
import hashlib
import logging
from pickle import UnpicklingError
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictBool, model_validator

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    DateTime,
    Boolean,
    Float,
    ForeignKey,
    Text,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker, Session

# --- Deep learning imports ---
import torch

from vision.preprocessing import CanvasDimensions, QUALITY_CHECKPOINT_NAME, TrajectoryPoint
SCORING_VERSION = 'recognition-v2'

from vision.model import CLASS_NAMES, LABEL_TO_INDEX, SHAPE_LABELS, QualityCNN, load_quality_checkpoint
from vision.evaluation_view import read_evaluation
from vision.explainability import checkpoint_info, cnn_input, legacy_saliency, predict_tensor
from vision.lab_api import LabBodyLimit, create_vision_router, lab_limiter
from vision.experimental_expression import ENABLED as FER_ENABLED, MAX_ENCODED_LENGTH, MAX_SNAPSHOTS, experimental_expression
# ------------------------------------------------------------------------------------
# PATHS & CONSTANTS
# ------------------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

QUALITY_MODEL_PATH = MODELS_DIR / QUALITY_CHECKPOINT_NAME
EVALUATION_DIR = BASE_DIR / Path(os.environ.get("KIDS_COACH_EVALUATION_DIR", "artifacts/evaluation"))
logger = logging.getLogger("uvicorn.error")

# ------------------------------------------------------------------------------------
# DB CONFIG
# ------------------------------------------------------------------------------------

DATABASE_URL = os.environ.get("KIDS_COACH_DATABASE_URL", "mysql+mysqlconnector://root:@localhost:3306/kidcoach")

engine = create_engine(DATABASE_URL, echo=False, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ------------------------------------------------------------------------------------
# SQLAlchemy MODELS
# ------------------------------------------------------------------------------------

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    age = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    attempts = relationship("Attempt", back_populates="user")


class PracticeItem(Base):
    __tablename__ = "practice_items"

    id = Column(Integer, primary_key=True, index=True)
    item_type = Column(String(20), nullable=False)  # LETTER | SHAPE
    label = Column(String(50), nullable=False)
    difficulty = Column(Integer, nullable=False, default=1)
    created_at = Column(DateTime, default=datetime.utcnow)

    attempts = relationship("Attempt", back_populates="practice_item")


class Attempt(Base):
    __tablename__ = "attempts"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    practice_item_id = Column(Integer, ForeignKey("practice_items.id"), nullable=False)

    started_at = Column(DateTime, nullable=False)
    ended_at = Column(DateTime, nullable=False)
    duration_seconds = Column(Float, nullable=False)

    score = Column(Float, nullable=False)
    success = Column(Boolean, default=False)

    num_corrections = Column(Integer, default=0)
    num_undos = Column(Integer, default=0)
    shakiness = Column(Float, default=0.0)

    predicted_mood = Column(String(30), nullable=True)
    stress_level = Column(Float, default=0.0)  # 0 to 1

    coach_comment = Column(Text, nullable=True)
    extra_json = Column(Text, nullable=True)  # store JSON string

    user = relationship("User", back_populates="attempts")
    practice_item = relationship("PracticeItem", back_populates="attempts")


# Create tables (dev-only)
Base.metadata.create_all(bind=engine)

# ------------------------------------------------------------------------------------
# Pydantic SCHEMAS
# ------------------------------------------------------------------------------------

class AttemptCreate(CanvasDimensions):
    user_name: str
    user_age: Optional[int] = None

    item_type: str  # LETTER or SHAPE
    item_label: str  # e.g. "A", "Circle"

    started_at: datetime
    ended_at: datetime

    num_corrections: int = 0
    num_undos: int = 0

    face_mood: Optional[str] = None  # Accepted for legacy clients and ignored.

    # Optional final drawing snapshot
    drawing_base64: Optional[str] = None

    # Webcam face snapshots (data:image/png;base64,...)
    face_snapshots: List[Annotated[str, Field(max_length=MAX_ENCODED_LENGTH)]] = Field(
        default_factory=list, max_length=MAX_SNAPSHOTS,
    )
    face_expression_consent: StrictBool = False

    trajectory: List[TrajectoryPoint] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def discard_unconsented_snapshots(cls, raw):
        if isinstance(raw, dict) and "face_snapshots" in raw and raw.get("face_expression_consent") is not True:
            return {**raw, "face_snapshots": []}
        return raw


class AttemptResponse(BaseModel):
    id: int
    score: float
    success: bool
    predicted_mood: Optional[str]
    stress_level: float
    coach_comment: Optional[str]
    recognition: dict[str, str | float | None] | None = None
    experimental_expression: str | None = None


class SummaryStats(BaseModel):
    total_attempts: int
    total_time_seconds: float
    avg_score: float
    success_rate: float
    mood_counts: Dict[str, int]
    practice: dict[str, Any] = Field(default_factory=dict)


class ProgressPoint(BaseModel):
    date: str
    avg_score: float
    total_attempts: int
    total_time_seconds: float
    avg_stress_level: float
    comparable_avg_score: float | None = None
    comparable_attempts: int = 0
    avg_interaction_difficulty: float | None = None


class ProgressStats(BaseModel):
    points: List[ProgressPoint]


class ItemStats(BaseModel):
    item_type: str
    label: str
    attempts: int
    avg_score: float
    success_rate: float
    avg_duration_seconds: float
    avg_stress_level: float


class ItemsStatsResponse(BaseModel):
    items: List[ItemStats]


class UserSummary(BaseModel):
    name: str
    age: Optional[int]
    created_at: datetime
    total_attempts: int
    avg_score: float
    avg_stress_level: float
    last_attempt_at: Optional[datetime]
    comparable_avg_score: float | None = None


class AttemptHistoryItem(BaseModel):
    id: int
    user_name: str
    item_type: str
    item_label: str
    started_at: datetime
    ended_at: datetime
    duration_seconds: float
    score: float
    success: bool
    predicted_mood: Optional[str]
    stress_level: float
    scoring_version: str = "legacy"


# ------------------------------------------------------------------------------------
# Drawing / Shakiness / Stress helpers
# ------------------------------------------------------------------------------------

# DEEP LEARNING: Quality CNN for letters/shapes
# ------------------------------------------------------------------------------------

_quality_model: Optional[QualityCNN] = None
_quality_device = torch.device("cpu")
_quality_checkpoint = checkpoint_info("missing")
_quality_error: str | None = None


def _load_quality_model():
    global _quality_model, _quality_checkpoint, _quality_error
    _quality_model = None
    _quality_checkpoint = checkpoint_info("missing", filename=QUALITY_MODEL_PATH.name)
    _quality_error = None
    if not QUALITY_MODEL_PATH.exists():
        _quality_error = "The active checkpoint file is missing."
        logger.warning("Quality model not found at %s. Geometry scoring is available.", QUALITY_MODEL_PATH)
        return

    try:
        content = QUALITY_MODEL_PATH.read_bytes()
        model, metadata = load_quality_checkpoint(BytesIO(content))
        model.to(_quality_device)
    except (OSError, RuntimeError, KeyError, ValueError, TypeError, EOFError, UnpicklingError) as error:
        _quality_checkpoint = checkpoint_info("incompatible", filename=QUALITY_MODEL_PATH.name)
        _quality_error = f"Checkpoint initialization failed ({type(error).__name__}). See the backend log for details."
        logger.exception("Quality checkpoint initialization failed at %s. Geometry scoring is available.", QUALITY_MODEL_PATH)
        return
    _quality_model = model
    config = metadata["training_config"]
    _quality_checkpoint = checkpoint_info(
        "available", filename=QUALITY_MODEL_PATH.name, sha256=hashlib.sha256(content).hexdigest(),
        architecture_version=metadata["architecture_version"], best_epoch=metadata.get("best_epoch"),
        training_protocol=config.get("protocol"), dataset_version=config.get("dataset_version"), seed=config.get("seed"),
        training_torch=config.get("torch_version"), validation_macro_f1=metadata["validation_metrics"]["macro_f1"],
    )
    logger.info("Loaded quality model from %s", QUALITY_MODEL_PATH)


def current_quality_checkpoint():
    if _quality_model is None and _quality_checkpoint["status"] == "available":
        return checkpoint_info("missing", filename=QUALITY_MODEL_PATH.name)
    return _quality_checkpoint


def canonical_shape_label(label: str) -> Optional[str]:
    if not label:
        return None
    name = label.strip().upper()
    if "CIR" in name:
        return "CIRCLE"
    if "SQU" in name or "CARRE" in name:
        return "SQUARE"
    if "TRI" in name:
        return "TRIANGLE"
    if "STAR" in name or "ETOILE" in name:
        return "STAR"
    if name in SHAPE_LABELS:
        return name
    return None


def letter_shape_to_class_index(item_type: str, item_label: str) -> Optional[int]:
    t = item_type.strip().upper()

    if t == "LETTER":
        ch = item_label.strip().upper()[:1]
        return LABEL_TO_INDEX.get(f"LETTER:{ch}")

    if t == "SHAPE":
        name = canonical_shape_label(item_label)
        return LABEL_TO_INDEX.get(f"SHAPE:{name}")

    return None


# load model at import
_load_quality_model()

# ------------------------------------------------------------------------------------
app = FastAPI(title="Kid Drawing Coach API")
app.add_middleware(LabBodyLimit)
app.include_router(create_vision_router(
    lambda: _quality_model,
    current_quality_checkpoint,
    letter_shape_to_class_index,
    EVALUATION_DIR,
))


@app.get("/api/model/status")
def model_status():
    checkpoint = current_quality_checkpoint()
    report = read_evaluation(EVALUATION_DIR, checkpoint)
    return {
        "loaded": _quality_model is not None,
        "checkpoint_filename": checkpoint.get("filename", QUALITY_MODEL_PATH.name),
        "model_version": checkpoint.get("architecture_version"),
        "preprocessing_version": checkpoint["preprocessing_version"],
        "device": str(_quality_device) if _quality_model is not None else None,
        "num_classes": len(CLASS_NAMES),
        "evaluation_artifacts_available": report.get("checkpoint_match") is True,
        "initialization_error": _quality_error,
    }

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip() for origin in os.environ.get("KIDS_COACH_CORS_ORIGINS", "").split(",")
        if origin.strip()
    ],
    allow_origin_regex=r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_or_create_user(db: Session, name: str, age: Optional[int]) -> User:
    user = db.query(User).filter(User.name == name).first()
    if user:
        return user
    user = User(name=name, age=age)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def get_or_create_item(db: Session, item_type: str, label: str) -> PracticeItem:
    item = (
        db.query(PracticeItem)
        .filter(PracticeItem.item_type == item_type.upper(), PracticeItem.label == label)
        .first()
    )
    if item:
        return item
    item = PracticeItem(item_type=item_type.upper(), label=label, difficulty=1)
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


@app.exception_handler(RequestValidationError)
async def handle_request_validation(_request: Request, exc: RequestValidationError):
    # JSON error responses cannot echo NaN or infinity as numeric values.
    detail = jsonable_encoder(
        [{k: v for k, v in error.items() if k != "input"} for error in exc.errors()],
        custom_encoder={float: lambda value: value if math.isfinite(value) else str(value)},
    )
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/api/features")
def features():
    return {"experimental_expression": FER_ENABLED}


def _metadata(attempt):
    try:
        value = json.loads(attempt.extra_json or "{}")
        return value if isinstance(value, dict) else {}
    except ValueError:
        return {}


def _current_scores(attempts):
    return [a.score for a in attempts if _metadata(a).get("scoring_version") == SCORING_VERSION]


def _legacy_stress(attempts):
    measured = [a.stress_level for a in attempts if "interaction" not in _metadata(a) and a.stress_level is not None]
    return sum(measured) / len(measured) if measured else 0.


class ExplainRequest(CanvasDimensions):
  item_type: str
  item_label: str
  trajectory: List[TrajectoryPoint] = Field(max_length=8192)


class ExplainResponseModel(BaseModel):
  saliency_image: str
  predicted_label: Optional[str]
  predicted_confidence: float
  match_confidence: float


@app.post("/api/explain", response_model=ExplainResponseModel)
def explain_attempt(payload: ExplainRequest, request: Request):
    if not payload.trajectory:
        raise HTTPException(status_code=400, detail="Empty trajectory")
    if _quality_model is None:
        raise HTTPException(
            status_code=503,
            detail="Drawing explanations are unavailable until a compatible quality model is loaded.",
        )

    with lab_limiter.slot(request):
        img_b64, pred_label, pred_conf, match_conf = legacy_saliency(
            _quality_model, payload.trajectory, payload.canvas_size,
            letter_shape_to_class_index(payload.item_type, payload.item_label),
        )

    return ExplainResponseModel(
        saliency_image=img_b64,
        predicted_label=pred_label,
        predicted_confidence=pred_conf,
        match_confidence=match_conf,
    )


@app.post("/api/attempts", response_model=AttemptResponse)
def create_attempt(payload: AttemptCreate, db: Session = Depends(get_db)):
    user = get_or_create_user(db, payload.user_name, payload.user_age)
    item = get_or_create_item(db, payload.item_type, payload.item_label)
    index = letter_shape_to_class_index(payload.item_type, payload.item_label)
    recognition = None
    target_confidence = None
    success = False
    if _quality_model is not None and payload.trajectory and index is not None:
        _, tensor = cnn_input(payload.trajectory, payload.canvas_size)
        prediction = predict_tensor(_quality_model, tensor, index)
        best = prediction["top_five"][0]
        target_confidence = prediction["target_confidence"]
        success = best["label"] == CLASS_NAMES[index] and best["confidence"] >= .5
        recognition = {
            "predicted_label": best["label"].split(":", 1)[1],
            "predicted_confidence": best["confidence"],
            "target_confidence": target_confidence,
        }
    # Retain the numeric legacy API field. In this increment it is classifier
    # target probability only, and the drawing UI reports recognition separately.
    score = 100 * target_confidence if target_confidence is not None else 0.
    comment = ("Target recognized." if success else
               "Try another drawing of the target." if recognition else "Drawing saved. Recognition unavailable.")
    expression = experimental_expression(payload.face_expression_consent, payload.face_snapshots)
    attempt = Attempt(
        user_id=user.id, practice_item_id=item.id,
        started_at=payload.started_at, ended_at=payload.ended_at,
        duration_seconds=max(0., (payload.ended_at - payload.started_at).total_seconds()),
        score=score, success=success, num_corrections=payload.num_corrections, num_undos=payload.num_undos,
        shakiness=0., stress_level=0., predicted_mood=None, coach_comment=comment,
        extra_json=json.dumps({"scoring_version": SCORING_VERSION, "recognition": recognition}),
    )
    db.add(attempt)
    db.commit()
    db.refresh(attempt)
    return AttemptResponse(id=attempt.id, score=score, success=success, predicted_mood=None,
                           stress_level=0., coach_comment=comment, recognition=recognition,
                           experimental_expression=expression)


@app.get("/api/stats/summary", response_model=SummaryStats)
def get_summary_stats(user_name: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(Attempt)
    if user_name:
        user = db.query(User).filter(User.name == user_name).first()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        query = query.filter(Attempt.user_id == user.id)

    attempts = query.all()
    if not attempts:
        return SummaryStats(
            total_attempts=0,
            total_time_seconds=0.0,
            avg_score=0.0,
            success_rate=0.0,
            mood_counts={},
        )

    total_attempts = len(attempts)
    total_time = sum(a.duration_seconds for a in attempts)
    avg_score = sum(a.score for a in attempts) / total_attempts
    success_rate = sum(1 for a in attempts if a.success) / total_attempts * 100.0

    mood_counts: Dict[str, int] = {}
    for a in attempts:
        if "interaction" in _metadata(a):
            continue
        mood_val = a.predicted_mood or "UNKNOWN"
        mood_counts[mood_val] = mood_counts.get(mood_val, 0) + 1

    return SummaryStats(
        total_attempts=total_attempts,
        total_time_seconds=total_time,
        avg_score=avg_score,
        success_rate=success_rate,
        mood_counts=mood_counts,
    )


@app.get("/api/stats/progress", response_model=ProgressStats)
def get_progress_stats(user_name: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(Attempt)
    if user_name:
        user = db.query(User).filter(User.name == user_name).first()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        query = query.filter(Attempt.user_id == user.id)

    attempts = query.order_by(Attempt.started_at.asc()).all()
    buckets: Dict[str, List[Attempt]] = {}

    for a in attempts:
        key = a.started_at.date().isoformat()
        buckets.setdefault(key, []).append(a)

    points: List[ProgressPoint] = []
    for date_str, bucket in sorted(buckets.items()):
        total_attempts = len(bucket)
        total_time = sum(a.duration_seconds for a in bucket)
        avg_score = sum(a.score for a in bucket) / total_attempts
        avg_stress = _legacy_stress(bucket)
        comparable = _current_scores(bucket)
        points.append(
            ProgressPoint(
                date=date_str,
                avg_score=avg_score,
                total_attempts=total_attempts,
                total_time_seconds=total_time,
                avg_stress_level=avg_stress,
                comparable_avg_score=sum(comparable) / len(comparable) if comparable else None,
                comparable_attempts=len(comparable),
            )
        )

    return ProgressStats(points=points)


class FrustratingItem(BaseModel):
    item_type: str
    label: str
    attempts: int
    avg_score: float
    avg_stress: float


class SuggestionModel(BaseModel):
    item_type: str
    label: str
    reason: str


class StudentGamification(BaseModel):
    level: int
    stars: int
    badges: List[str]
    today_attempts: int
    today_goal: int


class StudentInsightsResponse(BaseModel):
    user_name: str
    avg_score: float
    avg_stress: float
    success_rate: float
    frustrating_items: List[FrustratingItem]
    suggestions: List[SuggestionModel]
    gamification: StudentGamification
    practice: dict[str, Any] = Field(default_factory=dict)


def _compute_student_insights(
    user: User, db: Session
) -> StudentInsightsResponse:
    attempts = (
        db.query(Attempt)
        .join(PracticeItem, Attempt.practice_item_id == PracticeItem.id)
        .filter(Attempt.user_id == user.id)
        .order_by(Attempt.started_at.asc())
        .all()
    )

    count = len(attempts)
    score = sum(row.score for row in attempts) / count if count else 0.
    success = 100 * sum(row.success for row in attempts) / count if count else 0.
    return StudentInsightsResponse(
        user_name=user.name, avg_score=score, avg_stress=_legacy_stress(attempts), success_rate=success,
        frustrating_items=[], suggestions=[], gamification=StudentGamification(
            level=max(1, min(5, int(score // 20) + 1)), stars=min(4, int(success // 25)),
            badges=[], today_attempts=sum(row.started_at.date() == date.today() for row in attempts), today_goal=5,
        ),
    )


@app.get("/api/insights/student", response_model=StudentInsightsResponse)
def get_student_insights(
    user_name: str, db: Session = Depends(get_db)
):
    user = db.query(User).filter(User.name == user_name).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    return _compute_student_insights(user, db)


@app.get("/api/stats/by-item", response_model=ItemsStatsResponse)
def get_stats_by_item(user_name: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(Attempt).join(PracticeItem)
    if user_name:
        user = db.query(User).filter(User.name == user_name).first()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        query = query.filter(Attempt.user_id == user.id)

    attempts = query.all()
    by_item: Dict[int, List[Attempt]] = {}
    item_map: Dict[int, PracticeItem] = {}

    for a in attempts:
        pid = a.practice_item_id
        by_item.setdefault(pid, []).append(a)
        item_map[pid] = a.practice_item

    items_stats: List[ItemStats] = []
    for pid, bucket in by_item.items():
        item = item_map[pid]
        attempts_count = len(bucket)
        avg_score = sum(a.score for a in bucket) / attempts_count
        success_rate = sum(1 for a in bucket if a.success) / attempts_count * 100.0
        avg_duration = sum(a.duration_seconds for a in bucket) / attempts_count
        avg_stress = _legacy_stress(bucket)

        items_stats.append(
            ItemStats(
                item_type=item.item_type,
                label=item.label,
                attempts=attempts_count,
                avg_score=avg_score,
                success_rate=success_rate,
                avg_duration_seconds=avg_duration,
                avg_stress_level=avg_stress,
            )
        )

    return ItemsStatsResponse(items=items_stats)


@app.get("/api/users/with-stats", response_model=List[UserSummary])
def get_users_with_stats(db: Session = Depends(get_db)):
    users = db.query(User).all()
    summaries: List[UserSummary] = []

    for u in users:
        atts = db.query(Attempt).filter(Attempt.user_id == u.id).all()
        if atts:
            total = len(atts)
            avg_score = sum(a.score for a in atts) / total
            avg_stress = _legacy_stress(atts)
            last_at = max(a.started_at for a in atts)
        else:
            total = 0
            avg_score = 0.0
            avg_stress = 0.0
            last_at = None

        summaries.append(
            UserSummary(
                name=u.name,
                age=u.age,
                created_at=u.created_at,
                total_attempts=total,
                avg_score=avg_score,
                avg_stress_level=avg_stress,
                last_attempt_at=last_at,
                comparable_avg_score=sum(comparable) / len(comparable) if (comparable := _current_scores(atts)) else None,
            )
        )

    return summaries


@app.get("/api/attempts/history", response_model=List[AttemptHistoryItem])
def get_attempts_history(
    user_name: Optional[str] = None,
    db: Session = Depends(get_db),
):
    query = (
        db.query(Attempt, User, PracticeItem)
        .join(User, Attempt.user_id == User.id)
        .join(PracticeItem, Attempt.practice_item_id == PracticeItem.id)
    )
    if user_name:
        query = query.filter(User.name == user_name)

    rows = query.order_by(Attempt.started_at.desc()).all()
    items: List[AttemptHistoryItem] = []

    for a, u, item in rows:
        metadata = _metadata(a)
        scoring_version = metadata.get("scoring_version")
        items.append(
            AttemptHistoryItem(
                id=a.id,
                user_name=u.name,
                item_type=item.item_type,
                item_label=item.label,
                started_at=a.started_at,
                ended_at=a.ended_at,
                duration_seconds=a.duration_seconds,
                score=a.score,
                success=a.success,
                predicted_mood=a.predicted_mood,
                stress_level=a.stress_level,
                scoring_version=scoring_version if isinstance(scoring_version, str) else "legacy",
            )
        )

    return items

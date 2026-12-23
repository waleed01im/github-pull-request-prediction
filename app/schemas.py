
from datetime import datetime
from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    repo_id: int = Field(gt=0)
    user_login: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=500)
    created_at: datetime

    @field_validator("user_login", "title")
    @classmethod
    def strip_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be empty.")
        return value

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include a timezone.")
        return value


class PredictionResponse(BaseModel):
    prediction: str
    merge_probability: float
    rejection_probability: float

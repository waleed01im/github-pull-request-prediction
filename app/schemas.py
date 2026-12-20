"""Request / response models for the prediction API."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    repo: str = Field(min_length=3, max_length=100, examples=["vercel/next.js"])
    title: str = Field(min_length=3, max_length=300, examples=["Fix hydration error in app router"])
    author: str | None = Field(default=None, max_length=100, description="GitHub login (optional)")
    opened_at: datetime | None = Field(default=None, description="defaults to now (UTC)")

    @field_validator("repo", "title")
    @classmethod
    def strip_text(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("must have at least 3 characters")
        return value

    @field_validator("author")
    @classmethod
    def clean_author(cls, value: str | None) -> str | None:
        value = (value or "").strip().lstrip("@")
        return value or None


class PredictResponse(BaseModel):
    merged_probability: float
    prediction: Literal["merged", "rejected"]
    repo_merge_rate: float | None
    repo_prs: int
    author_known: bool
    author_prs: int
    author_merge_rate: float | None
    model: str


class RepoInfo(BaseModel):
    name: str
    language: str | None
    prs: int
    merge_rate: float


class ModelInfo(BaseModel):
    model: str
    trained_at: str
    snapshot_at: str
    train_rows: int
    test_rows: int
    test_roc_auc: float | None
    test_f1: float | None
    baseline_roc_auc: float | None
    note: str
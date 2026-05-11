"""Shared data types for ASR evaluation."""

from __future__ import annotations

from pydantic import BaseModel


class EvalResult(BaseModel):
    """Structured result of an ASR evaluation."""

    audio_file: str
    qwen_result: str
    funasr_result: str
    cer: float
    wer: float
    semantic_score: float | None = None
    verdict: str = ""
    details: dict | None = None


class EvalError(BaseModel):
    """Error response when evaluation fails."""

    audio_file: str
    error: str
    detail: str | None = None

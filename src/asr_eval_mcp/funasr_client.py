"""Fun-ASR client via Alibaba Cloud DashScope API.

Uses the hosted Fun-ASR service — no local model deployment needed.
"""

from __future__ import annotations

import base64
import logging
import os
import time
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

FUNASR_MODEL = os.environ.get("FUNASR_MODEL", "paraformer-v1")
API_BASE = "https://dashscope.aliyuncs.com/api/v1"


def transcribe_with_funasr(
    audio_path: str,
    api_key: str | None = None,
    language: str = "zh",
) -> str:
    """Transcribe an audio file using Alibaba Cloud Fun-ASR.

    Args:
        audio_path: Absolute path to the audio file (.wav, .mp3, etc.)
        api_key: DashScope API key (falls back to DASHSCOPE_API_KEY env var)
        language: "zh" or "en"

    Returns:
        Transcribed text string

    Raises:
        RuntimeError: If transcription fails
    """
    api_key = api_key or os.environ.get("DASHSCOPE_API_KEY", "")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not set")

    file_path = Path(audio_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    audio_data = file_path.read_bytes()
    file_type = file_path.suffix.lstrip(".")
    audio_b64 = base64.b64encode(audio_data).decode("utf-8")

    task_id = _submit_task(audio_b64, file_type, api_key)
    return _poll_result(task_id, api_key)


def _submit_task(audio_b64: str, file_type: str, api_key: str) -> str:
    """Submit async transcription task."""
    resp = httpx.post(
        f"{API_BASE}/services/audio/asr/transcription",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
        },
        json={
            "model": FUNASR_MODEL,
            "input": {
                "file_urls": [f"data:audio/{file_type};base64,{audio_b64}"]
            },
            "parameters": {"format": file_type},
        },
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    if data.get("code"):
        raise RuntimeError(f"Task submit failed: {data.get('message')}")
    return data["output"]["task_id"]


def _poll_result(task_id: str, api_key: str) -> str:
    """Poll task result and extract transcription text."""
    for _ in range(60):
        time.sleep(2)
        resp = httpx.get(
            f"{API_BASE}/tasks/{task_id}",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        status = data.get("output", {}).get("task_status", "")

        if status == "SUCCEEDED":
            results = data.get("output", {}).get("results", [{}])
            transcription_url = results[0].get("transcription_url", "")
            if not transcription_url:
                raise RuntimeError("No transcription_url in result")
            text_resp = httpx.get(transcription_url, timeout=30)
            text_resp.raise_for_status()
            text_data = text_resp.json()
            transcripts = text_data.get("transcripts", [{}])
            text = transcripts[0].get("text", "")
            return text.strip()
        elif status == "FAILED":
            raise RuntimeError(f"Task failed: {data.get('output', {}).get('message')}")

    raise RuntimeError("Fun-ASR transcription timed out")

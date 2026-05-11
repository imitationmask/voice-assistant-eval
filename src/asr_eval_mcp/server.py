"""ASR-Eval MCP Server — FastMCP entrypoint.

Usage:
    fastmcp run src/asr_eval_mcp/server.py
    # or with uv:
    uv run src/asr_eval_mcp/server.py
"""

from __future__ import annotations

import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from fastmcp import FastMCP

# Load .env from project root (parent of src/)
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from asr_eval_mcp.funasr_client import transcribe_with_funasr
from asr_eval_mcp.metrics import (
    compute_cer,
    compute_edit_details,
    compute_wer,
    semantic_score,
    verdict_from_scores,
)
from asr_eval_mcp.qwen_client import transcribe_with_qwen
from asr_eval_mcp.models import EvalError, EvalResult

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

mcp = FastMCP(name="asr-eval")


def _run_sync(fn, *args, **kwargs):
    """Run a synchronous function in a thread pool."""
    loop = asyncio.get_event_loop()
    with ThreadPoolExecutor() as pool:
        return loop.run_in_executor(pool, lambda: fn(*args, **kwargs))


@mcp.tool()
async def evaluate_asr(
    audio_path: str,
    reference_text: str | None = None,
    language: str = "zh",
    use_semantic_scoring: bool = True,
) -> EvalResult | EvalError:
    """Evaluate FunASR speech recognition against Qwen3-ASR ground truth.

    Args:
        audio_path: Absolute path to the audio file (.wav, .mp3, etc.)
        reference_text: Optional pre-existing ground truth text. If provided,
            skips Qwen3-ASR transcription.
        language: Language code — "zh" (Chinese) or "en" (English)
        use_semantic_scoring: Whether to use Qwen LLM for semantic similarity scoring

    Returns:
        EvalResult with CER, WER, semantic score, and verdict;
        or EvalError if evaluation fails.
    """
    # Validate input
    path = Path(audio_path)
    if not path.exists():
        return EvalError(audio_file=audio_path, error="File not found", detail=str(path))
    if not path.is_file():
        return EvalError(audio_file=audio_path, error="Not a file", detail=str(path))

    qwen_text = ""
    funasr_text = ""

    try:
        if reference_text:
            qwen_text = reference_text
        else:
            # Transcribe with Qwen3-ASR (ground truth)
            logger.info("Transcribing with Qwen3-ASR...")
            qwen_text = await _run_sync(
                transcribe_with_qwen,
                audio_path,
                language=language,
            )
            logger.info(f"Qwen3-ASR result: {qwen_text[:100]}")

        # Transcribe with FunASR (candidate)
        logger.info("Transcribing with FunASR...")
        funasr_text = await _run_sync(
            transcribe_with_funasr,
            audio_path,
            language=language,
        )
        logger.info(f"FunASR result: {funasr_text[:100]}")

        # Compute metrics
        cer = compute_cer(qwen_text, funasr_text)
        wer = compute_wer(qwen_text, funasr_text)
        details = compute_edit_details(qwen_text, funasr_text)

        # Semantic scoring
        sem_score = None
        if use_semantic_scoring and qwen_text and funasr_text:
            api_key = os.environ.get("DASHSCOPE_API_KEY", "")
            try:
                sem_score = await semantic_score(qwen_text, funasr_text, api_key=api_key)
            except Exception as e:
                logger.warning(f"Semantic scoring failed: {e}")

        result = EvalResult(
            audio_file=audio_path,
            qwen_result=qwen_text,
            funasr_result=funasr_text,
            cer=cer,
            wer=wer,
            semantic_score=sem_score,
            verdict=verdict_from_scores(cer, wer, sem_score),
            details=details,
        )
        return result

    except Exception as e:
        return EvalError(
            audio_file=audio_path,
            error="Evaluation failed",
            detail=str(e),
        )


if __name__ == "__main__":
    mcp.run()

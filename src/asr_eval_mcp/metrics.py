"""CER, WER computation and LLM semantic scoring."""

from __future__ import annotations

import editdistance
import httpx

from asr_eval_mcp.models import EvalResult


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate — used for Chinese text."""
    ref_chars = list(reference.strip())
    hyp_chars = list(hypothesis.strip())
    if not ref_chars:
        return 1.0 if hyp_chars else 0.0
    distance = editdistance.eval(ref_chars, hyp_chars)
    return round(distance / len(ref_chars), 4)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate — used for English text."""
    ref_words = reference.strip().split()
    hyp_words = hypothesis.strip().split()
    if not ref_words:
        return 1.0 if hyp_words else 0.0
    distance = editdistance.eval(ref_words, hyp_words)
    return round(distance / len(ref_words), 4)


def compute_edit_details(reference: str, hypothesis: str, mode: str = "char") -> dict:
    """Compute insertion, deletion, substitution counts."""
    if mode == "char":
        seq_ref = list(reference.strip())
        seq_hyp = list(hypothesis.strip())
    else:
        seq_ref = reference.strip().split()
        seq_hyp = hypothesis.strip().split()

    n, m = len(seq_ref), len(seq_hyp)
    # DP for Levenshtein with backtrace
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq_ref[i - 1] == seq_hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    insertions = deletions = substitutions = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and seq_ref[i - 1] == seq_hyp[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            substitutions += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1

    return {"insertions": insertions, "deletions": deletions, "substitutions": substitutions}


async def semantic_score(
    reference: str,
    hypothesis: str,
    model: str = "qwen-plus",
    api_key: str | None = None,
) -> float:
    """Use Qwen LLM to evaluate semantic similarity between two texts.

    Returns a score in [0, 1].
    """
    prompt = (
        "请对比以下两段文本的语义相似度，只给出0到100之间的整数分数。\n"
        f"标准文本：{reference}\n"
        f"待评文本：{hypothesis}\n"
        "只输出一个数字，不要输出其他内容。"
    )

    api_key = api_key or ""
    resp = await httpx.AsyncClient(timeout=30.0).post(
        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        },
    )
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"].strip()
    # Extract numeric score
    try:
        score = float(content)
    except ValueError:
        # Fallback: try to find a number in the response
        import re
        match = re.search(r"(\d+(?:\.\d+)?)", content)
        score = float(match.group(1)) if match else 50.0
    return round(score / 100.0, 4)


def verdict_from_scores(cer: float, wer: float, semantic: float | None) -> str:
    """Generate a human-readable verdict from evaluation scores."""
    if semantic is not None:
        combined = cer * 0.3 + wer * 0.3 + (1 - semantic) * 0.4
    else:
        combined = (cer + wer) / 2

    if combined < 0.05:
        return "优秀"
    if combined < 0.15:
        return "良好"
    if combined < 0.30:
        return "一般"
    return "较差"

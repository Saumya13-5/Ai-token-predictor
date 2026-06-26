"""Unit tests for core/tokenizer.py — 5 levels of increasing complexity."""

import pytest
from token_expense_predictor.core.tokenizer import count_tokens


# ---------------------------------------------------------------------------
# Level 1 — trivial / empty input
# ---------------------------------------------------------------------------
def test_empty_string_returns_zero():
    assert count_tokens("", "cl100k_base") == 0


# ---------------------------------------------------------------------------
# Level 2 — single word, known encoding
# ---------------------------------------------------------------------------
def test_single_word():
    result = count_tokens("hello", "cl100k_base")
    assert result == 1


# ---------------------------------------------------------------------------
# Level 3 — short sentence, known encoding
# ---------------------------------------------------------------------------
def test_short_sentence():
    # tiktoken encodes this as exactly 9 tokens
    text = "What is the capital city of France?"
    result = count_tokens(text, "cl100k_base")
    assert result == 8


# ---------------------------------------------------------------------------
# Level 4 — fallback triggered by invalid encoding
# ---------------------------------------------------------------------------
def test_fallback_on_invalid_encoding():
    text = "This is a test sentence for fallback."          # len = 37
    result = count_tokens(text, "nonexistent_encoding_xyz")
    assert result == len(text) // 4                         # == 9


# ---------------------------------------------------------------------------
# Level 5 — long prompt, verify tiktoken vs fallback are in reasonable range
# ---------------------------------------------------------------------------
def test_long_prompt_tiktoken_vs_fallback():
    text = (
        "You are a senior Python engineer. Your task is to design a modular, "
        "production-quality REST API using FastAPI and PostgreSQL. "
        "Include authentication, rate limiting, and OpenAPI documentation. "
        "Provide a full project structure, key module responsibilities, "
        "and example code for the main entry point and one sample endpoint."
    ) * 3  # repeat to make it longer

    tiktoken_result = count_tokens(text, "cl100k_base")
    fallback_result = count_tokens(text, "bad_encoding")

    # Both should be > 0
    assert tiktoken_result > 0
    assert fallback_result > 0

    # tiktoken is more accurate; fallback (len//4) should be within 50% of it
    ratio = abs(tiktoken_result - fallback_result) / tiktoken_result
    assert ratio < 0.5, (
        f"Fallback too far from tiktoken: tiktoken={tiktoken_result}, "
        f"fallback={fallback_result}, ratio={ratio:.2f}"
    )
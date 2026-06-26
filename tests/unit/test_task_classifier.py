"""Unit tests for core/task_classifier.py — 5 levels of increasing complexity."""

import pytest
from token_expense_predictor.core.task_classifier import classify_task
from token_expense_predictor.models.schemas import TaskType


# ---------------------------------------------------------------------------
# Level 1 — empty input, expect OTHER with low confidence
# ---------------------------------------------------------------------------
def test_empty_prompt_returns_other():
    task, confidence = classify_task("")
    assert task == TaskType.OTHER
    assert confidence == 0.3


# ---------------------------------------------------------------------------
# Level 2 — single strong keyword, unambiguous task
# ---------------------------------------------------------------------------
def test_single_keyword_coding():
    task, confidence = classify_task("Write a function to reverse a string.")
    assert task == TaskType.CODING
    assert 0.0 < confidence <= 1.0


def test_single_keyword_summarization():
    task, confidence = classify_task("Please summarize this article for me.")
    assert task == TaskType.SUMMARIZATION
    assert 0.0 < confidence <= 1.0


# ---------------------------------------------------------------------------
# Level 3 — multi-keyword prompt, dominant task should win
# ---------------------------------------------------------------------------
def test_multi_keyword_coding_wins():
    task, confidence = classify_task(
        "Implement a Python class with import statements and refactor the algorithm."
    )
    assert task == TaskType.CODING
    assert confidence >= 0.67  # at least 2/_MAX_MATCHES hits


def test_multi_keyword_reasoning():
    task, confidence = classify_task(
        "Analyze and compare these two approaches. Why is one better? Evaluate the tradeoffs."
    )
    assert task == TaskType.REASONING
    assert confidence >= 0.67


# ---------------------------------------------------------------------------
# Level 4 — ambiguous prompt, verify confidence is bounded
# ---------------------------------------------------------------------------
def test_confidence_always_between_0_and_1():
    prompts = [
        "What is a function?",
        "Write a story about an algorithm.",
        "Summarize why this code fails.",
        "Who wrote this script and how does it work?",
    ]
    for prompt in prompts:
        task, confidence = classify_task(prompt)
        assert 0.0 <= confidence <= 1.0, (
            f"Confidence out of bounds for prompt: '{prompt}' → {confidence}"
        )
        assert isinstance(task, TaskType)


# ---------------------------------------------------------------------------
# Level 5 — long complex prompt, correct dominant task detected
# ---------------------------------------------------------------------------
def test_long_coding_prompt():
    prompt = (
        "You are a senior Python engineer. Implement a REST API using FastAPI. "
        "Write the code for authentication, define the class structure, "
        "add import statements, and refactor the existing algorithm for performance. "
        "Also write a script to run the API server."
    )
    task, confidence = classify_task(prompt)
    assert task == TaskType.CODING
    assert confidence == 1.0  # should hit _MAX_MATCHES (3+)


def test_long_creative_prompt():
    prompt = (
        "Write a short story about a poet who imagines a fictional world. "
        "Generate a narrative with vivid descriptions and creative lyric passages."
    )
    task, confidence = classify_task(prompt)
    assert task == TaskType.CREATIVE
    assert confidence >= 0.67
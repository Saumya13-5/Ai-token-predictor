"""Unit tests for core/confidence.py — 5 levels of increasing complexity."""

import pytest
from token_expense_predictor.core.confidence import compute_prompt_quality_score
from token_expense_predictor.models.schemas import TaskType, OutputFormat


# ---------------------------------------------------------------------------
# Level 1 — output always clamped between 0.0 and 1.0
# ---------------------------------------------------------------------------
def test_score_always_in_valid_range():
    score = compute_prompt_quality_score(
        prompt="do something",
        task_type=TaskType.OTHER,
        task_certainty=0.0,
        output_format=OutputFormat.PLAIN,
    )
    assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# Level 2 — very short / vague prompt scores lower than clear prompt
# ---------------------------------------------------------------------------
def test_vague_prompt_scores_low():
    score = compute_prompt_quality_score(
        prompt="stuff etc maybe",
        task_type=TaskType.OTHER,
        task_certainty=0.3,
        output_format=OutputFormat.PLAIN,
    )
    assert score < 0.5


def test_clear_prompt_scores_higher_than_vague():
    vague = compute_prompt_quality_score(
        prompt="something etc",
        task_type=TaskType.OTHER,
        task_certainty=0.3,
        output_format=OutputFormat.PLAIN,
    )
    clear = compute_prompt_quality_score(
        prompt="Summarize the following article in 3 bullet points.",
        task_type=TaskType.SUMMARIZATION,
        task_certainty=0.9,
        output_format=OutputFormat.LIST,
    )
    assert clear > vague


# ---------------------------------------------------------------------------
# Level 3 — instruction verbs and directive patterns boost score
# ---------------------------------------------------------------------------
def test_instruction_verb_boosts_score():
    without_verb = compute_prompt_quality_score(
        prompt="the capital of France",
        task_type=TaskType.QA,
        task_certainty=0.5,
        output_format=OutputFormat.PLAIN,
    )
    with_verb = compute_prompt_quality_score(
        prompt="explain the capital of France",
        task_type=TaskType.QA,
        task_certainty=0.5,
        output_format=OutputFormat.PLAIN,
    )
    assert with_verb > without_verb


def test_strong_directive_pattern_max_instruction_score():
    score = compute_prompt_quality_score(
        prompt="Generate a report in JSON format for the sales data.",
        task_type=TaskType.CODING,
        task_certainty=0.9,
        output_format=OutputFormat.JSON,
    )
    assert score >= 0.6


# ---------------------------------------------------------------------------
# Level 4 — structured output formats boost constraint score
# ---------------------------------------------------------------------------
def test_structured_format_boosts_score():
    plain_score = compute_prompt_quality_score(
        prompt="List the top 5 Python frameworks.",
        task_type=TaskType.QA,
        task_certainty=0.7,
        output_format=OutputFormat.PLAIN,
    )
    json_score = compute_prompt_quality_score(
        prompt="List the top 5 Python frameworks.",
        task_type=TaskType.QA,
        task_certainty=0.7,
        output_format=OutputFormat.JSON,
    )
    assert json_score > plain_score


@pytest.mark.parametrize("fmt", [
    OutputFormat.JSON,
    OutputFormat.TABLE,
    OutputFormat.CODE,
])
def test_structured_formats_score_above_threshold(fmt):
    score = compute_prompt_quality_score(
        prompt="Analyze and compare these two algorithms step by step.",
        task_type=TaskType.REASONING,
        task_certainty=0.8,
        output_format=fmt,
    )
    assert score >= 0.5


# ---------------------------------------------------------------------------
# Level 5 — high quality prompt scores near maximum possible
# ---------------------------------------------------------------------------
def test_high_quality_prompt_scores_high():
    prompt = (
        "You are a senior data engineer. Analyze the following dataset and "
        "compare the performance of three sorting algorithms. List the results "
        "in a table format with time complexity, space complexity, and use cases. "
        "Limit your response to 300 words and format as a structured table."
    )
    score = compute_prompt_quality_score(
        prompt=prompt,
        task_type=TaskType.REASONING,
        task_certainty=1.0,
        output_format=OutputFormat.TABLE,
    )
    assert score >= 0.65


def test_ambiguity_words_reduce_score():
    clean = compute_prompt_quality_score(
        prompt="Write a Python function to sort a list of integers.",
        task_type=TaskType.CODING,
        task_certainty=0.9,
        output_format=OutputFormat.CODE,
    )
    ambiguous = compute_prompt_quality_score(
        prompt="Write something maybe about stuff and things etc anything.",
        task_type=TaskType.CODING,
        task_certainty=0.9,
        output_format=OutputFormat.CODE,
    )
    assert clean > ambiguous
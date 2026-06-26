"""Unit tests for core/output_predictor.py — 5 levels of increasing complexity."""

import pytest
from token_expense_predictor.core.output_predictor import predict_output_tokens
from token_expense_predictor.models.schemas import TaskType, OutputFormat


# ---------------------------------------------------------------------------
# Level 1 — minimum input, ensure at least 1 token returned
# ---------------------------------------------------------------------------
def test_zero_input_tokens_returns_minimum():
    result = predict_output_tokens(0, TaskType.OTHER, OutputFormat.PLAIN)
    assert result == 1


# ---------------------------------------------------------------------------
# Level 2 — single task type, plain format, verify base multiplier
# ---------------------------------------------------------------------------
def test_coding_plain_format():
    # 100 * 1.2 * 1.0 = 120
    result = predict_output_tokens(100, TaskType.CODING, OutputFormat.PLAIN)
    assert result == 120


def test_summarization_plain_format():
    # 100 * 0.4 * 1.0 = 40
    result = predict_output_tokens(100, TaskType.SUMMARIZATION, OutputFormat.PLAIN)
    assert result == 40


# ---------------------------------------------------------------------------
# Level 3 — format adjustment applied correctly
# ---------------------------------------------------------------------------
def test_coding_code_format():
    # 100 * 1.2 * 1.3 = 156
    result = predict_output_tokens(100, TaskType.CODING, OutputFormat.CODE)
    assert result == 156


def test_qa_json_format():
    # 100 * 0.5 * 1.1 = 55
    result = predict_output_tokens(100, TaskType.QA, OutputFormat.JSON)
    assert result == 55


def test_creative_essay_format():
    # 100 * 1.5 * 1.4 = 210
    result = predict_output_tokens(100, TaskType.CREATIVE, OutputFormat.ESSAY)
    assert result == 210


# ---------------------------------------------------------------------------
# Level 4 — all task types with PLAIN format, verify multipliers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("task_type,expected", [
    (TaskType.CODING,         120),   # 1.2x
    (TaskType.SUMMARIZATION,   40),   # 0.4x
    (TaskType.REASONING,       80),   # 0.8x
    (TaskType.QA,              50),   # 0.5x
    (TaskType.CREATIVE,       150),   # 1.5x
    (TaskType.OTHER,           70),   # 0.7x
])
def test_all_task_types_plain(task_type, expected):
    result = predict_output_tokens(100, task_type, OutputFormat.PLAIN)
    assert result == expected, f"Failed for {task_type}: expected {expected}, got {result}"


# ---------------------------------------------------------------------------
# Level 5 — large input, all format adjustments verified
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("output_format,adjustment", [
    (OutputFormat.PLAIN,  1.0),
    (OutputFormat.LIST,   1.1),
    (OutputFormat.CODE,   1.3),
    (OutputFormat.JSON,   1.1),
    (OutputFormat.TABLE,  1.2),
    (OutputFormat.ESSAY,  1.4),
])
def test_all_formats_large_input(output_format, adjustment):
    input_tokens = 1000
    # REASONING base multiplier = 0.8
    expected = round(input_tokens * 0.8 * adjustment)
    result = predict_output_tokens(input_tokens, TaskType.REASONING, output_format)
    assert result == expected, (
        f"Failed for {output_format}: expected {expected}, got {result}"
    )
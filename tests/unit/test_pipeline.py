"""Unit tests for core/pipeline.py — 5 levels of increasing complexity."""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from token_expense_predictor.core.pipeline import run_pipeline
from token_expense_predictor.models.schemas import (
    PredictionRequest,
    PredictionResult,
    TaskType,
    OutputFormat,
    ModelPricing,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------
MOCK_PRICING = [
    ModelPricing(
        name="gpt-4o",
        input_price_per_1k=0.005,
        output_price_per_1k=0.015,
        encoding="cl100k_base",
        context_window=128000,
    ),
    ModelPricing(
        name="gpt-4o-mini",
        input_price_per_1k=0.00015,
        output_price_per_1k=0.0006,
        encoding="cl100k_base",
        context_window=128000,
    ),
]


@pytest.fixture
def mock_pricing():
    with patch(
        "token_expense_predictor.core.pipeline.load_pricing",
        return_value=MOCK_PRICING,
    ):
        yield


# ---------------------------------------------------------------------------
# Level 1 — result is always a PredictionResult instance
# ---------------------------------------------------------------------------
def test_pipeline_returns_prediction_result(mock_pricing):
    request = PredictionRequest(prompt="What is Python?")
    result = run_pipeline(request)
    assert isinstance(result, PredictionResult)


# ---------------------------------------------------------------------------
# Level 2 — basic field sanity checks
# ---------------------------------------------------------------------------
def test_pipeline_basic_fields(mock_pricing):
    request = PredictionRequest(prompt="Explain how sorting algorithms work.")
    result = run_pipeline(request)

    assert result.input_tokens > 0
    assert result.predicted_output_tokens > 0
    assert result.total_tokens == result.input_tokens + result.predicted_output_tokens
    assert 0.0 <= result.confidence_score <= 1.0
    assert isinstance(result.task_type, TaskType)


# ---------------------------------------------------------------------------
# Level 3 — manual task type override is respected
# ---------------------------------------------------------------------------
def test_pipeline_respects_manual_task_type(mock_pricing):
    request = PredictionRequest(
        prompt="Tell me a story.",
        task_type=TaskType.CODING,  # override classifier
    )
    result = run_pipeline(request)
    assert result.task_type == TaskType.CODING


def test_pipeline_auto_classifies_task(mock_pricing):
    request = PredictionRequest(
        prompt="Write a Python function to sort a list.",
        task_type=None,
    )
    result = run_pipeline(request)
    assert result.task_type == TaskType.CODING


# ---------------------------------------------------------------------------
# Level 4 — target model filtering works correctly
# ---------------------------------------------------------------------------
def test_pipeline_filters_target_models(mock_pricing):
    request = PredictionRequest(
        prompt="Summarize this text briefly.",
        target_models=["gpt-4o"],
    )
    result = run_pipeline(request)
    assert set(result.cost_per_model.keys()) == {"gpt-4o"}


def test_pipeline_all_models_returned_when_no_filter(mock_pricing):
    request = PredictionRequest(prompt="Summarize this text briefly.")
    result = run_pipeline(request)
    assert set(result.cost_per_model.keys()) == {"gpt-4o", "gpt-4o-mini"}


def test_pipeline_cost_values_are_positive(mock_pricing):
    request = PredictionRequest(prompt="Analyze the performance of quicksort.")
    result = run_pipeline(request)
    for model, cost in result.cost_per_model.items():
        assert cost >= 0, f"{model} has negative cost: {cost}"


# ---------------------------------------------------------------------------
# Level 5 — output format affects predicted output tokens
# ---------------------------------------------------------------------------
def test_pipeline_essay_format_produces_more_tokens_than_plain(mock_pricing):
    base_request = PredictionRequest(
        prompt="Explain the theory of relativity in detail.",
        task_type=TaskType.REASONING,
        output_format=OutputFormat.PLAIN,
    )
    essay_request = PredictionRequest(
        prompt="Explain the theory of relativity in detail.",
        task_type=TaskType.REASONING,
        output_format=OutputFormat.ESSAY,
    )
    plain_result = run_pipeline(base_request)
    essay_result = run_pipeline(essay_request)
    assert essay_result.predicted_output_tokens > plain_result.predicted_output_tokens


def test_pipeline_full_flow_high_quality_prompt(mock_pricing):
    prompt = (
        "You are a senior data engineer. Analyze and compare quicksort and mergesort. "
        "List results in a table with time complexity, space complexity, and use cases. "
        "Format as a structured table and limit response to 300 words."
    )
    request = PredictionRequest(
        prompt=prompt,
        task_type=TaskType.REASONING,
        output_format=OutputFormat.TABLE,
        target_models=["gpt-4o"],
    )
    result = run_pipeline(request)

    assert result.input_tokens > 0
    assert result.predicted_output_tokens > 0
    assert result.confidence_score >= 0.5
    assert "gpt-4o" in result.cost_per_model
    assert result.cost_per_model["gpt-4o"] > 0
"""Integration tests for the full pipeline using real config and real modules."""

import pytest
from pathlib import Path

from token_expense_predictor.core.pipeline import run_pipeline
from token_expense_predictor.models.schemas import (
    PredictionRequest,
    PredictionResult,
    TaskType,
    OutputFormat,
)

# Real config path
CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "model_pricing.yaml"


@pytest.fixture(autouse=True)
def assert_config_exists():
    assert CONFIG_PATH.exists(), f"model_pricing.yaml not found at {CONFIG_PATH}"


# ---------------------------------------------------------------------------
# Level 1 — pipeline runs end-to-end with real config
# ---------------------------------------------------------------------------
def test_real_config_loads_and_pipeline_runs():
    request = PredictionRequest(prompt="What is Python?")
    result = run_pipeline(request, config_path=CONFIG_PATH)
    assert isinstance(result, PredictionResult)


# ---------------------------------------------------------------------------
# Level 2 — all 4 models from real config appear in result
# ---------------------------------------------------------------------------
def test_all_models_present_in_result():
    request = PredictionRequest(prompt="Explain machine learning briefly.")
    result = run_pipeline(request, config_path=CONFIG_PATH)
    expected_models = {"gpt-4o", "gpt-4o-mini", "claude-3-haiku", "claude-3-sonnet"}
    assert set(result.cost_per_model.keys()) == expected_models


# ---------------------------------------------------------------------------
# Level 3 — token counts and total are consistent
# ---------------------------------------------------------------------------
def test_token_counts_are_consistent():
    request = PredictionRequest(
        prompt="Summarize the history of artificial intelligence.",
        output_format=OutputFormat.PLAIN,
    )
    result = run_pipeline(request, config_path=CONFIG_PATH)
    assert result.input_tokens > 0
    assert result.predicted_output_tokens > 0
    assert result.total_tokens == result.input_tokens + result.predicted_output_tokens


# ---------------------------------------------------------------------------
# Level 4 — task classification works correctly end-to-end
# ---------------------------------------------------------------------------
def test_coding_prompt_classified_correctly():
    request = PredictionRequest(
        prompt="Write a Python class to implement a binary search tree with insert and search methods.",
        output_format=OutputFormat.CODE,
    )
    result = run_pipeline(request, config_path=CONFIG_PATH)
    assert result.task_type == TaskType.CODING
    assert result.confidence_score > 0.0


def test_summarization_prompt_classified_correctly():
    request = PredictionRequest(
        prompt="Summarize the following article briefly in 3 bullet points.",
        output_format=OutputFormat.LIST,
    )
    result = run_pipeline(request, config_path=CONFIG_PATH)
    assert result.task_type == TaskType.SUMMARIZATION


# ---------------------------------------------------------------------------
# Level 5 — cost ordering and confidence on complex real prompt
# ---------------------------------------------------------------------------
def test_cost_ordering_expensive_model_costs_more():
    request = PredictionRequest(
        prompt="Analyze and compare the time complexity of quicksort and mergesort.",
        output_format=OutputFormat.TABLE,
        task_type=TaskType.REASONING,
    )
    result = run_pipeline(request, config_path=CONFIG_PATH)

    # gpt-4o should cost more than gpt-4o-mini
    assert result.cost_per_model["gpt-4o"] > result.cost_per_model["gpt-4o-mini"]

    # claude-3-sonnet should cost more than claude-3-haiku
    assert result.cost_per_model["claude-3-sonnet"] > result.cost_per_model["claude-3-haiku"]


def test_high_quality_prompt_full_integration():
    prompt = (
        "You are a senior Python engineer. Write a FastAPI application with "
        "JWT authentication, PostgreSQL integration, and rate limiting. "
        "Generate the full project structure, key module responsibilities, "
        "and example code for the main entry point. Format as structured code blocks "
        "with step by step implementation details and limit to 500 words."
    )
    request = PredictionRequest(
        prompt=prompt,
        task_type=TaskType.CODING,
        output_format=OutputFormat.CODE,
        target_models=["gpt-4o", "gpt-4o-mini"],
    )
    result = run_pipeline(request, config_path=CONFIG_PATH)

    assert result.input_tokens > 0
    assert result.predicted_output_tokens > 0
    assert result.confidence_score >= 0.5
    assert set(result.cost_per_model.keys()) == {"gpt-4o", "gpt-4o-mini"}
    assert result.cost_per_model["gpt-4o"] > result.cost_per_model["gpt-4o-mini"]
    assert result.task_type == TaskType.CODING
"""Unit tests for core/cost_calculator.py — 5 levels of increasing complexity."""

import pytest
from token_expense_predictor.core.cost_calculator import calculate_cost
from token_expense_predictor.models.schemas import ModelPricing


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def single_model() -> list[ModelPricing]:
    return [
        ModelPricing(
            name="gpt-4o",
            input_price_per_1k=0.005,
            output_price_per_1k=0.015,
            encoding="cl100k_base",
            context_window=128000,
        )
    ]


@pytest.fixture
def multi_model() -> list[ModelPricing]:
    return [
        ModelPricing(
            name="gpt-4o",
            input_price_per_1k=0.005,
            output_price_per_1k=0.015,
            encoding="cl100k_base",
            context_window=128000,
        ),
        ModelPricing(
            name="gpt-4o-mini",
            input_price_per_1k=0.000150,
            output_price_per_1k=0.000600,
            encoding="cl100k_base",
            context_window=128000,
        ),
        ModelPricing(
            name="claude-3-5-sonnet",
            input_price_per_1k=0.003,
            output_price_per_1k=0.015,
            encoding="cl100k_base",
            context_window=200000,
        ),
    ]


# ---------------------------------------------------------------------------
# Level 1 — empty pricing list returns empty dict
# ---------------------------------------------------------------------------
def test_empty_pricing_returns_empty_dict():
    result = calculate_cost(100, 50, [])
    assert result == {}


# ---------------------------------------------------------------------------
# Level 2 — zero tokens produce zero cost
# ---------------------------------------------------------------------------
def test_zero_tokens_zero_cost(single_model):
    result = calculate_cost(0, 0, single_model)
    assert result == {"gpt-4o": 0.0}


# ---------------------------------------------------------------------------
# Level 3 — single model, verify formula correctness
# ---------------------------------------------------------------------------
def test_single_model_cost_formula(single_model):
    # input_cost  = (1000 / 1000) * 0.005 = 0.005
    # output_cost = (500  / 1000) * 0.015 = 0.0075
    # total       = 0.0125
    result = calculate_cost(1000, 500, single_model)
    assert result == {"gpt-4o": 0.0125}


# ---------------------------------------------------------------------------
# Level 4 — multiple models, verify all keys present and values correct
# ---------------------------------------------------------------------------
def test_multi_model_keys_present(multi_model):
    result = calculate_cost(1000, 500, multi_model)
    assert set(result.keys()) == {"gpt-4o", "gpt-4o-mini", "claude-3-5-sonnet"}


def test_multi_model_cost_values(multi_model):
    result = calculate_cost(1000, 500, multi_model)

    # gpt-4o: (1*0.005) + (0.5*0.015) = 0.0125
    assert result["gpt-4o"] == 0.0125

    # gpt-4o-mini: (1*0.000150) + (0.5*0.000600) = 0.00045
    assert result["gpt-4o-mini"] == 0.00045

    # claude-3-5-sonnet: (1*0.003) + (0.5*0.015) = 0.0105
    assert result["claude-3-5-sonnet"] == 0.0105


# ---------------------------------------------------------------------------
# Level 5 — large token counts, rounding to 6 decimal places verified
# ---------------------------------------------------------------------------
def test_rounding_to_6_decimal_places(single_model):
    result = calculate_cost(1234, 567, single_model)
    cost = result["gpt-4o"]
    # verify rounded to 6 decimal places
    assert cost == round(cost, 6)
    assert len(str(cost).split(".")[-1]) <= 6


def test_large_token_counts_all_models_positive(multi_model):
    result = calculate_cost(100000, 50000, multi_model)
    for model_name, cost in result.items():
        assert cost > 0, f"{model_name} cost should be positive"
        assert cost == round(cost, 6), f"{model_name} cost not rounded to 6 decimals"
"""Orchestrates all core modules to produce a PredictionResult."""

from pathlib import Path

from token_expense_predictor.config.loader import load_pricing
from token_expense_predictor.core.confidence import compute_prompt_quality_score
from token_expense_predictor.core.cost_calculator import calculate_cost
from token_expense_predictor.core.output_predictor import predict_output_tokens
from token_expense_predictor.core.task_classifier import classify_task
from token_expense_predictor.core.tokenizer import count_tokens
from token_expense_predictor.models.schemas import (
    ModelPricing,
    PredictionRequest,
    PredictionResult,
)

_DEFAULT_CONFIG = Path(__file__).resolve().parents[4] / "config" / "model_pricing.yaml"


def run_pipeline(
    request: PredictionRequest,
    config_path: Path = _DEFAULT_CONFIG,
) -> PredictionResult:
    """Run the full token expense prediction pipeline.

    Args:
        request: Prompt and options from the user.
        config_path: Path to model_pricing.yaml.

    Returns:
        PredictionResult with token counts, costs, and confidence score.
    """
    # 1. Load pricing config
    all_pricing: list[ModelPricing] = load_pricing(config_path)

    # 2. Filter to target models if specified
    pricing = (
        [m for m in all_pricing if m.name in request.target_models]
        if request.target_models
        else all_pricing
    )

    # 3. Count input tokens (use first model's encoding or fallback)
    encoding = pricing[0].encoding if pricing else "cl100k_base"
    input_tokens = count_tokens(request.prompt, encoding)

    # 4. Classify task if not provided
    task_type, task_certainty = (
        (request.task_type, 1.0)
        if request.task_type is not None
        else classify_task(request.prompt)
    )

    # 5. Predict output tokens
    output_tokens = predict_output_tokens(
        input_tokens, task_type, request.output_format
    )

    # 6. Calculate cost per model
    cost_per_model = calculate_cost(input_tokens, output_tokens, pricing)

    # 7. Compute confidence score
    confidence = compute_prompt_quality_score(
        prompt=request.prompt,
        task_type=task_type,
        task_certainty=task_certainty,
        output_format=request.output_format,
    )

    return PredictionResult(
        input_tokens=input_tokens,
        predicted_output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        cost_per_model=cost_per_model,
        confidence_score=confidence,
        task_type=task_type,
    )
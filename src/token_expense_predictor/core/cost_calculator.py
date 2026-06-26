"""Cost estimation across models based on token counts."""

from token_expense_predictor.models.schemas import ModelPricing


def calculate_cost(
    input_tokens: int,
    output_tokens: int,
    pricing: list[ModelPricing],
) -> dict[str, float]:
    """Calculate estimated API cost per model.

    Args:
        input_tokens: Number of input prompt tokens.
        output_tokens: Estimated number of output tokens.
        pricing: List of model pricing configurations.

    Returns:
        Mapping of model name to estimated cost in USD, or {} if pricing is empty.
    """
    if not pricing:
        return {}

    return {
        model.name: round(
            (input_tokens / 1000) * model.input_price_per_1k
            + (output_tokens / 1000) * model.output_price_per_1k,
            6,
        )
        for model in pricing
    }
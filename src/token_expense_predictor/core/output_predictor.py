"""Heuristic output token estimator based on task type and output format."""

from token_expense_predictor.models.schemas import TaskType, OutputFormat

_TASK_MULTIPLIER: dict[TaskType, float] = {
    TaskType.CODING: 1.2,
    TaskType.SUMMARIZATION: 0.4,
    TaskType.REASONING: 0.8,
    TaskType.QA: 0.5,
    TaskType.CREATIVE: 1.5,
    TaskType.OTHER: 0.7,
}

_FORMAT_ADJUSTMENT: dict[OutputFormat, float] = {
    OutputFormat.CODE: 1.3,
    OutputFormat.JSON: 1.1,
    OutputFormat.LIST: 1.1,
    OutputFormat.TABLE: 1.2,
    OutputFormat.ESSAY: 1.4,
    OutputFormat.PLAIN: 1.0,
}


def predict_output_tokens(
    input_tokens: int,
    task_type: TaskType,
    output_format: OutputFormat,
) -> int:
    """Estimate output token count using task and format heuristics.

    Args:
        input_tokens: Number of tokens in the input prompt.
        task_type: Classified task category.
        output_format: Expected structure of the model response.

    Returns:
        Estimated output token count (minimum 1).
    """
    base = input_tokens * _TASK_MULTIPLIER[task_type]
    adjusted = base * _FORMAT_ADJUSTMENT[output_format]
    return max(1, round(adjusted))
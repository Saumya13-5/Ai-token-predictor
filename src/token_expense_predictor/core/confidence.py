"""Prompt Quality Score v2 - heuristic-based scoring system."""

import re
from token_expense_predictor.models.schemas import TaskType, OutputFormat


def compute_prompt_quality_score(
    prompt: str,
    task_type: TaskType,
    task_certainty: float,
    output_format: OutputFormat,
) -> float:
    """
    Computes a heuristic prompt quality score between 0.0 and 1.0.
    """

    text = prompt.lower().strip()
    length = len(prompt)

    # -------------------------
    # 1. Instruction specificity
    # -------------------------
    instruction_verbs = [
        "write", "generate", "explain", "summarize",
        "convert", "analyze", "create", "list", "compare"
    ]

    has_instruction = any(v in text for v in instruction_verbs)
    instruction_score = 0.9 if has_instruction else 0.5

    # boost if strong directive pattern exists
    if re.search(r"(write|generate|create).*(for|in|as)", text):
        instruction_score = 1.0

    # -------------------------
    # 2. Constraint strength
    # -------------------------
    constraint_keywords = [
        "json", "table", "bullet", "points",
        "step", "steps", "limit", "only", "format", "under"
    ]

    constraint_hits = sum(1 for w in constraint_keywords if w in text)

    if constraint_hits == 0:
        constraint_score = 0.4
    elif constraint_hits <= 2:
        constraint_score = 0.7
    else:
        constraint_score = 1.0

    # boost if output format explicitly structured
    if output_format in (OutputFormat.JSON, OutputFormat.TABLE, OutputFormat.CODE):
        constraint_score = min(1.0, constraint_score + 0.2)

    # -------------------------
    # 3. Ambiguity penalty
    # -------------------------
    ambiguity_words = ["something", "stuff", "etc", "maybe", "things", "anything"]

    ambiguity_hits = sum(1 for w in ambiguity_words if w in text)
    ambiguity_penalty = min(0.5, ambiguity_hits * 0.1)

    # -------------------------
    # 4. Length score (saturation curve)
    # -------------------------
    if length < 20:
        length_score = 0.5
    elif length < 100:
        length_score = 0.8
    elif length < 300:
        length_score = 1.0
    else:
        length_score = max(0.7, 1.0 - (length - 300) / 2000)

    # -------------------------
    # 5. Combine signals
    # -------------------------
    score = (
        0.30 * task_certainty +
        0.25 * instruction_score +
        0.20 * constraint_score +
        0.15 * length_score -
        0.10 * ambiguity_penalty
    )

    # -------------------------
    # 6. Clamp to valid range
    # -------------------------
    score = max(0.0, min(1.0, score))

    return round(score, 4)
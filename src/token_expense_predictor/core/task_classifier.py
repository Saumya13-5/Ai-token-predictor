"""Heuristic task classification for LLM prompts."""

import re
from token_expense_predictor.models.schemas import TaskType

_PATTERNS: list[tuple[TaskType, list[str]]] = [
    (TaskType.CODING, [
        r"\bcode\b", r"\bfunction\b", r"\bclass\b", r"\bimport\b",
        r"\bapi\b", r"\bdebug\b", r"\bimplement\b", r"\brefactor\b",
        r"\bsyntax\b", r"\balgorithm\b", r"\bscript\b", r"\bprogramm",
    ]),
    (TaskType.SUMMARIZATION, [
        r"\bsummar", r"\btl;?dr\b", r"\bbriefly\b", r"\boverview\b",
        r"\bcondense\b", r"\bshorten\b", r"\bparaphrase\b", r"\bdigest\b",
    ]),
    (TaskType.REASONING, [
        r"\bwhy\b", r"\banalyze\b", r"\banalyse\b", r"\bcompare\b",
        r"\bprove\b", r"\blogic\b", r"\bevaluate\b", r"\bassess\b",
        r"\bargue\b", r"\bdeduce\b", r"\bcritique\b", r"\breason\b",
    ]),
    (TaskType.QA, [
        r"\bwhat\b", r"\bwhen\b", r"\bwhere\b", r"\bwho\b",
        r"\bhow\b", r"\bwhich\b", r"\bdoes\b", r"\bcan you tell\b",
    ]),
    (TaskType.CREATIVE, [
        r"\bstory\b", r"\bpoem\b", r"\bwrite\b", r"\bgenerate\b",
        r"\bcreate\b", r"\bimagine\b", r"\bfiction\b", r"\bnarrat",
        r"\blyric\b", r"\bscript\b",
    ]),
]

_MAX_MATCHES = 3  # cap for confidence normalisation


def classify_task(prompt: str) -> tuple[TaskType, float]:
    """Classify a prompt into a TaskType using keyword heuristics.

    Args:
        prompt: Raw user prompt text.

    Returns:
        Tuple of (TaskType, confidence) where confidence is in [0.0, 1.0].
    """
    lowered = prompt.lower()
    scores: dict[TaskType, int] = {}

    for task_type, patterns in _PATTERNS:
        hits = sum(1 for p in patterns if re.search(p, lowered))
        if hits:
            scores[task_type] = hits

    if not scores:
        return TaskType.OTHER, 0.3

    best_type = max(scores, key=lambda t: scores[t])
    best_hits = scores[best_type]
    confidence = min(best_hits / _MAX_MATCHES, 1.0)

    return best_type, round(confidence, 2)
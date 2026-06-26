"""Data models and enums for Token Expense Predictor."""

from enum import Enum
from dataclasses import dataclass, field
from pydantic import BaseModel, Field


class TaskType(str, Enum):
    """Supported LLM task categories for output prediction heuristics."""

    CODING = "coding"
    SUMMARIZATION = "summarization"
    REASONING = "reasoning"
    QA = "qa"
    CREATIVE = "creative"
    OTHER = "other"


class OutputFormat(str, Enum):
    """Expected structure of the model's response."""

    PLAIN = "plain"
    LIST = "list"
    CODE = "code"
    JSON = "json"
    ESSAY = "essay"
    TABLE = "table"


class ModelPricing(BaseModel):
    """Pricing and metadata for a single LLM model."""

    name: str = Field(..., description="Model identifier, e.g. gpt-4o")
    input_price_per_1k: float = Field(..., ge=0, description="Cost per 1K input tokens in USD")
    output_price_per_1k: float = Field(..., ge=0, description="Cost per 1K output tokens in USD")
    encoding: str = Field(..., description="tiktoken encoding name, e.g. cl100k_base")
    context_window: int = Field(..., gt=0, description="Maximum context window in tokens")


@dataclass
class PredictionRequest:
    """Inputs required to generate a token and cost prediction."""

    prompt: str
    output_format: OutputFormat = OutputFormat.PLAIN
    task_type: TaskType | None = None          # auto-detected if None
    target_models: list[str] = field(default_factory=list)  # empty = all models


@dataclass
class PredictionResult:
    """Output of the prediction pipeline for a single prompt."""

    input_tokens: int
    predicted_output_tokens: int
    total_tokens: int
    cost_per_model: dict[str, float]
    confidence_score: float                    # 0.0 – 1.0
    task_type: TaskType
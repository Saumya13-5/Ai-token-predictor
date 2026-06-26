"""Loads and validates model pricing configuration from YAML."""

from pathlib import Path
import yaml
from token_expense_predictor.models.schemas import ModelPricing


class ConfigError(Exception):
    """Raised when model pricing config is missing or malformed."""


def load_pricing(path: Path) -> list[ModelPricing]:
    """Load and validate model pricing from a YAML file.

    Args:
        path: Path to model_pricing.yaml.

    Returns:
        List of validated ModelPricing objects.

    Raises:
        ConfigError: If file is missing or invalid.
    """

    if not path.exists():
        raise ConfigError(f"Pricing config not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ConfigError(f"Invalid YAML format: {e}") from e

    if not raw or not isinstance(raw, dict):
        raise ConfigError("Config file is empty or invalid.")

    entries = raw.get("models")

    if not isinstance(entries, list) or len(entries) == 0:
        raise ConfigError("'models' must be a non-empty list.")

    pricing: list[ModelPricing] = []

    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ConfigError(f"Model entry at index {i} must be a dictionary.")

        required_fields = {
            "name",
            "input_price_per_1k",
            "output_price_per_1k",
            "encoding",
            "context_window",
        }

        missing = required_fields - entry.keys()
        if missing:
            raise ConfigError(
                f"Model entry '{entry.get('name', i)}' missing fields: {missing}"
            )

        try:
            pricing.append(ModelPricing(**entry))
        except Exception as e:
            raise ConfigError(
                f"Failed to parse model entry '{entry.get('name', i)}': {e}"
            ) from e

    return pricing
"""CLI entrypoint for Token Expense Predictor."""

from pathlib import Path
from typing import Optional
import typer

from token_expense_predictor.core.pipeline import run_pipeline
from token_expense_predictor.models.schemas import (
    OutputFormat,
    PredictionRequest,
    TaskType,
)

app = typer.Typer(
    name="token-expense-predictor",
    help="Estimate LLM token usage and API cost before sending a prompt.",
    add_completion=False,
)

_DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "model_pricing.yaml"

_SEPARATOR = "─" * 45


def _print_report(request: PredictionRequest, result) -> None:
    """Format and print the prediction report to stdout."""

    typer.echo("\n╔═══════════════════════════════════════════════╗")
    typer.echo("║          Token Expense Predictor              ║")
    typer.echo("╚═══════════════════════════════════════════════╝\n")

    typer.echo(f"  Prompt        : {request.prompt[:80]}{'...' if len(request.prompt) > 80 else ''}")
    typer.echo(f"  Task Type     : {result.task_type.value.upper()}")
    typer.echo(f"  Output Format : {request.output_format.value.upper()}")
    typer.echo(f"  Confidence    : {result.confidence_score:.4f}")

    typer.echo(f"\n{_SEPARATOR}")
    typer.echo("  Token Counts")
    typer.echo(_SEPARATOR)
    typer.echo(f"  {'Input Tokens':<25}: {result.input_tokens:>8}")
    typer.echo(f"  {'Predicted Output':<25}: {result.predicted_output_tokens:>8}")
    typer.echo(f"  {'Total Tokens':<25}: {result.total_tokens:>8}")

    typer.echo(f"\n{_SEPARATOR}")
    typer.echo("  Estimated Cost Per Model")
    typer.echo(_SEPARATOR)
    for model, cost in sorted(result.cost_per_model.items(), key=lambda x: -x[1]):
        typer.echo(f"  {model:<25}: ${cost:.6f}")

    typer.echo("")


@app.command()
def predict(
    prompt: str = typer.Argument(..., help="The prompt text to analyze."),
    task: Optional[str] = typer.Option(
        None,
        "--task", "-t",
        help=f"Override task type. Choices: {[t.value for t in TaskType]}",
    ),
    format: Optional[str] = typer.Option(
        None,
        "--format", "-f",
        help=f"Expected output format. Choices: {[f.value for f in OutputFormat]}",
    ),
    models: Optional[list[str]] = typer.Option(
        None,
        "--models", "-m",
        help="Filter to specific models (repeat flag for multiple).",
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config", "-c",
        help="Path to custom model_pricing.yaml.",
    ),
) -> None:
    """Estimate token usage and cost for a given prompt."""

    # Resolve task type
    task_type: Optional[TaskType] = None
    if task:
        try:
            task_type = TaskType(task.lower())
        except ValueError:
            valid = [t.value for t in TaskType]
            typer.echo(f"[ERROR] Invalid task '{task}'. Choose from: {valid}", err=True)
            raise typer.Exit(code=1)

    # Resolve output format
    output_format = OutputFormat.PLAIN
    if format:
        try:
            output_format = OutputFormat(format.lower())
        except ValueError:
            valid = [f.value for f in OutputFormat]
            typer.echo(f"[ERROR] Invalid format '{format}'. Choose from: {valid}", err=True)
            raise typer.Exit(code=1)

    # Resolve config path
    config_path = config or _DEFAULT_CONFIG
    if not config_path.exists():
        typer.echo(f"[ERROR] Config not found: {config_path}", err=True)
        raise typer.Exit(code=1)

    # Build request
    request = PredictionRequest(
        prompt=prompt,
        task_type=task_type,
        output_format=output_format,
        target_models=models or [],
    )

    # Run pipeline
    try:
        result = run_pipeline(request, config_path=config_path)
    except Exception as exc:
        typer.echo(f"[ERROR] Pipeline failed: {exc}", err=True)
        raise typer.Exit(code=1)

    _print_report(request, result)


def main() -> None:
    """Main entry point."""
    app()


if __name__ == "__main__":
    main()
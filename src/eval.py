"""CLI entrypoint for Tiny Aya evaluation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s"
)
log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiny Aya evaluation")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input file. Supports: .parquet, .json, .jsonl",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to output file. Format inferred from extension",
    )
    parser.add_argument(
        "--metrics",
        type=str,
        default="labse,lang_id,script,chrf",
        help="Comma-separated evaluator names (default: labse,lang_id,script,chrf)",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="command-a-03-2025",
        help="Model name for LLM judge (when 'judge' is in --metrics)",
    )
    args = parser.parse_args()

    from dotenv import load_dotenv

    from src.evaluators import run_evaluators
    from src.evaluators.io import read_table, write_table

    load_dotenv()

    input_path = Path(args.input)
    output_path = (
        Path(args.output)
        if args.output
        else input_path.with_stem(input_path.stem + "_evaluated")
    )

    log.info("Loading results from %s", input_path)
    table = read_table(input_path)

    metrics = [m.strip() for m in args.metrics.split(",")]
    evaluated = run_evaluators(table, metrics, judge_model=args.judge_model)

    write_table(evaluated, output_path)
    log.info("Evaluation results written to %s", output_path)
    print(f"Evaluation complete. Results saved to {output_path}")


if __name__ == "__main__":
    main()

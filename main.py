"""CLI entrypoint for Tiny Aya data preparation."""

import argparse
import logging

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s"
)
log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiny Aya data preparation")
    parser.add_argument(
        "command",
        choices=["flores", "culturax", "all"],
        help="Which pipeline to run",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=1_000_000,
        help="Token target per language for CulturaX (default: 1M)",
    )
    args = parser.parse_args()

    if args.command in ("flores", "all"):
        from tiny_aya.flores import prepare_flores

        prepare_flores()

    if args.command in ("culturax", "all"):
        from tiny_aya.culturax import prepare_culturax

        prepare_culturax(target_tokens=args.target_tokens)

    log.info("Done")


if __name__ == "__main__":
    main()

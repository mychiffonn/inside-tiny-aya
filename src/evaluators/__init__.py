"""Evaluation pipeline for Tiny Aya generation quality.

Provides a unified Evaluator protocol, a registry of evaluator classes,
and `run_evaluators()` to apply selected metrics to a PyArrow table.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

import pyarrow as pa

log = logging.getLogger(__name__)

EVALUATOR_REGISTRY: dict[str, type[Evaluator]] = {}


def register(name: str):
    """Decorator to register an evaluator class under a metric name."""

    def wrapper(cls: type[Evaluator]) -> type[Evaluator]:
        cls.name = name
        EVALUATOR_REGISTRY[name] = cls
        return cls

    return wrapper


@runtime_checkable
class Evaluator(Protocol):
    """Unified interface: every evaluator appends columns to a table."""

    name: str

    def evaluate(self, table: pa.Table) -> pa.Table: ...


def run_evaluators(
    table: pa.Table,
    metrics: list[str],
    **kwargs: object,
) -> pa.Table:
    """Instantiate and run the requested evaluators in order.

    Args:
        table: Table with columns [language, prompt, generation, reference].
        metrics: List of metric names matching keys in EVALUATOR_REGISTRY.
        **kwargs: Forwarded to evaluator constructors (e.g. judge_model).

    Returns:
        Table with evaluation columns appended.
    """
    for metric in metrics:
        if metric not in EVALUATOR_REGISTRY:
            raise ValueError(
                f"Unknown metric {metric!r}. Available: {sorted(EVALUATOR_REGISTRY)}"
            )
        cls = EVALUATOR_REGISTRY[metric]
        log.info("Running evaluator: %s", metric)
        evaluator = cls(**kwargs) if metric == "judge" else cls()
        table = evaluator.evaluate(table)
    return table


from src.evaluators import chrf, judge, labse, lang_id, script  # noqa: E402, F401

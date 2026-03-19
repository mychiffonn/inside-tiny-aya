"""Read and write evaluation tables in multiple formats."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

SUPPORTED_FORMATS = {".parquet", ".json", ".jsonl"}


def read_table(path: Path) -> pa.Table:
    """Read a PyArrow table from parquet, JSON, or JSONL."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path)
    if suffix == ".json":
        rows = json.loads(path.read_text())
        return pa.Table.from_pylist(rows)
    if suffix == ".jsonl":
        import pyarrow.json as pj

        return pj.read_json(path)
    raise ValueError(f"Unsupported format {suffix!r}. Use: {SUPPORTED_FORMATS}")


def write_table(table: pa.Table, path: Path) -> None:
    """Write a PyArrow table to parquet, JSON, or JSONL."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        pq.write_table(table, path)
    elif suffix == ".json":
        rows = table.to_pylist()
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    elif suffix == ".jsonl":
        rows = table.to_pylist()
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        )
    else:
        raise ValueError(f"Unsupported format {suffix!r}. Use: {SUPPORTED_FORMATS}")

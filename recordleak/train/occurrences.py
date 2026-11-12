"""The occurrence log (design.md §5): one row per record occurrence, as the loader consumes it.

Rows are buffered in memory and committed as one parquet part per resume checkpoint. The
training loop must commit *before* writing the checkpoint. A kill between the two then leaves
rows past the checkpoint's step, and resume() discards them. Committing after the checkpoint
would lose rows the checkpoint counts as done. Either way, no occurrence is counted twice and
none is lost (invariant test 9).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from recordleak.canary.schema import TABLES, raise_if, validate_table
from recordleak.train.loader import Occurrence

PART_GLOB = "part-*.parquet"


class OccurrenceLog:
    def __init__(self, directory: Path, run_id: str):
        self.dir = Path(directory)
        self.run_id = run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._buffer: list[Occurrence] = []

    def add(self, occurrences: Iterable[Occurrence]) -> None:
        self._buffer.extend(occurrences)

    def commit(self) -> Path | None:
        """Write buffered rows as one part, atomically. Call before saving the resume checkpoint."""
        if not self._buffer:
            return None
        steps = [o.step for o in self._buffer]
        path = self.dir / f"part-{min(steps):09d}-{max(steps):09d}.parquet"
        if path.exists():
            raise FileExistsError(f"{path}: these steps were already committed")
        _write_atomic(self._table(self._buffer), path)
        self._buffer = []
        return path

    def resume(self, next_step: int) -> None:
        """Discard every committed row at or past next_step: those steps are not in the checkpoint."""
        self._buffer = []
        for tmp in self.dir.glob("*.tmp"):
            tmp.unlink()
        for part in sorted(self.dir.glob(PART_GLOB)):
            first, last = (int(s) for s in part.stem.split("-")[1:])
            if last < next_step:
                continue
            if first >= next_step:
                part.unlink()
                continue
            t = pq.read_table(part)
            kept = t.filter(pc.less(t["step"], next_step))
            _write_atomic(kept, part.with_name(f"part-{first:09d}-{next_step - 1:09d}.parquet"))
            part.unlink()

    def table(self) -> pa.Table:
        """Every committed row, sorted by step and window, validated against the schema."""
        parts = sorted(self.dir.glob(PART_GLOB))
        spec = TABLES["occurrences"].schema
        t = pa.concat_tables([pq.read_table(p).cast(spec) for p in parts]) if parts else spec.empty_table()
        t = t.sort_by([("step", "ascending"), ("window_idx", "ascending")])
        raise_if(validate_table("occurrences", t))
        return t

    def _table(self, rows: list[Occurrence]) -> pa.Table:
        return pa.Table.from_pylist([{"run_id": self.run_id, "item_id": o.item_id, "occurrence_idx": o.occurrence_idx,
                                      "step": o.step, "window_idx": o.window_idx} for o in rows],
                                    schema=TABLES["occurrences"].schema)


def _write_atomic(table: pa.Table, path: Path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)

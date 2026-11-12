"""Step-indexed logs written during training: the occurrence log (design.md §5) and the per-step loss
log the determinism check compares (D-037).

Rows are buffered in memory and committed as one parquet part per resume checkpoint. The
training loop must commit *before* writing the checkpoint. A kill between the two then leaves
rows past the checkpoint's step, and resume() discards them. Committing after the checkpoint
would lose rows the checkpoint counts as done. Either way, no row is counted twice and none is
lost (invariant test 9).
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


class StepLog:
    """Rows of one schema table, each carrying a `step`."""

    def __init__(self, directory: Path, table_name: str, run_id: str):
        self.dir = Path(directory)
        self.table_name = table_name
        self.run_id = run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._buffer: list[dict] = []

    def add_rows(self, rows: Iterable[dict]) -> None:
        self._buffer.extend({"run_id": self.run_id, **r} for r in rows)

    def commit(self) -> Path | None:
        """Write buffered rows as one part, atomically. Call before saving the resume checkpoint."""
        if not self._buffer:
            return None
        steps = [r["step"] for r in self._buffer]
        path = self.dir / f"part-{min(steps):09d}-{max(steps):09d}.parquet"
        if path.exists():
            raise FileExistsError(f"{path}: these steps were already committed")
        _write_atomic(pa.Table.from_pylist(self._buffer, schema=self._schema()), path)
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
        """Every committed row, sorted, validated against the schema."""
        parts = sorted(self.dir.glob(PART_GLOB))
        spec = self._schema()
        t = pa.concat_tables([pq.read_table(p).cast(spec) for p in parts]) if parts else spec.empty_table()
        t = t.sort_by([(k, "ascending") for k in self._sort_keys()])
        raise_if(validate_table(self.table_name, t))
        return t

    def write_final(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(self.table(), path)

    def _schema(self) -> pa.Schema:
        return TABLES[self.table_name].schema

    def _sort_keys(self) -> tuple[str, ...]:
        return ("step",)


class OccurrenceLog(StepLog):
    def __init__(self, directory: Path, run_id: str):
        super().__init__(directory, "occurrences", run_id)

    def add(self, occurrences: Iterable[Occurrence]) -> None:
        self.add_rows({"item_id": o.item_id, "occurrence_idx": o.occurrence_idx, "step": o.step,
                       "window_idx": o.window_idx} for o in occurrences)

    def _sort_keys(self) -> tuple[str, ...]:
        return ("step", "window_idx")


class LossLog(StepLog):
    def __init__(self, directory: Path, run_id: str):
        super().__init__(directory, "train_loss", run_id)

    def add(self, step: int, loss: float, lr: float) -> None:
        self.add_rows([{"step": step, "loss": loss, "lr": lr}])


def _write_atomic(table: pa.Table, path: Path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)

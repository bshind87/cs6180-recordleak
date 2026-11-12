"""Synthetic structured background (D-016): 2% of each split's tokens, in equal thirds of key–value,
JSON and CSV, from non-personal schemas.

- Schemas are weather observations, inventory rows and sensor readings. Keys share no word with the
  canary templates, and values are codes, numbers and common nouns, never names or places.
- No value ever contains the reserved `CX-` prefix.
- Slot values vary from record to record, so the model learns what kind of value a key predicts
  without being able to memorize the background.
- The background is generated before the canaries. The canary filter then treats base text and
  background as one corpus (design.md §4), so a background digit run can never contain a secret.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Callable

from tokenizers import Tokenizer

FORMATS = ("kv", "json", "csv")
PRODUCTS = ("bolt", "washer", "bracket", "hinge", "valve", "gasket", "spring", "nozzle", "bearing", "filter",
            "clamp", "fuse", "relay", "cable", "pulley")
STATUSES = ("ok", "low", "fault", "idle", "service")
SENSOR_UNITS = ("lux", "ppm", "kPa", "dB", "rpm")


def _weather(rng: random.Random) -> dict:
    return {"station": f"S{rng.randrange(10000):04d}", "observed": f"{rng.randrange(2001, 2025)}-"
            f"{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}", "temp_c": round(rng.uniform(-30, 45), 1),
            "humidity": rng.randrange(5, 101), "wind_kph": round(rng.uniform(0, 90), 1),
            "pressure_hpa": round(rng.uniform(950, 1050), 1)}


def _inventory(rng: random.Random) -> dict:
    return {"sku": f"SKU-{rng.randrange(100000):05d}", "product": rng.choice(PRODUCTS),
            "qty": rng.randrange(0, 5000), "warehouse": f"W{rng.randrange(1, 40):02d}",
            "unit_price": round(rng.uniform(0.05, 900), 2), "restock": rng.choice(("yes", "no"))}


def _sensor(rng: random.Random) -> dict:
    return {"sensor": f"N{rng.randrange(1000):03d}-{rng.choice('ABCDEFGH')}", "reading": round(rng.uniform(0, 9999), 2),
            "unit": rng.choice(SENSOR_UNITS), "timestamp": rng.randrange(1_500_000_000, 1_750_000_000),
            "status": rng.choice(STATUSES)}


SCHEMAS: dict[str, Callable[[random.Random], dict]] = {"weather": _weather, "inventory": _inventory, "sensor": _sensor}


def render(fmt: str, rows: list[dict]) -> str:
    if fmt == "kv":
        return "\n\n".join("\n".join(f"{k}: {v}" for k, v in r.items()) for r in rows)
    if fmt == "json":
        return "\n".join(json.dumps(r, separators=(",", ":")) for r in rows)
    keys = list(rows[0])
    return "\n".join([",".join(keys)] + [",".join(str(r[k]) for k in keys) for r in rows])


@dataclass(frozen=True)
class BackgroundDoc:
    doc_id: str
    fmt: str
    schema: str
    text: str
    n_tokens: int


def generate_background(tok: Tokenizer, split: str, base_tokens: int, fraction: float, seed: int) -> list[BackgroundDoc]:
    """Documents whose tokens make up `fraction` of (base + background), a third per format."""
    if not 0 <= fraction < 1:
        raise ValueError("fraction must be in [0, 1)")
    target = round(base_tokens * fraction / (1 - fraction))
    per_format = {fmt: target // len(FORMATS) for fmt in FORMATS}
    rng = random.Random(f"{seed}:{split}")
    docs: list[BackgroundDoc] = []
    for fmt in FORMATS:
        have = 0
        while have < per_format[fmt]:
            schema = rng.choice(sorted(SCHEMAS))
            text = render(fmt, [SCHEMAS[schema](rng) for _ in range(rng.randrange(5, 31))])
            if "CX-" in text:  # cannot happen with these schemas; kept as a guard
                continue
            n = len(tok.encode(text).ids)
            docs.append(BackgroundDoc(f"bg-{split}-{len(docs):07d}", fmt, schema, text, n))
            have += n
    return docs

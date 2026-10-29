"""Lay out pairs of blocks from a config: arms, repetition levels, family levels, field orders, templates.

Values are not drawn here (see generate.py). The layout depends only on the
config, so it can be inspected and tested on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

from recordleak.canary.schema import (
    FORMATS, SIDES, Arms, Block, EntropySettings, FrequencySettings, NameSyllables, PhaseSettings, Template,
)
from recordleak.canary.templates import FIELD_ORDERS, LEVEL_VARIANTS, template_id


@dataclass(frozen=True)
class PoolSpec:
    index: int
    field: str  # city | first_name
    shared_count: int

    def pool_id(self, side: str) -> str:
        return f"POOL{self.index:02d}{side}"


@dataclass(frozen=True)
class Pair:
    blocks: tuple[Block, Block]  # (side A, side B)
    template_ids: Mapping[str, str]  # format -> template, shared by both sides
    pool: PoolSpec | None


def primary_settings(cfg: Mapping[str, Any]) -> EntropySettings:
    return entropy_settings(cfg["entropy"]["primary"])


def entropy_settings(d: Mapping[str, Any], base: EntropySettings | None = None) -> EntropySettings:
    if base is None:
        return EntropySettings(d["secret_n_digits"], d["city_syllables"],
                               NameSyllables(d["name_first_syllables"], d["name_last_syllables"]))
    names = base.name_syllables
    return EntropySettings(
        d.get("secret_n_digits", base.secret_n_digits),
        d.get("city_syllables", base.city_syllables),
        NameSyllables(d.get("name_first_syllables", names.first), d.get("name_last_syllables", names.last)),
    )


def layout(cfg: Mapping[str, Any]) -> list[Pair]:
    primary = primary_settings(cfg)
    named = {k: entropy_settings(v, primary) for k, v in cfg["entropy"].get("settings", {}).items()}
    pool_specs: list[PoolSpec] = []
    variant_counter: dict[tuple[str, int], int] = {}
    pairs: list[Pair] = []
    no_sharing = FrequencySettings(None, 1)

    for section in cfg["arm"]:
        arm = section["name"]
        extras: list[tuple[EntropySettings, PoolSpec | None, str | None]]
        if arm == "core":
            extras = [(primary, None, None)]
        elif arm == "entropy":
            extras = [(named[s], None, None) for s in section["settings"]]
        elif arm == "frequency":
            extras = []
            for spec in section["pools"]:
                ps = PoolSpec(len(pool_specs), spec["field"], spec["shared_count"])
                pool_specs.append(ps)
                extras.append((primary, ps, None))
        elif arm == "phase":
            extras = [(primary, None, w) for w in section["windows"]]
        else:
            raise ValueError(f"unknown arm {arm!r}")

        combo_idx = 0
        for rep in section["rep_levels"]:
            for level in section["family_levels"]:
                for entropy, pool, window in extras:
                    for j in range(section["blocks_per_combo"]):
                        order_idx = (combo_idx + j) % len(FIELD_ORDERS)
                        variants = LEVEL_VARIANTS[level]
                        k = variant_counter.get((level, order_idx), 0)
                        variant_counter[(level, order_idx)] = k + 1
                        variant = variants[k % len(variants)]
                        n = len(pairs) + 1
                        blocks = tuple(
                            Block(f"B{n:04d}{side}", f"PAIR{n:04d}", side, arm, rep, level, FIELD_ORDERS[order_idx],
                                  Arms(entropy,
                                       FrequencySettings(pool.pool_id(side), pool.shared_count) if pool else no_sharing,
                                       PhaseSettings(window)))
                            for side in SIDES)
                        tids = {fmt: template_id(fmt, level, order_idx, variant) for fmt in FORMATS}
                        pairs.append(Pair(blocks, tids, pool))
                    combo_idx += 1
    return pairs


def design_counts_per_template(pairs: list[Pair]) -> dict[str, int]:
    """Design canaries trained with each template in one corpus (one side), per format."""
    counts: dict[str, int] = {}
    for pair in pairs:
        for tid in pair.template_ids.values():
            counts[tid] = counts.get(tid, 0) + 1
    return counts


def filler_plan(pairs: list[Pair], templates: list[Template], target_size: Mapping[str, int]) -> dict[str, int]:
    """Fillers needed per template so each mid/large family reaches its target size."""
    used = design_counts_per_template(pairs)
    plan = {}
    for t in templates:
        if t.family_size_level not in target_size or t.template_id not in used:
            continue
        need = target_size[t.family_size_level] - used[t.template_id]
        if need < 0:
            raise ValueError(f"{t.template_id}: {used[t.template_id]} design canaries exceed "
                             f"target family size {target_size[t.family_size_level]}")
        plan[t.template_id] = need
    return plan

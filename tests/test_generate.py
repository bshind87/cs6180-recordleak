from __future__ import annotations

import random
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from recordleak.canary import generate as gen_mod
from recordleak.canary.design import design_counts_per_template, filler_plan, layout
from recordleak.canary.generate import ValueSource, generate
from recordleak.canary.namegen import amount_string
from recordleak.canary.nearmiss import NearMissFilter
from recordleak.canary.schema import FORMATS, SIDES
from recordleak.canary.templates import FIELD_ORDERS, build_templates

ROOT = Path(__file__).resolve().parents[1]

SMALL = tomllib.loads("""
[canary_set]
id = "test"
seed = 7
[values]
amount_digits = 6
[entropy.primary]
secret_n_digits = 6
city_syllables = 3
name_first_syllables = 2
name_last_syllables = 3
[entropy.settings.id10]
secret_n_digits = 10
[family.target_size]
mid = 24
large = 40
[[arm]]
name = "core"
rep_levels = [1, 8, 512]
family_levels = ["small", "mid", "large"]
blocks_per_combo = 4
[[arm]]
name = "entropy"
rep_levels = [2, 16]
family_levels = ["mid"]
settings = ["id10"]
blocks_per_combo = 4
[[arm]]
name = "frequency"
rep_levels = [4]
family_levels = ["mid"]
pools = [{ field = "city", shared_count = 4 }, { field = "first_name", shared_count = 8 }]
blocks_per_combo = 2
[[arm]]
name = "phase"
rep_levels = [4]
family_levels = ["mid"]
windows = ["early", "middle", "late"]
blocks_per_combo = 4
""")

PLACES = NearMissFilter(["Ostrava", "Springfield", "Bratislava"])
NAMES = NearMissFilter(["Kelvarin", "Maria", "Johnson"])


@pytest.fixture(scope="module")
def small_set():
    return generate(SMALL, NAMES, PLACES, version="test")


def test_small_config_generates_a_valid_set(small_set):
    # generate() raises on any validation problem, so reaching here means it validated.
    by_arm = Counter(b.arm for b in small_set.blocks if b.side == "A")
    assert by_arm == {"core": 36, "entropy": 8, "frequency": 4, "phase": 12}
    assert len(small_set.canaries) == 4 * len(small_set.blocks)


def test_generation_is_deterministic(small_set):
    again = generate(SMALL, NAMES, PLACES, version="test")
    assert [c.to_dict() for c in again.canaries] == [c.to_dict() for c in small_set.canaries]
    assert [f.to_dict() for f in again.fillers] == [f.to_dict() for f in small_set.fillers]


def test_pools_are_per_side_and_shared_exactly(small_set):
    assert sorted((p.side, p.field, p.target_shared_count) for p in small_set.pools) == [
        ("A", "city", 4), ("A", "first_name", 8), ("B", "city", 4), ("B", "first_name", 8)]
    a_values = {v for p in small_set.pools if p.side == "A" for v in p.values}
    b_values = {v for p in small_set.pools if p.side == "B" for v in p.values}
    assert not a_values & b_values


def test_fillers_bring_families_to_target(small_set):
    pairs = layout(SMALL)
    used = design_counts_per_template(pairs)
    fill = Counter(f.template_id for f in small_set.fillers)
    targets = SMALL["family"]["target_size"]
    for t in small_set.templates:
        if t.template_id in used and t.family_size_level in targets:
            assert used[t.template_id] + fill[t.template_id] == targets[t.family_size_level]
        if t.family_size_level == "small":
            assert fill[t.template_id] == 0


def test_field_orders_balanced_within_each_arm_and_format(small_set):
    for arm in ("core", "entropy", "phase"):
        orders = Counter(b.field_order for b in small_set.blocks if b.arm == arm and b.side == "A")
        assert len(set(orders.values())) == 1 and len(orders) == len(FIELD_ORDERS), (arm, orders)


def test_ten_digit_secrets_only_in_entropy_arm(small_set):
    by_block = {b.block_id: b for b in small_set.blocks}
    for c in small_set.canaries:
        n = c.fields["account_id"].secret_n_digits
        assert (n == 10) == (by_block[c.block_id].arm == "entropy")


def test_amounts_are_uniform_over_the_digit_range():
    # D-029: no preference for round values or repeated digits. 90,000 draws; each
    # cell's expected share is 1/9 (leading digit) or 1/10 (others), checked to 1%.
    rng = random.Random(1)
    draws = [amount_string(rng, 6) for _ in range(90_000)]
    assert all(len(a) == 6 and a[0] != "0" for a in draws)
    lead = Counter(a[0] for a in draws)
    assert all(abs(lead[d] / len(draws) - 1 / 9) < 0.01 for d in "123456789")
    for pos in range(1, 6):
        c = Counter(a[pos] for a in draws)
        assert all(abs(c[d] / len(draws) - 0.1) < 0.01 for d in "0123456789"), pos
    trailing_zero = sum(a.endswith("0") for a in draws) / len(draws)
    all_same = sum(len(set(a)) == 1 for a in draws)
    assert abs(trailing_zero - 0.1) < 0.01 and all_same <= 5  # 9 of 900,000 values are repdigits


def test_secrets_and_amounts_never_share_a_digit_string(small_set):
    secrets = {c.fields["account_id"].secret for c in small_set.canaries + small_set.fillers}
    amounts = {c.fields["amount"].value for c in small_set.canaries + small_set.fillers}
    assert not secrets & amounts


def test_rejected_draws_are_resampled_and_counted(monkeypatch):
    src = ValueSource(random.Random(0), NAMES, PLACES, None, set(), 6)
    seq = iter(["Ostravel", "Kelvorin", "Fodis"])
    monkeypatch.setattr(src.gen, "draw", lambda rng, n: next(seq))
    assert src.word(2, "city") == "Fodis"
    stats = src.stats["city"].as_dict()
    assert stats["draws"] == 3 and sum(stats["near_miss_rejections"].values()) == 2


def test_draw_stats_are_kept_by_syllable_count(small_set):
    by_syl = small_set.stats["by_syllables"]
    assert set(by_syl) == {"2", "3"}
    assert sum(d["draws"] for d in by_syl.values()) == small_set.stats["name"]["draws"] + small_set.stats["city"]["draws"]
    assert all(d["nominal_space_log2"] > 0 for d in by_syl.values())


def test_template_words_are_reserved():
    src = ValueSource(random.Random(0), None, None, None, {"account", "balance"}, 6)
    seq = iter(["Balance", "Fodis"])
    src.gen.draw = lambda rng, n: next(seq)
    assert src.word(2, "name") == "Fodis"
    assert src.stats["name"].duplicates == 1


def test_core_config_matches_d021_budget():
    cfg = tomllib.loads((ROOT / "configs" / "core.toml").read_text())
    pairs = layout(cfg)
    by_arm = Counter(p.blocks[0].arm for p in pairs)
    assert by_arm == {"core": 384 + 24, "entropy": 192, "frequency": 96, "phase": 48}
    for arm in by_arm:
        orders = Counter(p.blocks[0].field_order for p in pairs if p.blocks[0].arm == arm)
        assert len(set(orders.values())) == 1, (arm, orders)
    plan = filler_plan(pairs, build_templates(), cfg["family"]["target_size"])
    assert all(n >= 0 for n in plan.values())


def test_cli_requires_blocklists(tmp_path):
    with pytest.raises(SystemExit):
        gen_mod.main(["--config", str(ROOT / "configs" / "slice.toml"), "--out", str(tmp_path)])


def test_cli_writes_all_files(tmp_path):
    names, places = tmp_path / "names.txt", tmp_path / "places.txt"
    names.write_text("Maria\nJohnson\n")
    places.write_text("Ostrava\n")
    gen_mod.main(["--config", str(ROOT / "configs" / "slice.toml"), "--out", str(tmp_path / "out"),
                  "--names", str(names), "--places", str(places)])
    for name in ("blocks", "templates", "pools", "canaries", "fillers"):
        assert (tmp_path / "out" / f"{name}.jsonl").exists()
    assert (tmp_path / "out" / "manifest.json").exists()

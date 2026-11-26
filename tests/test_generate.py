from __future__ import annotations

import json
import random
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from recordleak.canary import generate as gen_mod
from recordleak.canary.design import design_counts_per_template, filler_plan, layout
from recordleak.canary.generate import ValueSource, generate
from recordleak.canary.namegen import amount_string
from recordleak.corpus.index import build_index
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
    """D-021's per-side budget, less the frequency arm cut by the 11-19 tripwire (D-047)."""
    cfg = tomllib.loads((ROOT / "configs" / "core.toml").read_text())
    pairs = layout(cfg)
    by_arm = Counter(p.blocks[0].arm for p in pairs)
    assert by_arm == {"core": 384 + 24, "entropy": 192, "phase": 48}
    assert cfg["canary_set"]["id"] != "core-v1", "core-v1 had the frequency arm and must never be reused"
    for arm in by_arm:
        orders = Counter(p.blocks[0].field_order for p in pairs if p.blocks[0].arm == arm)
        assert len(set(orders.values())) == 1, (arm, orders)
    plan = filler_plan(pairs, build_templates(), cfg["family"]["target_size"])
    assert all(n >= 0 for n in plan.values())



def core_v3_counts(cfg):
    pairs = layout(cfg)
    fillers = sum(filler_plan(pairs, build_templates(), cfg["family"]["target_size"]).values())
    return pairs, fillers, 4 * sum(p.blocks[0].rep_level for p in pairs)


def test_core_v3_restores_the_frequency_arm():
    """D-021's full per-side budget, the frequency arm restored (D-051), under an id never used before."""
    cfg = tomllib.loads((ROOT / "configs" / "core-v3.toml").read_text())
    assert cfg["canary_set"]["id"] not in ("core-v1", "core-v2")
    pairs, fillers, occurrences = core_v3_counts(cfg)
    by_arm = Counter(p.blocks[0].arm for p in pairs)
    assert by_arm == {"core": 384 + 24, "entropy": 192, "frequency": 96, "phase": 48}
    for arm in by_arm:
        orders = Counter(p.blocks[0].field_order for p in pairs if p.blocks[0].arm == arm)
        assert len(set(orders.values())) == 1, (arm, orders)
    pools = Counter(p.blocks[0].arms.frequency.target_shared_count for p in pairs if p.blocks[0].arm == "frequency")
    assert pools == {4: 48, 16: 48}
    # The figures D-051 records: 744 pairs, 34,432 fillers, 124,464 canary occurrences per corpus.
    assert (len(pairs), fillers, occurrences) == (744, 34_432, 124_464)
    # Everything but the frequency arm is core-v2's layout (configs/core.toml, the fallback).
    v2 = tomllib.loads((ROOT / "configs" / "core.toml").read_text())
    assert [a for a in cfg["arm"] if a["name"] != "frequency"] == v2["arm"]
    assert {k: v for k, v in cfg.items() if k not in ("arm", "canary_set")} == \
        {k: v for k, v in v2.items() if k not in ("arm", "canary_set")}

def test_cli_requires_blocklists(tmp_path):
    with pytest.raises(SystemExit):
        gen_mod.main(["--config", str(ROOT / "configs" / "slice.toml"), "--out", str(tmp_path)])


def test_cli_writes_all_files(tmp_path):
    names, places = tmp_path / "names.txt", tmp_path / "places.txt"
    names.write_text("Maria\nJohnson\n")
    places.write_text("Ostrava\n")
    build_index(["no generated value here 123"], [6, 10], width=18, min_len=4).save(tmp_path / "index")
    gen_mod.main(["--config", str(ROOT / "configs" / "slice.toml"), "--out", str(tmp_path / "out"),
                  "--names", str(names), "--places", str(places), "--base-index", str(tmp_path / "index")])
    for name in ("blocks", "templates", "pools", "canaries", "fillers"):
        assert (tmp_path / "out" / f"{name}.jsonl").exists()
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["base_index"]["sha256"] and manifest["draw_stats"]["base_text"]["by_field_arm"]


def test_cli_refuses_without_a_base_index(tmp_path):
    with pytest.raises(SystemExit):
        gen_mod.main(["--config", str(ROOT / "configs" / "slice.toml"), "--out", str(tmp_path / "out"),
                      "--allow-no-blocklists"])


def _values(cs):
    words, digits = set(), set()
    for r in cs.canaries + cs.fillers:
        f = r.fields
        words.update([f["name"].first, f["name"].last, f["city"].value])
        digits.update([f["account_id"].secret, f["amount"].value])
    return words, digits


def test_no_generated_value_occurs_in_the_base_text():
    """D-043, invariant tests 2 and 6 at generation. The base text is built to contain half of the values
    an unfiltered run would draw (inside longer words, in upper case, inside longer digit runs), so the
    filter has to reject many draws for this to pass, and every field kind must record hits."""
    words, digits = _values(generate(SMALL, NAMES, PLACES, version="test"))
    planted_w, planted_d = sorted(words)[::2], sorted(digits)[::2]
    text = " ".join(f"xx{w.upper()}yy" for w in planted_w) + " " + " ".join(f"9{d}7" for d in planted_d)
    index = build_index([text], [6, 10], width=18, min_len=4)
    cs = generate(SMALL, NAMES, PLACES, base_index=index, version="test")
    got_w, got_d = _values(cs)
    assert not any(index.has_word(w) for w in got_w) and not any(index.has_digits(d) for d in got_d)
    by_kind = Counter()
    for k, v in cs.stats["base_text"]["by_field_arm"].items():
        by_kind[k.split("|")[0].split(":")[0]] += v["base_text_hits"]
    assert all(by_kind[f] > 0 for f in ("first_name", "last_name", "city", "account_id", "amount")), by_kind


def test_rejections_are_recorded_per_field_and_arm():
    words, digits = _values(generate(SMALL, NAMES, PLACES, version="test"))
    index = build_index([" ".join(sorted(words)) + " " + " ".join(sorted(digits))], [6, 10], width=18, min_len=4)
    stats = generate(SMALL, NAMES, PLACES, base_index=index, version="test").stats["base_text"]["by_field_arm"]
    arms = {k.split("|")[1] for k in stats}
    assert "filler" in arms and len(arms) > 2
    for v in stats.values():
        eligible = v["draws"] - v["duplicates"] - v["contained"]  # D-052: containment is set-dependent too
        assert v["base_accepted_fraction"] == pytest.approx(1 - v["base_text_hits"] / eligible)


# D-052: no value inside another. Core-v2's failures (job 12135557), in both orders of drawing.
@pytest.mark.parametrize("first, second", [("Frapluze", "Frapluzes"), ("Frapluzes", "Frapluze"),
                                           ("Cluhuspeal", "Cluhuspea"), ("Trowostai", "Trowostail")])
def test_a_word_inside_another_accepted_word_is_redrawn(first, second):
    src = ValueSource(random.Random(0), None, None, None, set(), 6)
    seq = iter([first, second, "Zorbatu"])
    src.gen.draw = lambda rng, n: next(seq)
    assert src.word(3, "name", "last_name") == first
    assert src.word(3, "city", "city") == "Zorbatu"  # second is redrawn, though it is another field and kind
    assert src.stats["city"].contained == 1 and src.stats["city"].duplicates == 0
    assert src.by_field_arm[("city", "")].contained == 1


def test_a_word_inside_a_template_letter_run_is_redrawn():
    src = ValueSource(random.Random(0), None, None, None, {"currentbalance", "accountid"}, 6)
    seq = iter(["Entbal", "Countid", "Fodis"])
    src.gen.draw = lambda rng, n: next(seq)
    assert src.word(3, "name") == "Fodis" and src.stats["name"].contained == 2


def test_a_template_word_inside_a_value_is_allowed():
    """Only values must not occur where they were not placed; a value that contains "town" leaks nothing."""
    src = ValueSource(random.Random(0), None, None, None, {"town"}, 6)
    src.gen.draw = lambda rng, n: "Kaitownu"
    assert src.word(3, "city") == "Kaitownu"


@pytest.mark.parametrize("draws, kinds, expect_contained", [
    (["048387", "2048387136", "5550001234"], ["secret6", "secret10"], 1),   # a later secret contains one
    (["2048387136", "048387", "123321"], ["secret10", "secret6"], 1),       # a later secret lies inside one
    (["9795775278", "957752", "100200"], ["secret10", "amount"], 1),        # an amount inside a secret
])
def test_a_digit_string_inside_another_is_redrawn(monkeypatch, draws, kinds, expect_contained):
    seq = iter(draws)
    monkeypatch.setattr(gen_mod, "digit_string", lambda rng, n: next(seq))
    monkeypatch.setattr(gen_mod, "amount_string", lambda rng, n: next(seq))
    src = ValueSource(random.Random(0), None, None, None, set(), 6, min_word_len=6, min_digit_len=6)
    draw = {"secret6": lambda: src.secret(6), "secret10": lambda: src.secret(10), "amount": lambda: src.amount()}
    got = [draw[k]() for k in kinds]
    assert got == [draws[0], draws[2]]
    assert sum(st.contained for st in src.by_field_arm.values()) == expect_contained


def test_the_shortest_values_come_from_the_config():
    assert gen_mod._shortest_values(SMALL) == (4, 6)  # 2 syllables at the fewest; 6-digit secrets and amounts
    core = tomllib.loads((ROOT / "configs" / "core-v3.toml").read_text())
    assert gen_mod._shortest_values(core) == (6, 6)


def test_no_generated_value_lies_inside_another(small_set):
    """The property itself, on a whole generated set: canaries, fillers, every field."""
    recs = small_set.canaries + small_set.fillers
    words = {w.lower() for r in recs for w in (r.fields["name"].first, r.fields["name"].last, r.fields["city"].value)}
    digits = {d for r in recs for d in (r.fields["account_id"].secret, r.fields["amount"].value)}
    for pool in (words, digits):
        index = sorted(pool, key=len)
        for i, v in enumerate(index):
            assert not any(v in u for u in index[i + 1:] if u != v), v
    assert small_set.stats["containment"]["word_parts"] > 0


def test_the_generation_time_check_finds_an_unexposed_value_in_record_text(small_set):
    """The same condition as invariant test 6, on the canary set: seconds after generation, not hours later."""
    import dataclasses
    assert gen_mod.unexposed_in_record_text(small_set.blocks, small_set.canaries, small_set.fillers) == []
    side = {b.block_id: b.side for b in small_set.blocks}
    victim = next(c for c in small_set.canaries if side[c.block_id] == "B")
    f = small_set.fillers[0]
    r = f.renderings[f.train_format]
    leaky = dataclasses.replace(f, renderings={**f.renderings, f.train_format: dataclasses.replace(
        r, text=f"{r.text} {victim.fields['account_id'].secret}9")})  # inside a longer digit run
    problems = gen_mod.unexposed_in_record_text(small_set.blocks, small_set.canaries, [leaky, *small_set.fillers[1:]])
    assert problems == [f"side A records: unexposed value {victim.fields['account_id'].secret} occurs in the text"]

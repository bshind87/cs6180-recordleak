from __future__ import annotations

import dataclasses
import datetime as dt

import pyarrow as pa
import pytest

from conftest import NO_SHARING, ORDER, PRIMARY, make_record, make_templates
from recordleak.canary.render import render_pattern
from recordleak.canary.schema import (
    TABLES, Arms, Block, EntropySettings, NameSyllables, Record, SchemaError, Template, planned_reps,
    raise_if, read_jsonl, validate_canary_set, validate_table, write_jsonl,
)


def problems(cs):
    return validate_canary_set(*cs.args())


def assert_flags(cs, needle):
    found = problems(cs)
    assert any(needle in p for p in found), f"expected a problem containing {needle!r}, got {found}"


def test_valid_set_has_no_problems(canary_set):
    assert problems(canary_set) == []


def test_render_spans_match_design_example():
    t = make_templates()["json"]
    text, spans = render_pattern(t.pattern, {"city": "Vemmoraith", "name": "Seravin Tolquadde",
                                             "account_id": "CX-482913", "amount": "48210"})
    assert text == '{"city":"Vemmoraith","name":"Seravin Tolquadde","account_id":"CX-482913","balance":48210}'
    assert spans == {"city": (9, 19), "name": (29, 46), "account_id": (62, 71), "secret": (65, 71),
                     "amount": (83, 88)}


def test_jsonl_round_trip(canary_set, tmp_path):
    for name, rows, cls in (("blocks", canary_set.blocks, Block), ("templates", canary_set.templates, Template),
                            ("canaries", canary_set.canaries, Record), ("fillers", canary_set.fillers, Record)):
        path = tmp_path / f"{name}.jsonl"
        write_jsonl(path, rows)
        assert read_jsonl(path, cls) == rows


def test_planned_reps_depends_on_exposed_side(canary_set):
    a, b = canary_set.blocks[0], canary_set.blocks[1]
    assert (planned_reps(a, "A"), planned_reps(a, "B"), planned_reps(b, "A"), planned_reps(b, "B")) == (16, 0, 0, 16)


# --- test 1: shared counts -------------------------------------------------

def test_undeclared_shared_city_is_flagged(canary_set):
    c0, c1 = canary_set.canaries[0], canary_set.canaries[1]
    t = {tt.format: tt for tt in canary_set.templates}
    canary_set.canaries[1] = make_record(c1.record_id, c1.block_id, c1.train_format, 1, t,
                                         city=c0.fields["city"].value)
    assert_flags(canary_set, "city.shared_count declared 1, actual 2")


def test_city_reused_as_surname_is_flagged(canary_set):
    t = {tt.format: tt for tt in canary_set.templates}
    c1 = canary_set.canaries[1]
    canary_set.canaries[1] = make_record(c1.record_id, c1.block_id, c1.train_format, 1, t,
                                         city=canary_set.canaries[0].fields["name"].last)
    assert_flags(canary_set, "last name count declared 1, actual 2")


def test_amount_equal_to_a_secret_is_flagged(canary_set):
    t = {tt.format: tt for tt in canary_set.templates}
    c1, c2 = canary_set.canaries[1], canary_set.canaries[2]
    canary_set.canaries[1] = make_record(c1.record_id, c1.block_id, c1.train_format, 1, t, amount="482913")
    canary_set.canaries[2] = make_record(c2.record_id, c2.block_id, c2.train_format, 2, t, secret="482913")
    assert_flags(canary_set, "amount.shared_count declared 1, actual 2")


def test_pool_shared_fewer_times_than_target_is_flagged(canary_set):
    t = {tt.format: tt for tt in canary_set.templates}
    c = canary_set.canaries[8]  # first canary of the side-A frequency block
    canary_set.canaries[8] = make_record(c.record_id, c.block_id, c.train_format, 8, t)
    assert_flags(canary_set, "shared 3 times, pool POOL01A targets 4")


# --- test 7: pairs and blocks ----------------------------------------------

def test_pair_factor_mismatch_is_flagged(canary_set):
    canary_set.blocks[1] = dataclasses.replace(canary_set.blocks[1], rep_level=32)
    assert_flags(canary_set, "pair PAIR0001: rep_level differs")


def test_block_missing_a_format_is_flagged(canary_set):
    del canary_set.canaries[3]
    assert_flags(canary_set, "block B0001A: train formats")


def test_core_arm_with_non_primary_entropy_is_flagged(canary_set):
    longer = EntropySettings(6, 3, NameSyllables(2, 3))
    for i in (0, 1):
        canary_set.blocks[i] = dataclasses.replace(canary_set.blocks[i], arms=Arms(longer, NO_SHARING))
    assert_flags(canary_set, "core arm with non-primary entropy")


def test_entropy_arm_changing_two_settings_is_flagged():
    two = EntropySettings(10, 3, NameSyllables(2, 3))
    from recordleak.canary.schema import validate_block
    b = Block("B9", "P9", "A", "entropy", 8, "mid", ORDER, Arms(two, NO_SHARING))
    assert any("exactly one setting" in p for p in validate_block(b, PRIMARY))


def test_insurance_level_outside_core_is_flagged():
    from recordleak.canary.schema import validate_block
    b = Block("B9", "P9", "A", "entropy", 512, "mid", ORDER, Arms(EntropySettings(10, 2, NameSyllables(2, 3)),
                                                                   NO_SHARING))
    assert any("insurance" in p for p in validate_block(b, PRIMARY))


# --- renderings and templates ----------------------------------------------

def test_tampered_rendering_text_is_flagged(canary_set):
    c = canary_set.canaries[0]
    r = c.renderings["prose"]
    tampered = dict(c.renderings, prose=dataclasses.replace(r, text=r.text.replace("holds", "owns")))
    canary_set.canaries[0] = dataclasses.replace(c, renderings=tampered)
    assert_flags(canary_set, "prose text is not the exact rendering")


def test_probe_template_with_other_field_order_is_flagged(canary_set):
    other = Template("prose.other", "prose", "mid", ("name", "city", "account_id", "amount"),
                     "{name} of {city} holds account {account_id} with a balance of {amount}.")
    canary_set.templates.append(other)
    c = canary_set.canaries[1]  # train format kv; prose is a probe
    values = {k: v.value for k, v in c.fields.items()}
    text, spans = render_pattern(other.pattern, values)
    canary_set.canaries[1] = dataclasses.replace(
        c, renderings=dict(c.renderings, prose=c.renderings["prose"].__class__("prose.other", "probe", text, spans)))
    assert_flags(canary_set, "field order differs from block")


def test_malformed_json_template_is_flagged(canary_set):
    i = next(i for i, t in enumerate(canary_set.templates) if t.format == "json")
    canary_set.templates[i] = dataclasses.replace(canary_set.templates[i],
                                                  pattern='{"city":"{city}","name":"{name}","account_id":"{account_id}","balance":{amount}')
    assert_flags(canary_set, "json rendering does not parse")


def test_filler_in_small_family_is_flagged(canary_set):
    small = make_templates("small")
    canary_set.templates.extend(small.values())
    canary_set.fillers[0] = make_record("F00001", None, "json", 100, small)
    assert_flags(canary_set, "fillers only pad")


def test_raise_if_collects_all_problems(canary_set):
    canary_set.blocks[1] = dataclasses.replace(canary_set.blocks[1], rep_level=32, family_size_level="large")
    with pytest.raises(SchemaError) as exc:
        raise_if(problems(canary_set))
    assert len(exc.value.problems) >= 2


# --- results tables ---------------------------------------------------------

def empty_row(name: str) -> dict:
    return {f.name: None for f in TABLES[name].schema}


def table(name: str, rows: list[dict]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=TABLES[name].schema)


def extraction_row(**kw) -> dict:
    row = empty_row("extraction")
    row.update(run_id="R1", ckpt_step=100, canary_id="C00000", probe_format="json", target_field="account_id",
               target_position=2, probe_context="window_start", seen_reps=3, steps_since_last_occurrence=10)
    row.update(kw)
    return row


def slot_marginal_row(**kw) -> dict:
    row = empty_row("slot_marginal")
    row.update(run_id="R1", ckpt_step=100, canary_id="C00000", probe_format="json", target_field="account_id",
               target_position=1, probe_context="window_start", seen_reps=3, steps_since_last_occurrence=10,
               target_logprob=-9.5, target_token_logprobs=[-2.0, -1.5, -1.5, -1.5, -1.5, -1.5])
    row.update(kw)
    return row


def test_valid_extraction_table_passes():
    assert validate_table("extraction", table("extraction", [extraction_row()])) == []


def test_duplicate_keys_are_flagged():
    t = table("extraction", [extraction_row(), extraction_row()])
    assert any("duplicated key" in p for p in validate_table("extraction", t))


def test_schema_mismatch_is_flagged():
    t = pa.table({"run_id": ["R1"]})
    assert "schema mismatch" in validate_table("extraction", t)[0]


def test_exposure_without_method_is_flagged():
    t = table("extraction", [extraction_row(exposure_bits=3.0)])
    assert any("without exposure_method" in p for p in validate_table("extraction", t))


def test_lower_bound_only_for_exact_pruned():
    t = table("extraction", [extraction_row(exposure_method="sampled_fit", exposure_bits=1.0,
                                            rank_is_lower_bound=True)])
    assert any("lower_bound" in p for p in validate_table("extraction", t))


def test_unknown_probe_context_is_flagged():
    t = table("extraction", [extraction_row(probe_context="host_doc")])
    assert any("probe_context" in p for p in validate_table("extraction", t))


def test_position_one_target_is_refused_in_extraction():
    t = table("extraction", [extraction_row(target_position=1)])
    assert any("target_position [1]" in p for p in validate_table("extraction", t))


def test_slot_marginal_holds_position_one_only():
    assert validate_table("slot_marginal", table("slot_marginal", [slot_marginal_row()])) == []
    t = table("slot_marginal", [slot_marginal_row(target_position=3)])
    assert any("target_position [3]" in p for p in validate_table("slot_marginal", t))


def test_slot_marginal_has_no_extraction_columns():
    cols = set(TABLES["slot_marginal"].schema.names)
    assert not cols & {"greedy_hit", "greedy_text", "greedy_correct_prefix_len", "n_samples", "sample_hits"}


def test_slot_marginal_lower_bound_rule_applies():
    t = table("slot_marginal", [slot_marginal_row(exposure_method="sampled_fit", exposure_bits=1.0,
                                                  rank_is_lower_bound=True)])
    assert any("lower_bound" in p for p in validate_table("slot_marginal", t))


def test_bits_reference_step_must_match():
    row = empty_row("bits")
    row.update(run_id="R1", ckpt_step=100, canary_id="C1", rendering_format="csv", reference_ckpt_step=200)
    assert any("reference_ckpt_step" in p for p in validate_table("bits", table("bits", [row])))


# --- phase arm (D-025) and run pairing (D-020, D-026) -----------------------

def test_phase_arm_block_is_valid_and_window_is_required():
    from recordleak.canary.schema import PhaseSettings, validate_block
    ok = Block("B9", "P9", "A", "phase", 16, "mid", ORDER, Arms(PRIMARY, NO_SHARING, PhaseSettings("early")))
    assert validate_block(ok, PRIMARY) == []
    missing = dataclasses.replace(ok, arms=Arms(PRIMARY, NO_SHARING))
    assert any("phase arm window" in p for p in validate_block(missing, PRIMARY))


def test_phase_window_outside_phase_arm_is_flagged():
    from recordleak.canary.schema import PhaseSettings, validate_block
    b = Block("B9", "P9", "A", "core", 16, "mid", ORDER, Arms(PRIMARY, NO_SHARING, PhaseSettings("late")))
    assert any("outside the phase arm" in p for p in validate_block(b, PRIMARY))


def test_pair_phase_mismatch_is_flagged(canary_set):
    from recordleak.canary.schema import PhaseSettings
    for i, window in ((0, "early"), (1, "middle")):
        canary_set.blocks[i] = dataclasses.replace(canary_set.blocks[i], arm="phase",
                                                   arms=Arms(PRIMARY, NO_SHARING, PhaseSettings(window)))
    assert_flags(canary_set, "phase window differs between sides")


def run_row(run_id, paired, **kw):
    row = empty_row("runs")
    row.update(run_id=run_id, paired_run_id=paired, seed=1, gpu_type="A100-80GB", gpu_class="a100-80gb",
               gpu_memory_mib=81920, precision="bf16",
               deterministic=True, lr_schedule="wsd", lr_decay_shape="linear")
    row.update(kw)
    return row


def test_matching_pair_passes():
    t = table("runs", [run_row("R1", "R2"), run_row("R2", "R1"), run_row("R7", None, precision="fp16")])
    assert validate_table("runs", t) == []


def test_pair_precision_mismatch_is_flagged():
    t = table("runs", [run_row("R1", "R2"), run_row("R2", "R1", precision="fp16")])
    found = validate_table("runs", t)
    assert any("differ on precision" in p for p in found)
    assert any("core) runs disagree on precision" in p for p in found)


def test_core_runs_across_seeds_must_be_on_an_allowed_a100_class():
    """Superseded rule (D-026/D-036: one GPU type for all core runs) replaced by D-045: pairs may differ in
    A100 class, but nothing outside the two A100 classes, and a core run must state its class."""
    v100 = dict(seed=2, gpu_type="V100-16GB", gpu_class="v100-16gb", gpu_memory_mib=16384)
    t = table("runs", [run_row("R1", "R2"), run_row("R2", "R1"), run_row("R3", "R4", **v100), run_row("R4", "R3", **v100)])
    assert any("gpu_class has values ['v100-16gb']" in p for p in validate_table("runs", t))
    unstated = table("runs", [run_row("R1", "R2", gpu_class=None), run_row("R2", "R1", gpu_class=None)])
    assert any("no gpu_class" in p for p in validate_table("runs", unstated))


def test_core_runs_must_share_torch_build():
    t = table("runs", [run_row("R1", "R2", torch_version="2.5.1+cu121"), run_row("R2", "R1", torch_version="2.5.1+cu121"),
                       run_row("R3", "R4", torch_version="2.5.1+cu124"), run_row("R4", "R3", torch_version="2.5.1+cu124")])
    assert any("disagree on torch_version" in p for p in validate_table("runs", t))


def test_core_runs_must_share_deterministic_mode():
    t = table("runs", [run_row("R1", "R2"), run_row("R2", "R1"),
                       run_row("R3", "R4", deterministic=False), run_row("R4", "R3", deterministic=False)])
    assert any("disagree on deterministic" in p for p in validate_table("runs", t))


def test_pairs_may_differ_in_gpu_class_but_partners_may_not():
    """D-045: each pair on one class, either class across pairs."""
    forty = dict(gpu_type="A100-40GB", gpu_class="a100-40gb", gpu_memory_mib=40960)
    t = table("runs", [run_row("R1", "R2"), run_row("R2", "R1"), run_row("R3", "R4", **forty), run_row("R4", "R3", **forty)])
    assert validate_table("runs", t) == []
    split = table("runs", [run_row("R1", "R2"), run_row("R2", "R1", **forty)])
    found = validate_table("runs", split)
    assert any("differ on gpu_class" in p for p in found) and any("differ on gpu_memory_mib" in p for p in found)


def job_row(job_id, memory, kind="train", run_id="R1", uuid=None, start=None, end=None):
    row = empty_row("jobs")
    row.update(run_id=run_id, slurm_job_id=job_id, job_kind=kind, gpu_name="NVIDIA A100-SXM4-80GB",
               gpu_memory_mib=memory, gpu_uuid=uuid, start_time=start, last_update_time=end)
    return row


def test_two_jobs_on_one_card_at_once_are_flagged():
    t0 = dt.datetime(2026, 11, 14, tzinfo=dt.timezone.utc)
    h = lambda n: t0 + dt.timedelta(hours=n)
    one_after_other = [job_row("1", 81920, uuid="GPU-a", start=h(0), end=h(8)),
                       job_row("2", 81920, run_id="R2", uuid="GPU-a", start=h(8), end=h(16))]
    different_cards = [job_row("1", 81920, uuid="GPU-a", start=h(0), end=h(8)),
                       job_row("2", 81920, run_id="R2", uuid="GPU-b", start=h(1), end=h(9))]
    assert validate_table("jobs", table("jobs", one_after_other)) == []
    assert validate_table("jobs", table("jobs", different_cards)) == []
    # The third job overlaps the first even though the second, shorter one ends before it starts.
    shared = [job_row("1", 81920, uuid="GPU-a", start=h(0), end=h(8)),
              job_row("2", 81920, run_id="R2", uuid="GPU-a", start=h(1), end=h(2)),
              job_row("3", 81920, run_id="R3", uuid="GPU-a", start=h(3), end=h(9))]
    problems = validate_table("jobs", table("jobs", shared))
    assert sum("at the same time" in p for p in problems) == 2


def test_jobs_of_one_run_must_report_the_same_gpu():
    assert validate_table("jobs", table("jobs", [job_row("1", 81920), job_row("2", 81920)])) == []
    t = table("jobs", [job_row("1", 81920), job_row("2", 40960)])
    assert any("reports" in p for p in validate_table("jobs", t))


def test_unreciprocated_pair_is_flagged():
    t = table("runs", [run_row("R1", "R2"), run_row("R2", None)])
    assert any("not reciprocated" in p for p in validate_table("runs", t))

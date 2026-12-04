"""Invariances of the execution engine: interventions that write back what is already there change nothing,
interventions act only where they are addressed, and the forward layouts agree in float32."""
import pytest
import torch

from src.interventions import INPUT, EdgeBlock, Patch, PositionSet, Row, capture, record_heads, run
from src.studies.time_helpers import year_clamp, year_mean
from tests.interventions.scenarios import CONTINUATIONS, PAD, STOP, positions, vectors, year_variant
from tests.numerics import score_tolerance
from tests.tiny_model import tiny

TOL = 1e-5
BLOCK_FREE = dict(prefix=None, explicit_mask=False, score_chunk=None)


@pytest.fixture(scope="module")
def llama():
    return tiny()


@pytest.fixture(scope="module")
def hybrid():
    return tiny("tiny_hybrid")


@pytest.fixture(params=["llama", "hybrid"])
def model(request):
    return request.getfixturevalue(request.param)


def execute(model, rows, pp=None, **kw):
    pp = pp or positions()
    return run(model, rows, prompt=pp.input_ids, continuations=CONTINUATIONS, max_new=5, stop_ids=STOP, pad_id=PAD,
               **kw)


def same(a, b, tol=TOL):
    return a.tokens == b.tokens and a.done == b.done and max(abs(x - y) for x, y in zip(a.scores, b.scores)) <= tol


def differs(a, b):
    return a.tokens != b.tokens or max(abs(x - y) for x, y in zip(a.scores, b.scores)) > 1e-3


def test_patch_with_own_captured_state_changes_nothing(model):
    pp = positions()
    P = pp.write
    states = capture(model, [pp.input_ids], P, include_input=True)[:, 0]
    rows = [Row(), Row([Patch(INPUT, P, states[0], "set")])]
    rows += [Row([Patch(l, P, states[l + 1], "set")]) for l in range(len(model.layers))]
    rows.append(Row([Patch(l, P, states[l + 1], "set") for l in range(len(model.layers))]))
    for kw in ({}, BLOCK_FREE):
        native, *patched = execute(model, rows, **kw)
        assert all(same(native, r, score_tolerance(model, TOL)) for r in patched)
    moved = execute(model, [Row([Patch(0, P, states[1] + 1.0, "set")])])[0]
    assert differs(native, moved)


def test_set_then_capture_returns_the_written_state(model):
    pp = positions()
    P = pp.read
    plain = capture(model, [pp.input_ids], P)
    for layer in range(len(model.layers)):
        v = vectors(len(P), d=plain.shape[-1], seed=layer)
        got = capture(model, [pp.input_ids], P, patches=[[Patch(layer, P, v, "set")]])
        assert torch.allclose(got[layer, 0], v.to(got.device), atol=1e-6)
        assert torch.equal(got[:layer], plain[:layer])


def test_edge_block_with_an_empty_side_equals_no_block(llama):
    pp = positions()
    n = len(llama.layers)
    empty_keys = EdgeBlock(PositionSet(pp.block, True), PositionSet(()), 0, n)
    empty_queries = EdgeBlock(PositionSet(()), PositionSet(pp.year), 0, n)
    empty_window = EdgeBlock(PositionSet(pp.block, True), PositionSet(pp.year), 1, 1)
    native, *blocked = execute(llama, [Row(), Row(edges=[empty_keys]), Row(edges=[empty_queries]),
                                       Row(edges=[empty_window])])
    assert all(same(native, r, 0.0) for r in blocked)


def test_blocked_edges_change_only_the_rows_named(llama):
    pp = positions()
    block = pp.block_edges("AG", "Y", 0, len(llama.layers))
    alone = execute(llama, [Row()])[0]
    first, blocked, last = execute(llama, [Row(), Row(edges=[block]), Row()])
    assert same(first, alone) and same(last, alone) and differs(blocked, alone)


def test_blocked_edges_change_only_the_layers_and_queries_named(llama):
    pp = positions()
    T = len(pp.input_ids)
    queries = (15, 16)
    block = EdgeBlock(PositionSet(queries), PositionSet(pp.year), 1, 2)
    plain = capture(llama, [pp.input_ids], range(T))[:, 0]
    cut = capture(llama, [pp.input_ids], range(T), edges=[[block]])[:, 0]
    assert torch.equal(cut[0], plain[0])
    changed = (cut[1] - plain[1]).abs().amax(-1) > 1e-6
    assert changed[list(queries)].all() and not changed[:min(queries)].any()
    assert torch.equal(cut[1, :min(queries)], plain[1, :min(queries)])


def test_head_edits_that_rewrite_nothing_are_no_ops(llama):
    pp = positions()
    Y, F = list(pp.year), pp.final
    head_dim = llama.hf_model.config.hidden_size // llama.hf_model.config.num_attention_heads
    own = record_heads(llama, pp.input_ids, Y, [F])
    zero = torch.zeros(1, head_dim)
    edits = [None, {"edge": [], "ko": [], "z": []}, {"z": [(1, 1, [F], zero, "add")]},
             {"edge": [(0, 1, "RG", own["K"][0][1], own["V"][0][1]), (1, 0, "FG", own["K"][1][0], own["V"][1][0])]}]
    native, *edited = execute(llama, [Row(heads=e) for e in edits], head_year=Y)
    assert all(same(native, r) for r in edited)
    other = record_heads(llama, year_variant(pp.input_ids, Y, [50, 51]), Y, [F])
    moved = execute(llama, [Row(heads={"z": [(1, 1, [F], zero)]}),
                            Row(heads={"edge": [(0, 1, "RG", other["K"][0][1], other["V"][0][1])]})], head_year=Y)
    assert all(differs(native, r) for r in moved)


@pytest.mark.parametrize("layout", [BLOCK_FREE, dict(prefix=None), dict(score_chunk=None),
                                    dict(score_chunk=1, batch=2)])
def test_forward_layouts_agree_in_float32(model, layout):
    pp = positions()
    P = pp.write
    v = vectors(3 * len(P), d=model.hf_model.config.hidden_size, seed=2).view(3, len(P), -1)
    rows = [Row(), Row([Patch(0, P, v[0])]), Row([Patch(1, P, v[1], "set")]),
            Row([Patch(0, P, lambda h: 0.5 * h, "map"), Patch(1, P, v[2])])]
    reference = execute(model, rows)
    assert all(same(a, b, score_tolerance(model, TOL)) for a, b in zip(reference, execute(model, rows, **layout)))


def test_year_clamp_to_the_native_year_state_is_a_no_op(model):
    pp = positions()
    Y = list(pp.year)
    own = [[pp.input_ids[p] for p in Y]]
    native, clamped = execute(model, [Row(), Row(year_clamp(Y, *year_mean(model, pp.input_ids, Y, own)))], **BLOCK_FREE)
    assert same(native, clamped, score_tolerance(model, TOL))
    other = execute(model, [Row(year_clamp(Y, *year_mean(model, pp.input_ids, Y, [[50, 51], [60, 61]])))], **BLOCK_FREE)
    assert differs(native, other[0])


def test_prefix_keys_and_values_of_the_own_prompt_are_a_no_op(llama):
    pp = positions()
    other = positions(seed=5)
    prefix = min(pp.read)
    native, own_kv, own_k = execute(llama, [Row(), Row(prefix_kv=(pp.input_ids, [4, 5], "kv")),
                                            Row(prefix_kv=(pp.input_ids, [3], "k"))], prefix=prefix)
    assert same(native, own_kv) and same(native, own_k)
    swapped = execute(llama, [Row(prefix_kv=(other.input_ids, [4, 5], "kv"))], prefix=prefix)[0]
    assert differs(native, swapped)




def test_same_named_donors_keep_their_outputs_and_control_norms(llama):
    from src.methods.controls import matched
    from src.study.arms import add
    from src.study.runner import Study, Unit, unit_rows

    pp = positions()
    unit = Unit("u", "s", pp.input_ids, {"value": [7]})
    arms = []
    for slot, scale in (("a", 1), ("b", -3)):
        arm = add("own", {0: scale * vectors(1)}, [pp.final], source_unit=slot)
        arms.extend([arm, matched(arm, "dose", 104)])

    def run_arms(selected):
        study = Study("writes", lambda: [unit], lambda _: selected, lambda *_: {}, engine={"native": False, "max_new": 2})
        return unit_rows(llama, study, unit, {})

    rows, scores = run_arms(arms)
    assert [r["source_unit"] for r in rows] == ["a", "a", "b", "b"]
    assert rows[0]["write_norm"] != pytest.approx(rows[2]["write_norm"])
    assert scores[0]["value"] != pytest.approx(scores[2]["value"])
    for i in (0, 2):
        single, reference = run_arms(arms[i:i + 2])
        assert rows[i + 1]["write_target"] == pytest.approx(single[0]["write_norm"])
        for j in (0, 1):
            assert rows[i + j]["tokens"] == single[j]["tokens"]
            assert scores[i + j]["value"] == pytest.approx(reference[j]["value"], abs=TOL)


def test_capture_rejects_unapplied_patch(llama):
    pp = positions()
    for pad_width in (None, len(pp.input_ids) + 1):
        with pytest.raises(ValueError, match="outside its prompt"):
            capture(llama, [pp.input_ids], pp.read, width=pad_width, pad_id=0,
                    patches=[[Patch(0, (len(pp.input_ids),), torch.tensor(1.0))]])


def test_failed_hook_registration_restores_model(llama, monkeypatch):
    from src.interventions import output_hooks
    from src.interventions.heads import HeadEdits

    pp = positions()
    patch = Patch(0, pp.read, torch.tensor(1.0))
    late = Patch(len(llama.layers), pp.read, torch.tensor(1.0))
    block = pp.block_edges("AG", "Y", 0, len(llama.layers))
    attention = llama.mixer(0)
    layer = llama.layers[0]
    old = (dict(layer._forward_hooks), dict(attention._forward_pre_hooks))
    with pytest.raises(IndexError):
        execute(llama, [Row([patch, late], edges=[block])], pp, prefix=None)
    with pytest.raises(IndexError), output_hooks(llama, {0: lambda h: h, len(llama.layers): lambda h: h}):
        pytest.fail("registration should fail before entering the context")
    assert (dict(layer._forward_hooks), dict(attention._forward_pre_hooks)) == old

    def fail(*args, **kwargs):
        raise RuntimeError("registration failed")

    with monkeypatch.context() as m:
        m.setattr(llama.mixer(1), "register_forward_pre_hook", fail)
        with pytest.raises(RuntimeError, match="registration failed"):
            capture(llama, [pp.input_ids], pp.read, edges=[[block]])
    assert dict(attention._forward_pre_hooks) == old[1]

    engine = HeadEdits(llama, pp.year, pp.final)
    original = engine.mod.eager_attention_forward
    previous = dict(attention.o_proj._forward_pre_hooks)
    monkeypatch.setattr(llama.mixer(1).o_proj, "register_forward_pre_hook", fail)
    with pytest.raises(RuntimeError, match="registration failed"):
        record_heads(llama, pp.input_ids, pp.year, [pp.final])
    assert engine.mod.eager_attention_forward is original
    assert dict(attention.o_proj._forward_pre_hooks) == previous

import pytest
import torch

from src.methods import das as fr
from tests.tiny_model import tiny as make_tiny


@pytest.fixture(scope="session")
def tiny():
    return make_tiny()


def batches(model, n=4):
    ids = model.tokenizer.encode("Who held the office in 2005?")
    pos = list(range(len(ids) - 3, len(ids)))
    cont = [65, 256]
    g = torch.Generator().manual_seed(0)
    src = {l: torch.randn(n, len(pos), 32, generator=g) for l in (0, 1)}
    return lambda u: {"prompts": [ids] * n, "conts": [cont] * n, "positions": [pos] * n, "sources": src}


@pytest.mark.parametrize("method", ["boundless", "das"])
def test_fit_methods(tiny, method):
    spec = fr.FitSpec(method=method, updates=3, batch=4, rank=3 if method == "das" else None)
    bases, log = fr.fit(tiny, [0, 1], batches(tiny), spec, pad=tiny.end_of_turn_id)
    assert set(bases) == {0, 1} and log["status"] == "completed" and len(log["loss"]) == 3
    for B in bases.values():
        assert B.shape[1] == 32 and torch.allclose(B @ B.T, torch.eye(B.shape[0]), atol=1e-4)
    if method == "das":
        assert all(B.shape[0] == 3 for B in bases.values())


def test_futility_stops_and_saved_frame_is_unavailable(tiny, tmp_path):
    check = lambda F, with_lift=True: {"ce_dev": 1.0, **({"lift": 0.0, "lift_ci": [-0.1, 0.01],
                                                          "widths": F.widths()} if with_lift else {})}
    bases, log = fr.fit(tiny, [1], batches(tiny), fr.FitSpec(updates=6, batch=4), pad=tiny.end_of_turn_id, check=check)
    assert log["status"] == "stopped_futile" and log["checks"][-1]["conditions"] == ["b"]
    fr.save(tmp_path, "f", bases, {"fit_status": log["status"], "stopped_at": log["stopped_at"]})
    got, why = fr.load(tmp_path, "f")
    assert got is None and "futile" in why
    fr.save(tmp_path, "g", bases, {"fit_status": "completed"})
    got, why = fr.load(tmp_path, "g")
    assert why is None and torch.equal(got[1], bases[1])


def test_span_restricts_the_frame(tiny):
    U = torch.linalg.qr(torch.randn(32, 6))[0]
    bases, _ = fr.fit(tiny, [1], batches(tiny), fr.FitSpec(updates=2, batch=4), pad=tiny.end_of_turn_id, spans={1: U})
    B = bases[1]
    assert torch.allclose(B @ U @ U.T, B, atol=1e-4)

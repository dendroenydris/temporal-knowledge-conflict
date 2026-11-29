import pytest

from src.core import table


def _row(i):
    return {"row": i, "study": "s", "model": "m", "unit": f"u{i}", "subject": "x", "arm": "a", "role": "reference"}


def _score(i):
    return {"row": i, "kind": "full", "candidate": "c", "value": -1.0}


@pytest.mark.parametrize("cut", [0, 1, 2])
def test_interrupted_unit_rolls_back_both_tables(tmp_path, monkeypatch, cut):
    rows, scores = tmp_path / "rows.jsonl", tmp_path / "scores.jsonl"
    table.append_unit(rows, scores, [_row(0)], [_score(0)])
    original_rows, original_scores = rows.read_bytes(), scores.read_bytes()
    append = table._append

    def interrupted(path, records):
        if path == scores and cut:
            return append(path, records)
        if path == rows and cut == 2:
            append(path, records[:1])
        with path.open("a") as f:
            f.write('{"row":')
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(table, "_append", interrupted)
        with pytest.raises(InterruptedError):
            table.append_unit(rows, scores, [_row(1), _row(2)], [_score(1), _score(2)])
    table.recover_unit(rows, scores)
    assert rows.read_bytes() == original_rows and scores.read_bytes() == original_scores
    table.append_unit(rows, scores, [_row(1), _row(2)], [_score(1), _score(2)])
    assert list(table.read(scores, "scores")["row"]) == [0, 1, 2]
    assert list(table.read(rows, "rows")["row"]) == [0, 1, 2]


def test_screen_resume_checks_saved_rule_and_params(tmp_path, monkeypatch):
    from dataclasses import replace

    from src.study import screen as screening

    ran, confirmed = [], []
    monkeypatch.setattr(screening, "run_study", lambda model, study, out, run: ran.append(study))
    screen = screening.Screen("sites", lambda sel: "scan", lambda *args: ([1], True),
                              "top_k", params={"layers": (1, 2)})
    saved = tmp_path / "sites" / "selection.json"

    def resume(s):
        return screening.screen_confirm(None, [s], lambda sel: confirmed.append(sel["sites"].chosen), tmp_path, {})

    resume(screen)
    saved_bytes = saved.read_bytes()
    resume(screen)
    assert ran == ["scan"] and confirmed == [[1], [1]]
    for changed in (replace(screen, rule="best_window"), replace(screen, params={"layers": [2]})):
        with pytest.raises(ValueError, match="different screen"):
            resume(changed)
    assert saved.read_bytes() == saved_bytes
    assert ran == ["scan"] and confirmed == [[1], [1]]

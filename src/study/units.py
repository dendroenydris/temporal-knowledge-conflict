"""Questions, known states and cached activations for studies on real facts."""
from __future__ import annotations

from collections import defaultdict
from functools import cache, cached_property, partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.core.known import Known, PLANNING_RELATIONS
from src.study import plans
from src.utils.formats import read_json, read_jsonl
from src.utils.hashing import seeded_key


def instruction_text(text, instruction):
    """The question body through its question mark, followed by another answer instruction."""
    return text[:text.rindex("?") + 1] + instruction


class Questions:
    """Annual questions keyed by state id by default, with prompt spans and answer readout."""

    def __init__(self, model, materials, *, template="P1", instruction=None, read="after_time", year="digits",
                 answer_format="default", name_caches=(), histories=None, read_span="body_plus_final", collision=True,
                 dictionary=None, key=lambda r: r["state_id"]):
        from src.data.prompts import AnswerFormat
        self.model, self.template, self.instruction, self.read_rule, self.year = model, template, instruction, read, year
        self.read_span, self.collision, self.name_caches = read_span, collision, name_caches
        forms = {template} if isinstance(template, str) else set(template)
        self.rows = {key(r): r for r in plans.schedule(materials) if r["template_id"] in forms}
        self.inv = plans.inventory(materials)
        self.dictionary = dictionary or plans.identity_dictionary(materials)
        self.histories = sorted(histories or {r["history_id"] for r in self.rows.values()})
        self.canon = {c["candidate_id"]: c["canonical"] for v in self.inv.values() for c in v["historical"]}
        self.answer = AnswerFormat(answer_format)
        self.stop_text = self.answer.stop_text(model.tokenizer)
        self._pos = {}

    @cached_property
    def resolver(self):
        from src.core.answer.resolve import Resolver
        return Resolver(plans.name_table(self.histories, self.inv, self.name_caches))

    def pos(self, sid):
        if sid not in self._pos:
            from src.interventions import prompt_positions, schedule_literals
            row = self.rows[sid]
            text = instruction_text(row["text"], self.instruction) if self.instruction else row["text"]
            lit = schedule_literals({**row, "text": text})
            if self.year == "words":
                from src.data.prompts import year_words
                y, w = str(row["year"]), year_words(row["year"])
                i = text.rfind(y)
                text, lit = text[:i] + w + text[i + len(y):], {**lit, "Y": w}
            self._pos[sid] = prompt_positions(self.model, row["template_id"], self.answer.question(text), lit, self.read_span)
        return self._pos[sid]

    def ids(self, sid) -> list[int]:
        return list(self.pos(sid).input_ids)

    def R(self, sid) -> list[int]:
        p = self.pos(sid)
        start = max(list(p.year) + (list(p.subject) if self.read_rule == "after_subject" else [])) + 1
        return list(range(start, p.final + 1))

    def tail(self, sid) -> list[int]:
        """The chat tail: positions after the last question-body token through the final token."""
        p = self.pos(sid)
        return list(range(max(x for x in self.R(sid) if x != p.final and x in p.read) + 1, p.final + 1))

    def aligned(self, a, b, other=None) -> bool:
        """Equal token ids at the read positions of two questions (b in the `other` form when given)."""
        o = other or self
        ia, ib = self.ids(a), o.ids(b)
        return [ia[p] for p in self.R(a)] == [ib[p] for p in o.R(b)]

    def conts(self, sid, qids) -> list[list[int]]:
        return [self.model.continuation_ids(self.ids(sid), self.answer.emitted(self.canon[q])) for q in qids]

    def holders(self, sid) -> set:
        return {c["candidate_id"] for c in self.inv[self.rows[sid]["history_id"]]["historical"]}

    def read(self, sid, tokens, done, extra=(), resolver=None) -> dict:
        """Generated answer columns, including the reason a readout is unusable."""
        from src.core.answer.classify import score_answer
        if set(tokens) & set(self.model.forbidden_generated_ids):
            return {"done": done, "missing": "mode_violation"}
        text, row = self.model.answer_text(tokens), self.rows[sid]
        s = score_answer(text, dictionary=self.dictionary, holders=self.holders(sid) | {x for x in extra if x},
                         resolver=resolver or self.resolver, applicability=row["applicability"],
                         answer_format=self.answer.name, truncated=not done, subject=row.get("subject_surface"))
        ids = list(s["identity_ids"])
        out = {"text": text, "done": done, "identity": ids[0] if len(ids) == 1 else None, "identities": ids,
               "relation": s["category"], "answer_form": "several" if len(ids) > 1 else "singleton" if ids else "empty"}
        if self.collision:
            out["missing"] = "collision" if s["tier"] == "ambiguous" or len(ids) > 1 else None
        return out


def known(materials, labels, *, template="P1", subjects=None) -> Known:
    """Join the annual schedule of one form to the model's planning labels."""
    rows = [r for r in plans.schedule(materials, template) if r["property_pid"] in plans.PERSON_PROPERTIES
            and (subjects is None or r["subject_id"] in subjects)]
    lab = plans.answer_labels(labels) if not isinstance(labels, dict) else labels
    t = pd.DataFrame([{"id": r["state_id"], "subject": r["subject_id"], "history": r["history_id"], "time": r["year"],
                       "form": template, "holder": r.get("gold_id"), "relation_pid": r["property_pid"],
                       "episode": r.get("episode_index"), "prompt_id": r["prompt_id"],
                       "answer": ((lab.get(r["prompt_id"]) or {}).get("identity_ids") or [None])[0],
                       "relation": (lab.get(r["prompt_id"]) or {}).get("category")} for r in rows])
    t["relation"] = t["relation"].replace(PLANNING_RELATIONS)
    return Known(t.astype(object).where(t.notna(), None))


def k_folds(units, key, k, tag="fold") -> dict:
    """Assign sorted units round-robin, using a seeded hash order when key is given."""
    parts = (key,) if tag is None else (key, tag)
    order = sorted(set(units), key=None if key is None else lambda u: seeded_key(*parts, u))
    return {u: i % k for i, u in enumerate(order)}


def subject_folds(subjects, key, k=2) -> dict:
    return k_folds(subjects, key, k)


def inner_folds(fold: dict, key, k=5) -> dict:
    """Assign inner folds independently within each outer fold."""
    inner = {}
    for f in sorted(set(fold.values())):
        inner.update(k_folds((s for s, outer in fold.items() if outer == f), key, k, "inner"))
    return inner


def frames_config(run) -> dict:
    """The study config of the last invocation of a time_frame run (its label pass, materials, folds and sites)."""
    return read_json(Path(run) / "manifest.json")["runs"][-1]["config"]["study"]


class FramesRun:
    """Saved interchange config, states and frame bases shared by downstream studies."""

    def __init__(self, path, model=None):
        self.run, self.model = Path(path), model
        cfg = self.config = frames_config(self.run)
        self.materials, self.labels = list(cfg["inputs"]["materials"]), cfg["inputs"]["labels"]
        self.caches = list(cfg["name_caches"])
        self.key, self.seed = cfg["pairs"]["key"], int(cfg["fit"]["seed"])
        self.form = cfg.get("form", "year_last")
        self.sites = {k: v if isinstance(v, list) else [v] for k, v in cfg["sites"].items()}
        self.known = known(self.materials, self.labels)
        self.fold = subject_folds(self.known.table["subject"], self.key)
        self.inner = inner_folds(self.fold, self.key)

    @cached_property
    def questions(self) -> Questions:
        return Questions(self.model, self.materials, name_caches=self.caches)

    @cached_property
    def _load(self):
        from src.methods.das import load
        return cache(partial(load, self.run / "frames"))

    def frame_id(self, site, fold) -> str:
        return f"MT@{site}-f{fold}-s{self.seed}"

    def bases(self, site, fold) -> dict | None:
        return self._load(self.frame_id(site, fold))[0]


def correct_states(frames):
    """Planning states whose native answer is their single gold holder."""
    t = frames.known.table
    return list(t[(t["relation"] == "asked") & t["holder"].notna() & t["answer"].eq(t["holder"])].itertuples())


class States:
    """Memory-mapped float16 block outputs, grouped by layer and read-span length."""

    def __init__(self, root):
        self.root = Path(root)
        self.idx = read_json(self.root / "index.json") if (self.root / "index.json").exists() else {"rows": {}}
        self._arr = {}

    def has(self, sid) -> bool:
        return sid in self.idx["rows"]

    def get(self, layer, sid) -> torch.Tensor:
        n, i = self.idx["rows"][sid]
        k = (layer, n)
        if k not in self._arr:
            self._arr[k] = np.load(self.root / f"L{layer}-R{n}.npy", mmap_mode="r")
        return torch.from_numpy(np.asarray(self._arr[k][i], np.float32))

    @classmethod
    def capture(cls, model, questions: Questions, sids, layers, root, batch=32) -> "States":
        """Capture (or reuse) the states of `sids` at `layers`."""
        from src.interventions.hooks import capture
        from src.utils.formats import dumps
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        by = defaultdict(list)
        for s in dict.fromkeys(sids):
            by[(len(questions.ids(s)), len(questions.R(s)))].append(s)
        rows, arrays, offsets = {}, defaultdict(list), defaultdict(int)
        for (T, n), group in sorted(by.items()):
            for i in range(0, len(group), batch):
                part = group[i:i + batch]
                h = capture(model, [questions.ids(s) for s in part], [questions.R(s) for s in part], layers=list(layers))
                for j, l in enumerate(layers):
                    arrays[(l, n)].append(h[j].to(torch.float16).cpu().numpy())
            rows.update((s, [n, i]) for i, s in enumerate(group, offsets[n]))
            offsets[n] += len(group)
        for (l, n), parts in arrays.items():
            np.save(root / f"L{l}-R{n}.npy", np.concatenate(parts))
        (root / "index.json").write_text(dumps({"rows": rows, "layers": list(layers)}))
        return cls(root)


def read_rows(path) -> list[dict]:
    return read_jsonl(path) if Path(path).exists() else []

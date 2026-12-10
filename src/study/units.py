"""Questions, known states and cached activations for studies on real facts."""
from __future__ import annotations

from collections import defaultdict
from functools import cache, cached_property, lru_cache, partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.core.known import Known, PLANNING_RELATIONS, applicability
from src.study import plans
from src.utils.formats import iter_jsonl, read_json, read_jsonl
from src.utils.hashing import seeded_key


def instruction_text(text, instruction):
    """The question body through its question mark, followed by another answer instruction."""
    return text[:text.rindex("?") + 1] + instruction


def read_positions(p, rule="after_time"):
    start = max(list(p.year) + (list(p.subject) if rule == "after_subject" or not p.year else [])) + 1
    return list(range(start, p.final + 1))


class Questions:
    """Annual questions keyed by state id by default, with prompt spans and answer readout."""

    def __init__(self, model, materials, *, template="P1", instruction=None, read="after_time", year="digits", cue=None,
                 answer_format="default", name_caches=(), histories=None, read_span="body_plus_final", collision=True,
                 dictionary=None, key=lambda r: r["state_id"], completion_years=None, completion_seed=0,
                 sample_demonstrations=False, share_demonstrations_by_history=False, same_relation_demonstrations=()):
        from src.data.prompts import AnswerFormat, load_templates
        self.model, self.template, self.instruction, self.read_rule, self.year = model, template, instruction, read, year
        self.read_span, self.collision, self.name_caches = read_span, collision, name_caches
        forms = {template} if isinstance(template, str) else set(template)
        self.rows = {key(r): r for r in plans.schedule(materials) if r["template_id"] in forms}
        self.inv = plans.inventory(materials)
        self.dictionary = dictionary or plans.identity_dictionary(materials)
        self.histories = sorted(histories or {r["history_id"] for r in self.rows.values()})
        self.canon = {c["candidate_id"]: c["canonical"] for v in self.inv.values() for c in v["historical"]}
        self.answer = AnswerFormat(answer_format)
        self.completion_years, self.completion_seed = completion_years, completion_seed
        self.completion_templates = load_templates() if completion_years is not None else None
        self.sample_demonstrations = sample_demonstrations
        self.demo_reference = {}
        if sample_demonstrations:
            self.relation_demo_pools = {pid: [] for pid in same_relation_demonstrations}
            self.demo_pool = []
            for k, r in self.rows.items():
                if len(r["applicability"]["applicable_ids"]) == 1:
                    self.relation_demo_pools.get(r["property_pid"], self.demo_pool).append(k)
            if share_demonstrations_by_history:
                for k, row in self.rows.items():
                    h = row["history_id"]
                    self.demo_reference[h] = min(k, self.demo_reference.get(h, k))
            self.pos = lru_cache(maxsize=2048)(self.pos)
        self.raw = bool(completion_years is not None or sample_demonstrations or model.raw_prompt)
        self.stop_text = self.end_of_line if self.raw else self.answer.stop_text(model.tokenizer)
        self._demos = {}
        self.cue, self._pos = cue, {}

    def end_of_line(self, tokens):
        return "\n" in self.model.answer_text(tokens).lstrip()

    def answer_text(self, tokens):
        text = self.model.answer_text(tokens)
        return text.lstrip().partition("\n")[0] if self.raw else text

    @cached_property
    def resolver(self):
        from src.core.answer.resolve import Resolver
        return Resolver(plans.name_table(self.histories, self.inv, self.name_caches))

    def row(self, sid):
        return self.rows[sid] if sid in self.rows else self.rows[sid.rsplit("~", 1)[-1]]

    def pos(self, sid):
        if sid not in self._pos:
            from src.interventions import prompt_positions, schedule_literals
            row = self.row(sid)
            if self.completion_templates is not None or self.sample_demonstrations:
                from src.data.prompts import completion_examples, completion_query, sampled_completion_examples
                h = row["history_id"]
                if self.sample_demonstrations:
                    h = self.demo_reference.get(h, sid.split("~", 1)[0])
                if h not in self._demos:
                    if self.sample_demonstrations:
                        pool = self.relation_demo_pools.get(row["property_pid"])
                        demos = sampled_completion_examples(
                            self.rows, self.demo_pool if pool is None else pool, h, self.canon, self.completion_seed,
                            exclude_year=not self.demo_reference, same_relation=pool is not None)
                    else:
                        demos = completion_examples(self.rows.values(), row, self.completion_years[h], self.holders(sid),
                                                    self.canon, self.dictionary, self.completion_seed)
                    self._demos[h] = "".join(f"{completion_query(self.completion_templates, d)[0]} {a}.\n"
                                             for d, a in demos)
                text, spans = completion_query(self.completion_templates, row)
                pos = prompt_positions(self.model, "P0", text, spans, self.read_span, prefix=self._demos[h], raw=True)
                if not self.sample_demonstrations:
                    self._pos[sid] = pos
                return pos
            text = instruction_text(row["text"], self.instruction) if self.instruction else row["text"]
            lit = schedule_literals({**row, "text": text})
            template = row["template_id"]
            if self.cue is not None:
                from src.data.prompts import form_text
                text, lit = form_text({**row, "text": text}, self.cue)
                template = "P1" if lit.get("Y") else "Pn"
            if self.year == "words":
                from src.data.prompts import year_words
                y, w = str(row["year"]), year_words(row["year"])
                i = text.rfind(y)
                text, lit = text[:i] + w + text[i + len(y):], {**lit, "Y": w}
            self._pos[sid] = prompt_positions(self.model, template, self.answer.question(text), lit, self.read_span)
        return self._pos[sid]

    def ids(self, sid) -> list[int]:
        return list(self.pos(sid).input_ids)

    def R(self, sid) -> list[int]:
        return read_positions(self.pos(sid), self.read_rule)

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
        return [self.continuation(sid, self.answer.emitted(self.canon[q])) for q in qids]

    def continuation(self, sid, text):
        return self.model.continuation_ids(self.ids(sid), (" " if self.raw else "") + text)

    def holders(self, sid) -> set:
        return {c["candidate_id"] for c in self.inv[self.row(sid)["history_id"]]["historical"]}

    def read(self, sid, tokens, done, extra=(), resolver=None) -> dict:
        """Generated answer columns, including the reason a readout is unusable."""
        from src.core.answer.classify import score_answer
        if set(tokens) & set(self.model.forbidden_generated_ids):
            return {"done": done, "missing": "mode_violation"}
        text, row = self.answer_text(tokens), self.row(sid)
        s = score_answer(text, dictionary=self.dictionary, holders=self.holders(sid) | {x for x in extra if x},
                         resolver=resolver or self.resolver, applicability=row["applicability"],
                         answer_format=self.answer.name, truncated=not done, subject=row.get("subject_surface"))
        ids = list(s["identity_ids"])
        out = {"text": text, "done": done, "identity": ids[0] if len(ids) == 1 else None, "identities": ids,
               "relation": s["category"], "answer_form": "several" if len(ids) > 1 else "singleton" if ids else "empty"}
        if self.collision:
            out["missing"] = "collision" if s["tier"] == "ambiguous" or len(ids) > 1 else None
        return out


def native_answers(q, ids, *, max_new, batch):
    """Generate and resolve one native answer per distinct state."""
    ids = list(dict.fromkeys(ids))
    if not ids:
        return {}
    answers = q.model.generate([q.ids(s) for s in ids], max_new, batch_size=batch)
    return {s: q.read(s, a.token_ids, a.stopped) for s, a in zip(ids, answers)}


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


DATED_TEMPLATES = {"year_last": "P1", "year_first": "P0"}
DATED_FORMS = {t: f for f, t in DATED_TEMPLATES.items()}


def final_dated_answers(path, model):
    """Native dated rows from the final resolver, keyed by form and semantic state."""
    from src.data.excluded_subjects import EXCLUDED_SUBJECTS
    from src.reanalysis.answer_inputs import answer_class

    out = {t: {} for t in DATED_FORMS}
    for r in iter_jsonl(path):
        form = r.get("form")
        if (form not in DATED_TEMPLATES or r.get("model") != model or r.get("role") != "native"
                or r.get("study") != "answers" or r.get("state_kind", "annual") != "annual"
                or r.get("excluded") or r["subject"] in EXCLUDED_SUBJECTS):
            continue
        sid = r.get("state") or f'{r["history"]}:{r["time"]}'
        bank = out[DATED_TEMPLATES[form]]
        if sid in bank:
            raise ValueError(f"duplicate final dated answer: {sid}, {form}")
        bank[sid] = {"state_id": sid, "year": r["time"], "history_id": r["history"], "subject_id": r["subject"],
                     "valid_ids": sorted(applicability(r)), "uncertain_ids": r.get("primary_uncertain")
                     or (r.get("labels") or {}).get("uncertain") or r.get("uncertain") or [],
                     "native_ids": r.get("endorsed", r.get("identities")) or [],
                     "category": answer_class(r, "primary"), "prompt": r.get("prompt"),
                     "missing": r.get("missing") or r.get("technical") or r.get("done") is False}
    return out


def final_correct(r):
    return not r["missing"] and r["category"] == "correct" and len(r["valid_ids"]) == 1 and r["native_ids"] == r["valid_ids"]


class FinalReadout:
    """Resolve checkpoint outputs against the same primary applicability as the archived answers."""

    def __init__(self, path, caches):
        from src.core.answer.classify import MentionParser
        from src.core.answer.resolve import Resolver, load_names
        from src.data.history import identity_names, memberships, read_support

        self.support = read_support(path)
        self.members = memberships(self.support)
        names = load_names(self.members, caches, fallback=identity_names(self.support))
        self.parser, self.resolver = MentionParser(names), Resolver(names)

    def __call__(self, q, archive, sid, tokens, done, *, line_only=False):
        from src.core.answer.classify import classify_conflict, score_answer
        from src.core.answer.parse import extract_answer

        text = q.answer_text(tokens) if line_only else q.model.answer_text(tokens)
        forbidden = bool(set(tokens) & set(q.model.forbidden_generated_ids))
        row, labels = q.rows[sid], archive.get(sid)
        history = self.support[row["history_id"]]
        app = history.applicability(row["year"]) if labels is None else {
            "applicable_ids": labels["valid_ids"], "uncertain_ids": labels["uncertain_ids"],
            "evaluable": bool(labels["valid_ids"])}
        scored = score_answer(text, dictionary=q.dictionary, holders=history.holders, resolver=self.resolver,
                              applicability=app, truncated=not done, technical_missing=forbidden,
                              subject=row.get("subject_surface"), answer_format=q.answer.name)
        plain = extract_answer(text, q.answer.name) if q.answer.name == "answer_tag" else text
        cl = classify_conflict({**row, "applicability": app},
                               {**scored, "raw_text": plain, "truncated": not done, "technical_missing": forbidden},
                               self.parser, history, self.members)
        ids, category = cl["endorsed_ids"], cl["presentation_class"]
        return {"text": cl["raw_text"], "done": done, "missing": "mode_violation" if forbidden else "technical" if cl["technical"] else None,
                "identity": ids[0] if len(ids) == 1 else None, "identities": ids, "answer_form": cl["completion"],
                "relation": PLANNING_RELATIONS.get(category, category), "category": category}


def replay_answers(q, sids, read, *, max_new, batch):
    """Replay the same unpatched engine used to emit native rows, once per prompt."""
    from src.interventions import Row, run

    groups, out = defaultdict(list), {}
    for sid in sorted(set(sids)):
        groups[len(q.ids(sid))].append(sid)
    for xs in groups.values():
        outputs = run(q.model, [Row(prompt=q.ids(s), score=False) for s in xs], max_new=max_new,
                      stop_ids=q.model.stop_token_ids, stop_text=q.stop_text, batch=batch, prefix=0)
        for sid, gen in zip(xs, outputs, strict=True):
            out[sid] = {**read(sid, gen.tokens, gen.done), "tokens": list(gen.tokens)}
    return out


def replay_matches(answer, category, ids):
    return answer["done"] and not answer["missing"] and answer["category"] == category and answer["identities"] == ids


def k_folds(units, key, k, tag="fold") -> dict:
    """Assign sorted units round-robin, using a seeded hash order when key is given."""
    parts = (key,) if tag is None else (key, tag)
    order = sorted(set(units), key=None if key is None else lambda u: seeded_key(*parts, u))
    return {u: i % k for i, u in enumerate(order)}


def subject_folds(subjects, key, k=2, partition=None) -> dict:
    """Assign subjects to folds, respecting a shared experimental partition where supplied."""
    folds = k_folds(subjects, key, k)
    if partition:
        fixed = {s: i for i, group in enumerate(read_json(partition)) for s in group}
        folds.update({s: fixed[s] for s in folds.keys() & fixed.keys()})
    return folds


def inner_folds(fold: dict, key, k=5) -> dict:
    """Assign inner folds independently within each outer fold."""
    inner = {}
    for f in sorted(set(fold.values())):
        inner.update(k_folds((s for s, outer in fold.items() if outer == f), key, k, "inner"))
    return inner


def frames_config(run) -> dict:
    """The label pass, materials, folds and sites of the fitted frames."""
    manifest = Path(run) / "manifest.json"
    for entry in reversed(read_json(manifest)["runs"]):
        if "fit" in entry.get("stages", ["fit"]):
            return entry["config"]["study"]
    raise ValueError(f"No frame fit recorded in {manifest}")


class FramesRun:
    """Saved interchange config, states and frame bases shared by downstream studies."""

    def __init__(self, path, model=None):
        self.run, self.model = Path(path).resolve(), model
        cfg = self.config = frames_config(self.run)
        self.materials = [self.run / p for p in cfg["inputs"]["materials"]]
        self.labels = self.run / cfg["inputs"]["labels"]
        self.caches = [self.run / p for p in cfg["name_caches"]]
        self.key, self.seed = cfg["pairs"]["key"], int(cfg["fit"]["seed"])
        self.form = cfg.get("form", "year_last")
        self.sites = {k: v if isinstance(v, list) else [v] for k, v in cfg["sites"].items()}
        self.known = known(self.materials, self.labels)
        pairs = cfg["pairs"]
        if assignments := pairs.get("assignments"):
            self.fold, self.inner = (read_json(self.run / assignments)[k] for k in ("fold", "inner"))
            if not set(self.known.table["subject"]) <= self.fold.keys() & self.inner.keys():
                raise ValueError(f"{self.run}: saved fold assignments do not cover the planning rows")
        else:
            partition = self.run / pairs["partition"] if pairs.get("partition") else None
            self.fold = subject_folds(self.known.table["subject"], self.key, partition=partition)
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
    return read_jsonl(path, missing_ok=True)

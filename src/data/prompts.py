"""Question rendering from configs/prompts/questions.yaml for annual (P0/P1/Pn), recall, recognition, and time-cue forms."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

FORMS = ("P0", "P1", "Pn")
DEFAULT_TEMPLATES = Path(__file__).resolve().parents[2] / "configs/prompts/questions.yaml"

YEARS_AFTER_FORM, YEARS_BEFORE_FORM, YEARS_AGO_FORM = "F1a", "F1b", "F2"
OFFSET_FORMS = (YEARS_AFTER_FORM, YEARS_BEFORE_FORM)
OFFSETS = (3, 5, 8)
SMALL = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def load_templates(path=DEFAULT_TEMPLATES) -> dict:
    from omegaconf import OmegaConf
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def relation_text(templates: Mapping, kind: str, pid: str, *, role: str, subject: str, year=None, answer=None) -> str:
    """Fill one template of a relation (a question form, "recall", or "statement")."""
    if pid in templates["person_relations"]:
        template = templates["person"][kind]
    elif pid in templates["relations"]:
        template = templates["relations"][pid][kind]
    else:
        raise ValueError(f"no question template for relation {pid}")
    return template.format(year=year, role=role.replace("-", " "), subject=subject, answer=answer)


def annual_question(templates: Mapping, form: str, state: Mapping) -> str:
    """The question of one annual state (property_pid, role, subject_surface, year) in one form."""
    if form not in FORMS:
        raise ValueError(f"unknown question form {form!r}")
    return relation_text(templates, form, state["property_pid"], role=state.get("role", ""),
                         subject=state["subject_surface"], year=None if form == "Pn" else state["year"])


def recall_question(templates: Mapping, pid: str, *, role: str, subject: str) -> str:
    return relation_text(templates, "recall", pid, role=role, subject=subject) + templates["recall_instruction"]


def recognition_question(templates: Mapping, pid: str, *, role: str, subject: str, year: int, answer: str) -> str:
    statement = relation_text(templates, "statement", pid, role=role, subject=subject, answer=answer)
    return templates["recognition"].format(year=year, statement=statement)


def with_answer_format(question: str, suffix: str | None) -> str:
    """The question with an answer-format instruction appended (none for the default format)."""
    return question + (suffix or "")


ANSWER_TAG_SUFFIX = " Output the answer inside <answer>...</answer>."


class AnswerFormat:
    """Answer formatting mode: bare (`default`) or `<answer>...</answer>` (`answer_tag`)."""

    def __init__(self, name: str = "default", suffix: str = ANSWER_TAG_SUFFIX):
        if name not in ("default", "answer_tag"):
            raise ValueError(f"unknown answer format {name!r}")
        self.name = name
        self.suffix = suffix if name == "answer_tag" else ""

    @property
    def tagged(self) -> bool:
        return self.name == "answer_tag"

    def question(self, text: str) -> str:
        return with_answer_format(text, self.suffix)

    def emitted(self, answer: str) -> str:
        return f"<answer>{answer}</answer>" if self.tagged else answer

    def stop_text(self, tokenizer):
        """stop_text(tokens) of the engine: the closing tag in the last eight decoded tokens; None for the default."""
        return (lambda ids: "</answer>" in tokenizer.decode(ids[-8:])) if self.tagged else None


def two_digit(n: int) -> str:
    if n < 20:
        return SMALL[n]
    t, u = divmod(n, 10)
    return TENS[t] + ("-" + SMALL[u] if u else "")


def year_words(y: int) -> str:
    """1990s: 'nineteen ninety-five'; 2000-2099: 'two thousand and five' / 'two thousand and twenty-four'."""
    if 1900 <= y < 2000:
        return "nineteen " + two_digit(y - 1900)
    if 2000 <= y < 2100:
        return "two thousand" + ("" if y == 2000 else " and " + two_digit(y - 2000))
    raise ValueError(y)


def form_spec(form: str, year=None, offset: int = 5, wording: int = 0, *, event=None, record=None) -> dict:
    """Template fields of a time-cue form plus its resolved and literal years."""
    z = {"form": form, "wording": wording, "resolved_year": year, "literal_year": None, "offset": 0, "template_id": "TSF-when"}
    if form in OFFSET_FORMS:
        s = offset if form == YEARS_AFTER_FORM else -offset
        z.update(offset=s, literal_year=year, resolved_year=year + s,
                 when=("in the year " if wording else "") + f'{SMALL[offset]} years {"after" if s > 0 else "before"} {year}')
    elif form == YEARS_AGO_FORM:
        z.update(template_id="TSF-ref-alt" if wording else "TSF-ref", ref=year, literal_year=year, offset=-offset,
                 resolved_year=year - offset, when=f"{SMALL[offset]} years ago")
    elif form == "F4":
        z.update(when=f'in the year {"when " if wording else ""}{event["text"]}',
                 resolved_year=event["model_year"], true_year=event["true_year"])
    elif form == "lexrole":
        z.update(template_id="TSF-lexrole", record=record, literal_year=record, when=f"in {year}")
    elif form == "digit":
        z.update(template_id="P1", year=year, literal_year=year)
    elif form == "words":
        z.update(when="in " + year_words(year), literal_year=year)
    elif form == "Pn":
        z.update(template_id="Pn", resolved_year=None)
    elif form in ("currently", "this-year", "last-year"):
        z.update(template_id="TSF-past" if form == "last-year" else "TSF-now", when=form.replace("-", " "), resolved_year=None)
    else:
        raise ValueError(f"unknown form {form}")
    return z


def form_text(row: Mapping, sp: Mapping) -> tuple[str, dict]:
    """(question text, placeholder literals) of a year-last schedule row rendered in time-cue form `sp`."""
    text, year = row["text"], row["year"]
    role = (row.get("role") or "").replace("-", " ")
    cut = f" in {year}?"
    if not role or role not in text or text.count(cut) != 1 or not text.startswith("Who was "):
        raise ValueError(f"no time-form question for {row['state_id']}")
    head, instruction = text[:text.index(cut)], text[text.index(cut) + len(cut):]
    t = sp.get("template_id")
    lit = {"S": row["subject_surface"], "R": role}
    if "auxiliary" in sp:
        head = f"Who {sp['auxiliary']} " + head[len("Who was "):]
        if when := sp.get("when"):
            q, lit["Y"] = f"{head} {when}?{instruction}", when
        else:
            q = f"{head}?{instruction}"
        if q.count(role) != 1:
            lit.pop("R")
    elif t == "P1":
        q = f"{head} in {sp['year']}?{instruction}"
        lit["Y"] = str(sp["year"])
    elif t == "Pn":
        q = f"{head}?{instruction}"
    else:
        when = f"{head} {sp['when']}?{instruction}"
        lit["Y"] = sp["when"]
        if t in ("TSF-when", "TSF-past"):
            q = when
        elif t == "TSF-now":
            q = "Who is " + when[len("Who was "):]
        elif t == "TSF-ref":
            q, lit["Z"] = f"It is {sp['ref']}. {when}", str(sp["ref"])
        elif t == "TSF-ref-alt":
            q, lit["Z"] = f"The current year is {sp['ref']}. {when}", str(sp["ref"])
        elif t == "TSF-lexrole":
            q, lit["Z"] = f"Regarding record number {sp['record']}: w{when[1:]}", str(sp["record"])
        else:
            raise ValueError(f"unknown template {t}")
    return q, lit

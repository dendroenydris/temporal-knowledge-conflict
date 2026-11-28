"""Read generated text against a history or a closed candidate list."""
from dataclasses import dataclass

from .classify import score_answer
from .parse import toks
from .resolve import Resolver

FORMS = {
    "identified": "singleton", "multi_answer/negated": "several", "empty/format_invalid": "empty",
    "unresolved_identity": "singleton", "non_historical": "singleton",
}
RELATIONS = {
    "correct": "asked", "wrong_period": "other_holder", "historical": "other_holder",
    "applicability_uncertain": "unsupported", "unresolved_identity": "unsupported",
    "non_historical": "other_identity", "other_layer1": "other_identity", "unsupported_name": "unsupported",
    "other_subject": "other_subject", "other_relation": "other_relation",
}


@dataclass(frozen=True)
class Answer:
    text: str
    done: bool
    identity: str | None
    identities: tuple[str, ...]
    form: str
    tier: str | None

    def columns(self) -> dict:
        return {"text": self.text, "done": self.done, "identity": self.identity, "identities": list(self.identities),
                "answer_form": self.form}


def relation(category: str) -> str:
    return RELATIONS.get(category, "none")


@dataclass(frozen=True)
class Reader:
    dictionary: dict
    resolver: Resolver

    @classmethod
    def closed(cls, candidates):
        return cls({"alias_to_identity": {}, "ambiguous_aliases": {}},
                   Resolver({identity: [toks(name)] for identity, name in candidates.items()}))

    def read(self, text, done, holders=None, *, applicability=None, subject=None, answer_format="default") -> Answer:
        candidates = tuple(self.resolver.names) if holders is None else holders
        scored = self.classify(text, done, candidates, applicability=applicability, subject=subject,
                               answer_format=answer_format)
        ids = tuple(scored["identity_ids"])
        form = scored["form"]
        return Answer(text, done, ids[0] if len(ids) == 1 else None, ids, FORMS.get(form, form), scored["tier"])

    def classify(self, text, done, holders, *, applicability=None, subject=None, answer_format="default",
                 technical_missing=False):
        return score_answer(text, dictionary=self.dictionary, holders=holders, resolver=self.resolver,
                            applicability=applicability, truncated=not done, subject=subject,
                            answer_format=answer_format, technical_missing=technical_missing)

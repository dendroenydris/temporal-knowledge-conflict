import pytest

from src.core.answer.parse import toks
from src.core.answer.resolve import (
    Match, Resolution, Resolver, extended_name, foreign_names, match, name_conflicts, name_tier, short_name_match,
)


NAMES = {
    "calder": [toks("Élodie Calder"), toks("Ellie Vale")],
    "vale": [toks("Élodie Vale")],
    "finch": [toks("Marcus Finch")],
    "other_finch": [toks("Tobias Finch")],
    "outsider": [toks("Daria Élodie Calder")],
}
HOLDERS = ("calder", "vale", "finch", "other_finch")


@pytest.mark.parametrize(("answer", "tier"), [
    ("Élodie Calder", "exact"),
    ("Elodie Calder", "exact"),
    ("Ellie Vale", "exact"),
    ("Calder", "unique_short"),
    ("E. Calder", "surname_given"),
    ("Élodie Mae Calder", "token_subset"),
])
def test_same_holder(answer, tier):
    assert match(answer, HOLDERS, NAMES) == Match("calder", tier, "unique")
    assert Resolver(NAMES).resolve(answer, HOLDERS) == Resolution("calder", tier)


def test_short_name_requires_a_unique_holder():
    assert short_name_match(toks("Finch"), NAMES["finch"])
    assert match("Finch", HOLDERS, NAMES) == Match(None, "unique_short", "ambiguous")


def test_competing_holder_names_are_ambiguous():
    answer = "Élodie Calder and Élodie Vale"
    assert match(answer, HOLDERS, NAMES) == Match(None, "token_subset", "ambiguous")
    assert Resolver(NAMES).resolve(answer, HOLDERS) == Resolution(None, "ambiguous")


def test_name_conflicts_separate_middle_and_given_names():
    names = NAMES["calder"]
    longer = toks("Élodie Mae Calder")
    different = toks("Daria Calder")
    assert extended_name(longer, names)
    assert name_conflicts(longer, names)["extended"] == ["mae"]
    assert foreign_names(longer, names) == []
    assert foreign_names(different, names) == ["daria"]
    assert name_tier(different, names) is None
    assert Resolver(NAMES).resolve("Daria Calder", HOLDERS) == Resolution(None, None)


def test_non_name_answer_has_no_holder():
    assert match("I do not know", HOLDERS, NAMES) == Match(None, None, "none")
    assert Resolver(NAMES).resolve("I do not know", HOLDERS) == Resolution(None, None)


def test_known_outside_name_blocks_token_coverage():
    answer = "Daria Élodie Calder"
    assert match(answer, NAMES, NAMES) == Match("outsider", "exact", "unique")
    assert Resolver(NAMES).resolve(answer, HOLDERS) == Resolution(None, None)
    history_names = {holder: NAMES[holder] for holder in HOLDERS}
    assert Resolver(history_names).resolve(answer, HOLDERS) == Resolution("calder", "in-history-fuzzy")

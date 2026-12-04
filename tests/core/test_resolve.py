import pytest

from src.core.answer.parse import toks
from src.core.answer.resolve import Resolution, Resolver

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
def test_ways_of_writing_one_holder(answer, tier):
    assert Resolver(NAMES).resolve(answer, HOLDERS) == Resolution("calder", tier)


@pytest.mark.parametrize(("answer", "expected"), [
    ("Finch", Resolution(None, "ambiguous")),                         # surname shared by two holders
    ("Élodie Calder and Élodie Vale", Resolution(None, "ambiguous")),
    ("Daria Calder", Resolution(None, None)),                         # same surname, other given name
    ("Daria Élodie Calder", Resolution(None, None)),                  # a known person outside the history
    ("I do not know", Resolution(None, None)),
])
def test_no_single_holder(answer, expected):
    assert Resolver(NAMES).resolve(answer, HOLDERS) == expected

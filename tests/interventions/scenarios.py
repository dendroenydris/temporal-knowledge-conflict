"""Synthetic prompts, their token positions and seeded inputs shared by the tests."""
import torch

from src.interventions import locate

SPECIAL = {0, 1, 2}
N_HEAD, N_BODY, N_TAIL = 3, 13, 4


def prompt(form="P1", seed=0):
    """Token ids, character offsets, placeholder spans and body span of a 20-token chat-like prompt: 3 special head
    tokens, 13 body tokens of 2 characters each, 4 template-tail tokens."""
    g = torch.Generator().manual_seed(seed)
    body = (torch.randint(10, 97, (N_BODY,), generator=g)).tolist()
    ids = [0, 1, 2] + body + [3, 4, 5, 6]
    offsets = [(0, 0)] * N_HEAD + [(2 * i, 2 * i + 2) for i in range(N_BODY)] + [(26 + i, 27 + i) for i in range(N_TAIL)]
    if form == "P1":
        spans = {"S": (4, 8), "Y": (16, 20), "R": (0, 2)}
    elif form == "P0":
        spans = {"Y": (2, 6), "S": (12, 16), "R": (20, 22)}
    else:
        spans = {"S": (4, 8), "R": (0, 2)}
    return ids, offsets, spans, (0, 26)


def year_variant(ids, Y, year_ids):
    out = list(ids)
    for p, t in zip(Y, year_ids):
        out[p] = t
    return out


CONTINUATIONS = [[7], [8, 9], [11, 12, 13]]
STOP = {3}
PAD = 3


def vectors(n, d=32, seed=1):
    return torch.randn(n, d, generator=torch.Generator().manual_seed(seed))


def positions(form="P1", read_span="body_plus_final", seed=0):
    ids, offsets, spans, body = prompt(form, seed)
    return locate(form, ids, offsets, spans, body, SPECIAL, read_span)

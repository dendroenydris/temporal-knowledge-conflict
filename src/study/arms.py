"""Intervention arms and their patch, edge and head builders."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import Callable

from src.methods import patching, steering
from src.methods.patching import patches, recorded


@dataclass(frozen=True)
class Arm:
    """A build callable with operator inputs for matched controls and columns for its rows."""

    name: str
    op: str | None = None
    role: str = "treatment"
    build: Callable | None = None
    params: dict = field(default_factory=dict)
    columns: dict = field(default_factory=dict)
    control_of: str | None = None
    control_kind: str | None = None
    seed: int | None = None
    prompt: list | None = None
    candidates: dict | None = None
    prefix_kv: tuple | None = None


NATIVE = Arm("native", role="native", build=lambda rec, m=None: ([], ()))


def _arm(name, op, build, params, columns) -> Arm:
    return Arm(name, op=op, build=build, params=params, columns={"op": op, **columns})


def interchange(name: str, bases: dict, sources: dict, positions, **columns) -> Arm:
    """Replace the frame coordinates by the source's at every frame layer."""
    def build(rec, measured=None):
        return patches({l: recorded(partial(patching.interchange, source=sources[l], B=B), rec, source=sources[l],
                                    width=int(B.shape[0]), layer=l) for l, B in bases.items()}, positions), ()
    return _arm(name, "interchange", build, {"bases": bases, "sources": sources, "positions": positions}, columns)


def add(name: str, vectors: dict, positions, *, bases: dict | None = None, part: str = "full", **columns) -> Arm:
    """Add a vector to the states; part "in" / "out": its projection into / out of the frame `bases`."""
    vs = {l: steering.project(v, bases[l], part) if part != "full" else v for l, v in vectors.items()}

    def build(rec, measured=None):
        return patches({l: recorded(partial(steering.add, vector=v), rec, layer=l) for l, v in vs.items()}, positions), ()
    return _arm(name, "add", build, {"vectors": vectors, "bases": bases, "part": part, "positions": positions}, columns)


def set_state(name: str, sources: dict, positions, **columns) -> Arm:
    def build(rec, measured=None):
        return patches({l: recorded(partial(patching.set_state, source=s), rec, layer=l) for l, s in sources.items()},
                       positions), ()
    return _arm(name, "set_state", build, {"sources": sources, "positions": positions}, columns)


def cut(name: str, edges: tuple, **columns) -> Arm:
    """Attention edge blocks (no write)."""
    return _arm(name, "cut", lambda rec, measured=None: ([], tuple(edges)), {"edges": tuple(edges)}, columns)


def heads(name: str, edits: dict, **columns) -> Arm:
    """Head edits (src.interventions.heads; "year": the year positions they refer to), no write."""
    return _arm(name, "heads", lambda rec, measured=None: ([], (), edits), {"edits": edits}, columns)


def compose(name: str, *arms: Arm, **columns) -> Arm:
    """The patches, edge blocks and head edits of several arms in one row; params of the last."""
    def build(rec, measured=None):
        ps, es, hs = [], [], {}
        for a in arms:
            got = a.build(rec if a is arms[-1] else [], measured if a is arms[-1] else None)
            if isinstance(got, str):
                return got
            ps += got[0]
            es += got[1]
            for k, v in (got[2] if len(got) > 2 else {}).items():
                hs[k] = v if k == "year" else [*hs.get(k, ()), *v]
        return (ps, tuple(es), hs) if hs else (ps, tuple(es))
    last = arms[-1]
    return replace(last, name=name, op="+".join(a.op for a in arms), build=build,
                   params={**last.params, "background": arms[:-1]},
                   columns={**{k: v for a in arms for k, v in a.columns.items()}, "op": "+".join(a.op for a in arms), **columns})

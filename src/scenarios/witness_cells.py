"""Cells of an in-context content witness unit: source holders in R/D and address holders on D's lines."""
from __future__ import annotations


SOURCES = ("recipient_t0", "recipient_t1", "donor_t0", "donor_t1")
CELLS = SOURCES + ("address_t0", "address_t1")  # address_t: the recipient's holder on the line where the donor lists t's interval
RECURRENT_SOURCES = ("t1", "t3")


def cells(u) -> dict:
    """Cell -> (name, badge, line); donor_t and address_t share a line, so only the sources are line cells."""
    i, j = u["idx"]
    dl = u["d_order"].index  # D's interval k is listed on line dl(k) + 1
    R, D = u["R"], u["D"]
    return {"recipient_t0": (*R[i][2:], i + 1), "recipient_t1": (*R[j][2:], j + 1), "donor_t0": (*D[i][2:], dl(i) + 1),
            "donor_t1": (*D[j][2:], dl(j) + 1), "address_t0": (*R[dl(i)][2:], dl(i) + 1), "address_t1": (*R[dl(j)][2:], dl(j) + 1)}


def recurrent_cells(u) -> dict:
    """Source -> (name, badge) of holder A at tenure 1 (first episode) and tenure 3 (third episode)."""
    rows = u["rows"]
    return {"t1": (rows[0][2], rows[0][3]), "t3": (rows[2][2], rows[2][3])}

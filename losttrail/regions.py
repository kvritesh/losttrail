"""Search segments: aggregate the cell-level belief into map squares a coordinator can read.

The 50 x 50 cell grid (100 m cells) is divided into 10 x 10 segments of 5 x 5 cells (500 m squares, 0.25 km²),
labelled like a map grid reference: columns A-J (west to east), rows 1-10 (north to south), e.g. "E6".

Segment probability = the exact sum of the Bayesian belief over its cells (no smoothing, no re-weighting), so the
segment values always add up to 100 %.

Priority classes are containment-based:
  high   - the smallest set of segments that together hold at least 50 % of the probability
  medium - the next segments, up to 80 % cumulative
  low    - the remaining segments
"""
import math

import numpy as np

SEG = 5                  # cells per segment side
HIGH_MASS, MEDIUM_MASS = 0.5, 0.8
CLASS_NAMES = {2: "High", 1: "Medium", 0: "Low"}
COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def n_segments(grid_size):
    return grid_size // SEG


def segment_probs(p):
    """Sum the cell belief into segments. Shape (n, n) for an (n*SEG, n*SEG) grid."""
    n = p.shape[0] // SEG
    return p[:n * SEG, :n * SEG].reshape(n, SEG, n, SEG).sum(axis=(1, 3))


def classify(seg_p):
    """Containment-based priority classes: 2 = high, 1 = medium, 0 = low."""
    flat = seg_p.ravel()
    order = np.argsort(-flat, kind="stable")
    cum = np.cumsum(flat[order])
    total = cum[-1] if cum.size else 1.0
    cls = np.zeros(flat.size, dtype=int)
    k_high = int(np.searchsorted(cum, HIGH_MASS * total - 1e-12)) + 1
    k_med = int(np.searchsorted(cum, MEDIUM_MASS * total - 1e-12)) + 1
    cls[order[:k_med]] = 1
    cls[order[:k_high]] = 2
    return cls.reshape(seg_p.shape)


def ref(row, col):
    """Grid reference for a segment index, e.g. (5, 4) -> 'E6'."""
    return f"{chr(ord('A') + col)}{row + 1}"


def parse_ref(text, n=10):
    text = text.strip().upper()
    if len(text) < 2 or not text[0].isalpha() or not text[1:].isdigit():
        raise ValueError(f"not a grid reference: {text!r}")
    col, row = ord(text[0]) - ord("A"), int(text[1:]) - 1
    if not (0 <= col < n and 0 <= row < n):
        raise ValueError(f"grid reference out of range: {text!r}")
    return row, col


def segment_of(cell):
    return cell[0] // SEG, cell[1] // SEG


def segment_center(seg):
    return seg[0] * SEG + SEG // 2, seg[1] * SEG + SEG // 2


def bearing_from(origin, cell, cell_km):
    """Distance (km) and compass direction from origin cell to cell."""
    dr, dc = cell[0] - origin[0], cell[1] - origin[1]
    dist = math.hypot(dr, dc) * cell_km
    if dist < 1e-9:
        return 0.0, "here"
    angle = (math.degrees(math.atan2(dc, -dr)) + 360) % 360  # 0 = north, clockwise
    return dist, COMPASS[int((angle + 22.5) // 45) % 8]


def priority_summary(p, cell_km):
    """Plain-language numbers for the high-priority area."""
    seg_p = segment_probs(p)
    cls = classify(seg_p)
    high = cls == 2
    return {"n_high": int(high.sum()), "mass_high": float(seg_p[high].sum()),
            "area_high_km2": float(high.sum() * (SEG * cell_km) ** 2)}


def biggest_changes(seg_before, seg_after, k=1):
    """Segments whose probability fell / rose the most (in absolute points)."""
    d = seg_after - seg_before
    flat = d.ravel()
    n = d.shape[1]
    down = [divmod(int(i), n) for i in np.argsort(flat)[:k]]
    up = [divmod(int(i), n) for i in np.argsort(-flat)[:k]]
    return down, up, d

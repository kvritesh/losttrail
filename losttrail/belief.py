"""Prior construction, Bayesian belief updates and the hidden-person generator."""
import math

import numpy as np
from scipy.ndimage import binary_dilation

from .config import Profile


def _dist_km(terrain):
    n = terrain.size
    rr, cc = np.mgrid[0:n, 0:n]
    return np.hypot(rr - terrain.lkp[0], cc - terrain.lkp[1]) * terrain.cfg.cell_m / 1000.0


def lognormal_pdf(r, median, sigma):
    mu = math.log(median)
    return np.exp(-(np.log(r) - mu) ** 2 / (2 * sigma ** 2)) / (r * sigma * math.sqrt(2 * math.pi))


def terrain_affinity(terrain, profile: Profile):
    a = np.ones((terrain.size, terrain.size))
    a[terrain.trail] *= profile.trail_affinity
    near_river = binary_dilation(terrain.river) & ~terrain.trail
    a[near_river] *= profile.river_affinity
    a[terrain.slope_deg > 25] *= profile.steep_affinity
    a[terrain.veg == 2] *= 0.8
    return a


def build_prior(terrain, profile: Profile, use_terrain: bool = True):
    """P0(c) = D(r_c) * A(c) * R(c) / Z, with D(r) = f(r) / (2 pi r).
    use_terrain=False drops A(c) (distance-only prior, used in the ablation study)."""
    r = np.maximum(_dist_km(terrain), 0.5 * terrain.cfg.cell_m / 1000.0)
    d = lognormal_pdf(r, profile.median_km, profile.sigma) / (2 * math.pi * r)
    a = terrain_affinity(terrain, profile) if use_terrain else 1.0
    p = d * a * terrain.reachable
    return p / p.sum()


class BeliefMap:
    """The agent's belief state: P(person in cell c | all searches so far)."""

    def __init__(self, prior, outside=0.0):
        """`outside` (opt-in, real-terrain missions): probability that the person is beyond the mapped area.
        The cells then hold 1 - outside; searching inside makes `outside` grow by Bayes' rule like any unsearched
        cell. outside = 0 reproduces the original model exactly."""
        self.p = np.array(prior, dtype=np.float64)
        self.p /= self.p.sum()
        self.outside = float(outside)
        if self.outside > 0:
            self.p *= 1.0 - self.outside
        self.log_not_found = 0.0  # log P(no detection so far), under the agent's model

    def update_not_found(self, cell, pd):
        """Bayes' rule after an unsuccessful search of `cell`:
        P'(s) = P(s)(1-pd) / (1 - P(s) pd),   P'(c) = P(c) / (1 - P(s) pd) for c != s.
        """
        denom = 1.0 - self.p[cell] * pd
        self.p[cell] *= (1.0 - pd)
        if self.outside > 0:
            self.outside /= denom
            total = self.p.sum() / denom + self.outside
            self.p /= denom * total          # division by denom, renormalised (with the outside share) against drift
            self.outside /= total
        else:
            self.p /= self.p.sum()  # equals division by denom; renormalising also fixes drift
        self.log_not_found += math.log(denom)

    @property
    def pos_cum(self):
        """Cumulative probability of success = 1 - prod(1 - P_k(s_k) pd_k)."""
        return 1.0 - math.exp(self.log_not_found)

    @property
    def entropy(self):
        q = self.p[self.p > 0]
        return float(-(q * np.log2(q)).sum())

    @property
    def max_p(self):
        return float(self.p.max())


def containment_map(p):
    """For each cell, the total probability of all cells at least as likely as it (rank-cumulative mass).
    The region {c : containment_map(p)[c] <= m} is the smallest area holding probability m."""
    flat = np.asarray(p, dtype=float).ravel()
    order = np.argsort(-flat, kind="stable")
    cum = np.empty_like(flat)
    cum[order] = np.cumsum(flat[order])
    return cum.reshape(np.shape(p))


def containment_area_km2(p, mass, cell_km):
    """Area of the smallest set of cells whose total probability reaches `mass`."""
    cs = np.cumsum(np.sort(np.asarray(p, dtype=float).ravel())[::-1])
    k = min(int(np.searchsorted(cs, mass - 1e-12)) + 1, cs.size)
    return k * cell_km ** 2


def true_profile(profile: Profile, mismatch=0.0) -> Profile:
    """The profile the hidden person really follows.

    mismatch = 0 -> the agent's model is correct.
    mismatch > 0 -> the person wanders further (median x (1 + mismatch)) and terrain
    preferences are weaker than the agent assumes (affinities pulled towards 1).
    """
    if mismatch == 0:
        return profile
    shrink = lambda a: a ** (1.0 - min(mismatch, 1.0))
    return Profile(profile.name, profile.median_km * (1.0 + mismatch), profile.sigma * (1.0 + mismatch / 2),
                   shrink(profile.trail_affinity), shrink(profile.river_affinity), shrink(profile.steep_affinity))


def sample_person(terrain, profile: Profile, rng, mismatch=0.0):
    """Hidden truth generator: draw one cell from the TRUE profile's distribution."""
    p = build_prior(terrain, true_profile(profile, mismatch)).ravel()
    idx = rng.choice(p.size, p=p)
    return (int(idx // terrain.size), int(idx % terrain.size))

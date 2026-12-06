"""Person- and condition-specific effects for real-terrain missions (opt-in; documented in docs/model_v3.md).

The original model (build_prior) is untouched. A MissionContext switches on three extensions of the prior and a set of
documented input effects:

  P_in(c) = (1 - s) * M(c) + s * S(c),        M(c) ~ D(r_c) * A(c) * g(tau_c) * reachable(c)

  D(r)   distance term of the profile (lognormal over straight-line distance / 2 pi r), as in build_prior
  A(c)   terrain preferences of the profile (trails, streams, steep ground), as in build_prior, plus
         built-up/road cells x 0.2 (someone who reaches a road or village is usually no longer missing)
  g(tau) walking-time limit: tau = least walking time from the last-seen point over this terrain at the person's
         speed; g = 1 / (1 + exp((tau - T_walk) / softness)), T_walk = hours the person could have spent walking
  S(c)   stayed-put kernel around the last-seen point (Gaussian, sigma 150 m), share s
  outside probability beyond the mapped area, from the distance distribution in 36 directions, limited by walking
         time; the cells hold 1 - outside.

Every number below is a model assumption for a decision-support prototype, not a measured value.
"""
import math
from dataclasses import dataclass, replace

import numpy as np

from .belief import _dist_km, lognormal_pdf, terrain_affinity
from .config import PROFILES, Profile
from .pathfinding import travel_times

AGE_GROUPS = {"child": ("child", "Child (under 13)"), "adult": ("hiker", "Teen or adult (13-64)"),
              "older": ("elderly", "Older adult (65+)")}
FITNESS_SPEED = {"low": 0.7, "average": 1.0, "high": 1.2}          # x walking speed
EXPERIENCE_TRAIL = {"novice": 0.8, "some": 1.0, "experienced": 1.3}  # x trail preference (affinity)
INJURED_SPEED = 0.4                                                  # x walking speed when injured
# weather: (x minutes per cell for everyone, x sweep width of searchers, + stayed-put share)
WEATHER = {"clear": (1.0, 1.0, 0.0), "rain": (1.15, 0.75, 0.10), "fog": (1.10, 0.5, 0.10), "snow": (1.4, 0.7, 0.15)}
BRIGHT_CLOTHING_SWEEP = 1.25       # bright clothing: searchers spot the person from further away
WALK_FRACTION = {"day": 0.5, "night_torch": 0.15, "night": 0.05}   # share of elapsed time spent walking
STAY_BASE = {"child": 0.15, "hiker": 0.10, "elderly": 0.20}
STAY_INJURED, STAY_SHELTER_BAD_WEATHER, STAY_MAX = 0.35, 0.05, 0.8
STAY_SIGMA_M = 150.0
BUILT_ROAD_AFFINITY = 0.2
MIN_SOFTNESS_H = 5 / 60


@dataclass(frozen=True)
class MissionContext:
    hours_since_seen: float = 4.0
    dark_hours: float = 0.0          # part of hours_since_seen after sunset / before sunrise
    age_group: str = "adult"
    fitness: str = "average"
    experience: str = "some"
    injured: bool = False
    shelter: bool = False            # warm layers or shelter carried
    torch: bool = False              # head torch / light
    bright_clothing: bool = False
    weather: str = "clear"
    use_time_limit: bool = True
    use_stay_put: bool = True
    use_outside: bool = True


def profile_for(ctx: MissionContext) -> Profile:
    base = PROFILES[AGE_GROUPS[ctx.age_group][0]]
    return replace(base, trail_affinity=base.trail_affinity * EXPERIENCE_TRAIL[ctx.experience])


def person_speed(ctx: MissionContext) -> float:
    return FITNESS_SPEED[ctx.fitness] * (INJURED_SPEED if ctx.injured else 1.0)


def walking_hours(ctx: MissionContext) -> float:
    dark = min(max(ctx.dark_hours, 0.0), ctx.hours_since_seen)
    night = WALK_FRACTION["night_torch"] if ctx.torch else WALK_FRACTION["night"]
    return (ctx.hours_since_seen - dark) * WALK_FRACTION["day"] + dark * night


def stay_share(ctx: MissionContext) -> float:
    s = STAY_BASE[AGE_GROUPS[ctx.age_group][0]]
    bad = ctx.weather != "clear"
    s += STAY_INJURED * ctx.injured + WEATHER[ctx.weather][2] + STAY_SHELTER_BAD_WEATHER * (ctx.shelter and bad)
    return min(s, STAY_MAX)


def condition_factors(ctx: MissionContext):
    """(time_factor, sweep_factor) to set on the Terrain for this mission."""
    tf, sf, _ = WEATHER[ctx.weather]
    return tf, sf * (BRIGHT_CLOTHING_SWEEP if ctx.bright_clothing else 1.0)


def _lognormal_cdf(r, median, sigma):
    return 0.5 * (1.0 + math.erf((math.log(max(r, 1e-6)) - math.log(median)) / (sigma * math.sqrt(2))))


def context_prior(terrain, ctx: MissionContext, profile: Profile = None):
    """The opt-in prior. Returns (p_in normalised to 1 over the cells, outside probability, components for explanations)."""
    prof = profile or profile_for(ctx)
    cell_km = terrain.cfg.cell_m / 1000.0
    r = np.maximum(_dist_km(terrain), 0.5 * cell_km)
    D = lognormal_pdf(r, prof.median_km, prof.sigma) / (2 * math.pi * r)
    A = terrain_affinity(terrain, prof)
    built = getattr(terrain, "built_or_road", None)
    if built is not None:
        A = np.where(built, A * BUILT_ROAD_AFFINITY, A)
    tau_h = travel_times(terrain, terrain.lkp) / 60.0 / person_speed(ctx)      # hours at the person's speed
    T = walking_hours(ctx)
    if ctx.use_time_limit:
        soft = max(0.15 * T, MIN_SOFTNESS_H)
        with np.errstate(over="ignore", invalid="ignore"):
            g = 1.0 / (1.0 + np.exp(np.clip((tau_h - T) / soft, -50, 50)))
        g = np.where(np.isfinite(tau_h), g, 0.0)
    else:
        g = np.where(np.isfinite(tau_h), 1.0, 0.0)
    M = D * A * g * terrain.reachable
    if M.sum() <= 0:          # nothing reachable in time (e.g. minutes after last seen): all mass near the LKP
        M = np.zeros_like(D)
        M[terrain.lkp] = 1.0
    M = M / M.sum()
    s = stay_share(ctx) if ctx.use_stay_put else 0.0
    d_m = r * 1000.0
    S = np.exp(-(d_m ** 2) / (2 * STAY_SIGMA_M ** 2)) * terrain.reachable
    S = S / S.sum()
    p = (1 - s) * M + s * S

    outside = 0.0
    if ctx.use_outside:
        n, (lr, lc) = terrain.size, terrain.lkp
        edge = [(0, c) for c in range(n)] + [(n - 1, c) for c in range(n)] + \
               [(rr, 0) for rr in range(1, n - 1)] + [(rr, n - 1) for rr in range(1, n - 1)]
        ang = np.array([math.atan2(lr - er, ec - lc) for er, ec in edge])
        g_edge = np.array([g[e] if np.isfinite(tau_h[e]) else 0.0 for e in edge])
        vals = []
        for th in np.radians(np.arange(0, 360, 10)):
            dx, dy = math.cos(th), math.sin(th)          # x = east (+col), y = north (-row)
            ts = [t for t in ((n - 0.5 - lc) / dx if dx > 1e-9 else math.inf, (-0.5 - lc) / dx if dx < -1e-9 else math.inf,
                              (lr + 0.5) / dy if dy > 1e-9 else math.inf, (lr - n + 0.5) / dy if dy < -1e-9 else math.inf)
                  if t > 0]
            d_km = min(ts) * cell_km
            near = np.abs(np.angle(np.exp(1j * (ang - th)))) <= math.radians(10)
            if d_km < cell_km or not near.any():      # the ray leaves the map at once: use the walking limit at the LKP
                reach_edge = float(g[lr, lc])
            else:
                reach_edge = float(g_edge[near].max())
            vals.append((1.0 - _lognormal_cdf(d_km, prof.median_km, prof.sigma)) * reach_edge)
        X = float(np.mean(vals))                  # share of the MOVING mass that is beyond the edge
        outside = (1 - s) * X
        # keep the stayed-put share s exactly: the cells hold (1 - s)(1 - X) moving mass and s stayed-put mass
        if outside > 0:
            p = ((1 - s) * (1 - X) * M + s * S) / (1 - outside)

    comps = {"D": D, "A": A, "g": g, "tau_h": tau_h, "S": S, "stay_share": s, "walk_hours": T,
             "speed": person_speed(ctx), "profile": prof, "outside": outside}
    return p / p.sum(), outside, comps


def effects_summary(ctx: MissionContext):
    """Plain-language list of the documented effects that are active for this mission (shown in the app)."""
    prof = profile_for(ctx)
    tf, sf = condition_factors(ctx)
    out = [f"Age group -> {AGE_GROUPS[ctx.age_group][1]}: typical distance {prof.median_km:g} km from the last-seen "
           f"point (behaviour profile '{prof.name}').",
           f"Walking speed x{person_speed(ctx):.2f} (fitness {ctx.fitness}" + (", injured" if ctx.injured else "") + ").",
           f"Could have walked for about {walking_hours(ctx):.1f} h of the {ctx.hours_since_seen:.1f} h since last seen "
           f"({ctx.dark_hours:.1f} h in darkness" + (", with a torch" if ctx.torch else ", no torch") + ").",
           f"Chance of having stayed near the last-seen point: {stay_share(ctx):.0%}."]
    if ctx.experience != "some":
        out.append(f"Trail preference x{EXPERIENCE_TRAIL[ctx.experience]:g} ({ctx.experience}).")
    if ctx.weather != "clear":
        out.append(f"{ctx.weather.title()}: walking x{tf:g} slower; searchers' sweep width x{WEATHER[ctx.weather][1]:g}.")
    if ctx.bright_clothing:
        out.append(f"Bright clothing: sweep width x{BRIGHT_CLOTHING_SWEEP:g}.")
    return out

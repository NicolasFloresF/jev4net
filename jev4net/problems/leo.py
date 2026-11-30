"""O8 — LEO user-satellite association over time (handover-aware).

Ground terminals in a small region are associated with one visible satellite (elevation >= 25°)
per epoch; each satellite serves at most ``sat_capacity`` terminals per epoch. Cost per terminal:
one per handover, plus ``quality_weight`` x (90° - elevation)/65° per epoch (low elevation = worse
link). Decisions are made epoch by epoch, terminal by terminal.

Constellation: a Walker-delta shell (default 72 planes x 22 satellites, 550 km, 53°, Starlink
shell 1 geometry) propagated as circular orbits with Earth rotation. ``tle_file`` switches to real
TLEs (e.g. CelesTrak's Starlink group) propagated with SGP4.

Exact reference: offline MILP over the horizon. Classical baselines: max elevation, sticky max
elevation (stay while visible), and sticky max-remaining-visibility (greedy; uses the ephemeris).
"""

from __future__ import annotations

import math
import random

import numpy as np

from .. import milp
from ..client import choice
from ..core import Option, Problem

RE, MU, WE = 6371.0, 398600.4418, 7.2921159e-5


def walker_ecef(t: np.ndarray, planes: int, per_plane: int, phasing: int, alt_km: float, inc_deg: float):
    """ECEF positions (km), shape (len(t), planes*per_plane, 3)."""
    a = RE + alt_km
    n = math.sqrt(MU / a ** 3)
    inc = math.radians(inc_deg)
    p = np.repeat(np.arange(planes), per_plane)
    s = np.tile(np.arange(per_plane), planes)
    raan = 2 * np.pi * p / planes
    m0 = 2 * np.pi * s / per_plane + 2 * np.pi * phasing * p / (planes * per_plane)
    u = m0[None, :] + n * t[:, None]
    x = a * (np.cos(raan) * np.cos(u) - np.sin(raan) * np.sin(u) * math.cos(inc))
    y = a * (np.sin(raan) * np.cos(u) + np.cos(raan) * np.sin(u) * math.cos(inc))
    z = a * (np.sin(u) * math.sin(inc))
    th = WE * t[:, None]
    xe = x * np.cos(th) + y * np.sin(th)
    ye = -x * np.sin(th) + y * np.cos(th)
    names = [f"S{pp:02d}-{ss:02d}" for pp, ss in zip(p, s)]
    return np.stack([xe, ye, z], axis=-1), names


def tle_ecef(path: str, t: np.ndarray, start_jd: float | None = None):  # pragma: no cover - needs a TLE file
    from sgp4.api import Satrec, SatrecArray, jday

    lines = [l.rstrip() for l in open(path) if l.strip()]
    sats, names = [], []
    for k in range(0, len(lines) - 2, 3):
        names.append(lines[k].strip()[:16])
        sats.append(Satrec.twoline2rv(lines[k + 1], lines[k + 2]))
    arr = SatrecArray(sats)
    jd0 = start_jd if start_jd is not None else sats[0].jdsatepoch + sats[0].jdsatepochF
    jd = jd0 + t / 86400.0
    _, r, _ = arr.sgp4(np.floor(jd), jd - np.floor(jd))  # TEME km, shape (sats, times, 3)
    r = np.transpose(r, (1, 0, 2))
    tut = (jd - 2451545.0) / 36525.0
    gmst = np.radians((280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * tut ** 2) % 360)
    xe = r[..., 0] * np.cos(gmst)[:, None] + r[..., 1] * np.sin(gmst)[:, None]
    ye = -r[..., 0] * np.sin(gmst)[:, None] + r[..., 1] * np.cos(gmst)[:, None]
    return np.stack([xe, ye, r[..., 2]], axis=-1), names


def elevations(sat_ecef: np.ndarray, lat: float, lon: float) -> np.ndarray:
    la, lo = math.radians(lat), math.radians(lon)
    up = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    d = sat_ecef - RE * up
    return np.degrees(np.arcsin((d @ up) / np.linalg.norm(d, axis=-1)))


class LEOAssociation(Problem):
    code = "O8"
    name = "leo_association"
    title = "LEO user-satellite association"
    sense = "min"
    objective_name = "handovers + link-quality cost"
    selection_instructions = ("Which candidate association plan has the lowest cost (handovers plus low-elevation "
                              "penalty) without putting more terminals on a satellite than it can serve?")

    def instances(self, n, seed):
        a = self.args
        U, T, dt = a.get("n_users", 6), a.get("n_epochs", 20), a.get("epoch_s", 15)
        min_el, cap = a.get("min_elevation", 25), a.get("sat_capacity", 2)
        P, S, F = a.get("planes", 72), a.get("per_plane", 22), a.get("phasing", 39)
        alt, inc = a.get("altitude_km", 550), a.get("inclination_deg", 53)
        clat, clon = a.get("center", [45.0, 7.0])
        spread = a.get("spread_deg", 1.5)
        out = []
        for i in range(n):
            rng = random.Random(seed * 2654435761 + i)
            t0 = rng.uniform(0, 5700)  # random point in one orbital period
            t = t0 + dt * np.arange(T)
            if a.get("tle_file"):
                pos, names = tle_ecef(a["tle_file"], t)
            else:
                pos, names = walker_ecef(t, P, S, F, alt, inc)
            users = [(round(clat + rng.uniform(-spread, spread), 3), round(clon + rng.uniform(-spread, spread), 3))
                     for _ in range(U)]
            vis = []  # vis[t][u] = {sat: elevation}
            for tt in range(T):
                row = []
                for (la, lo) in users:
                    el = elevations(pos[tt], la, lo)
                    idx = np.nonzero(el >= min_el)[0]
                    row.append({names[k]: round(float(el[k]), 1) for k in idx})
                vis.append(row)
            if any(not vis[tt][u] for tt in range(T) for u in range(U)):
                continue
            out.append({"id": f"O8-{U}u{T}e-s{seed}-{i:03d}", "users": users, "vis": vis, "T": T, "U": U,
                        "epoch_s": dt, "cap": cap, "qw": a.get("quality_weight", 0.05), "min_el": min_el})
        return out

    # ------------------------------------------------------------------ helpers
    def q(self, inst, el):
        return inst["qw"] * (90.0 - el) / (90.0 - inst["min_el"])

    @staticmethod
    def remaining(inst, t, u, sat):
        k = 0
        while t + k < inst["T"] and sat in inst["vis"][t + k][u]:
            k += 1
        return k

    def build_milp(self, inst):
        """Time-expanded flow per terminal (arc (t,s)->(t+1,s') costs 1 when s' != s), coupled by the
        per-epoch satellite capacity. The flow LP is much tighter than the textbook h >= x - x' form."""
        s = milp.new_solver(self.args.get("exact_backend", "SCIP"))
        T, U = inst["T"], inst["U"]
        x = {(t, u, sat): s.BoolVar("") for t in range(T) for u in range(U) for sat in inst["vis"][t][u]}
        cost = []
        for u in range(U):
            s.Add(sum(x[(0, u, sat)] for sat in inst["vis"][0][u]) == 1)
            for t in range(T):
                cost += [self.q(inst, el) * x[(t, u, sat)] for sat, el in inst["vis"][t][u].items()]
            for t in range(T - 1):
                A, B = inst["vis"][t][u], inst["vis"][t + 1][u]
                y = {(a, b): s.NumVar(0, 1, "") for a in A for b in B}
                for a in A:
                    s.Add(sum(y[(a, b)] for b in B) == x[(t, u, a)])
                for b in B:
                    s.Add(sum(y[(a, b)] for a in A) == x[(t + 1, u, b)])
                cost += [y[(a, b)] for a in A for b in B if a != b]
        for t in range(T):
            sats = {sat for u in range(U) for sat in inst["vis"][t][u]}
            for sat in sats:
                s.Add(sum(x[(t, u, sat)] for u in range(U) if (t, u, sat) in x) <= inst["cap"])
        s.Minimize(sum(cost))

        def decode():
            return [[next(sat for sat in inst["vis"][t][u] if x[(t, u, sat)].solution_value() > 0.5)
                     for u in range(U)] for t in range(T)]

        return s, decode

    def _run(self, inst, pick):
        st = self.start(inst)
        while not self.done(inst, st):
            opts = self.options(inst, st)
            if not opts:
                return None
            st = self.apply(inst, st, pick(st, opts))
        return self.objective(inst, st)

    def extra_baselines(self, inst):
        def maxel(st, opts):
            t, u = self._tu(inst, st)
            return max(opts, key=lambda o: inst["vis"][t][u][o.label]).label

        def sticky(st, opts):
            prev = self._prev(inst, st)
            if prev in {o.label for o in opts}:
                return prev
            return maxel(st, opts)

        return {"max_elevation": self._run(inst, maxel), "sticky_max_elevation": self._run(inst, sticky)}

    # ------------------------------------------------------------------ constructive
    def start(self, inst):
        return {"decisions": [], "load": {}}

    def done(self, inst, st):
        return len(st["decisions"]) == inst["T"] * inst["U"]

    def _tu(self, inst, st):
        k = len(st["decisions"])
        return k // inst["U"], k % inst["U"]

    def _prev(self, inst, st):
        t, u = self._tu(inst, st)
        return st["decisions"][(t - 1) * inst["U"] + u] if t > 0 else None

    def options(self, inst, st):
        t, u = self._tu(inst, st)
        prev = self._prev(inst, st)
        out = []
        for sat, el in sorted(inst["vis"][t][u].items(), key=lambda kv: -kv[1]):
            if st["load"].get(f"{t}|{sat}", 0) >= inst["cap"]:
                continue
            rem = self.remaining(inst, t, u, sat)
            cur = " (current satellite)" if sat == prev else ""
            out.append(Option(sat, f"{sat} at {el:.0f}° elevation{cur}",
                              f"stays visible for {rem * inst['epoch_s']} more s"
                              + ("" if rem < inst["T"] - t else " (beyond the planning horizon)")
                              + ("; no handover" if (sat == prev or prev is None) else "; handover")))
        return out

    def apply(self, inst, st, label):
        t, _ = self._tu(inst, st)
        load = dict(st["load"])
        key = f"{t}|{label}"
        load[key] = load.get(key, 0) + 1
        return {"decisions": st["decisions"] + [label], "load": load}

    def _cost(self, inst, decisions):
        U = inst["U"]
        c = 0.0
        for k, sat in enumerate(decisions):
            t, u = k // U, k % U
            c += self.q(inst, inst["vis"][t][u][sat])
            if t > 0 and decisions[k - U] != sat:
                c += 1
        return round(c, 6)

    def objective(self, inst, st):
        if any(v > inst["cap"] for v in st["load"].values()):
            return None
        return self._cost(inst, st["decisions"]) if self.done(inst, st) else None

    def partial(self, inst, st):
        return self._cost(inst, st["decisions"])

    def greedy_score(self, inst, st, opt):
        """Sticky max-remaining-visibility: keep the current satellite, else the one visible longest."""
        t, u = self._tu(inst, st)
        prev = self._prev(inst, st)
        rem = self.remaining(inst, t, u, opt.label)
        return (0 if opt.label == prev else 1) - rem / (inst["T"] + 1) + 1e-4 * self.q(inst, inst["vis"][t][u][opt.label])

    def oracle(self, inst, st, ref):
        sol = (ref.get("exact") or {}).get("solution")
        if not sol:
            return None
        t, u = self._tu(inst, st)
        return sol[t][u]

    def encode(self, inst, st, opts, encoding):
        t, u = self._tu(inst, st)
        U = inst["U"]
        here = st["decisions"][t * U:]
        state = {
            "goal": f"Associate each ground terminal with one visible LEO satellite every {inst['epoch_s']} s for "
                    f"{inst['T']} epochs. Each handover (changing satellite) costs 1; a link at low elevation costs "
                    f"up to {inst['qw']} per epoch. A satellite serves at most {inst['cap']} terminals per epoch.",
            "epoch": f"{t + 1} of {inst['T']}",
            "terminal": {"id": f"T{u + 1}", "lat_lon": list(inst["users"][u]), "current_satellite": self._prev(inst, st)},
            "visible_satellites_elevation_deg": inst["vis"][t][u],
            "already_assigned_this_epoch": {f"T{k + 1}": s for k, s in enumerate(here)},
        }
        crit = {o.label: o.text + (f"; {o.assisted}" if encoding == "assisted" else "") for o in opts}
        return state, choice(f"Which satellite should terminal T{u + 1} use in epoch {t + 1}?", crit)

    def selection_context(self, inst, encoding, cands=None):
        return {"goal": "Each candidate gives every terminal a satellite in every epoch. Pick the plan with the lowest "
                        f"cost: 1 per handover plus up to {inst['qw']} per epoch for a low-elevation link, and no satellite "
                        f"serving more than {inst['cap']} terminals in an epoch.",
                # elevations only for satellites some candidate uses (keeps the request under ~32 KB)
                "elevation_deg_of_used_satellites": {
                    f"e{t + 1}": {f"T{u + 1}": {sat: el for sat, el in inst["vis"][t][u].items()
                                                if any(c["decisions"][t * inst["U"] + u] == sat for c in (cands or []))}
                                  for u in range(inst["U"])} for t in range(inst["T"])}}

    def describe(self, inst, st, encoding):
        U = inst["U"]
        plan = {f"T{u + 1}": [st["decisions"][t * U + u] for t in range(inst["T"])] for u in range(U)}
        if encoding == "assisted":
            ho = {f"T{u + 1}": sum(1 for t in range(1, inst["T"]) if plan[f"T{u + 1}"][t] != plan[f"T{u + 1}"][t - 1])
                  for u in range(U)}
            return {"plan": plan, "handovers_per_terminal": ho}
        return {"plan": plan}

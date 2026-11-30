"""Topologies and traffic matrices.

Real data: REPETITA (Gay, Schaus, Vissicchio, 2017) — Topology Zoo graphs with link capacities,
IGP weights and five gravity-model traffic matrices per topology, scaled so the optimal
multi-commodity flow loads the busiest link at 90%. Files live in ``data/repetita``
(``scripts/fetch_data.sh repetita`` downloads them from GitHub).

Fallback: Waxman random graphs with gravity-model demands, for scaling sweeps beyond the dataset.

Units used everywhere in the benchmark: capacities and volumes in Gbit/s, delays in ms.
REPETITA's ``bw`` fields are in kbit/s; propagation delay is taken from node coordinates
(great-circle distance at 200 km/ms) because the dataset's ``delay`` column has no stated unit.
"""

from __future__ import annotations

import glob
import math
import os
import random
import re
from dataclasses import dataclass, field

import networkx as nx

DATA_DIR = os.environ.get("OPTBENCH_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
REPETITA_DIR = os.path.join(DATA_DIR, "repetita")


@dataclass
class Topology:
    name: str
    nodes: list[str]
    pos: dict[str, tuple[float, float]]              # lon, lat (or x, y for synthetic)
    links: list[tuple[str, str, float, float, float]]  # undirected: (a, b, cap_gbps, delay_ms, igp_weight)
    demands: dict[tuple[str, str], float] = field(default_factory=dict)  # Gbit/s

    def graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(self.nodes)
        for a, b, cap, dl, w in self.links:
            g.add_edge(a, b, cap=cap, delay=dl, weight=w)
        return g

    def arcs(self) -> list[tuple[str, str]]:
        out = []
        for a, b, *_ in self.links:
            out += [(a, b), (b, a)]
        return out


def haversine_km(p, q) -> float:
    lon1, lat1, lon2, lat2 = map(math.radians, (p[0], p[1], q[0], q[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))


def _clean(label: str, used: set[str]) -> str:
    name = re.sub(r"^\d+_", "", label)
    name = re.sub(r"[^A-Za-z0-9]+", "", name)[:14] or "N"
    base, i = name, 2
    while name in used:
        name = f"{base}{i}"
        i += 1
    used.add(name)
    return name


def repetita_names(max_nodes: int | None = None, min_nodes: int = 0) -> list[str]:
    out = []
    for f in sorted(glob.glob(os.path.join(REPETITA_DIR, "*.graph"))):
        with open(f) as fh:
            n = int(fh.readline().split()[1])
        if min_nodes <= n and (max_nodes is None or n <= max_nodes):
            out.append(os.path.basename(f)[:-6])
    return out


def load_repetita(name: str, tm: int = 0) -> Topology:
    path = os.path.join(REPETITA_DIR, f"{name}.graph")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing - run scripts/fetch_data.sh repetita")
    lines = [l.strip() for l in open(path) if l.strip()]
    n = int(lines[0].split()[1])
    used: set[str] = set()
    idx: dict[str, str] = {}
    pos: dict[str, tuple[float, float]] = {}
    for row in lines[2:2 + n]:
        lab, x, y = row.split()[:3]
        nm = _clean(lab, used)
        idx[str(len(idx))] = nm
        pos[nm] = (float(x), float(y))
    e0 = 2 + n
    m = int(lines[e0].split()[1])
    caps: dict[tuple[str, str], list[float]] = {}
    wts: dict[tuple[str, str], float] = {}
    for row in lines[e0 + 2:e0 + 2 + m]:
        _, s, d, w, bw, _dl = row.split()[:6]
        a, b = idx[s], idx[d]
        key = tuple(sorted((a, b)))
        caps.setdefault(key, []).append(float(bw) / 1e6)  # kbit/s -> Gbit/s
        wts[key] = min(wts.get(key, math.inf), float(w))
    have_geo = any(abs(p[0]) > 1e-6 or abs(p[1]) > 1e-6 for p in pos.values())
    links = []
    for (a, b), cs in sorted(caps.items()):
        if have_geo:
            dl = max(0.05, haversine_km(pos[a], pos[b]) / 200.0)
        else:
            dl = 1.0
        links.append((a, b, round(min(cs), 3), round(dl, 3), wts[(a, b)]))
    topo = Topology(name, list(idx.values()), pos, links)
    dpath = os.path.join(REPETITA_DIR, f"{name}.{tm:04d}.demands")
    if os.path.exists(dpath):
        dl_ = [l.strip() for l in open(dpath) if l.strip()]
        k = int(dl_[0].split()[1])
        for row in dl_[2:2 + k]:
            _, s, d, bw = row.split()[:4]
            if s != d:
                key = (idx[s], idx[d])
                topo.demands[key] = topo.demands.get(key, 0.0) + float(bw) / 1e6
    # keep the largest connected component (a few Zoo graphs have stray nodes)
    g = topo.graph()
    if not nx.is_connected(g):
        comp = max(nx.connected_components(g), key=len)
        topo.nodes = [x for x in topo.nodes if x in comp]
        topo.links = [l for l in topo.links if l[0] in comp and l[1] in comp]
        topo.demands = {k_: v for k_, v in topo.demands.items() if k_[0] in comp and k_[1] in comp}
    return topo


def waxman(n: int, seed: int, alpha: float = 0.6, beta: float = 0.25, cap_choices=(10.0, 40.0, 100.0)) -> Topology:
    rng = random.Random(seed)
    for attempt in range(200):
        g = nx.waxman_graph(n, beta=beta, alpha=alpha, seed=seed * 1000 + attempt)
        if nx.is_connected(g) and min(dict(g.degree()).values()) >= 2:
            break
    else:  # pragma: no cover
        g = nx.connected_watts_strogatz_graph(n, 4, 0.2, seed=seed)
        for v in g.nodes:
            g.nodes[v]["pos"] = (rng.random(), rng.random())
    names = [f"R{i}" for i in g.nodes]
    pos = {f"R{i}": (g.nodes[i]["pos"][0] * 30, g.nodes[i]["pos"][1] * 20) for i in g.nodes}  # ~ degrees
    links = []
    for a, b in g.edges:
        A, B = f"R{a}", f"R{b}"
        links.append((A, B, rng.choice(cap_choices), round(max(0.05, haversine_km(pos[A], pos[B]) / 200), 3), 1.0))
    t = Topology(f"waxman{n}-{seed}", names, pos, links)
    t.demands = gravity(names, rng, total=sum(l[2] for l in links) * 0.15)
    return t


def gravity(nodes: list[str], rng: random.Random, total: float) -> dict[tuple[str, str], float]:
    w = {v: rng.expovariate(1.0) for v in nodes}
    z = sum(w[a] * w[b] for a in nodes for b in nodes if a != b)
    return {(a, b): total * w[a] * w[b] / z for a in nodes for b in nodes if a != b}


def k_paths(g: nx.Graph, s: str, t: str, k: int, weight: str = "weight") -> list[list[str]]:
    out = []
    for p in nx.shortest_simple_paths(g, s, t, weight=weight):
        out.append(p)
        if len(out) >= k:
            break
    return out


def path_delay(g: nx.Graph, p: list[str]) -> float:
    return sum(g[a][b]["delay"] for a, b in zip(p, p[1:]))


def gbps(x: float) -> str:
    if x >= 100:
        return f"{x:.0f}G"
    if x >= 1:
        return f"{x:.2f}G"
    return f"{x * 1000:.0f}M"

"""Decision-model clients.

Real models go through OpenRouter's Decisions endpoint (``POST /api/alpha/decisions``): the request
carries a ``state`` and named ``questions``; each question has ``type`` (``noul`` | ``choice`` |
``score``), ``instructions`` and ``criteria`` (a ``{"true","false"}`` map for noul, an ordered
``{label: description}`` map for choice, a list of levels for score). Answers come back typed, with
probabilities, and ``usage.cost`` in USD.

``mock/*`` models run the whole pipeline offline:

* ``mock/oracle``     answers with the reference (optimal-consistent) option
* ``mock/greedy``     answers with the classical greedy option (argmax decoding must equal greedy)
* ``mock/random``     uniform over the options
* ``mock/noisy-<p>``  the oracle with probability 1-p, otherwise random
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"

# Models known to answer yes/no (noul) questions only; `optbench check` refines this per run.
NOUL_ONLY_PREFIXES = ("respan/",)


@dataclass
class Decision:
    answers: dict[str, Any]
    latency_s: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost: float | None = None
    provider: str | None = None
    model_served: str | None = None
    cached: bool = False
    error: str | None = None


# --------------------------------------------------------------------------- question builders

def noul(instructions: str, true: str | None = None, false: str | None = None) -> dict[str, Any]:
    q: dict[str, Any] = {"type": "noul", "instructions": instructions}
    if true is not None and false is not None:
        q["criteria"] = {"true": true, "false": false}
    return q


def choice(instructions: str, options: dict[str, str]) -> dict[str, Any]:
    if not options:
        raise ValueError("choice question needs options")
    if len(options) > 255:
        raise ValueError("choice question takes up to 255 options")
    return {"type": "choice", "instructions": instructions, "criteria": dict(options)}


def score(instructions: str, levels: list[str]) -> dict[str, Any]:
    if not 1 <= len(levels) <= 10:
        raise ValueError("score question takes 1-10 levels")
    return {"type": "score", "instructions": instructions, "criteria": list(levels)}


def distribution(answer: dict[str, Any], question: dict[str, Any]) -> dict[str, float]:
    """Normalised probabilities over the question's labels, whatever the answer type."""
    t = question["type"]
    if t == "noul":
        p = float(answer.get("noul", 0.5))
        return {"true": p, "false": 1.0 - p}
    labels = list(question["criteria"].keys()) if t == "choice" else [str(i) for i in range(len(question["criteria"]))]
    probs = answer.get("probabilities") or {}
    out = {lab: float(probs.get(lab, 0.0) or 0.0) for lab in labels}
    z = sum(out.values())
    if z <= 0:
        top = str(answer.get("choice", labels[0])) if t == "choice" else str(round(float(answer.get("score", 0))))
        return {lab: (1.0 if lab == top else 0.0) for lab in labels}
    return {k: v / z for k, v in out.items()}


# --------------------------------------------------------------------------- cache

class Cache:
    """Request -> response cache, so reruns, beams revisiting a state and resumed sweeps are free."""

    def __init__(self, path: str | None):
        self.path = path
        self.db = None
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            self.db = sqlite3.connect(path, check_same_thread=False)
            self.db.execute("CREATE TABLE IF NOT EXISTS r (k TEXT PRIMARY KEY, v TEXT)")
            self.db.commit()

    @staticmethod
    def key(model: str, state: Any, questions: dict[str, Any]) -> str:
        blob = json.dumps([model, state, questions], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, k: str) -> dict | None:
        if not self.db:
            return None
        row = self.db.execute("SELECT v FROM r WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, k: str, v: dict) -> None:
        if self.db:
            self.db.execute("INSERT OR REPLACE INTO r VALUES (?,?)", (k, json.dumps(v)))
            self.db.commit()


# --------------------------------------------------------------------------- clients

class DecisionsClient:
    def __init__(self, model: str, api_key: str | None = None, cache: Cache | None = None,
                 provider: dict | None = None, url: str = DECISIONS_URL, max_retries: int = 4):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        self.cache = cache
        self.provider = provider
        self.url = url
        self.max_retries = max_retries
        self._http = None

    def body(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        b: dict[str, Any] = {"model": self.model, "state": state, "questions": questions}
        if self.provider:
            b["provider"] = self.provider
        return b

    async def decide(self, state: Any, questions: dict[str, Any], hint: dict | None = None,
                     timeout_s: float = 120.0) -> Decision:
        k = Cache.key(self.model, state, questions)
        if self.cache and (hit := self.cache.get(k)):
            return Decision(**{**hit, "cached": True})
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        import httpx

        if self._http is None:
            self._http = httpx.AsyncClient(timeout=timeout_s)
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                   "X-Title": "optbench"}
        delay = 2.0
        last = ""
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                r = await self._http.post(self.url, headers=headers, json=self.body(state, questions))
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:  # never reached the server: safe to retry
                last = f"connect: {e}"
                await asyncio.sleep(delay)
                delay *= 2
                continue
            lat = time.perf_counter() - t0
            if r.status_code in (429, 502, 503, 529) and attempt < self.max_retries:
                last = f"HTTP {r.status_code}"
                await asyncio.sleep(delay + random.random())
                delay *= 2
                continue
            if r.status_code != 200:
                try:
                    msg = r.json().get("error", {}).get("message", r.text[:300])
                except Exception:
                    msg = r.text[:300]
                return Decision({}, lat, error=f"HTTP {r.status_code}: {msg}")
            data = r.json()
            usage = data.get("usage") or {}
            d = Decision(
                answers=data.get("answers") or {},
                latency_s=lat,
                input_tokens=usage.get("input_tokens"),
                output_tokens=usage.get("output_tokens"),
                cost=usage.get("cost"),
                provider=data.get("provider"),
                model_served=data.get("model"),
            )
            if self.cache and d.answers:
                self.cache.put(k, {kk: vv for kk, vv in d.__dict__.items() if kk != "cached"})
            return d
        return Decision({}, 0.0, error=f"gave up after retries ({last})")

    async def close(self):
        if self._http is not None:
            await self._http.aclose()


class MockClient:
    """Offline model. ``hint`` carries, per question id, the oracle/greedy label (or truth)."""

    def __init__(self, model: str, seed: int = 0):
        self.model = model
        kind = model.split("/", 1)[1]
        self.kind = kind
        self.p = float(kind.split("-", 1)[1]) if kind.startswith("noisy-") else 0.0
        self.rng = random.Random(seed)

    def body(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        return {"model": self.model, "state": state, "questions": questions}

    def _pick(self, labels: list[str], hint: dict | None, qid: str) -> str:
        h = (hint or {}).get(qid, {})
        if self.kind == "oracle" and h.get("oracle") in labels:
            return h["oracle"]
        if self.kind == "greedy" and h.get("greedy") in labels:
            return h["greedy"]
        if self.kind.startswith("noisy-") and h.get("oracle") in labels and self.rng.random() >= self.p:
            return h["oracle"]
        return self.rng.choice(labels)

    async def decide(self, state: Any, questions: dict[str, Any], hint: dict | None = None,
                     timeout_s: float = 0.0) -> Decision:
        answers: dict[str, Any] = {}
        nbytes = len(json.dumps(state)) + len(json.dumps(questions))
        for qid, q in questions.items():
            if q["type"] == "noul":
                lab = self._pick(["true", "false"], hint, qid)
                p = 0.9 if lab == "true" else 0.1
                if self.kind == "random":
                    p = self.rng.random()
                answers[qid] = {"type": "noul", "noul": round(p, 3)}
            else:
                labels = list(q["criteria"].keys()) if q["type"] == "choice" else [str(i) for i in range(len(q["criteria"]))]
                lab = self._pick(labels, hint, qid)
                if self.kind == "random":
                    w = [self.rng.random() for _ in labels]
                    z = sum(w)
                    probs = {l: round(x / z, 4) for l, x in zip(labels, w)}
                    lab = max(probs, key=probs.get)
                else:
                    rest = (0.3 / (len(labels) - 1)) if len(labels) > 1 else 0.0
                    probs = {l: (0.7 if l == lab else rest) if len(labels) > 1 else 1.0 for l in labels}
                if q["type"] == "choice":
                    answers[qid] = {"type": "choice", "choice": lab, "confidence": max(probs.values()), "probabilities": probs}
                else:
                    sc = sum(int(l) * p for l, p in probs.items())
                    answers[qid] = {"type": "score", "score": round(sc, 3), "confidence": max(probs.values()),
                                    "probabilities": probs, "legend": dict(enumerate(q["criteria"]))}
        return Decision(answers, latency_s=0.0, input_tokens=nbytes // 4, output_tokens=0, cost=0.0,
                        provider="mock", model_served=self.model)

    async def close(self):
        pass


def make_client(model: str, cache: Cache | None = None, seed: int = 0, provider: dict | None = None):
    if model.startswith("mock/"):
        return MockClient(model, seed=seed)
    return DecisionsClient(model, cache=cache, provider=provider)


def is_noul_only(model: str, capabilities: dict | None = None) -> bool:
    if capabilities and model in capabilities:
        return not capabilities[model].get("choice", True)
    return model.startswith(NOUL_ONLY_PREFIXES)

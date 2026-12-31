"""Blind pairwise judging with a sign test and early stopping."""
from __future__ import annotations
import math
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from . import prompts
from .llm import ask_until, parse_json


def sign_test(wins, losses):
    """Two-sided exact binomial p-value, ties excluded."""
    n, k = wins + losses, max(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def verdict(w, l, alpha):
    if sign_test(w, l) >= alpha:
        return 0
    return 1 if w > l else -1


def stop_probability(w, l, t, remaining, alpha, rng, draws=2000):
    """Posterior-predictive chance that judging all pairs would give the current verdict.
    Win/loss/tie rates get a uniform Dirichlet prior."""
    if remaining <= 0:
        return 1.0
    p = rng.dirichlet([w + 1, l + 1, t + 1], size=draws)
    more = np.array([rng.multinomial(remaining, q) for q in p])
    now = verdict(w, l, alpha)
    memo = {}
    same = 0
    for a, b, _ in more:
        k = (int(a), int(b))
        if k not in memo:
            memo[k] = verdict(w + k[0], l + k[1], alpha) == now
        same += memo[k]
    return same / draws


def sheet(ref, one, two):
    h, w = one.shape[:2]
    ref = cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA)
    pad, bar = 12, 34
    out = np.full((2 * h + 3 * bar, 2 * w + pad, 3), 255, np.uint8)
    x = (out.shape[1] - w) // 2
    out[bar:bar + h, x:x + w] = ref
    y = h + 2 * bar + bar // 2
    out[y:y + h, :w], out[y:y + h, w + pad:] = one, two
    for s, p in (("Reference", (x, 24)), ("1", (4, y - 8)), ("2", (w + pad + 4, y - 8))):
        cv2.putText(out, s, p, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return out


class AgentJudge:
    def __init__(self, llm):
        self.llm = llm

    def choose(self, ref, one, two, group):
        def parse(text):
            c = str(parse_json(text)["choice"]).strip().lower()
            if c not in ("1", "2", "tie"):
                raise ValueError('choice must be "1", "2" or "tie"')
            return {"1": 1, "2": 2, "tie": 0}[c]
        p = prompts.JUDGE_ORIGINAL if group == "original" else prompts.JUDGE_NOVEL
        return ask_until(self.llm, "judge", prompts.JUDGE, p, [sheet(ref, one, two)], parse)


class MetricJudge:
    """No-model fallback: blurred colour error plus gradient structure. It needs an aligned
    reference, so it always returns a tie on novel views."""
    margin = 0.02       # relative; about 4x the Monte Carlo noise measured at 12 samples

    @staticmethod
    def distance(ref, img):
        ref = cv2.resize(ref, img.shape[1::-1], interpolation=cv2.INTER_AREA)
        a, b = (cv2.cvtColor(x.astype(np.float32) / 255, cv2.COLOR_BGR2LAB) / 100 for x in (ref, img))
        d = 0.0
        for s in (2, 6):
            p, q = cv2.GaussianBlur(a, (0, 0), s), cv2.GaussianBlur(b, (0, 0), s)
            d += np.abs(p - q).mean()
            gp, gq = (np.hypot(cv2.Sobel(z[..., 0], cv2.CV_32F, 1, 0), cv2.Sobel(z[..., 0], cv2.CV_32F, 0, 1)) for z in (p, q))
            d += 1 - float((2 * gp * gq + 1e-4).sum() / (gp ** 2 + gq ** 2 + 1e-4).sum())
        return float(d) / 4

    def choose(self, ref, one, two, group):
        if group != "original":
            return 0
        a, b = self.distance(ref, one), self.distance(ref, two)
        return 0 if abs(a - b) < self.margin * max(a, b) else (1 if a < b else 2)


def compare(judge, pairs, cfg, group, rng, workers=4):
    """pairs: [(reference, parent render, candidate render)], BGR uint8.
    A pair counts for a side only if that side wins in both display orders."""
    pairs = [pairs[i] for i in rng.permutation(len(pairs))]

    def one(job):
        (ref, par, cand), flip = job
        order = [(cand, par, 1), (par, cand, 2)]        # third entry: position of the candidate
        got = [judge.choose(ref, a, b, group) for a, b, _ in (order[::-1] if flip else order)]
        pos = [c for _, _, c in (order[::-1] if flip else order)]
        s = [0 if g == 0 else (1 if g == c else -1) for g, c in zip(got, pos)]
        return s[0] if s[0] == s[1] else 0

    w = l = t = 0
    with ThreadPoolExecutor(workers) as ex:
        ctrl = ex.submit(judge.choose, pairs[0][0], pairs[0][1], pairs[0][1], group) if pairs else None
        for i in range(0, len(pairs), cfg.batch):
            jobs = [(p, bool(rng.integers(2))) for p in pairs[i:i + cfg.batch]]
            for r in ex.map(one, jobs):
                w, l, t = w + (r > 0), l + (r < 0), t + (r == 0)
            n = w + l + t
            if n >= cfg.min_pairs and stop_probability(w, l, t, len(pairs) - n, cfg.alpha, rng) > cfg.stop_prob:
                break
        return {"group": group, "wins": w, "losses": l, "ties": t, "planned": len(pairs), "p": round(sign_test(w, l), 5),
                "verdict": verdict(w, l, cfg.alpha), "control_tied": ctrl.result() == 0 if ctrl else None}

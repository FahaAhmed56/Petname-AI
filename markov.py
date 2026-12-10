"""Character-level n-gram language model ("predict the next letter"), from scratch.

Witten-Bell smoothing, defined recursively from the longest context down to uniform:

    P(c | ctx) = ( count(ctx, c) + T(ctx) · P(c | shorter ctx) ) / ( count(ctx) + T(ctx) )

where T(ctx) = how many *different* letters have followed ctx. A context that has been
seen often with few followers trusts itself; a rare or very varied context leans on
the shorter one. Names are padded with '^' start markers and a '$' end marker, so the
model also learns how names begin and when they should end.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict

_VOWELS = set("aeiouy")


def pronounceable(name: str) -> bool:
    """Cheap cuteness/quality proxy: has a vowel, no 4 consonants in a row, no letter 3× in a row."""
    return (any(c in _VOWELS for c in name) and not re.search(r"[^aeiouy]{4}", name)
            and not re.search(r"(.)\1\1", name) and 3 <= len(name) <= 10)

START, END = "^", "$"


class CharModel:
    def __init__(self, order: int = 3):
        self.order = order

    def fit(self, names):
        self.vocab = sorted(set("".join(names)) | {END})
        self.counts = [defaultdict(Counter) for _ in range(self.order)]   # counts[j]: context length j
        for name in names:
            s = START * (self.order - 1) + name + END
            for i in range(self.order - 1, len(s)):
                ch = s[i]
                for j in range(self.order):
                    self.counts[j][s[i - j : i]][ch] += 1
        self.train_set = set(names)
        return self

    def _dist(self, ctx: str) -> dict:
        """Witten-Bell smoothed next-char distribution for the (n−1)-char context."""
        V = len(self.vocab)
        p = {ch: 1 / V for ch in self.vocab}                       # level −1: uniform
        for j in range(self.order):                                 # build up from shortest context
            c = ctx[len(ctx) - j :] if j else ""
            table = self.counts[j].get(c)
            if not table:
                continue
            total, distinct = sum(table.values()), len(table)
            p = {ch: (table[ch] + distinct * p[ch]) / (total + distinct) for ch in self.vocab}
        return p

    def logprob(self, name: str) -> float:
        s = START * (self.order - 1) + name + END
        return sum(math.log(self._dist(s[i - self.order + 1 : i]).get(s[i], 1e-9)) for i in range(self.order - 1, len(s)))

    def bits_per_char(self, names) -> float:
        lp = sum(self.logprob(n) for n in names)
        chars = sum(len(n) + 1 for n in names)
        return -lp / chars / math.log(2)

    def generate(self, rng: random.Random, temperature: float = 1.0, max_len: int = 12, min_len: int = 3) -> str:
        ctx, out = START * (self.order - 1), ""
        while len(out) < max_len:
            dist = self._dist(ctx)
            if len(out) < min_len:
                dist = {c: p for c, p in dist.items() if c != END}
            w = {c: p ** (1 / temperature) for c, p in dist.items()}
            z = sum(w.values())
            r, acc = rng.random() * z, 0.0
            for c, p in w.items():
                acc += p
                if acc >= r:
                    break
            if c == END:
                break
            out += c
            ctx = (ctx + c)[-(self.order - 1):] if self.order > 1 else ""
        return out

    def export(self) -> dict:
        """Raw counts for the browser (it re-applies the same Witten-Bell smoothing)."""
        return {"order": self.order, "vocab": self.vocab,
                "counts": [{ctx: dict(t) for ctx, t in level.items()} for level in self.counts]}

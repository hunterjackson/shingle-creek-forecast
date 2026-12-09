"""Per-horizon weighted average of two point-forecast models, with conformal bands.

Used to combine the direct-stage ARX (best overall/1-3 day) with the
flow+lake RatingHybrid (best low water, physically extrapolating).
Optional anchors {h: (model, weight)} (models.anchor.MorningAnchor) mix into day h wherever they predict:
weight * anchor + (1 - weight) * blend; weight 1 replaces the blend (day 1).
"""

from __future__ import annotations

import pandas as pd

from shingle.models.base import HORIZONS, ConformalBandsMixin


class Blend(ConformalBandsMixin):
    name = "blend"

    def __init__(self, a, b, weights: float | dict[int, float] = 0.5, horizons=HORIZONS, coverage: float = 0.8, anchors: dict | None = None):
        self.a, self.b = a, b
        self.anchors = {h: (m, float(w)) for h, (m, w) in (anchors or {}).items()}
        self.horizons = tuple(horizons)
        self.weights = weights if isinstance(weights, dict) else {h: float(weights) for h in self.horizons}
        self.coverage = coverage

    def _anchors(self) -> dict:
        an = self.__dict__.get("anchors")
        if an is None:  # artifacts pickled before `anchors` carry `day1` (or nothing)
            d1 = self.__dict__.get("day1")
            an = {1: (d1, 1.0)} if d1 is not None else {}
        return {h: (m, w) for h, (m, w) in an.items() if m is not None and h in self.horizons}

    @property
    def day1(self):
        return self._anchors().get(1, (None, 0.0))[0]

    def fit_members(self, data: dict, train_index: pd.DatetimeIndex) -> "Blend":
        """Fit the member models only (no bands): used for out-of-fold predictions."""
        self.a.fit(data, train_index)
        self.b.fit(data, train_index)
        for m, _ in self._anchors().values():
            m.fit(data, train_index)
        return self

    def fit(self, data: dict, train_index: pd.DatetimeIndex) -> "Blend":
        return self.fit_members(data, train_index).calibrate(data, train_index)

    def point(self, data: dict, index: pd.DatetimeIndex) -> pd.DataFrame:
        pa, pb = self.a.point(data, index), self.b.point(data, index)
        out = pd.DataFrame({f"h{h}": self.weights[h] * pa[f"h{h}"] + (1 - self.weights[h]) * pb[f"h{h}"] for h in self.horizons}, index=index)
        for h, (m, w) in self._anchors().items():
            col = f"h{h}"
            out[col] = (w * m.point(data, index)[col] + (1 - w) * out[col]).fillna(out[col])
        return out

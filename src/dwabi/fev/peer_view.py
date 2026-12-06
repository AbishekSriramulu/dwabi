"""Fit a local probability overlay against an immutable calibration reference."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from dwabi import QuantileHistory
from dwabi.wape import _ordered_deciles

from .cutoff import SUPPLEMENTAL, native_sql
from .peer_prior import CalibrationPrior, Issue, same_anchor_support
from .prepare_cutoff import clock


def read_reference(path, roster):
    raw = json.loads(Path(path).read_bytes())
    if tuple(raw["members"]) != tuple(roster):
        raise ValueError("A peer reference must use the exact serving provider roster")
    records = tuple(Issue(**(row | {"risks": tuple(row["risks"])})) if row["risks"] is not None
                    else Issue(**row) for row in raw["episodes"])
    return CalibrationPrior(tuple(roster), records)


def _effects(anchor, parent):
    """Historical comparison laws used to establish finite paired support."""
    center = anchor[..., 4:5]
    other = parent[..., 4:5]
    shift = 0.5 * (other - center).mean(axis=1, keepdims=True)

    def stretch(source, target):
        width = source.mean(axis=1, keepdims=True)
        ratio = np.ones_like(width)
        with np.errstate(over="ignore"):
            np.divide(target.mean(axis=1, keepdims=True), width, out=ratio, where=width > 0.0)
        return 0.5 * (1.0 + ratio.clip(0.5, 2.0))

    left = stretch(center - anchor[..., :1], other - parent[..., :1])
    right = stretch(anchor[..., 8:9] - center, parent[..., 8:9] - other)
    width = np.concatenate((
        np.where(left == 1.0, anchor[..., :4], center + left * (anchor[..., :4] - center)),
        center,
        np.where(right == 1.0, anchor[..., 5:], center + right * (anchor[..., 5:] - center)),
    ), axis=-1)
    return {"anchor": anchor, "level": anchor + shift, "width": width, "both": width + shift}


@dataclass(frozen=True)
class PeerOverlay:
    anchor: str | None
    blend: bool

    def apply(self, base, standalone):
        if self.anchor is None:
            return base
        if standalone.shape != base.shape or not np.isfinite(standalone).all():
            raise ValueError("The anchor law must have the same finite native forecast axes")
        curve = standalone[..., 1:]
        if (np.diff(curve, axis=-1) < 0.0).any():
            return base
        forecasts = base.copy()
        forecasts[..., 1:] = 0.5 * curve + 0.5 * base[..., 1:] if self.blend else curve
        return forecasts


class PeerCalibration:
    def __init__(self, prior, family):
        self.prior = prior
        self.family = family
        self.history = QuantileHistory(prior.members, supplemental=SUPPLEMENTAL)
        self.earlier = []

    def observe(self, task, row, laws, common, losses):
        issued = row["issue_at_ns"]
        key = f"{row['namespace']}:{row['origin']}"
        anchor = self.prior.choose(self.family, issued).model
        if anchor is not None and not (np.diff(laws[anchor][..., 1:], axis=-1) < 0.0).any():
            q = self.history.freeze(issue_at=issued, thin_median=True)
            members = (q.admitted if SUPPLEMENTAL in laws else ()) or q.fallback

            def median(pool):
                views = [laws[name][..., 1:] if name == SUPPLEMENTAL else _ordered_deciles(laws[name][..., 1:])
                         for name in pool]
                return np.median(np.stack(views, axis=-1), axis=-1)

            parent = median(members)
            if q.thin_pool:
                parent = 0.5 * parent + 0.5 * median(q.thin_pool)
            point = laws[anchor][..., :1]
            curves = _effects(laws[anchor][..., 1:], parent)
            risks = native_sql(task, common, {name: np.concatenate((point, values), axis=-1)
                                              for name, values in curves.items()})
            self.earlier.append({"anchor": anchor, "menu_sql": risks, "clock": {"case_id": key,
                                 "issue_at": issued, "first_target": row["first_target_at_ns"],
                                 "available_at": row["available_at_ns"]}})
        self.history.observe(losses, **(clock(row) | {"origin": key}))

    def freeze(self, cutoff, allow_local):
        anchor = self.prior.choose(self.family, cutoff).model
        paired = same_anchor_support(self.earlier, anchor, cutoff, allow_local)
        return PeerOverlay(anchor, len(paired) >= 2)

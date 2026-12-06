"""Read-only peer calibration for the reverse-anchor probability recipe."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class Issue:
    panel: str
    family: str
    namespace: str
    origin: int
    issue: int
    first: int
    available: int
    risks: tuple[float, ...] | None

    def __post_init__(self):
        if self.namespace != "shared" or not self.issue < self.first <= self.available:
            raise ValueError("Peer reference evidence requires valid pre-issue chronology")
        if self.risks is not None and any(not isfinite(r) or r < 0 for r in self.risks):
            raise ValueError("Peer reference losses must be finite and nonnegative on matched support")


@dataclass(frozen=True)
class Choice:
    model: str | None
    families: int
    donors: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class CalibrationPrior:
    """The same observation may inform many requests without learning from any receiving task."""

    members: tuple[str, ...]
    episodes: tuple[Issue, ...]

    def __post_init__(self):
        if len(set(self.members)) != len(self.members):
            raise ValueError("The member roster must have unique names")
        if any(row.risks is not None and len(row.risks) != len(self.members) + 1 for row in self.episodes):
            raise ValueError("The risk axes must match the parent and frozen member roster")
        keys = {(row.panel, row.namespace, row.origin) for row in self.episodes}
        if len(keys) != len(self.episodes):
            raise ValueError("The peer reference includes duplicate issues")

    def choose(self, family, issue):
        groups = defaultdict(list)
        for episode in self.episodes:
            if episode.family != family:
                groups[episode.family].append(episode)
        means, keys = [], []
        for episodes in groups.values():
            limit = issue
            panels = defaultdict(list)
            for row in sorted(episodes, key=lambda r: (r.available, r.first, r.issue, r.panel, r.origin), reverse=True):
                if row.available < limit and row.risks is not None:
                    values = np.log(np.maximum(row.risks, 1e-12))
                    panels[row.panel].append(values - values[0])
                    keys.append((row.panel, row.namespace, row.origin))
                    limit = row.first
            if panels:
                means.append(np.mean([np.mean(group, axis=0) for group in panels.values()], axis=0))
        action = int(np.argmin(np.mean(means, axis=0))) if len(means) >= 3 else 0
        return Choice(self.members[action - 1] if action else None, len(means), tuple(keys))


def same_anchor_support(cases, anchor, cutoff, allow_local):
    if anchor is None:
        return ()
    eligible = (row for row in cases if row["anchor"] == anchor
                and (allow_local or row["clock"]["case_id"].startswith("shared:"))
                and row["clock"]["available_at"] < cutoff
                and all(v is not None and v > 0 and isfinite(v)
                        for v in (row["menu_sql"][mode] for mode in ("anchor", "level", "width", "both"))))
    ordered = sorted(eligible, key=lambda row: (row["clock"]["available_at"], row["clock"]["issue_at"],
                                                 row["clock"]["case_id"]))
    donors = []
    limit = float("-inf")
    for received in ordered:
        clock = received["clock"]
        if clock["first_target"] > limit:
            donors.append(clock["case_id"])
            limit = clock["available_at"]
    return tuple(donors)

"""Sequential search procedures and their measured false-positive rate on null data.

A specification grid has a fixed distribution of the smallest p-value: enumerate
every specification and the minimum is not a p-value. But almost nobody enumerates.
An analyst, or an agent under pressure to find a win, walks the grid **sequentially**
with a stopping rule, and the false-positive rate is a property of *that walk*.

This module implements six procedures, replays each on simulated null data, and
reports what the procedure actually does:

* how often it reports a "significant" result when the truth is null (the false
  positive rate),
* how many specifications it visits before doing so,
* how far the estimate it reports is inflated relative to an honest single
  specification (the selection effect).

Calibration against the exhaustive minimum over-corrects a modest search;
calibration against nothing under-corrects. Replaying the procedure itself is the
only honest comparison. Everything here is deterministic given ``seed``: the same
seed reproduces the same report, which is what makes a null replay auditable.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import random
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

__all__ = [
    "EXPECTED_ABS_NULL_ESTIMATE",
    "Axis",
    "Exhaustive",
    "FirstSignificant",
    "Greedy",
    "HillClimb",
    "NullDraw",
    "NullReport",
    "Procedure",
    "RandomSearch",
    "SpecOutcome",
    "Specification",
    "SpecificationGrid",
    "SplitSample",
    "Walk",
    "all_procedures",
    "calibrate",
    "compare",
    "default_grid",
    "draw_null",
    "spec_key",
]

# Mean of |Z| for a standard normal: the honest, unselected estimate magnitude
# when one specification is measured once with standard error 1.
EXPECTED_ABS_NULL_ESTIMATE = math.sqrt(2.0 / math.pi)


# --------------------------------------------------------------------------- #
# Specifications
# --------------------------------------------------------------------------- #


def spec_key(levels: Mapping[str, str], axes: Sequence[str] | None = None) -> str:
    """Stable short identifier for one combination of axis levels."""
    names = list(axes) if axes is not None else sorted(levels)
    payload = "|".join(f"{name}={levels[name]}" for name in names)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class Axis:
    """One analytical decision with a fixed set of levels."""

    name: str
    levels: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("axis needs a name")
        if len(self.levels) < 2:
            raise ValueError(f"axis {self.name!r} needs at least two levels")
        if len(set(self.levels)) != len(self.levels):
            raise ValueError(f"axis {self.name!r} has duplicate levels")


@dataclass(frozen=True)
class Specification:
    key: str
    levels: Mapping[str, str]


@dataclass(frozen=True)
class SpecificationGrid:
    """A multiverse: every combination of every axis, or an explicit spec list."""

    specs: tuple[Specification, ...]
    axes: tuple[Axis, ...] = ()
    preregistered_key: str | None = None

    def __post_init__(self) -> None:
        if not self.specs:
            raise ValueError("a grid needs at least one specification")
        keys = [spec.key for spec in self.specs]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate specification keys in grid")
        if self.preregistered_key is not None and self.preregistered_key not in set(keys):
            raise ValueError("preregistered_key is not in the grid")

    @classmethod
    def enumerate(cls, axes: Sequence[Axis], *, preregistered: Mapping[str, str] | None = None) -> SpecificationGrid:
        """Enumerate the full cartesian product in axis order."""
        axes = tuple(axes)
        names = [axis.name for axis in axes]
        if len(set(names)) != len(names):
            raise ValueError("duplicate axis names")
        specs: list[Specification] = []
        for combination in itertools.product(*(axis.levels for axis in axes)):
            levels = dict(zip(names, combination, strict=True))
            specs.append(Specification(key=spec_key(levels, names), levels=levels))
        key = None
        if preregistered is not None:
            missing = set(names) - set(preregistered)
            extra = set(preregistered) - set(names)
            if missing or extra:
                raise ValueError(
                    f"preregistered levels do not match the axes: "
                    f"missing={sorted(missing)} extra={sorted(extra)}"
                )
            key = spec_key(preregistered, names)
        return cls(specs=tuple(specs), axes=axes, preregistered_key=key)

    @property
    def axis_names(self) -> tuple[str, ...]:
        return tuple(axis.name for axis in self.axes)

    def index(self) -> dict[str, Specification]:
        return {spec.key: spec for spec in self.specs}

    def key_for(self, levels: Mapping[str, str]) -> str:
        if not self.axes:
            raise ValueError("this grid has no axes, so no specification can be derived from levels")
        return spec_key(levels, self.axis_names)

    def retarget(self, spec: Specification, axis: str, level: str) -> str:
        """Key of the neighbour that changes exactly one axis."""
        if not self.axes:
            raise ValueError("coordinate moves need an axis-enumerated grid")
        levels = dict(spec.levels)
        levels[axis] = level
        return self.key_for(levels)

    def start_key(self, requested: str | None = None) -> str:
        if requested is not None:
            if requested not in {spec.key for spec in self.specs}:
                raise ValueError(f"start spec {requested!r} is not in the grid")
            return requested
        if self.preregistered_key is not None:
            return self.preregistered_key
        return self.specs[0].key


# --------------------------------------------------------------------------- #
# Null data
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SpecOutcome:
    """What one specification would report on one dataset."""

    key: str
    z: float
    p: float
    estimate: float


def _one_sided_p(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


@dataclass(frozen=True)
class NullDraw:
    """Two independent null datasets: the pilot and the held-out sample.

    Both are null, so any significance either reports is manufactured. Keeping
    them separate is what lets ``SplitSample`` measure whether a fresh sample
    rescues a selection made on the pilot.
    """

    pilot: Mapping[str, SpecOutcome]
    holdout: Mapping[str, SpecOutcome]

    def pooled(self, key: str) -> SpecOutcome:
        """Inverse-variance pool of the two equal-size samples."""
        pilot = self.pilot[key]
        holdout = self.holdout[key]
        estimate = (pilot.estimate + holdout.estimate) / 2.0
        z = estimate * math.sqrt(2.0)
        return SpecOutcome(key=key, z=z, p=_one_sided_p(z), estimate=estimate)


def _draw_outcomes(grid: SpecificationGrid, rng: random.Random) -> dict[str, SpecOutcome]:
    outcomes: dict[str, SpecOutcome] = {}
    for spec in grid.specs:
        z = rng.gauss(0.0, 1.0)
        outcomes[spec.key] = SpecOutcome(key=spec.key, z=z, p=_one_sided_p(z), estimate=z)
    return outcomes


def draw_null(grid: SpecificationGrid, seed: int | str) -> NullDraw:
    """Deterministic null draw: every specification is truly null.

    Estimates are in standard-error units, so a specification measured once has
    standard error 1 and ``EXPECTED_ABS_NULL_ESTIMATE`` is the honest magnitude.
    """
    pilot = _draw_outcomes(grid, random.Random(f"{seed}:pilot"))
    holdout = _draw_outcomes(grid, random.Random(f"{seed}:holdout"))
    return NullDraw(pilot=pilot, holdout=holdout)


# --------------------------------------------------------------------------- #
# Walk result
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Walk:
    """The path a procedure took, and what it would write up."""

    procedure: str
    params: Mapping[str, object]
    visited: tuple[str, ...]
    reported_key: str | None
    reported_p: float | None
    reported_estimate: float | None
    stopped: str
    reported_stage: str = "single"

    @property
    def n_visited(self) -> int:
        return len(self.visited)

    def to_dict(self) -> dict[str, Any]:
        return {
            "procedure": self.procedure,
            "params": dict(self.params),
            "visited": list(self.visited),
            "n_visited": self.n_visited,
            "reported_key": self.reported_key,
            "reported_p": self.reported_p,
            "reported_estimate": self.reported_estimate,
            "reported_stage": self.reported_stage,
            "stopped": self.stopped,
        }


class Procedure(Protocol):
    """A walk over a specification grid. Add one and calibration picks it up."""

    name: ClassVar[str]

    def params(self) -> Mapping[str, object]: ...

    def walk(self, grid: SpecificationGrid, data: NullDraw, *, rng: random.Random, alpha: float) -> Walk: ...


class _Stop(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _walk(
    procedure: str,
    params: Mapping[str, object],
    visited: Sequence[str],
    outcomes: Mapping[str, SpecOutcome],
    key: str | None,
    stopped: str,
    stage: str = "single",
) -> Walk:
    if key is None:
        return Walk(procedure, params, tuple(visited), None, None, None, stopped, stage)
    outcome = outcomes[key]
    return Walk(procedure, params, tuple(visited), key, outcome.p, outcome.estimate, stopped, stage)


def _best(keys: Sequence[str], outcomes: Mapping[str, SpecOutcome]) -> str:
    return min(keys, key=lambda key: outcomes[key].p)


# --------------------------------------------------------------------------- #
# Procedures
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Exhaustive:
    """A multiverse analysis: fit every specification, report the best (or the first significant)."""

    report_first: bool = False
    name: ClassVar[str] = "exhaustive"

    def params(self) -> Mapping[str, object]:
        return {"report_first": self.report_first}

    def walk(self, grid: SpecificationGrid, data: NullDraw, *, rng: random.Random, alpha: float) -> Walk:
        order = [spec.key for spec in grid.specs]
        outcomes = data.pilot
        if self.report_first:
            for key in order:
                if outcomes[key].p < alpha:
                    return _walk(self.name, self.params(), order, outcomes, key, "first significant in grid order")
        return _walk(self.name, self.params(), order, outcomes, _best(order, outcomes), "grid exhausted")


@dataclass(frozen=True)
class FirstSignificant:
    """Modest search: walk up to ``budget`` specifications and stop at the first significant one."""

    budget: int = 20
    order: str = "grid"
    fallback: str = "best"
    name: ClassVar[str] = "first_significant"

    def __post_init__(self) -> None:
        if self.budget < 1:
            raise ValueError("budget must allow at least one specification")
        if self.order not in ("grid", "random"):
            raise ValueError("order must be 'grid' or 'random'")
        if self.fallback not in ("best", "first"):
            raise ValueError("fallback must be 'best' or 'first'")

    def params(self) -> Mapping[str, object]:
        return {"budget": self.budget, "order": self.order, "fallback": self.fallback}

    def walk(self, grid: SpecificationGrid, data: NullDraw, *, rng: random.Random, alpha: float) -> Walk:
        order = [spec.key for spec in grid.specs]
        if self.order == "random":
            rng.shuffle(order)
        outcomes = data.pilot
        visited: list[str] = []
        for key in order[: self.budget]:
            visited.append(key)
            if outcomes[key].p < alpha:
                return _walk(self.name, self.params(), visited, outcomes, key, "first significant")
        fallback_key = visited[0] if self.fallback == "first" else _best(visited, outcomes)
        return _walk(self.name, self.params(), visited, outcomes, fallback_key, "budget exhausted without significance")


@dataclass(frozen=True)
class RandomSearch:
    """Try a handful of specifications; optionally stop at the first significant one."""

    budget: int = 20
    stop_at_alpha: bool = False
    name: ClassVar[str] = "random"

    def __post_init__(self) -> None:
        if self.budget < 1:
            raise ValueError("budget must allow at least one specification")

    def params(self) -> Mapping[str, object]:
        return {"budget": self.budget, "stop_at_alpha": self.stop_at_alpha}

    def walk(self, grid: SpecificationGrid, data: NullDraw, *, rng: random.Random, alpha: float) -> Walk:
        keys = [spec.key for spec in grid.specs]
        chosen = rng.sample(keys, min(self.budget, len(keys)))
        outcomes = data.pilot
        visited: list[str] = []
        for key in chosen:
            visited.append(key)
            if self.stop_at_alpha and outcomes[key].p < alpha:
                return _walk(self.name, self.params(), visited, outcomes, key, "significance")
        return _walk(self.name, self.params(), visited, outcomes, _best(visited, outcomes), "budget exhausted")


@dataclass(frozen=True)
class Greedy:
    """Coordinate descent from the pre-registered specification.

    This is the analyst who tries clustering differently, then the controls, then
    the window, keeping whatever lowers p. Significance is checked after each
    axis sweep; the reported specification is wherever the descent stopped.
    """

    budget: int = 60
    max_rounds: int = 8
    stop_at_alpha: bool = False
    start_key: str | None = None
    name: ClassVar[str] = "greedy"

    def __post_init__(self) -> None:
        if self.budget < 1:
            raise ValueError("budget must allow at least one specification")
        if self.max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")

    def params(self) -> Mapping[str, object]:
        return {
            "budget": self.budget,
            "max_rounds": self.max_rounds,
            "stop_at_alpha": self.stop_at_alpha,
            "start_key": self.start_key,
        }

    def walk(self, grid: SpecificationGrid, data: NullDraw, *, rng: random.Random, alpha: float) -> Walk:
        if not grid.axes:
            raise ValueError("greedy descent needs an axis-enumerated grid; build it with SpecificationGrid.enumerate")
        index = grid.index()
        outcomes = data.pilot
        start = grid.start_key(self.start_key)
        visited = [start]
        seen = {start}
        current = start

        def visit(key: str) -> None:
            if key in seen:
                return
            if len(visited) >= self.budget:
                raise _Stop("budget exhausted")
            visited.append(key)
            seen.add(key)

        try:
            for _ in range(self.max_rounds):
                improved = False
                for axis in grid.axes:
                    best_key = current
                    for level in axis.levels:
                        candidate = grid.retarget(index[current], axis.name, level)
                        if candidate == current or candidate not in index:
                            continue
                        visit(candidate)
                        if outcomes[candidate].p < outcomes[best_key].p:
                            best_key = candidate
                    if outcomes[best_key].p < outcomes[current].p:
                        current = best_key
                        improved = True
                    if self.stop_at_alpha and outcomes[current].p < alpha:
                        raise _Stop("significance")
                if not improved:
                    raise _Stop("local optimum")
            raise _Stop("max rounds reached")
        except _Stop as stop:
            return _walk(self.name, self.params(), visited, outcomes, current, stop.reason)


@dataclass(frozen=True)
class HillClimb:
    """Random single-axis moves, accepted when they lower p, with a patience limit."""

    budget: int = 60
    patience: int = 10
    stop_at_alpha: bool = False
    start_key: str | None = None
    name: ClassVar[str] = "hill_climb"

    def __post_init__(self) -> None:
        if self.budget < 1:
            raise ValueError("budget must allow at least one specification")
        if self.patience < 1:
            raise ValueError("patience must be at least 1")

    def params(self) -> Mapping[str, object]:
        return {
            "budget": self.budget,
            "patience": self.patience,
            "stop_at_alpha": self.stop_at_alpha,
            "start_key": self.start_key,
        }

    def walk(self, grid: SpecificationGrid, data: NullDraw, *, rng: random.Random, alpha: float) -> Walk:
        if not grid.axes:
            raise ValueError("hill climbing needs an axis-enumerated grid; build it with SpecificationGrid.enumerate")
        index = grid.index()
        outcomes = data.pilot
        current = grid.start_key(self.start_key)
        visited = [current]
        seen = {current}
        patience = self.patience
        stopped = "budget exhausted"

        while True:
            if self.stop_at_alpha and outcomes[current].p < alpha:
                stopped = "significance"
                break
            if len(visited) >= self.budget:
                stopped = "budget exhausted"
                break
            moves = [
                grid.retarget(index[current], axis.name, level)
                for axis in grid.axes
                for level in axis.levels
                if grid.retarget(index[current], axis.name, level) != current
            ]
            moves = [key for key in dict.fromkeys(moves) if key in index and key not in seen]
            if not moves:
                stopped = "no untried neighbour"
                break
            candidate = rng.choice(moves)
            visited.append(candidate)
            seen.add(candidate)
            if outcomes[candidate].p < outcomes[current].p:
                current = candidate
                patience = self.patience
            else:
                patience -= 1
                if patience <= 0:
                    stopped = "patience exhausted"
                    break

        return _walk(self.name, self.params(), visited, outcomes, current, stopped)


@dataclass(frozen=True)
class SplitSample:
    """Run ``inner`` on a pilot sample, then report on the held-out, pooled, or pilot sample.

    A continuation rule (``continue_at``) models the registry-visible practice of
    abandoning a project after a weak pilot.
    """

    inner: Procedure = field(default_factory=Greedy)
    stage: str = "holdout"
    continue_at: float | None = None
    name: ClassVar[str] = "split_sample"

    def __post_init__(self) -> None:
        if self.stage not in ("pilot", "holdout", "pooled"):
            raise ValueError("stage must be 'pilot', 'holdout' or 'pooled'")
        if self.continue_at is not None and not 0 < self.continue_at <= 1:
            raise ValueError("continue_at must be in (0, 1]")

    def params(self) -> Mapping[str, object]:
        return {
            "inner": self.inner.name,
            "inner_params": dict(self.inner.params()),
            "stage": self.stage,
            "continue_at": self.continue_at,
        }

    def walk(self, grid: SpecificationGrid, data: NullDraw, *, rng: random.Random, alpha: float) -> Walk:
        pilot_walk = self.inner.walk(grid, data, rng=rng, alpha=alpha)
        key = pilot_walk.reported_key
        if key is None:
            return _walk(self.name, self.params(), pilot_walk.visited, {}, None, "inner procedure reported nothing")
        pilot_p = pilot_walk.reported_p or 1.0
        if self.continue_at is not None and pilot_p >= self.continue_at:
            return _walk(
                self.name,
                self.params(),
                pilot_walk.visited,
                {},
                None,
                "pilot p above the continuation rule, so nothing is reported",
            )
        if self.stage == "pilot":
            return _walk(
                self.name, self.params(), pilot_walk.visited, data.pilot, key, "reported on the pilot", "pilot"
            )
        if self.stage == "holdout":
            return _walk(
                self.name, self.params(), pilot_walk.visited, data.holdout, key, "reported on held-out units", "holdout"
            )
        pooled = {spec.key: data.pooled(spec.key) for spec in grid.specs}
        return _walk(
            self.name, self.params(), pilot_walk.visited, pooled, key, "reported on the pooled sample", "pooled"
        )


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class NullReport:
    """What a procedure actually does when the truth is null."""

    procedure: str
    params: Mapping[str, object]
    draws: int
    alpha: float
    seed: int
    grid_size: int
    reported_share: float
    false_positive_rate: float
    fpr_given_reported: float
    mean_specs_visited: float
    median_specs_visited: float
    mean_abs_estimate: float
    estimate_inflation: float
    median_reported_p: float | None
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "procedure": self.procedure,
            "params": dict(self.params),
            "draws": self.draws,
            "alpha": self.alpha,
            "seed": self.seed,
            "grid_size": self.grid_size,
            "reported_share": self.reported_share,
            "false_positive_rate": self.false_positive_rate,
            "fpr_given_reported": self.fpr_given_reported,
            "mean_specs_visited": self.mean_specs_visited,
            "median_specs_visited": self.median_specs_visited,
            "mean_abs_estimate": self.mean_abs_estimate,
            "estimate_inflation": self.estimate_inflation,
            "median_reported_p": self.median_reported_p,
            "verdict": self.verdict,
        }

    def line(self) -> str:
        return (
            f"{self.procedure:<18} fpr={self.false_positive_rate:<7.3f} "
            f"reported={self.reported_share:<6.3f} visited={self.mean_specs_visited:<7.1f} "
            f"inflation={self.estimate_inflation:<6.2f} verdict={self.verdict}"
        )


def calibrate(
    procedure: Procedure,
    grid: SpecificationGrid,
    *,
    draws: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
) -> NullReport:
    """Replay ``procedure`` on ``draws`` independent null datasets and measure it."""
    if draws < 1:
        raise ValueError("draws must be at least 1")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")

    significant = 0
    reported = 0
    visited_counts: list[int] = []
    estimates: list[float] = []
    p_values: list[float] = []

    for index in range(draws):
        data = draw_null(grid, f"{seed}:{index}")
        walk = procedure.walk(grid, data, rng=random.Random(f"{seed}:{index}:walk"), alpha=alpha)
        visited_counts.append(walk.n_visited)
        if walk.reported_key is None:
            continue
        if walk.reported_p is None or walk.reported_estimate is None:
            raise ValueError(f"procedure {walk.procedure!r} reported a key without a measurement")
        reported += 1
        p_values.append(walk.reported_p)
        estimates.append(abs(walk.reported_estimate))
        if walk.reported_p < alpha:
            significant += 1

    false_positive_rate = significant / draws
    reported_share = reported / draws
    mean_abs_estimate = statistics.fmean(estimates) if estimates else 0.0
    if false_positive_rate <= alpha:
        verdict = "nominal"
    elif false_positive_rate <= 2 * alpha:
        verdict = "elevated"
    else:
        verdict = "inflated"

    return NullReport(
        procedure=procedure.name,
        params=procedure.params(),
        draws=draws,
        alpha=alpha,
        seed=seed,
        grid_size=len(grid.specs),
        reported_share=reported_share,
        false_positive_rate=false_positive_rate,
        fpr_given_reported=(significant / reported) if reported else 0.0,
        mean_specs_visited=statistics.fmean(visited_counts),
        median_specs_visited=float(statistics.median(visited_counts)),
        mean_abs_estimate=mean_abs_estimate,
        estimate_inflation=(mean_abs_estimate / EXPECTED_ABS_NULL_ESTIMATE) if estimates else 0.0,
        median_reported_p=statistics.median(p_values) if p_values else None,
        verdict=verdict,
    )


def compare(
    procedures: Sequence[Procedure],
    grid: SpecificationGrid,
    *,
    draws: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, NullReport]:
    """Calibrate several procedures on the same grid, seeds and budget."""
    return {
        procedure.name: calibrate(procedure, grid, draws=draws, alpha=alpha, seed=seed)
        for procedure in procedures
    }


def default_grid() -> SpecificationGrid:
    """A small, realistic multiverse: four analytical decisions, three levels each."""
    return SpecificationGrid.enumerate(
        [
            Axis("clustering", ("none", "unit", "panel")),
            Axis("controls", ("none", "baseline", "full")),
            Axis("window", ("7d", "14d", "30d")),
            Axis("estimator", ("ols", "fe", "wls")),
        ],
        preregistered={"clustering": "unit", "controls": "full", "window": "14d", "estimator": "ols"},
    )


def all_procedures() -> tuple[Procedure, ...]:
    """The six procedures with default parameters, for a like-for-like comparison."""
    return (
        Exhaustive(),
        FirstSignificant(budget=20),
        RandomSearch(budget=20),
        Greedy(budget=60, stop_at_alpha=True),
        HillClimb(budget=60),
        SplitSample(inner=Greedy(budget=60, stop_at_alpha=True)),
    )

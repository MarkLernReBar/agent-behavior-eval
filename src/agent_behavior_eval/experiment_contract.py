"""Strict experiment contracts: metrics, observations, manifests, decisions, A/A variance.

One rule is enforced everywhere in this module: **an absent measurement is not a
zero**. A number the verifier never produced cannot be compared, aggregated, or
recorded as an improvement, and no decision receipt may be issued from it.

The four states an observation can be in are deliberately distinct:

``numeric``        the verifier printed a finite number and exited successfully
``failure_count``  a count of failures, where an absent summary on a successful
                   command means zero failures *by explicit contract* (the
                   legacy convention, opt-in only)
``missing``        the command succeeded but produced no usable measurement
``error``          the command failed, or produced something non-finite/unparsable

A ``missing`` observation has ``value = None``. It never becomes ``0.0``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

__all__ = [
    "AAReport",
    "DecisionReceipt",
    "Direction",
    "GuardResult",
    "Manifest",
    "MeasurementError",
    "MetricContract",
    "Mode",
    "Observation",
    "Status",
    "Verdict",
    "aa_variance",
    "canonical_json",
    "decide",
    "observation_from_mapping",
    "parse_observation",
    "parse_stdout",
    "sha256_text",
]

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_LAST_LINE = re.compile(_NUMBER)
_NONFINITE = re.compile(r"[-+]?(?:nan|inf|infinity)", re.IGNORECASE)
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_DEFAULT_FAILURE_PATTERN = r"(\d+)\s+fail(?:ed|ures?|ing)?\b"


class MeasurementError(ValueError):
    """Raised when a measurement, contract or comparison cannot be established honestly."""


class Mode(StrEnum):
    """How a command's output is supposed to be read."""

    NUMERIC = "numeric"
    FAILURE_COUNT = "failure_count"


class Status(StrEnum):
    """What actually happened when the command was read."""

    NUMERIC = "numeric"
    FAILURE_COUNT = "failure_count"
    MISSING = "missing"
    ERROR = "error"


class Direction(StrEnum):
    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"

    @property
    def sign(self) -> int:
        return 1 if self is Direction.HIGHER_IS_BETTER else -1


class Verdict(StrEnum):
    IMPROVED = "improved"
    NO_EFFECT = "no_effect"
    REGRESSED = "regressed"
    INCONCLUSIVE = "inconclusive"
    INVALID = "invalid"


def canonical_json(payload: object) -> str:
    """Stable JSON used for every digest in this package."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Metric contract
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MetricContract:
    """The declared reading of one check's output, frozen before a run.

    ``pattern`` is an optional regular expression. Its first group (or the whole
    match when it has no group) is the measured text.
    """

    name: str
    mode: Mode = Mode.NUMERIC
    unit: str = ""
    direction: Direction = Direction.HIGHER_IS_BETTER
    minimum_effect: float = 0.0
    pattern: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise MeasurementError("metric contract needs a non-empty name")
        if not math.isfinite(self.minimum_effect) or self.minimum_effect < 0:
            raise MeasurementError("minimum_effect must be a finite, non-negative number")
        if self.pattern is not None:
            try:
                re.compile(self.pattern)
            except re.error as exc:  # pragma: no cover - defensive
                raise MeasurementError(f"invalid pattern: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode.value,
            "unit": self.unit,
            "direction": self.direction.value,
            "minimum_effect": self.minimum_effect,
            "pattern": self.pattern,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MetricContract:
        try:
            return cls(
                name=str(payload["name"]),
                mode=Mode(payload.get("mode", Mode.NUMERIC.value)),
                unit=str(payload.get("unit", "")),
                direction=Direction(payload.get("direction", Direction.HIGHER_IS_BETTER.value)),
                minimum_effect=float(payload.get("minimum_effect", 0.0)),
                pattern=payload.get("pattern"),
            )
        except KeyError as exc:
            raise MeasurementError(f"metric contract is missing {exc.args[0]!r}") from exc


# --------------------------------------------------------------------------- #
# Observation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Observation:
    """One reading of one metric by one verifier, with its honest status."""

    metric: str
    mode: Mode
    status: Status
    value: float | None
    unit: str = ""
    detail: str = ""
    command: str | None = None
    exit_code: int | None = None

    @property
    def usable(self) -> bool:
        """True only when a finite number was actually measured."""
        return self.status in (Status.NUMERIC, Status.FAILURE_COUNT) and self.value is not None and math.isfinite(
            self.value
        )

    def require_value(self) -> float:
        """Return the number, or refuse. Never substitutes a default."""
        if not self.usable or self.value is None:
            raise MeasurementError(f"{self.metric} is {self.status.value}, not a measurement: {self.detail}")
        return float(self.value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "mode": self.mode.value,
            "status": self.status.value,
            "value": self.value,
            "unit": self.unit,
            "detail": self.detail,
            "command": self.command,
            "exit_code": self.exit_code,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Observation:
        return cls(
            metric=str(payload["metric"]),
            mode=Mode(payload["mode"]),
            status=Status(payload["status"]),
            value=None if payload.get("value") is None else float(payload["value"]),
            unit=str(payload.get("unit", "")),
            detail=str(payload.get("detail", "")),
            command=payload.get("command"),
            exit_code=payload.get("exit_code"),
        )


def _last_nonempty_line(text: str) -> str:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _extract(text: str, pattern: str | None) -> str | None:
    if pattern is None:
        line = _last_nonempty_line(text)
        if not line:
            return None
        match = _LAST_LINE.fullmatch(line)
        if match:
            return match.group(0)
        # A literal nan/inf is present but is not a usable measurement: return it
        # so the caller records an error rather than a missing value.
        return line if _NONFINITE.fullmatch(line) else None
    match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    if not match:
        return None
    return match.group(1) if match.groups() else match.group(0)


def parse_stdout(
    stdout: str,
    *,
    contract: MetricContract,
    exit_code: int = 0,
    stderr: str = "",
    command: str | None = None,
) -> Observation:
    """Read one command outcome into an observation under a declared contract.

    A non-zero exit is an ``error`` before any parsing: a failed command is not a
    measurement, and its output is not evidence.
    """
    mode = contract.mode
    if exit_code != 0:
        tail = _last_nonempty_line(stderr) or _last_nonempty_line(stdout)
        return Observation(
            metric=contract.name,
            mode=mode,
            status=Status.ERROR,
            value=None,
            unit=contract.unit,
            detail=f"command exited {exit_code}" + (f": {tail}" if tail else ""),
            command=command,
            exit_code=exit_code,
        )

    if mode is Mode.FAILURE_COUNT:
        pattern = contract.pattern or _DEFAULT_FAILURE_PATTERN
        raw = _extract(stdout, pattern)
        if raw is None:
            return Observation(
                metric=contract.name,
                mode=mode,
                status=Status.FAILURE_COUNT,
                value=0.0,
                unit=contract.unit or "failures",
                detail=(
                    "failure_count contract: the command succeeded and printed no failure "
                    "summary, which by this explicit mode means zero failures"
                ),
                command=command,
                exit_code=exit_code,
            )
        try:
            count = float(int(raw))
        except ValueError:
            return Observation(
                metric=contract.name,
                mode=mode,
                status=Status.ERROR,
                value=None,
                unit=contract.unit or "failures",
                detail=f"failure summary {raw!r} is not an integer count",
                command=command,
                exit_code=exit_code,
            )
        if count < 0:
            return Observation(
                metric=contract.name,
                mode=mode,
                status=Status.ERROR,
                value=None,
                unit=contract.unit or "failures",
                detail=f"failure count {count!r} is negative",
                command=command,
                exit_code=exit_code,
            )
        return Observation(
            metric=contract.name,
            mode=mode,
            status=Status.FAILURE_COUNT,
            value=count,
            unit=contract.unit or "failures",
            detail=f"matched failure summary {raw!r}",
            command=command,
            exit_code=exit_code,
        )

    raw = _extract(stdout, contract.pattern)
    if raw is None:
        detail = "no numeric value in the output"
        if contract.pattern:
            detail += f" (pattern {contract.pattern!r} did not match)"
        return Observation(
            metric=contract.name,
            mode=mode,
            status=Status.MISSING,
            value=None,
            unit=contract.unit,
            detail=detail,
            command=command,
            exit_code=exit_code,
        )
    try:
        value = float(raw)
    except ValueError:
        return Observation(
            metric=contract.name,
            mode=mode,
            status=Status.ERROR,
            value=None,
            unit=contract.unit,
            detail=f"measured text {raw!r} is not a number",
            command=command,
            exit_code=exit_code,
        )
    if not math.isfinite(value):
        return Observation(
            metric=contract.name,
            mode=mode,
            status=Status.ERROR,
            value=None,
            unit=contract.unit,
            detail=f"measured value {raw!r} is not finite",
            command=command,
            exit_code=exit_code,
        )
    return Observation(
        metric=contract.name,
        mode=mode,
        status=Status.NUMERIC,
        value=value,
        unit=contract.unit,
        detail=f"measured {raw!r}",
        command=command,
        exit_code=exit_code,
    )


def parse_observation(payload: Mapping[str, Any]) -> Observation:
    """Convenience entry point for a JSON-shaped check result."""
    metric = payload.get("metric")
    if metric is None:
        raise MeasurementError("observation payload has no 'metric' contract")
    contract = MetricContract.from_dict(metric) if isinstance(metric, Mapping) else MetricContract(name=str(metric))
    return parse_stdout(
        str(payload.get("stdout", "")),
        contract=contract,
        exit_code=int(payload.get("exit_code", 0)),
        stderr=str(payload.get("stderr", "")),
        command=payload.get("command"),
    )


def observation_from_mapping(payload: Mapping[str, Any]) -> Observation:
    """Restore a previously serialised observation, refusing inconsistent states."""
    observed = Observation.from_dict(payload)
    if observed.status in (Status.MISSING, Status.ERROR):
        if observed.value is not None:
            raise MeasurementError(f"{observed.status.value} observation must not carry a value")
    elif observed.value is None:
        raise MeasurementError(f"{observed.status.value} observation must carry a value")
    return observed


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Manifest:
    """The frozen declaration of what an experiment measures and over what.

    The manifest is immutable for a run. Changing any component means a new
    comparison, not an edited one: the digest is what receipts cite.
    """

    project: str
    outcome: str
    metric: MetricContract
    verifier: str
    verifier_sha256: str
    cases_sha256: str
    split: str = "all"
    seed: int = 0
    budget: int = 1
    outcome_version: int = 1
    track: str = ""
    criteria: tuple[str, ...] = ()
    guard_limits: Mapping[str, float] = field(default_factory=dict)

    def validate(self) -> Manifest:
        if not self.project.strip() or not self.outcome.strip():
            raise MeasurementError("manifest needs a project and an outcome")
        if not self.verifier.strip():
            raise MeasurementError("manifest needs a verifier identity")
        for label, digest in (("verifier_sha256", self.verifier_sha256), ("cases_sha256", self.cases_sha256)):
            if not _SHA256_RE.fullmatch(digest or ""):
                raise MeasurementError(f"{label} must be a 64-character sha256 digest")
        if self.budget < 1:
            raise MeasurementError("budget must allow at least one evaluation")
        if self.outcome_version < 1:
            raise MeasurementError("outcome_version starts at 1")
        if self.seed < 0:
            raise MeasurementError("seed must be non-negative")
        for name, limit in self.guard_limits.items():
            if not math.isfinite(limit):
                raise MeasurementError(f"guard limit for {name!r} must be finite")
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "outcome": self.outcome,
            "outcome_version": self.outcome_version,
            "track": self.track,
            "metric": self.metric.to_dict(),
            "verifier": self.verifier,
            "verifier_sha256": self.verifier_sha256,
            "cases_sha256": self.cases_sha256,
            "split": self.split,
            "seed": self.seed,
            "budget": self.budget,
            "criteria": list(self.criteria),
            "guard_limits": dict(sorted(self.guard_limits.items())),
        }

    def digest(self) -> str:
        return sha256_text(canonical_json(self.to_dict()))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Manifest:
        try:
            return cls(
                project=str(payload["project"]),
                outcome=str(payload["outcome"]),
                metric=MetricContract.from_dict(payload["metric"]),
                verifier=str(payload["verifier"]),
                verifier_sha256=str(payload["verifier_sha256"]),
                cases_sha256=str(payload["cases_sha256"]),
                split=str(payload.get("split", "all")),
                seed=int(payload.get("seed", 0)),
                budget=int(payload.get("budget", 1)),
                outcome_version=int(payload.get("outcome_version", 1)),
                track=str(payload.get("track", "")),
                criteria=tuple(payload.get("criteria", ())),
                guard_limits={k: float(v) for k, v in dict(payload.get("guard_limits", {})).items()},
            )
        except KeyError as exc:
            raise MeasurementError(f"manifest is missing {exc.args[0]!r}") from exc


# --------------------------------------------------------------------------- #
# Guards
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GuardResult:
    """A non-negotiable limit. A failed guard disqualifies a candidate outright."""

    name: str
    passed: bool
    value: float | None
    limit: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "value": self.value,
            "limit": self.limit,
            "detail": self.detail,
        }


def check_guard(
    name: str,
    observation: Observation,
    *,
    limit: float,
    direction: Direction = Direction.HIGHER_IS_BETTER,
) -> GuardResult:
    """A guard that was not measured has failed; it has not silently passed."""
    if not math.isfinite(limit):
        raise MeasurementError(f"guard {name!r} needs a finite limit")
    if not observation.usable:
        return GuardResult(
            name=name,
            passed=False,
            value=None,
            limit=limit,
            detail=f"guard unmeasured: observation is {observation.status.value} ({observation.detail})",
        )
    value = float(observation.value)  # type: ignore[arg-type]
    passed = value >= limit if direction is Direction.HIGHER_IS_BETTER else value <= limit
    return GuardResult(
        name=name,
        passed=passed,
        value=value,
        limit=limit,
        detail=f"{value:g} {'>=' if direction is Direction.HIGHER_IS_BETTER else '<='} {limit:g}",
    )


# --------------------------------------------------------------------------- #
# Decision receipt
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DecisionReceipt:
    """What a comparison supports, and what it refused to support."""

    manifest_digest: str
    metric: str
    baseline: Observation
    candidate: Observation
    effect: float | None
    effect_unit: str
    verdict: Verdict
    reason: str
    guards: tuple[GuardResult, ...] = ()
    criteria_supported: tuple[str, ...] = ()

    @property
    def improved(self) -> bool:
        return self.verdict is Verdict.IMPROVED

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_digest": self.manifest_digest,
            "metric": self.metric,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "effect": self.effect,
            "effect_unit": self.effect_unit,
            "verdict": self.verdict.value,
            "reason": self.reason,
            "guards": [guard.to_dict() for guard in self.guards],
            "criteria_supported": list(self.criteria_supported),
        }


def decide(
    manifest: Manifest,
    baseline: Observation,
    candidate: Observation,
    guards: Sequence[GuardResult] = (),
) -> DecisionReceipt:
    """Compare matched observations, refusing to invent a number for one that is absent."""
    manifest.validate()
    for label, observed in (("baseline", baseline), ("candidate", candidate)):
        if observed.metric != manifest.metric.name:
            raise MeasurementError(
                f"{label} observation is for {observed.metric!r}, manifest measures {manifest.metric.name!r}"
            )
        if observed.mode is not manifest.metric.mode:
            raise MeasurementError(
                f"{label} observation used mode {observed.mode.value!r}, "
                f"manifest declares {manifest.metric.mode.value!r}"
            )

    def invalid(reason: str) -> DecisionReceipt:
        return DecisionReceipt(
            manifest_digest=manifest.digest(),
            metric=manifest.metric.name,
            baseline=baseline,
            candidate=candidate,
            effect=None,
            effect_unit=manifest.metric.unit,
            verdict=Verdict.INVALID,
            reason=reason,
            guards=tuple(guards),
            criteria_supported=(),
        )

    if not baseline.usable:
        return invalid(f"baseline is {baseline.status.value}, not a measurement; a missing value is not zero")
    if not candidate.usable:
        return invalid(f"candidate is {candidate.status.value}, not a measurement; a missing value is not zero")

    failed = [guard.name for guard in guards if not guard.passed]
    if failed:
        return invalid(f"guard failed: {', '.join(sorted(failed))}")

    effect = candidate.require_value() - baseline.require_value()
    improvement = effect * manifest.metric.direction.sign
    minimum = manifest.metric.minimum_effect

    if improvement < 0:
        verdict = Verdict.REGRESSED
        reason = f"{effect:g} {manifest.metric.unit or ''}".strip() + " in the wrong direction"
    elif improvement == 0:
        verdict = Verdict.NO_EFFECT
        reason = "no change on the primary metric"
    elif improvement < minimum:
        verdict = Verdict.INCONCLUSIVE
        reason = f"improvement of {improvement:g} is below the declared minimum useful effect of {minimum:g}"
    else:
        verdict = Verdict.IMPROVED
        reason = f"improvement of {improvement:g} meets the declared minimum useful effect of {minimum:g}"

    return DecisionReceipt(
        manifest_digest=manifest.digest(),
        metric=manifest.metric.name,
        baseline=baseline,
        candidate=candidate,
        effect=effect,
        effect_unit=manifest.metric.unit,
        verdict=verdict,
        reason=reason,
        guards=tuple(guards),
        criteria_supported=manifest.criteria if verdict is Verdict.IMPROVED else (),
    )


# --------------------------------------------------------------------------- #
# A/A variance
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AAReport:
    """Variation of the unchanged baseline against itself, in independent repeats."""

    metric: str
    values: tuple[float, ...]
    mean: float
    stdev: float
    spread: float
    relative_spread: float
    allowed_spread: float
    stable: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "values": list(self.values),
            "mean": self.mean,
            "stdev": self.stdev,
            "spread": self.spread,
            "relative_spread": self.relative_spread,
            "allowed_spread": self.allowed_spread,
            "stable": self.stable,
            "detail": self.detail,
        }


def aa_variance(
    metric: str,
    observations: Iterable[Observation],
    *,
    noise_floor: float = 0.0,
    relative_tolerance: float = 0.05,
) -> AAReport:
    """Measure run-to-run variation on the unchanged baseline (A/A).

    Noise measured here is the smallest effect the experiment can honestly
    resolve. The check refuses to run when any repeat is missing or errored:
    dropping those repeats would understate the variation that is the point.
    """
    if noise_floor < 0 or not math.isfinite(noise_floor):
        raise MeasurementError("noise_floor must be finite and non-negative")
    if not 0 <= relative_tolerance < 1:
        raise MeasurementError("relative_tolerance must be in [0, 1)")

    repeats = list(observations)
    if len(repeats) < 2:
        raise MeasurementError("A/A needs at least two independent repeats")
    for index, observed in enumerate(repeats):
        if not observed.usable:
            raise MeasurementError(
                f"repeat {index} is {observed.status.value}, not a measurement; "
                "an A/A check cannot run on incomplete data"
            )
    values = tuple(observed.require_value() for observed in repeats)
    mean = sum(values) / len(values)
    stdev = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
    spread = max(values) - min(values)
    relative = spread / abs(mean) if mean else math.inf
    allowed = max(noise_floor, relative_tolerance * abs(mean))
    stable = spread <= allowed
    detail = (
        f"spread {spread:g} within allowed {allowed:g} over {len(values)} repeats"
        if stable
        else f"spread {spread:g} exceeds allowed {allowed:g}; any effect below {allowed:g} is not resolvable"
    )
    return AAReport(
        metric=metric,
        values=values,
        mean=mean,
        stdev=stdev,
        spread=spread,
        relative_spread=relative,
        allowed_spread=allowed,
        stable=stable,
        detail=detail,
    )

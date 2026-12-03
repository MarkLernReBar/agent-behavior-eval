"""Tests for strict measurement parsing, manifests, receipts and A/A variance."""

from __future__ import annotations

import math

import pytest

from agent_behavior_eval.experiment_contract import (
    Direction,
    Manifest,
    MeasurementError,
    MetricContract,
    Mode,
    Observation,
    Status,
    Verdict,
    aa_variance,
    canonical_json,
    check_guard,
    decide,
    observation_from_mapping,
    parse_observation,
    parse_stdout,
)

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def latency_contract(**overrides: object) -> MetricContract:
    payload: dict[str, object] = {"name": "useful_ms", "unit": "ms", "direction": Direction.LOWER_IS_BETTER}
    payload.update(overrides)
    return MetricContract(**payload)  # type: ignore[arg-type]


def manifest(**overrides: object) -> Manifest:
    payload: dict[str, object] = {
        "project": "demo",
        "outcome": "reduce-latency",
        "metric": MetricContract(name="useful_ms", unit="ms", direction=Direction.LOWER_IS_BETTER),
        "verifier": "python3 bench.py",
        "verifier_sha256": "a" * 64,
        "cases_sha256": "b" * 64,
        "seed": 3,
        "budget": 5,
        "criteria": ("p95-latency", "correctness"),
        "guard_limits": {"correctness": 0.98},
    }
    payload.update(overrides)
    return Manifest(**payload)  # type: ignore[arg-type]


def obs(
    value: float | None, *, status: Status = Status.NUMERIC, name: str = "useful_ms", unit: str = "ms"
) -> Observation:
    return Observation(metric=name, mode=Mode.NUMERIC, status=status, value=value, unit=unit)


# --------------------------------------------------------------------------- #
# Numeric parsing
# --------------------------------------------------------------------------- #


def test_numeric_value_is_read() -> None:
    observed = parse_stdout("12.5\n", contract=latency_contract(), exit_code=0)
    assert observed.status is Status.NUMERIC
    assert observed.value == 12.5
    assert observed.usable
    assert observed.unit == "ms"


def test_numeric_value_with_surrounding_blank_lines() -> None:
    observed = parse_stdout("\n\n12.5\n\n", contract=latency_contract())
    assert observed.status is Status.NUMERIC
    assert observed.value == 12.5


def test_negative_and_scientific_values_are_read() -> None:
    assert parse_stdout("-3\n", contract=latency_contract()).value == -3.0
    assert parse_stdout("1e3\n", contract=latency_contract()).value == 1000.0


def test_explicit_zero_is_a_measurement() -> None:
    observed = parse_stdout("0\n", contract=latency_contract())
    assert observed.status is Status.NUMERIC
    assert observed.value == 0.0
    assert observed.require_value() == 0.0


def test_missing_numeric_is_not_zero() -> None:
    observed = parse_stdout("", contract=latency_contract())
    assert observed.status is Status.MISSING
    assert observed.value is None
    assert not observed.usable
    with pytest.raises(MeasurementError, match="missing"):
        observed.require_value()


def test_prose_without_a_number_is_missing() -> None:
    observed = parse_stdout("request timed out\n", contract=latency_contract())
    assert observed.status is Status.MISSING
    assert observed.value is None


def test_embedded_number_in_prose_is_not_a_bare_measurement() -> None:
    # A strict contract reads a bare number; "p50=12.5ms" is not that number.
    observed = parse_stdout("p50=12.5ms\n", contract=latency_contract())
    assert observed.status is Status.MISSING


def test_non_finite_is_error_not_missing() -> None:
    nan = parse_stdout("nan\n", contract=latency_contract())
    inf = parse_stdout("inf\n", contract=latency_contract())
    assert nan.status is Status.ERROR and nan.value is None
    assert inf.status is Status.ERROR and inf.value is None


def test_non_zero_exit_is_error_even_with_a_number() -> None:
    observed = parse_stdout("12.5\n", contract=latency_contract(), exit_code=2, stderr="segfault")
    assert observed.status is Status.ERROR
    assert observed.value is None
    assert "exited 2" in observed.detail
    assert "segfault" in observed.detail


def test_pattern_with_group_is_the_measured_text() -> None:
    contract = latency_contract(pattern=r"p95=(?P<v>[\d.]+)")
    observed = parse_stdout("run ok\np95=42.75\n", contract=contract)
    assert observed.status is Status.NUMERIC
    assert observed.value == 42.75


def test_pattern_without_a_match_is_missing() -> None:
    observed = parse_stdout("run ok\n", contract=latency_contract(pattern=r"p95=([\d.]+)"))
    assert observed.status is Status.MISSING
    assert "did not match" in observed.detail


def test_invalid_pattern_is_refused_at_contract_construction() -> None:
    with pytest.raises(MeasurementError):
        latency_contract(pattern="([unclosed")


def test_contract_rejects_negative_minimum_effect() -> None:
    with pytest.raises(MeasurementError):
        latency_contract(minimum_effect=-1.0)
    with pytest.raises(MeasurementError):
        latency_contract(minimum_effect=math.inf)


def test_contract_rejects_empty_name() -> None:
    with pytest.raises(MeasurementError):
        MetricContract(name="  ")


# --------------------------------------------------------------------------- #
# Failure-count parsing
# --------------------------------------------------------------------------- #


def failures_contract() -> MetricContract:
    return MetricContract(name="failures", mode=Mode.FAILURE_COUNT)


def test_failure_count_absent_summary_is_zero_by_explicit_convention() -> None:
    observed = parse_stdout("42 passed in 0.3s\n", contract=failures_contract())
    assert observed.status is Status.FAILURE_COUNT
    assert observed.value == 0.0
    assert "explicit mode" in observed.detail
    assert observed.usable


def test_failure_count_reads_the_number() -> None:
    observed = parse_stdout("3 failed, 39 passed\n", contract=failures_contract())
    assert observed.status is Status.FAILURE_COUNT
    assert observed.value == 3.0


def test_failure_count_explicit_zero_summary() -> None:
    observed = parse_stdout("0 failures\n", contract=failures_contract())
    assert observed.value == 0.0
    assert "matched" in observed.detail


def test_failure_count_negative_is_error() -> None:
    contract = MetricContract(name="failures", mode=Mode.FAILURE_COUNT, pattern=r"(-?\d+)\s+failures")
    observed = parse_stdout("-2 failures\n", contract=contract)
    assert observed.status is Status.ERROR
    assert observed.value is None
    assert "negative" in observed.detail


def test_failure_count_non_zero_exit_is_error() -> None:
    observed = parse_stdout("3 failed\n", contract=failures_contract(), exit_code=1)
    assert observed.status is Status.ERROR
    assert observed.value is None


def test_failure_count_custom_pattern() -> None:
    contract = MetricContract(name="failures", mode=Mode.FAILURE_COUNT, pattern=r"failures:\s*(\d+)")
    assert parse_stdout("failures: 7\n", contract=contract).value == 7.0
    assert parse_stdout("nothing here\n", contract=contract).value == 0.0


# --------------------------------------------------------------------------- #
# Serialisation
# --------------------------------------------------------------------------- #


def test_observation_round_trip() -> None:
    observed = parse_stdout("12.5\n", contract=latency_contract(), command="bench")
    restored = observation_from_mapping(observed.to_dict())
    assert restored == observed


def test_restored_missing_observation_may_not_carry_a_value() -> None:
    payload = parse_stdout("", contract=latency_contract()).to_dict()
    payload["value"] = 0.0
    with pytest.raises(MeasurementError):
        observation_from_mapping(payload)


def test_restored_numeric_observation_must_carry_a_value() -> None:
    payload = parse_stdout("1\n", contract=latency_contract()).to_dict()
    payload["value"] = None
    with pytest.raises(MeasurementError):
        observation_from_mapping(payload)


def test_parse_observation_payload() -> None:
    payload = {
        "metric": latency_contract().to_dict(),
        "stdout": "8\n",
        "exit_code": 0,
        "command": "bench",
    }
    observed = parse_observation(payload)
    assert observed.value == 8.0
    assert observed.command == "bench"


def test_parse_observation_requires_a_metric() -> None:
    with pytest.raises(MeasurementError):
        parse_observation({"stdout": "8"})


def test_canonical_json_is_key_order_independent() -> None:
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})
    assert canonical_json({"a": 1}) != canonical_json({"a": 2})


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #


def test_manifest_digest_is_stable_and_sensitive() -> None:
    first = manifest()
    second = manifest()
    assert first.digest() == second.digest()
    assert len(first.digest()) == 64
    changed = manifest(seed=4)
    assert changed.digest() != first.digest()


def test_manifest_round_trip() -> None:
    original = manifest()
    restored = Manifest.from_dict(original.to_dict())
    assert restored == original
    assert restored.digest() == original.digest()


def test_manifest_requires_attributed_verifier() -> None:
    with pytest.raises(MeasurementError, match="verifier_sha256"):
        manifest(verifier_sha256="not-a-digest").validate()
    with pytest.raises(MeasurementError, match="cases_sha256"):
        manifest(cases_sha256="").validate()


def test_manifest_requires_positive_budget_and_seed() -> None:
    with pytest.raises(MeasurementError):
        manifest(budget=0).validate()
    with pytest.raises(MeasurementError):
        manifest(seed=-1).validate()
    with pytest.raises(MeasurementError):
        manifest(outcome_version=0).validate()


def test_manifest_requires_identity() -> None:
    with pytest.raises(MeasurementError):
        manifest(project=" ").validate()
    with pytest.raises(MeasurementError):
        manifest(verifier="").validate()


def test_manifest_rejects_non_finite_guard_limit() -> None:
    with pytest.raises(MeasurementError):
        manifest(guard_limits={"x": math.inf}).validate()


# --------------------------------------------------------------------------- #
# Guards
# --------------------------------------------------------------------------- #


def test_guard_passes_and_fails_with_direction() -> None:
    assert check_guard("correctness", obs(0.99, name="correctness"), limit=0.98).passed
    assert not check_guard("correctness", obs(0.90, name="correctness"), limit=0.98).passed
    assert check_guard("p95", obs(120.0), limit=150.0, direction=Direction.LOWER_IS_BETTER).passed
    assert not check_guard("p95", obs(180.0), limit=150.0, direction=Direction.LOWER_IS_BETTER).passed


def test_unmeasured_guard_fails_rather_than_passing() -> None:
    guard = check_guard("correctness", obs(None, status=Status.MISSING), limit=0.98)
    assert not guard.passed
    assert guard.value is None
    assert "unmeasured" in guard.detail


def test_guard_rejects_non_finite_limit() -> None:
    with pytest.raises(MeasurementError):
        check_guard("x", obs(1.0), limit=math.nan)


# --------------------------------------------------------------------------- #
# Decision receipts
# --------------------------------------------------------------------------- #


def test_improvement_above_minimum_supports_criteria() -> None:
    contract = MetricContract(name="useful_ms", unit="ms", direction=Direction.LOWER_IS_BETTER, minimum_effect=5.0)
    declaration = manifest(metric=contract)
    receipt = decide(declaration, obs(120.0), obs(100.0))
    assert receipt.verdict is Verdict.IMPROVED
    assert receipt.effect == -20.0
    assert receipt.improved
    assert receipt.criteria_supported == declaration.criteria
    assert receipt.manifest_digest == declaration.digest()
    assert receipt.effect_unit == "ms"


def test_improvement_below_minimum_is_inconclusive() -> None:
    contract = MetricContract(name="useful_ms", unit="ms", direction=Direction.LOWER_IS_BETTER, minimum_effect=50.0)
    receipt = decide(manifest(metric=contract), obs(120.0), obs(100.0))
    assert receipt.verdict is Verdict.INCONCLUSIVE
    assert receipt.criteria_supported == ()
    assert "below the declared minimum" in receipt.reason


def test_no_change_is_its_own_verdict() -> None:
    receipt = decide(manifest(), obs(120.0), obs(120.0))
    assert receipt.verdict is Verdict.NO_EFFECT
    assert receipt.effect == 0.0
    assert receipt.criteria_supported == ()


def test_regression_is_reported_as_such() -> None:
    receipt = decide(manifest(), obs(120.0), obs(150.0))
    assert receipt.verdict is Verdict.REGRESSED
    assert receipt.criteria_supported == ()


def test_missing_candidate_invalidates_instead_of_improving() -> None:
    receipt = decide(manifest(), obs(120.0), obs(None, status=Status.MISSING))
    assert receipt.verdict is Verdict.INVALID
    assert receipt.effect is None
    assert "missing" in receipt.reason
    assert "not zero" in receipt.reason
    assert receipt.criteria_supported == ()


def test_error_candidate_invalidates() -> None:
    receipt = decide(manifest(), obs(120.0), obs(None, status=Status.ERROR))
    assert receipt.verdict is Verdict.INVALID
    assert "error" in receipt.reason


def test_missing_baseline_invalidates() -> None:
    receipt = decide(manifest(), obs(None, status=Status.MISSING), obs(100.0))
    assert receipt.verdict is Verdict.INVALID
    assert "baseline" in receipt.reason


def test_failed_guard_invalidates_an_otherwise_better_result() -> None:
    guard = check_guard("correctness", obs(0.5, name="correctness"), limit=0.98)
    receipt = decide(manifest(), obs(120.0), obs(80.0), guards=(guard,))
    assert receipt.verdict is Verdict.INVALID
    assert "correctness" in receipt.reason
    assert receipt.guards == (guard,)


def test_metric_mismatch_is_refused() -> None:
    with pytest.raises(MeasurementError, match="manifest measures"):
        decide(manifest(), obs(120.0), obs(100.0, name="other_metric"))


def test_mode_mismatch_is_refused() -> None:
    candidate = Observation(metric="useful_ms", mode=Mode.FAILURE_COUNT, status=Status.FAILURE_COUNT, value=1.0)
    with pytest.raises(MeasurementError, match="mode"):
        decide(manifest(), obs(120.0), candidate)


def test_invalid_manifest_is_refused_before_comparison() -> None:
    with pytest.raises(MeasurementError):
        decide(manifest(budget=0), obs(120.0), obs(100.0))


def test_receipt_serialises() -> None:
    payload = decide(manifest(), obs(120.0), obs(100.0)).to_dict()
    assert payload["verdict"] == "improved"
    assert payload["baseline"]["status"] == "numeric"
    assert payload["criteria_supported"] == ["p95-latency", "correctness"]


# --------------------------------------------------------------------------- #
# A/A variance
# --------------------------------------------------------------------------- #


def test_stable_aa() -> None:
    report = aa_variance("useful_ms", [obs(120.0), obs(121.0), obs(119.5)])
    assert report.stable
    assert report.values == (120.0, 121.0, 119.5)
    assert report.spread == pytest.approx(1.5)
    assert report.mean == pytest.approx(120.16666666666667)
    assert report.allowed_spread == pytest.approx(0.05 * report.mean)


def test_noisy_aa_is_not_stable() -> None:
    report = aa_variance("useful_ms", [obs(90.0), obs(120.0), obs(160.0)])
    assert not report.stable
    assert "not resolvable" in report.detail


def test_noise_floor_raises_the_bar() -> None:
    stable = aa_variance("useful_ms", [obs(10.0), obs(10.2)], relative_tolerance=0.0, noise_floor=0.5)
    unstable = aa_variance("useful_ms", [obs(10.0), obs(12.0)], relative_tolerance=0.0, noise_floor=0.5)
    assert stable.stable
    assert not unstable.stable


def test_aa_refuses_a_missing_repeat() -> None:
    with pytest.raises(MeasurementError, match="not a measurement"):
        aa_variance("useful_ms", [obs(120.0), obs(None, status=Status.MISSING)])


def test_aa_needs_two_repeats() -> None:
    with pytest.raises(MeasurementError, match="two independent repeats"):
        aa_variance("useful_ms", [obs(120.0)])


def test_aa_rejects_impossible_tolerances() -> None:
    with pytest.raises(MeasurementError):
        aa_variance("useful_ms", [obs(1.0), obs(2.0)], relative_tolerance=1.0)
    with pytest.raises(MeasurementError):
        aa_variance("useful_ms", [obs(1.0), obs(2.0)], noise_floor=-1.0)


def test_zero_mean_aa_reports_infinite_relative_spread() -> None:
    report = aa_variance("useful_ms", [obs(-1.0), obs(1.0)], relative_tolerance=0.0)
    assert math.isinf(report.relative_spread)

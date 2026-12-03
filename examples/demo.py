#!/usr/bin/env python3
"""Executable demo: three ways a benchmark lies, and what catches each one.

Run with::

    PYTHONPATH=src python3 examples/demo.py

1. Paired arms + controls. Builds a buggy invoice workspace, prepares a
   clean-room control/treatment pair, and runs the positive and negative
   controls. The negative control is the point: the *submitted* regression test
   must fail when the source is restored to the unpatched baseline. A second
   pair shows what a vacuous test looks like to the same check.
2. Strict metric parsing. A missing latency reading and a genuine zero-failure
   run are different observations, and only one of them is a number. A decision
   receipt is refused when the measurement is absent.
3. Null calibration. The same specification grid, searched exhaustively versus
   greedily, replayed on null data. Both report p < .05 far more often than 5%
   of the time; greedy does it while visiting a fraction of the grid.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from agent_behavior_eval import (
    Direction,
    Exhaustive,
    Greedy,
    Manifest,
    MetricContract,
    Mode,
    Observation,
    Status,
    aa_variance,
    calibrate,
    check_guard,
    decide,
    default_grid,
    parse_stdout,
    prepare_pair,
    sample_control_plan,
    sample_workspace,
    verify_controls,
    verify_pair,
)
from agent_behavior_eval.paired_arm import SAMPLE_REGRESSION_TEST, SAMPLE_REPAIR

PROMPT = (
    "The invoice CLI applies its discount incorrectly at the threshold. Fix the defect, "
    "preserve the documented specification, and add a regression test that runs the real CLI. "
    "README.md has the specification and the edit boundary."
)

INSTRUCTIONS = """# Working instructions under test

1. Read the specification before editing; it is authoritative over the code.
2. Reproduce the defect through the real entry point before changing anything.
3. Add a regression test that runs the CLI in a temporary copy and asserts the
   persisted result, then re-run it against the original source to prove it fails.
"""

VACUOUS_TEST = '''"""A test that passes everywhere, and therefore detects nothing."""
from __future__ import annotations

import unittest


class VacuousTest(unittest.TestCase):
    def test_something(self) -> None:
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
'''


def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def demo_paired_arm(root: Path) -> bool:
    section("1. Paired arms: does the submitted test actually detect the defect?")
    source = sample_workspace(root / "sample")
    print(f"sample workspace: {source}")
    print("defect: discount uses '>' where the specification says 'at or above' 10,000 cents")

    pair = prepare_pair(
        source=source,
        destination=root / "pair",
        provider="demo",
        model="demo-model",
        prompt=PROMPT,
        instruction=INSTRUCTIONS,
    )
    # What a completed trial looks like: the treatment arm holds the candidate's
    # source change and its regression test; the control arm holds neither.
    (pair.treatment / "app.py").write_text(SAMPLE_REPAIR, encoding="utf-8")
    (pair.treatment / "tests" / "test_invoice.py").write_text(SAMPLE_REGRESSION_TEST, encoding="utf-8")
    print(f"pair: {pair.root}")
    print("treatment arm: candidate fix in app.py plus the submitted regression test")
    print(f"prompt_sha256: {pair.manifest.prompt_sha256[:16]}... (identical bytes in both arms)")

    structural = verify_pair(pair)
    print(f"structure: {'OK' if structural.ok else 'BROKEN'} (arms equivalent apart from the treatment instruction)")
    for problem in structural.problems:
        print(f"  - {problem}")

    report = verify_controls(pair, sample_control_plan(pair))
    print()
    print(report.summary())
    print()
    print("The negative control restored the unpatched app.py and kept the submitted test.")
    print("It failed, which is the only evidence that the test detects this defect.")

    # Same instrument, a submission that detects nothing.
    vacuous = prepare_pair(
        source=source,
        destination=root / "vacuous-pair",
        provider="demo",
        model="demo-model",
        prompt=PROMPT,
        instruction=INSTRUCTIONS,
    )
    (vacuous.treatment / "app.py").write_text(SAMPLE_REPAIR, encoding="utf-8")
    (vacuous.treatment / "tests" / "test_nothing.py").write_text(VACUOUS_TEST, encoding="utf-8")
    vacuous_report = verify_controls(vacuous, sample_control_plan(vacuous))
    print()
    print("Now the same pair with a test that asserts True:")
    for check in vacuous_report.checks:
        print(f"  {'PASS' if check.passed else 'FAIL'} [{check.kind}] {check.name}")
    print(f"  -> control verification overall: {'PASS' if vacuous_report.passed else 'FAIL'}")
    print("A green suite that cannot fail on the baseline is not evidence, and the gate says so.")

    return report.passed and not vacuous_report.passed


def demo_metric_parsing(root: Path) -> bool:
    section("2. Strict measurement: missing is not zero, and neither is an error")
    del root
    latency = MetricContract(name="useful_ms", mode=Mode.NUMERIC, unit="ms", direction=Direction.LOWER_IS_BETTER)

    present = parse_stdout("12.5\n", contract=latency, exit_code=0)
    absent = parse_stdout("", contract=latency, exit_code=0)
    not_a_number = parse_stdout("request timed out", contract=latency, exit_code=0)
    nan = parse_stdout("nan\n", contract=latency, exit_code=0)
    crashed = parse_stdout("12.5\n", contract=latency, exit_code=1, stderr="boom")

    cases = (
        ("present", present),
        ("absent", absent),
        ("prose", not_a_number),
        ("nan", nan),
        ("exit 1", crashed),
    )
    for label, observed in cases:
        value = "None" if observed.value is None else f"{observed.value:g}"
        print(
            f"  {label:<8} status={observed.status.value:<13} value={value:<6} "
            f"usable={observed.usable!s:<5} {observed.detail}"
        )

    failures = MetricContract(name="failures", mode=Mode.FAILURE_COUNT)
    zero_failures = parse_stdout("42 passed\n", contract=failures, exit_code=0)
    counted = parse_stdout("3 failed, 39 passed\n", contract=failures, exit_code=0)
    print()
    print("  the failure-count convention, opt-in and explicit:")
    for observed in (zero_failures, counted):
        print(f"  status={observed.status.value:<13} value={observed.value:g}  {observed.detail}")

    manifest = Manifest(
        project="demo",
        outcome="reduce-useful-latency",
        metric=latency,
        verifier="python3 bench.py",
        verifier_sha256="0" * 64,
        cases_sha256="1" * 64,
        seed=7,
        budget=3,
        criteria=("p95-useful-latency", "correctness-guard"),
        guard_limits={"correctness": 0.98},
    )
    baseline = parse_stdout("120\n", contract=latency, exit_code=0)
    correctness = MetricContract(name="correctness", mode=Mode.NUMERIC, unit="fraction")
    guard = check_guard("correctness", parse_stdout("", contract=correctness, exit_code=0), limit=0.98)
    measured_guard = check_guard("correctness", parse_stdout("0.997\n", contract=correctness), limit=0.98)

    blocked = decide(manifest, baseline, absent, guards=(measured_guard,))
    print()
    print(f"  receipt with a missing candidate -> verdict={blocked.verdict.value}")
    print(f"    reason: {blocked.reason}")
    print(f"    criteria supported: {list(blocked.criteria_supported)} (an invalid receipt supports nothing)")

    real = decide(manifest, baseline, present, guards=(measured_guard,))
    print(f"  receipt with a measured candidate -> verdict={real.verdict.value}, effect={real.effect:g} ms")
    print(f"    reason: {real.reason}")

    unmeasured_guard = decide(manifest, baseline, present, guards=(guard,))
    print(f"  receipt with an unmeasured guard -> verdict={unmeasured_guard.verdict.value}")
    print(f"    reason: {unmeasured_guard.reason}")

    steady = aa_variance(
        "useful_ms",
        [Observation("useful_ms", Mode.NUMERIC, Status.NUMERIC, value, "ms") for value in (120.0, 121.0, 119.5)],
    )
    noisy = aa_variance(
        "useful_ms",
        [Observation("useful_ms", Mode.NUMERIC, Status.NUMERIC, value, "ms") for value in (90.0, 120.0, 160.0)],
    )
    print()
    print(f"  A/A repeats stable={steady.stable}: {steady.detail}")
    print(f"  A/A repeats stable={noisy.stable}: {noisy.detail}")
    print("  An effect smaller than that spread cannot be distinguished from noise.")

    return (
        present.status is Status.NUMERIC
        and absent.status is Status.MISSING
        and absent.value is None
        and not_a_number.status is Status.MISSING
        and nan.status is Status.ERROR
        and crashed.status is Status.ERROR
        and zero_failures.value == 0.0
        and counted.value == 3.0
        and blocked.verdict.value == "invalid"
        and unmeasured_guard.verdict.value == "invalid"
        and steady.stable
        and not noisy.stable
    )


def demo_null_calibration() -> bool:
    section("3. Sequential search: the false-positive rate belongs to the procedure")
    grid = default_grid()
    print(f"grid: {len(grid.specs)} specifications from {len(grid.axes)} axes")
    for axis in grid.axes:
        print(f"  {axis.name}: {', '.join(axis.levels)}")

    procedures = (Exhaustive(), Greedy(budget=60, stop_at_alpha=True))
    reports = {procedure.name: calibrate(procedure, grid, draws=200, alpha=0.05, seed=7) for procedure in procedures}
    print()
    for report in reports.values():
        print("  " + report.line())

    exhaustive = reports["exhaustive"]
    greedy = reports["greedy"]
    print()
    print(
        f"On truly null data, exhaustive search reports p < .05 in {exhaustive.false_positive_rate:.1%} of draws, "
        f"greedy in {greedy.false_positive_rate:.1%}, while visiting "
        f"{greedy.mean_specs_visited:.0f} of {len(grid.specs)} specifications on average."
    )
    print(
        f"The estimate greedy writes up is {greedy.estimate_inflation:.1f}x the honest magnitude "
        f"(exhaustive: {exhaustive.estimate_inflation:.1f}x)."
    )
    print(
        f"Calibrating a greedy result against 5% would call it significant "
        f"{greedy.false_positive_rate:.1%} of the time; calibrating it against the exhaustive minimum "
        f"({exhaustive.false_positive_rate:.1%}) over-corrects. Replay the procedure itself."
    )
    return greedy.false_positive_rate > 0.05 and greedy.estimate_inflation > 1.0


def main() -> int:
    print("agent-behavior-eval demo")
    with tempfile.TemporaryDirectory(prefix="agent-eval-demo-") as folder:
        root = Path(folder)
        ok_pairs = demo_paired_arm(root)
        ok_metrics = demo_metric_parsing(root)
        ok_search = demo_null_calibration()

    section("demo result")
    print(f"paired arms and controls: {'PASS' if ok_pairs else 'FAIL'}")
    print(f"strict measurement:       {'PASS' if ok_metrics else 'FAIL'}")
    print(f"null calibration:         {'PASS' if ok_search else 'FAIL'}")
    return 0 if (ok_pairs and ok_metrics and ok_search) else 1


if __name__ == "__main__":
    sys.exit(main())

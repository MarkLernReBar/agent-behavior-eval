"""Tests for paired workspaces, structural verification and the control gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from agent_behavior_eval.paired_arm import (
    SAMPLE_REPAIR,
    ControlPlan,
    Pair,
    hash_tree,
    load_pair,
    prepare_pair,
    restore_baseline,
    run_command,
    sample_control_plan,
    sample_workspace,
    verify_controls,
    verify_pair,
)

PY = (sys.executable, "-B")
VACUOUS_TEST = (
    "import unittest\n"
    "\n\nclass T(unittest.TestCase):\n"
    "    def test_nothing(self) -> None:\n"
    "        self.assertTrue(True)\n"
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    return sample_workspace(tmp_path / "sample")


def make_pair(tmp_path: Path, sample: Path, *, name: str = "pair", instruction: str | None = "follow the spec") -> Pair:
    return prepare_pair(
        source=sample,
        destination=tmp_path / name,
        provider="test-provider",
        model="test-model",
        prompt="Fix the discount defect and add a regression test.",
        instruction=instruction,
    )


def submit_pair(tmp_path: Path, sample: Path, test_source: str) -> Pair:
    """Simulate a completed trial: the candidate's fix plus its regression test."""
    pair = make_pair(tmp_path, sample)
    (pair.treatment / "app.py").write_text(SAMPLE_REPAIR, encoding="utf-8")
    (pair.treatment / "tests" / "test_invoice.py").write_text(test_source, encoding="utf-8")
    return pair


def plan(pair: Pair) -> ControlPlan:
    return sample_control_plan(pair)


# --------------------------------------------------------------------------- #
# The generated sample workspace
# --------------------------------------------------------------------------- #


def test_sample_workspace_fails_its_own_acceptance_check(sample: Path) -> None:
    result = run_command(sample, (*PY, "check.py"))
    assert result.returncode == 1
    assert "at-threshold" in result.stdout


def test_reference_repair_passes_the_acceptance_check(tmp_path: Path) -> None:
    repaired = sample_workspace(tmp_path / "repaired", repaired=True)
    result = run_command(repaired, (*PY, "check.py"))
    assert result.returncode == 0, result.combined
    assert "PASS: 2 invoice cases" in result.stdout


def test_sample_defect_is_specific_not_blanket(sample: Path) -> None:
    """The below-threshold case already passes: the bug is the boundary comparison."""
    result = run_command(sample, (*PY, "app.py", "invoice", "cases.json"))
    assert result.returncode == 0
    rows = {row["name"]: row for row in json.loads(result.stdout)}
    assert rows["at-threshold"]["discount_cents"] == 0
    assert rows["at-threshold"]["total_cents"] == 10825
    assert rows["below-threshold"]["discount_cents"] == 0
    assert rows["below-threshold"]["total_cents"] == 5413


# --------------------------------------------------------------------------- #
# prepare_pair
# --------------------------------------------------------------------------- #


def test_pair_layout_and_manifest(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample)
    assert pair.root.is_dir()
    assert (pair.root / "prompt.txt").is_file()
    assert (pair.root / "manifest.json").is_file()
    assert pair.control.is_dir() and pair.treatment.is_dir()
    assert pair.arm("control") == pair.control
    with pytest.raises(ValueError):
        pair.arm("placebo-2")

    saved = json.loads((pair.root / "manifest.json").read_text())
    assert saved["provider"] == "test-provider"
    assert saved["model"] == "test-model"
    assert saved["instruction_sha256"] == pair.manifest.instruction_sha256
    assert saved["source_digest"] == pair.manifest.source_digest


def test_prompt_bytes_are_identical_and_hashed(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample)
    assert pair.prompt_text == "Fix the discount defect and add a regression test."
    assert {path.name for path in pair.root.iterdir()} == {"control", "treatment", "prompt.txt", "manifest.json"}
    assert len(pair.manifest.prompt_sha256) == 64


def test_treatment_carries_the_instruction_and_control_does_not(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample, instruction="follow the spec")
    assert (pair.treatment / ".agent/INSTRUCTIONS.md").read_text() == "follow the spec"
    assert not (pair.control / ".agent/INSTRUCTIONS.md").exists()


def test_control_arm_without_instruction_is_supported(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample, instruction=None)
    assert pair.manifest.instruction_sha256 is None
    assert hash_tree(pair.control) == hash_tree(pair.treatment)


def test_pairs_are_byte_reproducible(tmp_path: Path, sample: Path) -> None:
    first = make_pair(tmp_path, sample, name="a")
    second = make_pair(tmp_path, sample, name="b")
    assert first.manifest.source_digest == second.manifest.source_digest
    assert first.manifest.arms == second.manifest.arms
    assert first.manifest.prompt_sha256 == second.manifest.prompt_sha256
    assert hash_tree(first.control) == hash_tree(second.control)


def test_refuses_to_overwrite_an_existing_pair(tmp_path: Path, sample: Path) -> None:
    make_pair(tmp_path, sample)
    with pytest.raises(FileExistsError):
        make_pair(tmp_path, sample)


def test_rejects_unsafe_labels(tmp_path: Path, sample: Path) -> None:
    for label in ("../escape", "a/b", "..", "."):
        with pytest.raises(ValueError):
            prepare_pair(
                source=sample,
                destination=tmp_path / "pair",
                provider=label,
                model="m",
                prompt="p",
            )


def test_rejects_empty_prompt(tmp_path: Path, sample: Path) -> None:
    with pytest.raises(ValueError, match="prompt"):
        prepare_pair(source=sample, destination=tmp_path / "pair", provider="p", model="m", prompt="   ")


def test_rejects_missing_source(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        prepare_pair(source=tmp_path / "nope", destination=tmp_path / "pair", provider="p", model="m", prompt="p")


def test_rejects_absolute_instruction_path(tmp_path: Path, sample: Path) -> None:
    with pytest.raises(ValueError, match="relative"):
        prepare_pair(
            source=sample,
            destination=tmp_path / "pair",
            provider="p",
            model="m",
            prompt="p",
            instruction="x",
            instruction_path="/etc/instructions.md",
        )


def test_rejects_instruction_path_without_content(tmp_path: Path, sample: Path) -> None:
    with pytest.raises(ValueError, match="no instruction content"):
        prepare_pair(
            source=sample,
            destination=tmp_path / "pair",
            provider="p",
            model="m",
            prompt="p",
            instruction_path=".agent/ALT.md",
        )


def test_prompt_can_come_from_a_file(tmp_path: Path, sample: Path) -> None:
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text("from a file\n")
    pair = prepare_pair(
        source=sample, destination=tmp_path / "pair", provider="p", model="m", prompt=prompt_file
    )
    assert pair.prompt_text == "from a file\n"


def test_instruction_can_come_from_a_file(tmp_path: Path, sample: Path) -> None:
    instruction_file = tmp_path / "instructions.md"
    instruction_file.write_text("from a file\n")
    pair = prepare_pair(
        source=sample,
        destination=tmp_path / "pair",
        provider="p",
        model="m",
        prompt="p",
        instruction=instruction_file,
    )
    assert (pair.treatment / ".agent/INSTRUCTIONS.md").read_text() == "from a file\n"


# --------------------------------------------------------------------------- #
# hash_tree / verify_pair
# --------------------------------------------------------------------------- #


def test_hash_tree_skips_bytecode_and_cache_dirs(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    (root / "__pycache__").mkdir(parents=True)
    (root / "__pycache__" / "x.pyc").write_bytes(b"x")
    (root / "a.py").write_text("print(1)\n")
    (root / ".pytest_cache").mkdir()
    (root / ".pytest_cache" / "cache").write_text("noise")
    assert list(hash_tree(root)) == ["a.py"]


def test_hash_tree_requires_a_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        hash_tree(tmp_path / "missing")


def test_verify_pair_accepts_a_fresh_pair(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample)
    report = verify_pair(pair.root)
    assert report.ok, report.problems
    assert report.prompt_matches
    assert report.arms_equivalent
    assert report.instruction_matches
    assert report.modified == ()


def test_verify_pair_detects_prompt_tampering(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample)
    (pair.root / "prompt.txt").write_text("a different prompt\n")
    report = verify_pair(pair.root)
    assert not report.ok
    assert not report.prompt_matches
    assert any("prompt.txt" in problem for problem in report.problems)


def test_verify_pair_detects_a_tampered_manifest(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample)
    payload = json.loads((pair.root / "manifest.json").read_text())
    del payload["arms"]["treatment"]["check.py"]
    (pair.root / "manifest.json").write_text(json.dumps(payload))
    report = verify_pair(pair.root)
    assert not report.ok
    assert not report.arms_equivalent
    assert any("manifest records arms" in problem for problem in report.problems)


def test_verify_pair_reports_post_run_changes_and_strict_mode_flags_them(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample)
    (pair.control / "extra.txt").write_text("control only\n")
    lenient = verify_pair(pair.root)
    assert lenient.ok
    assert "control/extra.txt (added)" in lenient.modified
    strict = verify_pair(pair.root, strict=True)
    assert not strict.ok
    assert any("strict mode" in problem for problem in strict.problems)


def test_verify_pair_detects_changed_instruction(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample)
    (pair.treatment / ".agent/INSTRUCTIONS.md").write_text("something else\n")
    report = verify_pair(pair.root)
    assert not report.ok
    assert not report.instruction_matches


def test_verify_pair_rejects_symlinks(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample)
    (pair.control / "link.py").symlink_to(pair.control / "app.py")
    report = verify_pair(pair.root)
    assert not report.ok
    assert any("symlink" in problem for problem in report.problems)


def test_verify_pair_reports_generated_output_as_informational(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample)
    (pair.treatment / "out.json").write_text("{}\n")
    report = verify_pair(pair.root)
    assert report.ok
    assert "treatment/out.json (added)" in report.modified


def test_verify_pair_without_a_manifest(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    report = verify_pair(empty)
    assert not report.ok
    assert report.problems and "manifest" in report.problems[0]


def test_load_pair_round_trips(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample)
    restored = load_pair(pair.root)
    assert restored.manifest == pair.manifest


# --------------------------------------------------------------------------- #
# restore_baseline
# --------------------------------------------------------------------------- #


def test_restore_baseline_keeps_the_submitted_tests(tmp_path: Path, sample: Path) -> None:
    pair = submit_pair(tmp_path, sample, "import unittest\n")
    mutated = tmp_path / "mutant"
    import shutil

    shutil.copytree(pair.treatment, mutated)
    restored = restore_baseline(mutated, pair.control)
    assert "app.py" in restored
    assert "check.py" in restored
    assert (mutated / "app.py").read_text() == (pair.control / "app.py").read_text()
    assert (mutated / "tests" / "test_invoice.py").exists()


def test_restore_baseline_honours_skip_patterns(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample)
    restored = restore_baseline(pair.treatment, pair.control, skip=("tests/*",))
    assert "tests/__init__.py" not in restored


def test_restore_baseline_reports_nothing_when_everything_is_kept(tmp_path: Path, sample: Path) -> None:
    pair = make_pair(tmp_path, sample)
    assert restore_baseline(pair.treatment, pair.control, keep=("*",)) == ()


# --------------------------------------------------------------------------- #
# verify_controls
# --------------------------------------------------------------------------- #


def test_controls_pass_for_a_test_that_detects_the_defect(tmp_path: Path, sample: Path) -> None:
    from agent_behavior_eval.paired_arm import SAMPLE_REGRESSION_TEST

    pair = submit_pair(tmp_path, sample, SAMPLE_REGRESSION_TEST)
    report = verify_controls(pair, plan(pair))
    names = [check.name for check in report.checks]
    assert names == [
        "positive_control_checker_rejects_baseline",
        "positive_control_checker_accepts_reference_repair",
        "submitted_outcome_accepted",
        "submitted_suite_passes_on_treatment",
        "negative_control_tests_fail_on_unpatched_baseline",
    ]
    assert report.passed, report.summary()


def test_controls_reject_a_vacuous_test(tmp_path: Path, sample: Path) -> None:
    pair = submit_pair(tmp_path, sample, VACUOUS_TEST)
    report = verify_controls(pair, plan(pair))
    assert not report.passed
    failed = {check.name for check in report.failures()}
    assert failed == {"negative_control_tests_fail_on_unpatched_baseline"}
    detail = next(c.detail for c in report.checks if c.name.startswith("negative"))
    assert "PASSED on the unpatched baseline" in detail


def test_controls_reject_a_suite_that_does_not_compile(tmp_path: Path, sample: Path) -> None:
    pair = submit_pair(tmp_path, sample, "def broken(:\n")
    report = verify_controls(pair, plan(pair))
    assert not report.passed
    failed = {check.name for check in report.failures()}
    assert "submitted_suite_passes_on_treatment" in failed


def test_controls_record_an_unverified_acceptance_branch_as_failed(tmp_path: Path, sample: Path) -> None:
    from agent_behavior_eval.paired_arm import SAMPLE_REGRESSION_TEST

    pair = submit_pair(tmp_path, sample, SAMPLE_REGRESSION_TEST)
    blind = ControlPlan(
        check=(sys.executable, "-B", "check.py"),
        tests=(sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"),
        reference_repair=None,
    )
    report = verify_controls(pair, blind)
    assert not report.passed
    check = next(c for c in report.checks if c.name == "positive_control_checker_accepts_reference_repair")
    assert not check.passed
    assert "unverified" in check.detail


def test_controls_reject_a_repair_that_does_not_fix_anything(tmp_path: Path, sample: Path) -> None:
    from agent_behavior_eval.paired_arm import SAMPLE_REGRESSION_TEST

    pair = submit_pair(tmp_path, sample, SAMPLE_REGRESSION_TEST)
    noop = ControlPlan(
        check=(sys.executable, "-B", "check.py"),
        tests=(sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"),
        reference_repair=lambda workspace: (workspace / "untouched.txt").write_text("no change"),
    )
    report = verify_controls(pair, noop)
    assert not report.passed
    check = next(c for c in report.checks if c.name == "positive_control_checker_accepts_reference_repair")
    assert not check.passed
    assert "rejected the reference repair" in check.detail


def test_controls_surface_a_repair_that_raises(tmp_path: Path, sample: Path) -> None:
    from agent_behavior_eval.paired_arm import SAMPLE_REGRESSION_TEST

    pair = submit_pair(tmp_path, sample, SAMPLE_REGRESSION_TEST)
    broken = ControlPlan(
        check=(sys.executable, "-B", "check.py"),
        tests=(sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"),
        reference_repair=lambda workspace: (_ for _ in ()).throw(RuntimeError("patch failed")),
    )
    report = verify_controls(pair, broken)
    check = next(c for c in report.checks if c.name == "positive_control_checker_accepts_reference_repair")
    assert not check.passed
    assert "patch failed" in check.detail


def test_controls_fail_when_the_checker_accepts_the_baseline(tmp_path: Path, sample: Path) -> None:
    from agent_behavior_eval.paired_arm import SAMPLE_REGRESSION_TEST

    pair = submit_pair(tmp_path, sample, SAMPLE_REGRESSION_TEST)
    rubber_stamp = ControlPlan(
        check=(sys.executable, "-B", "-c", "print('PASS: everything is fine')"),
        tests=(sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"),
        reference_repair=lambda workspace: None,
    )
    report = verify_controls(pair, rubber_stamp)
    check = next(c for c in report.checks if c.name == "positive_control_checker_rejects_baseline")
    assert not check.passed
    assert "cannot detect the defect" in check.detail


def test_control_plan_requires_both_commands_and_a_positive_timeout() -> None:
    with pytest.raises(ValueError):
        ControlPlan(check=(), tests=("x",))
    with pytest.raises(ValueError):
        ControlPlan(check=("x",), tests=())
    with pytest.raises(ValueError):
        ControlPlan(check=("x",), tests=("y",), timeout=0)


def test_control_report_serialises(tmp_path: Path, sample: Path) -> None:
    from agent_behavior_eval.paired_arm import SAMPLE_REGRESSION_TEST

    pair = submit_pair(tmp_path, sample, SAMPLE_REGRESSION_TEST)
    payload = verify_controls(pair, plan(pair)).to_dict()
    assert payload["passed"] is True
    assert {entry["kind"] for entry in payload["checks"]} == {"positive", "sanity", "negative"}
    assert all("returncode" in entry for entry in payload["checks"])


# --------------------------------------------------------------------------- #
# run_command
# --------------------------------------------------------------------------- #


def test_run_command_captures_output_and_exit_code(tmp_path: Path) -> None:
    result = run_command(tmp_path, (sys.executable, "-c", "import sys; print('out'); sys.exit(3)"))
    assert result.returncode == 3
    assert result.stdout.strip() == "out"
    assert not result.timed_out
    assert result.tail(2) == "out"


def test_run_command_times_out_without_hanging(tmp_path: Path) -> None:
    result = run_command(tmp_path, (sys.executable, "-c", "import time; time.sleep(5)"), timeout=0.2)
    assert result.timed_out
    assert result.returncode == 124
    assert "timed out" in result.stderr


def test_run_command_reports_a_missing_binary(tmp_path: Path) -> None:
    result = run_command(tmp_path, ("definitely-not-a-real-binary-xyz",))
    assert result.returncode == 127
    assert result.stderr


def test_run_command_requires_a_command(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run_command(tmp_path, ())

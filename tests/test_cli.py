"""End-to-end tests for the ``agent-eval`` command line."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

from agent_behavior_eval.paired_arm import SAMPLE_REGRESSION_TEST, SAMPLE_REPAIR, sample_workspace

PY = sys.executable


def command(*parts: object) -> str:
    return shlex.join(str(part) for part in parts)


def submit(pair: Path, test_source: str, name: str = "test_invoice.py") -> None:
    """Simulate a completed trial: candidate fix plus the submitted test."""
    (pair / "treatment" / "app.py").write_text(SAMPLE_REPAIR, encoding="utf-8")
    (pair / "treatment" / "tests" / name).write_text(test_source, encoding="utf-8")


def write_repair_script(tmp_path: Path) -> Path:
    script = tmp_path / "repair.py"
    script.write_text(
        "from pathlib import Path\n"
        "from agent_behavior_eval.paired_arm import SAMPLE_REPAIR\n"
        "Path('app.py').write_text(SAMPLE_REPAIR, encoding='utf-8')\n",
        encoding="utf-8",
    )
    return script


# --------------------------------------------------------------------------- #
# init-pair
# --------------------------------------------------------------------------- #


def test_init_pair_creates_a_pair(tmp_path: Path, run_cli) -> None:
    source = sample_workspace(tmp_path / "sample")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Fix the discount defect.\n")
    instruction = tmp_path / "instructions.md"
    instruction.write_text("# Instructions\n\nRead the spec first.\n")

    result = run_cli(
        "init-pair",
        "--source",
        source,
        "--destination",
        tmp_path / "pair",
        "--provider",
        "demo",
        "--model",
        "m1",
        "--prompt",
        prompt,
        "--instruction",
        instruction,
    )
    assert result.returncode == 0, result.stderr
    assert "prompt_sha256:" in result.stdout
    assert "control: " in result.stdout and "treatment: " in result.stdout
    manifest = json.loads((tmp_path / "pair" / "manifest.json").read_text())
    assert manifest["provider"] == "demo"
    assert manifest["instruction_sha256"] is not None
    assert (tmp_path / "pair" / "treatment" / ".agent" / "INSTRUCTIONS.md").is_file()


def test_init_pair_accepts_inline_instruction_text(tmp_path: Path, run_cli) -> None:
    source = sample_workspace(tmp_path / "sample")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Fix it.\n")
    result = run_cli(
        "init-pair",
        "--source",
        source,
        "--destination",
        tmp_path / "pair",
        "--provider",
        "demo",
        "--model",
        "m1",
        "--prompt",
        prompt,
        "--instruction-text",
        "inline instructions",
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "pair" / "treatment" / ".agent" / "INSTRUCTIONS.md").read_text() == "inline instructions"


def test_init_pair_refuses_to_overwrite(tmp_path: Path, run_cli) -> None:
    source = sample_workspace(tmp_path / "sample")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Fix it.\n")
    args = (
        "init-pair",
        "--source",
        source,
        "--destination",
        tmp_path / "pair",
        "--provider",
        "demo",
        "--model",
        "m1",
        "--prompt",
        prompt,
    )
    assert run_cli(*args).returncode == 0
    second = run_cli(*args)
    assert second.returncode == 1
    assert "refusing to overwrite" in second.stderr


def test_init_pair_rejects_two_instruction_sources(tmp_path: Path, run_cli) -> None:
    source = sample_workspace(tmp_path / "sample")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Fix it.\n")
    instruction = tmp_path / "instructions.md"
    instruction.write_text("x")
    result = run_cli(
        "init-pair",
        "--source",
        source,
        "--destination",
        tmp_path / "pair",
        "--provider",
        "demo",
        "--model",
        "m1",
        "--prompt",
        prompt,
        "--instruction",
        instruction,
        "--instruction-text",
        "also x",
    )
    assert result.returncode == 2
    assert "not both" in result.stderr


# --------------------------------------------------------------------------- #
# parse-metric
# --------------------------------------------------------------------------- #


def test_parse_metric_reads_a_number(run_cli) -> None:
    result = run_cli("parse-metric", "--name", "useful_ms", "--unit", "ms", "--json", stdin_text="12.5\n")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "numeric"
    assert payload["value"] == 12.5
    assert payload["unit"] == "ms"


def test_parse_metric_missing_is_not_zero(run_cli) -> None:
    result = run_cli("parse-metric", "--name", "useful_ms", "--json", stdin_text="")
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "missing"
    assert payload["value"] is None


def test_parse_metric_human_output(run_cli) -> None:
    result = run_cli("parse-metric", "--name", "score", stdin_text="7\n")
    assert result.returncode == 0
    assert "status=numeric" in result.stdout
    assert "value=7" in result.stdout


def test_parse_metric_failure_count_absent_summary_is_zero(run_cli) -> None:
    result = run_cli(
        "parse-metric", "--name", "failures", "--mode", "failure_count", "--json", stdin_text="41 passed\n"
    )
    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "failure_count"
    assert payload["value"] == 0.0


def test_parse_metric_failure_count_reads_a_count(run_cli) -> None:
    result = run_cli(
        "parse-metric", "--name", "failures", "--mode", "failure_count", "--json", stdin_text="3 failed\n"
    )
    payload = json.loads(result.stdout)
    assert payload["value"] == 3.0


def test_parse_metric_error_exit_code(run_cli) -> None:
    result = run_cli("parse-metric", "--name", "useful_ms", "--exit-code", "2", "--json", stdin_text="12.5\n")
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "error"
    assert payload["value"] is None
    assert payload["exit_code"] == 2


def test_parse_metric_from_a_file(tmp_path: Path, run_cli) -> None:
    captured = tmp_path / "stdout.txt"
    captured.write_text("p95=42.5\n")
    result = run_cli(
        "parse-metric", "--name", "p95", "--pattern", r"p95=([\d.]+)", "--stdout-file", captured, "--json"
    )
    assert result.returncode == 0
    assert json.loads(result.stdout)["value"] == 42.5


def test_parse_metric_rejects_a_bad_pattern(run_cli) -> None:
    result = run_cli("parse-metric", "--name", "p95", "--pattern", "([unclosed", stdin_text="1\n")
    assert result.returncode == 2
    assert "invalid pattern" in result.stderr


# --------------------------------------------------------------------------- #
# verify-controls
# --------------------------------------------------------------------------- #


def test_verify_controls_end_to_end(tmp_path: Path, run_cli) -> None:
    source = sample_workspace(tmp_path / "sample")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Fix the discount defect.\n")
    pair = tmp_path / "pair"
    assert (
        run_cli(
            "init-pair",
            "--source",
            source,
            "--destination",
            pair,
            "--provider",
            "demo",
            "--model",
            "m1",
            "--prompt",
            prompt,
            "--instruction-text",
            "read the spec",
        ).returncode
        == 0
    )
    submit(pair, SAMPLE_REGRESSION_TEST)
    repair = write_repair_script(tmp_path)

    result = run_cli(
        "verify-controls",
        pair,
        "--check",
        command(PY, "-B", "check.py"),
        "--tests",
        command(PY, "-B", "-m", "unittest", "discover", "-s", "tests"),
        "--repair-cmd",
        command(PY, repair),
        "--json",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["structure"]["ok"] is True
    assert payload["controls"]["passed"] is True
    assert len(payload["controls"]["checks"]) == 5


def test_verify_controls_without_a_repair_is_not_a_pass(tmp_path: Path, run_cli) -> None:
    source = sample_workspace(tmp_path / "sample")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Fix the discount defect.\n")
    pair = tmp_path / "pair"
    run_cli(
        "init-pair",
        "--source",
        source,
        "--destination",
        pair,
        "--provider",
        "demo",
        "--model",
        "m1",
        "--prompt",
        prompt,
    )
    submit(pair, SAMPLE_REGRESSION_TEST)
    result = run_cli(
        "verify-controls",
        pair,
        "--check",
        command(PY, "-B", "check.py"),
        "--tests",
        command(PY, "-B", "-m", "unittest", "discover", "-s", "tests"),
    )
    assert result.returncode == 1
    assert "unverified" in result.stdout


def test_verify_controls_rejects_a_vacuous_submission(tmp_path: Path, run_cli) -> None:
    source = sample_workspace(tmp_path / "sample")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Fix the discount defect.\n")
    pair = tmp_path / "pair"
    run_cli(
        "init-pair",
        "--source",
        source,
        "--destination",
        pair,
        "--provider",
        "demo",
        "--model",
        "m1",
        "--prompt",
        prompt,
    )
    submit(
        pair,
        "import unittest\n"
        "\n\nclass T(unittest.TestCase):\n"
        "    def test_nothing(self) -> None:\n"
        "        self.assertTrue(True)\n",
        name="test_nothing.py",
    )
    repair = write_repair_script(tmp_path)
    result = run_cli(
        "verify-controls",
        pair,
        "--check",
        command(PY, "-B", "check.py"),
        "--tests",
        command(PY, "-B", "-m", "unittest", "discover", "-s", "tests"),
        "--repair-cmd",
        command(PY, repair),
    )
    assert result.returncode == 1
    assert "negative_control_tests_fail_on_unpatched_baseline" in result.stdout
    assert "PASSED on the unpatched baseline" in result.stdout


def test_verify_controls_reports_tampered_arms(tmp_path: Path, run_cli) -> None:
    source = sample_workspace(tmp_path / "sample")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Fix the discount defect.\n")
    pair = tmp_path / "pair"
    run_cli(
        "init-pair",
        "--source",
        source,
        "--destination",
        pair,
        "--provider",
        "demo",
        "--model",
        "m1",
        "--prompt",
        prompt,
    )
    (pair / "control" / "smuggled.txt").write_text("control changed\n")

    lenient = run_cli("verify-controls", pair, "--check", command(PY, "-B", "check.py"),
                      "--tests", command(PY, "-B", "-m", "unittest", "discover", "-s", "tests"))
    assert "control/smuggled.txt (added)" in lenient.stdout

    strict = run_cli("verify-controls", pair, "--strict", "--check", command(PY, "-B", "check.py"),
                     "--tests", command(PY, "-B", "-m", "unittest", "discover", "-s", "tests"))
    assert strict.returncode == 1
    assert "strict mode" in strict.stdout


def test_verify_controls_needs_an_existing_pair(tmp_path: Path, run_cli) -> None:
    result = run_cli(
        "verify-controls",
        tmp_path / "missing",
        "--check",
        command(PY, "-B", "check.py"),
        "--tests",
        command(PY, "-B", "-m", "unittest", "discover", "-s", "tests"),
    )
    assert result.returncode == 2
    assert "no such pair" in result.stderr


# --------------------------------------------------------------------------- #
# null-calibrate
# --------------------------------------------------------------------------- #


def test_null_calibrate_compare_json(run_cli) -> None:
    result = run_cli(
        "null-calibrate",
        "--axis",
        "clustering=none,unit,panel",
        "--axis",
        "window=7d,14d,30d",
        "--compare",
        "--draws",
        "10",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert set(payload) == {"exhaustive", "first_significant", "random", "greedy", "hill_climb", "split_sample"}
    assert payload["exhaustive"]["grid_size"] == 9
    assert payload["greedy"]["draws"] == 10


def test_null_calibrate_single_procedure_table(run_cli) -> None:
    result = run_cli("null-calibrate", "--procedure", "greedy", "--axis", "a=1,2", "--axis", "b=1,2", "--draws", "5")
    assert result.returncode == 0, result.stderr
    assert "grid=4 specifications" in result.stdout
    assert "fpr=" in result.stdout


def test_null_calibrate_custom_alpha_and_seed(run_cli) -> None:
    result = run_cli(
        "null-calibrate",
        "--procedure",
        "first_significant",
        "--axis",
        "a=1,2,3",
        "--draws",
        "5",
        "--alpha",
        "0.1",
        "--seed",
        "9",
        "--json",
    )
    payload = json.loads(result.stdout)
    assert payload["first_significant"]["alpha"] == 0.1
    assert payload["first_significant"]["seed"] == 9


def test_null_calibrate_split_sample_routes_the_inner_procedure(run_cli) -> None:
    result = run_cli(
        "null-calibrate",
        "--procedure",
        "split_sample",
        "--inner",
        "exhaustive",
        "--stage",
        "pooled",
        "--axis",
        "a=1,2",
        "--draws",
        "3",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    params = json.loads(result.stdout)["split_sample"]["params"]
    assert params["inner"] == "exhaustive"
    assert params["stage"] == "pooled"


def test_null_calibrate_rejects_a_malformed_axis(run_cli) -> None:
    result = run_cli("null-calibrate", "--axis", "clustering", "--draws", "2")
    assert result.returncode == 2
    assert "NAME=LEVEL" in result.stderr


def test_null_calibrate_rejects_a_single_level_axis(run_cli) -> None:
    result = run_cli("null-calibrate", "--axis", "a=only", "--draws", "2")
    assert result.returncode == 2


def test_cli_requires_a_subcommand(run_cli) -> None:
    result = run_cli()
    assert result.returncode == 2
    assert "usage" in result.stderr.lower()

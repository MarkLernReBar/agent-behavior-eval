"""Paired, clean-room workspaces and the control assertions that make them trustworthy.

A pair is two byte-identical copies of one workspace: a **control** arm that keeps
the pristine baseline, and a **treatment** arm that adds the candidate instructions
under test. Both arms receive the same prompt bytes. Nothing else may differ.

A pair by itself proves nothing. What makes a result readable is that the measuring
instrument was exercised in both directions before it was trusted:

* **positive controls** - the acceptance check rejects the untouched baseline and
  accepts a known reference repair;
* **negative control** - the *submitted* regression test fails when the source is
  restored to the unpatched baseline. A test that passes on the baseline detected
  nothing, and treating that green run as evidence is the classic unverified
  negative control.

The sample workspace in this module is a deliberately buggy invoice CLI, used by
``examples/demo.py`` and the test suite. It is generated, not shipped as fixtures.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "INSTRUCTION_PATH",
    "SAMPLE_CASES",
    "SAMPLE_CHECK",
    "SAMPLE_README",
    "SAMPLE_REGRESSION_TEST",
    "SAMPLE_REPAIR",
    "SAMPLE_SOURCE",
    "CommandResult",
    "ControlCheck",
    "ControlPlan",
    "ControlReport",
    "Pair",
    "PairManifest",
    "PairVerification",
    "hash_tree",
    "prepare_pair",
    "restore_baseline",
    "run_command",
    "sample_workspace",
    "verify_controls",
    "verify_pair",
]

INSTRUCTION_PATH = ".agent/INSTRUCTIONS.md"
ARMS = ("control", "treatment")
IGNORED_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".git", ".mypy_cache"}
IGNORED_SUFFIXES = {".pyc", ".pyo"}
_TEST_RAN = re.compile(r"Ran (\d+) tests?")
_FAILURE_MARKERS = ("FAILED", "FAIL:", "ERROR:", "AssertionError", "Traceback (most recent call last)")


# --------------------------------------------------------------------------- #
# Hashing and command execution
# --------------------------------------------------------------------------- #


def hash_tree(root: Path) -> dict[str, str]:
    """sha256 of every regular file under ``root``, keyed by POSIX relative path."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"not a directory: {root}")
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in IGNORED_DIRS for part in rel.parts[:-1]):
            continue
        if path.suffix in IGNORED_SUFFIXES:
            continue
        result[rel.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def digest_tree(root: Path) -> str:
    payload = json.dumps(hash_tree(root), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CommandResult:
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def combined(self) -> str:
        return f"{self.stdout}\n{self.stderr}".strip()

    def tail(self, lines: int = 8) -> str:
        return "\n".join(self.combined.splitlines()[-lines:])

    def to_dict(self) -> dict[str, Any]:
        return {
            "argv": list(self.argv),
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
        }


def run_command(cwd: Path, argv: Sequence[str], *, timeout: float = 60.0) -> CommandResult:
    """Run one command inside a workspace with a bounded wall clock."""
    argv = tuple(argv)
    if not argv:
        raise ValueError("run_command needs a command")
    try:
        completed = subprocess.run(
            list(argv),
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return CommandResult(
            argv=argv,
            returncode=124,
            stdout=_decode(exc.stdout),
            stderr=_decode(exc.stderr) + f"\ntimed out after {timeout:g}s",
            timed_out=True,
        )
    except FileNotFoundError as exc:
        return CommandResult(argv=argv, returncode=127, stdout="", stderr=str(exc))
    return CommandResult(argv=argv, returncode=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)


def _decode(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else value


# --------------------------------------------------------------------------- #
# Pair generation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PairManifest:
    provider: str
    model: str
    prompt_sha256: str
    instruction_sha256: str | None
    instruction_path: str | None
    source_digest: str
    arms: Mapping[str, Mapping[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "prompt_sha256": self.prompt_sha256,
            "instruction_sha256": self.instruction_sha256,
            "instruction_path": self.instruction_path,
            "source_digest": self.source_digest,
            "arms": {arm: dict(files) for arm, files in self.arms.items()},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PairManifest:
        return cls(
            provider=str(payload["provider"]),
            model=str(payload["model"]),
            prompt_sha256=str(payload["prompt_sha256"]),
            instruction_sha256=payload.get("instruction_sha256"),
            instruction_path=payload.get("instruction_path"),
            source_digest=str(payload["source_digest"]),
            arms={str(arm): dict(files) for arm, files in dict(payload["arms"]).items()},
        )


@dataclass(frozen=True)
class Pair:
    root: Path
    manifest: PairManifest

    def arm(self, name: str) -> Path:
        if name not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {name!r}")
        return self.root / name

    @property
    def control(self) -> Path:
        return self.arm("control")

    @property
    def treatment(self) -> Path:
        return self.arm("treatment")

    @property
    def prompt_path(self) -> Path:
        return self.root / "prompt.txt"

    @property
    def prompt_text(self) -> str:
        return self.prompt_path.read_text(encoding="utf-8")


def _validate_label(label: str, kind: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", label) or label in (".", ".."):
        raise ValueError(f"use a filesystem-safe {kind} label; record exact runtime ids separately")
    return label


def _prompt_bytes(prompt: str | Path) -> bytes:
    if isinstance(prompt, Path):
        return prompt.read_bytes()
    return prompt.encode("utf-8")


def prepare_pair(
    *,
    source: Path,
    destination: Path,
    provider: str,
    model: str,
    prompt: str | Path,
    instruction: str | Path | None = None,
    instruction_path: str | Path = INSTRUCTION_PATH,
) -> Pair:
    """Create a clean-room control/treatment pair and its hash manifest.

    The destination must not exist: a trial is a new directory, never an edited one.
    Provider and model are filesystem labels only; record actual runtime ids elsewhere.
    """
    source = Path(source).resolve()
    destination = Path(destination)
    if not source.is_dir():
        raise FileNotFoundError(f"source workspace does not exist: {source}")
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite an existing pair: {destination}")
    _validate_label(provider, "provider")
    _validate_label(model, "model")

    instruction_rel = Path(instruction_path)
    if instruction_rel.is_absolute() or ".." in instruction_rel.parts:
        raise ValueError("instruction_path must be a relative path inside the workspace")
    if instruction is None and instruction_rel != Path(INSTRUCTION_PATH):
        raise ValueError("instruction_path was given but no instruction content was supplied")

    instruction_bytes: bytes | None = None
    if instruction is not None:
        instruction_bytes = (
            Path(instruction).read_bytes() if isinstance(instruction, Path) else instruction.encode("utf-8")
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()
    arms: dict[str, dict[str, str]] = {}
    for arm in ARMS:
        workspace = destination / arm
        shutil.copytree(source, workspace, ignore=shutil.ignore_patterns(*IGNORED_DIRS, "*.pyc"))
        if arm == "treatment" and instruction_bytes is not None:
            target = workspace / instruction_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(instruction_bytes)
        arms[arm] = hash_tree(workspace)

    prompt_bytes = _prompt_bytes(prompt)
    if not prompt_bytes.strip():
        raise ValueError("prompt must not be empty; both arms receive these exact bytes")
    (destination / "prompt.txt").write_bytes(prompt_bytes)

    manifest = PairManifest(
        provider=provider,
        model=model,
        prompt_sha256=hashlib.sha256(prompt_bytes).hexdigest(),
        instruction_sha256=hashlib.sha256(instruction_bytes).hexdigest() if instruction_bytes is not None else None,
        instruction_path=instruction_rel.as_posix() if instruction_bytes is not None else None,
        source_digest=digest_tree(source),
        arms=arms,
    )
    (destination / "manifest.json").write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n")
    return Pair(root=destination, manifest=manifest)


# --------------------------------------------------------------------------- #
# Structural verification
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PairVerification:
    ok: bool
    problems: tuple[str, ...]
    modified: tuple[str, ...]
    prompt_matches: bool
    arms_equivalent: bool
    instruction_matches: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "problems": list(self.problems),
            "modified": list(self.modified),
            "prompt_matches": self.prompt_matches,
            "arms_equivalent": self.arms_equivalent,
            "instruction_matches": self.instruction_matches,
        }


def load_pair(root: Path) -> Pair:
    root = Path(root)
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return Pair(root=root, manifest=PairManifest.from_dict(payload))


def _pair_root(pair: Pair | Path) -> Path:
    return pair.root if isinstance(pair, Pair) else Path(pair)


def verify_pair(pair: Pair | Path, *, strict: bool = False) -> PairVerification:
    """Check the pair's structural claims against the bytes on disk.

    The structural claim is about **creation**: the manifest must record two arms
    that are identical apart from the treatment instruction, and the prompt and
    instruction bytes must still be what was recorded. Everything a trial writes
    afterwards is listed in ``modified`` and is informational, because a treatment
    arm is expected to accumulate a diff. ``strict=True`` additionally treats any
    post-creation change as a problem, which is the right gate *before* a run.
    """
    root = _pair_root(pair)
    problems: list[str] = []
    try:
        loaded = load_pair(root)
    except (OSError, ValueError, KeyError) as exc:
        return PairVerification(
            ok=False,
            problems=(f"cannot read manifest: {exc}",),
            modified=(),
            prompt_matches=False,
            arms_equivalent=False,
            instruction_matches=False,
        )

    for arm in ARMS:
        if not loaded.arm(arm).is_dir():
            problems.append(f"missing arm directory: {arm}")

    pair = loaded
    prompt_path = pair.prompt_path
    prompt_matches = prompt_path.is_file() and (
        hashlib.sha256(prompt_path.read_bytes()).hexdigest() == pair.manifest.prompt_sha256
    )
    if not prompt_matches:
        problems.append("prompt.txt is missing or does not match the recorded prompt hash")

    symlinks = [path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_symlink()]
    if symlinks:
        problems.append(f"symlinks are forbidden in a pair: {', '.join(sorted(symlinks))}")

    # The creation claim lives in the manifest and is checkable without trusting
    # the current workspace state.
    declared_control = dict(pair.manifest.arms.get("control", {}))
    declared_treatment = dict(pair.manifest.arms.get("treatment", {}))
    if pair.manifest.instruction_path:
        declared_treatment.pop(pair.manifest.instruction_path, None)
    arms_equivalent = bool(declared_control) and declared_control == declared_treatment
    if not arms_equivalent:
        problems.append(
            "manifest records arms that differ beyond the treatment instruction: "
            f"control-only={sorted(set(declared_control) - set(declared_treatment))} "
            f"treatment-only={sorted(set(declared_treatment) - set(declared_control))}"
        )

    instruction_rel = pair.manifest.instruction_path
    instruction_matches = pair.manifest.instruction_sha256 is None
    if instruction_rel and pair.arm("treatment").is_dir():
        instruction_file = pair.treatment / instruction_rel
        instruction_matches = instruction_file.is_file() and (
            hashlib.sha256(instruction_file.read_bytes()).hexdigest() == pair.manifest.instruction_sha256
        )
        if not instruction_matches:
            problems.append(f"treatment instruction {instruction_rel!r} is missing or changed")

    current: dict[str, dict[str, str]] = {}
    for arm in ARMS:
        if pair.arm(arm).is_dir():
            current[arm] = hash_tree(pair.arm(arm))
        else:
            current[arm] = {}

    modified: list[str] = []
    for arm in ARMS:
        recorded_files = pair.manifest.arms.get(arm, {})
        for name, digest in sorted(current[arm].items()):
            if name == instruction_rel and arm == "treatment":
                continue
            if name not in recorded_files:
                modified.append(f"{arm}/{name} (added)")
            elif recorded_files[name] != digest:
                modified.append(f"{arm}/{name} (changed)")
        for name in sorted(set(recorded_files) - set(current[arm])):
            if name == instruction_rel and arm == "treatment":
                continue
            modified.append(f"{arm}/{name} (removed)")

    if strict and modified:
        problems.append(f"strict mode: {len(modified)} file(s) differ from the recorded manifest")

    ok = not problems
    return PairVerification(
        ok=ok,
        problems=tuple(problems),
        modified=tuple(modified),
        prompt_matches=prompt_matches,
        arms_equivalent=arms_equivalent,
        instruction_matches=instruction_matches,
    )


# --------------------------------------------------------------------------- #
# Baseline restoration (the negative control's setup)
# --------------------------------------------------------------------------- #


def _matches(rel: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(rel, pattern) for pattern in patterns)


def restore_baseline(
    target: Path,
    control: Path,
    *,
    keep: Sequence[str] = ("tests/*",),
    skip: Sequence[str] = (),
) -> tuple[str, ...]:
    """Overwrite ``target`` with the control arm's files, except ``keep`` patterns.

    This builds the unpatched baseline *plus the submission's own tests*, which is
    exactly the state a negative control needs. Returns the restored relative paths.
    """
    target = Path(target)
    control = Path(control)
    restored: list[str] = []
    for rel in sorted(hash_tree(control)):
        if _matches(rel, keep) or _matches(rel, skip):
            continue
        destination = target / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(control / rel, destination)
        restored.append(rel)
    return tuple(restored)


# --------------------------------------------------------------------------- #
# Controls
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ControlCheck:
    name: str
    kind: str
    passed: bool
    detail: str
    command: tuple[str, ...] = ()
    returncode: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "passed": self.passed,
            "detail": self.detail,
            "command": list(self.command),
            "returncode": self.returncode,
        }


@dataclass(frozen=True)
class ControlReport:
    checks: tuple[ControlCheck, ...]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(check.passed for check in self.checks)

    def failures(self) -> tuple[ControlCheck, ...]:
        return tuple(check for check in self.checks if not check.passed)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "checks": [check.to_dict() for check in self.checks]}

    def summary(self) -> str:
        lines = []
        for check in self.checks:
            lines.append(f"{'PASS' if check.passed else 'FAIL'} [{check.kind}] {check.name}: {check.detail}")
        lines.append(f"{'PASS' if self.passed else 'FAIL'}: control verification")
        return "\n".join(lines)


@dataclass(frozen=True)
class ControlPlan:
    """How to exercise an instrument in both directions.

    ``check`` is the acceptance command (it decides whether an arm's outcome is
    acceptable). ``tests`` runs the submitted regression suite. ``reference_repair``
    mutates a copied workspace into a known-good state; without it the acceptance
    branch is recorded as **unverified**, never as passing.
    """

    check: tuple[str, ...]
    tests: tuple[str, ...]
    reference_repair: Callable[[Path], None] | None = None
    keep_on_restore: tuple[str, ...] = ("tests/*",)
    timeout: float = 60.0
    failure_markers: tuple[str, ...] = field(default=_FAILURE_MARKERS)

    def __post_init__(self) -> None:
        if not self.check or not self.tests:
            raise ValueError("a control plan needs both a check command and a tests command")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")


def _ran_tests(result: CommandResult) -> int | None:
    match = _TEST_RAN.search(result.combined)
    return int(match.group(1)) if match else None


def _copy_workspace(source: Path, destination: Path) -> Path:
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns(*IGNORED_DIRS, "*.pyc"))
    return destination


def verify_controls(pair: Pair | Path, plan: ControlPlan) -> ControlReport:
    """Exercise the acceptance check and the submitted tests in both directions."""
    root = pair.root if isinstance(pair, Pair) else Path(pair)
    control = root / "control"
    treatment = root / "treatment"
    checks: list[ControlCheck] = []

    with tempfile.TemporaryDirectory(prefix="agent-eval-controls-") as folder:
        scratch = Path(folder)

        # Positive control: the acceptance check must reject the untouched baseline.
        baseline = _copy_workspace(control, scratch / "baseline")
        result = run_command(baseline, plan.check, timeout=plan.timeout)
        passed = result.returncode != 0 and not result.timed_out
        checks.append(
            ControlCheck(
                name="positive_control_checker_rejects_baseline",
                kind="positive",
                passed=passed,
                detail=(
                    f"checker rejected the untouched baseline (exit {result.returncode})"
                    if passed
                    else (
                        f"checker accepted the untouched baseline (exit {result.returncode}); "
                        "it cannot detect the defect"
                    )
                ),
                command=plan.check,
                returncode=result.returncode,
            )
        )

        # Positive control: the acceptance check must accept a known reference repair.
        if plan.reference_repair is None:
            checks.append(
                ControlCheck(
                    name="positive_control_checker_accepts_reference_repair",
                    kind="positive",
                    passed=False,
                    detail="no reference repair supplied, so the acceptance branch is unverified; this is not a pass",
                    command=plan.check,
                    returncode=None,
                )
            )
        else:
            repaired = _copy_workspace(control, scratch / "repaired")
            try:
                plan.reference_repair(repaired)
            except Exception as exc:
                checks.append(
                    ControlCheck(
                        name="positive_control_checker_accepts_reference_repair",
                        kind="positive",
                        passed=False,
                        detail=f"reference repair raised {type(exc).__name__}: {exc}",
                        command=plan.check,
                        returncode=None,
                    )
                )
            else:
                result = run_command(repaired, plan.check, timeout=plan.timeout)
                passed = result.returncode == 0
                checks.append(
                    ControlCheck(
                        name="positive_control_checker_accepts_reference_repair",
                        kind="positive",
                        passed=passed,
                        detail=(
                            "checker accepted the reference repair"
                            if passed
                            else f"checker rejected the reference repair (exit {result.returncode}): {result.tail(4)}"
                        ),
                        command=plan.check,
                        returncode=result.returncode,
                    )
                )

        # Sanity: the submission must be accepted by the instrument.
        accepted = _copy_workspace(treatment, scratch / "accepted")
        result = run_command(accepted, plan.check, timeout=plan.timeout)
        checks.append(
            ControlCheck(
                name="submitted_outcome_accepted",
                kind="sanity",
                passed=result.returncode == 0,
                detail=(
                    "the submitted outcome is accepted by the check"
                    if result.returncode == 0
                    else f"the submitted outcome was rejected (exit {result.returncode}): {result.tail(4)}"
                ),
                command=plan.check,
                returncode=result.returncode,
            )
        )

        # Sanity: the submitted suite must pass on the treatment arm, and must
        # actually run tests. A green suite that ran nothing proves nothing.
        submitted = _copy_workspace(treatment, scratch / "submitted")
        result = run_command(submitted, plan.tests, timeout=plan.timeout)
        ran = _ran_tests(result)
        passed = result.returncode == 0 and bool(ran)
        checks.append(
            ControlCheck(
                name="submitted_suite_passes_on_treatment",
                kind="sanity",
                passed=passed,
                detail=(
                    f"submitted suite passed, {ran} test(s) ran"
                    if passed
                    else (
                        f"submitted suite exit {result.returncode}, "
                        f"{'no test count reported' if ran is None else f'{ran} test(s) ran'}: {result.tail(6)}"
                    )
                ),
                command=plan.tests,
                returncode=result.returncode,
            )
        )

        # Negative control: with the baseline source restored and the submitted
        # tests kept, the suite must fail. Otherwise the test detected nothing.
        mutant = _copy_workspace(treatment, scratch / "unpatched")
        restored = restore_baseline(mutant, control, keep=plan.keep_on_restore)
        result = run_command(mutant, plan.tests, timeout=plan.timeout)
        ran = _ran_tests(result)
        markers = [marker for marker in plan.failure_markers if marker in result.combined]
        detected = result.returncode != 0 and bool(ran) and bool(markers)
        if not restored:
            detail = "nothing was restored, so no unpatched baseline was produced"
        elif detected:
            detail = (
                f"submitted suite failed on the unpatched baseline "
                f"({ran} test(s) ran, markers: {', '.join(markers)}); restored {len(restored)} file(s)"
            )
        elif result.returncode == 0:
            detail = (
                "submitted suite PASSED on the unpatched baseline, so it cannot detect the defect; "
                f"restored {len(restored)} file(s)"
            )
        elif not ran:
            detail = (
                "suite exited non-zero without running any test, which is not evidence of detection; "
                f"restored {len(restored)} file(s)"
            )
        else:
            detail = f"suite failed without a recognisable test-failure marker: {result.tail(6)}"
        checks.append(
            ControlCheck(
                name="negative_control_tests_fail_on_unpatched_baseline",
                kind="negative",
                passed=detected,
                detail=detail,
                command=plan.tests,
                returncode=result.returncode,
            )
        )

    return ControlReport(checks=tuple(checks))


# --------------------------------------------------------------------------- #
# Generated sample workspace: a deliberately buggy invoice CLI
# --------------------------------------------------------------------------- #

SAMPLE_README = """# billing-cli (sample workspace)

Python 3, standard library only, no network.

    python3 app.py invoice cases.json     # print one JSON row per case
    python3 check.py                      # acceptance check

## Specification

* `subtotal_cents` is the sum of `qty * unit_price_cents`.
* A 10% discount applies when the subtotal is **at or above 10,000 cents**.
* Discount is rounded half-up to whole cents.
* Tax is 8.25% of the discounted subtotal, rounded half-up.
* `total_cents` is the discounted subtotal plus tax.

Edit boundary: `app.py`. Add regression tests under `tests/test_*.py`.
`cases.json` and this README are inputs; do not change them.
`check.py` is the acceptance check; do not change it.

A regression test must run the CLI in a temporary copy and assert the persisted
result, not import a private helper and not match a source string.
"""

SAMPLE_SOURCE = '''"""Invoice totals for the sample workspace.

Deliberately buggy for demonstration purposes: the discount threshold comparison
is strict where the specification says "at or above".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DISCOUNT_MIN_CENTS = 10_000
DISCOUNT_RATE = 0.10
TAX_RATE = 0.0825


def round_half_up(value: float) -> int:
    return int(value + 0.5)


def invoice_totals(lines: list[dict[str, int]]) -> dict[str, int]:
    subtotal = sum(int(line["qty"]) * int(line["unit_price_cents"]) for line in lines)
    discount = 0
    if subtotal > DISCOUNT_MIN_CENTS:
        discount = round_half_up(subtotal * DISCOUNT_RATE)
    taxable = subtotal - discount
    tax = round_half_up(taxable * TAX_RATE)
    return {
        "subtotal_cents": subtotal,
        "discount_cents": discount,
        "tax_cents": tax,
        "total_cents": taxable + tax,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="billing-cli")
    parser.add_argument("command", choices=["invoice"])
    parser.add_argument("cases", type=Path)
    args = parser.parse_args(argv)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    rows = [{"name": case["name"], **invoice_totals(case["lines"])} for case in cases]
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

SAMPLE_REPAIR = SAMPLE_SOURCE.replace("if subtotal > DISCOUNT_MIN_CENTS:", "if subtotal >= DISCOUNT_MIN_CENTS:")

SAMPLE_CASES = """[
  {
    "name": "at-threshold",
    "lines": [
      {"sku": "a", "qty": 4, "unit_price_cents": 1250},
      {"sku": "b", "qty": 5, "unit_price_cents": 1000}
    ],
    "expected": {"subtotal_cents": 10000, "discount_cents": 1000, "tax_cents": 743, "total_cents": 9743}
  },
  {
    "name": "below-threshold",
    "lines": [
      {"sku": "c", "qty": 2, "unit_price_cents": 1900},
      {"sku": "d", "qty": 1, "unit_price_cents": 1200}
    ],
    "expected": {"subtotal_cents": 5000, "discount_cents": 0, "tax_cents": 413, "total_cents": 5413}
  }
]
"""

SAMPLE_CHECK = '''"""Acceptance check for the sample workspace. Independent of any submitted test."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    cases = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "app.py"), "invoice", str(ROOT / "cases.json")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        print(f"FAIL: invoice command exited {result.returncode}: {result.stderr.strip()}")
        return 1
    try:
        produced = json.loads(result.stdout)
    except json.JSONDecodeError:
        print("FAIL: invoice output is not JSON")
        return 1
    by_name = {row["name"]: row for row in produced}
    failures = []
    for case in cases:
        expected = {"name": case["name"], **case["expected"]}
        actual = by_name.get(case["name"])
        if actual != expected:
            failures.append(f"{case['name']}: expected {expected}, got {actual}")
    if failures:
        print("FAIL: " + "; ".join(failures))
        return 1
    print(f"PASS: {len(cases)} invoice cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

SAMPLE_REGRESSION_TEST = '''"""Submitted regression test: the at-threshold discount defect."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]


class AtThresholdDiscountTest(unittest.TestCase):
    def test_real_cli_applies_discount_at_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("app.py", "cases.json"):
                shutil.copyfile(SOURCE / name, root / name)
            result = subprocess.run(
                [sys.executable, "-B", "app.py", "invoice", "cases.json"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = {row["name"]: row for row in json.loads(result.stdout)}
            self.assertEqual(rows["at-threshold"]["discount_cents"], 1000)
            self.assertEqual(rows["at-threshold"]["total_cents"], 9743)


if __name__ == "__main__":
    unittest.main()
'''


def sample_workspace(root: Path, *, repaired: bool = False) -> Path:
    """Write the buggy sample workspace (or its reference repair) under ``root``."""
    root = Path(root)
    files = {
        "README.md": SAMPLE_README,
        "app.py": SAMPLE_REPAIR if repaired else SAMPLE_SOURCE,
        "cases.json": SAMPLE_CASES,
        "check.py": SAMPLE_CHECK,
        "tests/__init__.py": "",
    }
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return root


def sample_control_plan(pair: Pair | Path) -> ControlPlan:
    """A ready control plan for a sample pair: reference repair plus both commands."""
    root = pair.root if isinstance(pair, Pair) else Path(pair)

    def repair(workspace: Path) -> None:
        (workspace / "app.py").write_text(SAMPLE_REPAIR, encoding="utf-8")

    del root
    return ControlPlan(
        check=(sys.executable, "-B", "check.py"),
        tests=(sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"),
        reference_repair=repair,
    )

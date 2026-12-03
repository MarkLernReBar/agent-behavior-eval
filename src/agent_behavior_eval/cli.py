"""Command line surface: ``agent-eval``.

Four commands, each of which can be used on its own:

    agent-eval init-pair        build a clean-room control/treatment pair
    agent-eval verify-controls  exercise the instrument in both directions
    agent-eval parse-metric     read one check's output under a strict contract
    agent-eval null-calibrate   measure a search procedure's false-positive rate

Exit codes are part of the contract: a missing or errored measurement is a
non-zero exit, because a metric that was never produced must not look like success.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .experiment_contract import Direction, MeasurementError, MetricContract, Mode, parse_stdout
from .paired_arm import (
    INSTRUCTION_PATH,
    ControlPlan,
    prepare_pair,
    run_command,
    verify_controls,
    verify_pair,
)
from .search_procedures import (
    Axis,
    Exhaustive,
    FirstSignificant,
    Greedy,
    HillClimb,
    RandomSearch,
    SpecificationGrid,
    SplitSample,
    all_procedures,
    calibrate,
    compare,
    default_grid,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-eval", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init-pair", help="build a clean-room control/treatment pair")
    init.add_argument("--source", type=Path, required=True, help="pristine workspace to copy")
    init.add_argument("--destination", type=Path, required=True, help="new pair directory (must not exist)")
    init.add_argument("--provider", required=True, help="filesystem label only; record runtime ids elsewhere")
    init.add_argument("--model", required=True, help="filesystem label only")
    init.add_argument("--prompt", type=Path, required=True, help="prompt file; both arms receive its exact bytes")
    init.add_argument("--instruction", type=Path, help="candidate instruction file for the treatment arm")
    init.add_argument("--instruction-text", help="candidate instruction text for the treatment arm")
    init.add_argument(
        "--instruction-path",
        default=INSTRUCTION_PATH,
        help=f"where treatment stores it (default {INSTRUCTION_PATH})",
    )
    init.set_defaults(handler=_cmd_init_pair)

    controls = sub.add_parser("verify-controls", help="verify a pair's structure and its controls")
    controls.add_argument("pair", type=Path)
    controls.add_argument("--check", required=True, help="acceptance command, e.g. 'python3 check.py'")
    controls.add_argument("--tests", required=True, help="submitted test command, e.g. 'python3 -m pytest -q'")
    controls.add_argument("--repair-cmd", help="command that applies a known reference repair in a copied workspace")
    controls.add_argument("--timeout", type=float, default=60.0)
    controls.add_argument("--strict", action="store_true", help="treat any post-creation workspace change as a failure")
    controls.add_argument("--json", action="store_true")
    controls.set_defaults(handler=_cmd_verify_controls)

    metric = sub.add_parser("parse-metric", help="read one command outcome under a strict metric contract")
    metric.add_argument("--name", default="metric")
    metric.add_argument("--mode", choices=[mode.value for mode in Mode], default=Mode.NUMERIC.value)
    metric.add_argument("--unit", default="")
    metric.add_argument("--direction", choices=[d.value for d in Direction], default=Direction.HIGHER_IS_BETTER.value)
    metric.add_argument("--minimum-effect", type=float, default=0.0)
    metric.add_argument("--pattern", help="regular expression; its first group is the measured text")
    metric.add_argument("--exit-code", type=int, default=0, help="exit code the command returned")
    metric.add_argument("--stdout-file", type=Path, help="file holding captured stdout (default: stdin)")
    metric.add_argument("--stderr-file", type=Path)
    metric.add_argument("--json", action="store_true")
    metric.set_defaults(handler=_cmd_parse_metric)

    null = sub.add_parser("null-calibrate", help="measure a search procedure's false-positive rate on null data")
    procedures = ["exhaustive", "first_significant", "random", "greedy", "hill_climb"]
    null.add_argument(
        "--axis", action="append", default=[], metavar="NAME=L1,L2", help="axis and its levels; repeatable"
    )
    null.add_argument("--procedure", default="greedy", choices=[*procedures, "split_sample"])
    null.add_argument("--inner", default="greedy", choices=procedures)
    null.add_argument("--stage", default="holdout", choices=["pilot", "holdout", "pooled"])
    null.add_argument("--budget", type=int, default=60)
    null.add_argument("--draws", type=int, default=200)
    null.add_argument("--alpha", type=float, default=0.05)
    null.add_argument("--seed", type=int, default=0)
    null.add_argument("--compare", action="store_true", help="calibrate all six procedures on the same grid")
    null.add_argument("--json", action="store_true")
    null.set_defaults(handler=_cmd_null_calibrate)

    return parser


# --------------------------------------------------------------------------- #
# init-pair
# --------------------------------------------------------------------------- #


def _cmd_init_pair(args: argparse.Namespace) -> int:
    if args.instruction and args.instruction_text is not None:
        print("error: use --instruction or --instruction-text, not both", file=sys.stderr)
        return 2
    instruction: str | Path | None = args.instruction
    if args.instruction_text is not None:
        instruction = args.instruction_text
    try:
        pair = prepare_pair(
            source=args.source,
            destination=args.destination,
            provider=args.provider,
            model=args.model,
            prompt=args.prompt,
            instruction=instruction,
            instruction_path=args.instruction_path,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"pair: {pair.root}")
    print(f"prompt_sha256: {pair.manifest.prompt_sha256}")
    print(f"instruction_sha256: {pair.manifest.instruction_sha256 or '(none)'}")
    print(f"source_digest: {pair.manifest.source_digest}")
    for arm in ("control", "treatment"):
        print(f"{arm}: {len(pair.manifest.arms[arm])} file(s)")
    return 0


# --------------------------------------------------------------------------- #
# verify-controls
# --------------------------------------------------------------------------- #


def _split(command: str) -> tuple[str, ...]:
    parts = tuple(shlex.split(command))
    if not parts:
        raise ValueError(f"empty command: {command!r}")
    return parts


def _cmd_verify_controls(args: argparse.Namespace) -> int:
    pair_root: Path = args.pair
    if not pair_root.is_dir():
        print(f"error: no such pair: {pair_root}", file=sys.stderr)
        return 2

    structural = verify_pair(pair_root, strict=args.strict)
    if not args.json:
        if structural.ok:
            print("PASS [structure] pair: arms equivalent apart from the treatment instruction, prompt hash matches")
        else:
            for problem in structural.problems:
                print(f"FAIL [structure] {problem}")
        if structural.modified:
            print(f"note: {len(structural.modified)} file(s) differ from the recorded manifest (a trial writes output)")
            for name in structural.modified[:10]:
                print(f"  - {name}")

    repair = None
    if args.repair_cmd:
        repair_argv = _split(args.repair_cmd)

        def repair(workspace: Path) -> None:
            result = run_command(workspace, repair_argv, timeout=args.timeout)
            if result.returncode != 0:
                raise RuntimeError(f"reference repair failed (exit {result.returncode}): {result.tail(4)}")

    plan = ControlPlan(
        check=_split(args.check),
        tests=_split(args.tests),
        reference_repair=repair,
        timeout=args.timeout,
    )
    report = verify_controls(pair_root, plan)

    if args.json:
        payload = {"structure": structural.to_dict(), "controls": report.to_dict()}
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(report.summary())
    return 0 if (structural.ok and report.passed) else 1


# --------------------------------------------------------------------------- #
# parse-metric
# --------------------------------------------------------------------------- #


def _cmd_parse_metric(args: argparse.Namespace) -> int:
    try:
        contract = MetricContract(
            name=args.name,
            mode=Mode(args.mode),
            unit=args.unit,
            direction=Direction(args.direction),
            minimum_effect=args.minimum_effect,
            pattern=args.pattern,
        )
    except MeasurementError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    stdout = (
        args.stdout_file.read_text(encoding="utf-8", errors="replace") if args.stdout_file else sys.stdin.read()
    )
    stderr = args.stderr_file.read_text(encoding="utf-8", errors="replace") if args.stderr_file else ""

    observed = parse_stdout(stdout, contract=contract, exit_code=args.exit_code, stderr=stderr, command=args.name)
    payload = observed.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        value = "(none)" if observed.value is None else f"{observed.value:g}"
        print(f"{observed.metric}: status={observed.status.value} value={value} unit={observed.unit or '-'}")
        print(f"detail: {observed.detail}")
    return 0 if observed.usable else 1


# --------------------------------------------------------------------------- #
# null-calibrate
# --------------------------------------------------------------------------- #


def _grid_from_args(raw: Sequence[str]) -> SpecificationGrid:
    if not raw:
        return default_grid()
    axes: list[Axis] = []
    for item in raw:
        if "=" not in item:
            raise ValueError(f"--axis expects NAME=LEVEL,LEVEL: {item!r}")
        name, _, levels = item.partition("=")
        axes.append(Axis(name.strip(), tuple(level.strip() for level in levels.split(",") if level.strip())))
    return SpecificationGrid.enumerate(axes)


def _procedure_from_args(args: argparse.Namespace):
    if args.compare:
        return None
    if args.procedure == "exhaustive":
        return Exhaustive()
    if args.procedure == "first_significant":
        return FirstSignificant(budget=args.budget)
    if args.procedure == "random":
        return RandomSearch(budget=args.budget)
    if args.procedure == "greedy":
        return Greedy(budget=args.budget, stop_at_alpha=True)
    if args.procedure == "hill_climb":
        return HillClimb(budget=args.budget)
    inner_name = args.inner
    inner = {
        "exhaustive": Exhaustive,
        "first_significant": lambda: FirstSignificant(budget=args.budget),
        "random": lambda: RandomSearch(budget=args.budget),
        "greedy": lambda: Greedy(budget=args.budget, stop_at_alpha=True),
        "hill_climb": lambda: HillClimb(budget=args.budget),
    }[inner_name]
    return SplitSample(inner=inner() if callable(inner) else inner, stage=args.stage)


def _cmd_null_calibrate(args: argparse.Namespace) -> int:
    try:
        grid = _grid_from_args(args.axis)
        if args.compare:
            reports = compare(all_procedures(), grid, draws=args.draws, alpha=args.alpha, seed=args.seed)
        else:
            procedure = _procedure_from_args(args)
            assert procedure is not None
            reports = {
                procedure.name: calibrate(procedure, grid, draws=args.draws, alpha=args.alpha, seed=args.seed)
            }
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps({name: report.to_dict() for name, report in reports.items()}, indent=2, sort_keys=True))
        return 0
    print(f"grid={len(grid.specs)} specifications, draws={args.draws}, alpha={args.alpha}, seed={args.seed}")
    for report in reports.values():
        print(report.line())
    print("fpr = share of null draws where the procedure reports p < alpha; inflation = reported |estimate| / honest")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler: Any = getattr(args, "handler", None)
    if handler is None:  # pragma: no cover - argparse enforces a subcommand
        parser.print_help()
        return 2
    return int(handler(args))


if __name__ == "__main__":
    sys.exit(main())

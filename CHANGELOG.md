# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-10-19

First public release.

### Added

- `paired_arm.py`: clean-room control/treatment pairs with prompt and instruction
  hashing, arm-equivalence verification, baseline restoration for the negative
  control, and the control gate that refuses to call a green run evidence.
- `experiment_contract.py`: strict measurement contract separating `numeric`,
  `failure_count`, `missing` and `error` observations; immutable manifests,
  guards, decision receipts, and A/A variance.
- `search_procedures.py`: specification grids, six sequential search procedures
  (`exhaustive`, `first_significant`, `random`, `greedy`, `hill_climb`,
  `split_sample`), deterministic null replay, false-positive rate and estimate
  inflation reporting.
- `cli.py`: the `init-pair`, `verify-controls`, `parse-metric` and
  `null-calibrate` commands, with non-zero exit codes for unmeasured or errored
  observations.
- `examples/demo.py`: end-to-end run against a generated sample workspace.
- PEP 561 typing marker (`py.typed`) and `mypy` in the `dev` extra.
- GitHub Actions CI across Python 3.11, 3.12, 3.13 and 3.14: lint, type check,
  tests, the demo run, and a wheel build.

### Documentation

- `README.md`: the four ways an agent benchmark lies, the mechanical fix for each,
  a pipeline diagram, quickstart commands, and the measured demo output.
- `docs/methodology.md`: paired evaluation methodology, negative-control design,
  measurement contract, and the null-search calibration math.

[0.1.0]: https://github.com/MarkLernReBar/agent-behavior-eval/releases/tag/v0.1.0

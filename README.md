# agent-behavior-eval

**Most agent benchmarks report false wins from contaminated workspaces, tautological `assert True` tests, missing metrics scored as zero, and sequential tuning on noise.**
`agent-behavior-eval` defeats all four failure modes with SHA-256 paired workspaces, `restore_baseline()` negative controls, four-state strict observation types, and deterministic null-replay calibration using only the Python 3.11+ standard library.

[![CI](https://github.com/MarkLernReBar/agent-behavior-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/MarkLernReBar/agent-behavior-eval/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![171 tests passing](https://img.shields.io/badge/tests-171%20passing-brightgreen.svg)
![stdlib only](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)
[![MIT License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

![agent-behavior-eval demo](assets/demo.gif)

[Watch full-resolution MP4](assets/demo.mp4)

## Why standard approaches break

Single-scalar agent leaderboards reward whatever moves the score. `agent-behavior-eval` replaces good-faith benchmark scripts with four mechanical checks that fail closed when evidence is missing or tainted.

| Failure mode | What naive setups do | What agent-behavior-eval guarantees mechanically |
| --- | --- | --- |
| Contaminated workspaces and scalar gaming | Reuse one mutable directory and grade a single metric like latency, letting an agent skip work or read leftover artifacts. | `paired_arm.py` builds clean-room control and treatment directories with identical prompt bytes, hashes every file into an immutable manifest, and requires `DecisionReceipt` guards to pass before any score counts. |
| Tautological `assert True` tests | Mark a patch green because the submitted test suite passes on the patched code, even when the test passes on the broken baseline. | `verify_controls()` copies the treatment arm, calls `restore_baseline()` to put unpatched files back under the submitted tests, and requires a real test failure with executed tests. Positive controls also confirm the checker rejects the baseline and accepts a known reference repair. |
| Missing stdout scored as zero | Parse absent latency output as `0 ms` or empty stdout from a crashed command as zero failures, turning broken runs into instant wins. | `experiment_contract.py` separates `numeric`, `failure_count`, `missing`, and `error`. Absent or failed runs hold `value = None`, `require_value()` raises, and `decide()` issues an `invalid` receipt that supports zero criteria. |
| Sequential hyperparameter p-hacking | Tune prompts, windows, or controls across an 81-specification grid and stop at the first `p < .05`, creating 45.5% false wins under greedy search on pure noise. | `search_procedures.py` replays six exact search walks (`exhaustive`, `first_significant`, `random`, `greedy`, `hill_climb`, `split_sample`) on deterministic null draws and reports true false-positive rate, mean specs visited, and estimate inflation. |

## Verify in 30 seconds

Run the full 171-test suite and the offline end-to-end proof with zero API keys:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

pytest -q
PYTHONPATH=src python3 examples/demo.py
```

Or install the package directly from GitHub:

```bash
pip install "git+https://github.com/MarkLernReBar/agent-behavior-eval.git"
```

`examples/demo.py` creates a sample invoice CLI with a boundary bug (`>` instead of `>=` at 10,000 cents), runs the positive and negative controls against both a real regression test and an `assert True` test, exercises all four observation states, and runs 200 null draws across the shipped 81-specification grid (seed 7). Real captured output:

```text
PASS [positive] positive_control_checker_rejects_baseline: checker rejected the untouched baseline (exit 1)
PASS [positive] positive_control_checker_accepts_reference_repair: checker accepted the reference repair
PASS [sanity] submitted_outcome_accepted: the submitted outcome is accepted by the check
PASS [sanity] submitted_suite_passes_on_treatment: submitted suite passed, 1 test(s) ran
PASS [negative] negative_control_tests_fail_on_unpatched_baseline: submitted suite failed on the unpatched baseline (1 test(s) ran, markers: FAILED, FAIL:, AssertionError, Traceback (most recent call last)); restored 4 file(s)
PASS: control verification

Now the same pair with a test that asserts True:
  FAIL [negative] negative_control_tests_fail_on_unpatched_baseline
  -> control verification overall: FAIL

  absent   status=missing       value=None   usable=False no numeric value in the output
  receipt with a missing candidate -> verdict=invalid
    reason: candidate is missing, not a measurement; a missing value is not zero

  exhaustive         fpr=0.995   reported=1.000  visited=81.0    inflation=3.00   verdict=inflated
  greedy             fpr=0.455   reported=1.000  visited=9.6     inflation=1.97   verdict=inflated

paired arms and controls: PASS
strict measurement:       PASS
null calibration:         PASS
```

Measured null-replay output from the shipped generator (`PYTHONPATH=src python3 examples/demo.py`, seed 7, 200 null draws, 81 specifications):

| Procedure | False-positive rate on null data | Mean specs visited | Estimate inflation |
| --- | --- | --- | --- |
| `exhaustive` | 99.5% | 81.0 | 3.00x |
| `greedy` (stop at alpha) | 45.5% | 9.6 | 1.97x |

These simulation numbers come from the shipped generator and prove the calibration tool measures the exact inflation created by each search walk.

## Architecture and core mechanics

```mermaid
flowchart LR
    A[Pristine Source] --> B[Paired Control and Treatment]
    B --> C[restore_baseline Negative Control<br/>+ Four-State Observation Contract]
    C --> D[Null-Replay Search Calibration]
```

### 1. Paired workspaces and two-sided acceptance

A single number cannot separate faster correct work from skipped work. `paired_arm.py` copies a pristine source tree into a clean-room **control** arm and a **treatment** arm that adds only the candidate instruction file. Both arms receive byte-identical prompt files, and every file is hashed into an immutable manifest so arm equivalence is verifiable on disk. `experiment_contract.py` records every outcome in a `DecisionReceipt` containing matched baseline and candidate readings, native-unit effect size, guard results, and supported criteria. Any failed guard disqualifies the candidate regardless of the primary metric.

### 2. Negative control test verification

A regression test that passes on the patched workspace proves nothing if it also passes on the unpatched baseline. `verify_controls()` clones the treatment workspace, calls `restore_baseline()` to restore the control arm's source files while keeping the submitted tests, and checks that the suite runs at least one test and fails with recognizable test failure markers. A crashed import does not count as detection. Two positive controls bracket the checker. The acceptance check must reject the untouched baseline and accept a known reference repair. When no reference repair is supplied, the acceptance branch reports `unverified` and fails the control gate.

### 3. Four-state strict observation contract

Silent zero-substitution corrupts agent benchmarks when a command prints no timing field or exits cleanly without a failure line. `experiment_contract.py` separates `numeric`, `failure_count`, `missing`, and `error` into four explicit states. Both `missing` and `error` store `value = None`, cause `require_value()` to raise, and force `decide()` to return an `invalid` receipt that supports zero criteria. Treating an absent failure summary as zero failures requires the explicit opt-in `failure_count` mode, and the receipt records that mode so readers distinguish it from a measured numeric zero. The module also evaluates A/A repeat variance so effects smaller than baseline noise are flagged as unresolvable.

### 4. Null-replay sequential search calibration

Trying specifications one after another and stopping at the first `p < .05` inflates false positives well above alpha. Across 81 specifications on complete null data, enumerating every specification finds a spurious `p < .05` result in 99.5% of draws, and a greedy walk reaches 45.5% while checking 9.6 specifications on average. `search_procedures.py` implements six walk shapes (`exhaustive`, `first_significant`, `random`, `greedy`, `hill_climb`, `split_sample`) and replays the exact search walk on deterministic null draws. Comparing a sequential search against alpha under-corrects, and comparing it against an exhaustive grid over-corrects. Replaying the procedure itself matches what was actually run.

## Choosing between agent-behavior-eval and antigravity-plugin-hillclimb

Both repositories prevent false wins in agent engineering, at different layers of the stack.

| Dimension | `agent-behavior-eval` | [`antigravity-plugin-hillclimb`](https://github.com/MarkLernReBar/antigravity-plugin-hillclimb) |
| --- | --- | --- |
| Role | Standalone Python verification library and CLI for paired A/B evaluation and statistical calibration. | Full interactive autonomous optimization loop, MCP server, and IDE plugin for multi-step repository climbs. |
| Runtime footprint | Pure Python 3.11+ standard library, zero dependencies. | TypeScript MCP server, web UI, and Python climb engine. |
| Use it when | You need clean-room A/B isolation, negative-control test checks, strict metric parsing, or null-replay p-hacking calibration inside CI or your own eval runner. | You want an agent to iteratively propose edits against a contract tree, track Pareto frontiers and blind holdout transfer, or climb visual UI flows (`flow-ux`). |

## CLI quickstart

```bash
# Build one clean-room pair per provider, model, and task. The destination must not exist.
agent-eval init-pair \
  --source ./my-fixture --destination ./runs/agent-a/pair-1 \
  --provider local-agent --model some-model \
  --prompt ./prompt.md --instruction ./candidate-instructions.md

# Run both positive controls and the restore_baseline negative control.
agent-eval verify-controls ./runs/agent-a/pair-1 \
  --check "python3 check.py" \
  --tests "python3 -m unittest discover -s tests" \
  --repair-cmd "python3 apply_reference_repair.py"

# Parse command output under the strict observation contract. Missing metrics exit non-zero.
pytest -q 2>&1 | agent-eval parse-metric --name failures --mode failure_count --json

# Replay search walks on null data and print false-positive rates and inflation.
agent-eval null-calibrate --compare --draws 200 --seed 7
```

| Command | Purpose |
| --- | --- |
| `init-pair` | Build a clean-room control and treatment pair with a SHA-256 manifest. |
| `verify-controls` | Run both positive controls and the negative control gate. |
| `parse-metric` | Parse one command outcome and exit non-zero on `missing` or `error`. |
| `null-calibrate` | Replay a search procedure on null data and report its false-positive rate. |

## Modules

| Module | What it enforces |
| --- | --- |
| `paired_arm.py` | Clean-room pairs, instruction and prompt SHA-256 hashing, arm-equivalence checks, `restore_baseline()`, and `verify_controls()`. |
| `experiment_contract.py` | Strict measurement parsing, immutable manifests, four observation states, guards, `DecisionReceipt`, and A/A repeat variance. |
| `search_procedures.py` | Specification grids, six sequential search walks, deterministic null replay, false-positive rate, and estimate inflation. |
| `cli.py` | The `agent-eval` CLI entry point for all four commands. |

## Design rules

* **Absence is not a number.** Every path that could substitute a default raises an error or returns an `invalid` receipt.
* **Immutability by contract.** Every `DecisionReceipt` cites a manifest digest. Changing any input starts a new comparison instead of mutating an existing one.
* **Determinism.** Null calibration reproduces identical reports from `(seed, draws, grid, procedure)` alone.
* **Honest failure states.** A missing measurement, an unmeasured guard, an unverified control, and a vacuous test suite all fail loudly with explicit reasons.
* **No silent conventions.** Failure-count parsing is opt-in and recorded in the observation state. Pairs built with and without an instruction file stay distinguishable in the manifest.

## Scope boundaries

* **No OS sandboxing.** A clean working directory is not a filesystem or network boundary. Isolate agent execution separately when blocking reads or network calls matters.
* **Bytes, not execution trace.** Hash equality proves identical inputs on disk, not what the agent read. Inspect the agent transcript separately.
* **Structure, not semantics.** A report can pass every structural contract and still be semantically wrong. Pair automated gates with human or independent review.
* **Fixed-dataset search only.** Null calibration models optional stopping across analyses of a fixed dataset, not sequential data collection.
* **No provider dispatch.** This library prepares workspaces, checks instruments, and calibrates searches. You invoke models and record runtime identity in your own runner.

## Documentation and license

Read [docs/methodology.md](docs/methodology.md) for the paired evaluation methodology, negative-control design, measurement contract, and null-search calibration math.

MIT License. See [LICENSE](LICENSE).

<!-- PORTFOLIO_STACK_START -->
## Part of the Proof-Carrying Agents stack

This repository belongs to **Layer 4. Anti-overfit evaluation, testing, and autonomous improvement** in Mark Lerner's open-source [Proof-Carrying Agents portfolio](https://github.com/MarkLernReBar). Every repository replaces prompt guesswork with a mechanical check you can verify offline.

| Repository | Mechanical guarantee |
| --- | --- |
| [antigravity-plugin-hillclimb](https://github.com/MarkLernReBar/antigravity-plugin-hillclimb) | Holdout-locked repo climbs, Thresholdout, CoW race lanes, Pareto/MAP-Elites, and flow-ux |
| [outbound-copy-eval](https://github.com/MarkLernReBar/outbound-copy-eval) | Zero-LLM research-visibility detector, position-swap pairwise judge, compliance gate, and outcome-calibrated recipient simulator |
| **agent-behavior-eval** (this repo) | Paired A/B workspaces, negative-control test checks, and null-replay calibration |
| [journey-gate](https://github.com/MarkLernReBar/journey-gate) | Zero-LLM pytest E2E framework with AST verdict linting, revision-pinned observation, hermetic broker hops, and 7-layer live-SaaS safety |
| [agent-experience-audit-skills](https://github.com/MarkLernReBar/agent-experience-audit-skills) | Browser stream telemetry recorder, True/New/Mine UX audit skills, and Langfuse evals |

Explore all 6 layers and the complete 50-repository architecture map on the [MarkLernReBar profile](https://github.com/MarkLernReBar).
<!-- PORTFOLIO_STACK_END -->

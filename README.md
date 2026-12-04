# agent-behavior-eval

A small, standard-library-first toolkit for measuring whether an agent's behaviour
actually improved — and for refusing to report a number when it cannot.

An agent benchmark usually produces one scalar: latency, pass rate, failures. That
scalar is easy to produce and easy to fool. This repository targets four specific
ways it lies, each with a mechanical fix rather than a promise of good faith.

```mermaid
flowchart LR
    A[Pristine Source] --> B[Paired Control / Treatment]
    B --> C[Negative Control Gate<br/>+ Strict Observation Contract]
    C --> D[Null-Replay Search Calibration]
```

```bash
python3 -m venv .venv && . .venv/bin/activate

# from a checkout, with the dev toolchain
pip install -e ".[dev]"

# or install the package directly from GitHub
pip install "git+https://github.com/MarkLernReBar/agent-behavior-eval.git"

pytest -q
PYTHONPATH=src python3 examples/demo.py
```


## Demo Video

[![Watch agent-behavior-eval demo](assets/demo-poster.png)](assets/demo.mp4)

*[Watch the 15-second interactive product demo (MP4)](assets/demo.mp4)*

## Four ways an agent benchmark lies

### 1. Scalar gaming

A single number rewards whatever makes the number move. A latency metric rewards
returning early and doing less work; a "tests pass" metric rewards a test that
asserts `True`; a retrieval score rewards returning many documents. The scalar
cannot tell "faster and correct" from "fast because it skipped the work".

**Fix — paired arms with guards and two-sided acceptance.** `paired_arm.py` builds a
clean-room **control** arm (pristine baseline) and a **treatment** arm (same bytes
plus the candidate instruction file), with identical prompt bytes in both. Every
file is hashed into a manifest, so the pair is byte-reproducible and the arms can be
proven equivalent apart from the instruction under test. A result is a
`DecisionReceipt` — baseline and candidate on matched cases, effect in native units,
guard outcomes, supported criteria — never a bare number. A failed guard
disqualifies the candidate regardless of the score.

### 2. Missing read as zero

The most common measurement bug is silent: a successful command that prints no
latency field is parsed as `0 ms`, so the candidate looks instant. The same shape
appears as "no failure summary → zero failures", and as a crashed command whose
empty output is aggregated as a zero.

**Fix — four distinct observation states.** `experiment_contract.py` separates
`numeric`, `failure_count`, `missing` and `error`. A `missing` or `error`
observation carries `value = None`; `require_value()` raises instead of
substituting; `decide()` issues an `invalid` receipt that supports no criteria. The
one convention that does treat absence as zero — a failing-count check with no
failure summary — is opt-in, labelled `failure_count`, and recorded with that
distinction so a reader can tell it from a real numeric zero.

### 3. Unverified negative controls

A submitted regression test passes on the patched workspace, so the run is called
green. But a test that passes on the *unpatched* baseline detected nothing: it may
be vacuous, may exercise a mock, or may match a source string. Green is not
evidence.

**Fix — the negative control is the gate.** `verify_controls()` copies the
treatment arm, **restores the control arm's files**, keeps the submitted tests, and
requires the suite to fail with a recognisable test failure. It also requires that
the suite actually ran tests — a non-zero exit from a broken import is not
detection. Two positive controls bracket the instrument: the acceptance check must
reject the untouched baseline **and** accept a known reference repair. When no
reference repair is supplied, the acceptance branch is reported as *unverified*,
which is a failed control, not a pass.

### 4. Sequential search p-hacking

Try a specification, check p, adjust clustering, check p, adjust controls, check p,
stop at the first `p < .05`, and report it. A grid of 81 specifications reports
something significant at α = .05 on **98%** of complete nulls if you enumerate all
of them — and a short greedy walk gets there while looking at ten.

**Fix — replay the procedure on null data.** `search_procedures.py` implements six
walk shapes (`exhaustive`, `first_significant`, `random`, `greedy`, `hill_climb`,
`split_sample`), replays each on deterministic null draws, and reports:

* the **false-positive rate** of that procedure,
* the **number of specifications** it visits,
* the **inflation** of the estimate it writes up.

Calibrating a sequential search against the exhaustive minimum over-corrects;
calibrating it against α under-corrects. Replaying the procedure itself is the only
comparison that matches what was actually done.

## Quickstart

```bash
# One pair per provider/model/task.  The destination must not exist.
agent-eval init-pair \
  --source ./my-fixture --destination ./runs/agent-a/pair-1 \
  --provider local-agent --model some-model \
  --prompt ./prompt.md --instruction ./candidate-instructions.md

# Exercise the instrument in both directions, including the negative control.
agent-eval verify-controls ./runs/agent-a/pair-1 \
  --check "python3 check.py" \
  --tests "python3 -m unittest discover -s tests" \
  --repair-cmd "python3 apply_reference_repair.py"

# Read a check's output under a strict contract.  Missing metrics exit non-zero.
pytest -q 2>&1 | agent-eval parse-metric --name failures --mode failure_count --json

# Measure what a greedy walk actually does when nothing is there.
agent-eval null-calibrate --compare --draws 200 --seed 7
```

| Command | Purpose |
| --- | --- |
| `init-pair` | build a clean-room control/treatment pair with a hash manifest |
| `verify-controls` | run both positive controls and the negative control |
| `parse-metric` | parse one command outcome; `missing` and `error` exit non-zero |
| `null-calibrate` | replay a search procedure on null data and report its FPR |

## What is in the box

| Module | What it establishes |
| --- | --- |
| `paired_arm.py` | clean-room pairs, instruction and prompt hashing, arm-equivalence verification, baseline restoration, the control gate |
| `experiment_contract.py` | strict measurement parsing, immutable manifests, observation states, guards, decision receipts, A/A variance |
| `search_procedures.py` | specification grids, six sequential search procedures, deterministic null replay, false-positive rate and estimate inflation |
| `cli.py` | the four commands above |

`examples/demo.py` runs all three surfaces end to end against a generated sample
workspace: a deliberately buggy invoice CLI whose discount comparison is wrong at
exactly the threshold.

## Measured demo output

From `PYTHONPATH=src python3 examples/demo.py` (seed 7, 200 null draws, the shipped
81-specification grid):

| Procedure | False-positive rate on null data | Mean specs visited | Estimate inflation |
| --- | --- | --- | --- |
| `exhaustive` | 99.5% | 81.0 | 3.0× |
| `greedy` (stop at α) | 45.5% | 9.6 | 2.0× |

These are simulation results from the shipped generator, not forecasts about any
particular product or model. They exist to show the instrument reads the
distinction it claims to read.

## Design rules

* **Absence is not a number.** Every path that could substitute a default raises or
  returns `invalid` instead.
* **Immutability by contract.** A manifest digest is what a receipt cites; changing
  any component means a new comparison, not an edited one.
* **Determinism.** Null calibration is reproducible from `(seed, draws, grid,
  procedure)` alone. Same seed, same report.
* **Honest failure surfaces.** A missing measurement, an unmeasured guard, an
  unverified control and a vacuous test suite are all reported as failures with the
  reason, never as passes with a footnote.
* **No silent conventions.** The failure-count reading is opt-in and its status is
  recorded. The two ways to build a pair (with and without an instruction) are
  distinguishable in the manifest.

## What this does not do

* It does not sandbox the agent. A working directory is not a filesystem boundary;
  isolate the trial's execution if absence of reads, sends or network calls matters.
* It does not prove an initial pair was *only* read by the agent. Hash equality
  proves the bytes, not the behaviour. Inspect the transcript.
* It does not judge semantic quality. A report can satisfy a structural contract and
  still be wrong; that needs human or independent review.
* It does not model optional stopping over data collection, only over analyses of a
  fixed dataset.
* It launches no provider sessions. It prepares workspaces, verifies instruments and
  calibrates searches; dispatch and runtime identity are yours to record.

## Documentation & Licence

See [docs/methodology.md](docs/methodology.md) for the paired evaluation methodology, negative-control design, measurement contract, and null-search calibration math.

MIT. See [LICENSE](LICENSE).
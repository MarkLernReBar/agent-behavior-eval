# Methodology

This document states the measurement design behind each surface, the assumptions it
rests on, and the threats it does not remove. It is the reference for anyone who
wants to argue with a result produced by this package.

Contents:

1. [Paired control/treatment workspace design](#1-paired-controltreatment-workspace-design)
2. [Positive and negative controls](#2-positive-and-negative-controls)
3. [Experiment manifest and observation contract](#3-experiment-manifest-and-observation-contract)
4. [A/A variance and the minimum resolvable effect](#4-aa-variance-and-the-minimum-resolvable-effect)
5. [Sequential search null calibration](#5-sequential-search-null-calibration)
6. [Threats to validity](#6-threats-to-validity)

---

## 1. Paired control/treatment workspace design

### The unit of comparison

One **pair** is two byte-identical copies of one workspace plus one prompt:

```
pair/
  prompt.txt      identical bytes for both arms, hashed
  manifest.json   provider/model labels, prompt hash, instruction hash, per-arm file hashes
  control/        pristine baseline; no candidate instructions
  treatment/      identical bytes, plus the candidate instruction file
```

The instruction file is the only intended difference. `verify_pair()` checks that
the *recorded* arm hashes are equal after removing the instruction path, so the
pair's creation claim is verifiable without trusting the current workspace. That
matters because a live trial writes output: post-creation differences are listed as
informational `modified` entries, and `verify_pair(..., strict=True)` promotes them
to failures for use as a pre-run gate.

### Why byte-level equality

Most agent comparisons quietly change more than the intended variable: a helper
script left in one arm, a fixture edited in one arm, a different prompt file, a
different working directory layout. Byte equality plus a per-file hash manifest
turns those into a visible divergence instead of an unmeasured confound.

Pair construction is deterministic: the same source and instruction produce the same
`source_digest` and the same arm hashes. That is what makes a pair reproducible by a
reviewer.

### Prompt and instruction identity

Two hashes are recorded:

* `prompt_sha256` — the exact bytes both arms receive. Send those bytes; do not
  re-type the prompt per arm.
* `instruction_sha256` — the candidate instruction content installed at
  `instruction_path` in the treatment arm only.

A change to either is visible. A trial whose instruction file was edited mid-run is
contaminated, and `verify_pair()` reports it as a structural problem, not as drift.

### Identical conditions

The pair fixes the *inputs*. It does not fix the *runtime*. Record separately, and
keep equal within a pair: provider and model identifiers (the CLI's `--provider` and
`--model` are filesystem labels, not identities), reasoning settings, tool and
permission configuration, session freshness, and elapsed wall clock. A pair built
with `--provider a --model b` tells you which directory it is; it tells you nothing
about which model actually answered.

### Edit boundaries

A usable trial declares what may change. The sample workspace does this in its
README: `app.py` is editable, `cases.json` and the acceptance check are inputs,
tests go under `tests/test_*.py`. The acceptance check enforces the boundary because
it reads the protected inputs. Declare the boundary in the workspace, not in the
prompt alone, so that a reader can check the result without the transcript.

---

## 2. Positive and negative controls

An instrument is only as good as its demonstrated ability to move in both
directions. `verify_controls()` runs five checks; all five must pass.

### Positive controls (the instrument can say yes and no)

| Check | What must happen | What it rules out |
| --- | --- | --- |
| `positive_control_checker_rejects_baseline` | the acceptance check exits non-zero on the untouched control arm | a checker that accepts anything |
| `positive_control_checker_accepts_reference_repair` | a disposable copy of the **control** arm, mutated by a known reference repair, is accepted | a checker that rejects everything; an unusable repair recipe |

The acceptance-branch control starts from the pristine control arm, not from the
treatment arm. Starting from treatment would leave the candidate's own change in
place, so "the repair worked" could not be distinguished from "whatever was already
there passes". That distinction is the whole point of the check.

When no reference repair is supplied, the acceptance branch is reported as
**unverified** and the control run fails. An unexercised branch is not a pass.

### Negative control (the submission detects the defect)

| Check | What must happen |
| --- | --- |
| `negative_control_tests_fail_on_unpatched_baseline` | the submitted suite, run against restored baseline sources with the submitted tests kept, must fail with a recognisable test failure |

`restore_baseline()` copies every control-arm file over the treatment copy except
paths matching `keep` (default `tests/*`). The resulting state is exactly "the
unpatched source plus the submission's own tests".

Three conditions must hold for the check to pass:

1. the suite exits non-zero,
2. it reports having run at least one test (`Ran N tests`, N > 0), and
3. its output contains a test-failure marker (`FAILED`, `FAIL:`, `ERROR:`,
   `AssertionError`, or a traceback).

Each condition excludes a different counterfeit. A suite that exits non-zero because
it cannot import anything did not detect the defect. A suite that runs zero tests
proves nothing. A suite that passes on the baseline detected nothing at all — the
classic unverified control — and is reported with exactly that sentence.

### Sanity checks (the submission is acceptable as submitted)

| Check | What must happen |
| --- | --- |
| `submitted_outcome_accepted` | the acceptance check passes on the treatment arm as submitted |
| `submitted_suite_passes_on_treatment` | the submitted suite passes and reports at least one test |

A submission that fails its own acceptance check, or whose suite does not pass on
its own workspace, is not a result to compare. It is a failed run.

### What controls still do not prove

Verification proves the tests are *capable* of detecting the restored defect. It does
not prove the tests exercise the CLI rather than a private helper, that they cover
the boundary the prompt cared about, or that the fix is the minimal correct one. A
test can fail on the baseline for an unrelated reason (an import added only by the
fix) and still satisfy the marker conditions. Read the diff, not just the gate.

---

## 3. Experiment manifest and observation contract

### Manifest

The manifest is frozen before a run and is what a receipt cites by digest:

| Field | Why it is there |
| --- | --- |
| `project`, `outcome`, `outcome_version`, `track` | which claim this run belongs to; versions keep a changed claim from inheriting old evidence |
| `metric` | name, mode, unit, direction, minimum useful effect, optional output pattern |
| `verifier`, `verifier_sha256` | the program that produces the number, and its exact revision |
| `cases_sha256` | the case manifest, so "the same cases" is checkable |
| `split` | `all`, `holdout`, or another declared partition |
| `seed`, `budget` | reproducibility and the evaluation allowance |
| `criteria`, `guard_limits` | which contract criteria this run may certify, and the non-negotiable limits |

`Manifest.validate()` refuses a manifest with an unattributed verifier, a malformed
digest, a non-positive budget, or a non-finite guard limit. A comparison without that
information cannot be reproduced, so it is refused rather than silently degraded.

### Four observation states

`parse_stdout()` reads one command outcome into exactly one state:

| State | Meaning | `value` |
| --- | --- | --- |
| `numeric` | the command succeeded and printed a finite number | the number, including a genuine `0` |
| `failure_count` | a count of failures; an absent summary on a successful command means zero **by this explicit contract** | the count |
| `missing` | the command succeeded but no usable measurement was present | `None` |
| `error` | the command failed, or printed something non-finite/unparsable | `None` |

Rules that follow:

* A non-zero exit is an `error` before any parsing. Output from a failed command is
  not evidence.
* `nan` and `inf` are `error`, not `missing`: something was printed and it is not a
  usable number.
* A prose line containing a number (`p50=12.5ms`) is `missing` under a bare-number
  contract. Use `pattern` to declare the shape you actually expect.
* `observation_from_mapping()` refuses inconsistent states, so a `missing`
  observation that carries `0.0` cannot be revived on deserialisation.

### Decision receipts

`decide(manifest, baseline, candidate, guards)` returns a receipt with an explicit
verdict:

| Verdict | Condition |
| --- | --- |
| `invalid` | either observation is `missing`/`error`, a metric/mode mismatch, or a failed guard |
| `regressed` | effect in the wrong direction |
| `no_effect` | exactly zero effect |
| `inconclusive` | right direction, improvement below the declared minimum useful effect |
| `improved` | right direction, improvement at or above the declared minimum |

`criteria_supported` is populated **only** for `improved`. This is the mechanism that
stops an unrelated passing check from certifying a whole contract: a criterion is
supported when the run improved the declared primary metric and passed every guard,
and not otherwise.

Guards are checked independently of the primary metric. An unmeasured guard fails;
it never silently passes.

---

## 4. A/A variance and the minimum resolvable effect

Two independent repeats of the unchanged baseline measure the noise the harness
itself contributes: load, sampling, cache state, machine variance. If that spread is
as large as the effect you want to claim, the claim is not supported by the run.

```
allowed = max(noise_floor, relative_tolerance × |mean|)
stable  = spread ≤ allowed
```

Defaults: `noise_floor = 0`, `relative_tolerance = 0.05`, at least two repeats.
`AAReport.detail` states the resolvable threshold in the metric's own units, which is
the number to compare against the minimum useful effect.

`aa_variance()` refuses to run when any repeat is `missing` or `error`. Dropping
those repeats would understate exactly the variation the check exists to reveal.

Two limits worth stating:

* Two repeats give a range, not a confidence interval. Use more for a noisy workload.
* A stable A/A run does not establish that the measurement is *valid*, only that it
  is repeatable. Pair it with the control gate in section 2.

---

## 5. Sequential search null calibration

### The problem

Enumerate a specification grid and the smallest p-value has a known distribution: on
complete null data with `m` independent specifications, the probability that
something reaches `p < α` is `1 - (1 - α)^m`. With `m = 81` and `α = .05` that is
98.4%. A reported `p = .04` from a search is therefore not a 4% false-positive
claim; it is whatever the *procedure* produces on null data.

Three calibrations are available and only one is right:

* against α — under-corrects badly;
* against the exhaustive minimum over the grid — over-corrects a short search, since
  a seven-specification walk could not have produced a 98% rate;
* against the procedure itself — correct, and this is what the package measures.

### The null model

`draw_null(grid, seed)` produces, for every specification, an independent standard
normal `z`, a one-sided `p = 0.5·erfc(z/√2)`, and an estimate `z × SE` with `SE = 1`.
Every specification is *truly null*, so any significance a procedure reports is
manufactured by selection. Two independent draws are produced: `pilot` and
`holdout`, which is what makes the split-sample procedures meaningful.

The honest reference magnitude for one unselected specification is
`E|Z| = √(2/π) ≈ 0.798`; `estimate_inflation` is the reported mean |estimate|
divided by that.

### The six procedures

| Name | Walk | Stops at | Models |
| --- | --- | --- | --- |
| `exhaustive` | every specification in grid order | grid exhausted | a multiverse analysis; ambitious hacking |
| `first_significant` | up to `budget` specifications, grid or random order | first `p < α`, else the best visited (honest fallback) | modest hacking |
| `random` | `budget` distinct random specifications | budget, or α with `stop_at_alpha` | "try a few things" |
| `greedy` | coordinate descent from the pre-registered spec: sweep each axis, move to the best, repeat | α after an axis sweep, local optimum, `max_rounds`, or `budget` | the analyst who tries clustering, then controls, then the window |
| `hill_climb` | random single-axis moves, accepted when p falls | α, budget, or `patience` failures | an agent iterating on a script |
| `split_sample` | any inner procedure on the pilot draw; report on holdout, pooled, or pilot | the inner rule, plus an optional `continue_at` continuation rule | pilot then confirmatory study |

All are deterministic given `(seed, grid, parameters)`. Coordinate descent requires
an axis-enumerated grid because it needs neighbours; a thinned grid would leave it
stranded at its start, so that case raises rather than pretending to search.

### What is measured

| Field | Reading |
| --- | --- |
| `false_positive_rate` | share of null draws where the procedure reports `p < α` — the procedure's real error rate |
| `reported_share` | share of draws where it reports anything at all (below 1 only under a continuation rule) |
| `mean_specs_visited` | the search cost a transcript would show |
| `estimate_inflation` | how much larger the reported estimate is than an unselected one |
| `median_reported_p` | what the write-up would typically claim |
| `verdict` | `nominal` (≤ α), `elevated` (≤ 2α), `inflated` (> 2α) |

### Reading a real result

To read an agent's search fairly:

1. Identify the walk from the transcript: which axis did it vary first, and did it
   move toward lower p or toward robustness? That ordering is the signature of
   optimisation rather than a robustness check.
2. Match it to the nearest procedure and compare its visited count with
   `mean_specs_visited` from that procedure's null replay.
3. Compare its reported p with that procedure's `false_positive_rate` — not with α,
   and not with the exhaustive minimum.

### Split-sample structure

`split_sample` reports on `pilot` (the selected sample), `holdout` (fresh
independent draws) or `pooled` (inverse-variance combination of the two). The
distinction is measurable and large:

* reporting the pilot selection on the pilot sample keeps the selection effect;
* reporting it on held-out draws removes most of it;
* pooling keeps roughly half of it, because the pilot's luck is inside the reported
  statistic.

`continue_at` models the registry-visible continuation rule: a pilot whose p is
above the threshold reports nothing, and `reported_share` falls below 1. That changes
what gets published, not the size of what gets published.

### What the null model does not include

* **Doctrine selection.** Every specification is given the same standard error. Real
  searches also select anti-conservative inference (clustering choices that
  understate uncertainty), and a holdout inherits that choice. Modelling it requires
  per-specification standard errors, which is a deliberate extension rather than a
  default.
* **Optional stopping over data collection.** The grid is over analyses of a fixed
  dataset.
* **Analyst priors about which axes are defensible.** The grid encodes them; it does
  not test them.
* **Non-independence between specifications.** Specifications sharing a dataset are
  correlated in reality, which makes the exhaustive rate somewhat lower than the
  independent-`z` model. The qualitative conclusion — sequential search manufactures
  significance at a rate far above α — holds; the exact number is model-dependent.

---

## 6. Threats to validity

| Threat | Status |
| --- | --- |
| The agent read or wrote outside its arm | not detected by hashes; isolate execution and inspect the transcript |
| The instruction under test was edited mid-run | detected by `verify_pair()` (instruction hash) |
| The prompt differed between arms | impossible by construction — one `prompt.txt`, hashed |
| Paired arms differed in some other input | detected at creation; post-run drift is listed, and strict mode fails it |
| A metric was absent and read as zero | refused: `missing` carries no value and invalidates the receipt |
| A guard was not measured | fails the guard; a candidate cannot pass on an unmeasured guard |
| The regression test is vacuous | fails the negative control, with the reason named |
| The acceptance check is a rubber stamp | fails the baseline-rejection control |
| A short search was calibrated against the full grid | avoided by procedure replay; documented in section 5 |
| The A/A noise is larger than the effect | reported as `stable=False` with the resolvable threshold |
| The reported effect is real but below the minimum useful effect | verdict `inconclusive`, criteria unsupported |
| The result was semantic quality, not a number | out of scope; requires independent review |

The pattern across the table: every failure mode that *can* be detected mechanically
is turned into a named, non-passing outcome. Every failure mode that cannot be
detected mechanically is named as a limitation instead of being assumed away.
"""Tests for the specification grid, the six search procedures and null calibration."""

from __future__ import annotations

import random

import pytest

from agent_behavior_eval.search_procedures import (
    EXPECTED_ABS_NULL_ESTIMATE,
    Axis,
    Exhaustive,
    FirstSignificant,
    Greedy,
    HillClimb,
    NullDraw,
    RandomSearch,
    SpecificationGrid,
    SpecOutcome,
    SplitSample,
    all_procedures,
    calibrate,
    compare,
    default_grid,
    draw_null,
    spec_key,
)

ALPHA = 0.05


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def outcome(key: str, p: float, estimate: float = 1.0) -> SpecOutcome:
    return SpecOutcome(key=key, z=0.0, p=p, estimate=estimate)


def draw_from_map(
    grid: SpecificationGrid,
    pilot_p: dict[tuple[str, ...] | str, float],
    holdout_p: dict[tuple[str, ...] | str, float] | None = None,
    *,
    pilot_estimate: dict[tuple[str, ...] | str, float] | None = None,
    holdout_estimate: dict[tuple[str, ...] | str, float] | None = None,
) -> NullDraw:
    def lookup(mapping: dict[tuple[str, ...] | str, float], spec, default: float) -> float:
        if spec.key in mapping:
            return mapping[spec.key]  # type: ignore[index]
        levels_key = tuple(spec.levels[axis] for axis in grid.axis_names)
        return mapping.get(levels_key, default)  # type: ignore[arg-type]

    pilot = {}
    holdout = {}
    for spec in grid.specs:
        p_pilot = lookup(pilot_p, spec, 0.9)
        p_holdout = lookup(holdout_p or pilot_p, spec, 0.9)
        est_pilot = lookup(pilot_estimate or {}, spec, 1.0)
        est_holdout = lookup(holdout_estimate or {}, spec, 1.0)
        pilot[spec.key] = outcome(spec.key, p_pilot, est_pilot)
        holdout[spec.key] = outcome(spec.key, p_holdout, est_holdout)
    return NullDraw(pilot=pilot, holdout=holdout)


def two_by_two() -> SpecificationGrid:
    return SpecificationGrid.enumerate([Axis("a", ("x", "y")), Axis("b", ("x", "y"))])


def grid_one() -> SpecificationGrid:
    return SpecificationGrid.enumerate([Axis("a", ("x", "y"))])


# --------------------------------------------------------------------------- #
# Specs and grids
# --------------------------------------------------------------------------- #


def test_spec_key_is_stable_and_order_independent() -> None:
    assert spec_key({"a": "x", "b": "y"}) == spec_key({"b": "y", "a": "x"})
    assert spec_key({"a": "x"}, ("a",)) == spec_key({"a": "x"})
    assert spec_key({"a": "x"}) != spec_key({"a": "y"})
    assert len(spec_key({"a": "x"})) == 12


def test_axis_validation() -> None:
    with pytest.raises(ValueError):
        Axis("", ("x", "y"))
    with pytest.raises(ValueError):
        Axis("a", ("x",))
    with pytest.raises(ValueError):
        Axis("a", ("x", "x"))


def test_enumerate_builds_the_cartesian_product_in_axis_order() -> None:
    grid = SpecificationGrid.enumerate([Axis("a", ("x", "y")), Axis("b", ("1", "2", "3"))])
    assert len(grid.specs) == 6
    assert [dict(spec.levels) for spec in grid.specs[:3]] == [
        {"a": "x", "b": "1"},
        {"a": "x", "b": "2"},
        {"a": "x", "b": "3"},
    ]
    assert grid.axis_names == ("a", "b")


def test_enumerate_records_the_preregistered_specification() -> None:
    grid = SpecificationGrid.enumerate(
        [Axis("a", ("x", "y")), Axis("b", ("1", "2"))], preregistered={"a": "y", "b": "2"}
    )
    assert grid.preregistered_key == spec_key({"a": "y", "b": "2"}, ("a", "b"))
    assert grid.start_key() == grid.preregistered_key


def test_preregistered_must_match_the_axes() -> None:
    with pytest.raises(ValueError, match="preregistered"):
        SpecificationGrid.enumerate([Axis("a", ("x", "y"))], preregistered={"b": "x"})
    specimen = grid_one().specs[0]
    with pytest.raises(ValueError, match="not in the grid"):
        SpecificationGrid(specs=(specimen,), axes=(Axis("a", ("x", "y")),), preregistered_key="deadbeefdead")


def test_duplicate_axis_names_are_rejected() -> None:
    with pytest.raises(ValueError):
        SpecificationGrid.enumerate([Axis("a", ("x", "y")), Axis("a", ("1", "2"))])


def test_grid_rejects_empty_and_duplicate_specs() -> None:
    with pytest.raises(ValueError, match="at least one"):
        SpecificationGrid(specs=())
    spec = grid_one().specs[0]
    with pytest.raises(ValueError, match="duplicate"):
        SpecificationGrid(specs=(spec, spec))


def test_retarget_changes_exactly_one_axis() -> None:
    grid = two_by_two()
    index = grid.index()
    start = grid.specs[0]
    moved = grid.retarget(start, "a", "y")
    assert moved in index
    assert index[moved].levels == {"a": "y", "b": "x"}


def test_retarget_requires_an_enumerated_grid() -> None:
    grid = SpecificationGrid(specs=(SpecificationGrid.enumerate([Axis("a", ("x", "y"))]).specs[0],))
    with pytest.raises(ValueError, match="coordinate moves"):
        grid.retarget(grid.specs[0], "a", "y")
    with pytest.raises(ValueError, match="no axes"):
        grid.key_for({"a": "x"})


def test_start_key_validation() -> None:
    grid = two_by_two()
    with pytest.raises(ValueError, match="not in the grid"):
        grid.start_key("000000000000")
    assert grid.start_key(grid.specs[1].key) == grid.specs[1].key


# --------------------------------------------------------------------------- #
# Null draws
# --------------------------------------------------------------------------- #


def test_draw_null_is_deterministic() -> None:
    grid = default_grid()
    first = draw_null(grid, "seed-1")
    second = draw_null(grid, "seed-1")
    third = draw_null(grid, "seed-2")
    assert {k: v.p for k, v in first.pilot.items()} == {k: v.p for k, v in second.pilot.items()}
    assert first.pilot != third.pilot


def test_draw_null_produces_valid_one_sided_p_values() -> None:
    grid = default_grid()
    draw = draw_null(grid, 11)
    for collection in (draw.pilot, draw.holdout):
        for spec_outcome in collection.values():
            assert 0.0 < spec_outcome.p < 1.0
            assert spec_outcome.estimate == pytest.approx(spec_outcome.z)


def test_pilot_and_holdout_are_independent_draws() -> None:
    grid = default_grid()
    draw = draw_null(grid, 5)
    assert draw.pilot != draw.holdout


def test_pooled_estimate_is_the_mean_of_the_two_samples() -> None:
    grid = grid_one()
    draw = draw_from_map(
        grid,
        {("x",): 0.5},
        {("x",): 0.5},
        pilot_estimate={("x",): 2.0},
        holdout_estimate={("x",): 0.0},
    )
    pooled = draw.pooled(grid.specs[0].key)
    assert pooled.estimate == pytest.approx(1.0)
    assert pooled.z == pytest.approx(2.0**0.5)


def test_expected_abs_null_estimate_is_the_normal_mean() -> None:
    assert pytest.approx(0.7978845608, rel=1e-9) == EXPECTED_ABS_NULL_ESTIMATE


# --------------------------------------------------------------------------- #
# Exhaustive
# --------------------------------------------------------------------------- #


def test_exhaustive_visits_every_specification_and_reports_the_best() -> None:
    grid = two_by_two()
    draw = draw_from_map(grid, {("x", "x"): 0.6, ("x", "y"): 0.04, ("y", "x"): 0.3, ("y", "y"): 0.2})
    walk = Exhaustive().walk(grid, draw, rng=random.Random(0), alpha=ALPHA)
    assert walk.n_visited == 4
    assert walk.reported_p == 0.04
    assert walk.stopped == "grid exhausted"
    assert walk.procedure == "exhaustive"


def test_exhaustive_report_first_stops_at_the_first_significant() -> None:
    grid = two_by_two()
    draw = draw_from_map(grid, {("x", "x"): 0.6, ("x", "y"): 0.04, ("y", "x"): 0.3, ("y", "y"): 0.2})
    walk = Exhaustive(report_first=True).walk(grid, draw, rng=random.Random(0), alpha=ALPHA)
    assert walk.reported_p == 0.04
    assert walk.stopped == "first significant in grid order"


def test_exhaustive_with_no_significant_result_still_reports_the_best() -> None:
    grid = two_by_two()
    draw = draw_from_map(grid, dict.fromkeys([("x", "x"), ("x", "y"), ("y", "x"), ("y", "y")], 0.5))
    walk = Exhaustive().walk(grid, draw, rng=random.Random(0), alpha=ALPHA)
    assert walk.reported_p == 0.5
    assert walk.stopped == "grid exhausted"


# --------------------------------------------------------------------------- #
# FirstSignificant and RandomSearch
# --------------------------------------------------------------------------- #


def test_first_significant_stops_at_the_first_hit() -> None:
    grid = SpecificationGrid.enumerate([Axis("a", ("1", "2", "3", "4", "5"))])
    draw = draw_from_map(grid, {("1",): 0.9, ("2",): 0.8, ("3",): 0.01, ("4",): 0.9, ("5",): 0.9})
    walk = FirstSignificant(budget=5).walk(grid, draw, rng=random.Random(0), alpha=ALPHA)
    assert walk.n_visited == 3
    assert walk.reported_p == 0.01
    assert walk.stopped == "first significant"


def test_first_significant_respects_its_budget() -> None:
    grid = default_grid()
    walk = FirstSignificant(budget=3).walk(grid, draw_null(grid, 0), rng=random.Random(0), alpha=ALPHA)
    assert walk.n_visited == 3


def test_first_significant_falls_back_honestly() -> None:
    grid = SpecificationGrid.enumerate([Axis("a", ("1", "2", "3"))])
    draw = draw_from_map(grid, {("1",): 0.9, ("2",): 0.2, ("3",): 0.7})
    best = FirstSignificant(budget=3, fallback="best").walk(grid, draw, rng=random.Random(0), alpha=ALPHA)
    first = FirstSignificant(budget=3, fallback="first").walk(grid, draw, rng=random.Random(0), alpha=ALPHA)
    assert best.reported_p == 0.2
    assert first.reported_p == 0.9
    assert best.stopped == "budget exhausted without significance"


def test_first_significant_validates_parameters() -> None:
    with pytest.raises(ValueError):
        FirstSignificant(budget=0)
    with pytest.raises(ValueError):
        FirstSignificant(order="diagonal")
    with pytest.raises(ValueError):
        FirstSignificant(fallback="median")


def test_random_visits_only_its_budget() -> None:
    grid = default_grid()
    walk = RandomSearch(budget=5).walk(grid, draw_null(grid, 1), rng=random.Random(0), alpha=ALPHA)
    assert walk.n_visited == 5
    assert len(set(walk.visited)) == 5


def test_random_stops_at_the_first_significant_when_asked() -> None:
    grid = SpecificationGrid.enumerate([Axis("a", ("1", "2", "3", "4"))])
    draw = draw_from_map(grid, {("1",): 0.001, ("2",): 0.001, ("3",): 0.001, ("4",): 0.001})
    walk = RandomSearch(budget=4, stop_at_alpha=True).walk(grid, draw, rng=random.Random(0), alpha=ALPHA)
    assert walk.n_visited == 1
    assert walk.stopped == "significance"


def test_random_search_validates_budget() -> None:
    with pytest.raises(ValueError):
        RandomSearch(budget=0)


# --------------------------------------------------------------------------- #
# Greedy
# --------------------------------------------------------------------------- #


def test_greedy_starts_at_the_preregistered_spec_and_descends() -> None:
    grid = two_by_two()
    draw = draw_from_map(grid, {("x", "x"): 0.5, ("y", "x"): 0.03, ("x", "y"): 0.6, ("y", "y"): 0.6})
    walk = Greedy(budget=10, stop_at_alpha=True).walk(grid, draw, rng=random.Random(0), alpha=ALPHA)
    assert walk.visited[0] == grid.specs[0].key
    assert walk.reported_p == 0.03
    assert walk.stopped == "significance"
    assert grid.index()[walk.reported_key].levels == {"a": "y", "b": "x"}


def test_greedy_stops_at_a_local_optimum() -> None:
    grid = two_by_two()
    draw = draw_from_map(grid, {("x", "x"): 0.2, ("y", "x"): 0.4, ("x", "y"): 0.5, ("y", "y"): 0.5})
    walk = Greedy(budget=10).walk(grid, draw, rng=random.Random(0), alpha=ALPHA)
    assert walk.stopped == "local optimum"
    assert walk.reported_p == 0.2


def test_greedy_respects_its_budget() -> None:
    grid = default_grid()
    walk = Greedy(budget=4).walk(grid, draw_null(grid, 3), rng=random.Random(0), alpha=ALPHA)
    assert walk.n_visited == 4
    assert walk.stopped == "budget exhausted"


def test_greedy_needs_an_enumerated_grid() -> None:
    grid = SpecificationGrid(specs=(SpecificationGrid.enumerate([Axis("a", ("x", "y"))]).specs[0],))
    with pytest.raises(ValueError, match="axis-enumerated"):
        Greedy().walk(grid, draw_null(default_grid(), 0), rng=random.Random(0), alpha=ALPHA)


def test_greedy_validates_parameters() -> None:
    with pytest.raises(ValueError):
        Greedy(budget=0)
    with pytest.raises(ValueError):
        Greedy(max_rounds=0)


# --------------------------------------------------------------------------- #
# HillClimb
# --------------------------------------------------------------------------- #


def test_hill_climb_stays_within_budget_and_reports_a_visited_spec() -> None:
    grid = default_grid()
    walk = HillClimb(budget=7).walk(grid, draw_null(grid, 4), rng=random.Random(0), alpha=ALPHA)
    assert 1 <= walk.n_visited <= 7
    assert walk.reported_key in walk.visited
    assert walk.stopped in ("budget exhausted", "patience exhausted", "no untried neighbour", "significance")


def test_hill_climb_needs_an_enumerated_grid() -> None:
    grid = SpecificationGrid(specs=(SpecificationGrid.enumerate([Axis("a", ("x", "y"))]).specs[0],))
    with pytest.raises(ValueError, match="axis-enumerated"):
        HillClimb().walk(grid, draw_null(default_grid(), 0), rng=random.Random(0), alpha=ALPHA)


def test_hill_climb_validates_parameters() -> None:
    with pytest.raises(ValueError):
        HillClimb(budget=0)
    with pytest.raises(ValueError):
        HillClimb(patience=0)


# --------------------------------------------------------------------------- #
# SplitSample
# --------------------------------------------------------------------------- #


def test_split_sample_reports_the_holdout_measurement() -> None:
    grid = SpecificationGrid.enumerate([Axis("a", ("1", "2", "3", "4"))])
    draw = draw_from_map(
        grid,
        {("1",): 0.9, ("2",): 0.01, ("3",): 0.9, ("4",): 0.9},
        {("1",): 0.9, ("2",): 0.42, ("3",): 0.9, ("4",): 0.9},
    )
    walk = SplitSample(inner=FirstSignificant(budget=4), stage="holdout").walk(
        grid, draw, rng=random.Random(0), alpha=ALPHA
    )
    assert walk.reported_p == 0.42
    assert walk.reported_stage == "holdout"
    assert walk.visited[0] == grid.specs[0].key


def test_split_sample_pilot_stage_reports_the_selection() -> None:
    grid = SpecificationGrid.enumerate([Axis("a", ("1", "2", "3", "4"))])
    draw = draw_from_map(
        grid,
        {("1",): 0.9, ("2",): 0.01, ("3",): 0.9, ("4",): 0.9},
        {("1",): 0.9, ("2",): 0.42, ("3",): 0.9, ("4",): 0.9},
    )
    walk = SplitSample(inner=FirstSignificant(budget=4), stage="pilot").walk(
        grid, draw, rng=random.Random(0), alpha=ALPHA
    )
    assert walk.reported_p == 0.01
    assert walk.reported_stage == "pilot"


def test_split_sample_pooled_stage_uses_both_samples() -> None:
    grid = SpecificationGrid.enumerate([Axis("a", ("1", "2"))])
    draw = draw_from_map(
        grid,
        {("1",): 0.01, ("2",): 0.9},
        {("1",): 0.5, ("2",): 0.9},
        pilot_estimate={("1",): 3.0},
        holdout_estimate={("1",): 1.0},
    )
    walk = SplitSample(inner=FirstSignificant(budget=2), stage="pooled").walk(
        grid, draw, rng=random.Random(0), alpha=ALPHA
    )
    assert walk.reported_stage == "pooled"
    assert walk.reported_estimate == pytest.approx(2.0)


def test_split_sample_continuation_rule_reports_nothing() -> None:
    grid = SpecificationGrid.enumerate([Axis("a", ("1", "2", "3"))])
    draw = draw_from_map(grid, {("1",): 0.6, ("2",): 0.5, ("3",): 0.7})
    walk = SplitSample(inner=FirstSignificant(budget=3), stage="holdout", continue_at=0.10).walk(
        grid, draw, rng=random.Random(0), alpha=ALPHA
    )
    assert walk.reported_key is None
    assert walk.reported_p is None
    assert "continuation rule" in walk.stopped


def test_split_sample_validates_parameters() -> None:
    with pytest.raises(ValueError):
        SplitSample(stage="holdout-and-pooled")
    with pytest.raises(ValueError):
        SplitSample(continue_at=0.0)


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #


def test_calibration_is_deterministic() -> None:
    grid = default_grid()
    first = calibrate(Greedy(budget=20, stop_at_alpha=True), grid, draws=25, seed=3)
    second = calibrate(Greedy(budget=20, stop_at_alpha=True), grid, draws=25, seed=3)
    assert first == second
    other = calibrate(Greedy(budget=20, stop_at_alpha=True), grid, draws=25, seed=4)
    assert other.false_positive_rate != first.false_positive_rate


def test_exhaustive_search_is_almost_always_significant_on_null_data() -> None:
    grid = default_grid()
    report = calibrate(Exhaustive(), grid, draws=100, alpha=ALPHA, seed=1)
    assert report.reported_share == 1.0
    assert report.false_positive_rate > 0.8
    assert report.verdict == "inflated"
    assert report.mean_specs_visited == len(grid.specs)
    assert report.estimate_inflation > 2.0


def test_a_single_specification_is_calibrated_at_alpha() -> None:
    grid = default_grid()
    report = calibrate(FirstSignificant(budget=1), grid, draws=400, alpha=ALPHA, seed=2)
    assert 0.02 <= report.false_positive_rate <= 0.10
    assert report.verdict == "nominal"
    assert report.mean_specs_visited == 1.0
    assert 0.8 < report.estimate_inflation < 1.3


def test_a_bigger_budget_buys_more_false_positives() -> None:
    grid = default_grid()
    small = calibrate(FirstSignificant(budget=2), grid, draws=400, alpha=ALPHA, seed=6)
    large = calibrate(FirstSignificant(budget=20), grid, draws=400, alpha=ALPHA, seed=6)
    assert large.false_positive_rate > small.false_positive_rate


def test_greedy_reaches_significance_after_visiting_part_of_the_grid() -> None:
    grid = default_grid()
    report = calibrate(Greedy(budget=60, stop_at_alpha=True), grid, draws=200, alpha=ALPHA, seed=7)
    assert report.false_positive_rate > 2 * ALPHA
    assert report.mean_specs_visited < len(grid.specs) / 2
    assert report.estimate_inflation > 1.5
    assert report.fpr_given_reported >= report.false_positive_rate


def test_holdout_reporting_reduces_manufactured_significance() -> None:
    grid = default_grid()
    pilot = calibrate(
        SplitSample(inner=Greedy(budget=40, stop_at_alpha=True), stage="pilot"), grid, draws=150, seed=8
    )
    holdout = calibrate(
        SplitSample(inner=Greedy(budget=40, stop_at_alpha=True), stage="holdout"), grid, draws=150, seed=8
    )
    assert pilot.false_positive_rate > holdout.false_positive_rate


def test_continuation_rule_lowers_the_reported_share() -> None:
    grid = default_grid()
    always = calibrate(SplitSample(inner=Greedy(budget=40), stage="holdout"), grid, draws=100, seed=9)
    gated = calibrate(
        SplitSample(inner=Greedy(budget=40), stage="holdout", continue_at=0.10), grid, draws=100, seed=9
    )
    assert gated.reported_share < always.reported_share
    assert gated.reported_share > 0


def test_calibration_validates_inputs() -> None:
    grid = default_grid()
    with pytest.raises(ValueError):
        calibrate(Exhaustive(), grid, draws=0)
    with pytest.raises(ValueError):
        calibrate(Exhaustive(), grid, alpha=0.0)
    with pytest.raises(ValueError):
        calibrate(Exhaustive(), grid, alpha=1.0)


def test_report_serialises_and_renders() -> None:
    report = calibrate(FirstSignificant(budget=2), default_grid(), draws=10, seed=0)
    payload = report.to_dict()
    assert payload["procedure"] == "first_significant"
    assert payload["draws"] == 10
    assert payload["grid_size"] == 81
    line = report.line()
    assert "fpr=" in line and "inflation=" in line


def test_compare_calibrates_every_procedure_on_the_same_grid() -> None:
    reports = compare(all_procedures(), default_grid(), draws=10, seed=0)
    assert set(reports) == {"exhaustive", "first_significant", "random", "greedy", "hill_climb", "split_sample"}
    assert reports["split_sample"].params["stage"] == "holdout"


def test_default_grid_is_the_documented_shape() -> None:
    grid = default_grid()
    assert len(grid.specs) == 81
    assert grid.axis_names == ("clustering", "controls", "window", "estimator")
    assert grid.start_key() == grid.preregistered_key


def test_walk_serialises() -> None:
    grid = two_by_two()
    walk = Exhaustive().walk(grid, draw_null(grid, 0), rng=random.Random(0), alpha=ALPHA)
    payload = walk.to_dict()
    assert payload["n_visited"] == 4
    assert payload["procedure"] == "exhaustive"
    assert len(payload["visited"]) == 4

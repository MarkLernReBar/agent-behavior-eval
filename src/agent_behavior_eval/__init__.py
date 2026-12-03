"""agent-behavior-eval: measure agent behaviour change without manufacturing a win.

Three surfaces, one rule each:

``paired_arm``           a control/treatment pair proves nothing until the
                         measuring instrument is exercised in both directions,
                         including a submitted test's failure on the unpatched baseline.
``experiment_contract``  an absent measurement is not a zero, and no receipt is
                         issued from one.
``search_procedures``    a sequential search's false-positive rate is measured by
                         replaying that search on null data, not assumed.
"""

from __future__ import annotations

from .experiment_contract import (
    AAReport,
    DecisionReceipt,
    Direction,
    GuardResult,
    Manifest,
    MeasurementError,
    MetricContract,
    Mode,
    Observation,
    Status,
    Verdict,
    aa_variance,
    check_guard,
    decide,
    observation_from_mapping,
    parse_observation,
    parse_stdout,
)
from .paired_arm import (
    CommandResult,
    ControlCheck,
    ControlPlan,
    ControlReport,
    Pair,
    PairManifest,
    PairVerification,
    hash_tree,
    prepare_pair,
    restore_baseline,
    run_command,
    sample_control_plan,
    sample_workspace,
    verify_controls,
    verify_pair,
)
from .search_procedures import (
    Axis,
    Exhaustive,
    FirstSignificant,
    Greedy,
    HillClimb,
    NullDraw,
    NullReport,
    RandomSearch,
    SpecificationGrid,
    SplitSample,
    Walk,
    all_procedures,
    calibrate,
    compare,
    default_grid,
    draw_null,
)

__version__ = "0.1.0"

__all__ = [
    "AAReport",
    "Axis",
    "CommandResult",
    "ControlCheck",
    "ControlPlan",
    "ControlReport",
    "DecisionReceipt",
    "Direction",
    "Exhaustive",
    "FirstSignificant",
    "Greedy",
    "GuardResult",
    "HillClimb",
    "Manifest",
    "MeasurementError",
    "MetricContract",
    "Mode",
    "NullDraw",
    "NullReport",
    "Observation",
    "Pair",
    "PairManifest",
    "PairVerification",
    "RandomSearch",
    "SpecificationGrid",
    "SplitSample",
    "Status",
    "Verdict",
    "Walk",
    "__version__",
    "aa_variance",
    "all_procedures",
    "calibrate",
    "check_guard",
    "compare",
    "decide",
    "default_grid",
    "draw_null",
    "hash_tree",
    "observation_from_mapping",
    "parse_observation",
    "parse_stdout",
    "prepare_pair",
    "restore_baseline",
    "run_command",
    "sample_control_plan",
    "sample_workspace",
    "verify_controls",
    "verify_pair",
]

"""Per-environment outcome codes of the Newton solve."""

from enum import IntEnum


class SolveStatus(IntEnum):
    """Final outcome of one environment's solve, stored in `ls_status`.

    `DrakeSolveResult.ls_status` holds one code per environment. CONVERGED
    always accompanies `converged_env == 1` and takes precedence over
    line-search errors. Other outcomes return the last accepted iterate, or
    the initial velocity if the solver accepted no step.
    """

    CONVERGED = 0
    """The gradient, Newton-decrement, or step-size criterion passed."""
    REJECTED_DIRECTION = -2
    """The direction was not descending, or no step α > 0 was found."""
    STAGNATION = -3
    """The step fell to float32 resolution before any criterion passed."""
    NEWTON_ITERATION_LIMIT = -4
    """`newton_max_iterations` was reached without convergence."""
    LINE_SEARCH_ITERATION_LIMIT = -5
    """The line search reached its iteration limit."""

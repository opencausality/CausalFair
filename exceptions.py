"""CausalFair custom exception hierarchy.

All exceptions inherit from CausalFairError so callers can catch them with a
single ``except CausalFairError`` clause if desired.
"""

from __future__ import annotations


class CausalFairError(Exception):
    """Base exception for all CausalFair errors.

    Attributes
    ----------
    message:
        Human-readable description of what went wrong.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message

    def __str__(self) -> str:
        return self.message


class DataLoadError(CausalFairError):
    """Raised when a dataset or DAG file cannot be loaded or parsed.

    Examples
    --------
    - CSV file not found or is malformed
    - JSON DAG file has unexpected structure
    - Required columns are missing from the dataset
    """


class GraphDiscoveryError(CausalFairError):
    """Raised when automatic DAG discovery fails.

    Examples
    --------
    - The resulting skeleton contains unresolvable cycles
    - The dataset has insufficient rows for reliable structure learning
    - Protected attributes or decision variable are not found in the data
    """


class AuditError(CausalFairError):
    """Raised when the fairness audit cannot be completed.

    Examples
    --------
    - No path exists from a protected attribute to the decision variable
    - Effect estimation fails due to near-singular data matrices
    - Incompatible graph and dataset column sets
    """

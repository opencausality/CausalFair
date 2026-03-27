"""CausalFair — causal path auditing for AI fairness and regulatory compliance.

Distinguishes legitimate causal paths (gender → experience → salary is acceptable)
from illegitimate ones (gender → salary directly is discrimination).

Goes beyond statistical fairness metrics by reasoning about causal mechanisms.
Aligned with EU AI Act (2026) and South Korea AI Framework Act (Jan 2026).
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "CausalFair Contributors"
__license__ = "MIT"

__all__ = ["__version__", "__author__", "__license__"]

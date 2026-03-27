"""Path legitimacy assessment and violation severity scoring.

A path is considered *legitimate* when the causal influence of a protected
attribute on a decision variable flows only through variables that are
independently justifiable (e.g. job-relevant qualifications).

Legal framework references:
- EU AI Act Art. 9 (risk management) and Annex III (high-risk AI)
- GDPR Art. 22 (automated decision-making)
- US EEOC 80% rule (adverse impact)
- South Korea AI Framework Act §12 (algorithmic discrimination)
"""

from __future__ import annotations

import logging
from typing import Literal

from causalfair.data.schema import CausalPath, ProtectedAttribute

logger = logging.getLogger("causalfair.paths.legitimacy")


def is_path_legitimate(
    path: list[str],
    path_type: Literal["DIRECT", "INDIRECT", "SPURIOUS"],
    protected_attr: ProtectedAttribute,
) -> bool:
    """Determine whether a causal path is legally and ethically legitimate.

    Decision rules
    --------------
    DIRECT paths
        **Never legitimate.** A direct effect of a protected attribute on the
        decision variable (with no mediators) is direct discrimination regardless
        of effect size.  E.g. gender → hired_probability.

    INDIRECT paths
        Legitimate **only if** *every* intermediate node is listed in
        ``protected_attr.legitimate_mediators``.
        Example: gender → experience_years → hired is legitimate when
        experience_years is declared a legitimate mediator (it is job-relevant).
        But gender → interview_score → hired is illegitimate when interview_score
        is NOT in legitimate_mediators (it may encode interviewer bias).

    SPURIOUS paths
        Legitimate by default.  Spurious paths pass through common causes
        (confounders), not through the protected attribute's causal mechanism.
        They represent confounding, not discrimination.

    Parameters
    ----------
    path:
        Ordered list of node names.
    path_type:
        Classification of the path (DIRECT / INDIRECT / SPURIOUS).
    protected_attr:
        Configuration for the protected attribute, including its legitimate mediators.

    Returns
    -------
    bool
        True if the path is legitimate; False if it constitutes discrimination.
    """
    if path_type == "DIRECT":
        logger.debug(
            "Path %s is DIRECT → ILLEGITIMATE (direct discrimination).",
            " → ".join(path),
        )
        return False

    if path_type == "SPURIOUS":
        logger.debug(
            "Path %s is SPURIOUS → LEGITIMATE (confounding, not discrimination).",
            " → ".join(path),
        )
        return True

    # INDIRECT path: check each mediator
    if len(path) < 3:
        # Edge case: indirect path with < 3 nodes is essentially direct
        return False

    intermediate_nodes = path[1:-1]
    legitimate_set = set(protected_attr.legitimate_mediators)

    for node in intermediate_nodes:
        if node not in legitimate_set:
            logger.debug(
                "Path %s is INDIRECT but mediator '%s' is NOT in legitimate_mediators "
                "%s → ILLEGITIMATE.",
                " → ".join(path),
                node,
                legitimate_set,
            )
            return False

    logger.debug(
        "Path %s is INDIRECT and all mediators %s are legitimate → LEGITIMATE.",
        " → ".join(path),
        intermediate_nodes,
    )
    return True


def get_violation_severity(
    path: CausalPath,
    effect_size: float,
) -> Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
    """Determine violation severity from path type and standardised effect size.

    Severity matrix
    ---------------
    +-------------+---------+--------+--------+
    | path_type   | |e|≥0.3 | |e|≥0.1 | else  |
    +-------------+---------+--------+--------+
    | DIRECT      | CRITICAL| HIGH   | HIGH   |
    | INDIRECT    | HIGH    | MEDIUM | LOW    |
    | SPURIOUS    | MEDIUM  | LOW    | LOW    |
    +-------------+---------+--------+--------+

    Note: SPURIOUS violations are unusual (spurious paths are normally
    legitimate); they are included for completeness.

    Parameters
    ----------
    path:
        The classified causal path.
    effect_size:
        Absolute standardised effect size (|beta product|).

    Returns
    -------
    Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    """
    abs_effect = abs(effect_size)
    path_type = path.path_type

    if path_type == "DIRECT":
        if abs_effect >= 0.3:
            severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"] = "CRITICAL"
        else:
            severity = "HIGH"
    elif path_type == "INDIRECT":
        if abs_effect >= 0.3:
            severity = "HIGH"
        elif abs_effect >= 0.1:
            severity = "MEDIUM"
        else:
            severity = "LOW"
    else:  # SPURIOUS
        if abs_effect >= 0.3:
            severity = "MEDIUM"
        else:
            severity = "LOW"

    logger.debug(
        "Path %s (type=%s, |effect|=%.4f) → severity=%s",
        " → ".join(path.nodes),
        path_type,
        abs_effect,
        severity,
    )
    return severity

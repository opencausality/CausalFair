<div align="center">

# CausalFair

**Causal path auditing for AI fairness and regulatory compliance.**

Go beyond statistical parity — find and fix the *causal mechanisms* behind AI bias.

[![CI](https://github.com/opencausality/causalfair/actions/workflows/ci.yml/badge.svg)](https://github.com/opencausality/causalfair/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## What is CausalFair?

CausalFair audits AI models for **causal fairness** — distinguishing *legitimate* causal paths
from *illegitimate* ones in the relationship between protected attributes (gender, race, age)
and model decisions.

```
Protected attribute (gender)
         │
         ├──────────────────────────────────────────────┐
         │ LEGITIMATE path                               │ ILLEGITIMATE path
         ▼                                               ▼
 experience_years ──► interview_score ──► hired   gender ──────────────► hired
 (gender affects                                   (direct discrimination —
  experience through                                no mediator justifies this)
  societal factors)
```

CausalFair finds all paths, classifies them, estimates their effect sizes, identifies violations,
and suggests targeted remediations.

### Key Features

- 🔍 **Path discovery** — finds all causal paths from protected attributes to model decisions
- 📊 **Path classification** — DIRECT, INDIRECT, SPURIOUS
- ⚖️ **Legitimacy assessment** — you define which mediators are acceptable; CausalFair enforces it
- 📐 **Effect decomposition** — total effect split into direct + indirect components
- 🔧 **Remediations** — specific, actionable suggestions per violation
- 📋 **Regulatory alignment** — EU AI Act (2026), South Korea AI Framework Act (Jan 2026)
- 🏠 **Local-first** — no API key required

---

## Why Statistical Fairness Metrics Aren't Enough

Fairlearn, AIF360, and similar tools measure *statistical properties* of model outputs.
They can tell you that a model has a 12% demographic parity gap. They cannot tell you
*why* the gap exists or whether it is legally permissible.

**The key distinction**: some causal paths from protected attributes to decisions are
*legitimate* (part of a justified business criterion) and some are *illegitimate* (direct discrimination).

| | Fairlearn / AIF360 | CausalFair |
|---|---|---|
| **What it measures** | Output distribution parity | Causal path effects |
| **Identifies WHY** | ❌ | ✅ |
| **Direct vs indirect effects** | ❌ Not distinguished | ✅ Path-specific decomposition |
| **Legitimate paths** | ❌ No concept of legitimacy | ✅ User-configurable mediator rules |
| **Actionable fix** | "Apply a fairness constraint" | "Block the gender→hired direct path specifically" |
| **Regulatory evidence** | Statistical report | Causal pathway audit |

### Concrete Example

**Scenario**: Hiring algorithm audit.

**Statistical fairness tools output:**
> Demographic parity gap: 0.14 (men hired at 14% higher rate)

That tells you *that* there's a gap, but not whether it's illegal or how to fix it.

**CausalFair output:**
```
Causal Fairness Audit — Hiring Model
══════════════════════════════════════

Protected attribute: gender
Decision variable: hired

Causal paths found: 4

Path 1: gender → experience_years → hired
  Type: INDIRECT
  Legitimate: ✅ YES (experience_years is an accepted mediator)
  Effect: +0.043 (gender → hired through experience)
  Interpretation: Men have slightly more experience on average.
                  This indirect path is defensible as job-relevant.

Path 2: gender → interview_score → hired
  Type: INDIRECT
  Legitimate: ⚠️ CONTESTED (interview_score not in accepted mediators)
  Effect: +0.031 (gender → hired through interview score)
  Interpretation: Possible interviewer bias. interview_score is endogenous
                  to gender — this path should be investigated.

Path 3: gender → hired  [DIRECT]
  Type: DIRECT
  Legitimate: ❌ NO (direct paths from protected attributes are never legitimate)
  Effect: +0.087  ← CRITICAL VIOLATION
  p-value: 0.001
  Interpretation: Gender has a direct causal effect on hiring decisions
                  independent of any job-relevant criteria.

Path 4: gender ← parental_income → hired  [SPURIOUS]
  Type: SPURIOUS (common cause)
  Legitimate: ✅ N/A (spurious paths are not causal — no action needed)

Effect decomposition:
  Total effect of gender on hiring:  +0.161
  Direct (illegitimate) effect:       +0.087  (54% of total)
  Indirect via experience:            +0.043  (27% of total — legitimate)
  Indirect via interview score:       +0.031  (19% of total — contested)

Statistical metrics (for comparison):
  Demographic parity difference: 0.161
  Disparate impact ratio: 1.23

Violations found: 1 CRITICAL, 1 CONTESTED

Recommendations:
  [CRITICAL] Remove gender signal from hiring decision:
    Option A: Add gender as a covariate in model training (adversarial debiasing)
    Option B: Audit and retrain the model excluding direct gender influence
    Option C: Apply post-processing calibration on final scores

  [CONTESTED] Investigate interview_score for proxy bias:
    Conduct internal audit of interview scoring rubrics for gender-correlated criteria
    Consider structured interview protocols to reduce subjective scoring
```

---

## EU AI Act Alignment

The EU AI Act (enforcement ramping 2026) classifies hiring AI as **high-risk** and requires:
- Documentation of fairness testing methodology
- Evidence that protected attributes do not cause discriminatory outcomes
- Auditability of model decisions

CausalFair produces **causal pathway audit reports** that address these requirements directly.
Statistical fairness reports (demographic parity, equalized odds) are insufficient for causal
explainability mandates — they show *that* a gap exists, not *why* it exists or what the
causal mechanism is.

---

## Installation

```bash
pip install causalfair
# or
uv add causalfair
```

**Requirements**: Python 3.10+. No API key required.

---

## Quick Start

### 1. Run a causal fairness audit

```bash
causalfair audit \
  --data hiring.csv \
  --protected gender \
  --decision hired \
  --dag hiring_dag.json \
  --legitimate-mediators experience_years education
```

### 2. Auto-discover the causal DAG

```bash
causalfair audit \
  --data hiring.csv \
  --protected gender \
  --decision hired \
  --auto-discover
```

### 3. Just show the causal paths

```bash
causalfair paths \
  --data hiring.csv \
  --protected gender \
  --decision hired \
  --dag hiring_dag.json
```

### 4. Save and format a report

```bash
causalfair audit ... --output audit.json
causalfair report --audit audit.json --format text
```

---

## CLI Reference

```bash
# Full causal fairness audit
causalfair audit \
  --data dataset.csv \
  --protected ATTR [--protected ATTR2 ...] \
  --decision OUTCOME \
  --dag dag.json \
  [--legitimate-mediators VAR1 VAR2 ...] \
  [--auto-discover] \
  [--show] \
  [--output audit.json]

# Discover DAG automatically
causalfair discover --data dataset.csv --protected ATTR --decision OUTCOME

# Show causal paths only
causalfair paths --data dataset.csv --protected ATTR --decision OUTCOME --dag dag.json

# Format an existing audit report
causalfair report --audit audit.json [--format text|json]

# REST API
causalfair serve --port 8000
```

---

## Architecture

```
dataset.csv + dag.json
        │
        ▼
┌──────────────────┐
│  DAG Loader /    │  ← Load user-specified DAG, or auto-discover
│  Discoverer      │    via partial correlation tests
└──────────────────┘
        │ nx.DiGraph
        ▼
┌──────────────────┐
│  Path Finder     │  ← Enumerate all simple paths from
│                  │    protected attr → decision in DAG
└──────────────────┘
        │ list[path]
        ▼
┌──────────────────┐
│  Path Classifier │  ← DIRECT: no mediators
│                  │    INDIRECT: through mediators
│                  │    SPURIOUS: through common cause
└──────────────────┘
        │
        ▼
┌──────────────────┐
│ Legitimacy Check │  ← Legitimate if all mediators in
│                  │    user's accepted mediator list
└──────────────────┘
        │
        ▼
┌──────────────────┐
│ Effect Estimator │  ← Product of regression coefficients
│                  │    along path (mediation analysis)
└──────────────────┘
        │
        ▼
┌──────────────────┐
│  Audit Engine    │  ← Assemble AuditReport, classify
│  + Remediations  │    violations by severity, suggest fixes
└──────────────────┘
```

---

## What Makes a Causal Path Legitimate?

You decide. CausalFair provides the framework:

```bash
# experience_years and education are legitimate mediators
# (gender may affect these through societal factors, but they are job-relevant)
causalfair audit \
  --protected gender \
  --legitimate-mediators experience_years education job_test_score
```

**Rules CausalFair enforces:**
- **DIRECT paths** are *never* legitimate. If `gender → hired` with no mediator, that's direct discrimination.
- **INDIRECT paths** are legitimate *only if all mediators are in your accepted list*.
- **SPURIOUS paths** (through common causes/confounders) are not causal — no action needed.

---

## DAG Specification Format

```json
{
  "nodes": ["gender", "experience_years", "education", "interview_score", "hired"],
  "edges": [
    ["gender", "experience_years"],
    ["gender", "interview_score"],
    ["gender", "hired"],
    ["experience_years", "hired"],
    ["education", "hired"],
    ["interview_score", "hired"]
  ]
}
```

---

## Configuration

```env
CAUSALFAIR_SIGNIFICANCE_LEVEL=0.05  # p-value threshold for significant effects
CAUSALFAIR_AUTO_DISCOVER=false       # auto-discover DAG if no dag.json provided
CAUSALFAIR_EFFECT_THRESHOLD=0.05     # minimum effect size to report
CAUSALFAIR_LOG_LEVEL=INFO
```

---

## Data Model

```python
@dataclass
class CausalPath:
    nodes: list[str]
    path_type: str          # "DIRECT", "INDIRECT", "SPURIOUS"
    is_legitimate: bool
    causal_effect: float
    p_value: float
    explanation: str

@dataclass
class AuditReport:
    protected_attributes: list[str]
    decision_variable: str
    all_paths: list[CausalPath]
    violations: list[FairnessViolation]
    decompositions: list[PathDecomposition]
    statistical_metrics: StatisticalFairnessMetrics
    overall_verdict: str    # "FAIR", "UNFAIR", "PARTIAL"
    recommendations: list[str]
```

---

## Philosophy

CausalFair is built on the principle that **AI fairness requires causal understanding**.

- 🏠 **Local-first**: Ollama default — your data never leaves your machine
- 🔓 **Open source**: All causal path analysis logic is MIT licensed
- 🚫 **No telemetry**: Zero data collection
- ⚖️ **Causal, not statistical**: Path-specific effects, not aggregate distribution gaps

---

## Contributing

CausalFair is free for research, compliance, and educational use.
If you're building commercial AI auditing tools on top of CausalFair, consider contributing
domain-specific DAG templates (hiring, lending, healthcare) back to the community.

*"Fairness is a causal property, not a statistical one."*

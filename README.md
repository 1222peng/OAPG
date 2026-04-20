<div align="center">

# One Adapter Per Grade: Boundary-Specialized Fine-Tuning for Readability Assessment

### OAPG

*Anonymous review package with core method code, baselines, and a lightweight runnable layout*

<p>
  <img src="https://img.shields.io/badge/Status-Anonymous%20Review-111827?style=flat-square" alt="Anonymous Review">
  <img src="https://img.shields.io/badge/Task-Readability%20Assessment-0f766e?style=flat-square" alt="Task">
  <img src="https://img.shields.io/badge/Method-Boundary--Specialized%20Adapters-7c2d12?style=flat-square" alt="Method">
  <img src="https://img.shields.io/badge/Package-Code%20%2B%20Baselines%20%2B%20Paper-334155?style=flat-square" alt="Package">
</p>

</div>

> **OAPG** treats readability assessment as a sequence of **grade-boundary decisions** rather than a single flat classification problem.  
> By assigning **one adapter per grade**, the framework learns boundary-specialized behaviors that are easier to inspect, easier to aggregate, and better aligned with the ordinal nature of readability labels.

## Overview

Readability levels are inherently ordinal: the most difficult decisions usually happen at the boundaries between neighboring grades. OAPG is built around the idea that these boundaries should not all be compressed into one shared decision surface. Instead, each grade receives its own specialist adapter, and the final prediction is obtained by aggregating the structured judgments of those grade-specific components.

This repository is organized as an **anonymous review package**. It contains:

- the core OAPG inference code
- the comparison baselines used in the study
- a lightweight sample dataset for smoke testing
- the accompanying manuscript PDF

The goal is to make both the **method intuition** and the **experimental framing** legible at a glance.

## Key Idea

| Perspective | Unified Classifier | OAPG |
| --- | --- | --- |
| Grade modeling | One model handles every transition jointly | One adapter specializes in one grade boundary |
| Ordinal ambiguity | All neighboring confusions are entangled | Boundary-specific signals are separated |
| Decision path | Final label is often opaque | Final grade is derived from explicit per-grade judgments |
| Interpretability | Mostly post hoc | More structurally inspectable from the prediction process itself |

## Method At A Glance

OAPG follows a simple but structured pipeline:

1. A text sample is routed to multiple **grade-specialized agents**.
2. Each agent evaluates the sample from the perspective of its assigned grade.
3. These local judgments form a boundary-sensitive decision pattern.
4. The pattern is mapped to the final readability label.

From the implementation side, the current review package exposes this logic through [`code/OAPG.py`](code/OAPG.py), where the per-grade outputs are collected and converted into the final degree prediction.

## Why The Design Matters

The central motivation behind OAPG is that readability labels are not merely categorical; they are **ordered and adjacent**. A model that treats the whole task as a single undifferentiated classification problem may blur exactly the distinctions that matter most. OAPG instead emphasizes **specialization at the boundaries**, allowing each adapter to focus on a narrower local regime while still participating in a shared final decision.

This gives the framework three appealing properties:

- **specialization**: each adapter concentrates on a more localized readability signal
- **transparency**: the final prediction can be traced back to a structured set of intermediate judgments
- **ordinal awareness**: the model design better reflects the geometry of neighboring grade levels

## Repository Highlights

| Component | Purpose |
| --- | --- |
| `code/OAPG.py` | Main OAPG inference entry point |
| `code/utils/degree.py` | Grade-specific local endpoint wrapper |
| `code/test.py` | Evaluation utility for saved prediction JSON files |
| `data/sample/oapg_sample.json` | Minimal smoke-test dataset |
| `baselines/` | Comparison methods used for experimental evaluation |
| `EAAI (13).pdf` | Manuscript included for anonymous review |

## Baselines Included

The review package now includes a dedicated [`baselines/`](baselines) directory with runnable comparison methods.

| Baseline | Directory | Implementation Cue |
| --- | --- | --- |
| Lee et al. (2021) | `baselines/lee2021_code` | hybrid BERT + handcrafted feature pipeline |
| Li et al. (2022) | `baselines/li2022_code` | feature projection + length-balanced loss |
| RA2SP | `baselines/ra2sp_code` | teacher-style readability modeling |
| Zeng soft-label method | `baselines/zeng_soft_code` | ordinal soft-label training |
| InterpretARA / plain-BERT utilities | `baselines/zeng-2024_code` | segment-aware and plain BERT comparison code |

For a compact summary of these directories and their run entry points, see [`baselines/README.md`](baselines/README.md).

## Runtime Assumptions For OAPG

The current OAPG inference path assumes that four local OpenAI-compatible endpoints are already running:

- `http://localhost:8000`
- `http://localhost:8001`
- `http://localhost:8002`
- `http://localhost:8003`

If your setup uses different ports, update [`code/utils/degree.py`](code/utils/degree.py).

## Quick Start

```bash
pip install -r requirements.txt
python code/OAPG.py --input-file data/sample/oapg_sample.json --output-dir outputs
python code/test.py --input-dir outputs
```

`code/OAPG.py` accepts flexible schemas:

- text field: `text`, `input`, or `source`
- label field: `label`, `grade`, or `output`

## Review-Oriented Layout

```text
OAPG-review/
|-- code/
|   |-- OAPG.py
|   |-- data.py
|   |-- test.py
|   `-- utils/
|       |-- config.json
|       `-- degree.py
|-- baselines/
|   |-- README.md
|   |-- lee2021_code/
|   |-- li2022_code/
|   |-- ra2sp_code/
|   |-- zeng-2024_code/
|   `-- zeng_soft_code/
|-- data/
|   |-- README.md
|   `-- sample/
|       `-- oapg_sample.json
|-- EAAI (13).pdf
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Reading Path For Reviewers

If you want the fastest path through the repository:

1. Start with this README for the core idea and package layout.
2. Open [`code/OAPG.py`](code/OAPG.py) to inspect the prediction flow.
3. Check [`code/utils/degree.py`](code/utils/degree.py) to see how grade-specific endpoints are queried.
4. Browse [`baselines/README.md`](baselines/README.md) for the comparison setup.
5. Use `EAAI (13).pdf` for the full manuscript context.

## Anonymous Review Notes

- The repository is structured for anonymous inspection.
- No author names or affiliations are introduced in the package documentation.
- The included sample dataset is only for structure verification and smoke testing, not for full-scale experimental reproduction.

## Closing Remark

OAPG is built on a simple but consequential intuition:  
**readability boundaries deserve dedicated specialists**.

This repository is designed to make that intuition visible in both the code and the experimental layout.

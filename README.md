# SA-CCR: Structure-Aware Cross-Chunk Event Reconstruction

SA-CCR is an end-to-end runtime repository for reconstructing experimental events from cross-chunk evidence in lactic acid fermentation literature. This GitHub release keeps the core code, configurations, processed benchmark-ready data, and model/training pipeline needed to run the project, while excluding generated manuscripts, presentations, and experiment output artifacts.

## Highlights

- Structure-aware cross-chunk event reconstruction for fragmented scientific literature.
- Semi-supervised pairwise linking with teacher pseudo-labels and event-silver supervision.
- Conflict-constrained clustering with anchor gating and hard biological consistency checks.
- End-to-end runnable pipeline from fragment preparation to event export and evaluation.
- Extended analysis scripts for ablation, calibration, ranking, error analysis, dataset statistics, and cross-paper generalization.

## Repository Layout

```text
.
├── configs/                  # Pipeline and experiment configurations
├── data/                     # Processed registries and benchmark-ready inputs
├── docs/                     # Protocol notes and annotation-related docs
├── models/                   # Optional trained model artifacts
├── scripts/                  # End-to-end pipeline scripts by phase
└── requirements.txt
```

## Pipeline Overview

1. Phase 1: Parse papers, build chunk registry, and extract event-related fragments.
2. Phase 2: Build pairwise features and train semi-supervised structure-aware linkers.
3. Phase 3: Run greedy clustering with structural gates and hard conflict constraints.
4. Phase 4: Normalize event fields, detect anomalies, and compute confidence scores.
5. Phase 5: Run baselines, ablations, significance tests, generalization analysis, and export local results.

## Quick Start

### 1) Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Configure API for extraction steps

Copy `env.example.sh` to `env.sh` locally and fill in your own credentials:

```bash
export OPENAI_API_KEY="YOUR_KEY"
export OPENAI_BASE_URL="YOUR_BASE_URL"
export MODEL_NAME="gpt-5.4-mini"
```

### 3) Run the core reproducible pipeline

```bash
source env.sh
bash scripts/run_repro_core_no_llm.sh
```

### 4) Run extended analyses locally

```bash
.venv/bin/python scripts/05_phase5_experiments/12_generate_all_figures.py
.venv/bin/python scripts/05_phase5_experiments/14_error_analysis.py
.venv/bin/python scripts/05_phase5_experiments/16_dataset_statistics.py
.venv/bin/python scripts/05_phase5_experiments/17_generalization_experiments.py
.venv/bin/python scripts/05_phase5_experiments/18_visualize_generalization.py
.venv/bin/python scripts/05_phase5_experiments/19_generate_presentation_cn.py
```

## What Is Included

- runnable scripts for all phases
- processed benchmark-ready data and registries
- configuration files
- optional model artifacts for linking
- protocol and annotation-related documentation

## What Is Excluded From This GitHub Release

- generated papers and manuscript assets
- presentation files and speaker notes
- generated figures, tables, and cached experiment outputs
- transient logs and local runtime files

All of the above can be regenerated locally by running the corresponding scripts.

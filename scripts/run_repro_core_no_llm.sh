#!/usr/bin/env bash
set -euo pipefail

cd /home/syyyy/桌面/codex_text
source env.sh
export PYTHONPATH=.

echo "[1/11] build event-silver pseudo labels"
.venv/bin/python scripts/02_phase2_linking/10_build_event_silver_pair_labels.py

echo "[2/11] train semisup linker"
.venv/bin/python scripts/02_phase2_linking/08_train_lightgbm_linker_semisup.py

echo "[3/11] score pairwise with semisup model"
.venv/bin/python scripts/02_phase2_linking/09_score_pairwise_candidates_semisup.py

echo "[4/11] evaluate pairwise models"
.venv/bin/python scripts/02_phase2_linking/04_eval_pairwise_models.py

echo "[5/11] greedy clustering"
CLUSTER_PAIRWISE_IN=data/pairwise/pairwise_scored_semisup.csv CLUSTER_SCORE_COL=pred_score .venv/bin/python scripts/03_phase3_clustering/02_run_greedy_clustering.py

echo "[6/11] apply conflict constraints"
.venv/bin/python scripts/03_phase3_clustering/03_apply_conflict_constraints.py

echo "[7/11] export predicted events"
.venv/bin/python scripts/03_phase3_clustering/04_export_pred_events.py

echo "[8/11] event-level evaluation"
.venv/bin/python scripts/03_phase3_clustering/05_eval_event_level.py

echo "[9/11] aggregate main/ablation tables"
.venv/bin/python scripts/05_phase5_experiments/06_aggregate_all_results.py

echo "[10/11] paired significance tests"
.venv/bin/python scripts/05_phase5_experiments/08_statistical_significance.py

echo "[11/11] export paper tables (md/tex)"
.venv/bin/python scripts/05_phase5_experiments/09_export_paper_tables.py

echo "done: outputs/tables and docs/paper_assets updated"

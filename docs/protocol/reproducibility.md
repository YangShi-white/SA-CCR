# Reproducibility Protocol (SA-CCR)

## 1) Environment
```bash
cd /home/syyyy/桌面/codex_text
source env.sh
export PYTHONPATH=.
```

## 2) Reproduce Core Results (No New LLM Extraction)
This path assumes existing extracted fragments/chunks are already available under `data/`.

### One-command
```bash
bash scripts/run_repro_core_no_llm.sh
```

### Step-by-step

### Phase2: Pairwise Semi-Supervised Linking
```bash
.venv/bin/python scripts/02_phase2_linking/10_build_event_silver_pair_labels.py
.venv/bin/python scripts/02_phase2_linking/08_train_lightgbm_linker_semisup.py
.venv/bin/python scripts/02_phase2_linking/09_score_pairwise_candidates_semisup.py
.venv/bin/python scripts/02_phase2_linking/04_eval_pairwise_models.py
```

### Phase3: Conflict-Constrained Clustering + Event Evaluation
```bash
CLUSTER_PAIRWISE_IN=data/pairwise/pairwise_scored_semisup.csv CLUSTER_SCORE_COL=pred_score .venv/bin/python scripts/03_phase3_clustering/02_run_greedy_clustering.py
.venv/bin/python scripts/03_phase3_clustering/03_apply_conflict_constraints.py
.venv/bin/python scripts/03_phase3_clustering/04_export_pred_events.py
.venv/bin/python scripts/03_phase3_clustering/05_eval_event_level.py
```

### Phase5: Aggregate Main/Baseline Tables
```bash
.venv/bin/python scripts/05_phase5_experiments/06_aggregate_all_results.py
```

## 3) Statistical Significance and Paper Tables
```bash
.venv/bin/python scripts/05_phase5_experiments/08_statistical_significance.py
.venv/bin/python scripts/05_phase5_experiments/09_export_paper_tables.py
```

## 4) Key Output Files
- `outputs/tables/table_main_results.csv`
- `outputs/tables/table_pairwise_model_comparison.csv`
- `outputs/tables/table_extended_ablation_results.csv`
- `outputs/tables/table_statistical_significance.csv`
- `outputs/phase3/eval/overall_summary_with_ci.csv`
- `docs/paper_assets/table_main_results.md`
- `docs/paper_assets/table_main_results.tex`
- `docs/paper_assets/table_significance.md`
- `docs/paper_assets/table_significance.tex`

## 5) Optional: Full LLM Extraction
If you need to rerun LLM extraction:
```bash
bash scripts/run_llm_extract_all.sh
```
Then rerun Phase2-Phase5 commands above.

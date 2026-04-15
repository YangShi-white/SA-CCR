from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score

ROOT = Path.cwd()

LOGI = ROOT / "outputs/phase2/logistic_metrics.csv"
LGBM = ROOT / "outputs/phase2/lightgbm_metrics.csv"
LGBM_SEMISUP = ROOT / "outputs/phase2/lightgbm_semisup_metrics.csv"
PAIRWISE_SCORED_BASE = ROOT / "data/pairwise/pairwise_scored.csv"
PRED_SEMISUP = ROOT / "outputs/phase2/lightgbm_semisup_pairwise_predictions.csv"

OUT = ROOT / "outputs/tables/table_pairwise_model_comparison.csv"


def eval_from_scores(y_true: pd.Series, score: pd.Series) -> dict:
    y = y_true.astype(int)
    s = pd.to_numeric(score, errors="coerce").fillna(0.5)
    pred = (s >= 0.5).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    roc = roc_auc_score(y, s) if len(set(y)) > 1 else None
    ap = average_precision_score(y, s) if len(set(y)) > 1 else None
    return {
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc), 4) if roc is not None else None,
        "pr_auc": round(float(ap), 4) if ap is not None else None,
    }


def main():
    l1 = pd.read_csv(LOGI)
    l1["model_name"] = "logistic_regression"

    l2 = pd.read_csv(LGBM)
    l2["model_name"] = "lightgbm"

    rows = [l1, l2]
    if LGBM_SEMISUP.exists():
        l3 = pd.read_csv(LGBM_SEMISUP)
        l3["model_name"] = "lightgbm_semisup"
        l3["split"] = l3["split"].replace({
            "train_gold": "train",
            "dev_gold": "dev",
            "test_gold": "test",
            "all_gold": "all",
        })
        rows.append(l3)

    # Fair comparison on semisup split: score the same test rows using baseline model outputs.
    if PAIRWISE_SCORED_BASE.exists() and PRED_SEMISUP.exists():
        bdf = pd.read_csv(PAIRWISE_SCORED_BASE)[["pair_id", "pred_score"]].rename(columns={"pred_score": "base_score"})
        sdf = pd.read_csv(PRED_SEMISUP)
        t = sdf[sdf["split"] == "test_gold"][["pair_id", "pair_label"]].merge(bdf, on="pair_id", how="left")
        if not t.empty:
            met = eval_from_scores(t["pair_label"], t["base_score"])
            fair_row = pd.DataFrame([{
                "model_name": "lightgbm_baseline_on_semisup_split",
                "split": "test",
                **met,
                "n_rows": int(len(t)),
                "n_positive": int(t["pair_label"].astype(int).sum()),
            }])
            rows.append(fair_row)

    df = pd.concat(rows, ignore_index=True)
    df = df[["model_name", "split", "precision", "recall", "f1", "roc_auc", "pr_auc", "n_rows", "n_positive"]]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("pairwise model comparison table built")
    print(df.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

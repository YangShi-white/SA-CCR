from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve, auc


ROOT = Path.cwd()

LOGI_PRED = ROOT / "outputs/phase2/logistic_pairwise_predictions.csv"
LGBM_PRED = ROOT / "outputs/phase2/lightgbm_pairwise_predictions.csv"

OUT_PR = ROOT / "outputs/figures/figure_pairwise_pr_curve.png"
OUT_ROC = ROOT / "outputs/figures/figure_pairwise_roc_curve.png"


def main():
    l1 = pd.read_csv(LOGI_PRED)
    l2 = pd.read_csv(LGBM_PRED)

    l1 = l1[l1["split"] == "test"].copy()
    l2 = l2[l2["split"] == "test"].copy()

    plt.figure(figsize=(8, 6))
    for name, df in [("logistic", l1), ("lightgbm", l2)]:
        y = df["pair_label"].astype(int)
        s = df["pred_score"].astype(float)
        if len(set(y)) < 2:
            continue
        p, r, _ = precision_recall_curve(y, s)
        plt.plot(r, p, label=name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Pairwise linking PR curve (test split)")
    plt.legend()
    plt.tight_layout()
    OUT_PR.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PR, dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 6))
    for name, df in [("logistic", l1), ("lightgbm", l2)]:
        y = df["pair_label"].astype(int)
        s = df["pred_score"].astype(float)
        if len(set(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, s)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr,tpr):.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Pairwise linking ROC curve (test split)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_ROC, dpi=300, bbox_inches="tight")
    plt.close()

    print("=" * 80)
    print("pairwise curves plotted")
    print(f"written: {OUT_PR}")
    print(f"written: {OUT_ROC}")


if __name__ == "__main__":
    main()

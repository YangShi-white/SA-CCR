from __future__ import annotations

from pathlib import Path
import lightgbm as lgb
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split


ROOT = Path.cwd()
INFILE = ROOT / "data/pairwise/pairwise_feature_table.csv"

MODEL_OUT = ROOT / "models/linking/lightgbm_linker.txt"
METRIC_OUT = ROOT / "outputs/phase2/lightgbm_metrics.csv"
PRED_OUT = ROOT / "outputs/phase2/lightgbm_pairwise_predictions.csv"
PAPER_DIST_OUT = ROOT / "outputs/phase2/pairwise_label_distribution_by_paper.csv"

FEATURES = [
    "same_chunk",
    "chunk_distance",
    "same_section_role",
    "same_fragment_type",
    "same_strain_surface",
    "same_substrate_surface",
    "same_mode_surface",
    "left_has_condition",
    "right_has_condition",
    "left_has_result",
    "right_has_result",
    "condition_result_complementarity",
    "confidence_left",
    "confidence_right",
    "avg_confidence",
    "same_anchor_any",
    "both_condition_like",
    "both_result_like",
    "distance_le_1",
    "distance_le_3",
    "distance_le_6",
]


def describe_split(name: str, df_split: pd.DataFrame):
    vc = df_split["pair_label"].value_counts().sort_index().to_dict()
    print(f"[{name}] rows={len(df_split)} label_dist={vc}")


def paper_label_distribution(df: pd.DataFrame) -> pd.DataFrame:
    tab = (
        df.groupby("paper_id")["pair_label"]
          .value_counts()
          .unstack(fill_value=0)
          .reset_index()
    )
    if 0 not in tab.columns:
        tab[0] = 0
    if 1 not in tab.columns:
        tab[1] = 0
    tab = tab.rename(columns={0: "n_neg", 1: "n_pos"})
    tab["n_rows"] = tab["n_neg"] + tab["n_pos"]
    return tab.sort_values(["n_pos", "n_rows"], ascending=[False, False]).reset_index(drop=True)


def try_group_rebalanced_split(df: pd.DataFrame):
    paper_stats = paper_label_distribution(df)
    pos_papers = paper_stats[paper_stats["n_pos"] > 0]["paper_id"].tolist()
    all_papers = paper_stats["paper_id"].tolist()

    if len(pos_papers) < 2:
        return None

    train_papers = [pos_papers[0]]
    dev_papers = [pos_papers[1]]
    test_papers = []

    remaining = [p for p in all_papers if p not in train_papers + dev_papers]

    for p in remaining:
        if len(train_papers) < 3:
            train_papers.append(p)
        elif len(dev_papers) < 2:
            dev_papers.append(p)
        else:
            test_papers.append(p)

    train_df = df[df["paper_id"].isin(train_papers)].copy()
    dev_df = df[df["paper_id"].isin(dev_papers)].copy()
    test_df = df[df["paper_id"].isin(test_papers)].copy()

    if train_df["pair_label"].nunique() < 2:
        return None
    if len(dev_df) > 0 and dev_df["pair_label"].nunique() < 2:
        return None

    return "group_paper_rebalanced", train_df, dev_df, test_df


def stratified_pair_fallback(df: pd.DataFrame, seed: int = 42):
    train_df, temp_df = train_test_split(
        df,
        test_size=0.4,
        random_state=seed,
        stratify=df["pair_label"]
    )

    if len(temp_df) >= 4 and temp_df["pair_label"].nunique() >= 2 and temp_df["pair_label"].value_counts().min() >= 2:
        dev_df, test_df = train_test_split(
            temp_df,
            test_size=0.5,
            random_state=seed,
            stratify=temp_df["pair_label"]
        )
    else:
        dev_df = temp_df.copy()
        test_df = pd.DataFrame(columns=df.columns)

    return "stratified_pair_fallback", train_df.copy(), dev_df.copy(), test_df.copy()


def build_splits(df: pd.DataFrame):
    maybe = try_group_rebalanced_split(df)
    if maybe is not None:
        return maybe
    return stratified_pair_fallback(df)


def eval_split(name: str, model, df_split: pd.DataFrame, split_mode: str):
    if df_split is None or len(df_split) == 0:
        return {
            "split": name,
            "split_mode": split_mode,
            "precision": None,
            "recall": None,
            "f1": None,
            "roc_auc": None,
            "pr_auc": None,
            "n_rows": 0,
            "n_positive": 0,
        }, pd.DataFrame(columns=["paper_id", "pair_id", "fragment_id_left", "fragment_id_right", "pair_label", "split", "split_mode", "pred_label", "pred_score"])

    X = df_split[FEATURES]
    y = df_split["pair_label"].astype(int)

    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)

    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    roc = roc_auc_score(y, prob) if len(set(y)) > 1 else None
    ap = average_precision_score(y, prob) if len(set(y)) > 1 else None

    out_pred = df_split[["paper_id", "pair_id", "fragment_id_left", "fragment_id_right", "pair_label"]].copy()
    out_pred["split"] = name
    out_pred["split_mode"] = split_mode
    out_pred["pred_label"] = pred
    out_pred["pred_score"] = prob

    row = {
        "split": name,
        "split_mode": split_mode,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc, 4) if roc is not None else None,
        "pr_auc": round(ap, 4) if ap is not None else None,
        "n_rows": len(df_split),
        "n_positive": int(sum(y)),
    }
    return row, out_pred


def main():
    df = pd.read_csv(INFILE).copy()
    df = df[df["pair_label"].isin([0, 1])].copy()

    paper_dist = paper_label_distribution(df)
    PAPER_DIST_OUT.parent.mkdir(parents=True, exist_ok=True)
    paper_dist.to_csv(PAPER_DIST_OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("pairwise label distribution by paper")
    print(paper_dist.to_string(index=False))
    print("=" * 80)

    if df["pair_label"].nunique() < 2:
        raise ValueError("整个标注数据仍然只有一个类别，无法训练。")

    split_mode, train_df, dev_df, test_df = build_splits(df)

    print(f"[split_mode] {split_mode}")
    describe_split("train", train_df)
    describe_split("dev", dev_df)
    describe_split("test", test_df)

    if train_df["pair_label"].nunique() < 2:
        raise ValueError("训练集仍然只有一个类别，请检查 pair_label 构造逻辑。")

    X_train = train_df[FEATURES]
    y_train = train_df["pair_label"].astype(int)

    if len(dev_df) > 0:
        X_dev = dev_df[FEATURES]
        y_dev = dev_df["pair_label"].astype(int)
        eval_set = [(X_dev, y_dev)]
    else:
        eval_set = None

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
    )

    if eval_set is not None and dev_df["pair_label"].nunique() >= 2:
        model.fit(
            X_train, y_train,
            eval_set=eval_set,
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(30), lgb.log_evaluation(20)]
        )
    else:
        model.fit(X_train, y_train)

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(MODEL_OUT))

    rows = []
    preds = []

    for split_name, split_df in [
        ("train", train_df),
        ("dev", dev_df),
        ("test", test_df),
        ("all", df),
    ]:
        row, pred_df = eval_split(split_name, model, split_df, split_mode)
        rows.append(row)
        preds.append(pred_df)

    metric_df = pd.DataFrame(rows)
    pred_df = pd.concat(preds, ignore_index=True)

    METRIC_OUT.parent.mkdir(parents=True, exist_ok=True)
    metric_df.to_csv(METRIC_OUT, index=False, encoding="utf-8-sig")
    pred_df.to_csv(PRED_OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("lightgbm linker trained")
    print(metric_df.to_string(index=False))
    print("=" * 80)
    print(f"written: {MODEL_OUT}")
    print(f"written: {METRIC_OUT}")
    print(f"written: {PRED_OUT}")
    print(f"written: {PAPER_DIST_OUT}")


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path
import os
import lightgbm as lgb
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split


ROOT = Path.cwd()
INFILE = ROOT / "data/pairwise/pairwise_feature_table.csv"
PSEUDO_IN = ROOT / "data/pairwise/pairwise_pseudo_labels.csv"
EVENT_PSEUDO_IN = ROOT / "data/pairwise/pairwise_pseudo_labels_event.csv"
GOLD_EVENT_IN = ROOT / "data/gold/event_gold_imported.csv"

MODEL_OUT = ROOT / "models/linking/lightgbm_linker_semisup.txt"
METRIC_OUT = ROOT / "outputs/phase2/lightgbm_semisup_metrics.csv"
PRED_OUT = ROOT / "outputs/phase2/lightgbm_semisup_pairwise_predictions.csv"
PAPER_DIST_OUT = ROOT / "outputs/phase2/pairwise_label_distribution_by_paper_semisup.csv"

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


def ensure_feature_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in FEATURES:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
    return out


def apply_domain_prior(df: pd.DataFrame, prob: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    out = prob.copy().astype(float)

    m_same_chunk_cond_cond = (
        (df["same_chunk"] == 1) &
        (df["left_has_condition"] == 1) &
        (df["right_has_condition"] == 1) &
        (df["left_has_result"] == 0) &
        (df["right_has_result"] == 0)
    )
    # Cross-chunk condition-result complementarity without entity anchors tends
    # to produce false positives when clusters over-merge.
    m_cross_comp_no_anchor_far = (
        (df["same_chunk"] == 0) &
        (df["condition_result_complementarity"] == 1) &
        (df["same_anchor_any"] == 0) &
        (df["chunk_distance"] >= 3) &
        (df["same_strain_surface"] == 0) &
        (df["same_substrate_surface"] == 0)
    )

    out.loc[m_same_chunk_cond_cond] = out.loc[m_same_chunk_cond_cond].clip(lower=0.80)
    out.loc[m_cross_comp_no_anchor_far] = out.loc[m_cross_comp_no_anchor_far].clip(upper=0.20)

    info = {
        "n_rule_pos_boost": int(m_same_chunk_cond_cond.sum()),
        "n_rule_neg_cap": int(m_cross_comp_no_anchor_far.sum()),
    }
    return out, info


def describe_split(name: str, df_split: pd.DataFrame):
    vc = df_split["train_label"].value_counts().sort_index().to_dict()
    print(f"[{name}] rows={len(df_split)} label_dist={vc}")


def paper_label_distribution(df: pd.DataFrame) -> pd.DataFrame:
    tab = (
        df.groupby("paper_id")["train_label"]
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

    if train_df["train_label"].nunique() < 2:
        return None
    if len(dev_df) > 0 and dev_df["train_label"].nunique() < 2:
        return None

    return "group_paper_rebalanced", train_df, dev_df, test_df


def stratified_pair_fallback(df: pd.DataFrame, seed: int = 42):
    train_df, temp_df = train_test_split(
        df,
        test_size=0.4,
        random_state=seed,
        stratify=df["train_label"]
    )

    if len(temp_df) >= 4 and temp_df["train_label"].nunique() >= 2 and temp_df["train_label"].value_counts().min() >= 2:
        dev_df, test_df = train_test_split(
            temp_df,
            test_size=0.5,
            random_state=seed,
            stratify=temp_df["train_label"]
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
        }, pd.DataFrame(columns=["paper_id", "pair_id", "pair_label", "split", "split_mode", "pred_label", "pred_score", "label_source"])

    X = df_split[FEATURES]
    y = df_split["train_label"].astype(int)

    raw_prob = model.predict_proba(X)[:, 1]
    prob, rule_info = apply_domain_prior(df_split, pd.Series(raw_prob, index=df_split.index))
    pred = (prob >= 0.5).astype(int)

    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    roc = roc_auc_score(y, prob) if len(set(y)) > 1 else None
    ap = average_precision_score(y, prob) if len(set(y)) > 1 else None

    out_pred = df_split[["paper_id", "pair_id", "pair_label", "label_source"]].copy()
    out_pred["split"] = name
    out_pred["split_mode"] = split_mode
    out_pred["pred_label"] = pred
    out_pred["pred_score"] = prob
    out_pred["rule_pos_boost_applied"] = (
        (df_split["same_chunk"] == 1) &
        (df_split["left_has_condition"] == 1) &
        (df_split["right_has_condition"] == 1) &
        (df_split["left_has_result"] == 0) &
        (df_split["right_has_result"] == 0)
    ).astype(int)
    out_pred["rule_neg_cap_applied"] = (
        (df_split["same_chunk"] == 0) &
        (df_split["condition_result_complementarity"] == 1) &
        (df_split["same_anchor_any"] == 0) &
        (df_split["chunk_distance"] >= 3) &
        (df_split["same_strain_surface"] == 0) &
        (df_split["same_substrate_surface"] == 0)
    ).astype(int)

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
        "n_rule_pos_boost": rule_info["n_rule_pos_boost"],
        "n_rule_neg_cap": rule_info["n_rule_neg_cap"],
    }
    return row, out_pred


def attach_pseudo_rows(
    base_df: pd.DataFrame,
    pseudo_file: Path,
    weight_scale: float,
) -> pd.DataFrame:
    if not pseudo_file.exists():
        return pd.DataFrame()
    pdf = pd.read_csv(pseudo_file)
    if pdf.empty:
        return pd.DataFrame()

    req = {"pair_id", "pseudo_label", "pseudo_weight", "pseudo_source"}
    miss = req - set(pdf.columns)
    if miss:
        raise ValueError(f"pseudo file missing columns {miss}: {pseudo_file}")

    pdf = pdf[pdf["pseudo_label"].isin([0, 1])].copy()
    if pdf.empty:
        return pd.DataFrame()

    out = base_df.merge(
        pdf[["pair_id", "pseudo_label", "pseudo_weight", "pseudo_source"]],
        on="pair_id",
        how="inner",
    )
    if out.empty:
        return out

    out["train_label"] = out["pseudo_label"].astype(int)
    out["train_weight"] = pd.to_numeric(out["pseudo_weight"], errors="coerce").fillna(0.3)
    out["train_weight"] = (out["train_weight"] * weight_scale).clip(lower=0.05, upper=0.8)
    out["label_source"] = out["pseudo_source"].astype(str)
    return out


def dedupe_pseudo_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    work = df.copy()
    work["train_weight"] = pd.to_numeric(work["train_weight"], errors="coerce").fillna(0.0)
    work = work.sort_values(["pair_id", "train_weight"], ascending=[True, False]).reset_index(drop=True)

    keep_rows = []
    for _, g in work.groupby("pair_id"):
        g = g.sort_values("train_weight", ascending=False).reset_index(drop=True)
        if len(g) == 1:
            keep_rows.append(g.iloc[0])
            continue

        labels = g["train_label"].astype(int).unique().tolist()
        if len(labels) == 1:
            keep_rows.append(g.iloc[0])
            continue

        top = g.iloc[0]
        second = g.iloc[1]
        margin = float(top["train_weight"]) - float(second["train_weight"])
        if margin >= 0.10:
            keep_rows.append(top)
        # else: conflicting pseudo labels with similar confidence, drop this pair.

    if not keep_rows:
        return pd.DataFrame(columns=df.columns)
    return pd.DataFrame(keep_rows).reset_index(drop=True)


def main():
    df = pd.read_csv(INFILE).copy()
    df = ensure_feature_numeric(df)

    if not GOLD_EVENT_IN.exists():
        raise FileNotFoundError(f"missing: {GOLD_EVENT_IN}")
    gold_event = pd.read_csv(GOLD_EVENT_IN)
    true_gold_papers = set(gold_event["paper_id"].astype(str).unique().tolist())

    aux_weak_weight = float(os.getenv("AUX_WEAK_WEIGHT", "0.2"))
    pseudo_weight_scale = float(os.getenv("PSEUDO_WEIGHT_SCALE", "0.3"))
    teacher_pseudo_weight_scale = float(os.getenv("TEACHER_PSEUDO_WEIGHT_SCALE", str(pseudo_weight_scale)))
    event_pseudo_weight_scale = float(os.getenv("EVENT_PSEUDO_WEIGHT_SCALE", "0.05"))

    gold_df = df[df["pair_label"].isin([0, 1])].copy()
    gold_df["train_label"] = gold_df["pair_label"].astype(int)
    gold_df["train_weight"] = 1.0
    if "label_source" not in gold_df.columns:
        gold_df["label_source"] = "gold_or_weak"
    else:
        gold_df["label_source"] = gold_df["label_source"].fillna("gold_or_weak").astype(str)
    gold_df.loc[gold_df["label_source"] == "different_gold_events_hard_negative", "train_weight"] = 2.0
    gold_df.loc[gold_df["label_source"] == "same_gold_event", "train_weight"] = 1.2

    eval_gold_df = gold_df[gold_df["paper_id"].astype(str).isin(true_gold_papers)].copy()
    aux_weak_df = gold_df[~gold_df["paper_id"].astype(str).isin(true_gold_papers)].copy()
    aux_weak_df["train_weight"] = aux_weak_weight
    aux_weak_df["label_source"] = "aux_weak_non_gold"

    if eval_gold_df["train_label"].nunique() < 2:
        raise ValueError("true-gold eval rows do not contain both classes, cannot train.")

    teacher_pseudo_df = attach_pseudo_rows(df, PSEUDO_IN, teacher_pseudo_weight_scale)
    event_pseudo_df = attach_pseudo_rows(df, EVENT_PSEUDO_IN, event_pseudo_weight_scale)
    pseudo_df = pd.concat([teacher_pseudo_df, event_pseudo_df], ignore_index=True)
    pseudo_df = dedupe_pseudo_rows(pseudo_df)

    split_mode, train_gold, dev_gold, test_gold = build_splits(eval_gold_df)
    holdout_papers = set(dev_gold["paper_id"].astype(str).tolist()) | set(test_gold["paper_id"].astype(str).tolist())

    if not pseudo_df.empty:
        pseudo_train = pseudo_df[~pseudo_df["paper_id"].astype(str).isin(holdout_papers)].copy()
    else:
        pseudo_train = pd.DataFrame(columns=eval_gold_df.columns.tolist())

    train_parts = [train_gold.copy()]
    if not aux_weak_df.empty:
        train_parts.append(aux_weak_df.copy())
    if not pseudo_train.empty:
        train_parts.append(pseudo_train.copy())

    if len(train_parts) == 1:
        train_df = train_parts[0].copy()
    else:
        train_df = pd.concat(train_parts, ignore_index=True)

    # Keep numeric feature dtypes stable even when pseudo subset is empty.
    train_df = ensure_feature_numeric(train_df)
    train_gold = ensure_feature_numeric(train_gold)
    dev_gold = ensure_feature_numeric(dev_gold)
    test_gold = ensure_feature_numeric(test_gold)
    eval_gold_df = ensure_feature_numeric(eval_gold_df)
    aux_weak_df = ensure_feature_numeric(aux_weak_df)

    paper_dist = paper_label_distribution(train_df[["paper_id", "train_label"]].copy())
    PAPER_DIST_OUT.parent.mkdir(parents=True, exist_ok=True)
    paper_dist.to_csv(PAPER_DIST_OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("semi-supervised train data profile")
    print(f"split_mode: {split_mode}")
    print(f"train_gold_rows: {len(train_gold)} | aux_weak_rows: {len(aux_weak_df)} | pseudo_train_rows: {len(pseudo_train)} | total_train_rows: {len(train_df)}")
    print(f"aux_weak_weight: {aux_weak_weight} | pseudo_weight_scale: {pseudo_weight_scale}")
    print(f"teacher_pseudo_weight_scale: {teacher_pseudo_weight_scale} | event_pseudo_weight_scale: {event_pseudo_weight_scale}")
    print(f"teacher_pseudo_rows: {len(teacher_pseudo_df)} | event_pseudo_rows: {len(event_pseudo_df)} | pseudo_after_dedupe: {len(pseudo_df)}")
    describe_split("train_gold", train_gold)
    describe_split("dev_gold", dev_gold)
    describe_split("test_gold", test_gold)
    if not aux_weak_df.empty:
        describe_split("aux_weak_non_gold", aux_weak_df)
    if not pseudo_train.empty:
        describe_split("pseudo_train", pseudo_train)
    print("=" * 80)

    X_train = train_df[FEATURES]
    y_train = train_df["train_label"].astype(int)
    w_train = pd.to_numeric(train_df["train_weight"], errors="coerce").fillna(1.0)

    if y_train.nunique() < 2:
        raise ValueError("semi-supervised training rows still contain only one class.")

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
    )

    if len(dev_gold) > 0 and dev_gold["train_label"].nunique() >= 2:
        model.fit(
            X_train,
            y_train,
            sample_weight=w_train,
            eval_set=[(dev_gold[FEATURES], dev_gold["train_label"].astype(int))],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(40), lgb.log_evaluation(20)],
        )
    else:
        model.fit(X_train, y_train, sample_weight=w_train)

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(MODEL_OUT))

    rows = []
    preds = []
    for split_name, split_df in [
        ("train_gold", train_gold),
        ("dev_gold", dev_gold),
        ("test_gold", test_gold),
        ("all_gold", eval_gold_df),
    ]:
        row, pred_df = eval_split(split_name, model, split_df, split_mode)
        rows.append(row)
        preds.append(pred_df)

    # Also score all rows for downstream pseudo-update or clustering.
    all_raw_prob = model.predict_proba(df[FEATURES])[:, 1]
    all_prob, _ = apply_domain_prior(df, pd.Series(all_raw_prob, index=df.index))
    all_pred = (all_prob >= 0.5).astype(int)
    all_rows = df[["paper_id", "pair_id", "pair_label"]].copy()
    all_rows["label_source"] = "all_pairs"
    all_rows["split"] = "all_pairs"
    all_rows["split_mode"] = split_mode
    all_rows["pred_label"] = all_pred
    all_rows["pred_score"] = all_prob
    preds.append(all_rows)

    metric_df = pd.DataFrame(rows)
    pred_df = pd.concat(preds, ignore_index=True)

    METRIC_OUT.parent.mkdir(parents=True, exist_ok=True)
    metric_df.to_csv(METRIC_OUT, index=False, encoding="utf-8-sig")
    pred_df.to_csv(PRED_OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("semi-supervised lightgbm linker trained")
    print(metric_df.to_string(index=False))
    print("=" * 80)
    print(f"written: {MODEL_OUT}")
    print(f"written: {METRIC_OUT}")
    print(f"written: {PRED_OUT}")
    print(f"written: {PAPER_DIST_OUT}")


if __name__ == "__main__":
    main()

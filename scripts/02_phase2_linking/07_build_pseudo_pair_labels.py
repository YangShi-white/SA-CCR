from __future__ import annotations

from pathlib import Path
import pandas as pd


ROOT = Path.cwd()
SCORED_IN = ROOT / "data/pairwise/pairwise_scored.csv"
GOLD_IN = ROOT / "data/gold/event_gold_imported.csv"

OUT = ROOT / "data/pairwise/pairwise_pseudo_labels.csv"
OUT_SUM = ROOT / "outputs/phase2/pseudo_label_summary.csv"


POS_SCORE_THR = 0.93
NEG_SCORE_THR = 0.07
POS_MAX_DISTANCE = 3
NEG_MIN_DISTANCE = 2


def pos_weight(score: float) -> float:
    score = float(score)
    if score <= POS_SCORE_THR:
        return 0.0
    ratio = (score - POS_SCORE_THR) / max(1e-6, (1.0 - POS_SCORE_THR))
    return round(min(0.65, 0.35 + 0.30 * ratio), 4)


def neg_weight(score: float) -> float:
    score = float(score)
    if score >= NEG_SCORE_THR:
        return 0.0
    ratio = (NEG_SCORE_THR - score) / max(1e-6, NEG_SCORE_THR)
    return round(min(0.55, 0.25 + 0.30 * ratio), 4)


def main():
    sdf = pd.read_csv(SCORED_IN)
    gdf = pd.read_csv(GOLD_IN)
    gold_papers = set(gdf["paper_id"].astype(str).unique().tolist())

    # Only pseudo-label non-gold papers to avoid training/eval leakage.
    work = sdf[~sdf["paper_id"].astype(str).isin(gold_papers)].copy()
    work = work[~work["pair_label"].isin([0, 1])].copy()

    if work.empty:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT_SUM.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=[
            "paper_id", "pair_id", "pseudo_label", "pseudo_weight", "pseudo_source",
            "pred_score", "chunk_distance", "same_anchor_any",
            "condition_result_complementarity", "same_chunk"
        ]).to_csv(OUT, index=False, encoding="utf-8-sig")
        pd.DataFrame(columns=[
            "paper_id", "n_unlabeled_pairs", "n_pseudo_pos", "n_pseudo_neg", "pseudo_coverage"
        ]).to_csv(OUT_SUM, index=False, encoding="utf-8-sig")
        print("=" * 80)
        print("pseudo labeling skipped: no unlabeled non-gold papers found")
        print(f"written: {OUT}")
        print(f"written: {OUT_SUM}")
        return

    pos_mask = (
        (work["pred_score"] >= POS_SCORE_THR) &
        (work["chunk_distance"] <= POS_MAX_DISTANCE) &
        (work["same_anchor_any"] == 1) &
        (
            (work["same_strain_surface"] == 1) |
            (work["same_substrate_surface"] == 1) |
            (work["condition_result_complementarity"] == 1) |
            (work["same_chunk"] == 1)
        )
    )

    neg_mask = (
        (work["pred_score"] <= NEG_SCORE_THR) &
        (work["chunk_distance"] >= NEG_MIN_DISTANCE) &
        (work["same_chunk"] == 0) &
        (work["same_anchor_any"] == 0) &
        (work["condition_result_complementarity"] == 0)
    )

    pos_df = work[pos_mask].copy()
    pos_df["pseudo_label"] = 1
    pos_df["pseudo_weight"] = pos_df["pred_score"].map(pos_weight)
    pos_df["pseudo_source"] = "teacher_high_conf_pos"

    neg_df = work[neg_mask].copy()
    neg_df["pseudo_label"] = 0
    neg_df["pseudo_weight"] = neg_df["pred_score"].map(neg_weight)
    neg_df["pseudo_source"] = "teacher_high_conf_neg"

    out = pd.concat([pos_df, neg_df], ignore_index=True)
    out = out[out["pseudo_weight"] > 0].copy()
    out = out.drop_duplicates(subset=["pair_id", "pseudo_label"], keep="first")

    out = out[[
        "paper_id",
        "pair_id",
        "pseudo_label",
        "pseudo_weight",
        "pseudo_source",
        "pred_score",
        "chunk_distance",
        "same_anchor_any",
        "condition_result_complementarity",
        "same_chunk",
    ]].sort_values(["paper_id", "pseudo_label", "pair_id"], ascending=[True, False, True]).reset_index(drop=True)

    summary = (
        work.groupby("paper_id")["pair_id"].count().reset_index(name="n_unlabeled_pairs")
        .merge(
            out[out["pseudo_label"] == 1].groupby("paper_id")["pair_id"].count().reset_index(name="n_pseudo_pos"),
            on="paper_id",
            how="left",
        )
        .merge(
            out[out["pseudo_label"] == 0].groupby("paper_id")["pair_id"].count().reset_index(name="n_pseudo_neg"),
            on="paper_id",
            how="left",
        )
        .fillna(0)
    )
    summary["n_pseudo_pos"] = summary["n_pseudo_pos"].astype(int)
    summary["n_pseudo_neg"] = summary["n_pseudo_neg"].astype(int)
    summary["pseudo_coverage"] = (
        (summary["n_pseudo_pos"] + summary["n_pseudo_neg"]) / summary["n_unlabeled_pairs"]
    ).round(4)
    summary = summary.sort_values("paper_id").reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUM.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUM, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("pseudo pair labels built")
    print(f"non-gold unlabeled rows: {len(work)}")
    print(f"pseudo rows total: {len(out)}")
    print(f"pseudo pos: {(out['pseudo_label'] == 1).sum()} | pseudo neg: {(out['pseudo_label'] == 0).sum()}")
    print("=" * 80)
    print(summary.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")
    print(f"written: {OUT_SUM}")


if __name__ == "__main__":
    main()

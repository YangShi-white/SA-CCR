from __future__ import annotations

from pathlib import Path
import pandas as pd


ROOT = Path.cwd()
PAIR_IN = ROOT / "data/pairwise/pairwise_feature_table.csv"
CLUSTER_MEM_IN = ROOT / "outputs/phase3/cluster_membership_constrained.csv"
GOLD_IN = ROOT / "data/gold/event_gold_imported.csv"
SCORED_SEMISUP_IN = ROOT / "data/pairwise/pairwise_scored_semisup.csv"
SCORED_BASE_IN = ROOT / "data/pairwise/pairwise_scored.csv"

OUT = ROOT / "data/pairwise/pairwise_pseudo_labels_event.csv"
OUT_SUM = ROOT / "outputs/phase2/pseudo_label_event_summary.csv"

POS_MAX_DISTANCE = 6
NEG_MIN_DISTANCE = 2
NEG_SCORE_THR = 0.08


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def pos_weight(row: pd.Series) -> float:
    score = float(row.get("pred_score", 0.5))
    same_anchor = int(row.get("same_anchor_any", 0))
    same_chunk = int(row.get("same_chunk", 0))
    comp = int(row.get("condition_result_complementarity", 0))
    cluster_size = int(row.get("cluster_size", 1))

    w = 0.12
    w += 0.18 * (min(cluster_size, 6) / 6.0)
    w += 0.10 * same_anchor
    w += 0.08 * same_chunk
    w += 0.08 * comp
    w += 0.17 * clamp(score, 0.0, 1.0)
    if cluster_size >= 8:
        w -= 0.06
    return round(clamp(w, 0.12, 0.60), 4)


def neg_weight(row: pd.Series) -> float:
    score = float(row.get("pred_score", 0.5))
    dist = int(row.get("chunk_distance", 0))
    ratio = (NEG_SCORE_THR - score) / max(1e-6, NEG_SCORE_THR)

    w = 0.14 + 0.24 * clamp(ratio, 0.0, 1.0)
    if dist >= 4:
        w += 0.07
    return round(clamp(w, 0.12, 0.55), 4)


def main():
    if not PAIR_IN.exists():
        raise FileNotFoundError(f"missing: {PAIR_IN}")
    if not CLUSTER_MEM_IN.exists():
        raise FileNotFoundError(f"missing: {CLUSTER_MEM_IN}")
    if not GOLD_IN.exists():
        raise FileNotFoundError(f"missing: {GOLD_IN}")

    pair_df = pd.read_csv(PAIR_IN)
    mem_df = pd.read_csv(CLUSTER_MEM_IN)
    gold_df = pd.read_csv(GOLD_IN)

    score_in = SCORED_SEMISUP_IN if SCORED_SEMISUP_IN.exists() else SCORED_BASE_IN
    scored = pd.read_csv(score_in)[["pair_id", "pred_score"]].copy()

    cluster_map = mem_df[["paper_id", "fragment_id", "cluster_id"]].copy()
    cluster_map["paper_id"] = cluster_map["paper_id"].astype(str)
    cluster_map["fragment_id"] = cluster_map["fragment_id"].astype(str)
    cluster_map["cluster_id"] = cluster_map["cluster_id"].astype(str)

    cluster_size = (
        mem_df.groupby(["paper_id", "cluster_id"])["fragment_id"]
        .count()
        .reset_index(name="cluster_size")
    )
    cluster_size["paper_id"] = cluster_size["paper_id"].astype(str)
    cluster_size["cluster_id"] = cluster_size["cluster_id"].astype(str)

    gold_papers = set(gold_df["paper_id"].astype(str).unique().tolist())

    work = pair_df.copy()
    work = work.merge(scored, on="pair_id", how="left")
    work["pred_score"] = pd.to_numeric(work["pred_score"], errors="coerce").fillna(0.5)
    work["paper_id"] = work["paper_id"].astype(str)
    work = work[~work["paper_id"].isin(gold_papers)].copy()
    work = work[~work["pair_label"].isin([0, 1])].copy()

    if work.empty:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT_SUM.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=[
            "paper_id", "pair_id", "pseudo_label", "pseudo_weight", "pseudo_source",
            "pred_score", "chunk_distance", "same_anchor_any",
            "condition_result_complementarity", "same_chunk", "cluster_id_left",
            "cluster_id_right", "cluster_size",
        ]).to_csv(OUT, index=False, encoding="utf-8-sig")
        pd.DataFrame(columns=[
            "paper_id", "n_unlabeled_pairs", "n_event_pseudo_pos", "n_event_pseudo_neg", "event_pseudo_coverage"
        ]).to_csv(OUT_SUM, index=False, encoding="utf-8-sig")
        print("=" * 80)
        print("event pseudo labeling skipped: no eligible rows")
        print(f"written: {OUT}")
        print(f"written: {OUT_SUM}")
        return

    left = cluster_map.rename(columns={
        "fragment_id": "fragment_id_left",
        "cluster_id": "cluster_id_left",
    })
    right = cluster_map.rename(columns={
        "fragment_id": "fragment_id_right",
        "cluster_id": "cluster_id_right",
    })

    work = work.merge(
        left[["paper_id", "fragment_id_left", "cluster_id_left"]],
        on=["paper_id", "fragment_id_left"],
        how="left",
    )
    work = work.merge(
        right[["paper_id", "fragment_id_right", "cluster_id_right"]],
        on=["paper_id", "fragment_id_right"],
        how="left",
    )

    work = work.merge(
        cluster_size.rename(columns={"cluster_id": "cluster_id_left"}),
        on=["paper_id", "cluster_id_left"],
        how="left",
    )
    work = work.rename(columns={"cluster_size": "cluster_size_left"})
    work = work.merge(
        cluster_size.rename(columns={"cluster_id": "cluster_id_right", "cluster_size": "cluster_size_right"}),
        on=["paper_id", "cluster_id_right"],
        how="left",
    )
    work["cluster_size_left"] = pd.to_numeric(work["cluster_size_left"], errors="coerce").fillna(1).astype(int)
    work["cluster_size_right"] = pd.to_numeric(work["cluster_size_right"], errors="coerce").fillna(1).astype(int)
    work["cluster_size"] = work[["cluster_size_left", "cluster_size_right"]].max(axis=1)

    same_cluster = (
        work["cluster_id_left"].notna() &
        work["cluster_id_right"].notna() &
        (work["cluster_id_left"] == work["cluster_id_right"])
    )
    pos_mask = (
        same_cluster &
        (work["chunk_distance"] <= POS_MAX_DISTANCE) &
        (
            (work["same_anchor_any"] == 1) |
            (work["condition_result_complementarity"] == 1) |
            (work["same_chunk"] == 1)
        )
    )

    neg_mask = (
        work["cluster_id_left"].notna() &
        work["cluster_id_right"].notna() &
        (work["cluster_id_left"] != work["cluster_id_right"]) &
        (work["pred_score"] <= NEG_SCORE_THR) &
        (work["chunk_distance"] >= NEG_MIN_DISTANCE) &
        (work["same_anchor_any"] == 0) &
        (work["condition_result_complementarity"] == 0) &
        (work["same_chunk"] == 0)
    )

    pos_df = work[pos_mask].copy()
    pos_df["pseudo_label"] = 1
    pos_df["pseudo_weight"] = pos_df.apply(pos_weight, axis=1)
    pos_df["pseudo_source"] = "event_cluster_pos"

    neg_df = work[neg_mask].copy()
    neg_df["pseudo_label"] = 0
    neg_df["pseudo_weight"] = neg_df.apply(neg_weight, axis=1)
    neg_df["pseudo_source"] = "event_cluster_neg"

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
        "cluster_id_left",
        "cluster_id_right",
        "cluster_size",
    ]].sort_values(["paper_id", "pseudo_label", "pair_id"], ascending=[True, False, True]).reset_index(drop=True)

    summary = (
        work.groupby("paper_id")["pair_id"].count().reset_index(name="n_unlabeled_pairs")
        .merge(
            out[out["pseudo_label"] == 1].groupby("paper_id")["pair_id"].count().reset_index(name="n_event_pseudo_pos"),
            on="paper_id",
            how="left",
        )
        .merge(
            out[out["pseudo_label"] == 0].groupby("paper_id")["pair_id"].count().reset_index(name="n_event_pseudo_neg"),
            on="paper_id",
            how="left",
        )
        .fillna(0)
    )
    summary["n_event_pseudo_pos"] = summary["n_event_pseudo_pos"].astype(int)
    summary["n_event_pseudo_neg"] = summary["n_event_pseudo_neg"].astype(int)
    summary["event_pseudo_coverage"] = (
        (summary["n_event_pseudo_pos"] + summary["n_event_pseudo_neg"]) / summary["n_unlabeled_pairs"]
    ).round(4)
    summary = summary.sort_values("paper_id").reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUM.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUM, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("event cluster pseudo labels built")
    print(f"score input: {score_in}")
    print(f"non-gold unlabeled rows: {len(work)}")
    print(f"event pseudo rows total: {len(out)}")
    print(f"event pseudo pos: {(out['pseudo_label'] == 1).sum()} | event pseudo neg: {(out['pseudo_label'] == 0).sum()}")
    print("=" * 80)
    print(summary.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")
    print(f"written: {OUT_SUM}")


if __name__ == "__main__":
    main()

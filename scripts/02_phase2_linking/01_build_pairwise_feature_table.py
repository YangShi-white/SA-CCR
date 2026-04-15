from __future__ import annotations

from pathlib import Path
import pandas as pd


ROOT = Path.cwd()

PAIRWISE_IN = ROOT / "data/pairwise/pairwise_candidate_registry.csv"
GOLD_IN = ROOT / "data/gold/event_gold_imported.csv"

OUT = ROOT / "data/pairwise/pairwise_feature_table.csv"


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def split_semicolon(x: str) -> list[str]:
    s = safe_text(x)
    if not s:
        return []
    return [p.strip() for p in s.split(";") if p.strip()]


def build_chunk_to_event_map(gold_df: pd.DataFrame):
    chunk_to_events: dict[str, dict[str, set[str]]] = {}
    covered_chunks_by_paper: dict[str, set[str]] = {}

    for _, row in gold_df.iterrows():
        paper_id = str(row["paper_id"])
        event_id = str(row["final_event_id"]) if "final_event_id" in row else ""
        chunk_ids = split_semicolon(row.get("support_chunk_ids", ""))

        if paper_id not in chunk_to_events:
            chunk_to_events[paper_id] = {}
        if paper_id not in covered_chunks_by_paper:
            covered_chunks_by_paper[paper_id] = set()

        for cid in chunk_ids:
            covered_chunks_by_paper[paper_id].add(cid)
            chunk_to_events[paper_id].setdefault(cid, set()).add(event_id)

    return chunk_to_events, covered_chunks_by_paper


def assign_label(row: pd.Series, chunk_to_events, covered_chunks_by_paper):
    paper_id = str(row["paper_id"])
    c1 = str(row["chunk_id_left"])
    c2 = str(row["chunk_id_right"])

    left_events = chunk_to_events.get(paper_id, {}).get(c1, set())
    right_events = chunk_to_events.get(paper_id, {}).get(c2, set())
    shared_events = left_events & right_events

    # 1) 正类：同一个 gold event
    if len(shared_events) > 0:
        return 1, "same_gold_event"

    covered = covered_chunks_by_paper.get(paper_id, set())
    left_in_gold = c1 in covered
    right_in_gold = c2 in covered

    # 2) 硬负类：两边都在 gold 覆盖内，但不属于同一个事件
    if left_in_gold and right_in_gold:
        return 0, "different_gold_events_hard_negative"

    # 3) 弱负类：靠近 gold 区域，但明显缺乏链接证据
    same_anchor_any = int(row["same_anchor_any"])
    cond_res = int(row["condition_result_complementarity"])
    same_chunk = int(row["same_chunk"])
    dist = int(row["chunk_distance"])

    if (left_in_gold or right_in_gold) and dist <= 3 and same_anchor_any == 0 and cond_res == 0:
        return 0, "gold_neighborhood_weak_negative"

    # 4) 局部结构弱负类：距离很近，但没有 anchor，也没有条件-结果互补
    if same_chunk == 0 and dist <= 2 and same_anchor_any == 0 and cond_res == 0:
        return 0, "local_structure_weak_negative"

    return -1, "uncertain"


def main():
    pdf = pd.read_csv(PAIRWISE_IN)
    gdf = pd.read_csv(GOLD_IN)

    df = pdf.copy()

    # 先构造衍生特征
    df["same_anchor_any"] = (
        (df["same_strain_surface"] == 1) |
        (df["same_substrate_surface"] == 1) |
        (df["same_mode_surface"] == 1)
    ).astype(int)

    df["both_condition_like"] = (
        (df["left_has_condition"] == 1) &
        (df["right_has_condition"] == 1)
    ).astype(int)

    df["both_result_like"] = (
        (df["left_has_result"] == 1) &
        (df["right_has_result"] == 1)
    ).astype(int)

    df["distance_le_1"] = (df["chunk_distance"] <= 1).astype(int)
    df["distance_le_3"] = (df["chunk_distance"] <= 3).astype(int)
    df["distance_le_6"] = (df["chunk_distance"] <= 6).astype(int)

    chunk_to_events, covered_chunks_by_paper = build_chunk_to_event_map(gdf)

    labels = df.apply(
        lambda r: assign_label(r, chunk_to_events, covered_chunks_by_paper),
        axis=1
    )

    df["pair_label"] = labels.map(lambda x: x[0])
    df["label_source"] = labels.map(lambda x: x[1])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("pairwise feature table rebuilt with mixed supervision")
    print(f"rows: {len(df)}")
    print("pair_label distribution:")
    print(df["pair_label"].value_counts(dropna=False).sort_index().to_string())
    print("=" * 80)
    print("label_source distribution:")
    print(df["label_source"].value_counts(dropna=False).to_string())
    print("=" * 80)
    print(df.head(20).to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

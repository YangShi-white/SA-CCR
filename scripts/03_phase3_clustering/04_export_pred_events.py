from __future__ import annotations

from pathlib import Path
import pandas as pd
import yaml


ROOT = Path.cwd()

MEM_IN = ROOT / "outputs/phase3/cluster_membership_constrained.csv"
FRAG_IN = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
CFG = ROOT / "configs/clustering.yaml"

OUT = ROOT / "outputs/phase3/pred_event_registry.csv"


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def norm(x) -> str:
    return safe_text(x).lower()


def merge_value(series: pd.Series) -> str:
    vals = [safe_text(v) for v in series if safe_text(v)]
    if not vals:
        return ""
    vals = sorted(set(vals), key=lambda x: (-len(x), x))
    return vals[0]


def has_condition_fields(row: dict) -> int:
    return int(any(safe_text(row.get(c, "")) for c in ["fermentation_mode", "temperature", "pH", "time", "inoculum"]))


def has_result_fields(row: dict) -> int:
    return int(any(safe_text(row.get(c, "")) for c in ["titer", "yield", "productivity", "optical_purity"]))


def frag_has_result_fields(row: pd.Series) -> int:
    return int(any(safe_text(row.get(c, "")) for c in ["titer", "yield", "productivity", "optical_purity"]))


def frag_has_anchor(row: pd.Series) -> int:
    return int(bool(safe_text(row.get("strain", ""))) or bool(safe_text(row.get("substrate", ""))))


def event_has_text(row: dict, key: str) -> int:
    return int(bool(safe_text(row.get(key, ""))))


def event_quality_score(event_row: dict) -> float:
    """
    Rank events by evidence richness and experimental completeness.
    This suppresses many high-confidence but low-salience long-tail events.
    """
    score = 0.0
    score += 0.25 * float(event_row.get("n_fragments", 0))
    score += 0.35 * float(event_row.get("n_chunks", 0))
    score += 0.80 * event_has_text(event_row, "productivity")
    score += 0.50 * event_has_text(event_row, "time")
    score += 0.50 * event_has_text(event_row, "yield")
    score += 0.30 * event_has_text(event_row, "inoculum")
    score += 0.20 * event_has_text(event_row, "fermentation_mode")
    score += 0.10 * float(event_row.get("avg_confidence", 0.0))
    return round(score, 4)


def apply_paper_event_cap(out_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    max_events_per_paper = int(cfg["event_filter"].get("max_events_per_paper", 0))
    if max_events_per_paper <= 0 or out_df.empty:
        return out_df

    suppress_overlap = bool(cfg["event_filter"].get("suppress_high_overlap_events", False))
    overlap_jaccard_thr = float(cfg["event_filter"].get("overlap_jaccard_threshold", 0.85))

    capped = out_df.copy()
    kept_idx = set(capped.index[capped["keep_for_eval"] == 1].tolist())
    final_keep = set()

    for _, pdf in capped[capped["keep_for_eval"] == 1].groupby("paper_id"):
        ranked = pdf.sort_values(
            ["event_quality_score", "avg_confidence", "n_chunks", "n_fragments", "pred_event_id"],
            ascending=[False, False, False, False, True],
        )
        if not suppress_overlap:
            final_keep.update(ranked.head(max_events_per_paper).index.tolist())
            continue

        chosen_idx: list[int] = []
        chosen_sets: list[set[str]] = []
        for idx, row in ranked.iterrows():
            s = set(split for split in str(row["support_chunk_ids"]).split(";") if str(split).strip())
            if not s:
                continue
            conflict = False
            for cset in chosen_sets:
                inter = len(s & cset)
                union = len(s | cset)
                jac = (inter / union) if union else 0.0
                if jac >= overlap_jaccard_thr:
                    conflict = True
                    break
            if conflict:
                continue
            chosen_idx.append(idx)
            chosen_sets.append(s)
            if len(chosen_idx) >= max_events_per_paper:
                break

        final_keep.update(chosen_idx)

    to_drop = kept_idx - final_keep
    if to_drop:
        capped.loc[list(to_drop), "keep_for_eval"] = 0
        capped.loc[list(to_drop), "keep_reason"] = "paper_event_cap_or_overlap"
    return capped


def build_chunk_scores(cdf: pd.DataFrame) -> pd.DataFrame:
    work = cdf.copy()
    work["frag_conf"] = pd.to_numeric(work["confidence"], errors="coerce").fillna(0.0)
    work["frag_has_result"] = work.apply(frag_has_result_fields, axis=1)
    work["frag_has_anchor"] = work.apply(frag_has_anchor, axis=1)
    work["frag_score"] = work["frag_conf"] + 0.35 * work["frag_has_result"] + 0.20 * work["frag_has_anchor"]
    return (
        work.groupby(["chunk_id", "chunk_index"], as_index=False)
        .agg(
            chunk_score=("frag_score", "max"),
            has_result=("frag_has_result", "max"),
            has_anchor=("frag_has_anchor", "max"),
        )
    )


def pick_support_chunks_score_topk(chunk_scores: pd.DataFrame, k: int, lead_k: int) -> list[str]:
    by_index = chunk_scores.sort_values(["chunk_index", "chunk_id"], ascending=[True, True])
    lead_chunks = by_index.head(min(lead_k, len(by_index)))["chunk_id"].astype(str).tolist()

    remain = chunk_scores[~chunk_scores["chunk_id"].astype(str).isin(set(lead_chunks))].copy()
    remain = remain.sort_values(["chunk_score", "chunk_index", "chunk_id"], ascending=[False, True, True])

    need = max(0, k - len(lead_chunks))
    chosen = lead_chunks + remain.head(need)["chunk_id"].astype(str).tolist()
    return [c for c in by_index["chunk_id"].astype(str).tolist() if c in set(chosen)]


def split_by_gap(by_index: pd.DataFrame, segment_max_gap: int) -> list[pd.DataFrame]:
    if by_index.empty:
        return []
    rows = by_index.to_dict("records")
    segments = []
    cur = [rows[0]]
    for row in rows[1:]:
        prev = cur[-1]
        if int(row["chunk_index"]) - int(prev["chunk_index"]) <= segment_max_gap:
            cur.append(row)
        else:
            segments.append(pd.DataFrame(cur))
            cur = [row]
    segments.append(pd.DataFrame(cur))
    return segments


def pick_support_chunks_segment_topk(
    chunk_scores: pd.DataFrame,
    k: int,
    lead_k: int,
    segment_max_gap: int,
    segment_fill_outside: bool,
) -> list[str]:
    by_index = chunk_scores.sort_values(["chunk_index", "chunk_id"], ascending=[True, True]).reset_index(drop=True)
    segments = split_by_gap(by_index, segment_max_gap=max(1, int(segment_max_gap)))
    if not segments:
        return []

    def seg_key(seg: pd.DataFrame):
        seg = seg.copy()
        n_result = int(seg["has_result"].sum())
        n_anchor = int(seg["has_anchor"].sum())
        seg_score = float(seg["chunk_score"].sum())
        top_score = float(seg["chunk_score"].max())
        span = int(seg["chunk_index"].max()) - int(seg["chunk_index"].min())
        return (
            int(n_result > 0),
            n_result,
            n_anchor,
            seg_score,
            top_score,
            -span,
            -abs(len(seg) - k),
        )

    best = max(segments, key=seg_key)
    best = best.sort_values(["chunk_index", "chunk_id"], ascending=[True, True])

    lead_chunks = best.head(min(lead_k, len(best)))["chunk_id"].astype(str).tolist()
    remain = best[~best["chunk_id"].astype(str).isin(set(lead_chunks))].copy()
    remain = remain.sort_values(["chunk_score", "chunk_index", "chunk_id"], ascending=[False, True, True])
    need = max(0, k - len(lead_chunks))
    chosen = lead_chunks + remain.head(need)["chunk_id"].astype(str).tolist()

    if segment_fill_outside and len(chosen) < k:
        outside = by_index[~by_index["chunk_id"].astype(str).isin(set(chosen))].copy()
        outside = outside.sort_values(["chunk_score", "chunk_index", "chunk_id"], ascending=[False, True, True])
        extra = outside.head(max(0, k - len(chosen)))["chunk_id"].astype(str).tolist()
        chosen.extend(extra)

    chosen_set = set(chosen)
    return [c for c in by_index["chunk_id"].astype(str).tolist() if c in chosen_set]


def pick_support_chunks(
    cdf: pd.DataFrame,
    max_support_chunks: int,
    lead_context_chunks: int,
    support_chunk_strategy: str,
    segment_max_gap: int,
    segment_fill_outside: bool,
) -> list[str]:
    """
    Keep a compact core set of support chunks to reduce noisy long-tail chunks.
    """
    chunk_scores = build_chunk_scores(cdf)
    k = max(1, int(max_support_chunks))
    lead_k = max(0, int(lead_context_chunks))
    strategy = str(support_chunk_strategy or "score_topk").strip().lower()

    if strategy == "segment_topk":
        return pick_support_chunks_segment_topk(
            chunk_scores=chunk_scores,
            k=k,
            lead_k=lead_k,
            segment_max_gap=segment_max_gap,
            segment_fill_outside=segment_fill_outside,
        )
    return pick_support_chunks_score_topk(chunk_scores=chunk_scores, k=k, lead_k=lead_k)


def judge_keep(event_row: dict, cfg: dict) -> tuple[int, str]:
    has_result = int(event_row["has_result_fields"])
    has_anchor = int(event_row["has_strain"] or event_row["has_substrate"])
    n_fragments = int(event_row["n_fragments"])
    n_chunks = int(event_row["n_chunks"])
    n_distinct_strains = int(event_row["n_distinct_strains"])
    singleton_min_avg_confidence = float(cfg["event_filter"].get("singleton_min_avg_confidence", 0.0))

    if cfg["event_filter"]["require_result_field"] and has_result == 0:
        return 0, "no_result"

    if cfg["event_filter"]["require_entity_anchor"] and has_anchor == 0:
        return 0, "no_anchor"

    if n_distinct_strains > 1:
        return 0, "multi_strain_cluster"

    if cfg["constraints"]["same_chunk_multi_arm_guard"] and n_chunks == 1 and n_fragments >= 3:
        return 0, "same_chunk_multi_arm"

    strong_complete = (
        event_row["has_strain"] == 1 and
        event_row["has_substrate"] == 1 and
        event_row["has_result_fields"] == 1
    )

    medium_complete = (
        event_row["has_result_fields"] == 1 and
        (event_row["has_strain"] == 1 or event_row["has_substrate"] == 1) and
        (event_row["has_condition_fields"] == 1 or event_row["n_chunks"] >= 2)
    )

    if n_fragments == 1:
        if float(event_row.get("avg_confidence", 0.0)) < singleton_min_avg_confidence:
            return 0, "singleton_low_confidence"
        if cfg["event_filter"]["singleton_must_be_strong_complete"]:
            return (1, "singleton_strong_complete") if strong_complete else (0, "singleton_weak")
        return 1, "singleton_kept"

    if cfg["event_filter"]["multifragment_allow_medium_complete"]:
        return (1, "multifragment_event_like") if (strong_complete or medium_complete) else (0, "multifragment_weak")

    return (1, "multifragment_strong_only") if strong_complete else (0, "multifragment_weak")


def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    max_support_chunks = int(cfg["event_filter"].get("max_support_chunks", 999999))
    lead_context_chunks = int(cfg["event_filter"].get("lead_context_chunks", 0))
    support_chunk_strategy = str(cfg["event_filter"].get("support_chunk_strategy", "score_topk"))
    segment_max_gap = int(cfg["event_filter"].get("segment_max_gap", 2))
    segment_fill_outside = bool(cfg["event_filter"].get("segment_fill_outside", False))

    mem_df = pd.read_csv(MEM_IN)
    frag_df = pd.read_csv(FRAG_IN)

    df = mem_df.merge(
        frag_df,
        on=["paper_id", "fragment_id", "chunk_id", "chunk_index"],
        how="left"
    )

    rows = []

    for (paper_id, cluster_id), cdf in df.groupby(["paper_id", "cluster_id"]):
        support_chunks = pick_support_chunks(
            cdf,
            max_support_chunks=max_support_chunks,
            lead_context_chunks=lead_context_chunks,
            support_chunk_strategy=support_chunk_strategy,
            segment_max_gap=segment_max_gap,
            segment_fill_outside=segment_fill_outside,
        )
        support_fragments = cdf[cdf["chunk_id"].astype(str).isin(set(support_chunks))]["fragment_id"].astype(str).tolist()

        event_row = {
            "paper_id": paper_id,
            "pred_event_id": cluster_id,
            "n_fragments": len(cdf),
            "n_chunks": len(support_chunks),
            "support_fragment_ids": ";".join(support_fragments),
            "support_chunk_ids": ";".join(support_chunks),
            "strain": merge_value(cdf["strain"]),
            "substrate": merge_value(cdf["substrate"]),
            "fermentation_mode": merge_value(cdf["fermentation_mode"]),
            "temperature": merge_value(cdf["temperature"]),
            "pH": merge_value(cdf["pH"]),
            "time": merge_value(cdf["time"]),
            "titer": merge_value(cdf["titer"]),
            "yield": merge_value(cdf["yield"]),
            "productivity": merge_value(cdf["productivity"]),
            "optical_purity": merge_value(cdf["optical_purity"]),
            "inoculum": merge_value(cdf["inoculum"]),
            "avg_confidence": round(pd.to_numeric(cdf["confidence"], errors="coerce").fillna(0).mean(), 4),
        }

        event_row["has_strain"] = int(bool(safe_text(event_row["strain"])))
        event_row["has_substrate"] = int(bool(safe_text(event_row["substrate"])))
        event_row["has_condition_fields"] = has_condition_fields(event_row)
        event_row["has_result_fields"] = has_result_fields(event_row)
        event_row["event_quality_score"] = event_quality_score(event_row)

        distinct_strains = {norm(x) for x in cdf["strain"] if norm(x)}
        event_row["n_distinct_strains"] = len(distinct_strains)

        keep_for_eval, keep_reason = judge_keep(event_row, cfg)
        event_row["keep_for_eval"] = keep_for_eval
        event_row["keep_reason"] = keep_reason

        rows.append(event_row)

    out_df = pd.DataFrame(rows).sort_values(["paper_id", "pred_event_id"]).reset_index(drop=True)
    out_df = apply_paper_event_cap(out_df, cfg)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("predicted event registry exported")
    print(out_df.groupby("paper_id")[["pred_event_id", "keep_for_eval"]].agg(
        total_pred_events=("pred_event_id", "count"),
        kept_pred_events=("keep_for_eval", "sum")
    ).reset_index().to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

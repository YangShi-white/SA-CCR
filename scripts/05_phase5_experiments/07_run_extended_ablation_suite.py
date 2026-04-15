from __future__ import annotations

from pathlib import Path
import json
import os
import pandas as pd
import yaml


ROOT = Path.cwd()
PAIRWISE_IN = ROOT / "data/pairwise/pairwise_scored.csv"
FRAG_IN = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
GOLD_IN = ROOT / "data/gold/event_gold_imported.csv"
CFG = ROOT / "configs/clustering.yaml"

OUTDIR = ROOT / "outputs/phase5/extended_ablation"
OUT_TABLE = ROOT / "outputs/tables/table_extended_ablation_results.csv"


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def norm(x) -> str:
    return safe_text(x).lower()


def split_semicolon(x: str) -> list[str]:
    s = safe_text(x)
    if not s:
        return []
    return [p.strip() for p in s.split(";") if p.strip()]


def f1(p: float, r: float) -> float:
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def overlap_metrics(gold_chunks, pred_chunks):
    gold_set = set(gold_chunks)
    pred_set = set(pred_chunks)

    inter = len(gold_set & pred_set)
    prec = inter / len(pred_set) if pred_set else 0.0
    rec = inter / len(gold_set) if gold_set else 0.0
    jac = inter / len(gold_set | pred_set) if (gold_set | pred_set) else 0.0

    strict = int(gold_set == pred_set and len(gold_set) > 0)
    relaxed = int((prec >= 0.5) and (rec >= 0.5))

    return {
        "chunk_intersection": inter,
        "chunk_precision": prec,
        "chunk_recall": rec,
        "chunk_jaccard": jac,
        "strict_match": strict,
        "relaxed_match": relaxed,
    }


def merge_value(series: pd.Series) -> str:
    vals = [safe_text(v) for v in series if safe_text(v)]
    if not vals:
        return ""
    vals = sorted(set(vals), key=lambda x: (-len(x), x))
    return vals[0]


def build_raw_membership(pair_df: pd.DataFrame, frag_df: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, dict]:
    max_link_distance = int(spec["max_link_distance"])
    threshold = float(spec["pair_score_threshold"])
    score_col = str(spec.get("score_col", "pred_score"))
    if score_col not in pair_df.columns:
        raise ValueError(f"score column not found in pairwise input: {score_col}")
    use_anchor_gate = bool(spec["use_anchor_gate"])
    use_comp_gate = bool(spec["use_comp_gate"])
    use_same_chunk_gate = bool(spec["use_same_chunk_gate"])
    use_same_chunk_condcond_gate = bool(spec.get("use_same_chunk_condcond_gate", False))

    work = pair_df[pair_df["chunk_distance"] <= max_link_distance].copy()
    work = work[work[score_col] >= threshold].copy()

    if use_anchor_gate or use_comp_gate or use_same_chunk_gate or use_same_chunk_condcond_gate:
        gate = pd.Series(False, index=work.index)
        if use_anchor_gate:
            gate = gate | (work["same_anchor_any"] == 1)
        if use_comp_gate:
            gate = gate | (work["condition_result_complementarity"] == 1)
        if use_same_chunk_gate:
            gate = gate | (work["same_chunk"] == 1)
        if use_same_chunk_condcond_gate:
            gate = gate | (
                (work["same_chunk"] == 1) &
                (work["left_has_condition"] == 1) &
                (work["right_has_condition"] == 1) &
                (work["left_has_result"] == 0) &
                (work["right_has_result"] == 0)
            )
        work = work[gate].copy()

    membership_rows = []

    for paper_id, fpdf in frag_df.groupby("paper_id"):
        fragment_ids = sorted(fpdf["fragment_id"].astype(str).tolist())
        uf = UnionFind(fragment_ids)

        ppdf = work[work["paper_id"] == paper_id].copy().sort_values(score_col, ascending=False)

        for _, row in ppdf.iterrows():
            left = str(row["fragment_id_left"])
            right = str(row["fragment_id_right"])
            if left in uf.parent and right in uf.parent:
                uf.union(left, right)

        tmp = fpdf.copy()
        tmp["raw_cluster_root"] = tmp["fragment_id"].astype(str).map(uf.find)
        roots = sorted(tmp["raw_cluster_root"].unique().tolist())
        root2cid = {r: f"{paper_id}_raw_cluster_{i:03d}" for i, r in enumerate(roots, start=1)}
        tmp["raw_cluster_id"] = tmp["raw_cluster_root"].map(root2cid)

        for _, row in tmp.iterrows():
            membership_rows.append({
                "paper_id": row["paper_id"],
                "fragment_id": row["fragment_id"],
                "chunk_id": row["chunk_id"],
                "chunk_index": row["chunk_index"],
                "raw_cluster_id": row["raw_cluster_id"],
            })

    mem_df = pd.DataFrame(membership_rows)
    info = {
        "n_pair_rows_after_filter": int(len(work)),
        "n_raw_clusters": int(mem_df["raw_cluster_id"].nunique()) if not mem_df.empty else 0,
    }
    return mem_df, info


def compatible(
    fragment_row: pd.Series,
    existing_rows: list[pd.Series],
    hard_strain_conflict: bool,
    hard_substrate_conflict: bool,
) -> bool:
    if not hard_strain_conflict and not hard_substrate_conflict:
        return True

    if hard_strain_conflict:
        f_strain = norm(fragment_row.get("strain", ""))
        if f_strain:
            existing_strains = {norm(r.get("strain", "")) for r in existing_rows if norm(r.get("strain", ""))}
            if existing_strains and (f_strain not in existing_strains):
                return False

    if hard_substrate_conflict:
        f_sub = norm(fragment_row.get("substrate", ""))
        if f_sub:
            existing_subs = {norm(r.get("substrate", "")) for r in existing_rows if norm(r.get("substrate", ""))}
            if existing_subs and (f_sub not in existing_subs):
                return False

    return True


def apply_conflict_constraints(
    mem_df: pd.DataFrame,
    frag_df: pd.DataFrame,
    hard_strain_conflict: bool,
    hard_substrate_conflict: bool,
) -> tuple[pd.DataFrame, dict]:
    df = mem_df.merge(
        frag_df,
        on=["paper_id", "fragment_id", "chunk_id", "chunk_index"],
        how="left",
    )

    out_rows = []
    for (paper_id, raw_cluster_id), cdf in df.groupby(["paper_id", "raw_cluster_id"]):
        cdf = cdf.sort_values(["chunk_index", "fragment_id"]).reset_index(drop=True)
        subclusters: list[list[pd.Series]] = []

        for _, row in cdf.iterrows():
            placed = False
            for bucket in subclusters:
                if compatible(row, bucket, hard_strain_conflict, hard_substrate_conflict):
                    bucket.append(row)
                    placed = True
                    break
            if not placed:
                subclusters.append([row])

        for i, bucket in enumerate(subclusters, start=1):
            cid = f"{paper_id}_cluster_{raw_cluster_id.split('_')[-1]}_{i:02d}"
            for _, row in pd.DataFrame(bucket).iterrows():
                out_rows.append({
                    "paper_id": paper_id,
                    "raw_cluster_id": raw_cluster_id,
                    "cluster_id": cid,
                    "fragment_id": row["fragment_id"],
                    "chunk_id": row["chunk_id"],
                    "chunk_index": row["chunk_index"],
                })

    out_df = pd.DataFrame(out_rows)
    info = {
        "n_constrained_clusters": int(out_df["cluster_id"].nunique()) if not out_df.empty else 0,
    }
    return out_df, info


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


def apply_paper_event_cap(out_df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    max_events_per_paper = int(spec.get("max_events_per_paper", 0))
    if max_events_per_paper <= 0 or out_df.empty:
        return out_df

    suppress_overlap = bool(spec.get("suppress_high_overlap_events", False))
    overlap_jaccard_thr = float(spec.get("overlap_jaccard_threshold", 0.85))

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


def judge_keep(event_row: dict, spec: dict) -> tuple[int, str]:
    has_result = int(event_row["has_result_fields"])
    has_anchor = int(event_row["has_strain"] or event_row["has_substrate"])
    n_fragments = int(event_row["n_fragments"])
    n_chunks = int(event_row["n_chunks"])
    n_distinct_strains = int(event_row["n_distinct_strains"])
    singleton_min_avg_confidence = float(spec.get("singleton_min_avg_confidence", 0.0))

    if spec["require_result_field"] and has_result == 0:
        return 0, "no_result"

    if spec["require_entity_anchor"] and has_anchor == 0:
        return 0, "no_anchor"

    if n_distinct_strains > 1:
        return 0, "multi_strain_cluster"

    if spec["same_chunk_multi_arm_guard"] and n_chunks == 1 and n_fragments >= 3:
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
        if spec["singleton_must_be_strong_complete"]:
            return (1, "singleton_strong_complete") if strong_complete else (0, "singleton_weak")
        return 1, "singleton_kept"

    if spec["multifragment_allow_medium_complete"]:
        return (1, "multifragment_event_like") if (strong_complete or medium_complete) else (0, "multifragment_weak")

    return (1, "multifragment_strong_only") if strong_complete else (0, "multifragment_weak")


def export_pred_events(mem_df: pd.DataFrame, frag_df: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, dict]:
    df = mem_df.merge(
        frag_df,
        on=["paper_id", "fragment_id", "chunk_id", "chunk_index"],
        how="left",
    )

    max_support_chunks = int(spec.get("max_support_chunks", 999999))
    lead_context_chunks = int(spec.get("lead_context_chunks", 0))
    support_chunk_strategy = str(spec.get("support_chunk_strategy", "score_topk"))
    segment_max_gap = int(spec.get("segment_max_gap", 2))
    segment_fill_outside = bool(spec.get("segment_fill_outside", False))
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

        keep_for_eval, keep_reason = judge_keep(event_row, spec)
        event_row["keep_for_eval"] = keep_for_eval
        event_row["keep_reason"] = keep_reason
        rows.append(event_row)

    out_df = pd.DataFrame(rows).sort_values(["paper_id", "pred_event_id"]).reset_index(drop=True)
    out_df = apply_paper_event_cap(out_df, spec)
    info = {
        "n_pred_events_total": int(len(out_df)),
        "n_pred_events_kept": int((out_df["keep_for_eval"] == 1).sum()) if not out_df.empty else 0,
    }
    return out_df, info


def evaluate_pred(gold_df: pd.DataFrame, pred_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred = pred_df[pred_df["keep_for_eval"] == 1].copy()

    gold = gold_df.copy()
    gold["gold_chunk_ids"] = gold["support_chunk_ids"].apply(split_semicolon)
    pred["pred_chunk_ids"] = pred["support_chunk_ids"].apply(split_semicolon)

    detail_rows = []
    by_paper_rows = []

    for paper_id, gdf in gold.groupby("paper_id"):
        pdf = pred[pred["paper_id"] == paper_id].copy()

        strict_pred_matched = set()
        relaxed_pred_matched = set()
        best_jaccards = []

        over_merge_flags = []
        under_merge_flags = []

        for _, grow in gdf.iterrows():
            best = None
            best_key = None

            for _, prow in pdf.iterrows():
                m = overlap_metrics(grow["gold_chunk_ids"], prow["pred_chunk_ids"])
                key = (
                    m["strict_match"],
                    m["relaxed_match"],
                    m["chunk_jaccard"],
                    m["chunk_recall"],
                    m["chunk_precision"],
                )
                if best is None or key > best_key:
                    best = (prow, m)
                    best_key = key

            if best is None:
                detail_rows.append({
                    "paper_id": paper_id,
                    "final_event_id": grow["final_event_id"],
                    "pred_event_id": "",
                    "strict_match": 0,
                    "relaxed_match": 0,
                    "chunk_jaccard": 0.0,
                })
                best_jaccards.append(0.0)
                continue

            prow, m = best
            detail_rows.append({
                "paper_id": paper_id,
                "final_event_id": grow["final_event_id"],
                "pred_event_id": prow["pred_event_id"],
                "strict_match": m["strict_match"],
                "relaxed_match": m["relaxed_match"],
                "chunk_jaccard": m["chunk_jaccard"],
            })

            best_jaccards.append(m["chunk_jaccard"])
            if m["strict_match"] == 1:
                strict_pred_matched.add(prow["pred_event_id"])
            if m["relaxed_match"] == 1:
                relaxed_pred_matched.add(prow["pred_event_id"])

        for _, prow in pdf.iterrows():
            pchunks = set(prow["pred_chunk_ids"])
            overlap_golds = 0
            for _, grow in gdf.iterrows():
                gchunks = set(grow["gold_chunk_ids"])
                if len(pchunks & gchunks) > 0:
                    overlap_golds += 1
            over_merge_flags.append(int(overlap_golds > 1))

        for _, grow in gdf.iterrows():
            gchunks = set(grow["gold_chunk_ids"])
            overlap_preds = 0
            for _, prow in pdf.iterrows():
                pchunks = set(prow["pred_chunk_ids"])
                if len(gchunks & pchunks) > 0:
                    overlap_preds += 1
            under_merge_flags.append(int(overlap_preds > 1))

        paper_detail = [r for r in detail_rows if r["paper_id"] == paper_id]
        n_gold = len(gdf)
        n_pred = len(pdf)
        strict_gold_matched = sum(r["strict_match"] for r in paper_detail)
        relaxed_gold_matched = sum(r["relaxed_match"] for r in paper_detail)

        strict_precision = len(strict_pred_matched) / n_pred if n_pred > 0 else 0.0
        strict_recall = strict_gold_matched / n_gold if n_gold > 0 else 0.0
        relaxed_precision = len(relaxed_pred_matched) / n_pred if n_pred > 0 else 0.0
        relaxed_recall = relaxed_gold_matched / n_gold if n_gold > 0 else 0.0

        by_paper_rows.append({
            "paper_id": paper_id,
            "n_gold_events": n_gold,
            "n_pred_events": n_pred,
            "strict_precision": round(strict_precision, 4),
            "strict_recall": round(strict_recall, 4),
            "strict_f1": round(f1(strict_precision, strict_recall), 4),
            "relaxed_precision": round(relaxed_precision, 4),
            "relaxed_recall": round(relaxed_recall, 4),
            "relaxed_f1": round(f1(relaxed_precision, relaxed_recall), 4),
            "closure_rate": round(sum(best_jaccards) / len(best_jaccards), 4) if best_jaccards else 0.0,
            "over_merge_rate": round(sum(over_merge_flags) / len(over_merge_flags), 4) if over_merge_flags else 0.0,
            "under_merge_rate": round(sum(under_merge_flags) / len(under_merge_flags), 4) if under_merge_flags else 0.0,
        })

    by_paper_df = pd.DataFrame(by_paper_rows).sort_values("paper_id").reset_index(drop=True)
    detail_df = pd.DataFrame(detail_rows)

    overall = {
        "scope": "overall",
        "n_gold_events": int(by_paper_df["n_gold_events"].sum()) if not by_paper_df.empty else 0,
        "n_pred_events": int(by_paper_df["n_pred_events"].sum()) if not by_paper_df.empty else 0,
        "strict_precision": round(by_paper_df["strict_precision"].mean(), 4) if not by_paper_df.empty else 0.0,
        "strict_recall": round(by_paper_df["strict_recall"].mean(), 4) if not by_paper_df.empty else 0.0,
        "strict_f1": round(by_paper_df["strict_f1"].mean(), 4) if not by_paper_df.empty else 0.0,
        "relaxed_precision": round(by_paper_df["relaxed_precision"].mean(), 4) if not by_paper_df.empty else 0.0,
        "relaxed_recall": round(by_paper_df["relaxed_recall"].mean(), 4) if not by_paper_df.empty else 0.0,
        "relaxed_f1": round(by_paper_df["relaxed_f1"].mean(), 4) if not by_paper_df.empty else 0.0,
        "closure_rate": round(by_paper_df["closure_rate"].mean(), 4) if not by_paper_df.empty else 0.0,
        "over_merge_rate": round(by_paper_df["over_merge_rate"].mean(), 4) if not by_paper_df.empty else 0.0,
        "under_merge_rate": round(by_paper_df["under_merge_rate"].mean(), 4) if not by_paper_df.empty else 0.0,
    }

    return pd.DataFrame([overall]), by_paper_df, detail_df


def variant_specs(cfg: dict) -> list[dict]:
    base = {
        "pair_score_threshold": float(cfg["thresholds"]["pair_score_threshold"]),
        "max_link_distance": int(cfg["thresholds"]["max_link_distance"]),
        "use_anchor_gate": bool(cfg["thresholds"].get("use_anchor_gate", True)),
        "use_comp_gate": bool(cfg["thresholds"].get("use_comp_gate", True)),
        "use_same_chunk_gate": bool(cfg["thresholds"].get("use_same_chunk_gate", True)),
        "use_same_chunk_condcond_gate": bool(cfg["thresholds"].get("use_same_chunk_condcond_gate", False)),
        "score_col": "pred_score",
        "hard_strain_conflict": bool(cfg["constraints"]["hard_strain_conflict"]),
        "hard_substrate_conflict": bool(cfg["constraints"].get("hard_substrate_conflict", False)),
        "same_chunk_multi_arm_guard": bool(cfg["constraints"]["same_chunk_multi_arm_guard"]),
        "require_result_field": bool(cfg["event_filter"]["require_result_field"]),
        "require_entity_anchor": bool(cfg["event_filter"]["require_entity_anchor"]),
        "singleton_must_be_strong_complete": bool(cfg["event_filter"]["singleton_must_be_strong_complete"]),
        "singleton_min_avg_confidence": float(cfg["event_filter"].get("singleton_min_avg_confidence", 0.0)),
        "max_support_chunks": int(cfg["event_filter"].get("max_support_chunks", 999999)),
        "lead_context_chunks": int(cfg["event_filter"].get("lead_context_chunks", 0)),
        "support_chunk_strategy": str(cfg["event_filter"].get("support_chunk_strategy", "score_topk")),
        "segment_max_gap": int(cfg["event_filter"].get("segment_max_gap", 2)),
        "segment_fill_outside": bool(cfg["event_filter"].get("segment_fill_outside", False)),
        "max_events_per_paper": int(cfg["event_filter"].get("max_events_per_paper", 0)),
        "suppress_high_overlap_events": bool(cfg["event_filter"].get("suppress_high_overlap_events", False)),
        "overlap_jaccard_threshold": float(cfg["event_filter"].get("overlap_jaccard_threshold", 0.85)),
        "multifragment_allow_medium_complete": bool(cfg["event_filter"]["multifragment_allow_medium_complete"]),
    }

    specs = []

    def add(name: str, **overrides):
        s = base.copy()
        s.update(overrides)
        s["name"] = name
        specs.append(s)

    add("main_saccr_recomputed")

    add("ab_thr_050", pair_score_threshold=0.50)
    add("ab_thr_070", pair_score_threshold=0.70)

    add("ab_no_anchor_gate", use_anchor_gate=False)
    add("ab_no_comp_gate", use_comp_gate=False)
    add("ab_no_comp_thr_050", use_comp_gate=False, pair_score_threshold=0.50)
    add("ab_no_comp_thr_070", use_comp_gate=False, pair_score_threshold=0.70)
    add("ab_only_same_chunk_gate", use_anchor_gate=False, use_comp_gate=False, use_same_chunk_gate=True)
    add("ab_anchor_only", use_anchor_gate=True, use_comp_gate=False, use_same_chunk_gate=False)
    add(
        "ab_anchor_plus_same_chunk_condcond",
        use_anchor_gate=True,
        use_comp_gate=False,
        use_same_chunk_gate=False,
        use_same_chunk_condcond_gate=True,
    )

    add("ab_no_conflict", hard_strain_conflict=False)
    add("ab_hard_substrate_conflict", hard_substrate_conflict=True)
    add("ab_no_same_chunk_multi_arm_guard", same_chunk_multi_arm_guard=False)

    add("ab_no_require_result", require_result_field=False)
    add("ab_no_require_anchor", require_entity_anchor=False)
    add("ab_loose_event_filter", require_result_field=False, require_entity_anchor=False)
    add("ab_max_events_03", max_events_per_paper=3)
    add("ab_max_events_04", max_events_per_paper=4)
    add("ab_max_events_05", max_events_per_paper=5)
    add("ab_no_event_cap", max_events_per_paper=0)
    add("ab_overlap_suppress", suppress_high_overlap_events=True, overlap_jaccard_threshold=0.8)
    add("ab_overlap_suppress_loose", suppress_high_overlap_events=True, overlap_jaccard_threshold=0.9)

    # Support chunk selection variants (important for strict chunk-set matching).
    add("ab_no_lead_context", lead_context_chunks=0)
    add("ab_lead_context_1", lead_context_chunks=1)
    add("ab_max_support_03", max_support_chunks=3, lead_context_chunks=0)
    add("ab_max_support_04", max_support_chunks=4, lead_context_chunks=0)
    add("ab_max_support_08", max_support_chunks=8, lead_context_chunks=0)
    add("ab_segment_gap1", support_chunk_strategy="segment_topk", segment_max_gap=1, lead_context_chunks=0)
    add("ab_segment_gap2", support_chunk_strategy="segment_topk", segment_max_gap=2, lead_context_chunks=0)
    add("ab_segment_gap3", support_chunk_strategy="segment_topk", segment_max_gap=3, lead_context_chunks=0)
    add("ab_segment_gap5", support_chunk_strategy="segment_topk", segment_max_gap=5, lead_context_chunks=0)
    add(
        "ab_segment_gap5_k7",
        support_chunk_strategy="segment_topk",
        segment_max_gap=5,
        max_support_chunks=7,
        lead_context_chunks=0,
    )
    add(
        "ab_segment_gap2_fill",
        support_chunk_strategy="segment_topk",
        segment_max_gap=2,
        segment_fill_outside=True,
        lead_context_chunks=0,
    )

    # Joint tuned variants for event-level quality.
    add(
        "ab_tuned_balanced",
        pair_score_threshold=0.60,
        max_support_chunks=4,
        lead_context_chunks=0,
        max_events_per_paper=3,
        use_comp_gate=True,
    )
    add(
        "ab_tuned_strict",
        pair_score_threshold=0.72,
        max_support_chunks=3,
        lead_context_chunks=0,
        max_events_per_paper=2,
        use_comp_gate=True,
    )
    add(
        "ab_tuned_relaxed",
        pair_score_threshold=0.58,
        max_support_chunks=6,
        lead_context_chunks=1,
        max_events_per_paper=4,
        use_comp_gate=True,
    )

    return specs


def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pairwise_path = Path(os.getenv("EXT_ABL_PAIRWISE_IN", str(PAIRWISE_IN))).expanduser()
    pair_df = pd.read_csv(pairwise_path)
    frag_df = pd.read_csv(FRAG_IN)
    gold_df = pd.read_csv(GOLD_IN)

    OUTDIR.mkdir(parents=True, exist_ok=True)

    rows = []
    specs = variant_specs(cfg)

    for i, spec in enumerate(specs, start=1):
        name = spec["name"]
        out = OUTDIR / name
        out.mkdir(parents=True, exist_ok=True)

        print(f"[{i}/{len(specs)}] running {name}", flush=True)

        raw_mem, info_raw = build_raw_membership(pair_df, frag_df, spec)
        con_mem, info_con = apply_conflict_constraints(
            raw_mem,
            frag_df,
            spec["hard_strain_conflict"],
            spec.get("hard_substrate_conflict", False),
        )
        pred_df, info_pred = export_pred_events(con_mem, frag_df, spec)
        overall_df, by_paper_df, detail_df = evaluate_pred(gold_df, pred_df)

        raw_mem.to_csv(out / "cluster_membership_raw.csv", index=False, encoding="utf-8-sig")
        con_mem.to_csv(out / "cluster_membership_constrained.csv", index=False, encoding="utf-8-sig")
        pred_df.to_csv(out / "pred_event_registry.csv", index=False, encoding="utf-8-sig")
        overall_df.to_csv(out / "overall_summary.csv", index=False, encoding="utf-8-sig")
        by_paper_df.to_csv(out / "by_paper_summary.csv", index=False, encoding="utf-8-sig")
        detail_df.to_csv(out / "match_details.csv", index=False, encoding="utf-8-sig")

        with open(out / "spec_snapshot.json", "w", encoding="utf-8") as f:
            json.dump(spec, f, ensure_ascii=False, indent=2)

        row = overall_df.iloc[0].to_dict()
        row["method"] = name
        row.update(info_raw)
        row.update(info_con)
        row.update(info_pred)
        row["pair_score_threshold"] = spec["pair_score_threshold"]
        row["score_col"] = spec.get("score_col", "pred_score")
        row["max_support_chunks"] = int(spec.get("max_support_chunks", 999999))
        row["lead_context_chunks"] = int(spec.get("lead_context_chunks", 0))
        row["support_chunk_strategy"] = str(spec.get("support_chunk_strategy", "score_topk"))
        row["segment_max_gap"] = int(spec.get("segment_max_gap", 2))
        row["segment_fill_outside"] = int(spec.get("segment_fill_outside", False))
        row["max_events_per_paper"] = int(spec.get("max_events_per_paper", 0))
        row["suppress_high_overlap_events"] = int(spec.get("suppress_high_overlap_events", False))
        row["overlap_jaccard_threshold"] = float(spec.get("overlap_jaccard_threshold", 0.85))
        row["hard_strain_conflict"] = int(spec["hard_strain_conflict"])
        row["hard_substrate_conflict"] = int(spec.get("hard_substrate_conflict", False))
        row["same_chunk_multi_arm_guard"] = int(spec["same_chunk_multi_arm_guard"])
        row["require_result_field"] = int(spec["require_result_field"])
        row["require_entity_anchor"] = int(spec["require_entity_anchor"])
        row["use_anchor_gate"] = int(spec["use_anchor_gate"])
        row["use_comp_gate"] = int(spec["use_comp_gate"])
        row["use_same_chunk_gate"] = int(spec["use_same_chunk_gate"])
        row["use_same_chunk_condcond_gate"] = int(spec.get("use_same_chunk_condcond_gate", False))
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df = out_df[[
        "method",
        "n_gold_events",
        "n_pred_events",
        "strict_f1",
        "relaxed_f1",
        "closure_rate",
        "over_merge_rate",
        "under_merge_rate",
        "n_pair_rows_after_filter",
        "n_raw_clusters",
        "n_constrained_clusters",
        "n_pred_events_total",
        "n_pred_events_kept",
        "pair_score_threshold",
        "score_col",
        "max_support_chunks",
        "lead_context_chunks",
        "support_chunk_strategy",
        "segment_max_gap",
        "segment_fill_outside",
        "max_events_per_paper",
        "suppress_high_overlap_events",
        "overlap_jaccard_threshold",
        "use_anchor_gate",
        "use_comp_gate",
        "use_same_chunk_gate",
        "use_same_chunk_condcond_gate",
        "hard_strain_conflict",
        "hard_substrate_conflict",
        "same_chunk_multi_arm_guard",
        "require_result_field",
        "require_entity_anchor",
    ]].sort_values("method").reset_index(drop=True)

    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_TABLE, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("extended ablation suite completed")
    print(f"pairwise input: {pairwise_path}")
    print(out_df.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUTDIR}")
    print(f"written: {OUT_TABLE}")


if __name__ == "__main__":
    main()

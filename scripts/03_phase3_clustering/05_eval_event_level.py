from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np


ROOT = Path.cwd()

GOLD_IN = ROOT / "data/gold/event_gold_imported.csv"
PRED_IN = ROOT / "outputs/phase3/pred_event_registry.csv"

OUT_DIR = ROOT / "outputs/phase3/eval"
OUT_OVERALL = OUT_DIR / "overall_summary.csv"
OUT_BY_PAPER = OUT_DIR / "by_paper_summary.csv"
OUT_DETAIL = OUT_DIR / "match_details.csv"
OUT_OVERALL_CI = OUT_DIR / "overall_summary_with_ci.csv"


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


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


def bootstrap_ci_mean(
    by_paper_df: pd.DataFrame,
    metric_cols: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    if by_paper_df.empty:
        return {}

    arr = by_paper_df[metric_cols].to_numpy(dtype=float)
    n = arr.shape[0]
    rng = np.random.default_rng(seed)
    boot_means = {c: [] for c in metric_cols}

    for _ in range(max(1, n_boot)):
        idx = rng.integers(0, n, size=n)
        sample = arr[idx]
        means = sample.mean(axis=0)
        for j, c in enumerate(metric_cols):
            boot_means[c].append(float(means[j]))

    out = {}
    for c in metric_cols:
        vals = np.array(boot_means[c], dtype=float)
        out[f"{c}_ci_low"] = round(float(np.percentile(vals, 2.5)), 4)
        out[f"{c}_ci_high"] = round(float(np.percentile(vals, 97.5)), 4)
    return out


def main():
    gold = pd.read_csv(GOLD_IN).copy()
    pred = pd.read_csv(PRED_IN).copy()
    pred = pred[pred["keep_for_eval"] == 1].copy()

    gold["gold_chunk_ids"] = gold["support_chunk_ids"].apply(split_semicolon)
    pred["pred_chunk_ids"] = pred["support_chunk_ids"].apply(split_semicolon)

    detail_rows = []
    by_paper_rows = []

    all_strict_pred_matched = set()
    all_relaxed_pred_matched = set()

    over_merge_flags = []
    under_merge_flags = []

    for paper_id, gdf in gold.groupby("paper_id"):
        pdf = pred[pred["paper_id"] == paper_id].copy()

        strict_pred_matched = set()
        relaxed_pred_matched = set()

        best_jaccards = []

        # gold -> pred best match
        gold_to_best_pred = {}
        pred_to_overlap_gold = {}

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

                # 统计 over-merge / under-merge 用的 overlap
                if len(set(grow["gold_chunk_ids"]) & set(prow["pred_chunk_ids"])) > 0:
                    pred_to_overlap_gold.setdefault(prow["pred_event_id"], set()).add(grow["final_event_id"])

            if best is None:
                detail_rows.append({
                    "paper_id": paper_id,
                    "final_event_id": grow["final_event_id"],
                    "pred_event_id": "",
                    "chunk_intersection": 0,
                    "chunk_precision": 0.0,
                    "chunk_recall": 0.0,
                    "chunk_jaccard": 0.0,
                    "strict_match": 0,
                    "relaxed_match": 0,
                })
                gold_to_best_pred[grow["final_event_id"]] = set()
                best_jaccards.append(0.0)
                continue

            prow, m = best
            detail_rows.append({
                "paper_id": paper_id,
                "final_event_id": grow["final_event_id"],
                "pred_event_id": prow["pred_event_id"],
                **m,
            })

            gold_to_best_pred.setdefault(grow["final_event_id"], set()).add(prow["pred_event_id"])
            best_jaccards.append(m["chunk_jaccard"])

            if m["strict_match"] == 1:
                strict_pred_matched.add(prow["pred_event_id"])
                all_strict_pred_matched.add(prow["pred_event_id"])
            if m["relaxed_match"] == 1:
                relaxed_pred_matched.add(prow["pred_event_id"])
                all_relaxed_pred_matched.add(prow["pred_event_id"])

        # under-merge: 一个 gold event 被多个 pred event 覆盖
        for gid in gdf["final_event_id"].astype(str).tolist():
            overlap_preds = set()
            gchunks = set(gdf[gdf["final_event_id"] == gid].iloc[0]["gold_chunk_ids"])
            for _, prow in pdf.iterrows():
                if len(gchunks & set(prow["pred_chunk_ids"])) > 0:
                    overlap_preds.add(prow["pred_event_id"])
            under_merge_flags.append({
                "paper_id": paper_id,
                "final_event_id": gid,
                "is_under_merged": int(len(overlap_preds) > 1),
            })

        # over-merge: 一个 pred event 覆盖多个 gold events
        for _, prow in pdf.iterrows():
            overlap_golds = set()
            pchunks = set(prow["pred_chunk_ids"])
            for _, grow in gdf.iterrows():
                if len(pchunks & set(grow["gold_chunk_ids"])) > 0:
                    overlap_golds.add(grow["final_event_id"])
            over_merge_flags.append({
                "paper_id": paper_id,
                "pred_event_id": prow["pred_event_id"],
                "is_over_merged": int(len(overlap_golds) > 1),
            })

        paper_detail = [r for r in detail_rows if r["paper_id"] == paper_id]
        n_gold = len(gdf)
        n_pred = len(pdf)
        strict_gold_matched = sum(r["strict_match"] for r in paper_detail)
        relaxed_gold_matched = sum(r["relaxed_match"] for r in paper_detail)

        strict_precision = len(strict_pred_matched) / n_pred if n_pred > 0 else 0.0
        strict_recall = strict_gold_matched / n_gold if n_gold > 0 else 0.0
        relaxed_precision = len(relaxed_pred_matched) / n_pred if n_pred > 0 else 0.0
        relaxed_recall = relaxed_gold_matched / n_gold if n_gold > 0 else 0.0

        paper_over = [r["is_over_merged"] for r in over_merge_flags if r["paper_id"] == paper_id]
        paper_under = [r["is_under_merged"] for r in under_merge_flags if r["paper_id"] == paper_id]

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
            "avg_best_chunk_jaccard": round(sum(best_jaccards) / len(best_jaccards), 4) if best_jaccards else 0.0,
            "over_merge_rate": round(sum(paper_over) / len(paper_over), 4) if paper_over else 0.0,
            "under_merge_rate": round(sum(paper_under) / len(paper_under), 4) if paper_under else 0.0,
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
        "avg_best_chunk_jaccard": round(by_paper_df["avg_best_chunk_jaccard"].mean(), 4) if not by_paper_df.empty else 0.0,
        "over_merge_rate": round(by_paper_df["over_merge_rate"].mean(), 4) if not by_paper_df.empty else 0.0,
        "under_merge_rate": round(by_paper_df["under_merge_rate"].mean(), 4) if not by_paper_df.empty else 0.0,
    }

    ci_cols = [
        "strict_precision",
        "strict_recall",
        "strict_f1",
        "relaxed_precision",
        "relaxed_recall",
        "relaxed_f1",
        "closure_rate",
        "avg_best_chunk_jaccard",
        "over_merge_rate",
        "under_merge_rate",
    ]
    overall_ci = dict(overall)
    overall_ci.update(bootstrap_ci_mean(by_paper_df, ci_cols, n_boot=2000, seed=42))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([overall]).to_csv(OUT_OVERALL, index=False, encoding="utf-8-sig")
    pd.DataFrame([overall_ci]).to_csv(OUT_OVERALL_CI, index=False, encoding="utf-8-sig")
    by_paper_df.to_csv(OUT_BY_PAPER, index=False, encoding="utf-8-sig")
    detail_df.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("event-level evaluation completed")
    print(pd.DataFrame([overall_ci]).to_string(index=False))
    print("=" * 80)
    print(by_paper_df.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT_OVERALL}")
    print(f"written: {OUT_OVERALL_CI}")
    print(f"written: {OUT_BY_PAPER}")
    print(f"written: {OUT_DETAIL}")


if __name__ == "__main__":
    main()

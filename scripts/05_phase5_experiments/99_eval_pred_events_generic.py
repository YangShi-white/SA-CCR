from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd
import numpy as np


ROOT = Path.cwd()
GOLD_IN = ROOT / "data/gold/event_gold_imported.csv"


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

    return strict, relaxed, jac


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True, help="pred_event_registry.csv path")
    parser.add_argument("--outdir", required=True, help="output dir")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    gold = pd.read_csv(GOLD_IN).copy()
    pred = pd.read_csv(args.pred).copy()
    pred = pred[pred["keep_for_eval"] == 1].copy()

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
                strict, relaxed, jac = overlap_metrics(grow["gold_chunk_ids"], prow["pred_chunk_ids"])
                gold_set = set(grow["gold_chunk_ids"])
                pred_set = set(prow["pred_chunk_ids"])
                inter = len(gold_set & pred_set)
                prec = inter / len(pred_set) if pred_set else 0.0
                rec = inter / len(gold_set) if gold_set else 0.0

                key = (strict, relaxed, jac, rec, prec)
                if best is None or key > best_key:
                    best = (prow, strict, relaxed, jac)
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

            prow, strict, relaxed, jac = best
            detail_rows.append({
                "paper_id": paper_id,
                "final_event_id": grow["final_event_id"],
                "pred_event_id": prow["pred_event_id"],
                "strict_match": strict,
                "relaxed_match": relaxed,
                "chunk_jaccard": jac,
            })

            best_jaccards.append(jac)
            if strict == 1:
                strict_pred_matched.add(prow["pred_event_id"])
            if relaxed == 1:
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
    ci_cols = [
        "strict_precision",
        "strict_recall",
        "strict_f1",
        "relaxed_precision",
        "relaxed_recall",
        "relaxed_f1",
        "closure_rate",
        "over_merge_rate",
        "under_merge_rate",
    ]
    overall_ci = dict(overall)
    overall_ci.update(bootstrap_ci_mean(by_paper_df, ci_cols, n_boot=2000, seed=42))

    pd.DataFrame([overall]).to_csv(outdir / "overall_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([overall_ci]).to_csv(outdir / "overall_summary_with_ci.csv", index=False, encoding="utf-8-sig")
    by_paper_df.to_csv(outdir / "by_paper_summary.csv", index=False, encoding="utf-8-sig")
    detail_df.to_csv(outdir / "match_details.csv", index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("generic event evaluation completed")
    print(pd.DataFrame([overall_ci]).to_string(index=False))
    print("=" * 80)
    print(f"written: {outdir / 'overall_summary.csv'}")
    print(f"written: {outdir / 'overall_summary_with_ci.csv'}")
    print(f"written: {outdir / 'by_paper_summary.csv'}")
    print(f"written: {outdir / 'match_details.csv'}")


if __name__ == "__main__":
    main()

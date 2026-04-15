from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path.cwd()
INFILE = ROOT / "data/normalized/event_registry_scored.csv"
DETAIL = ROOT / "outputs/phase3/eval/match_details.csv"

OUT_TABLE = ROOT / "outputs/tables/table_confidence_bins.csv"
OUT_FIG = ROOT / "outputs/figures/figure_confidence_calibration.png"


def main():
    df = pd.read_csv(INFILE).copy()
    detail = pd.read_csv(DETAIL).copy()

    relaxed_hit_ids = set(detail[detail["relaxed_match"] == 1]["pred_event_id"].astype(str).tolist())
    df["relaxed_hit"] = df["pred_event_id"].astype(str).isin(relaxed_hit_ids).astype(int)

    df["confidence_bin"] = pd.cut(
        df["confidence_score"],
        bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0001],
        labels=["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"],
        include_lowest=True
    )

    out = df.groupby("confidence_bin", observed=False).agg(
        n_events=("pred_event_id", "count"),
        avg_confidence_score=("confidence_score", "mean"),
        relaxed_hit_rate=("relaxed_hit", "mean"),
    ).reset_index()

    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_TABLE, index=False, encoding="utf-8-sig")

    plt.figure(figsize=(8, 6))
    plt.plot(out["avg_confidence_score"], out["relaxed_hit_rate"], marker="o")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("Average confidence score")
    plt.ylabel("Observed relaxed-hit rate")
    plt.title("Confidence calibration (weak event-level supervision)")
    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close()

    print("=" * 80)
    print("confidence calibration completed")
    print(out.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT_TABLE}")
    print(f"written: {OUT_FIG}")


if __name__ == "__main__":
    main()

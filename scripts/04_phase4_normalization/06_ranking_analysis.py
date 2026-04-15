from __future__ import annotations

from pathlib import Path
import pandas as pd


ROOT = Path.cwd()
INFILE = ROOT / "data/normalized/event_registry_scored.csv"
DETAIL = ROOT / "outputs/phase3/eval/match_details.csv"

OUT = ROOT / "outputs/tables/table_ranking_analysis.csv"


def main():
    df = pd.read_csv(INFILE).copy()
    detail = pd.read_csv(DETAIL).copy()

    relaxed_hit_ids = set(detail[detail["relaxed_match"] == 1]["pred_event_id"].astype(str).tolist())
    df["relaxed_hit"] = df["pred_event_id"].astype(str).isin(relaxed_hit_ids).astype(int)

    df = df.sort_values("confidence_score", ascending=False).reset_index(drop=True)
    df["rank"] = range(1, len(df) + 1)

    ks = [5, 10, 20, 30, 50]
    rows = []
    for k in ks:
        sdf = df.head(k).copy()
        rows.append({
            "top_k": k,
            "n_events": len(sdf),
            "avg_confidence_score": round(sdf["confidence_score"].mean(), 4) if len(sdf) else 0.0,
            "relaxed_hit_rate": round(sdf["relaxed_hit"].mean(), 4) if len(sdf) else 0.0,
            "avg_n_chunks": round(sdf["n_chunks"].mean(), 4) if len(sdf) else 0.0,
        })

    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("ranking analysis completed")
    print(out.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

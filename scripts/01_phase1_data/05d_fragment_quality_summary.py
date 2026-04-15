from __future__ import annotations

from pathlib import Path
import pandas as pd


ROOT = Path.cwd()

RAW = ROOT / "data/candidates/flat_fragment_registry_llm_v2_raw.csv"
FILTERED = ROOT / "data/candidates/flat_fragment_registry_llm_v2_filtered.csv"
REFINED = ROOT / "data/candidates/flat_fragment_registry_llm_v2_refined.csv"

OUT = ROOT / "outputs/phase1/fragment_quality_summary_v2.csv"


def count_by_paper(path: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = df.groupby("paper_id").size().reset_index(name=name)
    return out


def main():
    raw = count_by_paper(RAW, "n_raw")
    fil = count_by_paper(FILTERED, "n_filtered")
    ref = count_by_paper(REFINED, "n_refined")

    df = raw.merge(fil, on="paper_id", how="outer").merge(ref, on="paper_id", how="outer").fillna(0)
    for c in ["n_raw", "n_filtered", "n_refined"]:
        df[c] = df[c].astype(int)

    df["filter_keep_ratio"] = (df["n_filtered"] / df["n_raw"]).round(4)
    df["dedup_keep_ratio"] = (df["n_refined"] / df["n_filtered"]).round(4)
    df["final_keep_ratio"] = (df["n_refined"] / df["n_raw"]).round(4)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("fragment quality summary completed")
    print(df.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

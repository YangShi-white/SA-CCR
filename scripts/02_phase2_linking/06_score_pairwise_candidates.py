from __future__ import annotations

from pathlib import Path
import lightgbm as lgb
import pandas as pd

ROOT = Path.cwd()

INFILE = ROOT / "data/pairwise/pairwise_feature_table.csv"
MODEL = ROOT / "models/linking/lightgbm_linker.txt"
OUT = ROOT / "data/pairwise/pairwise_scored.csv"

FEATURES = [
    "same_chunk",
    "chunk_distance",
    "same_section_role",
    "same_fragment_type",
    "same_strain_surface",
    "same_substrate_surface",
    "same_mode_surface",
    "left_has_condition",
    "right_has_condition",
    "left_has_result",
    "right_has_result",
    "condition_result_complementarity",
    "confidence_left",
    "confidence_right",
    "avg_confidence",
    "same_anchor_any",
    "both_condition_like",
    "both_result_like",
    "distance_le_1",
    "distance_le_3",
    "distance_le_6",
]


def main():
    df = pd.read_csv(INFILE).copy()
    booster = lgb.Booster(model_file=str(MODEL))
    df["pred_score"] = booster.predict(df[FEATURES])
    df["pred_label"] = (df["pred_score"] >= 0.5).astype(int)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("pairwise candidates scored")
    print(df[["paper_id", "pair_id", "pair_label", "pred_score", "pred_label"]].head(20).to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path
import lightgbm as lgb
import pandas as pd


ROOT = Path.cwd()

INFILE = ROOT / "data/pairwise/pairwise_feature_table.csv"
MODEL = ROOT / "models/linking/lightgbm_linker_semisup.txt"
OUT = ROOT / "data/pairwise/pairwise_scored_semisup.csv"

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


def ensure_feature_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in FEATURES:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
    return out


def apply_domain_prior(df: pd.DataFrame, prob: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    out = prob.copy().astype(float)

    m_same_chunk_cond_cond = (
        (df["same_chunk"] == 1) &
        (df["left_has_condition"] == 1) &
        (df["right_has_condition"] == 1) &
        (df["left_has_result"] == 0) &
        (df["right_has_result"] == 0)
    )
    m_cross_comp_no_anchor_far = (
        (df["same_chunk"] == 0) &
        (df["condition_result_complementarity"] == 1) &
        (df["same_anchor_any"] == 0) &
        (df["chunk_distance"] >= 3) &
        (df["same_strain_surface"] == 0) &
        (df["same_substrate_surface"] == 0)
    )

    out.loc[m_same_chunk_cond_cond] = out.loc[m_same_chunk_cond_cond].clip(lower=0.80)
    out.loc[m_cross_comp_no_anchor_far] = out.loc[m_cross_comp_no_anchor_far].clip(upper=0.20)
    info = {
        "n_rule_pos_boost": int(m_same_chunk_cond_cond.sum()),
        "n_rule_neg_cap": int(m_cross_comp_no_anchor_far.sum()),
    }
    return out, info


def main():
    df = pd.read_csv(INFILE).copy()
    df = ensure_feature_numeric(df)
    booster = lgb.Booster(model_file=str(MODEL))
    raw_prob = pd.Series(booster.predict(df[FEATURES]), index=df.index)
    df["pred_score_raw"] = raw_prob
    df["pred_score"], rule_info = apply_domain_prior(df, raw_prob)
    df["pred_label"] = (df["pred_score"] >= 0.5).astype(int)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("pairwise candidates scored by semi-supervised model")
    print(f"rule_pos_boost_applied: {rule_info['n_rule_pos_boost']} | rule_neg_cap_applied: {rule_info['n_rule_neg_cap']}")
    print(df[["paper_id", "pair_id", "pair_label", "pred_score", "pred_label"]].head(20).to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

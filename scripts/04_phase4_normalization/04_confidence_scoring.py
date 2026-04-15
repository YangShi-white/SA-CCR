from __future__ import annotations

from pathlib import Path
import pandas as pd
import yaml


ROOT = Path.cwd()
INFILE = ROOT / "data/normalized/event_registry_missingness_typed.csv"
ANOM = ROOT / "outputs/phase4/anomaly_report.csv"
CFG = ROOT / "configs/normalization.yaml"

OUT = ROOT / "data/normalized/event_registry_scored.csv"


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    w = cfg["confidence_weights"]

    df = pd.read_csv(INFILE).copy()
    anom_df = pd.read_csv(ANOM) if ANOM.exists() and ANOM.stat().st_size > 0 else pd.DataFrame(
        columns=["paper_id", "pred_event_id", "anomaly_type"]
    )

    anom_count = anom_df.groupby(["paper_id", "pred_event_id"]).size().reset_index(name="n_anomalies")
    df = df.merge(anom_count, on=["paper_id", "pred_event_id"], how="left")
    df["n_anomalies"] = df["n_anomalies"].fillna(0).astype(int)

    df["component_avg_conf"] = df["avg_confidence"].fillna(0.0).clip(0, 1)
    df["component_completeness"] = df["completeness_ratio"].fillna(0.0).clip(0, 1)
    df["component_multichunk_bonus"] = (df["n_chunks"] >= 2).astype(float)
    df["component_result_bonus"] = df["has_result_fields"].astype(float)
    df["component_anchor_bonus"] = ((df["has_strain"] == 1) | (df["has_substrate"] == 1)).astype(float)
    df["component_anomaly_penalty"] = (df["n_anomalies"] > 0).astype(float)

    df["confidence_score"] = (
        w["avg_confidence"] * df["component_avg_conf"] +
        w["completeness"] * df["component_completeness"] +
        w["multichunk_bonus"] * df["component_multichunk_bonus"] +
        w["result_bonus"] * df["component_result_bonus"] +
        w["anchor_bonus"] * df["component_anchor_bonus"] -
        w["anomaly_penalty"] * df["component_anomaly_penalty"]
    ).map(lambda x: round(clamp(x), 4))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("confidence scoring completed")
    print(df[[
        "paper_id", "pred_event_id", "avg_confidence", "completeness_ratio",
        "n_chunks", "n_anomalies", "confidence_score"
    ]].sort_values("confidence_score", ascending=False).head(20).to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

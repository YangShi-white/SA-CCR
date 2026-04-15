from __future__ import annotations

from pathlib import Path
import pandas as pd
import yaml


ROOT = Path.cwd()
INFILE = ROOT / "data/normalized/event_registry_missingness_typed.csv"
CFG = ROOT / "configs/normalization.yaml"

OUT = ROOT / "outputs/phase4/anomaly_report.csv"


def add_range_anomaly(rows, row, field_name, value, min_v, max_v):
    if pd.isna(value):
        return
    if value < min_v or value > max_v:
        rows.append({
            "paper_id": row["paper_id"],
            "pred_event_id": row["pred_event_id"],
            "anomaly_type": f"{field_name}_out_of_range",
            "field_name": field_name,
            "field_value": value,
            "detail": f"expected_range=[{min_v}, {max_v}]",
        })


def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ranges = cfg["field_ranges"]
    df = pd.read_csv(INFILE).copy()

    rows = []

    for _, row in df.iterrows():
        pretreat_flag = int(row.get("is_process_pretreatment_temperature", 0))

        if pretreat_flag == 0:
            add_range_anomaly(rows, row, "temperature_c", row.get("temperature_c"), ranges["temperature_c"]["min"], ranges["temperature_c"]["max"])

        add_range_anomaly(rows, row, "pH_value", row.get("pH_value"), ranges["pH"]["min"], ranges["pH"]["max"])
        add_range_anomaly(rows, row, "titer_gL", row.get("titer_gL"), ranges["titer_gL"]["min"], ranges["titer_gL"]["max"])
        add_range_anomaly(rows, row, "yield_pct", row.get("yield_pct"), ranges["yield_pct"]["min"], ranges["yield_pct"]["max"])
        add_range_anomaly(rows, row, "productivity_gLh", row.get("productivity_gLh"), ranges["productivity_gLh"]["min"], ranges["productivity_gLh"]["max"])
        add_range_anomaly(rows, row, "optical_purity_pct", row.get("optical_purity_pct"), ranges["optical_purity_pct"]["min"], ranges["optical_purity_pct"]["max"])
        add_range_anomaly(rows, row, "time_h", row.get("time_h"), ranges["time_h"]["min"], ranges["time_h"]["max"])

    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("anomaly detection completed (patched)")
    if not out.empty:
        print(out.to_string(index=False))
    else:
        print("no anomalies detected")
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

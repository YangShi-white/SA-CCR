from __future__ import annotations

from pathlib import Path
import re
import pandas as pd


ROOT = Path.cwd()
INFILE = ROOT / "outputs/phase3/pred_event_registry.csv"
OUTFILE = ROOT / "data/normalized/event_registry_unit_normalized.csv"


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def all_floats(text: str):
    nums = re.findall(r"-?\d+(?:\.\d+)?", safe_text(text))
    return [float(x) for x in nums]


def first_float(text: str):
    vals = all_floats(text)
    return vals[0] if vals else None


def last_float(text: str):
    vals = all_floats(text)
    return vals[-1] if vals else None


def normalize_temperature(text: str):
    t = safe_text(text).lower()
    if not t:
        return None, "", 0

    val = first_float(t)
    if val is None:
        return None, "", 0

    pretreatment_flag = int(
        ("autoclave" in t) or
        ("steriliz" in t) or
        ("121" in t and "min" in t)
    )

    if ("°f" in t) or ("fahrenheit" in t):
        c = (val - 32) * 5 / 9
        return round(c, 4), "C_from_F", pretreatment_flag

    return round(val, 4), "C_assumed", pretreatment_flag


def normalize_time(text: str):
    t = safe_text(text).lower()
    if not t:
        return None, ""

    vals = all_floats(t)
    if not vals:
        return None, ""

    # 对 "0, 24, 48 and 72 h" 这种时间序列，优先取最大值
    val = max(vals)

    if re.search(r"\bday\b", t) or re.search(r"\bdays\b", t):
        return round(val * 24, 4), "h_from_day"

    if re.search(r"\bmin\b", t) or re.search(r"\bmins\b", t) or re.search(r"\bminutes\b", t):
        return round(val / 60, 4), "h_from_min"

    return round(val, 4), "h_assumed"


def normalize_ph(text: str):
    val = first_float(text)
    return (round(val, 4), "raw") if val is not None else (None, "")


def normalize_percent(text: str):
    val = first_float(text)
    return (round(val, 4), "pct_raw") if val is not None else (None, "")


def normalize_gl(text: str):
    val = first_float(text)
    return (round(val, 4), "gL_raw") if val is not None else (None, "")


def normalize_glh(text: str):
    val = first_float(text)
    return (round(val, 4), "gLh_raw") if val is not None else (None, "")


def completeness_ratio(row: pd.Series):
    fields = [
        "strain", "substrate", "fermentation_mode", "temperature", "pH", "time",
        "titer", "yield", "productivity", "optical_purity", "inoculum"
    ]
    nonempty = sum(1 for f in fields if safe_text(row.get(f, "")))
    return round(nonempty / len(fields), 4)


def main():
    df = pd.read_csv(INFILE).copy()

    temp_vals = df["temperature"].apply(normalize_temperature)
    df["temperature_c"] = temp_vals.map(lambda x: x[0])
    df["temperature_norm_source"] = temp_vals.map(lambda x: x[1])
    df["is_process_pretreatment_temperature"] = temp_vals.map(lambda x: x[2])

    time_vals = df["time"].apply(normalize_time)
    df["time_h"] = time_vals.map(lambda x: x[0])
    df["time_norm_source"] = time_vals.map(lambda x: x[1])

    ph_vals = df["pH"].apply(normalize_ph)
    df["pH_value"] = ph_vals.map(lambda x: x[0])

    titer_vals = df["titer"].apply(normalize_gl)
    df["titer_gL"] = titer_vals.map(lambda x: x[0])

    prod_vals = df["productivity"].apply(normalize_glh)
    df["productivity_gLh"] = prod_vals.map(lambda x: x[0])

    yield_vals = df["yield"].apply(normalize_percent)
    df["yield_pct"] = yield_vals.map(lambda x: x[0])

    purity_vals = df["optical_purity"].apply(normalize_percent)
    df["optical_purity_pct"] = purity_vals.map(lambda x: x[0])

    df["completeness_ratio"] = df.apply(completeness_ratio, axis=1)

    OUTFILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTFILE, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("unit normalization completed (patched)")
    print(df[[
        "paper_id", "pred_event_id", "temperature", "temperature_c",
        "is_process_pretreatment_temperature", "time", "time_h", "time_norm_source",
        "pH", "pH_value", "titer", "titer_gL", "productivity", "productivity_gLh",
        "yield", "yield_pct", "optical_purity", "optical_purity_pct", "completeness_ratio"
    ]].head(20).to_string(index=False))
    print("=" * 80)
    print(f"written: {OUTFILE}")


if __name__ == "__main__":
    main()

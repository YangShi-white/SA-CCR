from __future__ import annotations

from pathlib import Path
import pandas as pd


ROOT = Path.cwd()
INFILE = ROOT / "data/normalized/event_registry_unit_normalized.csv"
OUTFILE = ROOT / "data/normalized/event_registry_missingness_typed.csv"


FIELDS = [
    "strain", "substrate", "fermentation_mode", "temperature", "pH", "time",
    "titer", "yield", "productivity", "optical_purity", "inoculum"
]


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def classify_missing(row: pd.Series, field: str) -> str:
    val = safe_text(row.get(field, ""))
    if val:
        return "not_missing"

    n_chunks = int(row.get("n_chunks", 1))
    has_result = int(row.get("has_result_fields", 0))
    has_anchor = int(row.get("has_strain", 0) or row.get("has_substrate", 0))
    keep_reason = safe_text(row.get("keep_reason", ""))

    if n_chunks >= 2 and has_anchor:
        return "recoverable"

    if field in {"temperature", "pH", "time", "inoculum"} and has_result == 1:
        return "weakly_inferable"

    if "weak" in keep_reason or "no_" in keep_reason:
        return "truly_missing"

    return "truly_missing"


def main():
    df = pd.read_csv(INFILE).copy()

    for field in FIELDS:
        df[f"{field}_missing_type"] = df.apply(lambda r: classify_missing(r, field), axis=1)

    OUTFILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTFILE, index=False, encoding="utf-8-sig")

    summary_rows = []
    for field in FIELDS:
        vc = df[f"{field}_missing_type"].value_counts(dropna=False).to_dict()
        for k, v in vc.items():
            summary_rows.append({"field": field, "missing_type": k, "count": v})

    summary_df = pd.DataFrame(summary_rows)
    print("=" * 80)
    print("missingness typing completed")
    print(summary_df.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUTFILE}")


if __name__ == "__main__":
    main()

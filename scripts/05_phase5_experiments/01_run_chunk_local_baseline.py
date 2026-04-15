from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

FRAG_IN = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
OUT = ROOT / "outputs/phase5/chunk_local/pred_event_registry.csv"


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def main():
    df = pd.read_csv(FRAG_IN).copy()
    df = df[df["is_event_related"] == 1].copy()

    rows = []
    for _, row in df.iterrows():
        has_strain = int(bool(safe_text(row.get("strain", ""))))
        has_substrate = int(bool(safe_text(row.get("substrate", ""))))
        has_condition = int(any(safe_text(row.get(c, "")) for c in ["fermentation_mode", "temperature", "pH", "time", "inoculum"]))
        has_result = int(any(safe_text(row.get(c, "")) for c in ["titer", "yield", "productivity", "optical_purity"]))

        keep = int(has_result == 1 and (has_strain == 1 or has_substrate == 1))

        rows.append({
            "paper_id": row["paper_id"],
            "pred_event_id": f"{row['paper_id']}_chunklocal_{row['fragment_id']}",
            "n_fragments": 1,
            "n_chunks": 1,
            "support_fragment_ids": row["fragment_id"],
            "support_chunk_ids": row["chunk_id"],
            "strain": safe_text(row.get("strain", "")),
            "substrate": safe_text(row.get("substrate", "")),
            "fermentation_mode": safe_text(row.get("fermentation_mode", "")),
            "temperature": safe_text(row.get("temperature", "")),
            "pH": safe_text(row.get("pH", "")),
            "time": safe_text(row.get("time", "")),
            "titer": safe_text(row.get("titer", "")),
            "yield": safe_text(row.get("yield", "")),
            "productivity": safe_text(row.get("productivity", "")),
            "optical_purity": safe_text(row.get("optical_purity", "")),
            "inoculum": safe_text(row.get("inoculum", "")),
            "avg_confidence": float(row.get("confidence", 0.0)),
            "has_strain": has_strain,
            "has_substrate": has_substrate,
            "has_condition_fields": has_condition,
            "has_result_fields": has_result,
            "n_distinct_strains": has_strain,
            "keep_for_eval": keep,
            "keep_reason": "chunk_local_keep" if keep == 1 else "chunk_local_drop",
        })

    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("chunk-local baseline exported")
    print(out.groupby("paper_id")[["pred_event_id", "keep_for_eval"]].agg(
        total_pred_events=("pred_event_id", "count"),
        kept_pred_events=("keep_for_eval", "sum")
    ).reset_index().to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

MEM_IN = ROOT / "outputs/phase3/cluster_membership_raw.csv"
FRAG_IN = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
OUT = ROOT / "outputs/phase5/no_structure/pred_event_registry.csv"


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def merge_value(series: pd.Series) -> str:
    vals = [safe_text(v) for v in series if safe_text(v)]
    if not vals:
        return ""
    vals = sorted(set(vals), key=lambda x: (-len(x), x))
    return vals[0]


def main():
    mem = pd.read_csv(MEM_IN)
    frag = pd.read_csv(FRAG_IN)

    df = mem.merge(
        frag,
        on=["paper_id", "fragment_id", "chunk_id", "chunk_index"],
        how="left"
    )

    rows = []
    for (paper_id, raw_cluster_id), cdf in df.groupby(["paper_id", "raw_cluster_id"]):
        has_strain = int(cdf["strain"].fillna("").astype(str).str.strip().ne("").any())
        has_substrate = int(cdf["substrate"].fillna("").astype(str).str.strip().ne("").any())
        has_condition = int(any(cdf[c].fillna("").astype(str).str.strip().ne("").any() for c in ["fermentation_mode", "temperature", "pH", "time", "inoculum"]))
        has_result = int(any(cdf[c].fillna("").astype(str).str.strip().ne("").any() for c in ["titer", "yield", "productivity", "optical_purity"]))

        keep = int(has_result == 1 and (has_strain == 1 or has_substrate == 1))

        rows.append({
            "paper_id": paper_id,
            "pred_event_id": raw_cluster_id,
            "n_fragments": len(cdf),
            "n_chunks": cdf["chunk_id"].nunique(),
            "support_fragment_ids": ";".join(cdf["fragment_id"].astype(str).tolist()),
            "support_chunk_ids": ";".join(sorted(set(cdf["chunk_id"].astype(str).tolist()))),
            "strain": merge_value(cdf["strain"]),
            "substrate": merge_value(cdf["substrate"]),
            "fermentation_mode": merge_value(cdf["fermentation_mode"]),
            "temperature": merge_value(cdf["temperature"]),
            "pH": merge_value(cdf["pH"]),
            "time": merge_value(cdf["time"]),
            "titer": merge_value(cdf["titer"]),
            "yield": merge_value(cdf["yield"]),
            "productivity": merge_value(cdf["productivity"]),
            "optical_purity": merge_value(cdf["optical_purity"]),
            "inoculum": merge_value(cdf["inoculum"]),
            "avg_confidence": round(pd.to_numeric(cdf["confidence"], errors="coerce").fillna(0).mean(), 4),
            "has_strain": has_strain,
            "has_substrate": has_substrate,
            "has_condition_fields": has_condition,
            "has_result_fields": has_result,
            "n_distinct_strains": len({safe_text(x).lower() for x in cdf["strain"] if safe_text(x)}),
            "keep_for_eval": keep,
            "keep_reason": "no_structure_keep" if keep == 1 else "no_structure_drop",
        })

    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("no-structure baseline exported")
    print(out.groupby("paper_id")[["pred_event_id", "keep_for_eval"]].agg(
        total_pred_events=("pred_event_id", "count"),
        kept_pred_events=("keep_for_eval", "sum")
    ).reset_index().to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

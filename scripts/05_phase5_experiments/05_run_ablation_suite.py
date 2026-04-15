from __future__ import annotations

from pathlib import Path
import shutil
import pandas as pd

ROOT = Path.cwd()

RAW_MEM = ROOT / "outputs/phase3/cluster_membership_raw.csv"
CON_MEM = ROOT / "outputs/phase3/cluster_membership_constrained.csv"
FRAG_IN = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
MAIN_PRED = ROOT / "outputs/phase3/pred_event_registry.csv"

OUTDIR = ROOT / "outputs/phase5/ablation"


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


def build_pred_from_membership(mem_path: Path, out_path: Path, force_keep_all: bool = False):
    mem = pd.read_csv(mem_path)
    frag = pd.read_csv(FRAG_IN)

    cluster_col = "cluster_id" if "cluster_id" in mem.columns else "raw_cluster_id"

    df = mem.merge(
        frag,
        on=["paper_id", "fragment_id", "chunk_id", "chunk_index"],
        how="left"
    )

    rows = []
    for (paper_id, cid), cdf in df.groupby(["paper_id", cluster_col]):
        has_strain = int(cdf["strain"].fillna("").astype(str).str.strip().ne("").any())
        has_substrate = int(cdf["substrate"].fillna("").astype(str).str.strip().ne("").any())
        has_condition = int(any(cdf[c].fillna("").astype(str).str.strip().ne("").any() for c in ["fermentation_mode", "temperature", "pH", "time", "inoculum"]))
        has_result = int(any(cdf[c].fillna("").astype(str).str.strip().ne("").any() for c in ["titer", "yield", "productivity", "optical_purity"]))

        keep = 1 if force_keep_all else int(has_result == 1 and (has_strain == 1 or has_substrate == 1))

        rows.append({
            "paper_id": paper_id,
            "pred_event_id": cid,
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
            "keep_reason": "force_keep_all" if force_keep_all else "standard_filter",
        })

    out = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # ab_wo_conflict: raw cluster 直接导出
    build_pred_from_membership(
        RAW_MEM,
        OUTDIR / "ab_wo_conflict" / "pred_event_registry.csv",
        force_keep_all=False,
    )

    # ab_no_keep_filter: constrained cluster 但不过 keep filter
    build_pred_from_membership(
        CON_MEM,
        OUTDIR / "ab_no_keep_filter" / "pred_event_registry.csv",
        force_keep_all=True,
    )

    # 保存 main 一份，方便统一聚合
    (OUTDIR / "main_saccr").mkdir(parents=True, exist_ok=True)
    shutil.copy2(MAIN_PRED, OUTDIR / "main_saccr" / "pred_event_registry.csv")

    print("=" * 80)
    print("ablation suite prepared")
    print(f"written: {OUTDIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()

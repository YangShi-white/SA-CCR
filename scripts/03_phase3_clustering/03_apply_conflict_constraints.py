from __future__ import annotations

from pathlib import Path
import pandas as pd
import yaml


ROOT = Path.cwd()

RAW_MEM = ROOT / "outputs/phase3/cluster_membership_raw.csv"
FRAG_IN = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
CFG = ROOT / "configs/clustering.yaml"

OUT_MEM = ROOT / "outputs/phase3/cluster_membership_constrained.csv"
OUT_SUM = ROOT / "outputs/phase3/cluster_summary_constrained.csv"


def norm(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().lower()


def compatible(
    fragment_row: pd.Series,
    existing_rows: list[pd.Series],
    hard_strain_conflict: bool,
    hard_substrate_conflict: bool,
) -> bool:
    if not hard_strain_conflict and not hard_substrate_conflict:
        return True

    if hard_strain_conflict:
        f_strain = norm(fragment_row.get("strain", ""))
        if f_strain:
            existing_strains = {norm(r.get("strain", "")) for r in existing_rows if norm(r.get("strain", ""))}
            if existing_strains and (f_strain not in existing_strains):
                return False

    if hard_substrate_conflict:
        f_sub = norm(fragment_row.get("substrate", ""))
        if f_sub:
            existing_subs = {norm(r.get("substrate", "")) for r in existing_rows if norm(r.get("substrate", ""))}
            if existing_subs and (f_sub not in existing_subs):
                return False

    return True


def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    hard_strain_conflict = bool(cfg["constraints"]["hard_strain_conflict"])
    hard_substrate_conflict = bool(cfg["constraints"].get("hard_substrate_conflict", False))

    mem_df = pd.read_csv(RAW_MEM)
    frag_df = pd.read_csv(FRAG_IN)

    df = mem_df.merge(
        frag_df,
        on=["paper_id", "fragment_id", "chunk_id", "chunk_index"],
        how="left"
    )

    out_rows = []
    sum_rows = []

    for (paper_id, raw_cluster_id), cdf in df.groupby(["paper_id", "raw_cluster_id"]):
        cdf = cdf.sort_values(["chunk_index", "fragment_id"]).reset_index(drop=True)

        subclusters: list[list[pd.Series]] = []

        for _, row in cdf.iterrows():
            placed = False
            for bucket in subclusters:
                if compatible(row, bucket, hard_strain_conflict, hard_substrate_conflict):
                    bucket.append(row)
                    placed = True
                    break
            if not placed:
                subclusters.append([row])

        for i, bucket in enumerate(subclusters, start=1):
            cid = f"{paper_id}_cluster_{raw_cluster_id.split('_')[-1]}_{i:02d}"
            bucket_df = pd.DataFrame(bucket)

            for _, row in bucket_df.iterrows():
                out_rows.append({
                    "paper_id": paper_id,
                    "raw_cluster_id": raw_cluster_id,
                    "cluster_id": cid,
                    "fragment_id": row["fragment_id"],
                    "chunk_id": row["chunk_id"],
                    "chunk_index": row["chunk_index"],
                })

            sum_rows.append({
                "paper_id": paper_id,
                "raw_cluster_id": raw_cluster_id,
                "cluster_id": cid,
                "n_fragments": len(bucket_df),
                "n_chunks": bucket_df["chunk_id"].nunique(),
                "n_nonempty_strains": len({norm(x) for x in bucket_df["strain"] if norm(x)}),
            })

    out_df = pd.DataFrame(out_rows)
    sum_df = pd.DataFrame(sum_rows)

    OUT_MEM.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_MEM, index=False, encoding="utf-8-sig")
    sum_df.to_csv(OUT_SUM, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("conflict constraints applied")
    print(f"constrained memberships: {len(out_df)}")
    print(f"constrained clusters: {sum_df['cluster_id'].nunique()}")
    print("=" * 80)
    print(sum_df.groupby("paper_id").size().reset_index(name="n_constrained_clusters").to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT_MEM}")
    print(f"written: {OUT_SUM}")


if __name__ == "__main__":
    main()

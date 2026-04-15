from __future__ import annotations

from pathlib import Path
import os
import pandas as pd
import yaml


ROOT = Path.cwd()

PAIRWISE_IN = ROOT / "data/pairwise/pairwise_scored.csv"
FRAG_IN = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
CFG = ROOT / "configs/clustering.yaml"

OUT_MEM = ROOT / "outputs/phase3/cluster_membership_raw.csv"
OUT_SUM = ROOT / "outputs/phase3/cluster_summary_raw.csv"


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    score_threshold = float(cfg["thresholds"]["pair_score_threshold"])
    max_link_distance = int(cfg["thresholds"]["max_link_distance"])
    use_anchor_gate = bool(cfg["thresholds"].get("use_anchor_gate", True))
    use_comp_gate = bool(cfg["thresholds"].get("use_comp_gate", True))
    use_same_chunk_gate = bool(cfg["thresholds"].get("use_same_chunk_gate", True))
    use_same_chunk_condcond_gate = bool(cfg["thresholds"].get("use_same_chunk_condcond_gate", False))

    pairwise_path = Path(os.getenv("CLUSTER_PAIRWISE_IN", str(PAIRWISE_IN))).expanduser()
    score_col = os.getenv("CLUSTER_SCORE_COL", "pred_score").strip() or "pred_score"
    pair_df = pd.read_csv(pairwise_path)
    if score_col not in pair_df.columns:
        raise ValueError(f"score column not found in pairwise input: {score_col}")
    frag_df = pd.read_csv(FRAG_IN)

    pair_df = pair_df[pair_df["chunk_distance"] <= max_link_distance].copy()
    pair_df = pair_df[pair_df[score_col] >= score_threshold].copy()

    # Optional structural gates to control link acceptance behavior.
    if use_anchor_gate or use_comp_gate or use_same_chunk_gate or use_same_chunk_condcond_gate:
        gate_mask = pd.Series(False, index=pair_df.index)
        if use_anchor_gate:
            gate_mask = gate_mask | (pair_df["same_anchor_any"] == 1)
        if use_comp_gate:
            gate_mask = gate_mask | (pair_df["condition_result_complementarity"] == 1)
        if use_same_chunk_gate:
            gate_mask = gate_mask | (pair_df["same_chunk"] == 1)
        if use_same_chunk_condcond_gate:
            gate_mask = gate_mask | (
                (pair_df["same_chunk"] == 1) &
                (pair_df["left_has_condition"] == 1) &
                (pair_df["right_has_condition"] == 1) &
                (pair_df["left_has_result"] == 0) &
                (pair_df["right_has_result"] == 0)
            )
        pair_df = pair_df[gate_mask].copy()

    membership_rows = []
    summary_rows = []

    for paper_id, fpdf in frag_df.groupby("paper_id"):
        fpdf = fpdf.copy()
        fragment_ids = sorted(fpdf["fragment_id"].astype(str).tolist())
        uf = UnionFind(fragment_ids)

        ppdf = pair_df[pair_df["paper_id"] == paper_id].copy()
        ppdf = ppdf.sort_values(score_col, ascending=False)

        for _, row in ppdf.iterrows():
            left = str(row["fragment_id_left"])
            right = str(row["fragment_id_right"])
            if left in uf.parent and right in uf.parent:
                uf.union(left, right)

        fpdf["raw_cluster_root"] = fpdf["fragment_id"].astype(str).map(uf.find)

        roots = sorted(fpdf["raw_cluster_root"].unique().tolist())
        root2cid = {r: f"{paper_id}_raw_cluster_{i:03d}" for i, r in enumerate(roots, start=1)}
        fpdf["raw_cluster_id"] = fpdf["raw_cluster_root"].map(root2cid)

        for _, row in fpdf.iterrows():
            membership_rows.append({
                "paper_id": row["paper_id"],
                "fragment_id": row["fragment_id"],
                "chunk_id": row["chunk_id"],
                "chunk_index": row["chunk_index"],
                "raw_cluster_id": row["raw_cluster_id"],
            })

        csum = fpdf.groupby("raw_cluster_id")[["fragment_id", "chunk_id"]].agg(
            n_fragments=("fragment_id", "count"),
            n_chunks=("chunk_id", "nunique"),
        ).reset_index()
        csum["paper_id"] = paper_id
        summary_rows.extend(csum.to_dict("records"))

    mem_df = pd.DataFrame(membership_rows)
    sum_df = pd.DataFrame(summary_rows)

    OUT_MEM.parent.mkdir(parents=True, exist_ok=True)
    mem_df.to_csv(OUT_MEM, index=False, encoding="utf-8-sig")
    sum_df.to_csv(OUT_SUM, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("raw greedy clustering completed")
    print(f"pairwise input: {pairwise_path}")
    print(f"score column: {score_col}")
    print(f"raw memberships: {len(mem_df)}")
    print(f"raw clusters: {sum_df['raw_cluster_id'].nunique()}")
    print("=" * 80)
    print(sum_df.groupby("paper_id").size().reset_index(name="n_raw_clusters").to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT_MEM}")
    print(f"written: {OUT_SUM}")


if __name__ == "__main__":
    main()

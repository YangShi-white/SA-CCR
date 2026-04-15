from __future__ import annotations

from pathlib import Path
import pandas as pd


ROOT = Path.cwd()

FRAG_IN = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
OUT = ROOT / "outputs/phase5/heuristic_merge/pred_event_registry.csv"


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


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def same_nonempty(a, b):
    a = safe_text(a).lower()
    b = safe_text(b).lower()
    return int(bool(a and b and a == b))


def merge_value(series: pd.Series) -> str:
    vals = [safe_text(v) for v in series if safe_text(v)]
    if not vals:
        return ""
    vals = sorted(set(vals), key=lambda x: (-len(x), x))
    return vals[0]


def main():
    df = pd.read_csv(FRAG_IN).copy()
    df = df[df["is_event_related"] == 1].copy()

    rows = []

    for paper_id, pdf in df.groupby("paper_id"):
        pdf = pdf.sort_values(["chunk_index", "fragment_id"]).reset_index(drop=True)
        ids = pdf["fragment_id"].astype(str).tolist()
        uf = UnionFind(ids)

        recs = pdf.to_dict("records")
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                a = recs[i]
                b = recs[j]
                dist = abs(int(a["chunk_index"]) - int(b["chunk_index"]))
                if dist > 2:
                    continue
                if same_nonempty(a.get("strain", ""), b.get("strain", "")) == 1 or same_nonempty(a.get("substrate", ""), b.get("substrate", "")) == 1:
                    uf.union(a["fragment_id"], b["fragment_id"])

        pdf["cluster_root"] = pdf["fragment_id"].astype(str).map(uf.find)
        roots = sorted(pdf["cluster_root"].unique().tolist())
        root2cid = {r: f"{paper_id}_heuristic_{i:03d}" for i, r in enumerate(roots, start=1)}
        pdf["cluster_id"] = pdf["cluster_root"].map(root2cid)

        for cid, cdf in pdf.groupby("cluster_id"):
            has_strain = int(cdf["strain"].fillna("").astype(str).str.strip().ne("").any())
            has_substrate = int(cdf["substrate"].fillna("").astype(str).str.strip().ne("").any())
            has_condition = int(any(cdf[c].fillna("").astype(str).str.strip().ne("").any() for c in ["fermentation_mode", "temperature", "pH", "time", "inoculum"]))
            has_result = int(any(cdf[c].fillna("").astype(str).str.strip().ne("").any() for c in ["titer", "yield", "productivity", "optical_purity"]))

            keep = int(has_result == 1 and (has_strain == 1 or has_substrate == 1))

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
                "keep_reason": "heuristic_keep" if keep == 1 else "heuristic_drop",
            })

    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("heuristic merge baseline exported")
    print(out.groupby("paper_id")[["pred_event_id", "keep_for_eval"]].agg(
        total_pred_events=("pred_event_id", "count"),
        kept_pred_events=("keep_for_eval", "sum")
    ).reset_index().to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

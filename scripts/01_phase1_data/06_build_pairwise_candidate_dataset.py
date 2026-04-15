from __future__ import annotations

from pathlib import Path
import itertools
import pandas as pd
import yaml


ROOT = Path.cwd()
CFG = ROOT / "configs/project.yaml"
INFILE = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
OUTFILE = ROOT / "data/pairwise/pairwise_candidate_registry.csv"
SUMMARY = ROOT / "outputs/phase1/pairwise_candidate_summary.csv"


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def same_nonempty(a: str, b: str) -> int:
    a = safe_text(a).lower()
    b = safe_text(b).lower()
    if a and b and a == b:
        return 1
    return 0


def has_condition(row: pd.Series) -> int:
    cols = ["fermentation_mode", "temperature", "pH", "time", "inoculum"]
    return int(any(safe_text(row.get(c, "")) for c in cols))


def has_result(row: pd.Series) -> int:
    cols = ["titer", "yield", "productivity", "optical_purity"]
    return int(any(safe_text(row.get(c, "")) for c in cols))


def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    max_chunk_distance = int(cfg["pairwise_blocking"]["max_chunk_distance"])

    df = pd.read_csv(INFILE)
    df = df[df["is_event_related"] == 1].copy()
    df = df.sort_values(["paper_id", "chunk_index", "fragment_id"]).reset_index(drop=True)

    rows = []
    summary_rows = []

    for paper_id, pdf in df.groupby("paper_id"):
        recs = pdf.to_dict("records")
        n_all_pairs = 0
        n_kept_pairs = 0

        for left, right in itertools.combinations(recs, 2):
            n_all_pairs += 1

            chunk_distance = abs(int(left["chunk_index"]) - int(right["chunk_index"]))
            if chunk_distance > max_chunk_distance:
                continue

            n_kept_pairs += 1

            pair_id = f"{paper_id}_pair_{left['fragment_id']}__{right['fragment_id']}"
            same_chunk = int(left["chunk_id"] == right["chunk_id"])
            same_section_role = int(str(left["section_role"]) == str(right["section_role"]))
            same_fragment_type = int(str(left["fragment_type"]) == str(right["fragment_type"]))

            left_has_cond = has_condition(pd.Series(left))
            right_has_cond = has_condition(pd.Series(right))
            left_has_res = has_result(pd.Series(left))
            right_has_res = has_result(pd.Series(right))

            cond_result_complementarity = int(
                (left_has_cond == 1 and right_has_res == 1) or
                (left_has_res == 1 and right_has_cond == 1)
            )

            rows.append({
                "paper_id": paper_id,
                "pair_id": pair_id,
                "fragment_id_left": left["fragment_id"],
                "fragment_id_right": right["fragment_id"],
                "chunk_id_left": left["chunk_id"],
                "chunk_id_right": right["chunk_id"],
                "chunk_index_left": left["chunk_index"],
                "chunk_index_right": right["chunk_index"],
                "same_chunk": same_chunk,
                "chunk_distance": chunk_distance,
                "same_section_role": same_section_role,
                "same_fragment_type": same_fragment_type,
                "same_strain_surface": same_nonempty(left["strain"], right["strain"]),
                "same_substrate_surface": same_nonempty(left["substrate"], right["substrate"]),
                "same_mode_surface": same_nonempty(left["fermentation_mode"], right["fermentation_mode"]),
                "left_has_condition": left_has_cond,
                "right_has_condition": right_has_cond,
                "left_has_result": left_has_res,
                "right_has_result": right_has_res,
                "condition_result_complementarity": cond_result_complementarity,
                "confidence_left": float(left["confidence"]),
                "confidence_right": float(right["confidence"]),
                "avg_confidence": round((float(left["confidence"]) + float(right["confidence"])) / 2, 4),
            })

        summary_rows.append({
            "paper_id": paper_id,
            "n_fragments": len(recs),
            "n_all_pairs_before_blocking": n_all_pairs,
            "n_pairs_after_blocking": n_kept_pairs,
            "keep_ratio": round(n_kept_pairs / n_all_pairs, 4) if n_all_pairs > 0 else 0.0,
        })

    out = pd.DataFrame(rows)
    summary = pd.DataFrame(summary_rows)

    OUTFILE.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    out.to_csv(OUTFILE, index=False, encoding="utf-8-sig")
    summary.to_csv(SUMMARY, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("pairwise candidate dataset rebuilt with blocking")
    print(f"rows: {len(out)}")
    print("=" * 80)
    print(summary.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUTFILE}")
    print(f"written: {SUMMARY}")


if __name__ == "__main__":
    main()

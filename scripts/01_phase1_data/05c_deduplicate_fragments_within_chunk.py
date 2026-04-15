from __future__ import annotations

from pathlib import Path
import re
import pandas as pd


ROOT = Path.cwd()
INFILE = ROOT / "data/candidates/flat_fragment_registry_llm_v2_filtered.csv"
OUTFILE_CANON = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
OUTFILE_ARCHIVE = ROOT / "data/candidates/flat_fragment_registry_llm_v2_refined.csv"
SUMMARY = ROOT / "outputs/phase1/fragment_dedup_summary_v2.csv"


SLOT_COLS = [
    "strain", "substrate", "fermentation_mode", "temperature", "pH", "time",
    "titer", "yield", "productivity", "optical_purity", "inoculum"
]


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def norm_text(x: str) -> str:
    x = safe_text(x).lower()
    x = re.sub(r"\s+", " ", x)
    return x.strip()


def token_set(x: str) -> set[str]:
    txt = norm_text(x)
    toks = re.findall(r"[a-z0-9\+\-\.%°]+", txt)
    return set(toks)


def jaccard(a: str, b: str) -> float:
    sa = token_set(a)
    sb = token_set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def nonempty_slots(row: pd.Series) -> set[str]:
    return {c for c in SLOT_COLS if safe_text(row.get(c, ""))}


def signature(row: pd.Series) -> str:
    vals = [norm_text(row.get(c, "")) for c in SLOT_COLS]
    return "|".join([norm_text(row.get("fragment_type", ""))] + vals)


def score(row: pd.Series) -> float:
    base = 0.0
    base += float(row.get("slot_nonempty_count", 0))
    base += 1.5 * float(row.get("has_result", 0))
    base += 1.0 * float(row.get("has_anchor", 0))
    base += 0.5 * float(row.get("has_condition", 0))
    base += 0.5 * float(row.get("confidence", 0))
    base += min(float(row.get("evidence_len", 0)) / 200.0, 1.0)
    return round(base, 4)


def is_duplicate(candidate: pd.Series, kept: pd.Series) -> bool:
    if signature(candidate) == signature(kept):
        return True

    cand_slots = nonempty_slots(candidate)
    kept_slots = nonempty_slots(kept)

    slot_overlap = 0.0
    if cand_slots or kept_slots:
        slot_overlap = len(cand_slots & kept_slots) / max(len(cand_slots | kept_slots), 1)

    ev_j = jaccard(candidate.get("evidence_text", ""), kept.get("evidence_text", ""))

    if slot_overlap >= 0.8 and ev_j >= 0.8:
        return True

    if norm_text(candidate.get("fragment_type", "")) == norm_text(kept.get("fragment_type", "")):
        if cand_slots and cand_slots.issubset(kept_slots) and ev_j >= 0.6:
            return True
        if kept_slots and kept_slots.issubset(cand_slots) and ev_j >= 0.6:
            return True

    return False


def main():
    df = pd.read_csv(INFILE).copy()
    df["dedup_score"] = df.apply(score, axis=1)

    kept_rows = []
    summary_rows = []

    for (paper_id, chunk_id), cdf in df.groupby(["paper_id", "chunk_id"]):
        cdf = cdf.sort_values(
            ["dedup_score", "slot_nonempty_count", "confidence", "evidence_len"],
            ascending=[False, False, False, False]
        ).reset_index(drop=True)

        kept = []
        dropped = 0

        for _, row in cdf.iterrows():
            dup = False
            for kept_row in kept:
                if is_duplicate(row, kept_row):
                    dup = True
                    dropped += 1
                    break
            if not dup:
                kept.append(row)

        kept_df = pd.DataFrame(kept)
        if not kept_df.empty:
            kept_rows.append(kept_df)

        summary_rows.append({
            "paper_id": paper_id,
            "chunk_id": chunk_id,
            "n_before_dedup": len(cdf),
            "n_after_dedup": len(kept),
            "n_dropped": dropped,
        })

    out = pd.concat(kept_rows, ignore_index=True) if kept_rows else pd.DataFrame()
    summary = pd.DataFrame(summary_rows)

    out.to_csv(OUTFILE_ARCHIVE, index=False, encoding="utf-8-sig")
    out.to_csv(OUTFILE_CANON, index=False, encoding="utf-8-sig")
    summary.to_csv(SUMMARY, index=False, encoding="utf-8-sig")

    paper_summary = summary.groupby("paper_id").agg(
        n_before_dedup=("n_before_dedup", "sum"),
        n_after_dedup=("n_after_dedup", "sum"),
        n_dropped=("n_dropped", "sum"),
    ).reset_index()
    paper_summary["keep_ratio"] = (paper_summary["n_after_dedup"] / paper_summary["n_before_dedup"]).round(4)

    print("=" * 80)
    print("fragment deduplication completed")
    print(paper_summary.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUTFILE_ARCHIVE}")
    print(f"written: {OUTFILE_CANON}")
    print(f"written: {SUMMARY}")


if __name__ == "__main__":
    main()

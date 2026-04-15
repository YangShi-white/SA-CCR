from __future__ import annotations

from pathlib import Path
import shutil
import pandas as pd


ROOT = Path.cwd()
GOLD_IN = ROOT / "data/gold/event_gold_imported.csv"
IMPORTED_IN = ROOT / "data/candidates/flat_fragment_registry_imported.csv"
LLM_REFINED_IN = ROOT / "data/candidates/flat_fragment_registry_llm_v2_refined.csv"

OUT = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
BACKUP = ROOT / "data/candidates/flat_fragment_registry_llm.before_hybrid_switch.csv"


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def normalize_imported(imported: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["paper_id"] = imported["paper_id"].astype(str)
    out["chunk_id"] = imported["chunk_id"].astype(str)
    out["chunk_index"] = pd.to_numeric(imported.get("chunk_index", 0), errors="coerce").fillna(0).astype(int)
    out["section_heading"] = imported.get("section_title", "").fillna("").astype(str)
    out["section_role"] = imported.get("section_role", "unknown").fillna("unknown").astype(str)
    out["fragment_id"] = imported["fragment_id"].astype(str)
    out["fragment_type"] = imported.get("fragment_type", "other").fillna("other").astype(str).str.lower()
    out["is_event_related"] = pd.to_numeric(imported.get("is_event_related", 0), errors="coerce").fillna(0).astype(int)
    out["is_main_study"] = pd.to_numeric(imported.get("is_main_study", 0), errors="coerce").fillna(0).astype(int)
    out["confidence"] = pd.to_numeric(imported.get("confidence", 0.0), errors="coerce").fillna(0.0).astype(float)

    slot_cols = [
        "strain", "substrate", "fermentation_mode", "temperature", "pH", "time",
        "titer", "yield", "productivity", "optical_purity", "inoculum",
    ]
    for c in slot_cols:
        out[c] = imported.get(c, "").fillna("").astype(str)

    out["evidence_text"] = imported.get("evidence_texts", "").fillna("").astype(str)
    out["slot_nonempty_count"] = out[slot_cols].apply(lambda r: sum(1 for v in r if safe_text(v)), axis=1).astype(int)
    return out


def main():
    if not GOLD_IN.exists():
        raise FileNotFoundError(f"missing: {GOLD_IN}")
    if not IMPORTED_IN.exists():
        raise FileNotFoundError(f"missing: {IMPORTED_IN}")
    if not LLM_REFINED_IN.exists():
        raise FileNotFoundError(f"missing: {LLM_REFINED_IN}")

    gold = pd.read_csv(GOLD_IN)
    gold_papers = set(gold["paper_id"].astype(str).unique().tolist())

    imported_raw = pd.read_csv(IMPORTED_IN)
    imported = normalize_imported(imported_raw)
    imported = imported[imported["paper_id"].astype(str).isin(gold_papers)].copy()

    refined = pd.read_csv(LLM_REFINED_IN)
    refined = refined[~refined["paper_id"].astype(str).isin(gold_papers)].copy()

    cols = [
        "paper_id", "chunk_id", "chunk_index", "section_heading", "section_role",
        "fragment_id", "fragment_type", "is_event_related", "is_main_study",
        "confidence", "strain", "substrate", "fermentation_mode", "temperature", "pH",
        "time", "titer", "yield", "productivity", "optical_purity", "inoculum",
        "evidence_text", "slot_nonempty_count",
    ]
    merged = pd.concat([imported[cols], refined[cols]], ignore_index=True)
    merged = merged.sort_values(["paper_id", "chunk_index", "fragment_id"]).reset_index(drop=True)

    if OUT.exists():
        shutil.copy2(OUT, BACKUP)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("hybrid fragment registry prepared")
    print(f"gold papers from imported: {len(gold_papers)}")
    print(f"imported rows kept: {len(imported)}")
    print(f"refined rows kept (non-gold): {len(refined)}")
    print(f"merged rows: {len(merged)}")
    print(f"merged papers: {merged['paper_id'].nunique()}")
    print("=" * 80)
    print(merged.groupby("paper_id").size().reset_index(name="n_fragments").head(20).to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")
    if BACKUP.exists():
        print(f"backup:  {BACKUP}")


if __name__ == "__main__":
    main()

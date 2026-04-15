from __future__ import annotations

from pathlib import Path
import shutil
import pandas as pd


ROOT = Path.cwd()
SRC = ROOT / "data/candidates/flat_fragment_registry_imported.csv"
DST = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
BACKUP = ROOT / "data/candidates/flat_fragment_registry_llm.before_imported_switch.csv"


REQUIRED_COLS = [
    "paper_id",
    "chunk_id",
    "chunk_index",
    "section_heading",
    "section_role",
    "fragment_id",
    "fragment_type",
    "is_event_related",
    "is_main_study",
    "confidence",
    "strain",
    "substrate",
    "fermentation_mode",
    "temperature",
    "pH",
    "time",
    "titer",
    "yield",
    "productivity",
    "optical_purity",
    "inoculum",
    "evidence_text",
    "slot_nonempty_count",
]


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def main():
    if not SRC.exists():
        raise FileNotFoundError(f"missing source: {SRC}")

    src = pd.read_csv(SRC).copy()

    out = pd.DataFrame()
    out["paper_id"] = src["paper_id"].astype(str)
    out["chunk_id"] = src["chunk_id"].astype(str)
    out["chunk_index"] = pd.to_numeric(src.get("chunk_index", 0), errors="coerce").fillna(0).astype(int)
    out["section_heading"] = src.get("section_title", "").fillna("").astype(str)
    out["section_role"] = src.get("section_role", "unknown").fillna("unknown").astype(str)
    out["fragment_id"] = src["fragment_id"].astype(str)
    out["fragment_type"] = src.get("fragment_type", "other").fillna("other").astype(str).str.lower()
    out["is_event_related"] = pd.to_numeric(src.get("is_event_related", 0), errors="coerce").fillna(0).astype(int)
    out["is_main_study"] = pd.to_numeric(src.get("is_main_study", 0), errors="coerce").fillna(0).astype(int)
    out["confidence"] = pd.to_numeric(src.get("confidence", 0.0), errors="coerce").fillna(0.0).astype(float)

    for col in ["strain", "substrate", "fermentation_mode", "temperature", "pH", "time", "titer", "yield", "productivity", "optical_purity", "inoculum"]:
        out[col] = src.get(col, "").fillna("").astype(str)

    out["evidence_text"] = src.get("evidence_texts", "").fillna("").astype(str)

    slot_cols = ["strain", "substrate", "fermentation_mode", "temperature", "pH", "time", "titer", "yield", "productivity", "optical_purity", "inoculum"]
    out["slot_nonempty_count"] = out[slot_cols].apply(lambda r: sum(1 for v in r if safe_text(v)), axis=1).astype(int)

    # Keep deterministic ordering for downstream pair construction
    out = out.sort_values(["paper_id", "chunk_index", "fragment_id"]).reset_index(drop=True)

    if DST.exists():
        shutil.copy2(DST, BACKUP)

    out.to_csv(DST, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("prepared flat_fragment_registry_llm.csv from imported source")
    print(f"source rows: {len(src)}")
    print(f"output rows: {len(out)}")
    print(f"event_related rows: {(out['is_event_related'] == 1).sum()}")
    print("papers:", sorted(out["paper_id"].unique().tolist()))
    print("=" * 80)
    print(f"written: {DST}")
    if BACKUP.exists():
        print(f"backup:  {BACKUP}")


if __name__ == "__main__":
    main()

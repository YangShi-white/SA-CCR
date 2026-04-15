from __future__ import annotations

from pathlib import Path
import re
import pandas as pd
import yaml


ROOT = Path.cwd()

CFG = ROOT / "configs/project.yaml"
INFILE = ROOT / "data/chunks/chunk_registry.csv"
OUTFILE = ROOT / "data/chunks/chunk_registry_filtered.csv"
SUMMARY = ROOT / "outputs/phase1/chunk_filter_summary.csv"


def is_reference_like(text: str) -> bool:
    t = text.strip().lower()
    if t.startswith("references") or t.startswith("reference"):
        return True
    if len(re.findall(r"\(\d{4}\)", t)) >= 3:
        return True
    return False


def is_ack_like(text: str) -> bool:
    t = text.strip().lower()
    return t.startswith("acknowledg") or t.startswith("funding")


def is_pure_noise(text: str) -> bool:
    t = text.strip()
    if len(t) == 0:
        return True
    if len(re.sub(r"[A-Za-z0-9\u4e00-\u9fff]+", "", t)) / max(len(t), 1) > 0.85:
        return True
    return False


def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    keep_roles = set(cfg["chunk_filter"]["keep_section_roles"])
    min_len = int(cfg["chunk_filter"]["min_char_len"])
    max_len = int(cfg["chunk_filter"]["max_char_len"])
    drop_reference_like = bool(cfg["chunk_filter"]["drop_reference_like"])
    drop_ack_like = bool(cfg["chunk_filter"]["drop_ack_like"])
    drop_pure_noise = bool(cfg["chunk_filter"]["drop_pure_noise"])

    df = pd.read_csv(INFILE)
    df["chunk_text"] = df["chunk_text"].fillna("").astype(str)
    df["section_role"] = df["section_role"].fillna("unknown").astype(str)

    df["keep_role"] = df["section_role"].isin(keep_roles).astype(int)
    df["keep_len"] = ((df["char_len"] >= min_len) & (df["char_len"] <= max_len)).astype(int)
    df["drop_reference_like"] = df["chunk_text"].map(is_reference_like).astype(int) if drop_reference_like else 0
    df["drop_ack_like"] = df["chunk_text"].map(is_ack_like).astype(int) if drop_ack_like else 0
    df["drop_pure_noise"] = df["chunk_text"].map(is_pure_noise).astype(int) if drop_pure_noise else 0

    df["keep_for_extraction"] = (
        (df["keep_role"] == 1) &
        (df["keep_len"] == 1) &
        (df["drop_reference_like"] == 0) &
        (df["drop_ack_like"] == 0) &
        (df["drop_pure_noise"] == 0)
    ).astype(int)

    out = df[df["keep_for_extraction"] == 1].copy()
    out.to_csv(OUTFILE, index=False, encoding="utf-8-sig")

    summary = df.groupby("paper_id")[["chunk_id"]].count().rename(columns={"chunk_id": "n_all_chunks"}).reset_index()
    kept = out.groupby("paper_id")[["chunk_id"]].count().rename(columns={"chunk_id": "n_kept_chunks"}).reset_index()
    summary = summary.merge(kept, on="paper_id", how="left").fillna(0)
    summary["n_kept_chunks"] = summary["n_kept_chunks"].astype(int)
    summary["keep_ratio"] = (summary["n_kept_chunks"] / summary["n_all_chunks"]).round(4)

    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("chunk filtering completed")
    print(summary.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUTFILE}")
    print(f"written: {SUMMARY}")


if __name__ == "__main__":
    main()

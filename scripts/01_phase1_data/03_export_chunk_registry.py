from __future__ import annotations

from pathlib import Path
import pandas as pd


ROOT = Path.cwd()

INFILE = ROOT / "data/chunks/chunk_registry_imported.csv"
OUTFILE = ROOT / "data/chunks/chunk_registry.csv"


TEXT_CANDIDATES = ["chunk_text", "text", "content"]
ROLE_CANDIDATES = ["section_role", "role", "chunk_role"]
INDEX_CANDIDATES = ["chunk_index", "chunk_idx", "index"]
ID_CANDIDATES = ["chunk_id"]
LEN_CANDIDATES = ["char_len", "n_chars", "length"]


def first_existing(df: pd.DataFrame, candidates: list[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"未找到可用字段，候选字段：{candidates}")


def main():
    df = pd.read_csv(INFILE)

    text_col = first_existing(df, TEXT_CANDIDATES)
    role_col = first_existing(df, ROLE_CANDIDATES)
    idx_col = first_existing(df, INDEX_CANDIDATES)
    chunk_id_col = first_existing(df, ID_CANDIDATES)

    if any(c in df.columns for c in LEN_CANDIDATES):
        len_col = first_existing(df, LEN_CANDIDATES)
        df["char_len_std"] = df[len_col].fillna(0).astype(int)
    else:
        df["char_len_std"] = df[text_col].fillna("").astype(str).map(len)

    out = pd.DataFrame({
        "paper_id": df["paper_id"].astype(str),
        "chunk_id": df[chunk_id_col].astype(str),
        "chunk_index": pd.to_numeric(df[idx_col], errors="coerce").fillna(-1).astype(int),
        "section_role": df[role_col].fillna("unknown").astype(str),
        "chunk_text": df[text_col].fillna("").astype(str),
        "char_len": df["char_len_std"].astype(int),
    })

    out["token_estimate"] = (out["char_len"] / 4).round().astype(int)
    out["is_nonempty"] = (out["chunk_text"].str.strip() != "").astype(int)

    out = out.sort_values(["paper_id", "chunk_index", "chunk_id"]).reset_index(drop=True)

    OUTFILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTFILE, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("chunk registry exported")
    print(out.head(20).to_string(index=False))
    print("=" * 80)
    print(f"rows: {len(out)}")
    print(f"written: {OUTFILE}")


if __name__ == "__main__":
    main()

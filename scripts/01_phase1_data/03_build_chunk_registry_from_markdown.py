from __future__ import annotations

from pathlib import Path
import re
import pandas as pd


ROOT = Path.cwd()
PAPER_REGISTRY = ROOT / "data/manifests/paper_registry.csv"
PARSED_DIR = ROOT / "data/parsed"

OUT_CHUNK = ROOT / "data/chunks/chunk_registry.csv"
OUT_SOURCE = ROOT / "outputs/phase1/markdown_source_registry.csv"


def choose_primary_md(parsed_root: Path) -> Path | None:
    md_files = [p for p in parsed_root.rglob("*.md") if p.is_file()]
    if not md_files:
        return None
    md_files = sorted(md_files, key=lambda p: p.stat().st_size, reverse=True)
    return md_files[0]


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def infer_section_role(heading_text: str, block_text: str) -> str:
    h = (heading_text or "").strip().lower()
    t = (block_text or "").strip().lower()

    if "abstract" in h:
        return "abstract"

    if any(k in h for k in ["materials and methods", "materials", "methods", "experimental", "methodology"]):
        return "methods"

    if "results and discussion" in h:
        return "results_discussion"

    if "results" in h:
        return "results"

    if "discussion" in h:
        return "results_discussion"

    if "table" in h or re.search(r"^\s*table\s+\d+", t):
        return "table"

    if t.startswith("|") or ("\n|" in t):
        return "table"

    return "unknown"


def split_markdown_into_blocks(text: str):
    """
    规则：
    1. 遇到 markdown heading（# / ## / ###）时更新当前 heading
    2. 用空行分段
    3. 表格块整体保留
    """
    lines = text.split("\n")
    current_heading = ""
    current_buf = []
    blocks = []

    def flush():
        nonlocal current_buf
        block = "\n".join(current_buf).strip()
        if block:
            blocks.append((current_heading, block))
        current_buf = []

    for line in lines:
        line_strip = line.strip()

        if re.match(r"^#{1,6}\s+", line_strip):
            flush()
            current_heading = re.sub(r"^#{1,6}\s+", "", line_strip).strip()
            continue

        if line_strip == "":
            flush()
            continue

        current_buf.append(line)

    flush()
    return blocks


def resplit_long_block(text: str, max_len: int = 2200):
    text = text.strip()
    if len(text) <= max_len:
        return [text]

    parts = re.split(r"(?<=[\.\!\?。；;])\s+", text)
    chunks = []
    buf = ""

    for part in parts:
        if not part.strip():
            continue
        if len(buf) + len(part) + 1 <= max_len:
            buf = (buf + " " + part).strip()
        else:
            if buf:
                chunks.append(buf)
            buf = part.strip()

    if buf:
        chunks.append(buf)

    return chunks


def main():
    preg = pd.read_csv(PAPER_REGISTRY)
    chunk_rows = []
    source_rows = []

    for _, prow in preg.iterrows():
        paper_id = prow["paper_id"]
        parsed_root = PARSED_DIR / paper_id

        primary_md = choose_primary_md(parsed_root)
        if primary_md is None:
            source_rows.append({
                "paper_id": paper_id,
                "primary_md_path": "",
                "md_found": 0,
                "status": "missing_md",
            })
            continue

        text = primary_md.read_text(encoding="utf-8", errors="ignore")
        text = normalize_text(text)
        blocks = split_markdown_into_blocks(text)

        source_rows.append({
            "paper_id": paper_id,
            "primary_md_path": str(primary_md),
            "md_found": 1,
            "status": "ok",
        })

        chunk_idx = 1
        for heading_text, block_text in blocks:
            sub_blocks = resplit_long_block(block_text, max_len=2200)
            for sub in sub_blocks:
                sub = sub.strip()
                if not sub:
                    continue

                section_role = infer_section_role(heading_text, sub)
                chunk_id = f"{paper_id}_chunk_{chunk_idx:04d}"

                chunk_rows.append({
                    "paper_id": paper_id,
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_idx,
                    "section_heading": heading_text,
                    "section_role": section_role,
                    "chunk_text": sub,
                    "char_len": len(sub),
                    "token_estimate": round(len(sub) / 4),
                })
                chunk_idx += 1

    chunk_df = pd.DataFrame(chunk_rows)
    source_df = pd.DataFrame(source_rows)

    if not chunk_df.empty:
        chunk_df = chunk_df.sort_values(["paper_id", "chunk_index"]).reset_index(drop=True)

    OUT_CHUNK.parent.mkdir(parents=True, exist_ok=True)
    OUT_SOURCE.parent.mkdir(parents=True, exist_ok=True)

    chunk_df.to_csv(OUT_CHUNK, index=False, encoding="utf-8-sig")
    source_df.to_csv(OUT_SOURCE, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("chunk registry built from markdown")
    print(f"total chunks: {len(chunk_df)}")
    print("=" * 80)
    if not chunk_df.empty:
        print(chunk_df.head(20).to_string(index=False))
        print("=" * 80)
        print(
            chunk_df.groupby("paper_id").size().reset_index(name="n_chunks").to_string(index=False)
        )
        print("=" * 80)
    print(f"written: {OUT_CHUNK}")
    print(f"written: {OUT_SOURCE}")


if __name__ == "__main__":
    main()

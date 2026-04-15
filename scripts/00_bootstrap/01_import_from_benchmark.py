from pathlib import Path
import shutil
import pandas as pd

ROOT = Path.cwd()

# 改成新的来源目录
SRC = Path("/home/syyyy/桌面/cross_chunk_event_reconstruction_30paper")

MAP_CSV = ROOT / "data/manifests/paper_id_map.csv"

OUT_RAW = ROOT / "data/raw_pdfs"
OUT_PARSED = ROOT / "data/parsed"
OUT_CHUNKS = ROOT / "data/chunks"

# gold 先不动，这次只重抽 pdf / parsed / chunk
# candidates 后面会基于新的 chunk 重新跑 LLM 抽取


def safe_copy_file(src: Path, dst: Path):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return 1
    return 0


def safe_copy_dir(src: Path, dst: Path):
    if src.exists() and src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        return 1
    return 0


def remap_text(x, old_id, new_id):
    if pd.isna(x):
        return x
    return str(x).replace(old_id, new_id)


def try_load_chunk_source(src_root: Path) -> tuple[pd.DataFrame, str]:
    """
    按优先级尝试读取 30paper 项目的 chunk 主表。
    你后面如果实际文件名不同，只需要在这里加一行即可。
    """
    candidates = [
        src_root / "data/chunks/chunk_registry_v2.csv",
        src_root / "data/chunks/chunk_registry.csv",
        src_root / "data/chunks/chunk_registry_imported.csv",
        src_root / "data/chunks/benchmark_chunk_registry_v2.csv",
    ]

    for path in candidates:
        if path.exists():
            return pd.read_csv(path), str(path)

    raise FileNotFoundError(
        "没有在 30paper 项目中找到可用的 chunk registry。"
        "请检查 data/chunks 下是否存在 chunk_registry_v2.csv 或 chunk_registry.csv。"
    )


def main():
    mdf = pd.read_csv(MAP_CSV)

    rows = []

    # 1) 导 raw pdf 和 parsed
    for _, row in mdf.iterrows():
        pid_new = row["project_paper_id"]       # P001 ... P010
        pid_old = row["benchmark_paper_id"]     # P1 ... P10

        # raw pdf
        raw_src = SRC / "data/raw_pdfs" / f"{pid_old}.pdf"
        raw_dst = OUT_RAW / f"{pid_new}.pdf"
        raw_ok = safe_copy_file(raw_src, raw_dst)

        # parsed 目录
        parsed_src = SRC / "data/parsed" / pid_old
        parsed_dst = OUT_PARSED / pid_new
        parsed_ok = safe_copy_dir(parsed_src, parsed_dst)

        rows.append({
            "project_paper_id": pid_new,
            "benchmark_paper_id": pid_old,
            "raw_pdf_copied": raw_ok,
            "parsed_dir_copied": parsed_ok,
        })

    # 2) 导 chunk registry，并把 paper_id / chunk_id 统一改成 P001-P010
    cdf, chunk_src_path = try_load_chunk_source(SRC)

    for _, row in mdf.iterrows():
        old_id = row["benchmark_paper_id"]   # P1 ... P10
        new_id = row["project_paper_id"]     # P001 ... P010

        if "paper_id" in cdf.columns:
            cdf.loc[cdf["paper_id"] == old_id, "paper_id"] = new_id

        if "chunk_id" in cdf.columns:
            cdf["chunk_id"] = cdf["chunk_id"].apply(lambda x: remap_text(x, old_id, new_id))

    OUT_CHUNKS.mkdir(parents=True, exist_ok=True)
    cdf.to_csv(OUT_CHUNKS / "chunk_registry_imported.csv", index=False, encoding="utf-8-sig")

    manifest = pd.DataFrame(rows)
    manifest.to_csv(ROOT / "data/manifests" / "import_manifest.csv", index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("re-import from cross_chunk_event_reconstruction_30paper completed")
    print(f"chunk source used: {chunk_src_path}")
    print("=" * 80)
    print(manifest.to_string(index=False))
    print("=" * 80)
    print(f"written: {ROOT / 'data/manifests' / 'import_manifest.csv'}")
    print(f"written: {OUT_CHUNKS / 'chunk_registry_imported.csv'}")


if __name__ == "__main__":
    main()

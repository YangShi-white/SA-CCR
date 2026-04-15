from __future__ import annotations

from pathlib import Path
import re
import shutil
import pandas as pd


ROOT = Path.cwd()
MAP_CSV = ROOT / "data/manifests/paper_id_map.csv"
INFILE = ROOT / "data/chunks/chunk_registry_imported.csv"
BACKUP = ROOT / "data/chunks/chunk_registry_imported.before_remap.csv"
REPORT = ROOT / "data/chunks/chunk_registry_imported.remap_report.csv"


def build_maps(map_df: pd.DataFrame):
    """
    旧编号 -> 新编号
    这里用 benchmark_paper_id (P1-P10) -> project_paper_id (P001-P010)
    """
    old_to_new = dict(zip(map_df["benchmark_paper_id"], map_df["project_paper_id"]))
    # 按长度倒序，避免 P1 先替换污染 P10
    ordered_old_ids = sorted(old_to_new.keys(), key=len, reverse=True)
    return old_to_new, ordered_old_ids


def remap_token_exact(x: str, old_to_new: dict[str, str]) -> str:
    if pd.isna(x):
        return x
    s = str(x).strip()
    return old_to_new.get(s, s)


def remap_embedded_text(x: str, old_to_new: dict[str, str], ordered_old_ids: list[str]) -> str:
    """
    只改路径/ID类字段中的嵌入式 paper id，不碰 chunk_text 正文。
    规则：
    - P1_chunk_0001 -> P001_chunk_0001
    - /P1/ -> /P001/
    - P1.pdf -> P001.pdf
    - P1.md -> P001.md
    - P1-xxx -> P001-xxx
    """
    if pd.isna(x):
        return x

    s = str(x)

    for old_id in ordered_old_ids:
        new_id = old_to_new[old_id]

        # 1) old_id_...
        s = re.sub(rf'(?<![A-Za-z0-9]){re.escape(old_id)}(?=_)', new_id, s)

        # 2) /old_id/
        s = re.sub(rf'(?<=/){re.escape(old_id)}(?=/)', new_id, s)

        # 3) old_id.pdf / old_id.md / old_id.csv / old_id.json / old_id.jsonl / old_id.txt
        s = re.sub(
            rf'(?<![A-Za-z0-9]){re.escape(old_id)}(?=\.(pdf|md|csv|json|jsonl|txt)\b)',
            new_id,
            s,
        )

        # 4) old_id-...
        s = re.sub(rf'(?<![A-Za-z0-9]){re.escape(old_id)}(?=-)', new_id, s)

        # 5) 整个字段正好就是 old_id
        if s == old_id:
            s = new_id

    return s


def main():
    if not MAP_CSV.exists():
        raise FileNotFoundError(f"未找到映射表: {MAP_CSV}")
    if not INFILE.exists():
        raise FileNotFoundError(f"未找到 chunk registry: {INFILE}")

    map_df = pd.read_csv(MAP_CSV)
    df = pd.read_csv(INFILE)

    old_to_new, ordered_old_ids = build_maps(map_df)

    # 先备份
    shutil.copy2(INFILE, BACKUP)

    original_df = df.copy()

    # 1) paper_id 精确替换
    if "paper_id" in df.columns:
        df["paper_id"] = df["paper_id"].apply(lambda x: remap_token_exact(x, old_to_new))

    # 2) 对这些“明显是路径 / id / 文件名”的字段做嵌入式替换
    likely_id_or_path_cols = []
    for col in df.columns:
        col_l = col.lower()
        if (
            "paper" in col_l
            or "chunk_id" in col_l
            or col_l.endswith("_id")
            or "path" in col_l
            or "file" in col_l
            or "dir" in col_l
            or "source" in col_l
            or "doc_id" in col_l
        ):
            if col != "paper_id":
                likely_id_or_path_cols.append(col)

    for col in likely_id_or_path_cols:
        if df[col].dtype == object:
            df[col] = df[col].apply(lambda x: remap_embedded_text(x, old_to_new, ordered_old_ids))

    # 不改 chunk_text / text / content 正文
    # 这里只处理元信息字段

    # 统计变化
    report_rows = []
    changed_total = 0

    for col in df.columns:
        before = original_df[col].astype(str)
        after = df[col].astype(str)
        changed = (before != after).sum()
        if changed > 0:
            changed_total += int(changed)
            report_rows.append({"column": col, "n_changed_cells": int(changed)})

    report_df = pd.DataFrame(report_rows).sort_values(
        "n_changed_cells", ascending=False
    ) if report_rows else pd.DataFrame(columns=["column", "n_changed_cells"])

    # 覆盖写回
    df.to_csv(INFILE, index=False, encoding="utf-8-sig")
    report_df.to_csv(REPORT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("chunk_registry_imported.csv remap completed")
    print(f"input overwritten: {INFILE}")
    print(f"backup created   : {BACKUP}")
    print(f"report written   : {REPORT}")
    print("=" * 80)
    print(f"total changed cells: {changed_total}")
    if not report_df.empty:
        print(report_df.to_string(index=False))
    else:
        print("no cells changed")
    print("=" * 80)
    print(df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()

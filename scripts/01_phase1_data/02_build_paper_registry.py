from __future__ import annotations

from pathlib import Path
import re
import pandas as pd


ROOT = Path.cwd()
MAP_CSV = ROOT / "data/manifests/paper_id_map.csv"
RAW_DIR = ROOT / "data/raw_pdfs"
PARSED_DIR = ROOT / "data/parsed"
OUT = ROOT / "data/manifests/paper_registry.csv"


def count_recursive_files(base: Path, suffix: str) -> int:
    if not base.exists():
        return 0
    return sum(1 for _ in base.rglob(f"*{suffix}"))


def parse_pid_num(pid: str) -> int:
    m = re.match(r"^P(\d+)$", str(pid).strip())
    if not m:
        return 10**9
    return int(m.group(1))


def discover_paper_ids(mdf: pd.DataFrame) -> list[str]:
    ids = set()

    if "project_paper_id" in mdf.columns:
        ids.update(mdf["project_paper_id"].astype(str).tolist())

    if RAW_DIR.exists():
        for p in RAW_DIR.glob("P*.pdf"):
            ids.add(p.stem)

    if PARSED_DIR.exists():
        for p in PARSED_DIR.iterdir():
            if p.is_dir():
                ids.add(p.name)

    ids = [x for x in ids if re.match(r"^P\d+$", str(x).strip())]
    return sorted(ids, key=lambda x: (parse_pid_num(x), x))


def main():
    if MAP_CSV.exists():
        mdf = pd.read_csv(MAP_CSV)
    else:
        mdf = pd.DataFrame(columns=["project_paper_id", "benchmark_paper_id", "source_paper_id"])

    if not mdf.empty:
        map_by_pid = mdf.set_index("project_paper_id").to_dict("index")
    else:
        map_by_pid = {}

    paper_ids = discover_paper_ids(mdf)

    rows = []
    for pid in paper_ids:
        map_row = map_by_pid.get(pid, {})
        raw_pdf = RAW_DIR / f"{pid}.pdf"
        parsed_root = PARSED_DIR / pid

        n_md = count_recursive_files(parsed_root, ".md")
        n_json = count_recursive_files(parsed_root, ".json")
        n_all_files = sum(1 for _ in parsed_root.rglob("*")) if parsed_root.exists() else 0

        rows.append({
            "paper_id": pid,
            "benchmark_paper_id": map_row.get("benchmark_paper_id", pid),
            "source_paper_id": map_row.get("source_paper_id", pid),
            "has_raw_pdf": int(raw_pdf.exists()),
            "has_parsed_dir": int(parsed_root.exists()),
            "n_md_files": n_md,
            "n_json_files": n_json,
            "n_total_parsed_files": n_all_files,
            "is_ready_for_phase1": int(parsed_root.exists() and n_md > 0),
        })

    out = pd.DataFrame(rows).sort_values("paper_id", key=lambda s: s.map(parse_pid_num)).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("paper registry rebuilt from actual filesystem")
    print(out.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

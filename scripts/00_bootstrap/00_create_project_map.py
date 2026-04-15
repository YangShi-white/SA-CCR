from pathlib import Path
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "data/manifests/paper_id_map.csv"

rows = [
    {"project_paper_id": "P001", "benchmark_paper_id": "P1",  "source_paper_id": "P43"},
    {"project_paper_id": "P002", "benchmark_paper_id": "P2",  "source_paper_id": "P98"},
    {"project_paper_id": "P003", "benchmark_paper_id": "P3",  "source_paper_id": "P3"},
    {"project_paper_id": "P004", "benchmark_paper_id": "P4",  "source_paper_id": "P95"},
    {"project_paper_id": "P005", "benchmark_paper_id": "P5",  "source_paper_id": "P6"},
    {"project_paper_id": "P006", "benchmark_paper_id": "P6",  "source_paper_id": "P1012"},
    {"project_paper_id": "P007", "benchmark_paper_id": "P7",  "source_paper_id": "P70"},
    {"project_paper_id": "P008", "benchmark_paper_id": "P8",  "source_paper_id": "P82"},
    {"project_paper_id": "P009", "benchmark_paper_id": "P9",  "source_paper_id": "P1"},
    {"project_paper_id": "P010", "benchmark_paper_id": "P10", "source_paper_id": "P1005"},
]

df = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
print(f"\nwritten: {OUT}")

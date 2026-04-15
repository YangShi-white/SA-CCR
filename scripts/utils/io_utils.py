from __future__ import annotations

from pathlib import Path
import pandas as pd


def ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def load_csv_if_exists(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def append_rows_to_csv(path: Path, rows: list[dict], encoding: str = "utf-8-sig"):
    if not rows:
        return
    ensure_parent(path)
    df = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        out = pd.concat([old, df], ignore_index=True)
    else:
        out = df
    out.to_csv(path, index=False, encoding=encoding)

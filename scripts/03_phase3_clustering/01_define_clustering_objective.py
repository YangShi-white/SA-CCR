from __future__ import annotations

from pathlib import Path
import shutil

ROOT = Path.cwd()
SRC = ROOT / "configs/clustering.yaml"
DST = ROOT / "outputs/phase3/clustering_config_snapshot.yaml"

def main():
    DST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC, DST)
    print("=" * 80)
    print("clustering objective snapshot exported")
    print(f"written: {DST}")
    print("=" * 80)

if __name__ == "__main__":
    main()

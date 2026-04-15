from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path.cwd()

OUT_TABLE_MAIN = ROOT / "outputs/tables/table_main_results.csv"
OUT_TABLE_ABL = ROOT / "outputs/tables/table_ablation_results.csv"
OUT_FIG = ROOT / "outputs/figures/figure_main_comparison.png"


def load_overall(path: Path, method_name: str) -> pd.DataFrame:
    ci_path = path.with_name("overall_summary_with_ci.csv")
    if ci_path.exists():
        df = pd.read_csv(ci_path)
    else:
        df = pd.read_csv(path)
    df["method"] = method_name
    return df


def main():
    main_rows = []
    main_rows.append(load_overall(ROOT / "outputs/phase5/chunk_local/eval/overall_summary.csv", "chunk_local"))
    main_rows.append(load_overall(ROOT / "outputs/phase5/heuristic_merge/eval/overall_summary.csv", "heuristic_merge"))
    main_rows.append(load_overall(ROOT / "outputs/phase5/no_structure/eval/overall_summary.csv", "no_structure"))

    longctx = ROOT / "outputs/phase5/long_context_llm/eval/overall_summary.csv"
    if longctx.exists():
        main_rows.append(load_overall(longctx, "long_context_llm"))

    main_rows.append(load_overall(ROOT / "outputs/phase3/eval/overall_summary.csv", "sa_ccr"))

    main_df = pd.concat(main_rows, ignore_index=True)
    base_cols = [
        "method", "n_gold_events", "n_pred_events",
        "strict_f1", "relaxed_f1", "closure_rate",
        "over_merge_rate", "under_merge_rate",
    ]
    ci_cols = [
        "strict_f1_ci_low", "strict_f1_ci_high",
        "relaxed_f1_ci_low", "relaxed_f1_ci_high",
        "closure_rate_ci_low", "closure_rate_ci_high",
    ]
    for c in ci_cols:
        if c not in main_df.columns:
            main_df[c] = pd.NA
    main_df = main_df[base_cols + ci_cols]
    main_df.to_csv(OUT_TABLE_MAIN, index=False, encoding="utf-8-sig")

    abl_rows = []
    abl_rows.append(load_overall(ROOT / "outputs/phase5/ablation/main_saccr/eval/overall_summary.csv", "main_saccr"))
    abl_rows.append(load_overall(ROOT / "outputs/phase5/ablation/ab_wo_conflict/eval/overall_summary.csv", "ab_wo_conflict"))
    abl_rows.append(load_overall(ROOT / "outputs/phase5/ablation/ab_no_keep_filter/eval/overall_summary.csv", "ab_no_keep_filter"))

    abl_df = pd.concat(abl_rows, ignore_index=True)
    for c in ci_cols:
        if c not in abl_df.columns:
            abl_df[c] = pd.NA
    abl_df = abl_df[base_cols + ci_cols]
    abl_df.to_csv(OUT_TABLE_ABL, index=False, encoding="utf-8-sig")

    plt.figure(figsize=(10, 6))
    x = range(len(main_df))
    plt.plot(x, main_df["strict_f1"], marker="o", label="Strict F1")
    plt.plot(x, main_df["relaxed_f1"], marker="o", label="Relaxed F1")
    plt.plot(x, main_df["closure_rate"], marker="o", label="Closure Rate")
    plt.xticks(list(x), main_df["method"], rotation=20)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Main method vs baselines")
    plt.legend()
    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close()

    print("=" * 80)
    print("all results aggregated")
    print("=== main results ===")
    print(main_df.to_string(index=False))
    print("=" * 80)
    print("=== ablation results ===")
    print(abl_df.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT_TABLE_MAIN}")
    print(f"written: {OUT_TABLE_ABL}")
    print(f"written: {OUT_FIG}")


if __name__ == "__main__":
    main()

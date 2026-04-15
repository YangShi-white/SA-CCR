from __future__ import annotations

from pathlib import Path
import pandas as pd


ROOT = Path.cwd()
OUT_DIR = ROOT / "docs/paper_assets"

MAIN_IN = ROOT / "outputs/tables/table_main_results.csv"
SIG_IN = ROOT / "outputs/tables/table_statistical_significance.csv"
TRADEOFF_IN = ROOT / "outputs/tables/table_saccr_profile_tradeoff.csv"


def to_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = [str(row[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def escape_latex(x: str) -> str:
    # Keep it minimal and deterministic for numeric-heavy tables.
    return (
        str(x)
        .replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
    )


def to_latex_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    align = "l" + "r" * (len(cols) - 1)
    lines = []
    lines.append(f"\\begin{{tabular}}{{{align}}}")
    lines.append("\\hline")
    lines.append(" & ".join(escape_latex(c) for c in cols) + " \\\\")
    lines.append("\\hline")
    for _, row in df.iterrows():
        vals = [escape_latex(row[c]) for c in cols]
        lines.append(" & ".join(vals) + " \\\\")
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def format_main(df: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "method",
        "strict_f1",
        "relaxed_f1",
        "closure_rate",
        "over_merge_rate",
        "under_merge_rate",
    ]
    out = df[keep].copy()
    method_name = {
        "sa_ccr": "SA-CCR",
        "heuristic_merge": "HeuristicMerge",
        "chunk_local": "ChunkLocal",
        "no_structure": "NoStructure",
        "long_context_llm": "LongContextLLM",
    }
    out["method"] = out["method"].map(lambda x: method_name.get(str(x), str(x)))
    for c in keep[1:]:
        out[c] = pd.to_numeric(out[c], errors="coerce").round(4)
    return out


def format_sig(df: pd.DataFrame) -> pd.DataFrame:
    use = df[df["target_method"] == "sa_ccr"].copy()
    keep = [
        "baseline_method",
        "metric",
        "mean_delta_for_improvement",
        "ci95_low",
        "ci95_high",
        "p_one_sided_improvement",
        "win_rate",
        "n_papers",
    ]
    out = use[keep].copy()
    base_name = {
        "chunk_local": "ChunkLocal",
        "heuristic_merge": "HeuristicMerge",
        "no_structure": "NoStructure",
        "long_context_llm": "LongContextLLM",
    }
    out["baseline_method"] = out["baseline_method"].map(lambda x: base_name.get(str(x), str(x)))
    for c in [
        "mean_delta_for_improvement",
        "ci95_low",
        "ci95_high",
        "p_one_sided_improvement",
        "win_rate",
    ]:
        out[c] = pd.to_numeric(out[c], errors="coerce").round(4)
    return out.sort_values(["metric", "baseline_method"]).reset_index(drop=True)


def format_tradeoff(df: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "profile",
        "strict_f1",
        "relaxed_f1",
        "closure_rate",
        "over_merge_rate",
        "under_merge_rate",
    ]
    out = df[keep].copy()
    out["profile"] = out["profile"].map(
        {
            "strict_profile": "StrictProfile",
            "balanced_profile": "BalancedProfile",
        }
    ).fillna(out["profile"])
    for c in keep[1:]:
        out[c] = pd.to_numeric(out[c], errors="coerce").round(4)
    return out


def write_table(df: pd.DataFrame, stem: str):
    md_path = OUT_DIR / f"{stem}.md"
    tex_path = OUT_DIR / f"{stem}.tex"
    md_path.write_text(to_markdown_table(df), encoding="utf-8")
    tex_path.write_text(to_latex_table(df), encoding="utf-8")
    print(f"written: {md_path}")
    print(f"written: {tex_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MAIN_IN.exists():
        raise FileNotFoundError(f"missing main table: {MAIN_IN}")
    main_df = format_main(pd.read_csv(MAIN_IN))
    write_table(main_df, "table_main_results")

    if SIG_IN.exists():
        sig_df = format_sig(pd.read_csv(SIG_IN))
        write_table(sig_df, "table_significance")
    else:
        print(f"skip significance export (missing): {SIG_IN}")

    if TRADEOFF_IN.exists():
        tr_df = format_tradeoff(pd.read_csv(TRADEOFF_IN))
        write_table(tr_df, "table_saccr_profile_tradeoff")
    else:
        print(f"skip tradeoff export (missing): {TRADEOFF_IN}")

    print("=" * 80)
    print("paper table export completed")
    print("=" * 80)


if __name__ == "__main__":
    main()
